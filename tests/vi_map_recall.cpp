// Offline ablation. Reuse one set of calibrated camera poses for all detectors.
// Ground truth is consumed separately by scripts/evaluate_vi_map.py.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "../src/map/vi_place_map.h"
#include "tiger_vslam/stereo_input.h"
#include "tiger_vslam/stereo_model_context.h"
#include "vi_map_pair_benchmark.h"

namespace {
namespace fs = std::filesystem;
using namespace keyframe;
using namespace keyframe::prior;
using Clock = std::chrono::steady_clock;

template <typename Visitor>
void Visit(const StereoSequence& sequence, const fs::path& csv,
           Visitor accept) {
  std::ifstream stream(csv);
  std::string line;
  if (!std::getline(stream, line) ||
      line.find("timestamp_ns,tx,ty,tz,qx,qy,qz,qw,valid,keyframe") != 0)
    throw std::runtime_error("Expected raw camera trajectory.csv");
  const auto& stamps = sequence.timestamps();
  int last = -1;
  while (std::getline(stream, line)) {
    std::replace(line.begin(), line.end(), ',', ' ');
    int64_t t;
    double x, y, z, a, b, c, w;
    int valid, key;
    if (!(std::istringstream(line) >> t >> x >> y >> z >> a >> b >> c >> w >>
          valid >> key))
      throw std::runtime_error("Invalid camera trajectory row");
    if (!valid) continue;
    const int i =
        std::lower_bound(stamps.begin(), stamps.end(), t) - stamps.begin();
    if (i <= last || i >= static_cast<int>(stamps.size()) || stamps[i] != t)
      throw std::runtime_error("Camera trajectory and recording disagree");
    last = i;
    const CameraPose pose{
        Eigen::Quaterniond(w, a, b, c).normalized().toRotationMatrix(),
        {x, y, z}};
    accept(i, t, pose, key);
  }
}

void WritePose(std::ostream& out, const CameraPose& pose) {
  const Eigen::Quaterniond q(pose.rotation);
  for (int i = 0; i < 3; ++i) out << ',' << pose.translation[i];
  out << ',' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w();
}

void Run(int argc, char** args) {
  cv::setNumThreads(1);
  const fs::path out(args[5]);
  const std::string model(args[6]), selection(args[7]);
  // The Python matching benchmark exports pixels from the recorded images.
  // For native localization reproduce --monocular --image-mode auto instead.
  const auto mode = [&](const char* path) {
    return model == "pairs" ? StereoImageMode::kRawModel
                            : DetectEurocImageMode(path, true);
  };
  const StereoSequence mapping(args[1], mode(args[1]), true);
  const StereoSequence query(args[3], mode(args[3]), true);
  const auto label = [](const StereoSequence& reader) {
    return reader.imageMode() == StereoImageMode::kRawModel ? "raw"
                                                            : "rectified";
  };
  std::cout << "survey=" << label(mapping) << " query=" << label(query) << '\n';
  if (selection != "all" && selection != "prefix20" && selection != "left" &&
      selection != "right")
    throw std::invalid_argument("Invalid reference subset");
  std::unique_ptr<FeatureExtractor> detector;
  std::unique_ptr<LighterGlue> recovery;
  const bool fast = argc == 11;
  if (fast && std::string(args[10]) != "--vi-map-fast-match")
    throw std::invalid_argument("Unknown matching option");
  if (argc >= 10) {
    if (model == "pairs" || model == "orb")
      throw std::invalid_argument("Recovery requires XFeat");
    recovery = std::make_unique<LighterGlue>(args[9]);
  }
  std::unique_ptr<benchmark::Pairs> pairs;
  std::map<int64_t, CameraPose> surveyed;
  if (model == "pairs") {
    if (!args[8]) throw std::invalid_argument("pairs requires MATCHES_TXT");
    pairs = std::make_unique<benchmark::Pairs>(mapping, args[8]);
  } else
    detector = std::make_unique<FeatureExtractor>(model == "orb" ? "" : model,
                                                  args[8] ? args[8] : "");
  if (!fs::create_directories(out))
    throw std::runtime_error("Use a new result directory");
  std::ofstream references(out / "reference_views.csv"),
      queries(out / "cold_queries.csv");
  references.exceptions(std::ios::failbit | std::ios::badbit);
  queries.exceptions(std::ios::failbit | std::ios::badbit);
  references << "frame,timestamp_ns,tx,ty,tz,qx,qy,qz,qw\n"
             << std::setprecision(16);
  queries << "frame,timestamp_ns,verified,inliers,extract_ms,search_ms,valid,"
             "tx,ty,tz,qx,qy,qz,qw,"
             "global_reference_ns,reference_ns,global_score,matches,ambiguous,"
             "learned_pairs,joint_recovery,position_sigma_m\n"
          << std::setprecision(16);
  std::vector<MappingView> views;
  int last = -1;
  Visit(mapping, args[2],
        [&](int i, int64_t stamp, const CameraPose& pose, bool key) {
          if (!key ||
              (selection == "prefix20" &&
               static_cast<size_t>(i) >= mapping.timestamps().size() / 5) ||
              (selection == "left" && pose.translation.y() < 0.) ||
              (selection == "right" && pose.translation.y() >= 0.))
            return;
          if (!views.empty()) {
            const auto& prev = views.back().map_from_camera;
            if (i - last < 7 ||
                ((pose.translation - prev.translation).norm() < .115 &&
                 (pose.rotation - prev.rotation).norm() < .23))
              return;
          }
          last = i;
          views.push_back({stamp, pose, {}, {}});
          if (detector) {
            const auto img = mapping.Read(i);
            views.back().features = detector->Extract(img.left, img.left_mask);
          } else
            surveyed.emplace(stamp, pose);
          references << i << ',' << stamp;
          WritePose(references, pose);
          references << '\n';
        });
  references.close();
  PlaceMap db;
  std::unique_ptr<PlaceIndex> index;
  if (detector) {
    db = Triangulate(mapping.model()->rig().left(), views,
                     detector->signature(), 1);
    db.retrieval_signature = detector->retrieval_signature();
    if (db.places.empty())
      throw std::runtime_error("No usable survey geometry");
    StoreMap(out / "reference.vimap", db, 0);
    index = std::make_unique<PlaceIndex>(db);
  }
  const auto& bc = query.model()->bodyFromLeft();
  const auto cb =
      Inverse(CameraPose{bc.topLeftCorner<3, 3>(), bc.topRightCorner<3, 1>()});
  int total = 0, hits = 0;
  Visit(
      query, args[4], [&](int i, int64_t stamp, const CameraPose& pose, bool) {
        if (i % 20) return;
        const auto ms = [](auto elapsed) {
          return std::chrono::duration<double, std::milli>(elapsed).count();
        };
        Clock::time_point search;
        double extraction_ms = 0.;
        int64_t first = 0, solved = 0;
        Verification v;
        // Only gravity is supplied. The two-ray solver estimates heading, and
        // each exposure starts cold with no prediction or temporal support.
        const auto& camera = query.model()->rig().left();
        if (pairs) {
          search = Clock::now();
          v = pairs->Verify(stamp, camera, pose.rotation, surveyed,
                            extraction_ms, first);
          if (v.fix) solved = first;
        } else {
          const auto img = query.Read(i);
          const auto start = Clock::now();
          const auto f = detector->Extract(img.left, img.left_mask);
          search = Clock::now();
          extraction_ms = ms(search - start);
          v = index->Search(camera, f, pose.rotation, {}, recovery.get(),
                            nullptr,
                            fast ? RecoveryMode::kFast : RecoveryMode::kFull);
          if (v.global_reference >= 0)
            first = db.places.at(v.global_reference).stamp;
          if (v.fix) solved = db.places.at(v.fix->reference).stamp;
        }
        const auto end = Clock::now();
        queries << i << ',' << stamp << ',' << bool(v.fix) << ','
                << (v.fix ? v.fix->inliers : 0) << ',' << extraction_ms << ','
                << ms(end - search) << ',' << bool(v.fix);
        if (v.fix) {
          ++hits;
          WritePose(queries, Compose(v.fix->map_from_camera, cb));
        } else
          queries << ",,,,,,,";
        queries << ',' << first << ',' << solved << ',' << v.global_score << ','
                << v.matches << ',' << v.ambiguous << ',' << v.learned_pairs
                << ',' << bool(v.fix && v.fix->joint_recovery) << ','
                << (v.fix ? v.fix->position_sigma : 0.) << '\n';
        ++total;
      });
  queries.close();
  std::cout << selection << " views=" << views.size()
            << " indexed=" << db.places.size() << " points=" << db.points.size()
            << " verified=" << hits << "/" << total << '\n';
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 8 || argc > 11)
      throw std::invalid_argument(
          "vi_map_recall MAP_MAV0 MAP_TRAJECTORY_CSV QUERY_MAV0 "
          "QUERY_TRAJECTORY_CSV NEW_OUTPUT XFEAT_ONNX|orb|pairs "
          "all|prefix20|left|right "
          "[RETRIEVAL_ONNX|MATCHES_TXT [LIGHTERGLUE_ONNX "
          "[--vi-map-fast-match]]]");
    Run(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
