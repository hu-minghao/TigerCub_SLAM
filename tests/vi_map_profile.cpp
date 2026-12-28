// Replay real exposures and odometry for paired timing or a retrospective
// check of map publication. Neither path accesses ground truth.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

#include "../src/map/vi_place_map.h"
#include "tiger_vslam/stereo_input.h"
#include "tiger_vslam/stereo_model_context.h"

namespace {
using namespace keyframe;
using namespace keyframe::prior;
using Clock = std::chrono::steady_clock;
using Row = std::map<std::string, std::string>;

std::vector<std::string> Split(const std::string& line) {
  std::vector<std::string> fields;
  std::istringstream input(line);
  std::string value;
  while (std::getline(input, value, ',')) fields.push_back(value);
  if (!line.empty() && line.back() == ',') fields.emplace_back();
  return fields;
}

std::map<int64_t, Row> Read(const std::filesystem::path& path) {
  std::ifstream csv(path);
  std::string line;
  if (!std::getline(csv, line))
    throw std::runtime_error("Missing " + path.string());
  const auto header = Split(line);
  std::map<int64_t, Row> result;
  while (std::getline(csv, line)) {
    const auto fields = Split(line);
    if (fields.size() != header.size()) throw std::runtime_error("Bad CSV row");
    Row row;
    for (size_t i = 0; i < fields.size(); ++i)
      row.emplace(header[i], fields[i]);
    const auto stamp = std::stoll(row.at("timestamp_ns"));
    if (!result.emplace(stamp, std::move(row)).second)
      throw std::runtime_error("Duplicate timestamp");
  }
  if (!csv.eof() || result.empty())
    throw std::runtime_error("Cannot read " + path.string());
  return result;
}

CameraPose Pose(const Row& row, const std::string& prefix) {
  const auto get = [&](const char* key) {
    return std::stod(row.at(prefix + key));
  };
  return {Eigen::Quaterniond(get("qw"), get("qx"), get("qy"), get("qz"))
              .normalized()
              .toRotationMatrix(),
          {get("tx"), get("ty"), get("tz")}};
}

template <class Action>
double Measure(Action execute) {
  const auto start = Clock::now();
  execute();
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void ProfileLoad(int count, char** args) {
  cv::setNumThreads(1);
  const auto start = Clock::now();
  FeatureExtractor detector(count >= 4 ? args[3] : "",
                            count >= 5 ? args[4] : "");
  std::unique_ptr<LighterGlue> matcher;
  if (count == 6) matcher = std::make_unique<LighterGlue>(args[5]);
  const auto models = Clock::now();
  const auto map = LoadMap(args[2]);
  if (map.signature != detector.signature() ||
      map.retrieval_signature != detector.retrieval_signature())
    throw std::runtime_error("Incompatible input models");
  const auto archive = Clock::now();
  PlaceIndex index(map);
  const auto finish = Clock::now();
  const auto ms = [](auto duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
  };
  size_t rows = 0;
  for (const auto& view : map.places) rows += view.ids.size();
  std::cout
      << "revision,views,points,rows,bytes,model_ms,read_ms,index_ms,total_ms\n"
      << map.revision << ',' << map.places.size() << ',' << map.points.size()
      << ',' << rows << ',' << std::filesystem::file_size(args[2]) << ','
      << ms(models - start) << ',' << ms(archive - models) << ','
      << ms(finish - archive) << ',' << ms(finish - start) << '\n';
}

// Replay single-segment logs only. The longitudinal and vertical test uses
// camera centres. A change of camera rectification cannot affect them.
void AuditSingleSegment(const std::filesystem::path& root) {
  std::vector<StereoFrame> frames;
  std::vector<MotionSample> odometry;
  for (const auto& [stamp, row] : Read(root / "trajectory.csv")) {
    if (row.at("status") == "placeholder") continue;
    auto& frame = frames.emplace_back();
    frame.timestamp = stamp;
    frame.status = row.at("status");
    frame.pose = Inverse(Pose(row, ""));
  }
  for (const auto& [stamp, row] : Read(root / "online_odometry.csv")) {
    if (row.at("status") == "tracking" &&
        (odometry.empty() || stamp - odometry.back().stamp >= 300000000))
      odometry.push_back({stamp, Pose(row, "").translation});
  }
  const auto audit = AuditMotion(frames, odometry);
  std::cout << "pairs,odom_m,survey_m,max_block_error,max_baseline_error_m,"
               "max_baseline_ratio,metric_motion_ok\n"
            << audit.pairs << ',' << audit.odom_metres << ','
            << audit.map_metres << ',' << audit.worst_block_error << ','
            << audit.worst_baseline_metres << ',' << audit.worst_baseline_ratio
            << ',' << audit.accepted() << '\n';
}

void Run(char** args) {
  cv::setNumThreads(1);
  const StereoSequence query(args[1], DetectEurocImageMode(args[1], true),
                             true);
  const auto& camera = query.model()->rig().left();
  const auto db = LoadMap(args[2]);
  const std::filesystem::path root(args[3]);
  const auto poses = Read(root / "vi_map_poses.csv");
  const auto requests = Read(root / "vi_map_queries.csv");
  FeatureExtractor detector(args[4], args[5]);
  if (detector.signature() != db.signature ||
      detector.retrieval_signature() != db.retrieval_signature)
    throw std::runtime_error("Incompatible input models");
  PlaceIndex index(db);
  int64_t independent = 0;
  int order = 0;
  std::cout << "frame,timestamp_ns,local_ms,embedding_ms,search_ms,projection_"
               "ms,full_ms,adaptive_ms,"
               "tried,projected,full_verified,adaptive_verified,disagreement_m,"
               "disagreement_rad\n";
  for (const auto& [stamp, q] : requests) {
    const auto i = std::stoi(q.at("frame"));
    if (query.timestamps().at(i) != stamp)
      throw std::runtime_error("Mismatched recording");
    const auto frame = query.Read(i);
    const auto& p = poses.at(stamp);
    const auto oc = Pose(q, "odom_from_camera_");
    std::optional<CameraPose> predicted;
    if (p.at("valid") == "1")
      predicted = Compose(Pose(p, "map_from_odom_"), oc);
    const bool attempt = predicted && p.at("state") == "tracking" &&
                         independent && stamp - independent < 2500000000LL;
    Features f;
    Verification fast, full;
    const double local = Measure(
        [&] { f = detector.ExtractLocal(frame.left, frame.left_mask); });
    double track = 0., embed = 0., search = 0.;
    const auto project = [&] {
      if (attempt)
        track = Measure(
            [&] { fast = index.Track(camera, f, oc.rotation, *predicted); });
    };
    const auto global = [&] {
      embed = Measure([&] { detector.Embed(frame.left, f); });
      search = Measure(
          [&] { full = index.Search(camera, f, oc.rotation, predicted); });
    };
    if (++order % 2) {
      project();
      global();
    } else {
      global();
      project();
    }
    if (q.at("stale") == "0" && q.at("projected") == "0")
      independent =
          q.at("accepted") == "1" && q.at("sequence") == "0" ? stamp : 0;
    std::cout << i << ',' << stamp << ',' << local << ',' << embed << ','
              << search << ',' << track << ',' << local + embed + search << ','
              << local + track + (fast.fix ? 0. : embed + search) << ','
              << attempt << ',' << bool(fast.fix) << ',' << bool(full.fix)
              << ',' << bool(fast.fix || full.fix) << ',';
    if (fast.fix && full.fix) {
      const auto& a = fast.fix->map_from_camera;
      const auto& b = full.fix->map_from_camera;
      std::cout
          << (a.translation - b.translation).norm() << ','
          << Eigen::AngleAxisd(a.rotation.transpose() * b.rotation).angle();
    } else
      std::cout << ',';
    std::cout << '\n';
  }
}
// Negative control only. The same room is deliberately present in two
// locations. A valid global origin is unobservable, regardless of which
// survey produced more inliers. Never write to an existing file.
void AmbiguityControl(const std::string& mode,
                      const std::filesystem::path& input,
                      const std::filesystem::path& output) {
  auto source = LoadMap(input);
  if ((mode != "copy" && mode != "split") ||
      source.revision != (mode == "copy" ? 1u : 2u))
    throw std::invalid_argument(
        "copy needs revision 1, split needs revision 2");
  PlaceMap result;
  result.signature = source.signature;
  result.retrieval_signature = source.retrieval_signature;
  result.revision = 1;
  for (uint64_t level = 0; level < 2; ++level) {
    const auto revision = mode == "copy" ? 1 : level + 1;
    const Vector3 shift(0., 0., 4. * level);
    std::vector<size_t> count(source.points.size());
    for (const auto& place : source.places)
      if (place.revision == revision)
        for (auto id : place.ids) ++count.at(id);
    // Give every floor its own point IDs. Preserve only depths supported
    // by at least two reference exposures within that floor.
    std::vector<int> ids(source.points.size(), -1);
    for (uint32_t i = 0; i < source.points.size(); ++i) {
      if (count[i] < 2) continue;
      ids[i] = static_cast<int>(result.points.size());
      result.points.push_back(source.points[i] + shift);
    }
    for (const auto& place : source.places) {
      if (place.revision != revision) continue;
      Place view;
      view.revision = 1;
      view.stamp = static_cast<int64_t>(result.places.size() + 1) * 1000000000;
      view.map_from_camera = place.map_from_camera;
      view.map_from_camera.translation += shift;
      view.embedding = place.embedding;
      view.image_size = place.image_size;
      for (size_t i = 0; i < place.ids.size(); ++i) {
        const int id = ids.at(place.ids[i]);
        if (id < 0) continue;
        view.ids.push_back(id);
        view.descriptors.push_back(place.descriptors.row(i));
        if (!place.pixels.empty()) view.pixels.push_back(place.pixels.at(i));
      }
      if (!view.ids.empty()) result.places.push_back(std::move(view));
    }
  }
  StoreMap(output, result, 0);
  std::cout << "Synthetic ambiguity control only. Views "
            << result.places.size() << ", points " << result.points.size()
            << '\n';
}

// Reduce the *survey* before any queries are seen. Keep the entire
// observation history of each retained point, including all pixel locations
// and descriptors. This is a sparsity stress test, not a real new route.
void SampleLandmarks(const std::string& text,
                     const std::filesystem::path& input,
                     const std::filesystem::path& output) {
  size_t used = 0;
  const auto stride = std::stoi(text, &used);
  if (used != text.size() || stride < 2 || stride > 100)
    throw std::invalid_argument("Expected a landmark stride between 2 and 100");
  auto map = LoadMap(input);
  if (map.revision != 1)
    throw std::invalid_argument("Sampling requires a first survey");
  std::vector<Vector3> points;
  for (size_t i = 0; i < map.points.size(); i += stride)
    points.push_back(map.points[i]);
  for (auto& place : map.places) {
    std::vector<uint32_t> ids;
    std::vector<cv::Point2f> pixels;
    cv::Mat descriptors;
    for (size_t row = 0; row < place.ids.size(); ++row) {
      const auto id = place.ids[row];
      if (id % stride) continue;
      ids.push_back(id / stride);
      if (!place.pixels.empty()) pixels.push_back(place.pixels[row]);
      descriptors.push_back(place.descriptors.row(row));
    }
    place.ids.swap(ids);
    place.pixels.swap(pixels);
    place.descriptors = std::move(descriptors);
  }
  auto& places = map.places;
  places.erase(std::remove_if(places.begin(), places.end(),
                              [](const auto& p) { return p.ids.empty(); }),
               places.end());
  map.points.swap(points);
  StoreMap(output, map, 0);
  std::cout << "Sparse reference. Views " << places.size() << ", points "
            << map.points.size() << '\n';
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc == 5 && std::string(argv[1]) == "--sample-landmarks") {
    SampleLandmarks(argv[2], argv[3], argv[4]);
    return 0;
  }
  if (argc == 5 && std::string(argv[1]) == "--ambiguity-control") {
    AmbiguityControl(argv[2], argv[3], argv[4]);
    return 0;
  }
  if (argc >= 3 && argc <= 6 && std::string(argv[1]) == "--load") {
    ProfileLoad(argc, argv);
    return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "--audit-single") {
    AuditSingleSegment(argv[2]);
    return 0;
  }
  if (argc != 6)
    throw std::invalid_argument(
        "vi_map_profile RAW_MAV0 MAP RUN_DIRECTORY_1HZ XFEAT_ONNX "
        "RETRIEVAL_ONNX or vi_map_profile --audit-single RUN_DIRECTORY "
        "or vi_map_profile --load MAP [XFEAT [RETRIEVAL [MATCHER]]] "
        "or vi_map_profile --ambiguity-control copy|split INPUT NEW_TEST_MAP "
        "or vi_map_profile --sample-landmarks STRIDE INPUT NEW_TEST_MAP");
  Run(argv);
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
