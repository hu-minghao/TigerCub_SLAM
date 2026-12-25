#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <thread>

#include "keyframe_frontend_fixture.h"
#include "../src/pipeline/mono_vi_seed.h"
#include "tiger_vslam/runtime_data.h"
#include "tiger_vslam/stereo_image_prefetch.h"

namespace {
using namespace keyframe;
using keyframe_test::Check;
using Path = std::filesystem::path;
std::string Name(int id) {
  return std::to_string(1000000000LL + id * 50000000LL) + ".png";
}
void Same(const StereoImages& actual, const StereoImages& expected) {
  Check(actual.left.type() == expected.left.type() &&
            actual.right.type() == expected.right.type() &&
            cv::norm(actual.left, expected.left, cv::NORM_INF) == 0 &&
            cv::norm(actual.right, expected.right, cv::NORM_INF) == 0 &&
            actual.left_exposure_seconds == expected.left_exposure_seconds &&
            actual.right_exposure_seconds == expected.right_exposure_seconds,
        "prefetch changed Reader pixels or exposures");
}
cv::FileStorage Summary(const Path& output) {
  Check(std::filesystem::exists(output / "image_input.json"),
        "image input summary missing");
  cv::FileStorage json((output / "image_input.json").string(),
                       cv::FileStorage::READ);
  Check(json.isOpened(), "image input summary invalid");
  Check(int(json["schema_version"]) == 1 &&
            std::string(json["mode"]) == "bounded_prefetch" &&
            int(json["byte_budget"]) == 33554432 && int(json["stopped"]) == 1 &&
            std::string(json["read_count_semantics"]) ==
                "completed_loader_attempts_including_failures",
        "image input summary lacks explicit accounting");
  for (const char* field :
       {"source_read_total_ms", "source_read_max_ms", "acquire_wait_total_ms",
        "acquire_wait_max_ms", "stop_join_ms"}) {
    Check(!json[field].empty(), "image input duration missing");
    const double value = json[field];
    Check(std::isfinite(value) && value >= 0, "invalid input timing");
  }
  Check(int(json["peak_cached"]) <= int(json["capacity"]),
        "image input exceeded capacity");
  return json;
}
void Counts(const Path& output, int first, int end, int read, int consumed) {
  auto json = Summary(output);
  Check(int(json["first_frame"]) == first &&
            int(json["end_frame_exclusive"]) == end &&
            int(json["read_count"]) == read &&
            int(json["consumed_count"]) == consumed &&
            int(json["capacity"]) == std::max(1, end - first),
        "input range, capacity or count incorrect");
}
std::vector<std::vector<std::string>> Csv(const Path& path) {
  std::ifstream in(path);
  Check(bool(in), "input CSV missing");
  std::vector<std::vector<std::string>> rows;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream fields(line);
    std::vector<std::string> row;
    std::string field;
    while (std::getline(fields, field, ',')) row.push_back(field);
    rows.push_back(std::move(row));
  }
  return rows;
}
StereoConfig Config(StereoImageMode mode, int count, bool profile) {
  StereoConfig c;
  c.image_mode = mode;
  c.max_frames = count;
  c.features = 400;
  c.keyframe_gap = 1;
  c.bundle_adjustment = false;
  c.profile_frontend = profile;
  c.frontend_threads = c.cv_threads = 1;
  return c;
}
// Replacing the pipeline's source, omitting its Stop, or excluding online IDs
// from the stream must fail pixel/count/finish-time artifact assertions.
void Pipeline(const Path& root, StereoImageMode mode) {
  const Path input = root / "input";
  keyframe_test::Fixture(input);
  for (int side = 0; side < 2; ++side)
    for (int id = 0; id < 6; ++id) {
      const Path path = input / (side ? "cam1" : "cam0") / "data" / Name(id);
      cv::Mat image = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
      cv::add(image, cv::Scalar(id), image);
      Check(cv::imwrite(path.string(), image), "distinct input write failed");
    }
  EurocReader reader(input, mode);
  if (mode == StereoImageMode::kRawModel) {
    const StereoSequence mono(input, mode, true);
    for (bool enabled : {false, true}) {
      MonoSeedImages images(mono, 6, enabled, {});
      int last_requested = -1;
      for (const int id : {2, 3, 4, 1, 3, 2, 5}) {
        const auto image = images.Read(id);
        last_requested = std::max(last_requested, id);
        Check(images.last_requested() == last_requested,
              "Seed lookahead counted a speculative read or forgot a later observation");
        Check(image.right.empty() &&
                  cv::norm(image.left, mono.Read(id).left, cv::NORM_INF) == 0,
              "Seed cache changed the mono image or read the right camera");
      }
      Check(images.hits() == (enabled ? 2u : 0u),
            "Seed lookback lost a cached image or consumed the next one");
    }
  }
  std::vector<StereoImages> expected;
  for (int id = 0; id < 6; ++id) expected.push_back(reader.Read(id));
  for (bool profile : {true, false}) {
    const Path output = root / (profile ? "on" : "off");
    auto config = Config(mode, 3, profile);
    config.save_map = mode == StereoImageMode::kRectified && profile;
    int seen = 0;
    const auto main_thread = std::this_thread::get_id();
    PipelineHooks hooks;
    hooks.frame = [&](const auto& images, const auto& frames, const auto&,
                      const auto&, const auto&) {
      Check(
          std::this_thread::get_id() == main_thread && frames.back().id == seen,
          "input moved callbacks or changed frame ordering");
      Same(images, expected.at(seen++));
    };
    hooks.finished = [&](const auto&, const auto&, const auto&) {
      Counts(output, 0, 3, 3, 3);
    };
    ProcessEuroc(input, output, config, hooks);
    Check(seen == 3, "online input skipped frames");
    auto json = Summary(output);
    Check(std::string(json["image_mode"]) ==
              (mode == StereoImageMode::kRawModel ? "raw" : "rectified"),
          "summary image mode incorrect");
    Check(std::filesystem::exists(output / "image_input.csv") == profile,
          "input CSV ignored profiling toggle");
    if (profile) {
      const auto rows = Csv(output / "image_input.csv");
      const auto stages = Csv(output / "frontend_stages.csv");
      Check(rows.size() == 4 && stages.size() == 4 &&
                rows[0] == std::vector<std::string>{"frame", "source_read_ms",
                                                    "acquire_wait_ms",
                                                    "queue_depth"},
            "input CSV schema or live row count incorrect");
      double source_sum = 0, wait_sum = 0;
      for (int id = 0; id < 3; ++id) {
        const auto& row = rows[id + 1];
        Check(row.size() == 4 && std::stoi(row[0]) == id &&
                  std::stoi(row[3]) >= 0 && std::stoi(row[3]) < 3,
              "input CSV ID or depth incorrect");
        const double source = std::stod(row[1]), wait = std::stod(row[2]);
        Check(source >= 0 && wait >= 0 &&
                  std::stod(stages[id + 1][1]) + 1e-7 >= wait &&
                  std::stod(stages[id + 1].back()) + 1e-7 >=
                      std::stod(stages[id + 1][1]),
              "input acquisition escaped frontend read/total accounting");
        source_sum += source;
        wait_sum += wait;
      }
      Check(
          std::abs(source_sum - double(json["source_read_total_ms"])) < 1e-6 &&
              std::abs(wait_sum - double(json["acquire_wait_total_ms"])) < 1e-6,
          "input summary discarded actual read/wait timing");
    }
    if (config.save_map) {
      config.map_input = output / "visual_map.bin";
      config.save_map = false;
      ProcessEuroc(input, root / "replay", config);
      Counts(root / "replay", 3, 3, 0, 0);
      Check(Csv(root / "replay/image_input.csv").size() == 1,
            "archive replay fabricated online input rows");
    }
  }
  Check(Csv(root / "on/trajectory.csv") == Csv(root / "off/trajectory.csv"),
        "profiling changed the deterministic BA-off trajectory");
  ProcessEuroc(input, root / "short", Config(mode, 1, false));
  Counts(root / "short", 0, 1, 1, 1);
}
// Real raw equidistant Reader conversion and exposure values must survive the
// handoff, including retained Mat buffers while later reads complete.
void ReaderIdentity(const Path& root) {
  keyframe_test::Fixture(root);
  for (int side = 0; side < 2; ++side) {
    const Path dir = root / (side ? "cam1" : "cam0");
    std::ifstream in(dir / "sensor.yaml");
    std::string yaml(std::istreambuf_iterator<char>(in), {});
    yaml.replace(yaml.find("radial-tangential"), 17, "equidistant");
    std::ofstream(dir / "sensor.yaml") << yaml;
    std::ofstream exposure(dir / "exposure.csv");
    exposure << "# response: linear\n";
    for (int id = 0; id < 6; ++id) {
      exposure << 1000000000LL + id * 50000000LL << ','
               << (side + 1) * (id + 1) * 1000000 << '\n';
      cv::Mat image(480, 640, CV_16UC1,
                    cv::Scalar((side + 1) * 10000 + id * 500 + 17));
      Check(cv::imwrite((dir / "data" / Name(id)).string(), image),
            "16-bit fixture write failed");
    }
  }
  EurocReader reader(root, StereoImageMode::kRawModel);
  std::vector<StereoImages> expected;
  for (int id = 0; id < 6; ++id) expected.push_back(reader.Read(id));
  StereoImagePrefetcher stream(0, 6, 2,
                               [&](int id) { return reader.Read(id); });
  std::vector<StereoImages> retained;
  for (int id = 0; id < 6; ++id) {
    auto prepared = stream.Next(id);
    Same(prepared.images, expected[id]);
    Check(prepared.images.left.at<unsigned char>(0, 0) ==
                  ((10000 + id * 500 + 17) >> 8) &&
              std::abs(prepared.images.left_exposure_seconds -
                       (id + 1) * .001) < 1e-12 &&
              std::abs(prepared.images.right_exposure_seconds -
                       (id + 1) * .002) < 1e-12,
          "raw handoff changed 16-bit conversion/exposure");
    retained.push_back(prepared.images);
  }
  stream.Stop();
  for (int id = 0; id < 6; ++id) Same(retained[id], reader.Read(id));
}
void Abort(const Path& root, bool missing) {
  keyframe_test::Fixture(root / "input");
  if (missing) std::filesystem::remove(root / "input/cam1/data" / Name(2));
  int seen = 0;
  PipelineHooks hooks;
  hooks.frame = [&](const auto&, const auto&, const auto&, const auto&,
                    const auto&) { ++seen; };
  hooks.cancel_checkpoint = [&] {
    if (!missing && seen == 1) throw std::runtime_error("test cancellation");
  };
  bool failed = false;
  try {
    ProcessEuroc(root / "input", root / "output",
                 Config(StereoImageMode::kRectified, 3, true), hooks);
  } catch (const std::runtime_error& e) {
    failed = std::string(e.what()).find(missing ? "frame 2" : "cancellation") !=
             std::string::npos;
  }
  Check(failed && seen == (missing ? 2 : 1),
        "future read failure/cancellation changed valid frame delivery");
  auto json = Summary(root / "output");
  Check(int(json["consumed_count"]) == seen &&
            int(json["read_count"]) >= seen && int(json["read_count"]) <= 3 &&
            (!missing || int(json["read_count"]) == 3),
        "aborted input did not preserve completed attempt counts");
}
}  // namespace
int main(int argc, char** argv) {
  try {
    Check(argc == 2, "root required");
    const Path root = argv[1];
    std::filesystem::remove_all(root);
    Pipeline(root / "rectified", StereoImageMode::kRectified);
    Pipeline(root / "raw", StereoImageMode::kRawModel);
    ReaderIdentity(root / "raw16");
    Abort(root / "missing", true);
    Abort(root / "cancelled", false);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
