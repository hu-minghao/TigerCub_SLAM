#include <yaml-cpp/yaml.h>

#include <charconv>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "tiger_vslam/gnss_replay.h"
#include "tiger_vslam/stereo_pipeline_config.h"

namespace {
using namespace keyframe;
using Path = std::filesystem::path;

std::vector<std::string> Columns(const std::string& line) {
  std::istringstream csv(line);
  std::vector<std::string> fields;
  for (std::string field; std::getline(csv, field, ',');)
    fields.push_back(std::move(field));
  return fields;
}

bool Run(GnssMode mode, const Path& sensor, const Path& input,
         const Path& output, std::optional<bool> estimate_arm) {
  if (mode == GnssMode::kOff) throw std::invalid_argument("Select fix or raw");
  if (std::filesystem::exists(output))
    throw std::invalid_argument("Output already exists");
  const auto manifest = YAML::LoadFile((input / "run.json").string());
  for (const auto* flag :
       {"online_vislam", "metric_scale", "gravity_aligned", "completed"})
    if (!manifest[flag] || !manifest[flag].as<bool>())
      throw std::invalid_argument(
          "Expected completed metric, gravity-aligned VI run");
  if (manifest["odometry_gravity_aligned"] &&
      !manifest["odometry_gravity_aligned"].as<bool>())
    throw std::invalid_argument(
        "Legacy camera axes in online_poses.csv. Enable gravity_aligned_odometry");
  std::ifstream stream(input / "online_poses.csv");
  std::string line;
  if (!std::getline(stream, line))
    throw std::runtime_error("Missing online_poses.csv");
  std::unordered_map<std::string, size_t> header;
  for (const auto& field : Columns(line))
    if (!header.emplace(field, header.size()).second)
      throw std::invalid_argument("Duplicate trajectory column");
  GnssReplay::Check(sensor, mode, estimate_arm);
  GnssReplay replay(sensor, output, mode, {}, estimate_arm);
  size_t count = 0;
  while (std::getline(stream, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const auto row = Columns(line);
    if (row.size() != header.size())
      throw std::invalid_argument("Malformed online_poses.csv");
    const auto& t = row.at(header.at("timestamp_ns"));
    int64_t stamp = 0;
    const auto end = t.data() + t.size();
    const auto parsed = std::from_chars(t.data(), end, stamp);
    if (parsed.ptr != end || parsed.ec != std::errc())
      throw std::invalid_argument("Invalid timestamp");
    const auto read = [&](const std::string& field) {
      const auto& text = row.at(header.at("odom_from_body_" + field));
      size_t n = 0;
      const double value = std::stod(text, &n);
      if (n != text.size() || !std::isfinite(value))
        throw std::invalid_argument("Invalid pose");
      return value;
    };
    Eigen::Quaterniond q(read("qw"), read("qx"), read("qy"), read("qz"));
    if (std::abs(q.norm() - 1.) > 1.e-4)
      throw std::invalid_argument("Non-unit quaternion");
    CameraPose pose{q.normalized().toRotationMatrix(),
                    {read("tx"), read("ty"), read("tz")}};
    replay.Advance(stamp, pose);
    ++count;
  }
  if (!stream.eof() || !count)
    throw std::runtime_error("Cannot read online poses");
  return replay.Finish();
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5 && argc != 6) {
      std::cerr << "Usage: tiger_gnss_replay fix|raw SENSOR_DIR VIO_RUN "
                   "NEW_OUTPUT_DIR [--estimate-gnss-extrinsic|--fixed-gnss-extrinsic]\n";
      return 2;
    }
    std::optional<bool> estimate_arm;
    if (argc == 6) {
      const std::string option(argv[5]);
      if (option != "--estimate-gnss-extrinsic" && option != "--fixed-gnss-extrinsic")
        throw std::invalid_argument("Unknown GNSS replay option " + option);
      estimate_arm = option == "--estimate-gnss-extrinsic";
    }
    return Run(ParseGnssMode(argv[1]), argv[2], argv[3], argv[4], estimate_arm)
               ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "GNSS replay failed: " << e.what() << '\n';
    return 2;
  }
}
