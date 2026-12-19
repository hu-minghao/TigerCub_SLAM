#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "tiger_vslam/imu.h"

namespace keyframe {
ImuData::ImuData(const std::filesystem::path& dataset) {
  std::ifstream calibration(dataset / "imu0/sensor.yaml");
  if (!calibration) throw std::runtime_error("Missing raw IMU calibration");
  const std::string text((std::istreambuf_iterator<char>(calibration)), {});
  const auto key = text.find("T_BS:");
  const auto begin = text.find('[', key), end = text.find(']', begin);
  if (key == std::string::npos || end == std::string::npos)
    throw std::runtime_error("Missing IMU/body extrinsic calibration");
  auto array = text.substr(begin + 1, end - begin - 1);
  std::replace(array.begin(), array.end(), ',', ' ');
  std::istringstream extrinsic(array);
  Eigen::Matrix4d body_from_imu;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      if (!(extrinsic >> body_from_imu(r, c)))
        throw std::runtime_error("Invalid IMU/body extrinsic calibration");
  if (!body_from_imu.allFinite() ||
      (body_from_imu - Eigen::Matrix4d::Identity()).norm() > 1e-8)
    throw std::runtime_error(
        "Inertial mode requires IMU-origin body coordinates");
  std::unordered_map<std::string, double> values;
  std::istringstream calibration_lines(text);
  for (std::string line; std::getline(calibration_lines, line);) {
    const auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::istringstream stream(line.substr(colon + 1));
    double number;
    if (stream >> number) values[line.substr(0, colon)] = number;
  }
  noise_ = {values.at("gyroscope_noise_density"),
            values.at("accelerometer_noise_density"),
            values.at("gyroscope_random_walk"),
            values.at("accelerometer_random_walk")};
  if (noise_.gyro <= 0 || noise_.acceleration <= 0 || noise_.gyro_walk <= 0 ||
      noise_.acceleration_walk <= 0)
    throw std::runtime_error("Invalid IMU noise calibration");
  std::ifstream stream(dataset / "imu0/data.csv");
  if (!stream) throw std::runtime_error("Missing raw IMU measurements");
  for (std::string line; std::getline(stream, line);) {
    if (line.empty() || line[0] == '#') continue;
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    ImuSample sample;
    if (!(row >> sample.timestamp >> sample.gyro.x() >> sample.gyro.y() >>
          sample.gyro.z() >> sample.acceleration.x() >>
          sample.acceleration.y() >> sample.acceleration.z()) ||
        !sample.gyro.allFinite() || !sample.acceleration.allFinite() ||
        (!samples_.empty() && sample.timestamp <= samples_.back().timestamp))
      throw std::runtime_error("Invalid or unordered IMU measurement");
    samples_.push_back(sample);
  }
  if (samples_.size() < 2)
    throw std::runtime_error("Insufficient IMU measurements");
}
void ImuData::ScaleNoise(double factor) {
  if (!std::isfinite(factor) || factor <= 0)
    throw std::invalid_argument("Invalid IMU noise scale");
  noise_.acceleration *= factor;
}

void ImuData::ScaleNoise(const StereoConfig& config) {
  ScaleNoise(config.imu_noise_scale);
  noise_.gyro *= config.gyro_noise_scale;
  noise_.gyro_walk *= config.gyro_walk_scale;
  noise_.acceleration_walk *= config.accel_walk_scale;
  for (double v : {noise_.gyro, noise_.acceleration, noise_.gyro_walk,
                   noise_.acceleration_walk})
    if (!std::isfinite(v) || v <= 0)
      throw std::invalid_argument("Invalid scaled IMU noise");
}

ImuSample ImuData::Interpolate(int64_t timestamp) const {
  if (timestamp < samples_.front().timestamp ||
      timestamp > samples_.back().timestamp)
    throw std::runtime_error("IMU does not cover image timestamps");
  const auto b = std::lower_bound(
      samples_.begin(), samples_.end(), timestamp,
      [](const ImuSample& a, int64_t t) { return a.timestamp < t; });
  if (b->timestamp == timestamp) return *b;
  const auto a = b - 1;
  if (b->timestamp - a->timestamp > 20000000)
    throw std::runtime_error("IMU gap at image timestamp");
  const double fraction =
      double(timestamp - a->timestamp) / (b->timestamp - a->timestamp);
  return {timestamp, a->gyro + fraction * (b->gyro - a->gyro),
          a->acceleration + fraction * (b->acceleration - a->acceleration), true};
}
std::vector<ImuSample> ImuData::Between(int64_t begin, int64_t end) const {
  if (end <= begin)
    throw std::runtime_error("Invalid IMU integration interval");
  std::vector<ImuSample> result{Interpolate(begin)};
  auto it = std::upper_bound(
      samples_.begin(), samples_.end(), begin,
      [](int64_t t, const ImuSample& a) { return t < a.timestamp; });
  for (; it != samples_.end() && it->timestamp < end; ++it)
    result.push_back(*it);
  result.push_back(Interpolate(end));
  return result;
}
}  // namespace keyframe
