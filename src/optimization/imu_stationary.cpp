#include "tiger_vslam/imu_stationary.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <set>
#include <unordered_map>
namespace keyframe {
bool StationaryEvidence(const std::vector<StereoFrame>& frames,
                        const std::vector<ImuSample>& samples, cv::Size size,
                        StationaryWindow& result) {
  if (frames.size() < 15 || samples.size() < 150 || size.width <= 0 ||
      size.height <= 0 ||
      frames.back().timestamp - frames.front().timestamp < 1000000000 ||
      samples.front().timestamp != frames.front().timestamp ||
      samples.back().timestamp != frames.back().timestamp)
    return false;
  std::unordered_map<int, cv::Point2f> reference;
  for (const auto& feature : frames.front().observations) {
    if (!std::isfinite(feature.pixel.x) || !std::isfinite(feature.pixel.y) ||
        feature.pixel.x < 0 || feature.pixel.y < 0 ||
        feature.pixel.x >= size.width || feature.pixel.y >= size.height)
      return false;
    if (!reference.emplace(feature.point, feature.pixel).second) return false;
  }
  std::unordered_map<int, double> maximum;
  for (const auto& item : reference) maximum[item.first] = 0;
  size_t still_ground = 0;
  Eigen::Vector2d ground_displacement = Eigen::Vector2d::Zero();
  double ground_seconds = 0.;
  for (size_t i = 1; i < frames.size(); ++i) {
    const int64_t dt = frames[i].timestamp - frames[i - 1].timestamp;
    if (dt <= 0 || dt > 100000000) return false;
    if (const auto& near = frames[i].ground_velocity) {
      // A distant skyline can look static during uniform translation.
      // Motion of the nearby road vetoes that hypothesis.
      const double speed = near->metres_per_second.norm();
      if (!std::isfinite(speed) || speed > .08) return false;
      if (near->sigma > 0 && near->sigma <= .05) {
        ground_displacement += near->metres_per_second * (dt * 1.e-9);
        ground_seconds += dt * 1.e-9;
        if (StillGround(*near)) ++still_ground;
      }
    }
    std::set<int> present;
    for (const auto& feature : frames[i].observations) {
      const auto it = reference.find(feature.point);
      if (it == reference.end()) continue;
      if (!std::isfinite(feature.pixel.x) || !std::isfinite(feature.pixel.y) ||
          !present.insert(feature.point).second)
        return false;
      auto found = maximum.find(feature.point);
      if (found != maximum.end())
        found->second =
            std::max(found->second, cv::norm(feature.pixel - it->second));
    }
    for (auto it = maximum.begin(); it != maximum.end();)
      if (!present.count(it->first))
        it = maximum.erase(it);
      else
        ++it;
  }
  // Sustained creep can stay under every individual flow threshold.
  // Check the signed integral before accepting subpixel vibration.
  const double span = (frames.back().timestamp - frames.front().timestamp) * 1.e-9;
  const bool covered = ground_seconds >= .8 * span;
  if (covered && ground_displacement.norm() > .006 * ground_seconds) return false;
  const bool near_still = covered && 5 * still_ground >= 4 * (frames.size() - 1);
  if (maximum.size() < (near_still ? 40u : 80u)) return false;
  std::vector<double> displacements;
  std::set<int> cells;
  double min_x = size.width, min_y = size.height, max_x = 0, max_y = 0;
  for (const auto& item : maximum) {
    const auto pixel = reference.at(item.first);
    displacements.push_back(item.second);
    cells.insert(static_cast<int>(pixel.y * 3 / size.height) * 4 +
                 static_cast<int>(pixel.x * 4 / size.width));
    min_x = std::min(min_x, double(pixel.x));
    max_x = std::max(max_x, double(pixel.x));
    min_y = std::min(min_y, double(pixel.y));
    max_y = std::max(max_y, double(pixel.y));
  }
  std::sort(displacements.begin(), displacements.end());
  result.median = displacements[displacements.size() / 2];
  result.p95 =
      displacements[static_cast<size_t>(.95 * (displacements.size() - 1))];
  if (result.median > (near_still ? .40 : .10) ||
      result.p95 > (near_still ? .75 : .25) || cells.size() < 4 ||
      max_x - min_x < .25 * size.width || max_y - min_y < .15 * size.height)
    return false;
  Vector3 gyro = Vector3::Zero(), acceleration = Vector3::Zero();
  for (size_t i = 0; i < samples.size(); ++i) {
    if (!samples[i].gyro.allFinite() || !samples[i].acceleration.allFinite() ||
        (i && !samples[i].Follows(samples[i - 1].timestamp)))
      return false;
    gyro += samples[i].gyro;
    acceleration += samples[i].acceleration;
  }
  gyro /= samples.size();
  acceleration /= samples.size();
  if (acceleration.norm() < 8 || acceleration.norm() > 11) return false;
  Vector3 gyro_variance = Vector3::Zero(),
          acceleration_variance = Vector3::Zero();
  for (const auto& sample : samples) {
    gyro_variance += (sample.gyro - gyro).array().square().matrix();
    acceleration_variance +=
        (sample.acceleration - acceleration).array().square().matrix();
  }
  result.gyro_std = (gyro_variance / (samples.size() - 1)).array().sqrt();
  result.acceleration_std =
      (acceleration_variance / (samples.size() - 1)).array().sqrt();
  if (result.gyro_std.maxCoeff() > .006 ||
      result.acceleration_std.maxCoeff() > .10)
    return false;
  result.begin = frames.front().timestamp;
  result.end = frames.back().timestamp;
  result.features = static_cast<int>(maximum.size());
  result.cells = static_cast<int>(cells.size());
  result.gyro_mean = gyro;
  return true;
}
std::vector<StationaryWindow> DetectStationary(
    const std::vector<StereoFrame>& frames, const ImuData& imu, cv::Size size) {
  std::vector<StationaryWindow> result;
  for (size_t begin = 0; begin < frames.size();) {
    size_t end = begin + 1;
    while (end < frames.size() &&
           frames[end].timestamp - frames[begin].timestamp < 2000000000)
      ++end;
    if (end == frames.size()) break;
    StationaryWindow window;
    if (StationaryEvidence(
            {frames.begin() + begin, frames.begin() + end + 1},
            imu.Between(frames[begin].timestamp, frames[end].timestamp), size,
            window)) {
      result.push_back(window);
      begin = end + 1;
    } else {
      const int64_t next = frames[begin].timestamp + 500000000;
      while (begin < frames.size() && frames[begin].timestamp < next) ++begin;
    }
  }
  return result;
}
void WriteStationary(const std::filesystem::path& path,
                     const std::vector<StationaryWindow>& windows) {
  std::ofstream stream(path);
  if (!stream) throw std::runtime_error("Cannot write stationary diagnostics");
  stream << "begin_ns,end_ns,features,cells,max_displacement_median,max_"
            "displacement_p95,"
            "bgx,bgy,bgz,gyro_std_x,gyro_std_y,gyro_std_z,accel_std_x,accel_"
            "std_y,accel_std_z\n"
         << std::setprecision(16);
  for (const auto& window : windows) {
    stream << window.begin << ',' << window.end << ',' << window.features << ','
           << window.cells << ',' << window.median << ',' << window.p95;
    for (const auto& v :
         {window.gyro_mean, window.gyro_std, window.acceleration_std})
      for (int k = 0; k < 3; ++k) stream << ',' << v[k];
    stream << '\n';
  }
}
}  // namespace keyframe
