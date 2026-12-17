#include "tiger_vslam/gyro_rotation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>

namespace keyframe {
namespace {
bool ReadBracketArray(const std::filesystem::path& path, const std::string& key,
                      std::vector<double>& values) {
  std::ifstream stream(path);
  if (!stream) return false;
  std::string text((std::istreambuf_iterator<char>(stream)), {});
  const auto key_pos = text.find(key + ":");
  if (key_pos == std::string::npos) return false;
  const auto begin = text.find('[', key_pos), end = text.find(']', begin);
  if (begin == std::string::npos || end == std::string::npos) return false;
  std::string array = text.substr(begin + 1, end - begin - 1);
  std::replace(array.begin(), array.end(), ',', ' ');
  std::istringstream in(array);
  values.clear();
  for (double v; in >> v;) values.push_back(v);
  return !values.empty();
}

bool ReadScalar(const std::filesystem::path& path, const std::string& key,
                double& value) {
  std::ifstream stream(path);
  if (!stream) return false;
  for (std::string line; std::getline(stream, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const auto first = line.find_first_not_of(" \t");
    if (first == std::string::npos) continue;
    if (line.compare(first, key.size() + 1, key + ":") != 0) continue;
    std::istringstream in(line.substr(first + key.size() + 1));
    double parsed;
    if (in >> parsed && std::isfinite(parsed)) {
      value = parsed;
      return true;
    }
  }
  return false;
}

Eigen::Matrix3d RotationFromTransform(const std::vector<double>& t) {
  Eigen::Matrix4d m;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) m(r, c) = t[4 * r + c];
  return m.topLeftCorner<3, 3>();
}

struct GyroSample {
  int64_t timestamp_ns;
  Eigen::Vector3d omega_cam;
};

std::vector<GyroSample> ReadGyro(const std::filesystem::path& path,
                                 const Eigen::Matrix3d& cam0_from_imu) {
  std::ifstream stream(path);
  std::vector<GyroSample> samples;
  if (!stream) return samples;
  std::string line;
  while (std::getline(stream, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream row(line);
    std::string token;
    int column = 0;
    int64_t timestamp = 0;
    double wx = 0, wy = 0, wz = 0;
    bool ok = true;
    while (std::getline(row, token, ',')) {
      if (!token.empty() && token.back() == '\r') token.pop_back();
      try {
        if (column == 0)
          timestamp = std::stoll(token);
        else if (column == 1)
          wx = std::stod(token);
        else if (column == 2)
          wy = std::stod(token);
        else if (column == 3)
          wz = std::stod(token);
      } catch (const std::exception&) {
        ok = false;
        break;
      }
      ++column;
      if (column > 3) break;
    }
    if (!ok || column < 4) continue;
    if (!std::isfinite(wx) || !std::isfinite(wy) || !std::isfinite(wz))
      continue;
    if (!samples.empty() && timestamp <= samples.back().timestamp_ns) continue;
    samples.push_back(
        {timestamp, cam0_from_imu * Eigen::Vector3d(wx, wy, wz)});
  }
  return samples;
}

// A constant bias adds a consistent rotation-rate offset; estimate it from the
// quietest 1 s window when the gyro is clearly at rest there, else leave zero.
Eigen::Vector3d EstimateStaticBias(const std::vector<GyroSample>& samples) {
  const size_t window = static_cast<size_t>(std::llround(1.0 / 0.004));
  const size_t stride = std::max<size_t>(1, window / 2);
  if (samples.size() < window + 2) return Eigen::Vector3d::Zero();
  double best_variance = 1e18;
  Eigen::Vector3d best_mean = Eigen::Vector3d::Zero();
  for (size_t start = 0; start + window <= samples.size(); start += stride) {
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (size_t i = start; i < start + window; ++i) mean += samples[i].omega_cam;
    mean /= static_cast<double>(window);
    double variance = 0;
    for (size_t i = start; i < start + window; ++i) {
      const Eigen::Vector3d d = samples[i].omega_cam - mean;
      variance += d.squaredNorm();
    }
    variance /= static_cast<double>(window);
    if (variance < best_variance) {
      best_variance = variance;
      best_mean = mean;
    }
  }
  // Rest means |omega - bias| has std below ~0.02 rad/s and mean below 0.05.
  if (std::sqrt(best_variance) < 0.02 && best_mean.norm() < 0.05) return best_mean;
  return Eigen::Vector3d::Zero();
}
}  // namespace

bool GyroRotation::queryRotation(int64_t timestamp_ns, double delta_s,
                                 Eigen::Matrix3d& camera_to_world) const {
  if (times_ns_.empty()) return false;
  const int64_t shifted =
      timestamp_ns + static_cast<int64_t>(std::llround(delta_s * 1e9));
  if (shifted < times_ns_.front() || shifted > times_ns_.back()) return false;
  const auto it =
      std::upper_bound(times_ns_.begin(), times_ns_.end(), shifted);
  if (it == times_ns_.begin()) {
    camera_to_world = rotation_.front();
    return true;
  }
  const size_t index = static_cast<size_t>(it - times_ns_.begin());
  if (index >= times_ns_.size()) {
    camera_to_world = rotation_.back();
    return true;
  }
  const size_t a = index - 1, b = index;
  const double dt = static_cast<double>(times_ns_[b] - times_ns_[a]) * 1e-9;
  const double elapsed = static_cast<double>(shifted - times_ns_[a]) * 1e-9;
  const double f = dt > 0 ? elapsed / dt : 0.0;
  const Eigen::Vector3d omega = omega_[a] + f * (omega_[b] - omega_[a]);
  const Eigen::AngleAxisd step(omega.norm() * f * dt,
                               omega.norm() > 1e-12
                                   ? omega.normalized()
                                   : Eigen::Vector3d::UnitX());
  camera_to_world = rotation_[a] * step.toRotationMatrix();
  return true;
}

bool GyroRotation::rotationAt(int64_t timestamp_ns,
                              Eigen::Matrix3d& camera_to_world) const {
  return queryRotation(timestamp_ns, offset_s_, camera_to_world);
}

GyroTimeOffsetEstimate GyroRotation::EstimateTimeOffset(
    const std::vector<std::pair<int64_t, Eigen::Matrix3d>>& visual_c2w) const {
  GyroTimeOffsetEstimate result;
  struct Pair {
    int64_t t1, t2;
    Eigen::Matrix3d visual_rel;
  };
  std::vector<Pair> pairs;
  for (size_t i = 0; i < visual_c2w.size(); ++i)
    for (size_t j = i + 1; j < visual_c2w.size(); ++j) {
      const double span =
          static_cast<double>(visual_c2w[j].first - visual_c2w[i].first) * 1e-9;
      if (span < 0.04) continue;
      if (span > 0.16) break;
      // Rotation from camera i coordinates to camera j coordinates.
      const Eigen::Matrix3d rel =
          visual_c2w[j].second.transpose() * visual_c2w[i].second;
      const double angle = Eigen::AngleAxisd(rel).angle();
      if (!(std::isfinite(angle) && angle > 0.02)) continue;  // needs signal
      pairs.push_back({visual_c2w[i].first, visual_c2w[j].first, rel});
      break;
    }
  result.pairs = static_cast<int>(pairs.size());
  if (pairs.size() < 8) return result;
  double best_offset = 0, best_median = 180;
  std::vector<double> errors;
  errors.reserve(pairs.size());
  for (int step = -120; step <= 60; ++step) {
    const double delta = step * 0.0005;  // [-60 ms, +30 ms], 0.5 ms step
    errors.clear();
    bool covered = true;
    for (const auto& pair : pairs) {
      Eigen::Matrix3d r1, r2;
      if (!queryRotation(pair.t1, delta, r1) ||
          !queryRotation(pair.t2, delta, r2)) {
        covered = false;
        break;
      }
      const Eigen::Matrix3d gyro_rel = r2.transpose() * r1;
      const double err =
          Eigen::AngleAxisd(pair.visual_rel.transpose() * gyro_rel).angle();
      errors.push_back(err * 180.0 / std::acos(-1.0));
    }
    if (!covered || errors.empty()) continue;
    const size_t middle = errors.size() / 2;
    std::nth_element(errors.begin(), errors.begin() + middle, errors.end());
    const double median = errors[middle];
    if (median < best_median) {
      best_median = median;
      best_offset = delta;
    }
  }
  if (best_median >= 180) return result;
  result.valid = true;
  result.offset_s = best_offset;
  result.median_deg = best_median;
  return result;
}

bool GyroRotation::worldRay(int64_t timestamp_ns,
                            const Eigen::Vector3d& bearing,
                            Eigen::Vector3d& ray) const {
  Eigen::Matrix3d r;
  if (!rotationAt(timestamp_ns, r) || !bearing.allFinite()) return false;
  ray = r * bearing;
  const double norm = ray.norm();
  if (!(norm > 1e-9) || !ray.allFinite()) return false;
  ray /= norm;
  return true;
}

std::shared_ptr<GyroRotation> LoadGyroRotation(
    const std::filesystem::path& dataset,
    const Eigen::Matrix4d& body_from_cam0) {
  if (dataset.empty() || !body_from_cam0.allFinite()) return nullptr;
  const auto imu_dir = dataset / "imu0";
  if (!std::filesystem::exists(imu_dir / "data.csv")) return nullptr;
  std::vector<double> imu_tbs;
  if (!ReadBracketArray(imu_dir / "sensor.yaml", "T_BS", imu_tbs) ||
      imu_tbs.size() != 16)
    return nullptr;
  const Eigen::Matrix3d cam0_from_body =
      body_from_cam0.topLeftCorner<3, 3>().transpose();
  const Eigen::Matrix3d cam0_from_imu =
      cam0_from_body * RotationFromTransform(imu_tbs);
  auto samples = ReadGyro(imu_dir / "data.csv", cam0_from_imu);
  if (samples.size() < 2) return nullptr;
  auto rotation = std::make_shared<GyroRotation>();
  rotation->bias_ = EstimateStaticBias(samples);
  rotation->bias_source_ = rotation->bias_.squaredNorm() > 0 ? 1 : 0;
  double time_offset = 0;
  if (ReadScalar(dataset / "cam0" / "sensor.yaml", "time_offset", time_offset))
    rotation->offset_s_ = time_offset;
  rotation->times_ns_.reserve(samples.size());
  rotation->omega_.reserve(samples.size());
  rotation->rotation_.reserve(samples.size());
  Eigen::Matrix3d r = Eigen::Matrix3d::Identity();
  for (size_t i = 0; i < samples.size(); ++i) {
    const Eigen::Vector3d omega = samples[i].omega_cam - rotation->bias_;
    if (i > 0) {
      const double dt =
          static_cast<double>(samples[i].timestamp_ns -
                              samples[i - 1].timestamp_ns) *
          1e-9;
      // Trapezoidal rate over the interval; large gaps are capped so a data
      // dropout cannot rotate the whole frame wildly.
      const double step_dt = std::min(dt, 0.05);
      const Eigen::Vector3d mean =
          0.5 * (samples[i - 1].omega_cam - rotation->bias_ + omega);
      const double angle = mean.norm() * step_dt;
      if (angle > 1e-12) {
        const Eigen::AngleAxisd aa(angle, mean.normalized());
        r = r * aa.toRotationMatrix();
      }
    }
    rotation->times_ns_.push_back(samples[i].timestamp_ns);
    rotation->omega_.push_back(omega);
    rotation->rotation_.push_back(r);
  }
  return rotation;
}
}  // namespace keyframe
