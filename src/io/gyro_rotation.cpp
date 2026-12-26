#include "tiger_vslam/gyro_rotation.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "tiger_vslam/imu.h"

namespace keyframe {
namespace {
constexpr int64_t kMaxGapNs = 20000000;  // Same as ImuData::Interpolate.
}  // namespace

GyroRotation::GyroRotation(const std::vector<ImuSample>& samples,
                           const Eigen::Matrix3d& camera_from_imu,
                           const Eigen::Vector3d& bias)
    : bias_(bias) {
  if (samples.size() < 2 || !bias.allFinite() || !camera_from_imu.allFinite() ||
      !(camera_from_imu.transpose() * camera_from_imu).isIdentity(1e-5) ||
      std::abs(camera_from_imu.determinant() - 1) > 1e-5)
    throw std::invalid_argument(
        "Invalid gyro rotation calibration or sample count");
  times_ns_.reserve(samples.size());
  rotation_.reserve(samples.size());
  segment_.reserve(samples.size());
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
  int segment = 0;
  for (size_t i = 0; i < samples.size(); ++i) {
    const auto& sample = samples[i];
    if (sample.timestamp < 0 || !sample.gyro.allFinite() ||
        (i && sample.timestamp <= samples[i - 1].timestamp))
      throw std::invalid_argument("Invalid or unordered gyro measurement");
    if (i) {
      const auto& prev = samples[i - 1];
      const int64_t dt = sample.timestamp - prev.timestamp;
      if (dt > kMaxGapNs) {
        ++segment;
      } else {
        const Vector3 step = camera_from_imu *
                             (.5 * (sample.gyro + prev.gyro) - bias) *
                             (dt * 1e-9);
        if (step.norm() > 1e-12)
          q = (q * Eigen::AngleAxisd(step.norm(), step.normalized()))
                  .normalized();
      }
    }
    times_ns_.push_back(sample.timestamp);
    rotation_.push_back(q);
    segment_.push_back(segment);
  }
}

bool GyroRotation::coversInterval(int64_t first, int64_t last) const {
  if (first > last || first < times_ns_.front() || last > times_ns_.back())
    return false;
  const auto a = std::upper_bound(times_ns_.begin(), times_ns_.end(), first);
  const auto b = std::lower_bound(times_ns_.begin(), times_ns_.end(), last);
  return segment_[a - times_ns_.begin() - 1] == segment_[b - times_ns_.begin()];
}

bool GyroRotation::rotationAtImuTime(int64_t time, Matrix3& rotation) const {
  if (time < times_ns_.front() || time > times_ns_.back()) return false;
  const auto it = std::lower_bound(times_ns_.begin(), times_ns_.end(), time);
  const size_t i = it - times_ns_.begin();
  if (*it == time) {
    rotation = rotation_[i].toRotationMatrix();
    return true;
  }
  if (segment_[i] != segment_[i - 1]) return false;
  const double f = double(time - times_ns_[i - 1]) / (*it - times_ns_[i - 1]);
  rotation = rotation_[i - 1].slerp(f, rotation_[i]).toRotationMatrix();
  return true;
}

bool GyroRotation::queryRotation(int64_t timestamp_ns, double delta_s,
                                 Matrix3& camera_to_world) const {
  return rotationAtImuTime(timestamp_ns + std::llround(delta_s * 1e9),
                           camera_to_world);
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
  double best_offset = 0, best_median = 180, worst_median = 0;
  std::vector<double> errors;
  errors.reserve(pairs.size());
  for (int step = -120; step <= 60; ++step) {
    const double delta = step * 0.0005;  // [-60 ms, +30 ms], 0.5 ms step
    errors.clear();
    bool covered = true;
    for (const auto& pair : pairs) {
      Eigen::Matrix3d r1, r2;
      const int64_t shift = std::llround(delta * 1e9);
      if (!coversInterval(pair.t1 + shift, pair.t2 + shift) ||
          !queryRotation(pair.t1, delta, r1) ||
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
    worst_median = std::max(worst_median, median);
    if (median < best_median) {
      best_median = median;
      best_offset = delta;
    }
  }
  // Constant-rate motion does not constrain a time shift.
  if (best_median >= 1. || worst_median - best_median < .02) return result;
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

}  // namespace keyframe
