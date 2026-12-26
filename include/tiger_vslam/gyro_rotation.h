#ifndef TIGER_VSLAM_GYRO_ROTATION_H_
#define TIGER_VSLAM_GYRO_ROTATION_H_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

namespace keyframe {
// Camera orientation integrated from the IMU gyroscope alone, independent of
// any visual pose estimate or map state. Used by the track-ray outlier filter
// as a rotation source that cannot be perturbed by asynchronous local BA
// (mirrors sensehub-forge's gyro-spline rotations in `initial_rotations`).
//
// World gauge: camera frame of the first IMU sample (identity). Only relative
// rotations matter for the world-ray angle residual, so no gravity alignment
// or absolute world frame is needed.
struct GyroTimeOffsetEstimate {
  bool valid = false;
  double offset_s = 0;      // image timestamp -> IMU time axis shift
  double median_deg = 180;  // median relative-rotation residual at offset_s
  int pairs = 0;
};

struct ImuSample;
class GyroRotation {
 public:
  GyroRotation(const std::vector<ImuSample>& samples,
               const Eigen::Matrix3d& camera_from_imu,
               const Eigen::Vector3d& bias = Eigen::Vector3d::Zero());
  // RS image loading is concurrent. These calls always use IMU timestamps
  // and never read the time shift calibrated by the tracking thread.
  bool rotationAtImuTime(int64_t timestamp_ns, Eigen::Matrix3d& rotation) const;
  bool coversInterval(int64_t first, int64_t last) const;
  // Only used by the temporal ray filter on the tracking thread.
  double timeOffsetSeconds() const { return offset_s_; }
  void setTimeOffsetSeconds(double offset_s) { offset_s_ = offset_s; }
  bool covers(int64_t timestamp_ns) const {
    Eigen::Matrix3d rotation;
    return rotationAt(timestamp_ns, rotation);
  }
  // Camera-to-world rotation at time `timestamp_ns` (identity at first sample).
  bool rotationAt(int64_t timestamp_ns, Eigen::Matrix3d& camera_to_world) const;
  // Unit world ray: camera_to_world(timestamp) * bearing (bearing in cam0
  // frame).
  bool worldRay(int64_t timestamp_ns, const Eigen::Vector3d& bearing,
                Eigen::Vector3d& ray) const;
  int64_t firstTimestampNs() const {
    return times_ns_.empty() ? 0 : times_ns_.front();
  }
  int64_t lastTimestampNs() const {
    return times_ns_.empty() ? 0 : times_ns_.back();
  }
  size_t samples() const { return times_ns_.size(); }
  const Eigen::Vector3d& gyroBias() const { return bias_; }
  // Scan a constant time offset that best aligns visual camera-to-world
  // rotations (timestamp_ns, R_c2w, in time order) with the gyro-integrated
  // relative rotations (mirrors sensehub-forge's ts_sync.scan_offset).
  GyroTimeOffsetEstimate EstimateTimeOffset(
      const std::vector<std::pair<int64_t, Eigen::Matrix3d>>& visual_c2w) const;

 private:
  bool queryRotation(int64_t timestamp_ns, double delta_s,
                     Eigen::Matrix3d& camera_to_world) const;
  std::vector<int64_t> times_ns_;
  std::vector<Eigen::Quaterniond> rotation_;
  std::vector<int> segment_;
  Eigen::Vector3d bias_ = Eigen::Vector3d::Zero();
  double offset_s_ = 0;
};
}  // namespace keyframe
#endif
