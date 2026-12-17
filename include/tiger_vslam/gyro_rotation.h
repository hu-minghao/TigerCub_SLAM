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

class GyroRotation {
 public:
  // Constant shift added to image timestamps to land on the IMU time axis
  // (frame timestamps are MIPI-done / end-of-exposure, ~17-23 ms after the
  // optical-centre exposure time on the SenseHub data).
  double timeOffsetSeconds() const { return offset_s_; }
  void setTimeOffsetSeconds(double offset_s) { offset_s_ = offset_s; }
  bool covers(int64_t timestamp_ns) const {
    if (times_ns_.empty()) return false;
    const int64_t shifted =
        timestamp_ns + static_cast<int64_t>(std::llround(offset_s_ * 1e9));
    return shifted >= times_ns_.front() && shifted <= times_ns_.back();
  }
  // Camera-to-world rotation at time `timestamp_ns` (identity at first sample).
  bool rotationAt(int64_t timestamp_ns, Eigen::Matrix3d& camera_to_world) const;
  // Unit world ray: camera_to_world(timestamp) * bearing (bearing in cam0 frame).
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
  int biasSource() const { return bias_source_; }  // 0 zero, 1 static window
  // Scan a constant time offset that best aligns visual camera-to-world
  // rotations (timestamp_ns, R_c2w, in time order) with the gyro-integrated
  // relative rotations (mirrors sensehub-forge's ts_sync.scan_offset).
  GyroTimeOffsetEstimate EstimateTimeOffset(
      const std::vector<std::pair<int64_t, Eigen::Matrix3d>>& visual_c2w) const;

 private:
  friend std::shared_ptr<GyroRotation> LoadGyroRotation(
      const std::filesystem::path&, const Eigen::Matrix4d&);
  bool queryRotation(int64_t timestamp_ns, double delta_s,
                     Eigen::Matrix3d& camera_to_world) const;
  std::vector<int64_t> times_ns_;
  // Camera-frame angular velocity at each sample (rad/s).
  std::vector<Eigen::Vector3d> omega_;
  // Camera-to-world rotation at each sample (integrated from the first).
  std::vector<Eigen::Matrix3d> rotation_;
  Eigen::Vector3d bias_ = Eigen::Vector3d::Zero();
  int bias_source_ = 0;
  double offset_s_ = 0;
};

// Reads `dataset/imu0/data.csv` and `dataset/imu0/sensor.yaml` (T_BS maps IMU
// frame to body) and rotates the gyro into the cam0 frame using
// `body_from_cam0`. The optional `time_offset` scalar in cam0/sensor.yaml is
// used as the initial image->IMU time shift. Returns null when the dataset
// has no usable IMU.
std::shared_ptr<GyroRotation> LoadGyroRotation(
    const std::filesystem::path& dataset,
    const Eigen::Matrix4d& body_from_cam0);
}  // namespace keyframe
#endif  // TIGER_VSLAM_GYRO_ROTATION_H_
