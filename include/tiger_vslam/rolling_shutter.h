#ifndef TIGER_VSLAM_ROLLING_SHUTTER_H_
#define TIGER_VSLAM_ROLLING_SHUTTER_H_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <filesystem>
#include <opencv2/core.hpp>
#include <optional>
#include <vector>

#include "tiger_vslam/camera_model.h"

namespace keyframe {
// Observation-domain rolling-shutter model, ported from the batch SFM
// pipeline (rs/rs_correct.py). Rows of a CMOS sensor are exposed top to
// bottom: row v is exposed tau * (v - c_y) later than the principal-point row.
// The image content seen at row v is rotated by exp(-[omega]x * dt) with
// respect to the optical-centre row, where omega is the camera-frame angular
// velocity:
//
//     b_obs(v) = exp(-[theta(v)]x) b_ref
//     b_ref    = exp(+[theta(v)]x) b_obs
//     theta(v) = integral_{t_center}^{t_center + tau*(v - c_y)} omega(s) ds
//
// Correcting the images to the optical-centre row makes every downstream
// geometric step (KLT tracking, triangulation, BA) consistent with a global
// shutter camera at the optical-centre time, while raw pixel coordinates stay
// unchanged across the pipeline.
struct RollingShutterSpec {
  double left_row_delay_s = 0;
  double right_row_delay_s = 0;
  // Offset from the frame timestamp to the optical-centre exposure time.
  double left_time_offset_s = 0;
  double right_time_offset_s = 0;
  std::filesystem::path imu_csv;
  Eigen::Matrix4d body_from_imu = Eigen::Matrix4d::Identity();
  Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();

  bool valid() const { return !imu_csv.empty() && left_row_delay_s > 0; }
};

struct RollingShutterOptions {
  bool enabled = false;
  std::optional<double> row_delay_s;
  std::optional<double> time_offset_s;
};

class RollingShutterModel {
 public:
  // `left` / `right` models must outlive this object (owned by the
  // StereoModelContext of the owning StereoSequence). `right` may be null for
  // a monocular rig.
  RollingShutterModel(const RollingShutterSpec& spec, const CameraModel& left,
                      const CameraModel* right,
                      const Eigen::Matrix4d& body_from_left,
                      const Eigen::Matrix4d& body_from_right);

  bool hasRight() const { return right_ != nullptr; }
  bool hasLeft() const { return true; }
  double rowDelay(int side) const { return row_delay_[side]; }
  double timeOffset(int side) const { return time_offset_[side]; }
  int64_t firstTimestampNs() const { return first_ns_; }
  int64_t lastTimestampNs() const { return last_ns_; }
  size_t imuSamples() const { return times_.size(); }

  // Camera-frame angular velocity (rad/s) at the frame optical-centre time.
  Eigen::Vector3d Omega(int side, int64_t timestamp_ns) const;

  // Warp a raw sensor image to the global-shutter image of the optical-centre
  // row. Returns true and writes `out` when the correction is non-negligible;
  // otherwise returns false and leaves `out` untouched.
  bool CorrectImage(int side, int64_t timestamp_ns, const cv::Mat& raw,
                    cv::Mat& out) const;

  // Maximum pixel displacement over the image at this frame (diagnostics).
  double MaxPixelShift(int side, int64_t timestamp_ns) const;

 private:
  Eigen::Vector3d Cumulative(int side, double t) const;
  Eigen::Vector3d OmegaAt(int side, double t) const;
  double CenterTime(int side, int64_t timestamp_ns) const;

  const CameraModel* left_ = nullptr;
  const CameraModel* right_ = nullptr;
  double cy_[2] = {0, 0};
  double row_delay_[2] = {0, 0};
  double time_offset_[2] = {0, 0};
  int64_t t0_ns_ = 0;
  int64_t first_ns_ = 0;
  int64_t last_ns_ = 0;
  std::vector<double> times_;                   // seconds relative to t0_ns_
  std::vector<Eigen::Vector3d> omega_[2];       // camera-frame rad/s
  std::vector<Eigen::Vector3d> cumulative_[2];  // trapezoid integral
};
}  // namespace keyframe
#endif  // TIGER_VSLAM_ROLLING_SHUTTER_H_
