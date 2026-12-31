#ifndef TIGER_VSLAM_ROLLING_SHUTTER_H_
#define TIGER_VSLAM_ROLLING_SHUTTER_H_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <unordered_map>
#include <opencv2/core.hpp>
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
  // Optional cam0 pair key -> actual cam1 frame time (before centre offset).
  std::unordered_map<int64_t, int64_t> right_capture_ns;
  Eigen::Matrix4d body_from_imu = Eigen::Matrix4d::Identity();
  Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
};

// The physical rig supplies the projection and row geometry. The integrated
// rotations are in the working left camera frame, also used for track rays.
class StereoSequence;
class StereoModelContext;
class StereoCameraRig;
class GyroRotation;
struct StereoConfig;

void ReadCaptureTimes(const std::filesystem::path& path,
                      const std::vector<int64_t>& pairs, RollingShutterSpec& spec);
RollingShutterSpec ReadRollingShutterSpec(const StereoSequence& source,
                                          const std::filesystem::path& dataset,
                                          const StereoConfig& config);
std::shared_ptr<GyroRotation> LoadFrontendGyro(
    const StereoSequence& source, const std::filesystem::path& dataset,
    const RollingShutterSpec& spec);

class RollingShutterModel {
 public:
  RollingShutterModel(const RollingShutterSpec& spec,
                      const StereoModelContext& physical,
                      const StereoModelContext& working,
                      std::shared_ptr<const GyroRotation> gyro);
  // Leave both sides untouched if any part of the readout lacks IMU data.
  bool Covered(int64_t stamp) const;
  void Correct(int side, int64_t stamp, cv::Mat& image, cv::Mat& mask) const;
  void WriteSummary(const std::filesystem::path& output,
                    const std::vector<int64_t>& timestamps) const;

 private:
  struct Sensor {
    double cy, delay, offset;
    Eigen::Matrix3d working_from_sensor;
    int64_t Time(int64_t stamp, double row) const;
  };
  int64_t CaptureTime(int side, int64_t stamp) const;
  int64_t ReferenceTime(int64_t stamp) const;
  double PixelShift(int side, int64_t stamp) const;
  const CameraModel& CameraAt(int side) const;
  std::shared_ptr<const StereoCameraRig> rig_;
  std::shared_ptr<const GyroRotation> gyro_;
  std::vector<Sensor> sensors_;
  std::unordered_map<int64_t, int64_t> right_capture_ns_;
};
}  // namespace keyframe
#endif
