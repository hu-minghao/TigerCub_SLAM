#pragma once

#include "tiger_vslam/vislam_calibration.h"

namespace keyframe::inertial {

// IMU timestamps, with the camera clock convention t_imu = t_cam + offset.
struct MonoRestStart {
  int64_t begin_ns = 0, end_ns = 0, offset_ns = 0;
  Vector3 gyro = Vector3::Zero(), acceleration = Vector3::Zero();
  bool clock_observed = false;
  double gyro_mean_variance = 0.;
  // Left perturbation in the IMU frame. A ground vehicle turning about z
  // cannot calibrate the rotation about that axis.
  std::optional<Vector3> mounting_tilt;
  Matrix3 CorrectRotation(const Matrix3& nominal) const {
    if (!mounting_tilt || mounting_tilt->squaredNorm() < 1.e-16) return nominal;
    return Eigen::AngleAxisd(mounting_tilt->norm(), mounting_tilt->normalized()) * nominal;
  }
};

struct ImageRate {
  int64_t begin_ns, end_ns;
  Vector3 angular_velocity;  // rad/s expressed in IMU axes
};

// Only a hypothesis until the front end also checks stationary pixels.
std::optional<MonoRestStart> StationaryPrefix(const ImuData& imu, int64_t first_ns,
                                             int64_t last_ns, int64_t offset_ns,
                                             double gravity_magnitude);
std::optional<int64_t> StartupClock(const ImuData& imu,
                                    const std::vector<ImageRate>& rates,
                                    int64_t nominal_ns);
std::optional<Vector3> StartupTilt(const ImuData& imu,
                                   const std::vector<ImageRate>& distant_rates,
                                   int64_t offset_ns, const Vector3& gyro_bias);
std::optional<size_t> RecentRestStart(const std::vector<StereoFrame>& poses);

// A confirmed zero velocity predates the first triangulated visual pose.
// Propagate it into that pose before estimating the visual scale.
std::optional<Calibration> AlignFromRest(
    const std::vector<StereoFrame>& poses, const ImuData& imu,
    const StereoConfig& config, const CameraPose& body_from_camera,
    const MonoRestStart& rest, ScaleDiagnostics& diagnostics);

}  // namespace keyframe::inertial
