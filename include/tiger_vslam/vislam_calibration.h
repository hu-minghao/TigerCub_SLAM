#ifndef TIGER_VSLAM_VISLAM_CALIBRATION_H_
#define TIGER_VSLAM_VISLAM_CALIBRATION_H_

#include "tiger_vslam/vislam_window.h"

namespace keyframe::inertial {
struct Calibration {
  CameraPose body_from_camera;
  double scale = 1;  // metres per visual map unit
  bool scale_observable = false;
  int64_t offset_ns = 0;
  Bias bias = Bias::Zero();
  bool offset_observable = false;
  bool rotation_observable = false;
  bool translation_observable = false;
  bool acceleration_observable = false;
};

// Only the optional final BA retains accepted zero-velocity timestamps.
// No marginalized factors enter this independent solve.
struct BatchSeed {
  Calibration calibration;
  std::vector<StationaryWindow> stationary;
};

// Metric camera poses in the current gravity frame. Refine only tilt and
// accelerometer bias after sufficient rotation, keeping rig and clock fixed.
std::optional<Vector3> RefineGravity(const std::vector<StereoFrame>& poses,
                                     const ImuData& imu,
                                     const StereoConfig& config,
                                     Calibration& calibration);

// All poses are working camera poses T_CM in one continuous visual frame.
// Consume a bounded startup batch once, before constructing a marginal prior.
std::optional<Calibration> Calibrate(const std::vector<StereoFrame>& poses,
                                     const ImuData& imu,
                                     const StereoConfig& config,
                                     const CameraPose& nominal);
}  // namespace keyframe::inertial
#endif
