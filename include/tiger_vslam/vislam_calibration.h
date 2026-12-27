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
  bool stationary = false;
  Vector3 gravity_local = Vector3::Zero();
  // Only a verified departure from rest supplies the velocity of the
  // first tracked pose. It may already be moving after triangulation.
  std::optional<Vector3> initial_velocity;
  // Earliest metric exposure. Batch initialization may only change the
  // visual scale of the preceding, unaligned monocular map.
  std::optional<int64_t> mono_alignment_ns;
  // Set only on the final seed when all ground intervals can be relinearized.
  std::optional<double> batch_ground_height;
};

// Only final BA retains stationary detections and cross-visit measurements.
// Neither marginalized priors nor optimized trajectory poses enter this solve.
struct BatchSeed {
  Calibration calibration;
  std::vector<StationaryWindow> stationary;
  std::vector<StereoPoseGraphEdge> loops;
};

// Metric camera poses in the current gravity frame. Refine tilt and
// accelerometer bias with fixed rig and clock. Monocular VI can also recover
// a scale correction from excited motion with a separate validation interval.
std::optional<Vector3> RefineGravity(
    const std::vector<StereoFrame>& poses, const ImuData& imu,
    const StereoConfig& config, Calibration& calibration,
    const Matrix3& gyro_response = Matrix3::Identity());

// Displacement after profiling out gravity, velocity and observable biases.
// Report the uncommitted candidate as well, including weak-motion trials.
struct ScaleDiagnostics {
  double candidate = 0.;
  double residual_m = 0., excitation_m = 0., required_m = 0.;
  double gravity_norm = 0., accel_bias_norm = 0.;
  int accel_rank = 0;
};

// The short monocular fit uses the calibrated clock and rig. It estimates
// gyro bias first and propagates attitude for the displacement fit.
enum class CalibrationMode { kMonocular, kStereo, kMonocularShort };
// Stereo baseline already fixes the metric scale. This many metric poses are
// enough to initialize gyro bias, gravity, velocity and observable bias.
constexpr size_t kStereoStartupFrames = 15;

// All poses are working camera poses T_CM in one continuous visual frame.
// Consume a bounded startup batch once, before constructing a marginal prior.
std::optional<Calibration> Calibrate(
    const std::vector<StereoFrame>& poses, const ImuData& imu,
    const StereoConfig& config, const CameraPose& nominal,
    CalibrationMode mode = CalibrationMode::kMonocular,
    ScaleDiagnostics* diagnostics = nullptr);
}  // namespace keyframe::inertial
#endif
