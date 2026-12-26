#ifndef TIGER_VSLAM_VISLAM_STARTUP_RECOVERY_H_
#define TIGER_VSLAM_VISLAM_STARTUP_RECOVERY_H_

#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/vislam_calibration.h"

namespace keyframe::inertial {
CameraPose CameraFromState(const State& state, const Calibration& cal);

// Use the terminal estimate's clock, bias, gyro response, noise and geometry.
// This graph has its own observations and cannot publish online poses.
struct StartupInputs {
  const StereoSequence& reader;
  const StereoConfig& config;
  const Calibration& calibration;
  const ImuData& imu;
  const ImuNoise& noise;
  const StereoFactorFactory& factory;
  ObservationPublisher& publisher;
  const std::function<void()>& checkpoint;
  std::function<Preintegration(int64_t, int64_t, const Bias&)> integrate;
};

size_t RecoverMonocularStartup(const StartupInputs& input,
                               const std::filesystem::path& output,
                               const std::vector<StereoFrame>& frames,
                               const std::vector<Landmark>& points,
                               size_t first, Solution& solution);
}  // namespace keyframe::inertial
#endif
