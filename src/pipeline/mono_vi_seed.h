#ifndef TIGER_VSLAM_MONO_VI_SEED_H_
#define TIGER_VSLAM_MONO_VI_SEED_H_
#include "tiger_vslam/imu.h"
#include "tiger_vslam/mono_initializer.h"

namespace keyframe {
// Put a verified two-view reconstruction into useful visual units while
// preserving the relative geometry. IMU alignment determines metres later.
void NormalizeVisualSeed(MonoInitialization& seed, bool wide_angle);

// Establish gyro bias only if the first image interval is at rest. After
// takeoff the original image can lose all overlap before scale is observable.
struct GyroSeed {
  MonoInitialization initialization;
  int anchor = 0, second = 0;
  Vector3 gyro_bias = Vector3::Zero();
};
using SeedCheck =
    std::function<bool(const MonoInitialization&, const StereoImages&, int)>;
std::optional<GyroSeed> FindGyroSeed(const StereoSequence& reader,
                                     const ImuData& imu,
                                     const StereoConfig& config, int count,
                                     const StereoFrontend& frontend,
                                     const std::function<void()>& check,
                                     const SeedCheck& verify);
}  // namespace keyframe
#endif
