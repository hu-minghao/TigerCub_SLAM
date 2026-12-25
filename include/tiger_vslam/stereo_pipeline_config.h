#ifndef TIGER_VSLAM_STEREO_PIPELINE_CONFIG_H_
#define TIGER_VSLAM_STEREO_PIPELINE_CONFIG_H_

#include <chrono>
#include <optional>

#include "tiger_vslam/euroc.h"

namespace keyframe {

// A disabled budget has no deadline; finite large budgets saturate safely.
std::optional<std::chrono::steady_clock::time_point> MakeFrontendDeadline(
    std::chrono::steady_clock::time_point started, double soft_time_ms);
inline bool IsLiveStereoMapping(const StereoConfig& config) {
  return config.map_input.empty() && config.long_term_map_input.empty();
}
LoopModel ParseLoopModel(const std::string& name);
const char* LoopModelName(LoopModel model);
LoopModel ResolveLoopModel(const StereoConfig& config);
GnssMode ParseGnssMode(const std::string& name);
const char* GnssModeName(GnssMode mode);

// Apply the sensor selection before validation and local BA scheduling.
// The presence of IMU files does not select a backend.
StereoConfig LoadBackendConfig(const std::filesystem::path& path,
                               StereoConfig requested = {});
StereoConfig ValidateStereoPipelineConfig(const StereoConfig& requested);
int EffectiveFeatureTarget(const StereoConfig& config);
int EffectiveLocalBaIterations(const StereoConfig& config);

}  // namespace keyframe

#endif  // TIGER_VSLAM_STEREO_PIPELINE_CONFIG_H_
