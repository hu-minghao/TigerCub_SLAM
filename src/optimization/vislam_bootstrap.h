#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "tiger_vslam/vislam_calibration.h"

namespace keyframe::inertial {
inline constexpr size_t kMinMonoPoses = 41;
inline constexpr int64_t kMinMonoSpanNs = 1999000000LL;
inline constexpr size_t kShortMonoPoses = 19;

inline bool ShortMonoEnabled(const StereoConfig& config) {
  return config.monocular && config.mono_fast_init && config.async_history &&
         config.mono_scale_window_s == 0. &&
         config.multiview_odometry && config.rolling_shutter.value_or(false) &&
         !config.online_calibration && !config.estimate_time_offset &&
         !config.EstimateRotation() && !config.EstimateTranslation();
}

// A sliding 0.9 s interval at 20 Hz. Check the actual time span as well
// as the count, since the selected camera intervals can alternate 33/67 ms.
inline std::optional<size_t> ShortMonoStart(
    const std::vector<StereoFrame>& poses, const StereoConfig& config) {
  if (!ShortMonoEnabled(config) || poses.size() < kShortMonoPoses ||
      poses.back().id % 2)
    return {};
  const size_t first = poses.size() - kShortMonoPoses;
  const int64_t span = poses.back().timestamp - poses[first].timestamp;
  if (span < 850000000 || span > 1200000000) return {};
  return first;
}

// A result from one time span must never confirm a result from a
// different span. Each stream needs two consecutive observable fits.
class MonoAlignmentGate {
 public:
  bool Observe(const std::optional<Calibration>& fit, double scale_tolerance = .08) {
    if (!fit || !fit->scale_observable || !(fit->scale > 0.)) {
      previous_.reset();
      return false;
    }
    const bool consistent = previous_ &&
        std::abs(fit->scale / previous_->scale - 1.) <= scale_tolerance &&
        (fit->gravity_local - previous_->gravity_local).norm() <= .35;
    previous_ = fit;
    return consistent;
  }

 private:
  std::optional<Calibration> previous_;
};

// After two unsuccessful four-second startup windows, old visual scale
// drift can mask an otherwise observable recent interval. Use timestamps
// as well as sample count, since camera exposures are not evenly spaced.
inline std::optional<size_t> RecentMonoStart(
    const std::vector<StereoFrame>& poses, int64_t start_ns) {
  if (poses.size() <= kMinMonoPoses ||
      poses.back().timestamp - start_ns < 8000000000LL)
    return {};
  size_t first = poses.size() - kMinMonoPoses;
  while (first && poses.back().timestamp - poses[first].timestamp < kMinMonoSpanNs)
    --first;
  if (!first) return {};  // The ordinary fit already used this interval.
  return first;
}
}  // namespace keyframe::inertial
