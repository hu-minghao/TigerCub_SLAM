#ifndef TIGER_VSLAM_MONO_PIPELINE_H_
#define TIGER_VSLAM_MONO_PIPELINE_H_

#include <filesystem>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/mono_initializer.h"
#include "tiger_vslam/tracking_budget.h"

namespace keyframe {

// Standalone monocular pipeline that reuses the existing optimizer and bundle
// adjuster through a zero-baseline camera (right == left), so stereo factors
// collapse to monocular reprojection.
struct MonoConfig {
  MonoInitializerConfig initializer;
  int features = 300;        // target live tracks
  int keyframe_gap = 5;      // max frames between keyframes
  int ba_window = 10;        // keyframes in local BA window
  int ba_iterations = 0;  // joint mono BA is experimental; enable explicitly
  int max_frames = 0;        // 0 = all
  TrackingBudget tracking_budget;
  double keyframe_rotation_deg = 8.0;
  double min_track_ratio = 0.6;
};

// Reads cam0 from `sequence` (right image ignored). Scale is arbitrary.
void RunMonocular(const StereoSequence& sequence,
                  const std::filesystem::path& output,
                  const MonoConfig& config = {});

}  // namespace keyframe

#endif  // TIGER_VSLAM_MONO_PIPELINE_H_
