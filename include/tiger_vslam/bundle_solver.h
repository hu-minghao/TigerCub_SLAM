#ifndef TIGER_VSLAM_BUNDLE_SOLVER_H_
#define TIGER_VSLAM_BUNDLE_SOLVER_H_

#include <chrono>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tiger_vslam/euroc.h"

namespace keyframe {

// A window bundle is expressed with shared copies instead of the owning
// frame/point containers so that a background worker can solve it without
// touching frontend data. Point blocks are shared between observations of the
// same landmark exactly like StereoOptimizer::Bundle does.
struct WindowBundleData {
  std::vector<CameraPose> poses;
  std::vector<std::vector<std::pair<int, Observation>>> features;
  std::vector<Vector3> positions;
  // Window keyframes with index < fixed_count are held constant.
  int fixed_count = 1;
  // Monocular windows fix the free scale gauge: single-thread solve + at least
  // two fixed poses.
  bool deterministic = false;
  // Optional per-slot mask for read-only landmarks at the VI boundary.
  std::vector<unsigned char> fixed_points;
  // Optional per-slot robust objective multipliers. Empty means unit weights.
  std::vector<float> depth_information;
};

struct WindowBundleResult {
  // Per keyframe: point id -> inlier flag for the refined geometry.
  std::vector<std::unordered_map<int, unsigned char>> keep_mask;
  BundleTiming timing;
  bool usable = false;
  std::string error;
};

WindowBundleResult SolveWindowBundle(
    const StereoFactorFactory& factory, WindowBundleData& data, int iterations,
    const std::function<void()>& checkpoint,
    std::optional<std::chrono::steady_clock::time_point> deadline =
        std::nullopt);
WindowBundleResult SolveWindowBundle(const Camera& camera,
                                     WindowBundleData& data, int iterations,
                                     const std::function<void()>& checkpoint);

}  // namespace keyframe

#endif  // TIGER_VSLAM_BUNDLE_SOLVER_H_
