#ifndef TIGER_VSLAM_STEREO_POSE_GRAPH_H_
#define TIGER_VSLAM_STEREO_POSE_GRAPH_H_

#include <array>
#include <functional>
#include <optional>
#include <vector>

#include "tiger_vslam/euroc.h"

namespace keyframe {
struct StereoPoseGraphEdge {
  int from = -1;
  int to = -1;
  CameraPose measurement;
  // Explicit engineering weights with units, not calibrated covariances.
  double translation_sigma_m = .05;
  double rotation_sigma_rad = .015;
  bool loop = false;
  std::optional<std::array<double, 6>> information_diagonal = std::nullopt;
};

struct StereoPoseGraphResult {
  bool usable = false;
  double initial_cost = 0;
  double final_cost = 0;
  int iterations = 0;
  std::vector<CameraPose> poses;
  bool budget_exhausted = false;
};

StereoPoseGraphResult OptimizeStereoPoseGraph(
    const std::vector<CameraPose>& initial,
    const std::vector<StereoPoseGraphEdge>& edges, int iterations = 50,
    const std::function<void()>& checkpoint = {},
    const std::function<void(int, int)>& progress = {});
StereoPoseGraphResult OptimizeStereoPoseGraph(
    const std::vector<CameraPose>& initial,
    const std::vector<StereoPoseGraphEdge>& edges, int iterations,
    const std::function<void()>& checkpoint,
    const std::function<void(int, int)>& progress, double time_budget_ms);
// Each pose maps gravity-aligned world coordinates into the body. The
// relative measurement maps the target body into the source body.
StereoPoseGraphResult OptimizeMetricPoseGraph(
    const std::vector<CameraPose>& initial,
    const std::vector<StereoPoseGraphEdge>& edges, LoopModel model,
    int iterations = 20, const std::function<void()>& checkpoint = {},
    double time_budget_ms = 0.);
}  // namespace keyframe

#endif
