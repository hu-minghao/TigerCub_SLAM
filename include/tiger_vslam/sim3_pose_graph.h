#ifndef TIGER_VSLAM_SIM3_POSE_GRAPH_H_
#define TIGER_VSLAM_SIM3_POSE_GRAPH_H_

#include <functional>
#include <vector>

#include "tiger_vslam/sim3.h"

namespace keyframe {

// Edge measurement maps camera `from` coordinates into camera `to`
// coordinates (Sim3). Odometry edges use scale 1; loop edges carry the
// monocular scale estimate.
struct Sim3PoseGraphEdge {
  int from = -1;
  int to = -1;
  Sim3 measurement;
  double translation_sigma = .05;
  double rotation_sigma = .015;
  double scale_sigma = .05;
  bool loop = false;
};

struct Sim3PoseGraphResult {
  bool usable = false;
  double initial_cost = 0;
  double final_cost = 0;
  int iterations = 0;
  std::vector<Sim3> poses;
  bool budget_exhausted = false;
};

Sim3PoseGraphResult OptimizeSim3PoseGraph(
    const std::vector<Sim3>& initial, const std::vector<Sim3PoseGraphEdge>& edges,
    int iterations = 50, const std::function<void()>& checkpoint = {},
    double time_budget_ms = 0);

}  // namespace keyframe

#endif  // TIGER_VSLAM_SIM3_POSE_GRAPH_H_
