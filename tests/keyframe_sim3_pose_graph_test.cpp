#include <cmath>
#include <iostream>
#include <vector>

#include "tiger_vslam/sim3_pose_graph.h"

using namespace keyframe;
int main() {
  const int n = 6;
  std::vector<Sim3> truth(n);
  for (int i = 0; i < n; ++i) {
    truth[i].scale = 1.0 + 0.02 * i;
    truth[i].rotation =
        Eigen::AngleAxisd(0.1 * i, Eigen::Vector3d::UnitY()).toRotationMatrix();
    truth[i].translation = Eigen::Vector3d(0.5 * i, 0.05 * i, 0.1 * i);
  }
  std::vector<Sim3PoseGraphEdge> edges;
  for (int i = 0; i + 1 < n; ++i) {
    Sim3PoseGraphEdge e;
    e.from = i; e.to = i + 1;
    e.measurement = Sim3::Compose(truth[i + 1].inverse(), truth[i]);
    e.translation_sigma = 0.02; e.rotation_sigma = 0.01; e.scale_sigma = 0.02;
    edges.push_back(e);
  }
  Sim3PoseGraphEdge loop;
  loop.from = 0; loop.to = n - 1;
  loop.measurement = Sim3::Compose(truth[n - 1].inverse(), truth[0]);
  loop.loop = true; loop.translation_sigma = 0.02; loop.rotation_sigma = 0.01;
  loop.scale_sigma = 0.02;
  edges.push_back(loop);

  std::vector<Sim3> initial = truth;
  for (int i = 1; i < n; ++i) {
    initial[i].translation += Eigen::Vector3d(0.2, -0.1, 0.15);
    initial[i].scale *= 1.08;
    initial[i].rotation =
        Eigen::AngleAxisd(0.05, Eigen::Vector3d::UnitX()).toRotationMatrix() *
        initial[i].rotation;
  }
  const auto expired = OptimizeSim3PoseGraph(initial, edges, 100, {}, 1e-9);
  if (expired.usable || !expired.budget_exhausted) {
    std::cerr << "FAIL: expired graph budget must prevent optimization\n";
    return 1;
  }
  auto out = OptimizeSim3PoseGraph(initial, edges, 100);
  if (!out.usable) { std::cerr << "FAIL: unusable\n"; return 1; }
  double max_err = 0;
  for (int i = 0; i < n; ++i) {
    max_err = std::max(max_err,
                       (out.poses[i].translation - truth[i].translation).norm());
    max_err = std::max(max_err, std::abs(out.poses[i].scale - truth[i].scale));
  }
  std::cout << "initial_cost=" << out.initial_cost
            << " final_cost=" << out.final_cost << " max_err=" << max_err
            << "\n";
  if (out.final_cost > 1e-6 || max_err > 0.01) {
    std::cerr << "FAIL: accuracy\n";
    return 1;
  }
  std::cout << "sim3 pose graph OK\n";
  return 0;
}
