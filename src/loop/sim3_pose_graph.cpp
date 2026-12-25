#include "tiger_vslam/sim3_pose_graph.h"

#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "tiger_vslam/ceres_manifold_compat.h"
#include "tiger_vslam/bundle_solver_internal.h"

namespace keyframe {
namespace {
struct EdgeResidual {
  explicit EdgeResidual(const Sim3PoseGraphEdge& edge)
      : translation(edge.measurement.translation),
        log_scale(std::log(edge.measurement.scale)),
        translation_w(1.0 / std::max(edge.translation_sigma, 1e-6)),
        rotation_w(1.0 / std::max(edge.rotation_sigma, 1e-6)),
        scale_w(1.0 / std::max(edge.scale_sigma, 1e-6)) {
    const Eigen::Quaterniond q(edge.measurement.rotation);
    measured_q = {q.w(), q.x(), q.y(), q.z()};
  }

  template <typename T>
  bool operator()(const T* const ca, const T* const qa, const T* const la,
                  const T* const cb, const T* const qb, const T* const lb,
                  T* residual) const {
    T inv_b[4] = {qb[0], -qb[1], -qb[2], -qb[3]};
    T rel_q[4], diff[3], cam_t[3];
    for (int i = 0; i < 3; ++i) diff[i] = ca[i] - cb[i];
    ceres::QuaternionRotatePoint(inv_b, diff, cam_t);
    ceres::QuaternionProduct(inv_b, qa, rel_q);
    const T scale = ceres::exp(-lb[0]);
    for (int i = 0; i < 3; ++i)
      residual[i] = (cam_t[i] * scale - T(translation[i])) * T(translation_w);

    T inv_m[4] = {T(measured_q[0]), T(-measured_q[1]), T(-measured_q[2]),
                  T(-measured_q[3])};
    T err[4], axis[3];
    ceres::QuaternionProduct(inv_m, rel_q, err);
    if (err[0] < T(0))
      for (T& c : err) c = -c;
    ceres::QuaternionToAngleAxis(err, axis);
    for (int i = 0; i < 3; ++i)
      residual[3 + i] = axis[i] * T(rotation_w);

    residual[6] = (la[0] - lb[0] - T(log_scale)) * T(scale_w);
    return true;
  }

  Eigen::Vector3d translation;
  double log_scale;
  std::array<double, 4> measured_q{};
  double translation_w, rotation_w, scale_w;
};
}  // namespace

Sim3PoseGraphResult OptimizeSim3PoseGraph(
    const std::vector<Sim3>& initial, const std::vector<Sim3PoseGraphEdge>& edges,
    int iterations, const std::function<void()>& checkpoint,
    double time_budget_ms) {
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  const auto remaining_ms = [&] {
    return time_budget_ms -
           std::chrono::duration<double, std::milli>(Clock::now() - started)
               .count();
  };
  if (checkpoint) checkpoint();
  Sim3PoseGraphResult result;
  if (initial.size() < 2 || edges.empty()) {
    result.poses = initial;
    return result;
  }
  const size_t n = initial.size();
  std::vector<std::array<double, 3>> centers(n);
  std::vector<std::array<double, 4>> quaternions(n);
  std::vector<std::array<double, 1>> log_scales(n);
  for (size_t i = 0; i < n; ++i) {
    centers[i] = {initial[i].translation.x(), initial[i].translation.y(),
                  initial[i].translation.z()};
    Eigen::Quaterniond q(initial[i].rotation);
    q.normalize();
    quaternions[i] = {q.w(), q.x(), q.y(), q.z()};
    log_scales[i][0] = std::log(std::max(initial[i].scale, 1e-3));
  }
  ceres::Problem problem;
  for (size_t i = 0; i < n; ++i) {
    problem.AddParameterBlock(centers[i].data(), 3);
    problem.AddParameterBlock(quaternions[i].data(), 4);
    ceres_compat::SetManifold(problem, quaternions[i].data(),
                              ceres_compat::Quaternion());
    problem.AddParameterBlock(log_scales[i].data(), 1);
  }
  problem.SetParameterBlockConstant(centers[0].data());
  problem.SetParameterBlockConstant(quaternions[0].data());
  problem.SetParameterBlockConstant(log_scales[0].data());
  for (const auto& edge : edges) {
    if (edge.from < 0 || edge.to < 0 ||
        static_cast<size_t>(edge.from) >= n ||
        static_cast<size_t>(edge.to) >= n)
      continue;
    ceres::CostFunction* cost =
        new ceres::AutoDiffCostFunction<EdgeResidual, 7, 3, 4, 1, 3, 4, 1>(
            new EdgeResidual(edge));
    problem.AddResidualBlock(cost, new ceres::HuberLoss(1.0),
                             centers[edge.from].data(), quaternions[edge.from].data(),
                             log_scales[edge.from].data(), centers[edge.to].data(),
                             quaternions[edge.to].data(), log_scales[edge.to].data());
  }
  ceres::Solver::Options options;
  options.max_num_iterations = iterations;
  options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  options.num_threads = 1;
  options.function_tolerance = 1e-8;
  if (time_budget_ms > 0) {
    const double remaining = remaining_ms();
    if (remaining <= 0) {
      result.budget_exhausted = true;
      return result;
    }
    options.max_solver_time_in_seconds = remaining / 1000.;
  }
  BundleCheckpoint cancel(checkpoint);
  if (checkpoint) options.callbacks.push_back(&cancel);
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  result.budget_exhausted = time_budget_ms > 0 && remaining_ms() <= 0;
  result.usable = summary.IsSolutionUsable() &&
                  std::isfinite(summary.initial_cost) &&
                  std::isfinite(summary.final_cost) &&
                  summary.final_cost <= summary.initial_cost;
  result.initial_cost = summary.initial_cost;
  result.final_cost = summary.final_cost;
  result.iterations = summary.iterations.size();
  result.poses.resize(n);
  for (size_t i = 0; i < n; ++i) {
    const Eigen::Quaterniond q(quaternions[i][0], quaternions[i][1],
                               quaternions[i][2], quaternions[i][3]);
    result.poses[i].rotation = q.normalized().toRotationMatrix();
    result.poses[i].translation = {centers[i][0], centers[i][1], centers[i][2]};
    result.poses[i].scale = std::exp(log_scales[i][0]);
  }
  return result;
}

}  // namespace keyframe
