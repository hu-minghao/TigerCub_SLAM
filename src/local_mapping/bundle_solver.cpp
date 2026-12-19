#include "tiger_vslam/depth_loss.h"
#include "tiger_vslam/bundle_solver.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "tiger_vslam/bundle_solver_internal.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace keyframe {

WindowBundleResult SolveWindowBundle(
    const StereoFactorFactory& factory, WindowBundleData& data, int iterations,
    const std::function<void()>& checkpoint,
    std::optional<std::chrono::steady_clock::time_point> deadline) {
  using Clock = std::chrono::steady_clock;
  WindowBundleResult result;
  result.keep_mask.resize(data.features.size());
  if (data.poses.size() < 2 || iterations <= 0) {
    result.usable = true;
    return result;
  }
  const auto build_started = Clock::now();
  const auto budget_expired = [&] {
    if (!deadline || Clock::now() < *deadline) return false;
    result.timing.build_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - build_started)
            .count();
    result.usable = true;
    return true;
  };
  if (budget_expired()) return result;
  const bool mono = std::none_of(data.features.begin(), data.features.end(),
                                 [](const auto& row) {
    return std::any_of(row.begin(), row.end(), [](const auto& feature) {
      return feature.second.right >= 0;
    });
  });
  int fixed_count = data.fixed_count;
  int extra_scale_anchor = -1;
  if (mono) {
    // Two fixed, co-observing centres constrain scale. Two rotations around
    // the same centre leave it free even if both camera poses are fixed.
    std::vector<int> first_fixed_observer(data.positions.size(), -1);
    int first_observed = -1;
    for (size_t row = 0; row < data.features.size(); ++row)
      if (!data.features[row].empty()) {
        first_observed = static_cast<int>(row);
        break;
      }
    fixed_count = std::max(fixed_count, first_observed + 1);
    bool anchored = false;
    for (size_t row = 0; row < data.features.size() && !anchored; ++row) {
      if (budget_expired()) return result;
      const auto center = data.poses[row].Center();
      for (const auto& [slot, feature] : data.features[row]) {
        (void)feature;
        auto& observer = first_fixed_observer.at(slot);
        if (observer >= 0 && observer != static_cast<int>(row)) {
          const auto reference = data.poses[observer].Center();
          const double distance = (data.positions[slot] - reference).norm();
          if (distance > 0 && (center - reference).norm() > 1e-4 * distance) {
            anchored = true;
            if (static_cast<int>(row) >= fixed_count)
              extra_scale_anchor = static_cast<int>(row);
            break;
          }
        }
        if (observer < 0 && static_cast<int>(row) < fixed_count)
          observer = static_cast<int>(row);
      }
    }
    if (!anchored) {
      result.usable = true;
      return result;
    }
  }
  std::vector<Variables> variables;
  variables.reserve(data.poses.size());
  for (const auto& pose : data.poses) variables.emplace_back(pose);
  ceres::Problem problem;
  for (size_t i = 0; i < data.features.size(); ++i) {
    if (budget_expired()) return result;
    bool used = false;
    for (const auto& [slot, feature] : data.features[i]) {
      problem.AddResidualBlock(
          factory.MakeCost(feature).release(),
          DepthWeightedHuber(1., data.depth_information.empty()
                                     ? 1.f : data.depth_information.at(slot)),
          variables[i].data.data(), data.positions[slot].data());
      if (!data.fixed_points.empty() && data.fixed_points.at(slot))
        problem.SetParameterBlockConstant(data.positions[slot].data());
      used = true;
    }
    if (used && (static_cast<int>(i) < fixed_count ||
                 static_cast<int>(i) == extra_scale_anchor))
      problem.SetParameterBlockConstant(variables[i].data.data());
  }
  std::vector<CameraPose> original_poses;
  std::vector<Vector3> original_positions;
  double scale_before = 0;
  const bool raw = factory.kind() == StereoFactorKind::kModelPixel;
  const auto median_depth = [raw](const std::vector<CameraPose>& poses,
                               const std::vector<Vector3>& positions) {
    if (poses.empty()) return 0.0;
    std::vector<double> depths;
    for (const auto& position : positions) {
      const Vector3 local = poses.front().Transform(position);
      const double depth = raw ? local.norm() : local.z();
      if (depth > .1 && depth < 500) depths.push_back(depth);
    }
    if (depths.empty()) return 0.0;
    std::nth_element(depths.begin(), depths.begin() + depths.size() / 2,
                     depths.end());
    return depths[depths.size() / 2];
  };
  if (mono) {
    original_poses = data.poses;
    original_positions = data.positions;
    scale_before = median_depth(data.poses, data.positions);
  }
  ceres::Solver::Options options;
  options.max_num_iterations = iterations;
  options.linear_solver_type = ceres::SPARSE_SCHUR;
  options.num_threads = mono || data.deterministic ? 1 : 2;
  options.function_tolerance = 1e-6;
  BundleCheckpoint callback(checkpoint);
  if (checkpoint) options.callbacks.push_back(&callback);
  result.timing.build_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - build_started)
                               .count();
  const auto solve_started = Clock::now();
  if (deadline) {
    const auto remaining = *deadline - solve_started;
    if (remaining <= Clock::duration::zero()) {
      budget_expired();
      return result;
    }
    options.max_solver_time_in_seconds =
        std::min(options.max_solver_time_in_seconds,
                 std::chrono::duration<double>(remaining).count());
  }
  result.timing.solver_started = true;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  result.timing.solve_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - solve_started)
                               .count();
  if (!summary.IsSolutionUsable()) {
    result.error = "Stereo BA failed: " + summary.BriefReport();
    return result;
  }
  const auto postprocess_started = std::chrono::steady_clock::now();
  for (size_t i = 0; i < data.poses.size(); ++i)
    data.poses[i] = variables[i].Pose();
  if (mono && scale_before > 0) {
    const double scale_after = median_depth(data.poses, data.positions);
    if (!(scale_after > 0.92 * scale_before &&
          scale_after < 1.08 * scale_before)) {
      data.poses = original_poses;
      data.positions = original_positions;
      for (auto& mask : result.keep_mask) mask.clear();
      result.timing.postprocess_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - postprocess_started)
              .count();
      result.usable = true;
      return result;
    }
  }
  for (size_t i = 0; i < data.features.size(); ++i)
    for (size_t j = 0; j < data.features[i].size(); ++j) {
      const auto& [slot, feature] = data.features[i][j];
      result.keep_mask[i][feature.point] =
          factory.Inlier(data.poses[i], feature, Landmark{data.positions[slot]},
                         3.5)
              ? 1
              : 0;
    }
  result.timing.postprocess_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - postprocess_started)
          .count();
  result.usable = true;
  return result;
}

WindowBundleResult SolveWindowBundle(const Camera& camera,
                                     WindowBundleData& data, int iterations,
                                     const std::function<void()>& checkpoint) {
  return SolveWindowBundle(StereoFactorFactory(camera), data, iterations,
                           checkpoint);
}
}  // namespace keyframe
