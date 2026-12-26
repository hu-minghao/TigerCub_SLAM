#include <ceres/ceres.h>

#include <Eigen/Cholesky>
#include <iostream>

#include "tiger_vslam/ceres_manifold_compat.h"
#include "tiger_vslam/inertial_batch.h"
#include "tiger_vslam/inertial_residuals.h"
namespace keyframe {
namespace inertial {
Vector3 InitializeNavigation(
    std::vector<State>& states, const std::vector<StereoFrame>& frames,
    const std::vector<std::vector<ImuSample>>& intervals, const ImuData& imu,
    const StereoConfig& config,
    const std::vector<StationaryWindow>& stationary) {
  Vector3 gravity = Vector3::Zero();
  for (size_t i = 0; i < intervals.size(); ++i) {
    Vector3 mean = Vector3::Zero();
    for (const auto& sample : intervals[i]) mean += sample.acceleration;
    gravity -= states[i].Rotation() * (mean / intervals[i].size());
  }
  if (gravity.norm() < 1)
    throw std::runtime_error("Invalid inertial gravity initialization");
  gravity = gravity.normalized() * 9.81;
  Matrix3 information = Matrix3::Zero();
  Vector3 rhs = Vector3::Zero();
  for (size_t i = 0; i + 10 < states.size(); i += 10) {
    const auto delta =
        Preintegrate(imu.Between(frames[i].timestamp, frames[i + 10].timestamp),
                     imu.noise());
    const Eigen::AngleAxisd error(
        delta.rotation.conjugate() *
        Eigen::Quaterniond(states[i].Rotation().transpose() *
                           states[i + 10].Rotation()));
    const Vector3 vector = error.axis() * error.angle();
    const Matrix3 jacobian = delta.bias_jacobian.topLeftCorner<3, 3>();
    const double weight = std::min(1.0, .01 / std::max(1e-9, vector.norm()));
    information.noalias() += weight * jacobian.transpose() * jacobian;
    rhs.noalias() += weight * jacobian.transpose() * vector;
  }
  if (information.determinant() > 1e-12) {
    const Vector3 estimate = information.ldlt().solve(rhs);
    if (estimate.allFinite() && estimate.norm() < .2)
      for (auto& state : states) state.BiasValues().head<3>() = estimate;
  }
  if (config.inertial_initialization && !stationary.empty()) {
    Vector3 mean = Vector3::Zero();
    for (const auto& window : stationary) mean += window.gyro_mean;
    mean /= stationary.size();
    for (auto& state : states) state.BiasValues().head<3>() = mean;
  }
  for (size_t i = 0; i + 1 < states.size(); ++i) {
    const auto delta =
        Preintegrate(intervals[i], imu.noise(), states[i].BiasValues());
    states[i].Velocity() = (states[i + 1].Position() - states[i].Position() -
                            .5 * gravity * delta.dt * delta.dt -
                            states[i].Rotation() * delta.position) /
                           delta.dt;
  }
  states.back().Velocity() = states[states.size() - 2].Velocity();
  if (!config.inertial_initialization) return gravity;
  // Fix visual poses and gyro bias while solving the gravity/velocity/accel
  // initialization. The joint solve subsequently releases the visual poses.
  ceres::Problem problem;
  Bias shared = states.front().BiasValues();
  for (size_t i = 0; i < states.size(); ++i) {
    auto& state = states[i];
    const int dimension = config.constant_inertial_bias ? 9 : 15;
    problem.AddParameterBlock(state.pose.data(), dimension);
    auto fixed = std::vector<int>{0, 1, 2, 3, 4, 5};
    if (!config.constant_inertial_bias) fixed.insert(fixed.end(), {9, 10, 11});
    ceres_compat::SetManifold(problem, state.pose.data(),
                              ceres_compat::Subset(dimension, fixed));
    if (!i) continue;
    const auto delta =
        Preintegrate(intervals[i - 1], imu.noise(), states[i - 1].BiasValues());
    if (config.constant_inertial_bias)
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<SharedBiasResidual, 15, 9, 9, 6, 3>(
              new SharedBiasResidual{{delta, imu.noise()}}),
          nullptr, states[i - 1].pose.data(), state.pose.data(), shared.data(),
          gravity.data());
    else
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<NavigationResidual, 15, 15, 15, 3>(
              new NavigationResidual{{delta, imu.noise()}}),
          nullptr, states[i - 1].pose.data(), state.pose.data(),
          gravity.data());
  }
  ceres_compat::SetManifold(problem, gravity.data(), ceres_compat::Sphere(3));
  if (config.constant_inertial_bias) {
    ceres_compat::SetManifold(problem, shared.data(),
                              ceres_compat::Subset(6, {0, 1, 2}));
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<BiasPrior, 6, 6>(new BiasPrior),
        nullptr, shared.data());
  } else
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<NavigationBiasPrior, 6, 15>(
            new NavigationBiasPrior),
        nullptr, states.front().pose.data());
  ceres::Solver::Options options;
  options.max_num_iterations = 15;
  options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  options.num_threads = 2;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  std::cout << "Fixed visual inertial initialization: " << summary.BriefReport()
            << std::endl;
  if (!summary.IsSolutionUsable())
    throw std::runtime_error("Inertial initialization failed");
  if (config.constant_inertial_bias)
    for (auto& state : states) state.BiasValues() = shared;
  return gravity;
}
}  // namespace inertial
}  // namespace keyframe
