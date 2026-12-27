#ifndef TIGER_VSLAM_VISLAM_VEHICLE_H_
#define TIGER_VSLAM_VISLAM_VEHICLE_H_

#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include "tiger_vslam/vislam_window.h"
#include "vislam_ground_path.h"

namespace keyframe::inertial {

inline void BoundRestBias(ceres::Problem& problem, double* motion,
                          const RestBiasLimits& bounds) {
  for (int k = 0; k < 6; ++k) {
    const double radius = k < 3 ? bounds.gyro : bounds.accel;
    problem.SetParameterLowerBound(motion, 3 + k, bounds.center[k] - radius);
    problem.SetParameterUpperBound(motion, 3 + k, bounds.center[k] + radius);
  }
}

// Only the in-plane components are observable from the road. Leave
// heave unconstrained, especially during changes in suspension height.
struct GroundVelocityCost {
  GroundVelocity observation;
  template <class T>
  bool operator()(const T* pose, const T* motion, T* residual) const {
    const T inverse[3] = {-pose[0], -pose[1], -pose[2]};
    T local[3];
    ceres::AngleAxisRotatePoint(inverse, motion, local);
    for (int i = 0; i < 2; ++i)
      residual[i] = (local[i] - T(observation.metres_per_second[i])) / T(observation.sigma);
    return true;
  }
};

inline ceres::ResidualBlockId AddGroundVelocity(
    ceres::Problem& problem, State& state, const GroundVelocity& observation) {
  return problem.AddResidualBlock(
      new ceres::AutoDiffCostFunction<GroundVelocityCost, 2, 6, 9>(
          new GroundVelocityCost{observation}),
      new ceres::HuberLoss(2.), state.pose.data(), state.pose.data() + 6);
}

struct GroundDisplacementCost {
  GroundDisplacement step;
  template <class T>
  bool operator()(const T* first, const T* last, T* residual) const {
    const T inverse[3] = {-first[0], -first[1], -first[2]};
    const T delta[3] = {last[3] - first[3], last[4] - first[4], last[5] - first[5]};
    T local[3];
    ceres::AngleAxisRotatePoint(inverse, delta, local);
    for (int i = 0; i < 2; ++i)
      residual[i] = (local[i] - T(step.metres[i])) / T(step.sigma);
    return true;
  }
};

inline void AddGroundMotion(ceres::Problem& problem, State& previous, State& current,
                            const std::optional<GroundVelocity>& a, GroundVelocity b,
                            double height) {
  // Disjoint intervals in this graph. Do not count the endpoint again
  // as an independent velocity when it already contributed to the step.
  if (a && a->path && b.path) {
    if (const auto step = b.path->Since(*a->path, height)) {
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<GroundDisplacementCost, 2, 6, 6>(
              new GroundDisplacementCost{*step}),
          new ceres::HuberLoss(2.), previous.pose.data(), current.pose.data());
      return;
    }
  }
  if (b.path && height > 0.)
    b.metres_per_second += (height - b.path->height) * b.path->derivative;
  AddGroundVelocity(problem, current, b);
}

// Soft nonholonomic constraint in the IMU frame. At a rolling axle the
// velocity is longitudinal. Preserve forward acceleration, reversing,
// banking and slopes. omega x lever moves the velocity from IMU to axle.
struct VehicleVelocityCost {
  VehicleVelocityCost(const Vector3& forward, const Vector3& lever,
                      const Vector3& gyro, double sigma,
                      const Matrix3& response = Matrix3::Identity())
      : arm(lever), rate(gyro), gyro_response(response) {
    const Vector3 transverse = forward.unitOrthogonal();
    normal.row(0) = transverse.transpose() / sigma;
    normal.row(1) = forward.normalized().cross(transverse).transpose() / sigma;
  }

  template <class T>
  bool operator()(const T* pose, const T* motion, T* residual) const {
    const T inverse[3] = {-pose[0], -pose[1], -pose[2]};
    T velocity[3];
    ceres::AngleAxisRotatePoint(inverse, motion, velocity);
    const Eigen::Map<const Eigen::Matrix<T, 3, 1>> bias(motion + 3);
    const Eigen::Map<const Eigen::Matrix<T, 3, 1>> local(velocity);
    Eigen::Map<Eigen::Matrix<T, 2, 1>> error(residual);
    const Eigen::Matrix<T, 3, 1> omega = gyro_response.cast<T>() * (rate.cast<T>() - bias);
    error = normal.cast<T>() * (local + omega.cross(arm.cast<T>()));
    return true;
  }

  Vector3 arm, rate;
  Matrix3 gyro_response;
  Eigen::Matrix<double, 2, 3> normal;
};

// Discount correlated, closely spaced samples. Let the vehicle slip
// during turns and absorb small mounting errors at higher speeds.
inline ceres::ResidualBlockId AddVehicleVelocity(
    ceres::Problem& problem, State& state, const VehicleVelocity& mount,
    const Vector3& gyro, double dt, const Matrix3& response) {
  const double rate = (response * (gyro - state.BiasValues().head<3>())).norm();
  const double sigma = std::hypot(mount.sigma_mps, .8 * rate, .01 * state.Velocity().norm()) /
                       std::sqrt(std::min(1., dt / .25));
  return problem.AddResidualBlock(
      new ceres::AutoDiffCostFunction<VehicleVelocityCost, 2, 6, 9>(
          new VehicleVelocityCost(mount.forward_imu, mount.axle_imu_m, gyro, sigma, response)),
      new ceres::CauchyLoss(2.5), state.pose.data(), state.pose.data() + 6);
}

}  // namespace keyframe::inertial
#endif
