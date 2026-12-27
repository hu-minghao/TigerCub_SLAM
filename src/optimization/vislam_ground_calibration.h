#pragma once

#include <deque>
#include <optional>

#include "tiger_vslam/imu.h"

namespace keyframe::inertial {

// Refine departure-based height from changes in velocity. This calibration
// uses camera motion and IMU packets only, without feeding fitted poses or
// map depths back into an independent observation.
class GroundCalibration {
 public:
  void Observe(int64_t t0, int64_t t1, const Preintegration& edge, const Vector3& lever_speed,
               const std::optional<Eigen::Vector2d>& optical, double initial);
  double Height(double initial) const { return height_.value_or(initial); }

 private:
  // Each row has [camera speed / height, integrated acceleration, dV/dba].
  using Equation = Eigen::Matrix<double, 2, 5>;
  struct Block {
    double dt = 0., time = 0.;
    Equation integral = Equation::Zero();
  };
  void Retire(double initial);
  void Solve(double initial);
  int64_t first_ = 0, start_ = 0, end_ = 0;
  Matrix3 rotation_ = Matrix3::Identity(), bias_ = Matrix3::Zero();
  Vector3 impulse_ = Vector3::Zero();
  std::deque<Block> blocks_;
  std::deque<Equation> equations_;
  std::deque<double> accepted_;
  std::optional<double> height_;
};
}  // namespace keyframe::inertial
