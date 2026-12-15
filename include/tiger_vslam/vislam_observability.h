#ifndef TIGER_VSLAM_VISLAM_OBSERVABILITY_H_
#define TIGER_VSLAM_VISLAM_OBSERVABILITY_H_

#include <Eigen/Eigenvalues>

#include "tiger_vslam/inertial_batch.h"

namespace keyframe::inertial {
// A small roll/pitch change d in world axes changes predicted specific force
// by +/- |g| R_GB^T (d x ez). Subtracting the mean eliminates a constant
// accelerometer bias. Keep the bootstrap orientation in weak directions only.
inline Eigen::Matrix2d WeakTiltProjector(const std::vector<State>& states) {
  if (states.empty()) return Eigen::Matrix2d::Identity();
  using Design = Eigen::Matrix<double, 3, 2>;
  Design mean = Design::Zero();
  Eigen::Matrix2d scatter = Eigen::Matrix2d::Zero();
  size_t count = 0;
  for (const auto& state : states) {
    const Matrix3 r = state.Rotation();
    Design design;
    design.col(0) = -r.row(1).transpose();
    design.col(1) = r.row(0).transpose();
    const Design delta = design - mean;
    mean += delta / double(++count);
    scatter += delta.transpose() * (design - mean);
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(scatter / double(count));
  if (eig.info() != Eigen::Success) return Eigen::Matrix2d::Identity();
  // Less than 5% RMS modulation of a horizontal gravity perturbation
  // leaves its effect nearly interchangeable with a body-fixed bias.
  constexpr double min_rms = .05;
  Eigen::Matrix2d projector = Eigen::Matrix2d::Zero();
  for (int i = 0; i < 2; ++i) {
    const auto axis = eig.eigenvectors().col(i);
    if (eig.eigenvalues()[i] < min_rms * min_rms)
      projector += axis * axis.transpose();
  }
  return projector;
}
}  // namespace keyframe::inertial
#endif
