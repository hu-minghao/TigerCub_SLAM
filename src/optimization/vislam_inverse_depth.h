#ifndef TIGER_VSLAM_VISLAM_INVERSE_DEPTH_H_
#define TIGER_VSLAM_VISLAM_INVERSE_DEPTH_H_

#include <algorithm>
#include <cmath>
#include <ceres/local_parameterization.h>
#include "tiger_vslam/euroc.h"

namespace keyframe::inertial {
// A three-dimensional inverse-depth chart (u, v, log(1/z)) anchored at the
// linearization pose of an observing camera. The bearing remains adjustable:
// the host pixel is noisy and gets exactly one residual like the other views.
// Ceres keeps XYZ at the API boundary; the solver and QR see local columns.
class InverseDepth final : public ceres::LocalParameterization {
 public:
  explicit InverseDepth(const CameraPose& world_from_camera)
      : anchor_(world_from_camera) {}
  int GlobalSize() const override { return 3; }
  int LocalSize() const override { return 3; }
  bool Plus(const double* x, const double* delta, double* result) const override {
    const Vector3 local = Local(x);
    // Ceres also evaluates Plus(x, -gradient) for convergence testing.
    // A log update stays in front of the anchor even on this unscaled
    // step. Bound the exponential to keep the numerical trial finite.
    const double relative = std::expm1(std::clamp(-delta[2], -20., 20.));
    const Vector3 step = relative * local +
        ((1. + relative) * local.z()) * Vector3(delta[0], delta[1], 0.);
    Eigen::Map<Vector3> out(result);
    out = Eigen::Map<const Vector3>(x) + anchor_.rotation * step;
    return out.allFinite();
  }
  bool ComputeJacobian(const double* x, double* data) const override {
    const Vector3 local = Local(x);
    Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> j(data);
    j.leftCols<2>() = local.z() * anchor_.rotation.leftCols<2>();
    j.col(2) = -anchor_.rotation * local;
    return local.z() > 0. && j.allFinite();
  }

 private:
  Vector3 Local(const double* x) const {
    return anchor_.rotation.transpose() *
           (Eigen::Map<const Vector3>(x) - anchor_.translation);
  }
  CameraPose anchor_;
};
}  // namespace keyframe::inertial
#endif
