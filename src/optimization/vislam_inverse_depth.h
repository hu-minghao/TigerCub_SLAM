#ifndef TIGER_VSLAM_VISLAM_INVERSE_DEPTH_H_
#define TIGER_VSLAM_VISLAM_INVERSE_DEPTH_H_

#include <algorithm>
#include <cmath>
#include <ceres/version.h>
#include "tiger_vslam/ceres_manifold_compat.h"
#include "tiger_vslam/euroc.h"

namespace keyframe::inertial {
// A three-dimensional inverse-depth chart (u, v, log(1/z)) anchored at the
// linearization pose of an observing camera. The bearing remains adjustable:
// the host pixel is noisy and gets exactly one residual like the other views.
// Ceres keeps XYZ at the API boundary; the solver and QR see local columns.
class InverseDepth final : public ceres_compat::CustomParameterization {
 public:
  explicit InverseDepth(const CameraPose& world_from_camera)
      : anchor_(world_from_camera) {}
#if TIGER_CERES_HAS_MANIFOLD
  int AmbientSize() const override { return 3; }
  int TangentSize() const override { return 3; }
  bool PlusJacobian(const double* x, double* data) const override {
    return Jacobian(x, data);
  }
  bool Minus(const double* y, const double* x, double* delta) const override {
    const Vector3 local_x = Local(x), local_y = Local(y);
    if (local_x.z() <= 0. || local_y.z() <= 0.) return false;
    const double scale = local_y.z() / local_x.z();
    const double relative = -std::log(scale);
    delta[0] = (local_y.x() / scale - local_x.x()) / local_x.z();
    delta[1] = (local_y.y() / scale - local_x.y()) / local_x.z();
    delta[2] = relative;
    return std::isfinite(delta[0]) && std::isfinite(delta[1]) &&
           std::isfinite(delta[2]);
  }
  bool MinusJacobian(const double* x, double* data) const override {
    const Vector3 v = Local(x);
    if (!(v.z() > 0.)) return false;
    // d(u, v, log(1/z))/dXYZ is the inverse of the Plus chart.
    Matrix3 chart = Matrix3::Identity();
    chart.col(2) = -v / v.z();
    Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> j(data);
    j = chart * anchor_.rotation.transpose() / v.z();
    return j.allFinite();
  }
  // Compatibility spelling used by the chart unit test across Ceres versions.
  bool ComputeJacobian(const double* x, double* data) const {
    return Jacobian(x, data);
  }
#else
  int GlobalSize() const override { return 3; }
  int LocalSize() const override { return 3; }
  bool ComputeJacobian(const double* x, double* data) const override {
    return Jacobian(x, data);
  }
#endif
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

 private:
  bool Jacobian(const double* x, double* data) const {
    const Vector3 local = Local(x);
    Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> j(data);
    j.leftCols<2>() = local.z() * anchor_.rotation.leftCols<2>();
    j.col(2) = -anchor_.rotation * local;
    return local.z() > 0. && j.allFinite();
  }
  Vector3 Local(const double* x) const {
    return anchor_.rotation.transpose() *
           (Eigen::Map<const Vector3>(x) - anchor_.translation);
  }
  CameraPose anchor_;
};
}  // namespace keyframe::inertial
#endif
