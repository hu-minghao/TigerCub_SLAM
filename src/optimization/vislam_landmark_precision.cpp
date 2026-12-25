#include "vislam_landmark_precision.h"

#include <Eigen/Cholesky>
#include <cmath>
#include <memory>
#include <stdexcept>

#include "vislam_factors.h"

namespace keyframe::inertial {

void LandmarkPrecision::Observe(const ViewProjection& camera,
                                const ObservationNoise& noise,
                                const CameraPose& pose, const Vector3& position,
                                const Observation& observation) {
  using Jacobian = Eigen::Matrix<double, 2, 3>;
  const auto p = pose.Transform(position);
  Eigen::Vector2d pixel;
  Jacobian j;
  const double w = observation.weight;
  if (!(w > 0.) || !std::isfinite(w) || !camera.LeftJacobian(p, pixel, j))
    return;
  const Jacobian left = noise.Whitening(false) * (j * pose.rotation) * w;
  information_.noalias() += left.transpose() * left;

  if (observation.right < 0. || !camera.Visible(p, observation, 1., .9) ||
      !camera.RightJacobian(p, pixel, j))
    return;
  if (camera.raw()) {
    const Jacobian right = noise.Whitening(true) * (j * pose.rotation) * w;
    information_.noalias() += right.transpose() * right;
  } else {
    // The rectified right image adds only an abscissa. Its row was
    // already used by the left residual.
    const Eigen::RowVector3d right =
        j.row(0) * pose.rotation * w / noise.config().right.sigma_u;
    information_.noalias() += right.transpose() * right;
  }
  ++stereo_views_;
}

std::optional<ArchivedPrecision> LandmarkPrecision::Freeze(double sigma) const {
  if (!(sigma > 0.) || !std::isfinite(sigma) || !information_.allFinite())
    return std::nullopt;
  const Eigen::LDLT<Matrix3> factor(information_);
  if (factor.info() != Eigen::Success || factor.vectorD().minCoeff() <= 1.e-6)
    return std::nullopt;
  const Matrix3 covariance = sigma * sigma * factor.solve(Matrix3::Identity());
  if (!covariance.allFinite()) return std::nullopt;
  return ArchivedPrecision{covariance, stereo_views_ >= 2};
}

std::optional<Eigen::Matrix2d> ArchivedPrecision::Whitening(
    const ViewProjection& camera, const ObservationNoise& noise,
    const CameraPose& pose, const Vector3& position) const {
  Eigen::Vector2d pixel;
  Eigen::Matrix<double, 2, 3> jacobian;
  if (!camera.LeftJacobian(pose.Transform(position), pixel, jacobian))
    return {};
  const Eigen::Matrix<double, 2, 3> j =
      noise.Whitening(false) * (jacobian * pose.rotation);
  // Depth uncertainty is concentrated along the epipolar direction.
  // Keep the perpendicular information and both off-diagonal terms.
  Eigen::Matrix2d c = j * covariance * j.transpose();
  const double floor = stereo ? .7 : 2.;
  c.diagonal().array() += floor * floor;
  if (!c.allFinite()) return {};
  const Eigen::LLT<Eigen::Matrix2d> llt(c);
  if (llt.info() != Eigen::Success) return {};
  Eigen::Matrix2d w = llt.matrixL().solve(Eigen::Matrix2d::Identity());
  if (!w.allFinite()) return {};
  return w;
}

namespace {
class ArchivedPixel final : public ceres::SizedCostFunction<2, 6> {
 public:
  ArchivedPixel(const WindowGeometry& geometry, const Observation& pixel,
                const Vector3& position, const Eigen::Matrix2d& whitening)
      : cost_(PixelCost(geometry, pixel)), point_(position), w_(whitening) {
    if (cost_->num_residuals() != 2 || !w_.allFinite())
      throw std::invalid_argument("Expected a whitened left pixel");
  }

  bool Evaluate(double const* const* p, double* r, double** jac) const override {
    const double* blocks[] = {p[0], point_.data()};
    double* rows[] = {jac ? jac[0] : nullptr, nullptr};
    if (!cost_->Evaluate(blocks, r, rows[0] ? rows : nullptr)) return false;
    Eigen::Map<Eigen::Vector2d> residual(r);
    residual = (w_ * residual).eval();
    if (rows[0]) {
      Eigen::Map<Eigen::Matrix<double, 2, 6, Eigen::RowMajor>> j(rows[0]);
      j = (w_ * j).eval();
    }
    return residual.allFinite();
  }

 private:
  std::unique_ptr<ceres::CostFunction> cost_;
  Vector3 point_;
  Eigen::Matrix2d w_;
};
}  // namespace

ceres::CostFunction* ArchivedPixelCost(const WindowGeometry& geometry,
                                       const Observation& pixel,
                                       const Vector3& position,
                                       const Eigen::Matrix2d& whitening) {
  return new ArchivedPixel(geometry, pixel, position, whitening);
}
}  // namespace keyframe::inertial
