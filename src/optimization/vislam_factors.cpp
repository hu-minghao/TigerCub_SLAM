#include "vislam_factors.h"

#include "tiger_vslam/stereo_factor_factory.h"

namespace keyframe::inertial {
uint64_t MeasurementKey(const Observation& obs) {
  // A landmark can be re-associated by map fusion. The original group
  // identifies a pixel measurement independently of the current point id.
  return obs.binding ? obs.binding->group : static_cast<uint64_t>(obs.point);
}
namespace {
using RowMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
Matrix3 Hat(const Vector3& a) {
  Matrix3 h;
  h << 0, -a.z(), a.y(), a.z(), 0, -a.x(), -a.y(), a.x(), 0;
  return h;
}
Matrix3 Right(const Vector3& a) {
  const double t = a.norm();
  const Matrix3 h = Hat(a);
  if (t < 1e-5) return Matrix3::Identity() - .5 * h + h * h / 6;
  return Matrix3::Identity() - ((1 - std::cos(t)) / (t * t)) * h +
         ((t - std::sin(t)) / (t * t * t)) * h * h;
}
Matrix3 Rotation(const double* x) {
  const Eigen::Map<const Vector3> a(x);
  const double t = a.norm();
  if (t < 1e-12) return Matrix3::Identity();
  return Eigen::AngleAxisd(t, a / t).toRotationMatrix();
}

// Use the factory's actual whitened raw/rectified camera model at each
// nonlinear iteration. The state and point are in metric gravity coordinates.
class Pixel final : public ceres::CostFunction {
 public:
  Pixel(const WindowGeometry& geometry, const Observation& obs)
      : projection_(geometry.factory->MakeCost(obs)),
        camera_from_body_(Inverse(geometry.body_from_camera)),
        scale_(geometry.scale) {
    set_num_residuals(projection_->num_residuals());
    *mutable_parameter_block_sizes() = {15, 3};
  }
  bool Evaluate(double const* const* p, double* residual,
                double** jac) const override {
    const Matrix3 body_from_world = Rotation(p[0]).transpose();
    const Vector3 b = body_from_world * (Eigen::Map<const Vector3>(p[1]) -
                                         Eigen::Map<const Vector3>(p[0] + 3));
    const Vector3 pc = camera_from_body_.Transform(b) / scale_;
    const double identity[6]{};
    const double* params[] = {identity, pc.data()};
    double data[12];
    double* inner[] = {nullptr, data};
    if (!projection_->Evaluate(params, residual, jac ? inner : nullptr))
      return false;
    if (!jac) return true;
    const int n = num_residuals();
    const Eigen::Matrix<double, Eigen::Dynamic, 3, 0, 4, 3> d =
        Eigen::Map<const RowMatrix>(data, n, 3) * camera_from_body_.rotation /
        scale_;
    if (jac[0]) {
      Eigen::Map<RowMatrix> j(jac[0], n, 15);
      j.leftCols<3>() = d * Hat(b) * Right(Eigen::Map<const Vector3>(p[0]));
      j.middleCols<3>(3) = -d * body_from_world;
      j.rightCols<9>().setZero();
    }
    if (jac[1]) Eigen::Map<RowMatrix>(jac[1], n, 3) = d * body_from_world;
    return true;
  }

 private:
  std::unique_ptr<ceres::CostFunction> projection_;
  CameraPose camera_from_body_;
  double scale_;
};

class MarginalPrior final : public ceres::CostFunction {
 public:
  explicit MarginalPrior(const WindowPrior& prior) : prior_(prior) {
    set_num_residuals(prior.root.rows());
    mutable_parameter_block_sizes()->assign(prior.ids.size(), 15);
  }
  bool Evaluate(double const* const* p, double* residual,
                double** jac) const override {
    Eigen::Map<Eigen::VectorXd> r(residual, num_residuals());
    r = prior_.offset;
    for (size_t i = 0; i < prior_.ids.size(); ++i) {
      const auto& origin = prior_.reference[i];
      Eigen::Matrix<double, 15, 1> d;
      const Eigen::AngleAxisd a(origin.Rotation().transpose() * Rotation(p[i]));
      d.head<3>() = a.angle() * a.axis();
      for (int k = 3; k < 15; ++k) d[k] = p[i][k] - origin.pose[k];
      const auto block = prior_.root.middleCols<15>(15 * i);
      r.noalias() += block * d;
      if (jac && jac[i]) {
        Eigen::Map<RowMatrix> j(jac[i], num_residuals(), 15);
        j = block;
        j.leftCols<3>() = block.leftCols<3>() * RightInverse(d.head<3>()) *
                          Right(Eigen::Map<const Vector3>(p[i]));
      }
    }
    return r.allFinite();
  }

 private:
  WindowPrior prior_;
};
}  // namespace
Matrix3 RightInverse(const Vector3& a) {
  const double t = a.norm();
  const Matrix3 h = Hat(a);
  const double c =
      t < 1e-5 ? 1. / 12 : (1 - .5 * t / std::tan(.5 * t)) / (t * t);
  return Matrix3::Identity() + .5 * h + c * h * h;
}
ceres::CostFunction* PixelCost(const WindowGeometry& geometry,
                               const Observation& obs) {
  return new Pixel(geometry, obs);
}
ceres::CostFunction* PriorCost(const WindowPrior& prior) {
  return new MarginalPrior(prior);
}
}  // namespace keyframe::inertial
