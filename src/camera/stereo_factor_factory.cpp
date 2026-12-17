#include "tiger_vslam/stereo_factor_factory.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "tiger_vslam/bundle_solver_internal.h"
#include "tiger_vslam/reprojection_jacobian_internal.h"
namespace keyframe {
namespace {
struct LeftProjection {
  Projection projection;
  template <class T>
  bool operator()(const T* pose, const T* point, T* residuals) const {
    T stereo_residuals[3];
    if (!projection(pose, point, stereo_residuals)) return false;
    residuals[0] = stereo_residuals[0];
    residuals[1] = stereo_residuals[1];
    return true;
  }
};

template <int Residuals>
class RectifiedProjection final : public ceres::SizedCostFunction<Residuals, 6, 3> {
 public:
  RectifiedProjection(Camera camera, Observation observation)
      : projection_{camera, std::move(observation)} {}

  bool Evaluate(double const* const* p, double* residuals,
                double** jacobians) const override {
    Vector3 local;
    ceres::AngleAxisRotatePoint(p[0], p[1], local.data());
    local += Eigen::Map<const Vector3>(p[0] + 3);
    const auto& camera = projection_.camera;
    const auto& measurement = projection_.feature;
    const double px = camera.fx;
    const double py = camera.fy;
    const double z = local.z() > .01 ? local.z() : .01;
    const double u = px * local.x() / z + camera.cx;
    residuals[0] = (u - measurement.pixel.x) * measurement.weight;
    residuals[1] = (py * local.y() / z + camera.cy - measurement.pixel.y) *
                   measurement.weight;
    if constexpr (Residuals == 3)
      residuals[2] = (u - px * camera.baseline / z - measurement.right) *
                     measurement.weight;
    if (!jacobians || (!jacobians[0] && !jacobians[1])) return true;
    const double dz = local.z() > .01 ? 1. / (z * z) : 0.;
    Eigen::Matrix<double, Residuals, 3> derivative;
    derivative.row(0) << px / z, 0., -px * local.x() * dz;
    derivative.row(1) << 0., py / z, -py * local.y() * dz;
    if constexpr (Residuals == 3)
      derivative.row(2) << px / z, 0., px * (camera.baseline - local.x()) * dz;
    derivative *= measurement.weight;
    WriteReprojectionJacobians(derivative, p[0],
                               Eigen::Map<const Vector3>(p[1]), jacobians);
    return true;
  }

 private:
  Projection projection_;
};

// Own the existing projection cost, applying only sensor whitening. The inner
// factor already applies the observation's square-root patch information.
template <int Residuals>
class WhitenedCost : public ceres::CostFunction {
 public:
  using Whitening = Eigen::Matrix<double, Residuals, Residuals>;
  WhitenedCost(std::unique_ptr<ceres::CostFunction> inner, const Whitening& w)
      : inner_(std::move(inner)), whitening_(w), identity_(w.isIdentity(0.)) {
    set_num_residuals(Residuals);
    *mutable_parameter_block_sizes() = inner_->parameter_block_sizes();
  }
  bool Evaluate(double const* const* parameters, double* residuals,
                double** jacobians) const override {
    if (!inner_->Evaluate(parameters, residuals, jacobians)) return false;
    Eigen::Map<Eigen::Matrix<double, Residuals, 1>> r(residuals);
    if (!identity_) r = (whitening_ * r).eval();
    if (!r.allFinite()) return false;
    return !jacobians ||
           (WhitenJacobian<6>(jacobians[0]) &&
            WhitenJacobian<3>(jacobians[1]));
  }

 private:
  std::unique_ptr<ceres::CostFunction> inner_;
  Whitening whitening_;
  bool identity_;

  template <int Columns>
  bool WhitenJacobian(double* jacobian) const {
    if (!jacobian) return true;
    Eigen::Map<Eigen::Matrix<double, Residuals, Columns, Eigen::RowMajor>> j(jacobian);
    if (!identity_) j = (whitening_ * j).eval();
    return j.allFinite();
  }
};
}  // namespace
StereoFactorFactory::StereoFactorFactory(
    Camera camera, std::shared_ptr<const StereoObservationGeometry> geometry,
    SessionId expected_session, std::shared_ptr<const ObservationNoise> noise)
    : camera_(camera),
      geometry_(std::move(geometry)),
      expected_session_(expected_session),
      noise_(std::move(noise)) {
  if (geometry_) {
    const bool raw = kind() == StereoFactorKind::kModelPixel;
    if (!noise_) noise_ = DefaultObservationNoise(raw);
    if (noise_->domain() != (raw ? "raw_sensor_pixel" : "rectified_pixel"))
      throw std::invalid_argument("factory noise coordinate domain mismatch");
  }
  if (geometry_ && kind() == StereoFactorKind::kRectifiedStereo) {
    const auto& bound = geometry_->camera();
    const std::array<double, 5> supplied{camera_.fx, camera_.fy, camera_.cx,
                                         camera_.cy, camera_.baseline};
    const std::array<double, 5> expected{bound.fx, bound.fy, bound.cx, bound.cy,
                                         bound.baseline};
    for (size_t i = 0; i < supplied.size(); ++i)
      if (!std::isfinite(supplied[i]) || !std::isfinite(expected[i]) ||
          std::abs(supplied[i] - expected[i]) >
              1e-9 *
                  std::max({1., std::abs(supplied[i]), std::abs(expected[i])}))
        throw std::invalid_argument(
            "factory Camera differs from bound rectified calibration");
  }
  if (geometry_ && kind() == StereoFactorKind::kModelPixel)
    model_costs_ =
        std::make_shared<StereoProjectionCosts>(geometry_->workingModel());
}
bool StereoFactorFactory::ValidMeasurement(const Observation& o) const {
  return ValidateMeasurement(o, nullptr);
}
bool StereoFactorFactory::ValidateMeasurement(const Observation& o,
                                              Vector3* left_bearing) const {
  if (geometry_) {
    if (!o.binding || o.binding->geometry != geometry_ ||
        o.binding->noise != noise_ || !o.binding->session ||
        (expected_session_ && o.binding->session != expected_session_))
      return false;
    try {
      ValidateObservationMeasurement(o);
    } catch (const std::exception&) {
      return false;
    }
  }
  if (model_costs_) {
    Vector3 left, right;
    const auto& rig = geometry_->workingModel()->rig();
    return rig.UnprojectLeft({o.pixel.x, o.pixel.y},
                             left_bearing ? *left_bearing : left) &&
           (o.right < 0 || rig.UnprojectRight({o.right, o.right_y}, right));
  }
  if (geometry_) return true;
  return std::isfinite(o.pixel.x) && std::isfinite(o.pixel.y) &&
         std::isfinite(o.right) && std::isfinite(o.weight) && o.weight > 0;
}
std::unique_ptr<ceres::CostFunction> StereoFactorFactory::MakeCost(
    const Observation& o) const {
  if (!ValidMeasurement(o))
    throw std::invalid_argument(
        "observation does not match stereo factor contract");
  std::unique_ptr<ceres::CostFunction> inner;
  if (model_costs_) {
    inner = model_costs_->MakeCost(o);
  } else if (geometry_ && o.right >= 0) {
    inner = std::make_unique<RectifiedProjection<3>>(camera_, o);
  } else if (geometry_) {
    inner = std::make_unique<RectifiedProjection<2>>(camera_, o);
  } else if (o.right >= 0) {
    inner.reset(BundleCost(camera_, o));
  } else {
    inner = std::make_unique<ceres::AutoDiffCostFunction<LeftProjection, 2, 6, 3>>(
        new LeftProjection{{camera_, o}});
  }
  if (!geometry_) return inner;
  const auto left = noise_->Whitening(false);
  if (o.right < 0)
    return std::make_unique<WhitenedCost<2>>(std::move(inner), left);
  if (model_costs_) {
    Eigen::Matrix4d w = Eigen::Matrix4d::Zero();
    w.topLeftCorner<2, 2>() = left;
    w.bottomRightCorner<2, 2>() = noise_->Whitening(true);
    return std::make_unique<WhitenedCost<4>>(std::move(inner), w);
  }
  Matrix3 w = Matrix3::Zero();
  w.topLeftCorner<2, 2>() = left;
  w(2, 2) = 1 / noise_->config().right.sigma_u;
  return std::make_unique<WhitenedCost<3>>(std::move(inner), w);
}
bool StereoFactorFactory::TrackingResidualSquared(const CameraPose& pose,
                                                  const Variables& variables,
                                                  const Observation& o,
                                                  const Vector3& point,
                                                  double& squared) const {
  if (!point.allFinite()) return false;
  const Vector3 local = pose.Transform(point);
  const bool stereo = o.right >= 0;
  double residuals[4];
  int rows = 2;
  if (model_costs_) {
    const auto& rig = geometry_->workingModel()->rig();
    Eigen::Vector2d pixel;
    if (!rig.ProjectLeft(local, pixel) ||
        (stereo && !rig.ProjectRight(local, pixel)))
      return false;

    // The solver evaluates the serialized angle-axis pose after the original
    // pose has passed the projection-domain check.
    Vector3 solver_local;
    ceres::AngleAxisRotatePoint(variables.data.data(), point.data(),
                                solver_local.data());
    for (int i = 0; i < 3; ++i) solver_local[i] += variables.data[i + 3];
    if (!rig.ProjectLeft(solver_local, pixel)) return false;
    residuals[0] = o.weight * (pixel.x() - o.pixel.x);
    residuals[1] = o.weight * (pixel.y() - o.pixel.y);
    if (stereo) {
      Vector3 other = rig.translation();
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          other[i] += rig.rotation()(i, j) * solver_local[j];
      if (!rig.right().project(other, pixel)) return false;
      Eigen::Map<Eigen::Vector2d> right(residuals + 2);
      right = o.weight * (pixel - Eigen::Vector2d(o.right, o.right_y));
      right = (noise_->Whitening(true) * right).eval();
      rows = 4;
    }
  } else {
    if (!local.allFinite() || local.z() <= .05) return false;
    Projection{camera_, o}(variables.data.data(), point.data(), residuals);
    if (stereo) {
      residuals[2] *= 1 / noise_->config().right.sigma_u;
      rows = 3;
    }
  }
  Eigen::Map<Eigen::Vector2d> left(residuals);
  left = (noise_->Whitening(false) * left).eval();
  squared = 0;
  for (int i = 0; i < rows; ++i) squared += residuals[i] * residuals[i];
  return std::isfinite(squared);
}
bool StereoFactorFactory::Inlier(const CameraPose& pose, const Observation& o,
                                 const Landmark& point,
                                 double threshold) const {
  return ValidMeasurement(o) &&
         InlierForValidatedMeasurement(pose, o, point, threshold);
}
bool StereoFactorFactory::InlierWithScale(const CameraPose& pose,
                                          const Observation& o,
                                          const Landmark& point,
                                          double threshold_scale) const {
  if (!ValidMeasurement(o) || !(threshold_scale >= 1.0) ||
      !std::isfinite(threshold_scale))
    return false;
  if (geometry_)
    return InlierForValidatedMeasurementScaled(pose, o, point, 2.5,
                                               threshold_scale);
  return BundleInlier(camera_, pose, o, point,
                      2.5 * std::sqrt(threshold_scale));
}
bool StereoFactorFactory::InlierForValidatedMeasurement(
    const CameraPose& pose, const Observation& o, const Landmark& point,
    double threshold) const {
  return InlierForValidatedMeasurementScaled(pose, o, point, threshold, 1.0);
}
bool StereoFactorFactory::InlierForValidatedMeasurementScaled(
    const CameraPose& pose, const Observation& o, const Landmark& point,
    double threshold, double threshold_scale) const {
  if (geometry_) {
    const Vector3 local = pose.Transform(point.position);
    Eigen::Vector2d left, right;
    if (model_costs_) {
      const auto& rig = geometry_->workingModel()->rig();
      if (!rig.ProjectLeft(local, left) ||
          (o.right >= 0 && !rig.ProjectRight(local, right)))
        return false;
    } else {
      if (!local.allFinite() || local.z() <= .05) return false;
      left = {camera_.fx * local.x() / local.z() + camera_.cx,
              camera_.fy * local.y() / local.z() + camera_.cy};
      right.x() = left.x() - camera_.fx * camera_.baseline / local.z();
    }
    const Eigen::Vector2d l = noise_->Whitening(false) *
                              (left - Eigen::Vector2d(o.pixel.x, o.pixel.y)) *
                              o.weight;
    double squared = l.squaredNorm();
    int dof = 2;
    if (o.right >= 0) {
      if (model_costs_) {
        const Eigen::Vector2d r =
            noise_->Whitening(true) *
            (right - Eigen::Vector2d(o.right, o.right_y)) * o.weight;
        squared += r.squaredNorm();
        dof = 4;
      } else {
        const double r =
            (right.x() - o.right) * o.weight / noise_->config().right.sigma_u;
        squared += r * r;
        dof = 3;
      }
    }
    return std::isfinite(squared) &&
           squared < threshold_scale * noise_->ChiSquareThreshold(dof);
  }
  return BundleInlier(camera_, pose, o, point,
                      threshold * std::sqrt(threshold_scale));
}
bool StereoFactorFactory::Valid(const CameraPose& pose, const Observation& o,
                                const Landmark& point) const {
  if (!ValidMeasurement(o)) return false;
  if (model_costs_) return model_costs_->Valid(pose, o, point);
  const auto local = pose.Transform(point.position);
  return local.allFinite() && local.z() > .05;
}
}  // namespace keyframe
