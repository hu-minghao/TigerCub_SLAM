#include "tiger_vslam/camera_projection_cost.h"

#include <ceres/autodiff_cost_function.h>
#include <ceres/rotation.h>
#include <ceres/sized_cost_function.h>

#include <cmath>
#include <stdexcept>
#include <utility>

#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/reprojection_jacobian_internal.h"

namespace keyframe {
namespace {
class Projection : public ceres::SizedCostFunction<2, 3> {
 public:
  explicit Projection(std::shared_ptr<const CameraModel> camera)
      : camera_(std::move(camera)) {
    if (!camera_) throw std::invalid_argument("null camera model");
  }
  bool Evaluate(double const* const* parameters, double* residuals,
                double** jacobians) const override {
    const Eigen::Map<const Eigen::Vector3d> point(parameters[0]);
    Eigen::Vector2d pixel;
    if (jacobians && jacobians[0]) {
      Eigen::Matrix<double, 2, 3> jacobian;
      if (!camera_->ProjectWithJacobian(point, pixel, jacobian)) return false;
      Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> result(
          jacobians[0]);
      result = jacobian;
    } else if (!camera_->project(point, pixel)) {
      return false;
    }
    Eigen::Map<Eigen::Vector2d> result(residuals);
    result = pixel;
    return true;
  }

 private:
  std::shared_ptr<const CameraModel> camera_;
};
}  // namespace
CameraProjectionCost::CameraProjectionCost(
    std::shared_ptr<const CameraModel> camera)
    : projection_(new Projection(std::move(camera))) {}
namespace {
template <bool Stereo>
class Reprojection final : public ceres::SizedCostFunction<Stereo ? 4 : 2, 6, 3> {
 public:
  Reprojection(std::shared_ptr<const StereoModelContext> context, Observation observation)
      : context_(std::move(context)), observation_(std::move(observation)) {}

  bool Evaluate(double const* const* parameters, double* residual,
                double** jacobians) const override {
    const double* pose = parameters[0];
    const Eigen::Map<const Vector3> point(parameters[1]);
    const bool derivatives = jacobians && (jacobians[0] || jacobians[1]);
    const auto& rig = context_->rig();
    Eigen::Matrix<double, Stereo ? 4 : 2, 3> derivative;
    Eigen::Matrix<double, 2, 3> projection;
    Vector3 local;
    Eigen::Vector2d pixel;
    ceres::AngleAxisRotatePoint(pose, point.data(), local.data());
    local += Eigen::Map<const Vector3>(pose + 3);
    if (!(derivatives ? rig.left().ProjectWithJacobian(local, pixel, projection)
                      : rig.left().project(local, pixel)))
      return false;
    residual[0] = observation_.weight * (pixel.x() - observation_.pixel.x);
    residual[1] = observation_.weight * (pixel.y() - observation_.pixel.y);
    if (derivatives) derivative.template topRows<2>() = projection;
    if constexpr (Stereo) {
      Vector3 other;
      for (int i = 0; i < 3; ++i) {
        other[i] = rig.translation()[i];
        for (int j = 0; j < 3; ++j) other[i] += rig.rotation()(i, j) * local[j];
      }
      if (!(derivatives ? rig.right().ProjectWithJacobian(other, pixel, projection)
                        : rig.right().project(other, pixel)))
        return false;
      residual[2] = observation_.weight * (pixel.x() - observation_.right);
      residual[3] = observation_.weight * (pixel.y() - observation_.right_y);
      if (derivatives) derivative.template bottomRows<2>() = projection * rig.rotation();
    }
    if (derivatives) {
      derivative *= observation_.weight;
      WriteReprojectionJacobians(derivative, pose, point, jacobians);
    }
    return true;
  }

 private:
  std::shared_ptr<const StereoModelContext> context_;
  Observation observation_;
};
bool Normalize(const Observation& observation) {
  if (!std::isfinite(observation.pixel.x) ||
      !std::isfinite(observation.pixel.y) ||
      !std::isfinite(observation.right) ||
      !std::isfinite(observation.right_y) ||
      !std::isfinite(observation.weight) || observation.weight <= 0)
    return false;
  if (observation.right < 0 && observation.right_y >= 0) return false;
  if (observation.right >= 0 && observation.right_y < 0) return false;
  return true;
}
}  // namespace
StereoProjectionCosts::StereoProjectionCosts(
    std::shared_ptr<const StereoModelContext> context)
    : context_(std::move(context)) {
  if (!context_) throw std::invalid_argument("null stereo model context");
}
std::unique_ptr<ceres::CostFunction> StereoProjectionCosts::MakeCost(
    const Observation& input) const {
  Observation observation = input;
  if (!Normalize(observation))
    throw std::invalid_argument("invalid stereo observation");
  if (observation.right >= 0)
    return std::make_unique<Reprojection<true>>(context_, observation);
  return std::make_unique<Reprojection<false>>(context_, observation);
}
bool StereoProjectionCosts::ValidMeasurement(const Observation& input) const {
  Observation observation = input;
  return Normalize(observation);
}
bool StereoProjectionCosts::Valid(const CameraPose& pose,
                                  const Observation& input,
                                  const Landmark& point) const {
  Observation observation = input;
  if (!Normalize(observation)) return false;
  const Eigen::Vector3d local = pose.Transform(point.position);
  Eigen::Vector2d pixel;
  return context_->rig().ProjectLeft(local, pixel) &&
         (observation.right < 0 || context_->rig().ProjectRight(local, pixel));
}
bool StereoProjectionCosts::Inlier(const CameraPose& pose,
                                   const Observation& input,
                                   const Landmark& point,
                                   double threshold) const {
  Observation observation = input;
  if (!std::isfinite(threshold) || threshold <= 0 || !Normalize(observation))
    return false;
  const Eigen::Vector3d local = pose.Transform(point.position);
  Eigen::Vector2d pixel;
  if (!context_->rig().ProjectLeft(local, pixel) ||
      (pixel - Eigen::Vector2d(observation.pixel.x, observation.pixel.y))
              .norm() >= threshold)
    return false;
  if (observation.right < 0) return true;
  return context_->rig().ProjectRight(local, pixel) &&
         (pixel - Eigen::Vector2d(observation.right, observation.right_y))
                 .norm() < threshold;
}
}  // namespace keyframe
