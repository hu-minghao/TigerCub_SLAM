#include "tiger_vslam/landmark_quality.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>

#include "tiger_vslam/stereo_factor_factory.h"

namespace keyframe {
static LandmarkQuality Evaluate(const StereoFactorFactory& factory,
                                const Observation& observation,
                                const Vector3& point_left, Matrix3* normal) {
  LandmarkQuality result;
  const auto fail = [&](LandmarkQualityReason reason) {
    result.reason = reason;
    return result;
  };
  // Unbound legacy costs have no sensor-noise contract for this statistic.
  if (!factory.geometry() || !factory.noise() ||
      !factory.ValidMeasurement(observation))
    return fail(LandmarkQualityReason::kInvalidMeasurement);
  if (!point_left.allFinite()) return fail(LandmarkQualityReason::kNonfinite);
  const bool raw = factory.kind() == StereoFactorKind::kModelPixel;
  const bool stereo = observation.right >= 0;
  result.dof = stereo ? (raw ? 4 : 3) : 2;
  result.chi_square_threshold = factory.noise()->ChiSquareThreshold(result.dof);
  const double distance = raw ? point_left.norm() : point_left.z();
  if (!std::isfinite(distance)) return fail(LandmarkQualityReason::kNonfinite);
  if (!raw && distance <= 0)
    return fail(LandmarkQualityReason::kNonpositiveRange);

  const auto& rig = factory.geometry()->workingModel()->rig();
  Eigen::Vector2d pixel;
  if (!rig.ProjectLeft(point_left, pixel) ||
      (stereo && !rig.ProjectRight(point_left, pixel)))
    return fail(LandmarkQualityReason::kInvalidGeometry);
  Vector3 left_ray, right_ray;
  if (!rig.UnprojectLeft({observation.pixel.x, observation.pixel.y},
                         left_ray) ||
      (stereo &&
       !rig.UnprojectRight(
           {observation.right, raw ? observation.right_y : observation.pixel.y},
           right_ray)))
    return fail(LandmarkQualityReason::kInvalidGeometry);
  if (raw && (!(left_ray.dot(point_left) > 0) ||
              (stereo && !(right_ray.dot(rig.rotation() * point_left +
                                         rig.translation()) > 0))))
    return fail(LandmarkQualityReason::kNonpositiveRange);
  if (stereo) {
    const double cosine = left_ray.dot(rig.rotation().transpose() * right_ray);
    result.parallax_radians = std::acos(std::clamp(cosine, -1., 1.));
  }

  auto cost = factory.MakeCost(observation);
  const auto& blocks = cost->parameter_block_sizes();
  if (blocks.size() != 2 || blocks[0] != 6 || blocks[1] != 3 ||
      cost->num_residuals() != result.dof)
    return fail(LandmarkQualityReason::kInvalidGeometry);
  const std::array<double, 6> pose{};
  const double* parameters[] = {pose.data(), point_left.data()};
  std::array<double, 4> residuals{};
  std::array<double, 12> point_jacobian{};
  double* jacobians[] = {nullptr, point_jacobian.data()};
  if (!cost->Evaluate(parameters, residuals.data(), jacobians))
    return fail(LandmarkQualityReason::kInvalidGeometry);
  using Rows = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
  const Eigen::Map<const Rows> jacobian(point_jacobian.data(), result.dof, 3);
  const Eigen::Map<const Eigen::VectorXd> residual(residuals.data(),
                                                   result.dof);
  if (!jacobian.allFinite() || !residual.allFinite())
    return fail(LandmarkQualityReason::kNonfinite);
  result.squared_error = residual.squaredNorm();
  if (!std::isfinite(result.squared_error))
    return fail(LandmarkQualityReason::kNonfinite);
  result.inlier = result.squared_error < result.chi_square_threshold;
  if (normal) *normal = jacobian.transpose() * jacobian;
  if (!stereo) return fail(LandmarkQualityReason::kMonocular);

  // The factory supplies both patch information and sensor whitening exactly
  // once. No robust loss and no history/pose uncertainty enter this Hessian.
  const Matrix3 information = jacobian.transpose() * jacobian;
  if (!information.allFinite()) return fail(LandmarkQualityReason::kNonfinite);
  const Eigen::SelfAdjointEigenSolver<Matrix3> eigen(information);
  if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
    return fail(LandmarkQualityReason::kNonfinite);
  const double largest = eigen.eigenvalues().maxCoeff();
  if (!(largest > 0) || !(eigen.eigenvalues().minCoeff() > largest * 1e-12))
    return fail(LandmarkQualityReason::kDegenerate);
  const Eigen::LDLT<Matrix3> factor(information);
  if (factor.info() != Eigen::Success)
    return fail(LandmarkQualityReason::kDegenerate);
  const Vector3 gradient =
      raw ? Vector3(point_left / distance) : Vector3::UnitZ();
  const double variance = gradient.dot(factor.solve(gradient));
  if (!std::isfinite(variance)) return fail(LandmarkQualityReason::kNonfinite);
  if (!(variance > 0)) return fail(LandmarkQualityReason::kDegenerate);
  const double sigma = std::sqrt(variance);
  const double relative_sigma = sigma / distance;
  if (!std::isfinite(relative_sigma))
    return fail(LandmarkQualityReason::kNonfinite);
  result.distance = distance;
  result.sigma = sigma;
  result.relative_sigma = relative_sigma;
  result.weak_depth = relative_sigma >= kWeakDepthRelativeSigma;
  result.reason = LandmarkQualityReason::kAvailable;
  return result;
}
LandmarkQuality EvaluateLandmarkQuality(const StereoFactorFactory& factory,
                                        const Observation& observation,
                                        const Vector3& point_left) {
  return Evaluate(factory, observation, point_left, nullptr);
}

void DepthEvidence::Add(const StereoFactorFactory& factory,
                        const CameraPose& camera,
                        const Observation& observation, const Vector3& point) {
  if (views_ == rays_.size()) return;
  const Vector3 delta = point - camera.Center();
  const double range = delta.norm();
  if (!(range > 0)) return;
  const Vector3 ray = delta / range;
  for (size_t i = 0; i < views_; ++i)
    if ((ray - rays_[i]).squaredNorm() < .005 * .005) return;
  Matrix3 normal;
  const auto quality = Evaluate(factory, observation, camera.Transform(point),
                                &normal);
  if (!quality.inlier || (!quality.available() &&
                          quality.reason != LandmarkQualityReason::kMonocular))
    return;
  if (!views_) range_ = range;
  rays_[views_++] = ray;
  information_ += camera.rotation.transpose() * normal * camera.rotation;
}

float DepthEvidence::Information(float previous) const {
  if (views_ < 3 || !information_.allFinite()) return previous;
  const Eigen::LDLT<Matrix3> factor(information_);
  if (factor.info() != Eigen::Success || !factor.isPositive() ||
      factor.vectorD().minCoeff() <= 1e-12 * factor.vectorD().maxCoeff())
    return previous;
  const double variance = rays_[0].dot(factor.solve(rays_[0]));
  if (!(variance > 0)) return previous;
  const double target = kWeakDepthRelativeSigma * range_;
  // Absolute information from this window, never accumulated across windows.
  return std::max(previous, float(std::min(1., target * target / variance)));
}

const char* LandmarkQualityReasonName(LandmarkQualityReason reason) {
  switch (reason) {
    case LandmarkQualityReason::kAvailable:
      return "available";
    case LandmarkQualityReason::kUnknownBirth:
      return "unknown_birth";
    case LandmarkQualityReason::kNoReference:
      return "no_reference";
    case LandmarkQualityReason::kNoInlierReference:
      return "no_inlier_reference";
    case LandmarkQualityReason::kMonocular:
      return "monocular";
    case LandmarkQualityReason::kInvalidMeasurement:
      return "invalid_measurement";
    case LandmarkQualityReason::kInvalidGeometry:
      return "invalid_geometry";
    case LandmarkQualityReason::kNonpositiveRange:
      return "nonpositive_range";
    case LandmarkQualityReason::kDegenerate:
      return "degenerate";
    case LandmarkQualityReason::kNonfinite:
      return "nonfinite";
  }
  return "nonfinite";
}
}  // namespace keyframe
