#include "tiger_vslam/stereo_camera_rig.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace keyframe {
namespace {
Eigen::Matrix3d Skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d m;
  m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return m;
}
}  // namespace

StereoCameraRig::StereoCameraRig(
    std::shared_ptr<const CameraModel> left_camera,
    std::shared_ptr<const CameraModel> right_camera,
    const Eigen::Matrix3d& rotation, const Eigen::Vector3d& translation,
    bool monocular)
    : left_(std::move(left_camera)),
      right_(std::move(right_camera)),
      rotation_(rotation),
      translation_(translation) {
  baseline_ = translation.norm();
  if (!left_ || !right_ || !rotation.allFinite() || !translation.allFinite() ||
      !std::isfinite(baseline_) || (monocular ? baseline_ != 0 : baseline_ <= 0) ||
      (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() >
          1e-6 ||
      std::abs(rotation.determinant() - 1) > 1e-6)
    throw std::runtime_error(
        "Stereo rig needs valid models, rotation and non-zero baseline");
  essential_.setZero();
  if (!monocular) essential_ = Skew(translation / baseline_) * rotation;
}

bool StereoCameraRig::UnprojectLeft(const Eigen::Vector2d& pixel,
                                    Eigen::Vector3d& bearing) const {
  return left_->unproject(pixel, bearing);
}

bool StereoCameraRig::UnprojectRight(const Eigen::Vector2d& pixel,
                                     Eigen::Vector3d& bearing) const {
  return right_->unproject(pixel, bearing);
}

bool StereoCameraRig::ProjectLeft(const Eigen::Vector3d& point,
                                  Eigen::Vector2d& pixel) const {
  return left_->project(point, pixel);
}

bool StereoCameraRig::ProjectRight(const Eigen::Vector3d& point,
                                   Eigen::Vector2d& pixel) const {
  return right_->project(rotation_ * point + translation_, pixel);
}

double StereoCameraRig::EpipolarResidual(
    const Eigen::Vector2d& left_pixel,
    const Eigen::Vector2d& right_pixel) const {
  if (baseline_ == 0) return std::numeric_limits<double>::infinity();
  Eigen::Vector3d r0, r1;
  if (!left_->unproject(left_pixel, r0) || !right_->unproject(right_pixel, r1))
    return std::numeric_limits<double>::infinity();
  // p_right = R p_left + t  =>  r1^T [t]x R r0 = 0. The order matters: the
  // transposed product r0^T E r1 is a different plane and is not zero for
  // true correspondences.
  return std::abs(r1.dot(essential_ * r0));
}

double StereoCameraRig::EpipolarPixelDistance(
    const Eigen::Vector2d& left_pixel, const Eigen::Vector2d& right_pixel,
    int samples) const {
  if (baseline_ == 0) return std::numeric_limits<double>::infinity();
  Eigen::Vector3d ray;
  if (!left_->unproject(left_pixel, ray) || samples < 2)
    return std::numeric_limits<double>::infinity();
  double best = std::numeric_limits<double>::infinity();
  const double near_depth = 0.15, far_depth = 10.0;
  for (int step = 0; step < samples; ++step) {
    const double depth =
        near_depth * std::pow(far_depth / near_depth,
                              static_cast<double>(step) / (samples - 1));
    Eigen::Vector2d uv;
    if (!ProjectRight(ray * depth, uv)) continue;
    best = std::min(best, (uv - right_pixel).norm());
  }
  return best;
}

bool StereoCameraRig::Triangulate(const Eigen::Vector2d& left_pixel,
                                  const Eigen::Vector2d& right_pixel,
                                  double lambda_min, double lambda_max,
                                  Eigen::Vector3d& point_left) const {
  if (baseline_ == 0) return false;
  Eigen::Vector3d f0, f1;
  if (!left_->unproject(left_pixel, f0) ||
      !right_->unproject(right_pixel, f1) || !std::isfinite(lambda_min) ||
      !std::isfinite(lambda_max) || lambda_min < 0 || lambda_max < lambda_min)
    return false;
  const Eigen::Vector3d a = rotation_ * f0;
  const double dot = a.dot(f1);
  const double determinant = 1 - dot * dot;
  if (!(determinant > 1e-10)) return false;
  const double at = a.dot(translation_);
  const double bt = f1.dot(translation_);
  const double left_range = (dot * bt - at) / determinant;
  const double right_range = (bt - dot * at) / determinant;
  if (!(left_range > 1e-12 * baseline_ && left_range >= lambda_min &&
        left_range <= lambda_max && right_range > 0))
    return false;
  const Eigen::Vector3d candidate = f0 * left_range;
  Eigen::Vector2d projected_left, projected_right;
  constexpr double kMaxReprojectionError = 3.5;
  if (!ProjectLeft(candidate, projected_left) ||
      !ProjectRight(candidate, projected_right) ||
      (projected_left - left_pixel).norm() > kMaxReprojectionError ||
      (projected_right - right_pixel).norm() > kMaxReprojectionError)
    return false;
  point_left = candidate;
  return point_left.allFinite();
}

}  // namespace keyframe
