#include "vislam_projection.h"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/calib3d.hpp>

#include "tiger_vslam/stereo_model_context.h"
#include "vislam_right_yaw.h"

namespace keyframe::inertial {
namespace {
using Pixel = cv::Point2f;
using Jacobian = Eigen::Matrix<double, 2, 3>;
}  // namespace

ViewProjection::ViewProjection(const StereoSequence& reader)
    : ViewProjection(reader.camera(),
                     reader.imageMode() == StereoImageMode::kRawModel
                         ? &reader.model()->rig()
                         : nullptr) {}

bool ViewProjection::Bearing(Pixel pixel, Vector3& ray) const {
  if (raw_) return raw_->UnprojectLeft({pixel.x, pixel.y}, ray);
  ray = Vector3((pixel.x - camera_.cx) / camera_.fx,
                (pixel.y - camera_.cy) / camera_.fy, 1.)
            .normalized();
  return ray.allFinite();
}

bool ViewProjection::Left(const Vector3& p, Pixel& pixel) const {
  if (raw_) {
    Eigen::Vector2d uv;
    if (!raw_->ProjectLeft(p, uv)) return false;
    pixel = {float(uv.x()), float(uv.y())};
    return true;
  }
  if (!(p.z() > 0.)) return false;
  pixel = Pixel(camera_.fx * p.x() / p.z() + camera_.cx,
                camera_.fy * p.y() / p.z() + camera_.cy);
  return std::isfinite(pixel.x) && std::isfinite(pixel.y);
}

double ViewProjection::Error(const Vector3& p, Pixel measured) const {
  Pixel projected;
  return Left(p, projected) ? cv::norm(projected - measured)
                            : std::numeric_limits<double>::infinity();
}

bool ViewProjection::LeftJacobian(const Vector3& p, Eigen::Vector2d& uv,
                                  Jacobian& j) const {
  if (raw_) return raw_->left().ProjectWithJacobian(p, uv, j);
  if (!(p.z() > 0.)) return false;
  const double iz = 1. / p.z();
  uv << camera_.fx * p.x() * iz + camera_.cx,
      camera_.fy * p.y() * iz + camera_.cy;
  j << camera_.fx * iz, 0., -camera_.fx * p.x() * iz * iz, 0., camera_.fy * iz,
      -camera_.fy * p.y() * iz * iz;
  return uv.allFinite() && j.allFinite();
}

bool ViewProjection::Right(const Vector3& metric, Pixel& pixel) const {
  if (raw_) {
    Eigen::Vector2d uv;
    if (raw_->baseline() <= 0. || !raw_->ProjectRight(metric, uv)) return false;
    pixel = {float(uv.x()), float(uv.y())};
    return true;
  }
  if (camera_.baseline <= 0. || !Left(metric, pixel)) return false;
  pixel.x -= camera_.fx * camera_.baseline / metric.z();
  return true;
}

bool ViewProjection::RightJacobian(const Vector3& metric, Eigen::Vector2d& uv,
                                   Jacobian& j) const {
  if (raw_) {
    const auto& r = raw_->rotation();
    Jacobian right;
    if (raw_->baseline() <= 0. ||
        !raw_->right().ProjectWithJacobian(r * metric + raw_->translation(),
                                           uv, right))
      return false;
    j.noalias() = right * r;
    return j.allFinite();
  }
  if (camera_.baseline <= 0. || !LeftJacobian(metric, uv, j)) return false;
  uv.x() -= camera_.fx * camera_.baseline / metric.z();
  j(0, 2) += camera_.fx * camera_.baseline / (metric.z() * metric.z());
  return uv.allFinite() && j.allFinite();
}

bool ViewProjection::StereoMatch(Pixel left, Pixel right,
                                 double tolerance) const {
  if (!raw_) return left.x > right.x && std::abs(left.y - right.y) <= tolerance;
  if (raw_->baseline() <= 0.) return false;
  Vector3 p;
  Pixel a, b;
  return raw_->Triangulate({left.x, left.y}, {right.x, right.y}, .05, 150.,
                           p) &&
         Left(p, a) && Right(p, b) && cv::norm(a - left) <= tolerance &&
         cv::norm(b - right) <= tolerance;
}

bool ViewProjection::Visible(const Vector3& p, const Observation& o,
                             double scale, double gate, double yaw,
                             const Matrix3* corrected_from_right) const {
  if (!p.allFinite() || !(scale > 0.) || !std::isfinite(scale) ||
      Depth(p) * scale < .05 || !std::isfinite(gate))
    return false;
  if (raw_) {
    if (!(Error(p, o.pixel) <= gate)) return false;
    if (o.right < 0.) return true;
    if (corrected_from_right) {
      Eigen::Vector2d uv;
      const Vector3 right = raw_->rotation() * (scale * p) + raw_->translation();
      return o.right_y >= 0. && raw_->right().project(*corrected_from_right * right, uv) &&
             (uv - Eigen::Vector2d(o.right, o.right_y)).norm() <= gate;
    }
    Pixel q;
    return o.right_y >= 0. && Right(scale * p, q) &&
           cv::norm(q - Pixel(o.right, o.right_y)) <= gate;
  }
  const double u = camera_.fx * p.x() / p.z() + camera_.cx;
  const double v = camera_.fy * p.y() / p.z() + camera_.cy;
  return std::hypot(u - o.pixel.x, v - o.pixel.y) <= gate &&
         (o.right < 0 ||
          std::abs(u - camera_.fx * camera_.baseline / p.z() -
                   RectifiedRightU(camera_, o.right, yaw)) <= gate);
}

Eigen::Matrix2d ViewProjection::Warp(const Vector3& point,
                                     const CameraPose& host,
                                     const CameraPose& target, bool right,
                                     double scale) const {
  const Vector3 x = host.Transform(point), y = target.Transform(point);
  if (!raw_) {
    Eigen::Matrix<double, 3, 2> unproject;
    unproject << x.z() / camera_.fx, 0, 0, x.z() / camera_.fy, 0, 0;
    Jacobian project;
    project << camera_.fx, 0, -camera_.fx * y.x() / y.z(), 0, camera_.fy,
        -camera_.fy * y.y() / y.z();
    return project * target.rotation * host.rotation.transpose() * unproject /
           y.z();
  }
  // The pseudoinverse of the host projection lifts a pixel displacement
  // into the tangent plane of the viewing sphere at fixed range. This is
  // finite even on the great circle z=0 and also handles rear-facing rays.
  using Mat2 = Eigen::Matrix2d;
  Jacobian source, destination;
  Eigen::Vector2d uv;
  if (!LeftJacobian(x, uv, source)) return Mat2::Zero();
  Matrix3 relative = target.rotation * host.rotation.transpose();
  if (right) {
    const Vector3 q = raw_->rotation() * (scale * y) + raw_->translation();
    if (raw_->baseline() <= 0. ||
        !raw_->right().ProjectWithJacobian(q, uv, destination))
      return Mat2::Zero();
    relative = (scale * raw_->rotation() * relative).eval();
  } else if (!LeftJacobian(y, uv, destination)) {
    return Mat2::Zero();
  }
  const Mat2 gram = source * source.transpose();
  if (!(gram.determinant() > 1.e-12 * gram.squaredNorm())) return Mat2::Zero();
  return destination * relative * source.transpose() * gram.inverse();
}

std::vector<uchar> ViewProjection::TemporalInliers(
    const std::vector<Pixel>& from, const std::vector<Pixel>& to,
    const Matrix3& rotation) const {
  if (from.size() != to.size() || from.size() < 8) return {};
  if (!raw_) {
    std::vector<uchar> keep;
    if (cv::findFundamentalMat(from, to, cv::FM_RANSAC, 1.5, .995, keep)
            .empty())
      return {};
    return keep;
  }
  // For a known relative rotation, the two bearings and the unknown
  // translation are coplanar. Two non-parallel normals give a hypothesis
  // on the unit sphere. No tangent chart or pixel-space fundamental matrix
  // is needed. Include the zero-baseline case as a separate hypothesis.
  struct Pair {
    Vector3 a, b, normal;
    size_t index;
  };
  std::vector<Pair> pairs;
  std::vector<uchar> best(from.size(), 0);
  const double tol = 1.5 / std::min(camera_.fx, camera_.fy);
  size_t support = 0;
  for (size_t k = 0; k < from.size(); ++k) {
    Vector3 x, y;
    if (!Bearing(from[k], x) || !Bearing(to[k], y)) continue;
    const Vector3 a = rotation * x;
    if ((a - y).norm() <= tol) {
      best[k] = 1;
      ++support;
    } else {
      pairs.push_back({a, y, a.cross(y), k});
    }
  }
  // Two normals always define a direction, including two arbitrary
  // mismatches on a pure-rotation frame. Require independent support
  // from rays with resolved parallax before accepting that hypothesis.
  constexpr size_t kMinimumParallaxSupport = 6;
  if (pairs.size() < kMinimumParallaxSupport) return best;
  const auto pure = best;
  const auto fixed = support;
  cv::RNG rng(37);
  for (int trial = 0; trial < 64; ++trial) {
    const size_t i = rng.uniform(0, int(pairs.size()));
    const size_t j = rng.uniform(0, int(pairs.size()));
    const Vector3 t = pairs[i].normal.cross(pairs[j].normal);
    if (t.squaredNorm() < 1.e-16) continue;
    const Vector3 direction = t.normalized();
    auto mask = pure;
    size_t count = fixed;
    for (const auto& pair : pairs) {
      const double d = pair.normal.dot(direction);
      const double a = pair.a.dot(direction), b = pair.b.dot(direction);
      const double s = 1. - .5 * (a * a + b * b);
      if (d * d < tol * tol * s) {
        ++count;
        mask[pair.index] = 1;
      }
    }
    if (count > support) {
      best.swap(mask);
      support = count;
    }
  }
  if (support - fixed < kMinimumParallaxSupport) return pure;
  return best;
}
}  // namespace keyframe::inertial
