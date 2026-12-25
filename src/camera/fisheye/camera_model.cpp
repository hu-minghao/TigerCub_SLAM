#include "tiger_vslam/fisheye/camera_model.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tiger_vslam/polynomial_roots.h"
namespace keyframe {
namespace fisheye {
namespace {
double PolynomialSlope(const KannalaBrandt4::Params& p, double theta) {
  const double s = theta * theta;
  return 1 + s * (3 * p.k1 + s * (5 * p.k2 + s * (7 * p.k3 + s * 9 * p.k4)));
}
}  // namespace

KannalaBrandt4::KannalaBrandt4(const Params& p) : params_(p) {
  const double values[] = {p.fx, p.fy, p.cx, p.cy, p.k1, p.k2, p.k3, p.k4};
  for (double v : values)
    if (!std::isfinite(v))
      throw std::runtime_error("Nonfinite KB4 calibration");
  if (!(p.fx > 0 && p.fy > 0 && p.width > 0 && p.height > 0))
    throw std::runtime_error("Invalid KB4 calibration");
  const double pi = std::acos(-1.0);
  auto roots = detail::PositivePolynomialRoots(
      {1, 3.L * p.k1, 5.L * p.k2, 7.L * p.k3, 9.L * p.k4},
      static_cast<long double>(pi) * pi);
  theta_max_ = roots.empty() ? pi : std::sqrt(roots.front());
  radius_max_ = std::max(p.fx, p.fy) * Polynomial(theta_max_);
  if (!(theta_max_ > 0 && std::isfinite(radius_max_) && radius_max_ > 0))
    throw std::runtime_error("Invalid KB4 domain");
}
double KannalaBrandt4::Polynomial(double t) const {
  double s = t * t;
  return t * (1 + s * (params_.k1 +
                       s * (params_.k2 + s * (params_.k3 + s * params_.k4))));
}
bool KannalaBrandt4::project(const Eigen::Vector3d& point,
                             Eigen::Vector2d& pixel) const {
  return Project(point.data(), pixel.data());
}
CameraCalibration KannalaBrandt4::calibration() const {
  return {CameraProjection::kKannalaBrandt4,
          params_.width,
          params_.height,
          {params_.fx, params_.fy, params_.cx, params_.cy},
          {params_.k1, params_.k2, params_.k3, params_.k4}};
}
bool KannalaBrandt4::ProjectWithJacobian(const Eigen::Vector3d& p,
                                         Eigen::Vector2d& uv,
                                         Eigen::Matrix<double, 2, 3>& j) const {
  if (!p.allFinite()) return false;
  const double scale = p.cwiseAbs().maxCoeff();
  if (!(scale > 0.)) return false;
  const double x = p.x() / scale, y = p.y() / scale, z = p.z() / scale;
  const double r2 = x * x + y * y;
  const auto& k = params_;
  if (r2 == 0.) {
    if (!(z > 0.)) return false;
    uv << k.cx + k.fx * x / z, k.cy + k.fy * y / z;
    j << k.fx / z, 0., -k.fx * x / (z * z),
         0., k.fy / z, -k.fy * y / (z * z);
  } else {
    const double r = std::sqrt(r2), theta = std::atan2(r, z);
    if (!(theta < theta_max_)) return false;
    const double d = Polynomial(theta);
    uv << k.cx + k.fx * d * x / r, k.cy + k.fy * d * y / r;
    // In the transverse plane the two principal derivatives are the
    // radial slope d'(theta) * dtheta/dr and the tangential scale d/r.
    const double ex = x / r, ey = y / r;
    const double slope = PolynomialSlope(k, theta) / (r2 + z * z);
    const double tangent = d / r, delta = slope * z - tangent;
    const double cross = delta * ex * ey;
    j << k.fx * (tangent + delta * ex * ex), k.fx * cross, -k.fx * slope * x,
         k.fy * cross, k.fy * (tangent + delta * ey * ey), -k.fy * slope * y;
  }
  // The derivative of the normalization scale drops out by homogeneity.
  j /= scale;
  return uv.allFinite() && j.allFinite();
}
bool KannalaBrandt4::unproject(const Eigen::Vector2d& pixel,
                               Eigen::Vector3d& bearing) const {
  if (!pixel.allFinite()) return false;
  double x = (pixel.x() - params_.cx) / params_.fx,
         y = (pixel.y() - params_.cy) / params_.fy;
  double radius = std::hypot(x, y);
  if (!std::isfinite(radius) || !(radius < Polynomial(theta_max_)))
    return false;
  if (radius == 0) {
    bearing = Eigen::Vector3d::UnitZ();
    return true;
  }
  // The first stationary point bounds the invertible KB4 branch. In the
  // common case theta ~= radius. Keep a bracket for steep distortion and
  // flat derivatives near the edge of the field of view.
  double lo = 0, hi = theta_max_;
  double theta = radius < hi ? radius : .5 * hi;
  for (int i = 0; i < 100; ++i) {
    const double residual = Polynomial(theta) - radius;
    if (residual == 0) break;
    if (residual < 0)
      lo = theta;
    else
      hi = theta;
    double next = .5 * (lo + hi);
    if (i < 8) {
      const double slope = PolynomialSlope(params_, theta);
      if (slope > 1e-8) {
        const double step = residual / slope;
        if (std::abs(step) <= std::numeric_limits<double>::epsilon() * theta)
          break;
        const double candidate = theta - step;
        if (candidate > lo && candidate < hi) next = candidate;
      }
    }
    if (next == theta) break;
    theta = next;
  }
  if (!(theta < theta_max_) ||
      std::abs(Polynomial(theta) - radius) > 1e-12 * (1 + radius))
    return false;
  double scale = std::sin(theta) / radius;
  bearing = Eigen::Vector3d(x * scale, y * scale, std::cos(theta));
  return bearing.allFinite();
}
}  // namespace fisheye
}  // namespace keyframe
