#include "tiger_vslam/metric_loop.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>

#include "../optimization/vislam_projection.h"

namespace keyframe {
Vector3 MetricLoopPoints::Select(const inertial::ViewProjection& camera,
                                 const Observation& o) const {
  if (!metric || !camera.Visible(*metric, o, 1., 1.5)) return local;
  const double depth = camera.Depth(local);
  if (!(depth > .25) || std::abs(camera.Depth(*metric) - depth) > .25 * depth)
    return local;
  return *metric;
}

std::pair<double, double> MetricOdometryNoise(double dt, const CameraPose& motion) {
  if (!(dt > 0.) || !std::isfinite(dt))
    throw std::invalid_argument("Non-positive VI graph interval");
  // Engineering noise rates for the fused odometry, in m/sqrt(s),
  // m/sqrt(m), rad/sqrt(s) and rad/sqrt(rad). Independent increments
  // add in variance, even when the keyframe sampler skips an exposure.
  const auto variance = [](double rate, double interval) {
    return rate * rate * interval;
  };
  return {std::sqrt(variance(.0012, dt) + variance(.0018, motion.translation.norm())),
          std::sqrt(variance(.00020, dt) +
                    variance(.00030, Eigen::AngleAxisd(motion.rotation).angle()))};
}

std::optional<CameraPose> RefitMetricNode(const std::vector<MetricRefit>& refits,
                                         int64_t timestamp, const CameraPose& published) {
  if (refits.empty() || timestamp < refits.front().timestamp ||
      timestamp > refits.back().timestamp) return {};
  const auto upper = std::lower_bound(refits.begin(), refits.end(), timestamp,
      [](const MetricRefit& knot, int64_t t) { return knot.timestamp < t; });
  const auto& end = upper->refined_from_published;
  if (timestamp == upper->timestamp) return Compose(end, published);
  const auto& lower = *std::prev(upper);
  const auto& start = lower.refined_from_published;
  const double f = double(timestamp - lower.timestamp) / (upper->timestamp - lower.timestamp);
  const CameraPose delta{
      Eigen::Quaterniond(start.rotation).slerp(f, Eigen::Quaterniond(end.rotation))
          .toRotationMatrix(),
      (1. - f) * start.translation + f * end.translation};
  return Compose(delta, published);
}

std::optional<MetricLoopFit> FitMetricLoop(
    const inertial::ViewProjection& camera, const CameraPose& initial,
    const std::vector<Landmark>& points, const std::vector<Observation>& matches) {
  constexpr size_t kMinimum = 14;
  if (matches.size() < kMinimum) return {};
  std::vector<bool> used(points.size());
  for (const auto& o : matches) {
    if (o.point < 0 || size_t(o.point) >= points.size() || used[o.point])
      return {};
    used[o.point] = true;
  }
  // Flow is seeded by odometry. Refit with the camera's own Jacobian,
  // decreasing the support radius to reject poor depths and aliases.
  CameraPose pose = initial;
  using Hessian = Eigen::Matrix<double, 6, 6>;
  using Step = Eigen::Matrix<double, 6, 1>;
  Hessian covariance;
  for (int iteration = 0; iteration < 9; ++iteration) {
    Hessian h = Hessian::Zero();
    Step b = Step::Zero();
    size_t support = 0;
    for (const auto& o : matches) {
      const Vector3 p = pose.Transform(points[o.point].position);
      Eigen::Vector2d uv;
      Eigen::Matrix<double, 2, 3> j;
      if (camera.Depth(p) < .2 || !camera.LeftJacobian(p, uv, j)) continue;
      const Eigen::Vector2d error = uv - Eigen::Vector2d(o.pixel.x, o.pixel.y);
      const double norm = error.norm();
      if (norm > (iteration < 3 ? 45. : iteration < 5 ? 4. : 1.8)) continue;
      Matrix3 cross;
      cross << 0., p.z(), -p.y(), -p.z(), 0., p.x(), p.y(), -p.x(), 0.;
      Eigen::Matrix<double, 2, 6> jac;
      jac << j * cross, j;
      const double w = 1. / std::max(1., norm);
      h.noalias() += w * jac.transpose() * jac;
      b.noalias() += w * jac.transpose() * error;
      ++support;
    }
    if (support < kMinimum) return {};
    Eigen::LDLT<Hessian> ldlt(h);
    if (!ldlt.isPositive() || ldlt.vectorD().minCoeff() < 1.e-5) return {};
    const Step delta = ldlt.solve(-b);
    const double angle = delta.head<3>().norm();
    if (!delta.allFinite() || angle > .18 || delta.tail<3>().norm() > .75)
      return {};
    CameraPose increment;
    if (angle > 1.e-12)
      increment.rotation = Eigen::AngleAxisd(angle, delta.head<3>() / angle).toRotationMatrix();
    increment.translation = delta.tail<3>();
    pose = Compose(increment, pose);
    if (iteration == 8 || (iteration >= 5 && delta.norm() < 1.e-7)) {
      // Factorization at the last robust linearization. Invert before
      // reducing to isotropic pose-graph weights so that the translation
      // uncertainty includes its coupling to rotation (and vice versa).
      covariance = ldlt.solve(Hessian::Identity());
      break;
    }
  }
  std::vector<double> errors;
  for (const auto& o : matches) {
    const double error = camera.Error(pose.Transform(points[o.point].position), o.pixel);
    if (error < 1.8) errors.push_back(error);
  }
  if (errors.size() < kMinimum || 5 * errors.size() < 3 * matches.size()) return {};
  const auto median = errors.begin() + errors.size() / 2;
  std::nth_element(errors.begin(), median, errors.end());
  if (*median > .9 || !covariance.allFinite() ||
      covariance.diagonal().minCoeff() <= 0.) return {};
  const double sigma_px = std::max(.7, *median);
  return MetricLoopFit{pose, int(errors.size()), *median,
                       sigma_px * std::sqrt(covariance.diagonal().tail<3>().mean()),
                       sigma_px * std::sqrt(covariance.diagonal().head<3>().mean())};
}

void AdvanceMetricCorrection(const CameraPose& target, const Vector3& center,
                             double dt, CameraPose& applied,
                             std::optional<double> travel_m) {
  if (!(dt > 0.) || (travel_m && !(*travel_m > 0.))) return;
  dt = std::min(travel_m ? .125 : .05, dt);
  const Vector3 start = applied.Transform(center);
  const Vector3 error = target.Transform(center) - start;
  const Eigen::AngleAxisd turn(target.rotation * applied.rotation.transpose());
  // Limit the *change of gauge at the IMU centre*. Limiting just the
  // transform's translation creates large jumps far from the map origin.
  const double fraction = 1. - std::exp(-dt / (travel_m ? 1.5 : .55));
  // A vehicle may accept several degrees of heading correction in one
  // revisit. Spread that change over the travelled baseline as well.
  const double yaw_limit = travel_m ? std::min(.008 * dt, .001 * *travel_m) : .04 * dt;
  const double angle = std::min(yaw_limit, fraction * turn.angle());
  applied.rotation = Eigen::AngleAxisd(angle, turn.axis()) * applied.rotation;
  // Spend at most 2.5% of actual travel on correcting the origin. The
  // time bound also covers a delayed camera or a large reference change.
  const double shift = travel_m ? std::min(.4 * dt, .025 * *travel_m) : .08 * dt;
  const double gain = std::min(fraction, shift / std::max(1.e-12, error.norm()));
  applied.translation = start + gain * error - applied.rotation * center;
}
}  // namespace keyframe
