#include "vislam_startup_scale.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace keyframe::inertial {
std::optional<StartupScale> EstimateStartupScale(
    const std::vector<StartupInterval>& intervals, size_t last_unscaled,
    const Vector3& gravity) {
  // Use at least six edges on each side. A single bad IMU interval or
  // an isolated jump in a visual pose should not rescale a whole map.
  constexpr size_t kSide = 6;
  if (intervals.size() < 2 * kSide || last_unscaled < kSide) return {};
  const auto limit = std::min(last_unscaled, intervals.size() - kSide);
  double xx = 0., xy = 0., yy = 0., hh = 0.;
  Vector3 hx = Vector3::Zero(), hy = Vector3::Zero();
  double energy = 0., peak = 0., best_gain = 0.;
  size_t fast = 0;
  std::optional<StartupScale> best;
  for (size_t i = 0; i < limit; ++i) {
    const auto& a = intervals[i];
    const auto& b = intervals[i + 1];
    if (!(a.dt > 0. && b.dt > 0.)) return {};
    fast += a.camera_velocity.squaredNorm() > 1.5 * 1.5;
    // For a uniform scale multiplier s, the velocity innovation is
    // s*x - y. The lever arm and IMU terms are already in metres. A
    // constant gravity error adds h*dg. Profile it out of the prefix
    // regression so an initial tilt error cannot determine the scale.
    const Vector3 x = b.camera_velocity - a.camera_velocity;
    const Vector3 error = b.body_velocity - a.body_velocity - a.delta_velocity;
    const Vector3 y = x - error;
    const double h = (a.dt + b.dt) * .5;
    const size_t pivot = i + 1;
    // Only edges strictly before the pivot enter the scale regression.
    // At the boundary just the incoming camera velocity is rescaled.
    if (pivot >= kSide && fast >= 3 && energy > 10. && 2. * peak < energy) {
      const double xs = xx - hx.squaredNorm() / hh;
      const double ys = yy - hy.squaredNorm() / hh;
      const double cross = xy - hx.dot(hy) / hh;
      if (xs > 1. && ys > .01 && cross > 0.) {
        const double ratio = cross / xs;
        const double agreement = cross / std::sqrt(xs * ys);
        const Vector3 tilt = (hy - ratio * hx) / hh;
        const double residual = std::max(0., ys - ratio * cross);
        const Vector3 boundary = error + (1. - ratio) * a.camera_velocity;
        const double gain = energy - residual + error.squaredNorm() - boundary.squaredNorm();
        // Reserve this correction for gross expansion. Leave ordinary
        // scale drift, bias and gravity to the joint solver.
        if (ratio > .001 && ratio < 1. / 3. && agreement > .60 &&
            std::abs((gravity - tilt).norm() - gravity.norm()) < .5 &&
            residual < .1 * energy && gain > best_gain) {
          best_gain = gain;
          best = StartupScale{pivot, ratio, agreement};
        }
      }
    }
    xx += x.squaredNorm();
    yy += y.squaredNorm();
    xy += x.dot(y);
    hh += h * h;
    hx += h * x;
    hy += h * y;
    energy += error.squaredNorm();
    peak = std::max(peak, error.squaredNorm());
  }
  return best;
}

void RescaleStartup(const StartupScale& fit, double scale,
                    const std::vector<StartupInterval>& intervals,
                    std::vector<StereoFrame>& views, std::vector<Landmark>& points,
                    std::vector<State>& states) {
  if (views.size() != states.size() || intervals.size() + 1 != views.size() ||
      fit.pivot >= intervals.size() || !(scale > 0. && fit.ratio > 0.))
    throw std::invalid_argument("Invalid monocular batch scale initialization");
  const Vector3 origin = views[fit.pivot].pose.Center();
  // Move a track with the side containing most of its observations. Ties
  // stay in the metric map. Screen() reprojects every pixel afterwards.
  std::vector<int> support(points.size());
  for (size_t i = 0; i < views.size(); ++i) {
    for (const auto& o : views[i].observations)
      support.at(o.point) += i < fit.pivot ? 1 : -1;
    if (i >= fit.pivot) continue;
    auto& pose = views[i].pose;
    const Vector3 shift = (fit.ratio - 1.) * (pose.Center() - origin);
    pose.translation -= pose.rotation * shift;
    auto& state = states[i];
    state.SetPose(state.Rotation(), state.Position() + scale * shift);
    state.Velocity() += (fit.ratio - 1.) * intervals[i].camera_velocity;
  }
  for (size_t i = 0; i < points.size(); ++i) {
    auto& x = points[i].position;
    if (support[i] > 0) x = origin + fit.ratio * (x - origin);
  }
}
}  // namespace keyframe::inertial
