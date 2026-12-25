#include "vislam_motion_scale.h"

#include <algorithm>
#include <cmath>

namespace keyframe::inertial {
void MotionScaleCheck::Refit(int64_t timestamp) {
  // A scale change is pivoted on this exposure. No earlier displacement
  // can be compared across that change of local coordinates.
  refitted_ = timestamp;
  previous_.reset();
}

std::optional<double> MotionScaleCheck::Observe(
    const std::vector<ScaleView>& views, const Vector3& body_from_camera,
    size_t supported, double shift, double turn,
    std::optional<DepthEstimate> depth) {
  constexpr int64_t kConfirmationNs = 1800000000LL;
  if (views.size() < 24 || supported < 18 || !(shift < .32 && turn < .04))
    return {};
  const auto& last = views.back();
  const auto center = [&](const State& s) -> Vector3 {
    return s.Position() + s.Rotation() * body_from_camera;
  };
  const Vector3 a = center(last.local), b = center(last.metric);
  const Matrix3 rotation =
      last.metric.Rotation() * last.local.Rotation().transpose();
  std::vector<double> ratios;
  for (const auto& view : views) {
    const auto age = last.timestamp - view.timestamp;
    if (age < 450000000 || age > 2250000000LL ||
        (refitted_ && view.timestamp < *refitted_))
      continue;
    const Vector3 local = a - center(view.local);
    const Vector3 metric = b - center(view.metric);
    if (local.norm() < .4 || metric.norm() < .4) continue;
    // A turn in the trajectory or a projection error cannot be repaired
    // by a scalar. Require agreement in direction independently of scale.
    const Vector3 aligned = rotation * local;
    if ((aligned.normalized() - metric.normalized()).norm() > .045) continue;
    const double ratio = metric.norm() / local.norm();
    if (ratio > .7 && ratio < 1.3) ratios.push_back(ratio);
  }
  const size_t n = ratios.size();
  if (n < 4) return {};
  std::sort(ratios.begin(), ratios.end());
  if (ratios[3 * n / 4] - ratios[n / 4] >= .035) return {};
  const double scale = ratios[n / 2];
  const double error = std::abs(scale - 1.);
  if (error < .03) {
    previous_.reset();
    return {};
  }
  const auto previous = previous_;
  previous_.emplace(last.timestamp, scale);
  // Require persistent drift across different successful joint solves.
  // Keep the normal depth test in control on well-supported exposures.
  if (!previous || last.timestamp <= previous->first ||
      last.timestamp - previous->first > kConfirmationNs ||
      (scale - 1.) * (previous->second - 1.) <= 0. ||
      std::abs(previous->second - scale) >= .05 || error <= .055 ||
      (supported >= 100 && shift < .06 && error < .12) ||
      (refitted_ && last.timestamp - *refitted_ < 2000000000LL))
    return {};
  // The scale used to transfer local poses may survive a long interval
  // without mature points. Only a depth fit from this same confirmation
  // interval can veto a new displacement estimate.
  if (depth && depth->timestamp <= last.timestamp &&
      last.timestamp - depth->timestamp <= kConfirmationNs &&
      (!refitted_ || depth->timestamp >= *refitted_) &&
      std::abs(depth->ratio - 1.) >= .025 &&
      (depth->ratio - 1.) * (scale - 1.) < 0. &&
      std::abs(depth->ratio - scale) >= .075)
    return {};
  return scale;
}
}  // namespace keyframe::inertial
