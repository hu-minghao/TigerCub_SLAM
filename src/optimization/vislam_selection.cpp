#include <algorithm>
#include <cmath>
#include <limits>

#include "tiger_vslam/vislam_window.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/stereo_model_context.h"

namespace keyframe::inertial {
// An internal monocular pair must not pin its two cameras to the XYZ that
// was triangulated from those same pixels. Let Schur eliminate XYZ and
// retain the epipolar constraint when there is sufficient parallax.
bool WindowGeometry::HasDepth(const WindowTrack& t,
                              const std::deque<WindowFrame>& live) const {
  if (t.HasStereo()) return true;
  const bool pair = t.observations.size() == 2 && t.boundary.empty() &&
                    !t.requires_boundary && factory && factory->geometry() &&
                    factory->kind() == StereoFactorKind::kRectifiedStereo &&
                    factory->geometry()->workingModel()->monocular();
  if (t.observations.empty() ||
      (!pair && t.observations.size() + t.boundary.size() < 3))
    return false;
  const auto ray = [&](const State& state) -> Vector3 {
    return (t.position - state.Position() -
            state.Rotation() * body_from_camera.translation).normalized();
  };
  const auto latest = ray(live.at(t.observations.back().first).state);
  const auto separated = [&](const State& state) {
    return (ray(state) - latest).squaredNorm() >= .01 * .01;
  };
  for (const auto& view : t.observations)
    if (separated(live.at(view.first).state)) return true;
  for (const auto& view : t.boundary)
    if (separated(fixed_states.at(view.first))) return true;
  return false;
}

// Bound the leverage of correlated fixed poses. Prefer a stereo view for
// depth, then maximize the minimum angular separation from the selected
// bearings and the latest live bearing. Work in the metric gravity frame.
void WindowGeometry::SelectBoundary(WindowTrack& track, const State& latest,
                                    size_t room) {
  auto& views = track.boundary;
  if (views.empty()) return;
  const auto bearing = [&](const State& s) -> Vector3 {
    return (track.position - s.Position() -
            s.Rotation() * body_from_camera.translation)
        .normalized();
  };
  const auto live = bearing(latest);
  std::vector<Vector3> rays;
  for (const auto& view : views)
    rays.push_back(bearing(fixed_states.at(view.first)));
  const size_t limit = std::min(views.size(), room);
  // Suppress clusters of highly correlated fixed views in long tracks.
  // The angular extent sets the spacing, so wide turns can keep several
  // genuinely independent baselines. Held-out pixels still gate writeback.
  double span2 = 0;
  for (const auto& ray : rays)
    span2 = std::max(span2, (live - ray).squaredNorm());
  const double spacing2 = std::max(.005 * .005, span2 / 36.);
  size_t count = 0;
  while (count < limit) {
    size_t best = count;
    double score = -1;
    for (size_t j = count; j < views.size(); ++j) {
      double separation = (live - rays[j]).squaredNorm();
      for (size_t k = 0; k < count; ++k)
        separation = std::min(separation, (rays[j] - rays[k]).squaredNorm());
      // Preserve one anchor even at rest, suppress near-duplicate views.
      if (count && separation < spacing2) continue;
      if (!count && views[j].second.right >= 0) separation += 5.;
      if (separation > score) {
        score = separation;
        best = j;
      }
    }
    if (score < 0) break;
    std::swap(views[count], views[best]);
    std::swap(rays[count], rays[best]);
    ++count;
  }
  track.validation.assign(views.begin() + count, views.end());
  views.resize(count);
}

std::optional<size_t> VislamWindow::SelectRemoval(
    const WindowGeometry& geometry) {
  std::vector<size_t> keys, ordinary;
  std::vector<Vector3> centers;
  for (size_t i = 0; i < frames.size(); ++i) {
    const auto& f = frames[i];
    (f.keyframe ? keys : ordinary).push_back(i);
    centers.push_back(f.state.Position() +
                      f.state.Rotation() *
                          geometry.body_from_camera.translation);
  }
  // Initialization trims ordinary frames first. A live window may also
  // have a keyframe waiting for a joint solve. Select that keyframe here
  // and retire the excess ordinary frame in the same marginalization.
  if (ordinary.size() > kRecentOrdinary &&
      (!geometry.factory || keys.size() <= keyframe_capacity))
    return ordinary.front();
  if (keys.size() <= keyframe_capacity) return std::nullopt;
  const size_t newest = keys.back();
  partner_id = -1;
  shared_points = 0;
  median_parallax = 0.;
  // A rotation in place cannot produce triangulation parallax. Score the
  // angle between world-space rays to the SAME point, not optical flow.
  // A nearby second keyframe may still share the original features
  // after the newest view has lost them. Keep both endpoints in that case.
  constexpr double kNearby = .05;  // metres
  size_t baseline = newest, partner = newest;
  double best = 0.;
  std::vector<size_t> overlap(frames.size());
  for (auto it = keys.rbegin(); it != keys.rend(); ++it) {
    const size_t ref = *it;
    if (ref != newest && (keyframe_capacity < 3 ||
                          (centers[ref] - centers[newest]).norm() > kNearby))
      continue;
    std::vector<std::vector<double>> angles(frames.size());
    for (const auto& track : geometry.tracks) {
      const auto& obs = track.observations;
      if (std::none_of(obs.begin(), obs.end(),
                       [&](const auto& o) { return o.first == ref; }))
        continue;
      const Vector3 a = track.position - centers[ref];
      for (const auto& view : obs) {
        const size_t i = view.first;
        if (i == ref || i == newest || !frames[i].keyframe) continue;
        const Vector3 b = track.position - centers[i];
        if (a.dot(b) > 0)
          angles[i].push_back(std::atan2(a.cross(b).norm(), a.dot(b)));
      }
    }
    for (size_t i : keys) {
      auto& rays = angles[i];
      if (ref == newest) overlap[i] = rays.size();
      if (rays.size() < 6) continue;
      auto mid = rays.begin() + rays.size() / 2;
      std::nth_element(rays.begin(), mid, rays.end());
      const double score =
          *mid * std::min(1., rays.size() / 30.) * (ref == newest ? 1. : .8);
      if (*mid > .005 && score > best) {
        best = score;
        baseline = i;
        partner = ref;
        partner_id = frames[ref].id;
        shared_points = rays.size();
        median_parallax = *mid;
      }
    }
  }
  if (baseline != newest) {
    protected_id = frames[baseline].id;
    baseline_center = centers[newest];
  } else if (protected_id >= 0) {
    // Do not advance the reference centre during a loss of support.
    if ((centers[newest] - baseline_center).norm() <= kNearby)
      for (size_t i : keys)
        if (frames[i].id == protected_id) baseline = i;
    if (baseline == newest) protected_id = -1;
  }
  // Keep the latest keyframe and the covisible baseline. Prefer removing
  // disconnected views and spatial duplicates. The bounded age term
  // gives stable ordering without letting a long stop evict the baseline.
  size_t remove = keys.front();
  double worst = -1;
  for (size_t i : keys) {
    if (i == newest || i == baseline || i == partner) continue;
    double nearest = std::numeric_limits<double>::infinity();
    for (size_t j : keys) {
      if (i == j) continue;
      const double turn =
          Eigen::AngleAxisd(frames[i].state.Rotation().transpose() *
                            frames[j].state.Rotation())
              .angle();
      nearest = std::min(nearest, (centers[i] - centers[j]).norm() + .2 * turn);
    }
    const double redundancy = .05 / (.05 + nearest) +
                              (overlap[i] < 6 ? 1.2 : 0.) +
                              .1 * double(newest - i) / frames.size();
    if (redundancy > worst) {
      remove = i;
      worst = redundancy;
    }
  }
  return remove;
}
}  // namespace keyframe::inertial
