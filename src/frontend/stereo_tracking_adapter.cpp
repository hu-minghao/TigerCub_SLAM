#include <algorithm>
#include <stdexcept>
#include <utility>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/local_map_snapshot.h"

namespace keyframe {
bool StereoOptimizer::TrackWithPointLookup(
    StereoFrame& frame, const std::function<Vector3(int)>& point_lookup,
    PoseDiagnostics* diagnostics) const {
  if (!point_lookup)
    throw std::invalid_argument("Point lookup callback must be callable");
  return TrackUsingPointLookup(frame, [&](int id) { return Landmark{point_lookup(id)}; },
                               diagnostics, false);
}

bool StereoOptimizer::RefineTrackedWithPointLookup(
    StereoFrame& frame, const std::function<Vector3(int)>& point_lookup,
    PoseDiagnostics* diagnostics) const {
  if (!point_lookup)
    throw std::invalid_argument("Point lookup callback must be callable");
  return TrackUsingPointLookup(frame, [&](int id) { return Landmark{point_lookup(id)}; },
                               diagnostics, true);
}

bool StereoOptimizer::TrackWithSnapshot(
    StereoFrame& frame, const LocalMapSnapshot& snapshot,
    PoseDiagnostics* diagnostics, bool refine_tracked_pose) const {
  return TrackUsingPointLookup(frame, [&](int id) {
    const auto* p = snapshot.FindPoint(id);
    if (!p) throw std::out_of_range("Missing snapshot point");
    return Landmark{p->position, p->depth_information};
  }, diagnostics, refine_tracked_pose);
}

bool StereoOptimizer::TrackUsingPointLookup(
    StereoFrame& frame, const std::function<Landmark(int)>& point_lookup,
    PoseDiagnostics* diagnostics, bool refine_tracked_pose) const {
  if (frame.observations.size() < 15) {
    static const std::vector<Landmark> no_points;
    return Track(frame, no_points, diagnostics);
  }

  std::vector<int> point_ids;
  point_ids.reserve(frame.observations.size());
  for (const auto& observation : frame.observations) {
    if (observation.point < 0)
      throw std::out_of_range("Observation point ID must be nonnegative");
    point_ids.push_back(observation.point);
  }
  std::sort(point_ids.begin(), point_ids.end());
  point_ids.erase(std::unique(point_ids.begin(), point_ids.end()),
                  point_ids.end());

  std::vector<Landmark> points;
  points.reserve(point_ids.size());
  for (const int point_id : point_ids) {
    const Landmark point = point_lookup(point_id);
    if (!point.position.allFinite())
      throw std::invalid_argument("Point lookup returned a nonfinite value");
    points.push_back(point);
  }

  StereoFrame staged = frame;
  for (auto& observation : staged.observations) {
    const auto found =
        std::lower_bound(point_ids.begin(), point_ids.end(), observation.point);
    observation.point = static_cast<int>(found - point_ids.begin());
  }
  const bool tracked = (refine_tracked_pose &&
                        TryRefineTrackedPose(staged, points, diagnostics)) ||
                       Track(staged, points, diagnostics);
  if (!tracked) return false;
  for (auto& observation : staged.observations)
    observation.point = point_ids[observation.point];
  frame = std::move(staged);
  return true;
}
}  // namespace keyframe
