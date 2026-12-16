#include "tiger_vslam/track_ray_outlier.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/stereo_model_context.h"

namespace keyframe {
namespace {
Eigen::Vector3d WorldRay(const CameraPose& pose,
                         const Eigen::Vector3d& bearing) {
  Eigen::Vector3d ray = pose.rotation.transpose() * bearing;
  const double norm = ray.norm();
  if (!(norm > 1e-9) || !ray.allFinite()) return Eigen::Vector3d::Zero();
  return ray / norm;
}
}  // namespace

TrackRayOutlierFilter::TrackRayOutlierFilter(
    const TrackRayOutlierOptions& options)
    : options_(options) {
  if (!(options_.window_s > 0) || !(options_.threshold_deg > 0) ||
      options_.history < 2 || options_.max_neighbours < 2)
    throw std::invalid_argument("Invalid track ray outlier filter options");
  options_.max_neighbours = std::min(options_.max_neighbours, options_.history);
}

void TrackRayOutlierFilter::Reset() {
  history_.clear();
  seeded_ = false;
}

TrackRayOutlierFilter::Verdict TrackRayOutlierFilter::Evaluate(
    uint64_t key, const Sample& current, const LocalMapSnapshot& snapshot,
    int64_t window_ns, const Eigen::Vector3d& current_ray) {
  if (current_ray.squaredNorm() < 0.5) return Verdict::kRejected;
  const auto found = history_.find(key);
  if (found == history_.end()) return Verdict::kUnassessable;
  std::vector<std::pair<int64_t, Eigen::Vector3d>> usable;
  usable.reserve(found->second.size());
  // Walk from the newest accepted sample backwards; older samples beyond
  // `max_neighbours` or outside the window cannot predict the current ray.
  for (auto it = found->second.rbegin();
       it != found->second.rend() &&
       static_cast<int>(usable.size()) < options_.max_neighbours;
       ++it) {
    if (it->timestamp_ns >= current.timestamp_ns) continue;
    if (current.timestamp_ns - it->timestamp_ns > window_ns) continue;
    const StereoFrame* past = snapshot.FindFrame(it->frame_id);
    if (!past || !past->pose.rotation.allFinite()) continue;
    const Eigen::Vector3d ray = WorldRay(past->pose, it->bearing);
    if (ray.squaredNorm() < 0.5) continue;
    usable.emplace_back(it->timestamp_ns, ray);
  }
  if (usable.size() < 2) return Verdict::kUnassessable;
  const double threshold = options_.threshold_deg * std::acos(-1.0) / 180.0;
  double best = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < usable.size(); ++i) {
    for (size_t j = i + 1; j < usable.size(); ++j) {
      const int64_t ta = usable[i].first, tb = usable[j].first;
      if (tb == ta) continue;
      const double span = static_cast<double>(tb - ta);
      const double s = static_cast<double>(current.timestamp_ns - ta) / span;
      // Guard against extrapolating tiny noise over a long gap.
      if (!std::isfinite(s) || std::abs(s) > 4.0) continue;
      Eigen::Vector3d prediction =
          usable[i].second + s * (usable[j].second - usable[i].second);
      const double norm = prediction.norm();
      if (!(norm > 1e-9)) continue;
      prediction /= norm;
      const double angle = std::atan2(prediction.cross(current_ray).norm(),
                                      prediction.dot(current_ray));
      best = std::min(best, angle);
    }
  }
  if (!std::isfinite(best)) return Verdict::kUnassessable;
  return best <= threshold ? Verdict::kAccepted : Verdict::kRejected;
}

TrackRayOutlierStatistics TrackRayOutlierFilter::Filter(
    StereoFrame& frame, const LocalMapSnapshot& snapshot,
    const StereoModelContext& context) {
  TrackRayOutlierStatistics stats;
  if (!frame.pose.rotation.allFinite() || !frame.pose.translation.allFinite())
    return stats;
  const auto& token = snapshot.token();
  // Local BA / loop corrections update the historical frame poses exposed by
  // `snapshot`; stored camera-frame bearings are re-projected with those
  // current poses, so no per-correction history reset is needed. Only a new
  // session or a backward timestamp invalidates the map frame gauge.
  if (!seeded_ || token.session != session_ ||
      frame.timestamp <= last_timestamp_ns_) {
    history_.clear();
    session_ = token.session;
    seeded_ = true;
  }
  last_timestamp_ns_ = frame.timestamp;
  if (frame.observations.empty()) return stats;
  const auto& rig = context.rig();
  const bool mono = context.monocular();
  const int64_t window_ns =
      static_cast<int64_t>(std::llround(options_.window_s * 1e9));
  std::vector<Observation> kept;
  kept.reserve(frame.observations.size());
  const auto store = [&](uint64_t key, const Sample& sample) {
    auto& entries = history_[key];
    entries.push_back(sample);
    while (static_cast<int>(entries.size()) > options_.history)
      entries.pop_front();
  };
  for (const auto& observation : frame.observations) {
    if (!observation.binding || !observation.binding->track) {
      kept.push_back(observation);
      continue;
    }
    const uint64_t track = observation.binding->track;
    const uint64_t left_key = track << 1;
    Eigen::Vector3d left_bearing;
    if (!rig.UnprojectLeft({observation.pixel.x, observation.pixel.y},
                           left_bearing) ||
        !left_bearing.allFinite()) {
      ++stats.observations_rejected;
      continue;
    }
    left_bearing.normalize();
    Sample left_sample{frame.id, frame.timestamp, left_bearing};
    const Eigen::Vector3d left_ray = WorldRay(frame.pose, left_bearing);
    const Verdict left =
        Evaluate(left_key, left_sample, snapshot, window_ns, left_ray);
    if (left == Verdict::kRejected) {
      ++stats.observations_rejected;
      continue;
    }
    if (left == Verdict::kUnassessable)
      ++stats.unassessable;
    else
      ++stats.observations_checked;
    store(left_key, left_sample);
    Observation accepted = observation;
    if (!mono && accepted.right >= 0 && accepted.right_y >= 0) {
      const uint64_t right_key = left_key | 1u;
      Eigen::Vector3d right_bearing;
      if (!rig.UnprojectRight({accepted.right, accepted.right_y},
                              right_bearing) ||
          !right_bearing.allFinite()) {
        accepted.right = accepted.right_y = -1;
        ++stats.right_rays_cleared;
      } else {
        // right ray direction in the working left camera frame
        right_bearing = rig.rotation().transpose() * right_bearing;
        right_bearing.normalize();
        Sample right_sample{frame.id, frame.timestamp, right_bearing};
        const Eigen::Vector3d right_ray = WorldRay(frame.pose, right_bearing);
        const Verdict right =
            Evaluate(right_key, right_sample, snapshot, window_ns, right_ray);
        if (right == Verdict::kRejected) {
          accepted.right = accepted.right_y = -1;
          ++stats.right_rays_cleared;
        } else {
          if (right == Verdict::kAccepted) ++stats.right_rays_checked;
          store(right_key, right_sample);
        }
      }
    }
    kept.push_back(std::move(accepted));
  }
  frame.observations = std::move(kept);
  // Drop samples that can no longer be within any window.
  for (auto it = history_.begin(); it != history_.end();) {
    auto& entries = it->second;
    while (!entries.empty() &&
           frame.timestamp - entries.front().timestamp_ns > window_ns)
      entries.pop_front();
    if (entries.empty())
      it = history_.erase(it);
    else
      ++it;
  }
  return stats;
}
}  // namespace keyframe
