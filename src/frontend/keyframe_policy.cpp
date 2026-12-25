#include "tiger_vslam/keyframe_policy.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "tiger_vslam/stereo_model_context.h"

namespace keyframe {
namespace {
double MedianDisplacement(const StereoFrame& frame, const StereoFrame& last,
                          size_t* shared = nullptr) {
  std::unordered_map<int, cv::Point2f> previous;
  for (const auto& observation : last.observations)
    if (observation.point >= 0)
      previous.emplace(observation.point, observation.pixel);
  std::vector<double> distances;
  for (const auto& observation : frame.observations) {
    if (observation.point < 0) continue;
    const auto found = previous.find(observation.point);
    if (found == previous.end()) continue;
    const double distance = cv::norm(observation.pixel - found->second);
    if (std::isfinite(distance)) {
      distances.push_back(distance);
      if (shared) previous.erase(found);
    }
  }
  if (shared) *shared = distances.size();
  if (distances.empty()) return 0;
  std::sort(distances.begin(), distances.end());
  const size_t middle = distances.size() / 2;
  return distances.size() % 2
             ? distances[middle]
             : .5 * (distances[middle - 1] + distances[middle]);
}
}  // namespace
KeyframePolicy::KeyframePolicy(
    Camera camera, std::shared_ptr<const StereoModelContext> context,
    int feature_target, bool monocular, bool realtime_stereo_vi)
    : raw_(static_cast<bool>(context)),
      monocular_(monocular),
      realtime_stereo_vi_(!monocular && realtime_stereo_vi),
      near_depth_(35 * (context ? context->rig().baseline() : camera.baseline)),
      // Start triangulating before a long RS frame interval leaves
      // fewer than 15 common landmarks for the next keyframe.
      minimum_tracked_(monocular
                           ? (context && context->rollingShutter() ? 75 : 40)
                           : std::clamp<int64_t>(2LL * feature_target / 3, 50,
                                                 250)) {
  if (!monocular_) near_counter_.emplace(camera, context);
}

size_t KeyframePolicy::CountNear(
    const std::vector<Observation>& observations) const {
  return near_counter_ ? near_counter_->CountNear(observations) : 0;
}
size_t KeyframePolicy::CountNear(const std::vector<StereoSeed>& seeds) const {
  size_t count = 0;
  for (const auto& seed : seeds) {
    if (!seed.position.allFinite()) continue;
    const double depth = raw_ ? seed.position.norm() : seed.position.z();
    if (depth > 0 && depth < near_depth_ - (raw_ ? 1e-6 : 0)) ++count;
  }
  return count;
}
bool KeyframePolicy::NeedsNearProbe(const TrackingResult& result,
                                    const StereoFrame* last,
                                    const KeyframeDemand& demand,
                                    int feature_target) const {
  if (monocular_) return false;
  const int maximum_new = std::max(
      0, feature_target - static_cast<int>(result.frame.observations.size()));
  return result.state != TrackingState::kLost && result.pose_valid && last &&
         !demand.requested &&
         !(realtime_stereo_vi_ && result.frame.id == last->id + 1 &&
           demand.elapsed_seconds < .08) &&
         StereoKeyframeInserter::ShouldInsert(demand.tracked_near, maximum_new);
}
void KeyframePolicy::AddNearSupply(KeyframeDemand& demand,
                                   const std::vector<StereoSeed>& seeds) const {
  if (monocular_) return;
  demand.added_near = CountNear(seeds);
  if (StereoKeyframeInserter::ShouldInsert(demand.tracked_near,
                                           demand.added_near)) {
    demand.requested = true;
    demand.reasons |= static_cast<uint32_t>(KeyframeReason::kNearSupply);
  }
}
KeyframeDemand KeyframePolicy::Evaluate(
    const TrackingResult& result, const StereoFrame* last, int gap,
    const std::vector<StereoSeed>& seeds, bool seed_probe,
    const BackendResources& resources) const {
  // Busy optimization and mapper admission do not change frontend evidence.
  (void)resources;
  KeyframeDemand demand;
  if (result.state == TrackingState::kLost) return demand;
  const bool initial = !last;

  if (monocular_) {
    if (initial) {
      demand.requested = true;
      demand.urgent = true;
      demand.reasons |= static_cast<uint32_t>(KeyframeReason::kInitial);
      return demand;
    }
    if (!result.pose_valid) return demand;
    const int64_t distance = static_cast<int64_t>(result.frame.id) - last->id;
    if (distance <= 0) return demand;
    if (result.temporal_matches.size() >= kMinTemporalRecovery) {
      demand.requested = demand.urgent = true;
      demand.reasons |= static_cast<uint32_t>(KeyframeReason::kLowSupport);
      return demand;
    }
    demand.translation =
        (result.frame.pose.Center() - last->pose.Center()).norm();
    demand.rotation = Eigen::AngleAxisd(result.frame.pose.rotation *
                                        last->pose.rotation.transpose())
                          .angle();
    size_t shared = 0;
    demand.parallax = MedianDisplacement(result.frame, *last, &shared);
    demand.elapsed_seconds =
        static_cast<double>((static_cast<long double>(result.frame.timestamp) -
                             static_cast<long double>(last->timestamp)) *
                            1e-9L);
    const int64_t nominal_gap = std::max(1, gap);
    const int64_t shortest_gap = nominal_gap == 1 ? 1 : 2;
    // Interpret the nominal spacing at 20 Hz. A slower image stream must
    // still give mapping an opportunity after a similar amount of time.
    constexpr double kNominalFramePeriod = .05;
    const double frame_period = demand.elapsed_seconds / distance;
    const double cadence_adjustment =
        frame_period > 0 ? std::clamp(kNominalFramePeriod / frame_period, .4, 2.)
                         : 1.;
    const int64_t cadence_gap =
        gap <= 1 ? 1 : std::max(shortest_gap,
                              static_cast<int64_t>(std::llround(
                                  nominal_gap * cadence_adjustment)));
    const int64_t maximum_gap = 3 * cadence_gap;
    constexpr double kMinParallaxPx = 25.0;
    constexpr double kMinRotation = 0.14;  // ~8 deg
    constexpr size_t kMinShared = 30;
    const size_t tracked = result.frame.observations.size();
    // A valid pose with a fading cohort needs a mapping opportunity before
    // the normal covisibility gate can no longer be met. The owner still
    // requires enough accepted observations after triangulation.
    if (tracked >= 15 && tracked < static_cast<size_t>(minimum_tracked_) &&
        distance >= shortest_gap && shared >= 15) {
      demand.requested = demand.urgent = true;
      demand.reasons |= static_cast<uint32_t>(KeyframeReason::kLowSupport);
      return demand;
    }
    const bool low_support =
        tracked < 0.6 * last->observations.size();
    const double pixel_speed = demand.parallax * cadence_adjustment / distance;
    const double angular_speed = demand.rotation * cadence_adjustment / distance;
    const bool fast_motion = pixel_speed >= 5 || angular_speed >= .035;
    const bool slow_motion = pixel_speed <= 1 && angular_speed <= .008;
    int64_t minimum_gap = cadence_gap;
    if (low_support)
      minimum_gap = std::max(shortest_gap, cadence_gap / 2);
    else if (fast_motion)
      minimum_gap = std::max(shortest_gap, cadence_gap - 1);
    else if (slow_motion)
      minimum_gap = 2 * cadence_gap;
    if (distance < minimum_gap) return demand;
    // Weak covisibility: prefer relocalization/local-map tracking over a poorly
    // connected keyframe.
    if (shared < kMinShared && distance < maximum_gap) return demand;
    if (demand.parallax >= kMinParallaxPx) {
      demand.requested = true;
      demand.reasons |= static_cast<uint32_t>(KeyframeReason::kParallax);
    } else if (low_support) {
      demand.requested = true;
      demand.reasons |= static_cast<uint32_t>(KeyframeReason::kLowSupport);
    } else if (demand.rotation >= kMinRotation) {
      demand.requested = true;
      demand.reasons |= static_cast<uint32_t>(KeyframeReason::kMotion);
    } else if (distance >= maximum_gap) {
      demand.requested = true;
      demand.reasons |= static_cast<uint32_t>(KeyframeReason::kFrameGap);
    }
    return demand;
  }

  if (!result.pose_valid &&
      !(initial && result.state == TrackingState::kInitializing))
    return demand;
  auto add = [&](KeyframeReason reason, bool urgent = false) {
    demand.requested = true;
    demand.urgent = demand.urgent || urgent;
    demand.reasons |= static_cast<uint32_t>(reason);
  };
  demand.tracked_near = CountNear(result.frame.observations);
  if (initial) add(KeyframeReason::kInitial, true);
  // A bounded map snapshot can mark tracking degraded even when the
  // retained cohort and spatial distribution still support the pose.
  const auto& q = result.quality;
  const bool budget_only = realtime_stereo_vi_ && result.pose_valid &&
      (result.work.truncated || result.work.soft_time_exceeded) &&
      q.inlier_ratio && *q.inlier_ratio >= .5 && q.occupied_cells >= 4 &&
      q.normalized_rmse && q.mahalanobis_p95;
  const bool adjacent = realtime_stereo_vi_ && last && gap > 1 &&
      result.frame.id == last->id + 1 &&
      result.frame.timestamp - last->timestamp < 80000000;
  // At 20 Hz let moderate support loss persist for one ordinary frame.
  // Retain the frontend's immediate weak-stereo recovery threshold.
  if (result.frame.observations.size() <
      static_cast<size_t>(adjacent ? std::min(minimum_tracked_, 40)
                                   : minimum_tracked_))
    add(KeyframeReason::kLowSupport, true);
  if (result.state == TrackingState::kDegraded && !budget_only)
    add(KeyframeReason::kDegraded, true);
  if (result.relocalized) add(KeyframeReason::kRelocalized, true);
  if (last) {
    const int64_t distance = static_cast<int64_t>(result.frame.id) - last->id;
    if (distance >= gap) add(KeyframeReason::kFrameGap);
    demand.translation =
        (result.frame.pose.Center() - last->pose.Center()).norm();
    demand.rotation = Eigen::AngleAxisd(result.frame.pose.rotation *
                                        last->pose.rotation.transpose())
                          .angle();
    demand.parallax = MedianDisplacement(result.frame, *last);
    demand.elapsed_seconds =
        static_cast<double>((static_cast<long double>(result.frame.timestamp) -
                             static_cast<long double>(last->timestamp)) *
                            1e-9L);
    if (distance >= 2) {
      const double motion_t = monocular_ ? .25 : .15;
      const double motion_r = monocular_ ? .20 : .12;
      const double parallax_px = monocular_ ? 20 : 12;
      if ((!monocular_ && demand.translation >= motion_t) ||
          demand.rotation >= motion_r)
        add(KeyframeReason::kMotion);
      if (demand.parallax >= parallax_px) add(KeyframeReason::kParallax);
      if (demand.elapsed_seconds >= .5) add(KeyframeReason::kElapsed);
      if (!monocular_ && result.quality.occupied_cells < 4)
        add(KeyframeReason::kLowCoverage);
      if (!monocular_ && result.quality.stereo_observations < 80)
        add(KeyframeReason::kLowStereo);
    }
  }
  if (seed_probe) AddNearSupply(demand, seeds);
  return demand;
}
}  // namespace keyframe
