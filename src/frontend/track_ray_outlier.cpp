#include "tiger_vslam/track_ray_outlier.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "tiger_vslam/gyro_rotation.h"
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

TrackRayOutlierStatistics TrackRayOutlierFilter::Prefilter(
    StereoFrame& frame, const LocalMapSnapshot& snapshot,
    const StereoModelContext& context, const GyroRotation& gyro) const {
  TrackRayOutlierStatistics stats;
  Matrix3 current_rotation;
  if (!seeded_ || session_ != snapshot.token().session ||
      frame.timestamp <= last_timestamp_ns_ ||
      !gyro.rotationAt(frame.timestamp, current_rotation))
    return stats;
  const auto window = std::llround(options_.window_s * 1e9);
  const auto shift = std::llround(gyro.timeOffsetSeconds() * 1e9);
  const double rad = std::acos(-1.) / 180.;
  const double threshold = std::cos(options_.threshold_deg * rad);
  const double fixed_cam = std::cos(.5 * rad), fixed_world = std::cos(3. * rad);
  auto& observations = frame.observations;
  std::vector<unsigned char> drop(observations.size());
  for (size_t i = 0; i < observations.size(); ++i) {
    const auto& o = observations[i];
    if (!o.binding || !o.binding->track) continue;
    const auto found = history_.find(o.binding->track << 1);
    if (found == history_.end() || found->second.size() < 2) continue;

    // Causal subset of Forge track_outliers: (-2,-1) and (-3,-1).
    // The last committed samples and the current LK match share one
    // camera. The post-fit check still handles independent right rays.
    std::array<Vector3, 4> cam, world;
    std::array<int64_t, 4> times;
    if (!context.rig().UnprojectLeft({o.pixel.x, o.pixel.y}, cam[0]) ||
        !cam[0].allFinite() || !(cam[0].squaredNorm() > 0)) continue;
    cam[0].normalize();
    world[0] = current_rotation * cam[0];
    times[0] = frame.timestamp;
    size_t n = 1;
    for (auto it = found->second.rbegin(); it != found->second.rend() && n < 4; ++it) {
      if (frame.timestamp - it->timestamp_ns > window ||
          !gyro.coversInterval(it->timestamp_ns + shift, frame.timestamp + shift) ||
          !gyro.worldRay(it->timestamp_ns, it->bearing, world[n])) break;
      cam[n] = it->bearing;
      times[n++] = it->timestamp_ns;
    }
    if (n < 3) continue;  // New tracks have no future neighbours online.
    bool tested = false, consistent = false;
    for (size_t j = 2; j < n; ++j) {
      if (times[1] <= times[j]) continue;
      const double scale = double(times[0] - times[1]) / (times[1] - times[j]);
      if (scale > 4.) continue;
      const Vector3 pred = world[1] + scale * (world[1] - world[j]);
      tested = true;
      if (pred.dot(world[0]) >= threshold * pred.norm()) consistent = true;
    }
    if (!tested) continue;
    ++stats.observations_checked;
    // A rigidly attached gripper also has a smooth world ray. Compare
    // angular spread about each mean as in Forge camera_fixed.
    Vector3 c = Vector3::Zero(), w = Vector3::Zero();
    for (size_t j = 0; j < n; ++j) {
      c += cam[j];
      w += world[j];
    }
    c.normalize();
    w.normalize();
    bool stationary = true, rotating = false;
    for (size_t j = 0; j < n; ++j) {
      stationary &= c.dot(cam[j]) > fixed_cam;
      rotating |= w.dot(world[j]) < fixed_world;
    }
    const bool fixed = stationary && rotating;
    if (!consistent || fixed) {
      drop[i] = 1;
      ++stats.observations_rejected;
      if (fixed) ++stats.camera_fixed;
    }
  }
  if (!stats.observations_rejected) return stats;
  // Keep PnP viable on weak frames and fail open on a common gyro error.
  if (observations.size() - stats.observations_rejected < 15 ||
      stats.observations_rejected >
          options_.max_rejection_fraction * stats.observations_checked) {
    stats.frames_bypassed = 1;
    stats.observations_rejected = stats.camera_fixed = 0;
    return stats;
  }
  size_t kept = 0;
  for (size_t i = 0; i < observations.size(); ++i) {
    if (drop[i]) continue;
    if (kept != i) observations[kept] = std::move(observations[i]);
    ++kept;
  }
  observations.resize(kept);
  return stats;
}

TrackRayOutlierFilter::Verdict TrackRayOutlierFilter::Evaluate(
    uint64_t key, const Sample& current, const LocalMapSnapshot& snapshot,
    int64_t window_ns, const Eigen::Vector3d& current_ray, bool use_gyro,
    const GyroRotation* gyro) {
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
    Eigen::Vector3d ray = Eigen::Vector3d::Zero();
    if (use_gyro) {
      const int64_t shift = std::llround(gyro->timeOffsetSeconds() * 1e9);
      if (!gyro->coversInterval(it->timestamp_ns + shift,
                                current.timestamp_ns + shift) ||
          !gyro->worldRay(it->timestamp_ns, it->bearing, ray))
        continue;
    } else {
      const StereoFrame* past = snapshot.FindFrame(it->frame_id);
      if (!past || !past->pose.rotation.allFinite()) continue;
      ray = WorldRay(past->pose, it->bearing);
      if (ray.squaredNorm() < 0.5) continue;
    }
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
    const StereoModelContext& context, const GyroRotation* gyro) {
  TrackRayOutlierStatistics stats;
  const bool use_gyro = gyro && gyro->covers(frame.timestamp);
  if (!use_gyro &&
      (!frame.pose.rotation.allFinite() || !frame.pose.translation.allFinite()))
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
  struct Decision {
    Observation observation;
    bool valid = false;
    bool reject_left = false;
    bool right_cleared = false;
    bool left_unassessable = false;
    bool right_unassessable = false;
    uint64_t left_key = 0, right_key = 0;
    Sample left_sample{}, right_sample{};
  };
  std::vector<Decision> decisions;
  decisions.reserve(frame.observations.size());
  uint64_t left_assessable = 0, right_assessable = 0;
  uint64_t left_rejected = 0, right_rejected = 0;
  for (const auto& observation : frame.observations) {
    Decision decision;
    decision.observation = observation;
    if (observation.binding && observation.binding->track) {
      const uint64_t track = observation.binding->track;
      decision.left_key = track << 1;
      Eigen::Vector3d left_bearing;
      if (!rig.UnprojectLeft({observation.pixel.x, observation.pixel.y},
                             left_bearing) ||
          !left_bearing.allFinite()) {
        decision.valid = true;
        decision.reject_left = true;
        ++left_assessable;
        ++left_rejected;
      } else {
        decision.valid = true;
        left_bearing.normalize();
        decision.left_sample = {frame.id, frame.timestamp, left_bearing};
        Eigen::Vector3d left_ray = Eigen::Vector3d::Zero();
        if (use_gyro)
          gyro->worldRay(frame.timestamp, left_bearing, left_ray);
        else
          left_ray = WorldRay(frame.pose, left_bearing);
        const Verdict left =
            Evaluate(decision.left_key, decision.left_sample, snapshot,
                     window_ns, left_ray, use_gyro, gyro);
        if (left == Verdict::kUnassessable) {
          decision.left_unassessable = true;
        } else {
          ++left_assessable;
          if (left == Verdict::kRejected) {
            decision.reject_left = true;
            ++left_rejected;
          }
        }
      }
      if (!mono && !decision.reject_left && observation.right >= 0) {
        decision.right_key = decision.left_key | 1u;
        Eigen::Vector3d right_bearing;
        const float y = observation.right_y >= 0 ? observation.right_y
                                                 : observation.pixel.y;
        if (!rig.UnprojectRight({observation.right, y}, right_bearing) ||
            !right_bearing.allFinite()) {
          decision.right_cleared = true;
          ++right_assessable;
          ++right_rejected;
        } else {
          // right ray direction in the working left camera frame
          right_bearing = rig.rotation().transpose() * right_bearing;
          right_bearing.normalize();
          decision.right_sample = {frame.id, frame.timestamp, right_bearing};
          Eigen::Vector3d right_ray = Eigen::Vector3d::Zero();
          if (use_gyro)
            gyro->worldRay(frame.timestamp, right_bearing, right_ray);
          else
            right_ray = WorldRay(frame.pose, right_bearing);
          const Verdict right =
              Evaluate(decision.right_key, decision.right_sample, snapshot,
                       window_ns, right_ray, use_gyro, gyro);
          if (right == Verdict::kUnassessable) {
            decision.right_unassessable = true;
          } else {
            ++right_assessable;
            if (right == Verdict::kRejected) {
              decision.right_cleared = true;
              ++right_rejected;
            }
          }
        }
      }
    }
    decisions.push_back(std::move(decision));
  }
  // Judge each side separately: right rays are usually clean, and pooling
  // them would dilute a mass left-ray rejection (e.g. a bad pose frame).
  const uint64_t min_assessable =
      static_cast<uint64_t>(options_.bypass_min_assessable);
  const auto mass_rejection = [&](uint64_t assessable, uint64_t rejected) {
    return assessable >= min_assessable &&
           static_cast<double>(rejected) > options_.max_rejection_fraction *
                                               static_cast<double>(assessable);
  };
  const uint64_t total_frame_rejected = left_rejected + right_rejected;
  const bool frame_wide_rejection =
      total_frame_rejected >=
          static_cast<uint64_t>(options_.min_frame_rejections) &&
      !frame.observations.empty() &&
      static_cast<double>(total_frame_rejected) / frame.observations.size() >
          options_.max_frame_rejection_fraction;
  const bool loses_support = frame.observations.size() >= 15 &&
                             frame.observations.size() - left_rejected < 15;
  const bool bypass =
      loses_support || mass_rejection(left_assessable, left_rejected) ||
      mass_rejection(right_assessable, right_rejected) || frame_wide_rejection;
  const auto trim_history = [&] {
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
  };
  if (bypass) {
    stats.frames_bypassed = 1;
    trim_history();
    return stats;
  }
  std::vector<Observation> kept;
  kept.reserve(frame.observations.size());
  const auto store = [&](uint64_t key, const Sample& sample) {
    auto& entries = history_[key];
    entries.push_back(sample);
    while (static_cast<int>(entries.size()) > options_.history)
      entries.pop_front();
  };
  for (auto& decision : decisions) {
    if (!decision.valid) {
      kept.push_back(std::move(decision.observation));
      continue;
    }
    if (decision.reject_left) {
      ++stats.observations_rejected;
      continue;
    }
    if (decision.left_unassessable)
      ++stats.unassessable;
    else
      ++stats.observations_checked;
    store(decision.left_key, decision.left_sample);
    Observation accepted = std::move(decision.observation);
    if (!mono && (accepted.right >= 0 || decision.right_cleared)) {
      if (decision.right_cleared) {
        accepted.right = accepted.right_y = -1;
        ++stats.right_rays_cleared;
      } else {
        if (!decision.right_unassessable) ++stats.right_rays_checked;
        store(decision.right_key, decision.right_sample);
      }
    }
    kept.push_back(std::move(accepted));
  }
  frame.observations = std::move(kept);
  trim_history();
  return stats;
}
}  // namespace keyframe
