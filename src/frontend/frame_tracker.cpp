#include "tiger_vslam/frame_tracker.h"
#include "tiger_vslam/raw_stereo_frontend.h"

#include <algorithm>
#include <future>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <unordered_set>

#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/gyro_rotation.h"
#include "tiger_vslam/exposure_temporal_flow.h"
#include "tiger_vslam/online_vislam.h"
#include "tiger_vslam/pose_refinement_internal.h"
#include "tiger_vslam/stereo_pipeline_config.h"
#include "tiger_vslam/temporal_recovery.h"
#include "vi_motion_support.h"
#include "vi_stereo_tracks.h"
#include "vi_translation_recovery.h"
#include "temporal_corners.h"

namespace keyframe {
FrameTracker::FrameTracker(
    Camera camera, const StereoConfig& config,
    FeatureParallelExecutor* parallel,
    std::shared_ptr<const StereoModelContext> raw_context,
    std::shared_ptr<const StereoFactorFactory> factory,
    std::shared_ptr<const GyroRotation> gyro)
    : config_(ValidateStereoPipelineConfig(config)),
      factory_(std::move(factory)),
      parallel_(parallel),
      frontend_(camera, config.photometric_stereo, parallel, raw_context),
      optimizer_(camera, factory_, config_.tracking_budget),
      anchors_(camera, parallel, raw_context),
      local_map_(camera, raw_context, factory_, config_.tracking_budget,
                 raw_context || config_.async_history ? parallel : nullptr),
      relocalizer_(*config_.rolling_shutter),
      track_ray_filter_({config_.track_ray_window_s,
                         config_.track_ray_threshold_deg}),
      gyro_(std::move(gyro)) {
  const bool raw = config_.image_mode == StereoImageMode::kRawModel;
  if (!factory_ || !factory_->geometry() || !factory_->noise() ||
      raw != bool(raw_context) ||
      raw != (factory_->kind() == StereoFactorKind::kModelPixel) ||
      (raw && raw_context != factory_->geometry()->workingModel()))
    throw std::invalid_argument("Inconsistent FrameTracker production context");
}
FrameTrackingOutput FrameTracker::Process(
    const TrackingFrameInput& input,
    std::shared_ptr<const LocalMapSnapshot> snapshot,
    const FrameTrackingCallbacks& callbacks, FrontendTelemetry& telemetry) {
  if (!snapshot) throw std::invalid_argument("Missing tracking snapshot");
  const auto& budget = config_.tracking_budget;
  TrackingWorkStatistics work;
  OrbAppearanceChecks appearance;
  std::vector<cv::Point2f> drifted;
  std::unordered_set<int> drifted_points;
  std::unordered_map<int, cv::Point2f> appearance_suspects;
  std::unordered_set<int> abrupt_changes;
  work.snapshot_frames = snapshot->statistics().frames_retained;
  work.quality_ranked_frames = snapshot->statistics().quality_ranked_frames;
  work.snapshot_points = snapshot->statistics().points_retained;
  work.snapshot_observations = snapshot->statistics().observations_retained;
  work.truncated = snapshot->statistics().truncated;
  work.observations_dropped = snapshot->statistics().observations_dropped;
  auto deadline = callbacks.deadline;
  if (budget.soft_time_ms <= 0)
    deadline.reset();
  else if (!deadline)
    deadline = MakeFrontendDeadline(std::chrono::steady_clock::now(),
                                    budget.soft_time_ms);
  const auto expired = [&] {
    const bool late = deadline && std::chrono::steady_clock::now() >= *deadline;
    work.soft_time_exceeded |= late;
    return late;
  };
  using Stage = FrontendStage;
  const int id = input.id;
  StereoLkPyramids local_stereo_flow(input.images);
  auto& stereo_flow =
      input.stereo_flow ? *input.stereo_flow : local_stereo_flow;
  const auto& images = stereo_flow.images();
  const auto& previous = bridge_reference_ ? bridge_reference_->images : input.previous;
  const bool raw = config_.image_mode == StereoImageMode::kRawModel;
  const bool mono = config_.monocular;
  const bool ground_tracks = config_.vehicle_ground && config_.mono_stationary_start;
  if (id > 0 && !callbacks.prepare)
    throw std::invalid_argument("FrameTracker requires prepare callback");
  std::future<TemporalCorners> corners;
  TemporalFlowResult candidate_flow;
  auto* pending = mono && callbacks.vislam ? &candidate_flow : nullptr;
  FrameTrackingOutput output;
  auto& frame = output.tracking.frame;
  auto& diagnostics = output.diagnostics;
  frame.id = id;
  frame.timestamp = input.timestamp;
  std::vector<ObservationGroupId> cohort;
  std::vector<ObservationGroupId> patch_groups, mature_groups, anchor_groups,
      archive_groups;
  bool search_mature = false;
  std::unordered_set<int> temporal_points;
  std::vector<CrossKeyframeMatch> temporal_matches;
  std::unordered_set<int> near_points;
  const auto count_near = [&]() -> size_t {
    if (near_points.empty()) return 0;
    return std::count_if(frame.observations.begin(), frame.observations.end(),
                         [&](const auto& o) { return near_points.count(o.point); });
  };
  std::unique_ptr<StereoTemporalCycle> temporal_cycle;
  const auto measure = [&telemetry](Stage stage, auto&& callable) {
    return telemetry.Measure(stage, std::forward<decltype(callable)>(callable));
  };
  std::shared_ptr<const LocalMapSnapshot> projection;
  const auto projection_map = [&]() -> const LocalMapSnapshot& {
    if (!callbacks.projection_snapshot) return *snapshot;
    if (!projection) {
      projection = callbacks.projection_snapshot();
      if (!projection) throw std::logic_error("Missing projection snapshot");
      const auto& a = snapshot->token();
      const auto& b = projection->token();
      if (a.session != b.session || a.revision != b.revision ||
          a.geometry_generation != b.geometry_generation ||
          a.reference_frame != b.reference_frame ||
          a.reference_timestamp != b.reference_timestamp ||
          a.calibration_version != b.calibration_version ||
          a.noise_version != b.noise_version)
        throw std::logic_error("Projection snapshot changed during tracking");
    }
    return *projection;
  };
  const auto limit = [&](StereoFrame& target) {
    if (target.observations.size() >
        static_cast<size_t>(budget.max_observations)) {
      work.observations_dropped +=
          target.observations.size() - budget.max_observations;
      target.observations.resize(budget.max_observations);
      work.truncated = true;
    }
  };
  const auto describe = [&](bool success,
                            const std::string& reason = std::string{}) {
    auto result = DescribeTrackingWithPointLookup(
        frame, cohort, [&](int point) { return snapshot->Point(point); },
        *factory_, success, false, reason, temporal_matches);
    result.map_version = snapshot->token().revision;
    result.geometry_generation = snapshot->token().geometry_generation;
    result.reference_timestamp = snapshot->token().reference_timestamp;
    result.source_token = snapshot->token();
    expired();
    work.orb_appearance_compared = appearance.compared;
    work.orb_appearance_rejected = appearance.rejected;
    work.orb_anchor_changes = appearance.changed;
    work.near_tracked = success ? count_near() : 0;
    work.temporal_verified = temporal_matches.size();
    // PnP retries may replace the entire frame. Count only measurements
    // that survived under the same group and pass the final pose gate.
    const auto retained = [&](const std::vector<ObservationGroupId>& groups) -> size_t {
      if (groups.empty() || !result.pose_valid) return 0;
      return std::count_if(frame.observations.begin(), frame.observations.end(),
                           [&](const Observation& o) {
        return o.binding && std::find(groups.begin(), groups.end(), o.binding->group) != groups.end() &&
               factory_->Inlier(frame.pose, o, {snapshot->Point(o.point)}, 2.5);
      });
    };
    work.map_patch_inliers = retained(patch_groups);
    work.mature_inliers = retained(mature_groups);
    work.archive_inliers = retained(archive_groups);
    work.anchor_inliers = retained(anchor_groups);
    result.work = work;
    if (id == 0)
      result.state = TrackingState::kInitializing;
    else if (result.pose_valid && (work.truncated || work.soft_time_exceeded)) {
      result.state = TrackingState::kDegraded;
      if (!result.reason.empty()) result.reason += "; ";
      result.reason += work.soft_time_exceeded
                           ? "frontend soft deadline exceeded"
                           : "tracking budget truncated";
    }
    return result;
  };
  const auto stamp = [&](StereoFrame& target) {
    limit(target);
    if (callbacks.prepare) callbacks.prepare(target);
  };
  std::optional<CameraPose> vi_seed, candidate_motion;
  stereo_flow.seed_reference_.reset();
  const auto verified_stereo = [&] {
    return vi_seed && stereo_flow.seed_reference_ &&
        !stereo_flow.seed_reference_->previous.empty() &&
        StableStereoSupport(frame.observations, images.left.size(), [&](const auto& o) {
          const auto* p = snapshot->FindPoint(o.point);
          return p && factory_->Inlier(*vi_seed, o, {p->position}, 2.5);
        });
  };
  const auto retain_left = [&](const std::vector<Observation>& before) {
    if (!vi_seed || frame.observations.size() >= 40 ||
        frame.observations.size() >= before.size() || !callbacks.vislam->CanBridge())
      return;
    const auto& rig = factory_->geometry()->workingModel()->rig();
    RetainViLeftRays(before, frame.observations,
        [&](int point) -> std::optional<cv::Point2f> {
          const auto* p = snapshot->FindPoint(point);
          Eigen::Vector2d uv;
          if (!p || !(p->depth_information > 0.) || abrupt_changes.count(point) ||
              !rig.ProjectLeft(vi_seed->Transform(p->position), uv))
            return {};
          return cv::Point2f(uv.x(), uv.y());
        });
  };
  if (id > 0) {
    const auto* previous_frame =
        snapshot->FindFrame(snapshot->token().reference_frame);
    if (!previous_frame) {
      output.failure = FrameTrackingFailure::kTrackingAndRecovery;
      output.error = "Missing previous tracking frame";
      output.tracking = describe(false, output.error);
      return output;
    }
    const auto& last = *previous_frame;
    const bool temporal_recovery = raw && mono && *config_.rolling_shutter &&
                                   callbacks.vislam && gyro_;
    const bool check_motion = UseViMotionChecks(config_) && callbacks.vislam && gyro_ &&
        callbacks.vislam->GravityFromMap().has_value() &&
        (!config_.vehicle_motion || gyro_->coversInterval(
            last.timestamp + std::llround(gyro_->timeOffsetSeconds() * 1.e9),
            frame.timestamp + std::llround(gyro_->timeOffsetSeconds() * 1.e9)));
    const bool check_seeds = !mono && check_motion;
    if (temporal_recovery || check_seeds) {
      if ((!temporal_views_.empty() && temporal_views_.back().id + 1 != last.id) ||
          last.status == "relocalized")
        temporal_views_.clear();
      // Retain the already rate-limited, row-corrected frames. Fetch their
      // poses from one snapshot when needed, never from this image cache.
      // Preserve the last visual hosts for the rest of a short outage.
      if (!temporal_views_.empty()) {
        const auto* prev = snapshot->FindFrame(temporal_views_.back().id);
        if (!prev || prev->status == "imu_bridge" || prev->status == "imu_supported")
          temporal_views_.pop_back();
      }
      while (!temporal_views_.empty() &&
             (temporal_views_.size() >= kTemporalViewLimit ||
              !ValidTemporalHost(frame, temporal_views_.front().id,
                                 temporal_views_.front().timestamp)))
        temporal_views_.pop_front();
      temporal_views_.push_back(
          {last.id, last.timestamp, input.previous.left, input.previous.left_mask, {}});
    }
    const size_t bounded = std::min(
        last.observations.size(), static_cast<size_t>(budget.max_observations));
    const bool from_bootstrap = last.id == 0 && !raw && !config_.features &&
                                config_.realtime_priority.value_or(false);
    const auto feature_target =
        static_cast<size_t>(EffectiveFeatureTarget(config_));
    const size_t count =
        from_bootstrap ? std::min(bounded, feature_target) : bounded;
    std::vector<Observation> previous_observations(
        last.observations.begin(), last.observations.begin() + count);
    if (bridge_reference_) {
      // Revalidate IDs against this revision. The last good image may
      // precede several ordinary, observation-free map entries.
      previous_observations.clear();
      std::unordered_set<int> used;
      for (auto obs : bridge_reference_->observations) {
        const auto* point = snapshot->FindPoint(obs.point);
        if (!point || !used.insert(point->canonical_id).second) continue;
        obs.point = point->canonical_id;
        previous_observations.push_back(std::move(obs));
      }
    }
    if (bounded < last.observations.size()) {
      work.observations_dropped += last.observations.size() - bounded;
      work.truncated = true;
    }
    // Right temporal LK depends only on the last committed pixels. A VI
    // frame can match new disparities concurrently once both readers have
    // their own headers for the same immutable pyramid.
    std::future<std::unique_ptr<StereoTemporalCycle>> cycle;
    const bool parallel_cycle = parallel_ && parallel_->threads() > 1;
    const bool overlap_stereo = config_.async_history && parallel_cycle;
    // With the spatial quota, active tracks often fall below the nominal
    // refill threshold even on a good frame. The image-only response can
    // run alongside ground flow and LK. Mask and rank after pose inliers.
    if (ground_tracks && pending && overlap_stereo && config_.realtime_priority.value_or(false))
      corners = std::async(std::launch::async, [image = images.left] {
        return TemporalCorners(image);
      });
    const bool overlap_candidates = raw && pending && !bridge_reference_ &&
        overlap_stereo && config_.realtime_priority.value_or(false) &&
        !frontend_.monoCandidates().empty();
    if (config_.stereo_temporal_cycle && !mono) {
      TemporalPyramids shared;
      if (overlap_stereo) {
        measure(Stage::kTemporalCycle, [&] {
          right_pyramids_.Prepare(previous.right, images.right);
          shared = right_pyramids_;
        });
      }
      cycle = std::async(parallel_cycle ? std::launch::async : std::launch::deferred,
                         [&, overlap_stereo, shared = std::move(shared)]() mutable {
        return std::make_unique<StereoTemporalCycle>(
            previous.right, images.right, previous_observations, raw, 1.,
            overlap_stereo ? &shared : &right_pyramids_);
      });
    }
    frame.pose = last.pose;
    if (const auto* older = snapshot->FindFrame(last.id - 1)) {
      frame.pose = Compose(Compose(last.pose, Inverse(older->pose)), last.pose);
      // A 30 Hz stream sampled at 20 Hz alternates between one and two
      // source intervals. Before VI has velocity it uses this center.
      if (config_.image_rate_hz > 0 && last.timestamp > older->timestamp &&
          frame.timestamp > last.timestamp) {
        const double ratio = std::clamp(
            double(frame.timestamp - last.timestamp) /
                (last.timestamp - older->timestamp), .25, 3.);
        const Vector3 center = last.pose.Center() +
            ratio * (last.pose.Center() - older->pose.Center());
        frame.pose.translation = -frame.pose.rotation * center;
      }
    }
    const auto prediction = callbacks.vislam
        ? callbacks.vislam->Predict(last, frame.timestamp, frame.pose)
        : std::nullopt;
    if (prediction) frame.pose = *prediction;
    search_mature = config_.MonoMapMatching() && prediction && !bridge_reference_ &&
                    callbacks.vislam->CanBridge();
    if (callbacks.vislam && ground_tracks && !bridge_reference_)
      measure(Stage::kOpticalFlow, [&] {
        callbacks.vislam->ObserveGround(last, previous.left, images.left, frame);
      });
    const Vector3 predicted_center = frame.pose.Center();
    if (!mono && config_.async_history) vi_seed = prediction;
    const bool wide_motion = prediction && (bridge_reference_ ||
        Eigen::AngleAxisd(frame.pose.rotation * last.pose.rotation.transpose()).angle() > .10);
    work.flow_reference = previous_observations.size();
    frame.observations = measure(Stage::kOpticalFlow, [&] {
      std::vector<cv::Point2f> predictions;
      if (raw || prediction) {
        const auto& rig = factory_->geometry()->workingModel()->rig();
        // Measure the range in the image that supplied the LK points.
        // A bridge uses an older reference whose pose is not 'last'.
        // The 30 cm boundary measures concentration, not point validity.
        const bool metric = raw && *config_.rolling_shutter && !bridge_reference_ &&
                            (!mono || (callbacks.vislam && callbacks.vislam->GravityFromMap()));
        const double metres = metric && mono ? callbacks.vislam->Scale() : 1.;
        predictions.reserve(previous_observations.size());
        for (const auto& observation : previous_observations) {
          Eigen::Vector2d projected;
          const auto* point = snapshot->FindPoint(observation.point);
          if (metric && point && metres > 0.) {
            const double range = metres * last.pose.Transform(point->position).norm();
            if (std::isfinite(range)) {
              ++work.range_known;
              if (range < kNearRangeMeters) near_points.insert(observation.point);
            }
          }
          if (point && rig.ProjectLeft(frame.pose.Transform(point->position), projected) &&
              (wide_motion ||
               (projected - Eigen::Vector2d(observation.pixel.x, observation.pixel.y)).norm() <
                   (prediction ? 120 : 25)))
            predictions.emplace_back(projected.x(), projected.y());
          else
            predictions.emplace_back(-1.f, -1.f);
        }
      }
      // Only reuse speculative LK/stereo measurements if the source
      // associations survived map installation and the corrected seed
      // is within two pixels. Always fit the pose against the new map.
      if (auto* flow = callbacks.flow;
          flow && flow->target == id && prediction && !config_.temporal_orb_check &&
          flow->source.size() == previous_observations.size() &&
          flow->predictions.size() == predictions.size() &&
          flow->matches.size() >= 40) {
        // The map selector interleaves image cells. Recover its order using
        // immutable observation bindings instead of relying on vector indices.
        std::unordered_map<const ObservationBinding*, size_t> slot;
        for (size_t i = 0; i < flow->source.size(); ++i)
          slot.emplace(flow->source[i].binding.get(), i);
        bool compatible = slot.size() == predictions.size();
        std::vector<size_t> order(predictions.size());
        for (size_t i = 0; compatible && i < predictions.size(); ++i) {
          const auto& b = previous_observations[i];
          auto it = slot.find(b.binding.get());
          if (it == slot.end()) {
            compatible = false;
            break;
          }
          const auto j = it->second;
          const auto& a = flow->source[j];
          order[j] = i;
          compatible = a.point == b.point && a.pixel == b.pixel &&
              a.right == b.right && a.right_y == b.right_y && a.weight == b.weight &&
              cv::norm(flow->predictions[j] - predictions[i]) <= 2.;
        }
        if (compatible) {
          const auto rank = [&](const Observation& o) {
            return order[slot.at(o.binding.get())];
          };
          std::sort(flow->matches.begin(), flow->matches.end(),
                    [&](const auto& a, const auto& b) { return rank(a) < rank(b); });
          flow->reused = true;
          return std::move(flow->matches);
        }
      }
      auto tracked = frontend_.Track(
          previous.left, images.left, previous_observations,
          1., predictions, bridge_reference_ || overlap_candidates ? nullptr : pending,
          &left_pyramids_, images.left_mask);
      if (config_.mono_scale_window_s > 0. && prediction && !bridge_reference_ &&
          tracked.size() >= 40 && callbacks.vislam->CanBridge()) {
        const auto relative = Compose(*prediction, Inverse(last.pose));
        if (callbacks.vislam->Scale() * relative.translation.norm() > .2) {
          const auto& rig = factory_->geometry()->workingModel()->rig();
          std::unordered_map<int, cv::Point2f> before;
          for (const auto& o : previous_observations) before.emplace(o.point, o.pixel);
          std::vector<Observation> consistent;
          consistent.reserve(tracked.size());
          for (const auto& o : tracked) {
            const auto& p = before.at(o.point);
            Vector3 a, b;
            if (rig.UnprojectLeft({p.x, p.y}, a) &&
                rig.UnprojectLeft({o.pixel.x, o.pixel.y}, b) &&
                ConsistentViRay(relative, a, b))
              consistent.push_back(o);
          }
          // A bad motion seed must never veto a majority of the image.
          if (consistent.size() >= 30 && 3 * consistent.size() >= 2 * tracked.size())
            tracked.swap(consistent);
        }
      }
      // A projected centre alone cannot compensate for the rotation
      // across an LK patch during a fast wrist turn. An earlier bridge
      // image need not have the orientation of the preceding frame.
      if (raw && prediction && *config_.rolling_shutter && !bridge_reference_ &&
          tracked.size() < 65 && previous_observations.size() > tracked.size() + 8 &&
          callbacks.vislam->GravityFromMap()) {
        const Matrix3 rotation = prediction->rotation * last.pose.rotation.transpose();
        if (Eigen::AngleAxisd(rotation).angle() > .075) {
          const size_t count = tracked.size();
          RecoverRotatedTracks(factory_->geometry()->workingModel()->rig(),
                               previous, images, rotation, previous_observations,
                               predictions, tracked, parallel_);
          work.rotated_flow_added = tracked.size() - count;
        }
      }
      if (config_.temporal_orb_check) {
        std::unordered_map<int, cv::Point2f> before;
        before.reserve(previous_observations.size());
        for (const auto& observation : previous_observations)
          before.emplace(observation.point, observation.pixel);
        std::vector<TemporalAppearanceObservation> matches;
        matches.reserve(tracked.size());
        for (const auto& observation : tracked)
          matches.push_back({static_cast<uint64_t>(observation.point),
                             before.at(observation.point), observation.pixel});
        const auto checks = temporal_appearance_.Check(previous.left, images.left,
                                                       matches, appearance,
                                                       config_.temporal_orb_max_hamming);
        for (size_t i = 0; i < tracked.size(); ++i) {
          if (checks[i] != OrbAppearance::kConsistent)
            appearance_suspects.emplace(tracked[i].point, tracked[i].pixel);
          if (checks[i] == OrbAppearance::kAbruptChange)
            abrupt_changes.insert(tracked[i].point);
        }
      }
      return tracked;
    });
    // Deferred candidate LK leaves no current count yet. Compute just the
    // response now. Replenishment still depends on the final inliers.
    if (pending && !corners.valid() && parallel_cycle && config_.async_history &&
        config_.realtime_priority.value_or(false)) {
      const auto live = std::count_if(pending->valid.begin(), pending->valid.end(),
                                      [](unsigned char ok) { return ok != 0; });
      const auto target = std::min(EffectiveFeatureTarget(config_), budget.max_observations);
      if (live < target * 2 / 3 || frame.observations.size() < 50)
        corners = std::async(std::launch::async, [image = images.left] {
          return TemporalCorners(image);
        });
    }
    if (!overlap_stereo && cycle.valid())
      temporal_cycle = measure(Stage::kTemporalCycle, [&] { return cycle.get(); });
    if (!callbacks.flow || !callbacks.flow->reused) {
      if (left_pyramids_.Matches(images.left))
        stereo_flow.left_ = left_pyramids_.current;
      if (!mono && right_pyramids_.Matches(images.right))
        stereo_flow.right_ = right_pyramids_.current;
    }
    work.flow_tracked = frame.observations.size();
    // Do not let a historical patch put a motion/ray or PnP outlier back
    // into the same frame. Failed LK tracks can still be recovered.
    if (search_mature) {
      temporal_points.reserve(frame.observations.size());
      for (const auto& o : frame.observations)
        temporal_points.insert(snapshot->CanonicalPoint(o.point));
    }
    work.near_reference = near_points.size();
    work.near_flow = count_near();
    if (check_seeds && !config_.vehicle_motion)
      stereo_flow.seed_reference_.emplace();
    if (config_.track_outliers && gyro_ && !expired()) {
      const auto stats = measure(Stage::kOpticalFlow, [&] {
        return track_ray_filter_.Prefilter(
            frame, *snapshot, *factory_->geometry()->workingModel(), *gyro_);
      });
      work.track_prefilter_checked = stats.observations_checked;
      work.track_prefilter_rejected = stats.observations_rejected;
      work.track_prefilter_fixed = stats.camera_fixed;
      work.track_prefilter_bypassed = stats.frames_bypassed;
      if (check_motion && prediction && !bridge_reference_ &&
          callbacks.vislam->CanBridge()) {
        const auto& rig = factory_->geometry()->workingModel()->rig();
        bool supported = false;
        work.predicted_flow_rejected = measure(Stage::kOpticalFlow, [&] {
          return ScreenPredictedFlow(frame.observations, images.left.size(),
              [&](int id) -> std::optional<cv::Point2f> {
                const auto* p = snapshot->FindPoint(id);
                Eigen::Vector2d pixel;
                if (!p || !rig.ProjectLeft(prediction->Transform(p->position), pixel))
                  return {};
                return cv::Point2f(pixel.x(), pixel.y());
              }, &supported);
        });
        if (mono) {
          if (!config_.vehicle_motion || supported)
            candidate_motion = Compose(*prediction, Inverse(last.pose));
        } else if (!config_.vehicle_motion || supported) {
          // A moving surface can agree with the camera for one exposure.
          // Prefer the oldest nearby view with a usable pose from this
          // exact snapshot. A bridge never serves as visual evidence.
          auto& ref = stereo_flow.seed_reference_.emplace();
          for (const auto& view : temporal_views_) {
            if (view.id >= last.id || view.image.empty()) continue;
            const auto relative = OlderSeedMotion(
                frame, snapshot->FindFrame(view.id), view.timestamp, *prediction);
            if (!relative) continue;
            ref = {*relative, view.image, view.mask};
            work.stereo_reference_age_ns = frame.timestamp - view.timestamp;
            break;
          }
          if (ref.previous.empty() && !previous.left.empty() &&
              last.status != "imu_bridge" && last.status != "imu_supported" &&
              !last.observations.empty() && ValidTemporalHost(frame, last.id, last.timestamp)) {
            ref = {Compose(last.pose, Inverse(*prediction)), previous.left, previous.left_mask};
            work.stereo_reference_age_ns = frame.timestamp - last.timestamp;
          }
        }
      }
    }
    work.near_after_prefilter = count_near();
    const auto flow_observations = frame.observations.size();
    std::vector<Observation> left_flow;
    if (raw && prediction && config_.async_history && *config_.rolling_shutter &&
        flow_observations >= kMinTemporalRecovery && callbacks.vislam->GravityFromMap())
      left_flow = frame.observations;
    if (mono) {
      for (auto& observation : frame.observations) {
        observation.right = -1;
        observation.right_y = -1;
      }
    } else if (!callbacks.flow || !callbacks.flow->reused) {
      measure(Stage::kStereo, [&] {
        frontend_.MatchStereo(stereo_flow, frame.observations,
                              !config_.anchor_tracking);
      });
    }
    if (cycle.valid())
      temporal_cycle = measure(Stage::kTemporalCycle, [&] { return cycle.get(); });
    std::vector<Observation> before_right_check;
    // Keep visual recovery available even if VI withheld a suspect seed.
    // Left-only retry and local-map refinement verify their own geometry.
    const bool allow_visual_retry = raw || callbacks.vislam;
    if (allow_visual_retry && temporal_cycle)
      before_right_check = frame.observations;
    if (temporal_cycle)
      measure(Stage::kTemporalCycle,
              [&] { temporal_cycle->Filter(frame.observations); });
    retain_left(before_right_check);
    const auto temporal_observations = frame.observations.size();
    // Only skip optional searches when the measured stereo pixels are
    // distributed and both cameras verify the inertial prediction.
    const bool verify_early = vi_seed && work.stereo_reference_age_ns > 0 &&
        temporal_observations >= kStableStereoTracks && temporal_observations < 40;
    if (verify_early) stamp(frame);
    const bool stable_flow = verify_early && verified_stereo();
    work.stereo_flow_supported = stable_flow;
    // A failed right match can still leave a usable *left* ray. Request
    // independently verified pixels before the stereo PnP loses support.
    const bool weak_tracks = mono
        ? (temporal_observations < 30 &&
           (bridge_reference_ || *config_.rolling_shutter || temporal_observations < 8))
        : temporal_observations < 40 && !stable_flow;
    work.near_dominated = mono && raw && *config_.rolling_shutter &&
        config_.async_history && prediction && work.flow_reference &&
        work.flow_reference == work.range_known &&
        NearTracksDominate(temporal_observations, work.near_after_prefilter,
                           work.near_flow - work.near_after_prefilter);
    if (config_.multiview_odometry && prediction &&
        (weak_tracks || work.near_dominated) && !expired()) {
      work.history_added = measure(Stage::kLocalMap, [&] {
        return callbacks.vislam->RecoverHistoryTracks(frame, *snapshot, images.left_mask);
      });
      work.added_observations += work.history_added;
    }
    const auto verified = frame.observations.size();
    if (!stable_flow && (mono || temporal_observations < 40) && !expired())
      measure(Stage::kLocalMap, [&] {
        const double scale = callbacks.vislam && config_.mono_scale_window_s > 0.
            ? callbacks.vislam->Scale() : 1.;
        RecoverMapObservations(frame, *snapshot, images.left,
                               static_cast<int>(verified - temporal_observations),
                               scale, images.left_mask, candidate_motion && verified < 40,
                               &work);
      });
    std::vector<size_t> aligned;
    if (search_mature && temporal_observations >= 30 && !expired())
      aligned = measure(Stage::kLocalMap, [&] {
        return local_map_.AlignMature(images, frame, *snapshot, work);
      });
    if (!stable_flow) stamp(frame);
    for (const auto i : aligned)
      anchor_groups.push_back(frame.observations.at(i).binding->group);
    if (mono && callbacks.vislam)
      for (size_t i = verified; i < frame.observations.size(); ++i)
        patch_groups.push_back(frame.observations[i].binding->group);
    if (callbacks.capture_candidates)
      diagnostics.candidates = frame.observations;
    // Use only temporal matches and verified VI tracks from earlier
    // images. Do not recycle failed PnP or unverified patch matches.
    std::vector<Observation> sparse;
    // Preserve the independent pixels before PnP removes the minority.
    std::vector<Observation> before_pose;
    if (work.near_dominated) before_pose = frame.observations;
    if (prediction && verified >= 8 && temporal_observations < 30)
      sparse.assign(frame.observations.begin(), frame.observations.begin() +
                    std::min(verified, frame.observations.size()));
    const auto bridge = [&] {
      if (!prediction || !callbacks.vislam->CanBridge()) return false;
      frame.pose = *prediction;
      frame.observations.clear();
      std::unordered_set<int> cells;
      for (const auto& obs : sparse) {
        if (!factory_->Inlier(frame.pose, obs, {snapshot->Point(obs.point)}, 2.5))
          continue;
        cells.insert(4 * int(4 * obs.pixel.y / images.left.rows) +
                     int(4 * obs.pixel.x / images.left.cols));
        frame.observations.push_back(obs);
      }
      const bool supported = frame.observations.size() >= 8 && cells.size() >= 3;
      if (!supported) frame.observations.clear();
      frame.status = supported ? "imu_supported" : "imu_bridge";
      if (!bridge_reference_)
        bridge_reference_ = VisualReference{previous, std::move(previous_observations)};
      stamp(frame);
      if (supported) callbacks.vislam->RefineTracking(frame, *snapshot);
      cohort = CaptureTrackingCohort(frame);
      if (callbacks.capture_candidates) diagnostics.accepted = frame.observations;
      auto result = describe(true);
      result.state = TrackingState::kDegraded;
      result.pose_valid = true;
      result.reason = supported ? "IMU prediction with sparse visual support"
                                : "IMU prediction without visual support";
      diagnostics.tracking_state = result.state;
      diagnostics.tracking_quality = result.quality;
      diagnostics.tracking_reason = result.reason;
      output.tracking = std::move(result);
      return true;
    };
    // RecoverMapObservations has released the feature pool. PnP uses
    // only mapped points. Join before recovery or local-map jobs can
    // reuse the pool, including when PnP fails.
    std::future<TemporalFlowResult> candidate_job;
    if (overlap_candidates)
      candidate_job = std::async(std::launch::async, [&] {
        const auto& candidates = frontend_.monoCandidates();
        if (*config_.rolling_shutter && prediction && wide_motion) {
          // New monocular tracks have no depth yet. Project only the
          // relative rotation to seed LK during a fast wrist turn.
          const auto& rig = factory_->geometry()->workingModel()->rig();
          const Matrix3 rotation = prediction->rotation * last.pose.rotation.transpose();
          std::vector<cv::Point2f> pixels, seeds;
          for (const auto& c : candidates) {
            pixels.push_back(c.pixel);
            Vector3 ray;
            Eigen::Vector2d pixel;
            if (rig.UnprojectLeft({c.pixel.x, c.pixel.y}, ray) &&
                rig.ProjectLeft(rotation * ray, pixel))
              seeds.emplace_back(pixel.x(), pixel.y());
            else
              seeds.emplace_back(-1.f, -1.f);
          }
          return MotionSeededFlow(previous.left, images.left, pixels, seeds,
                                  .7, &left_pyramids_, parallel_);
        }
        return RawCandidateFlow(previous.left, images.left, candidates,
                                left_pyramids_, parallel_);
      });
    bool tracked = measure(Stage::kPose, [&] {
          cohort = CaptureTrackingCohort(frame);
          const auto lookup = [&](int point) { return snapshot->Point(point); };
          if (!abrupt_changes.empty() && flow_observations >= 30) {
            // Fit the pose on consistent tracks so a suspected observation
            // cannot make its own reprojection pass. Keep the usual robust
            // solve available when the independent fit lacks support.
            StereoFrame trusted = frame;
            trusted.observations.resize(temporal_observations);
            auto& observations = trusted.observations;
            observations.erase(std::remove_if(observations.begin(), observations.end(),
                [&](const auto& observation) {
                  return abrupt_changes.count(observation.point) != 0;
                }), observations.end());
            PoseDiagnostics trusted_diagnostics;
            if (observations.size() >= 30 &&
                optimizer_.TrackWithSnapshot(trusted, *snapshot, &trusted_diagnostics) &&
                observations.size() >= 25) {
              const size_t trusted_count = observations.size();
              std::unordered_set<int> retained;
              for (const auto& observation : observations)
                retained.insert(observation.point);
              // Recover only suspected tracks and mono projection additions;
              // leave rejected members of the trusted fit out of the frame.
              for (size_t i = 0; i < frame.observations.size(); ++i) {
                const auto& observation = frame.observations[i];
                if ((abrupt_changes.count(observation.point) ||
                     i >= temporal_observations) &&
                    !retained.count(observation.point) &&
                    factory_->Inlier(trusted.pose, observation,
                                     {lookup(observation.point)}, 2.5)) {
                  observations.push_back(observation);
                  retained.insert(observation.point);
                }
              }
              if (observations.size() - trusted_count >=
                      std::max<size_t>(5, trusted_count / 10) && !expired()) {
                StereoFrame polished = trusted;
                if (optimizer_.TrackWithSnapshot(polished, *snapshot, nullptr, true) &&
                    polished.observations.size() >= observations.size())
                  trusted = std::move(polished);
              }
              trusted_diagnostics.inputs = static_cast<int>(frame.observations.size());
              trusted_diagnostics.refined_inliers = static_cast<int>(trusted.observations.size());
              frame = std::move(trusted);
              diagnostics.pose = trusted_diagnostics;
              return true;
            }
          }
          // Ambiguous projected patches can outnumber temporal tracks. Fit
          // the trusted cohort first, then verify each added observation.
          const bool can_retry_flow = temporal_observations >= 15 &&
              temporal_observations < frame.observations.size();
          const bool prefer_flow = can_retry_flow &&
              (!mono || frame.observations.size() > 2 * temporal_observations);
          const auto track_flow = [&] {
            StereoFrame flowed = frame;
            flowed.observations.resize(temporal_observations);
            if (!optimizer_.TrackWithSnapshot(flowed, *snapshot, &diagnostics.pose))
              return false;
            for (size_t i = temporal_observations; i < frame.observations.size(); ++i) {
              const auto& added = frame.observations[i];
              if (factory_->Inlier(flowed.pose, added, {lookup(added.point)}, 2.5))
                flowed.observations.push_back(added);
            }
            frame = std::move(flowed);
            return true;
          };
          // Verify IMU predictions in native pixels even during a fast turn.
          // This keeps the oblique rays discarded by perspective PnP. After
          // a visual gap we still require independent pose estimation.
          if (((raw && (mono || *config_.rolling_shutter) && config_.async_history) ||
               (mono && config_.mono_scale_window_s > 0.)) && prediction &&
              !bridge_reference_ && !prefer_flow && temporal_observations >= 60 &&
              callbacks.vislam->CanBridge() &&
              TryRefineInertialPrediction(*factory_, frame, *snapshot,
                                           config_.tracking_budget,
                                           callbacks.vislam->Scale(), diagnostics.pose))
            return true;
          return (prefer_flow && track_flow()) ||
                 optimizer_.TrackWithSnapshot(frame, *snapshot, &diagnostics.pose) ||
                 (can_retry_flow && !prefer_flow && track_flow());
        });
    if (candidate_job.valid())
      measure(Stage::kOpticalFlow, [&] { candidate_flow = candidate_job.get(); });
    if (!left_flow.empty() && measure(Stage::kPose, [&] {
          const double scale = mono ? callbacks.vislam->Scale() : 1.;
          return RetryTranslation(frame, tracked, *prediction, scale,
                                  std::move(left_flow), *snapshot, stereo_flow, stamp);
        })) {
      tracked = true;
      cohort = CaptureTrackingCohort(frame);
    }
    if (!before_pose.empty() && measure(Stage::kPose, [&] {
          return RetryBackgroundTranslation(frame, tracked, *prediction,
                                            callbacks.vislam->Scale(), before_pose,
                                            *factory_, *snapshot);
        })) {
      work.background_refit = true;
      stamp(frame);
      cohort = CaptureTrackingCohort(frame);
      tracked = true;
    }
    if (temporal_recovery && temporal_views_.size() >= 2) {
      Matrix3 from, to;
      const int64_t shift = std::llround(gyro_->timeOffsetSeconds() * 1.e9);
      if (gyro_->coversInterval(last.timestamp + shift, frame.timestamp + shift) &&
          gyro_->rotationAt(last.timestamp, from) &&
          gyro_->rotationAt(frame.timestamp, to)) {
        CameraPose seed;
        seed.rotation = to.transpose() * from * last.pose.rotation;
        seed.translation = -seed.rotation * predicted_center;
        // The dominant moving object can have enough tracks for PnP.
        // Treat disagreement with the independent rotation as a reason
        // to seek a second visual solution, never as a pose measurement.
        // Do not immediately seed another optional search from points
        // just created in a three-view recovery.
        const bool retry_weak = tracked && frame.observations.size() >= 28 &&
            last.status != "temporal_recovery" &&
            config_.async_history && prediction && work.range_known &&
            work.range_known == work.flow_reference &&
            callbacks.vislam->WeakVisualRejectionPending() &&
            WeakPoseConflict(frame, *prediction, callbacks.vislam->Scale()) &&
            callbacks.vislam->CanBridge();
        if (!tracked || frame.observations.size() < 28 || retry_weak ||
            Eigen::AngleAxisd(frame.pose.rotation * seed.rotation.transpose())
                    .angle() > .028) {
          temporal_matches = measure(Stage::kPose, [&] {
            const bool unaligned = !callbacks.vislam->GravityFromMap();
            const double meters_per_unit = unaligned ? 0. : callbacks.vislam->Scale();
            double search_scale = callbacks.vislam->Scale();
            if (unaligned) {
              // Before VI alignment the monocular gauge is arbitrary. Use
              // the observed median range for the LK search and motion
              // bounds only. Do not rescale the live map or IMU state.
              std::vector<double> ranges;
              for (const auto& o : last.observations) {
                if (const auto* p = snapshot->FindPoint(o.point)) {
                  const double range = last.pose.Transform(p->position).norm();
                  if (range > 0 && std::isfinite(range)) ranges.push_back(range);
                }
              }
              if (ranges.size() >= 10) {
                auto mid = ranges.begin() + ranges.size() / 2;
                std::nth_element(ranges.begin(), mid, ranges.end());
                search_scale = .5 / *mid;
              }
            }
            const bool independent = config_.track_outliers && prediction &&
                                     !unaligned && callbacks.vislam->CanBridge();
            return RecoverTemporal(frame, images, seed, search_scale, meters_per_unit,
                                   tracked, independent, projection_map(), stamp, work);
          });
          if (!temporal_matches.empty()) tracked = true;
        }
      }
    }
    if (!tracked) {
      bool recovered_pose = false;
      if (!before_right_check.empty() && !expired()) {
        StereoFrame retry = frame;
        std::unordered_set<int> retained;
        for (const auto& observation : retry.observations)
          retained.insert(observation.point);
        for (auto observation : before_right_check) {
          if (retained.count(observation.point) || abrupt_changes.count(observation.point))
            continue;
          observation.right = observation.right_y = -1;
          retry.observations.push_back(observation);
        }
        if (retry.observations.size() > frame.observations.size()) {
          stamp(retry);
          const auto retry_cohort = CaptureTrackingCohort(retry);
          recovered_pose = measure(Stage::kPose, [&] {
            return optimizer_.TrackWithSnapshot(retry, *snapshot, &diagnostics.pose);
          });
          if (recovered_pose) {
            frame = std::move(retry);
            cohort = retry_cohort;
          }
        }
      }
      // Sudden stops can invalidate both the motion seed and the IMU
      // prediction. Retry the last committed pose with the same snapshot.
      if (!recovered_pose && raw && *config_.rolling_shutter &&
          frame.observations.size() >= 15 && !expired()) {
        StereoFrame retry = frame;
        retry.pose = last.pose;
        if (measure(Stage::kPose, [&] {
              return optimizer_.TrackWithSnapshot(retry, *snapshot, &diagnostics.pose);
            })) {
          frame = std::move(retry);
          recovered_pose = true;
        }
      }
      // Recover from the cached BA keyframes before a sparse image is
      // lost. Waiting for a blind frame can leave too few common tracks
      // to rank the useful hosts at the next image.
      const bool weak_vi = mono && prediction && temporal_observations < 40 &&
                           callbacks.vislam->CanBridge();
      if (!recovered_pose && allow_visual_retry &&
          (!mono || bridge_reference_ || weak_vi) && !expired())
        output.local_map_observations = measure(Stage::kLocalMap, [&] {
          return local_map_.Refine(stereo_flow, frame, projection_map(), frontend_, optimizer_,
                                   stamp, &work, abrupt_changes, &diagnostics.pose);
        });
      if (recovered_pose || output.local_map_observations > 0) {
        if (!recovered_pose)
          cohort = CaptureTrackingCohort(frame);
        if (callbacks.capture_candidates) diagnostics.candidates = frame.observations;
      } else {
        if (!measure(Stage::kRelocalization, [&] {
              return relocalizer_.Recover(images.left, frame, *snapshot,
                                          optimizer_, stamp,
                                          budget.max_recovery_entries,
                                          config_.async_history ? parallel_ : nullptr, images.left_mask);
            })) {
          if (bridge()) return output;
          output.failure = FrameTrackingFailure::kTrackingAndRecovery;
          output.error =
              "Tracking and relocalization failed at frame " + std::to_string(id);
          if (mono)
            output.error += " (previous=" + std::to_string(previous_observations.size()) +
                            ", optical_flow=" + std::to_string(flow_observations) +
                            ", pose_inputs=" + std::to_string(diagnostics.pose.inputs) +
                            ", pnp_inliers=" + std::to_string(diagnostics.pose.ransac_inliers) + ")";
          output.tracking = describe(false, output.error);
          return output;
        }
        measure(Stage::kMapUpdate, [&] {
          if (callbacks.canonicalize_recovery)
            callbacks.canonicalize_recovery(frame);
        });
        if (!mono)
          measure(Stage::kStereo,
                  [&] { frontend_.MatchStereo(stereo_flow, frame.observations); });
        if (temporal_cycle)
          measure(Stage::kTemporalCycle, [&] {
            if (raw)
              temporal_cycle->FilterRecovered(frame.observations);
            else
              temporal_cycle->Filter(frame.observations);
          });
        stamp(frame);
        if (callbacks.capture_candidates)
          diagnostics.candidates = frame.observations;
        if (!measure(Stage::kPose, [&] {
              cohort = CaptureTrackingCohort(frame);
              return optimizer_.TrackWithSnapshot(frame, *snapshot, &diagnostics.pose);
            })) {
          if (bridge()) return output;
          output.failure = FrameTrackingFailure::kRecoveryStereo;
          output.error = "Stereo recovery validation failed";
          output.tracking = describe(false, output.error);
          return output;
        }
      }
    }
    // Once the independent visual retries have failed, do not admit an
    // inconsistent foreground pose to the local map. A bounded bridge
    // keeps the last visual image as the next optical-flow reference.
    if (raw && *config_.rolling_shutter && config_.async_history && prediction &&
        temporal_matches.empty() &&
        WeakRotationConflict(frame, *prediction, kWeakTrackingObservations) &&
        callbacks.vislam->GravityFromMap() && bridge())
      return output;
    // Weak parallax can make translation ambiguous even with many PnP
    // inliers. Test the same raw pixels against the IMU prior and mature
    // BA points before deciding to discard this image. The subsequent
    // mapping solve receives measurements, never this pose as a factor.
    if (mono && config_.multiview_odometry && prediction && temporal_matches.empty() &&
        frame.status != "relocalized" && frame.observations.size() < 30) {
      const auto agrees = [&](const CameraPose& pose, double distance, double angle) {
        return callbacks.vislam->Scale() *
                       (pose.Center() - prediction->Center()).norm() <= distance &&
               Eigen::AngleAxisd(pose.rotation * prediction->rotation.transpose())
                       .angle() <= angle;
      };
      if (!agrees(frame.pose, .05, .025) && callbacks.vislam->CanBridge()) {
        // Seek independent support from retained BA keyframes before
        // relying on a weak temporal track. Refine requires bidirectional
        // matching, a patch check and a new robust pose with >=5 new inliers.
        bool recovered = false;
        if (!output.local_map_observations && !expired()) {
          StereoFrame retry = frame;
          retry.pose = *prediction;
          PoseDiagnostics pose;
          const int added = measure(Stage::kLocalMap, [&] {
            return local_map_.Refine(stereo_flow, retry, projection_map(), frontend_,
                                     optimizer_, stamp, &work, abrupt_changes, &pose);
          });
          if (added && retry.observations.size() >= 18 &&
              agrees(retry.pose, .10, .04)) {
            frame = std::move(retry);
            cohort = CaptureTrackingCohort(frame);
            diagnostics.pose = pose;
            output.local_map_observations = added;
            recovered = true;
          }
        }
        if (!recovered) {
          measure(Stage::kPose, [&] { callbacks.vislam->RefineTracking(frame, *snapshot); });
          if (!agrees(frame.pose, .05, .025) && bridge()) return output;
        }
      }
    }
  }
  // This optional pass tries to improve an already tracked pose. Retain
  // full search on tracking failure, a bridge or an unusable prediction.
  const bool supported_pose = config_.async_history && callbacks.vislam &&
      !bridge_reference_ && frame.status != "relocalized" &&
      frame.observations.size() >= 15 && callbacks.vislam->CanBridge();
  const bool stable_stereo = supported_pose &&
      frame.observations.size() < kWeakTrackingObservations && verified_stereo();
  work.stereo_pose_supported = stable_stereo;
  if (id > 0 && temporal_matches.empty() && frame.observations.size() < 50 &&
      !stable_stereo && !(config_.async_history && frame.status == "relocalized") &&
      !expired()) {
    StereoFrame recovered = frame;
    bool stronger = measure(Stage::kRelocalization, [&] {
          return relocalizer_.Recover(images.left, recovered, *snapshot,
                                      optimizer_, stamp,
                                      supported_pose ? std::min(3, budget.max_recovery_entries)
                                                     : budget.max_recovery_entries,
                                      config_.async_history ? parallel_ : nullptr, images.left_mask);
        }) && recovered.observations.size() > frame.observations.size();
    if (stronger && callbacks.canonicalize_recovery)
      callbacks.canonicalize_recovery(recovered);
    if (stronger && !mono) {
      measure(Stage::kStereo, [&] {
        frontend_.MatchStereo(stereo_flow, recovered.observations);
      });
      if (temporal_cycle)
        measure(Stage::kTemporalCycle, [&] {
          temporal_cycle->FilterRecovered(recovered.observations);
        });
      stamp(recovered);
      PoseDiagnostics recovered_pose;
      stronger = measure(Stage::kPose, [&] {
        return optimizer_.TrackWithSnapshot(recovered, *snapshot, &recovered_pose);
      }) && recovered.observations.size() > frame.observations.size();
      if (stronger) diagnostics.pose = recovered_pose;
    }
    if (stronger) {
      frame = std::move(recovered);
      cohort = CaptureTrackingCohort(frame);
    }
  }
  if (!appearance_suspects.empty()) {
    std::unordered_set<int> retained;
    for (const auto& observation : frame.observations)
      retained.insert(snapshot->CanonicalPoint(observation.point));
    for (const auto& [id, pixel] : appearance_suspects) {
      const int point = snapshot->CanonicalPoint(id);
      if (retained.count(point)) {
        ++work.orb_geometry_retained;
        continue;
      }
      if (!drifted_points.insert(point).second) continue;
      ++appearance.rejected;
      drifted.push_back(pixel);
      temporal_appearance_.Forget(id);
      map_patches_.erase(id);
      if (point != id) map_patches_.erase(point);
    }
  }
  if (id > 0 && config_.anchor_tracking && !mono && !expired()) {
    const auto original = frame;
    const auto original_diagnostics = diagnostics.pose;
    const auto original_cohort = cohort;
    measure(Stage::kAnchor, [&] {
      anchors_.Refine(images.left, frame, *snapshot, &work.skipped_hosts);
    });
    measure(Stage::kStereo, [&] {
      const auto* verified = callbacks.vislam && config_.async_history && !raw
                                 ? &original.observations : nullptr;
      frontend_.MatchStereo(stereo_flow, frame.observations, true, verified);
    });
    if (temporal_cycle) {
      measure(Stage::kTemporalCycle,
              [&] { temporal_cycle->Filter(frame.observations); });
      retain_left(original.observations);
    }
    stamp(frame);
    if (!measure(Stage::kPose, [&] {
          cohort = CaptureTrackingCohort(frame);
          return optimizer_.TrackWithSnapshot(frame, *snapshot, &diagnostics.pose,
                                              *config_.realtime_priority);
        })) {
      frame = original;
      diagnostics.pose = original_diagnostics;
      cohort = original_cohort;
    }
  }
  const bool weak_stereo = (raw || callbacks.vislam) && !stable_stereo &&
                           frame.observations.size() < 40;
  if ((config_.local_map_tracking || weak_stereo) && !mono && id > 0 &&
      output.local_map_observations == 0 && !expired())
    output.local_map_observations += measure(Stage::kLocalMap, [&] {
      return local_map_.Refine(stereo_flow, frame, projection_map(), frontend_, optimizer_,
                               stamp, &work, drifted_points, nullptr, supported_pose ? 6 : 0);
    });
  // Revisit BA keyframes across a gap. Re-use the calibrated, bidirectional
  // patch matcher with the corrected current pose, before the inertial fit.
  if (mono && callbacks.vislam && id > 0 && temporal_matches.empty() &&
      output.local_map_observations == 0 &&
      !expired() && (bridge_reference_ ||
                     (frame.observations.size() < 60 && callbacks.vislam->CanBridge())))
    output.local_map_observations = measure(Stage::kLocalMap, [&] {
      return local_map_.Refine(stereo_flow, frame, projection_map(), frontend_, optimizer_,
                               stamp, &work, drifted_points,
                               bridge_reference_ ? &diagnostics.pose : nullptr,
                               supported_pose ? 6 : 0);
    });
  if (search_mature && temporal_matches.empty() && frame.status != "relocalized" &&
      frame.observations.size() >= 15 && !expired()) {
    measure(Stage::kLocalMap, [&] {
      temporal_points.insert(drifted_points.begin(), drifted_points.end());
      const size_t kept = frame.observations.size();
      std::vector<int> archived;
      if (!local_map_.MatchMature(images, frame, *snapshot,
                                  callbacks.vislam->Scale(), temporal_points,
                                  work, &archived))
        return;
      stamp(frame);
      // Apply the same calibrated gate as the independent fit. Additions
      // contribute to VI and mapping, never to the pose cohort denominator.
      auto& obs = frame.observations;
      obs.erase(std::remove_if(obs.begin() + kept, obs.end(), [&](const auto& o) {
        return !factory_->Inlier(frame.pose, o, {snapshot->Point(o.point)}, 2.5);
      }), obs.end());
      for (size_t i = kept; i < obs.size(); ++i) {
        mature_groups.push_back(obs[i].binding->group);
        if (std::find(archived.begin(), archived.end(), obs[i].point) !=
            archived.end())
          archive_groups.push_back(obs[i].binding->group);
      }
      work.added_observations += obs.size() - kept;
      output.local_map_observations += static_cast<int>(obs.size() - kept);
    });
  }
  if (callbacks.vislam && id > 0 && temporal_matches.empty() &&
      callbacks.vislam->RecoverTranslation(frame, *snapshot))
    diagnostics.pose.refined_inliers = static_cast<int>(frame.observations.size());
  if (callbacks.vislam && id > 0 && temporal_matches.empty())
    measure(Stage::kPose, [&] { callbacks.vislam->RefineTracking(frame, *snapshot); });
  const bool track_candidates = mono || config_.cross_keyframe_landmarks.value_or(false);
  if (id > 0 && (track_candidates || config_.temporal_orb_check))
    measure(Stage::kCandidateTracking, [&] {
      const int target = EffectiveFeatureTarget(config_);
      const bool mono_vi = mono && callbacks.vislam && config_.realtime_priority.value_or(false);
      const int stereo_capacity = raw && *config_.rolling_shutter &&
          frame.observations.size() < kWeakTrackingObservations ? 128 : 64;
      const int capacity = mono_vi ? std::min(target, budget.max_observations)
                                   : (mono ? std::max(target, 400) : std::min(target, stereo_capacity));
      // Only mapped tracks have depth for the IMU projection and a BA
      // consistency check across missing images. Mark all untriangulated
      // tracks lost so recovery starts fresh candidates with new track IDs.
      if (bridge_reference_ && pending) {
        const size_t count = frontend_.monoCandidates().size();
        pending->forward.resize(count);
        pending->valid.assign(count, 0);
      }
      work.candidates_before = frontend_.monoCandidates().size();
      if (mono_vi && raw && *config_.rolling_shutter && config_.async_history &&
          !bridge_reference_ && frame.status != "relocalized" &&
          frame.observations.size() < kWeakTrackingObservations &&
          pending && !pending->valid.empty() && left_pyramids_.Matches(images.left) &&
          callbacks.vislam->GravityFromMap() && !expired()) {
        const auto* last = snapshot->FindFrame(snapshot->token().reference_frame);
        work.candidates_recovered = RetryCandidateFlow(
            factory_->geometry()->workingModel()->rig(), left_pyramids_,
            Compose(frame.pose, Inverse(last->pose)), callbacks.vislam->Scale(),
            images.left_mask, frame.observations, frontend_.monoCandidates(), *pending);
      }
      if (candidate_motion && pending && !pending->valid.empty() &&
          pending->valid.size() == frontend_.monoCandidates().size() &&
          pending->valid.size() == pending->forward.size()) {
        const auto& rig = factory_->geometry()->workingModel()->rig();
        for (size_t i = 0; i < pending->valid.size(); ++i) {
          if (!pending->valid[i]) continue;
          const auto a = frontend_.monoCandidates()[i].pixel;
          const auto b = pending->forward[i];
          Vector3 from, to;
          if (rig.UnprojectLeft({a.x, a.y}, from) &&
              rig.UnprojectLeft({b.x, b.y}, to) &&
              !ViCandidateConsistent(*candidate_motion, from.normalized(), to.normalized())) {
            pending->valid[i] = 0;
            ++work.candidate_motion_rejected;
          }
        }
      }
      frontend_.TrackMonoCandidates(previous, images, frame.observations,
                                    config_.temporal_orb_check ? &appearance : nullptr,
                                    &drifted, config_.temporal_orb_max_hamming, pending);
      work.candidates_carried = frontend_.monoCandidates().size();
      work.orb_corners_redetected = frontend_.RedetectDriftedCorners(
          images.left, frame.observations, drifted, capacity,
          images.left_mask);
      // Continue tracking every candidate. On raw VI, amortize the second
      // full-image corner/CLAHE pass instead of rerunning it for a few slots.
      const bool fisheye_vi = callbacks.vislam && callbacks.vislam->RealtimeFisheye();
      // When lagging, keep measured tracks and leave new detection to
      // stereo seed preparation. It includes its own weak-frame CLAHE pass.
      const bool refill = !fisheye_vi ||
          (!callbacks.vislam->Behind() &&
           (frame.observations.size() < 40 ||
            frontend_.monoCandidates().size() < static_cast<size_t>(capacity / 2)));
      const bool replenish_mono = !mono_vi || frame.observations.size() < 50 ||
          frontend_.monoCandidates().size() < static_cast<size_t>(capacity * 2 / 3);
      // Current stereo seeds have their own detector. Avoid a second
      // left-image detection pass for just a few pending LK slots.
      const bool replenish_stereo = !stable_stereo ||
          frontend_.monoCandidates().size() < static_cast<size_t>(capacity / 3);
      if (track_candidates && refill && replenish_mono && replenish_stereo &&
          (mono || frame.observations.size() < kWeakTrackingObservations)) {
        std::optional<TemporalCorners> prepared;
        if (corners.valid()) prepared.emplace(corners.get());
        // Before VI alignment preserve the original seed tracks and
        // parallax distribution. A weak-frame refill only proposes pixels.
        const bool spread = ground_tracks || (mono_vi && raw && *config_.rolling_shutter &&
                             callbacks.vislam->GravityFromMap().has_value()) ||
                            (config_.vehicle_motion && candidate_motion.has_value());
        frontend_.RefillTemporalCandidates(
            images.left, frame.observations, capacity,
            prepared ? &*prepared : nullptr, images.left_mask, spread,
            // The quota prevents ground texture from displacing all
            // distant features. Keep the original KITTI candidate budget.
            ground_tracks || (config_.track_outliers && spread && !config_.vehicle_motion));
      }
      work.candidates_after = frontend_.monoCandidates().size();
    });
  stamp(frame);
  if (*config_.track_ray_check && !expired() && !frame.observations.empty()) {
    const auto* ray_gyro = config_.track_ray_use_imu ? gyro_.get() : nullptr;
    const auto stats = track_ray_filter_.Filter(
        frame, *snapshot, *factory_->geometry()->workingModel(), ray_gyro);
    work.track_ray_checked = stats.observations_checked;
    work.track_ray_rejected = stats.observations_rejected;
    work.track_ray_right_cleared = stats.right_rays_cleared;
    work.track_ray_bypassed = stats.frames_bypassed;
    // Keep the original pose cohort for the retention/quality statistics.
    diagnostics.pose.refined_inliers = static_cast<int>(frame.observations.size());
  }
  if (callbacks.capture_candidates) diagnostics.accepted = frame.observations;

  // DescribeTracking copies the final frame before assignment replaces storage.
  auto result = describe(id > 0);
  if (search_mature && (!anchor_groups.empty() || !mature_groups.empty()))
    callbacks.vislam->RecordMapMatches(std::move(anchor_groups), std::move(mature_groups));
  if (id == 0) result.state = TrackingState::kInitializing;
  diagnostics.tracking_state = result.state;
  diagnostics.tracking_quality = result.quality;
  diagnostics.relocalized = result.relocalized;
  diagnostics.tracking_reason = result.reason;
  output.tracking = std::move(result);
  if (temporal_cycle) output.cycle_statistics = temporal_cycle->statistics();
  bridge_reference_.reset();
  return output;
}
SnapshotRequirements FrameTracker::Requirements(
    const TrackingBudget& budget) const {
  auto requirements = anchors_.Requirements(budget.max_frames);
  requirements.cache_hosts = true;
  auto recovery = relocalizer_.Requirements(budget.max_recovery_entries,
                                            budget.max_observations,
                                            budget.max_points);
  requirements.host_frames.insert(requirements.host_frames.end(),
                                  recovery.host_frames.begin(),
                                  recovery.host_frames.end());
  requirements.point_ids = std::move(recovery.point_ids);
  if (bridge_reference_)
    for (const auto& obs : bridge_reference_->observations)
      requirements.point_ids.push_back(obs.point);
  // VISLAM's emergency recovery can use the recent keyframes already
  // selected by the snapshot. Requesting another full window of hosts
  // competes with anchors and relocalization and marks healthy frames weak.
  const bool recovery_only = config_.online_vislam &&
                             !config_.local_map_tracking &&
                             config_.image_mode != StereoImageMode::kRawModel;
  auto local = local_map_.Requirements(recovery_only ? 0 : budget.max_frames);
  // Keep the full history path for raw cameras and stereo projection
  // recovery. Rectified tracking and ORB recovery only use the reference
  // measurements, host poses, landmark positions and observation counts.
  requirements.copy_history_observations = bridge_reference_.has_value() ||
      config_.image_mode == StereoImageMode::kRawModel ||
      (!config_.monocular &&
       (config_.local_map_tracking || config_.online_vislam));
  requirements.host_frames.insert(requirements.host_frames.end(),
                                  local.host_frames.begin(),
                                  local.host_frames.end());
  for (const auto& view : temporal_views_) requirements.host_frames.push_back(view.id);
  std::unordered_set<int> hosts;
  auto& ids = requirements.host_frames;
  ids.erase(std::remove_if(ids.begin(), ids.end(),
                           [&](int id) { return !hosts.insert(id).second; }),
            ids.end());
  return requirements;
}
void FrameTracker::RememberTrackingCaches(const StereoImages& images,
                                          const StereoFrame& frame,
                                          FrontendTelemetry& telemetry) {
  if (frame.status == "imu_bridge" || frame.status == "imu_supported") return;
  telemetry.Measure(FrontendStage::kPatchCache,
                    [&] { RememberMapPatches(images.left, frame); });
  if (config_.anchor_tracking && !config_.monocular)
    telemetry.Measure(FrontendStage::kPatchCache,
                      [&] { anchors_.Remember(images.left, frame); });
  if (config_.local_map_tracking || config_.online_vislam ||
      (config_.image_mode == StereoImageMode::kRawModel && !config_.monocular))
    telemetry.Measure(FrontendStage::kLocalMap, [&] {
      local_map_.Remember(images.left, frame,
                          config_.MonoMapMatching() && config_.vi_revisits,
                          config_.SpatialKeyframes());
    });
}
void FrameTracker::RememberRelocalizer(const StereoImages& images,
                                       const StereoFrame& frame,
                                       FrontendTelemetry& telemetry) {
  if (frame.keyframe)
    telemetry.Measure(FrontendStage::kRelocalizerIndex,
                      [&] { relocalizer_.Remember(images.left, frame); });
}
void FrameTracker::RememberMapPatches(const cv::Mat& image,
                                      const StereoFrame& frame) {
  constexpr int kRadius = 5;
  const cv::Size patch_size(2 * kRadius + 1, 2 * kRadius + 1);
  cv::Mat patch8;
  for (const auto& observation : frame.observations) {
    if (observation.point < 0) continue;
    if (!std::isfinite(observation.pixel.x) ||
        !std::isfinite(observation.pixel.y) ||
        observation.pixel.x < kRadius + 2 || observation.pixel.y < kRadius + 2 ||
        observation.pixel.x >= image.cols - kRadius - 2 ||
        observation.pixel.y >= image.rows - kRadius - 2)
      continue;
    cv::getRectSubPix(image, patch_size, observation.pixel, patch8);
    auto& cached = map_patches_[observation.point];
    cached.pixel = observation.pixel;
    cached.last_seen = frame.id;
    patch8.convertTo(cached.patch, CV_32F);
  }
  constexpr size_t limit = 4000;
  if (map_patches_.size() <= limit) return;
  if (UseViMotionChecks(config_)) {
    // The iteration order of an unordered map says nothing about age.
    // Keep recent BA patches across occlusion. Retire a batch to amortize
    // the scan. The point id resolves ties deterministically.
    std::vector<std::pair<int, int>> ages;
    ages.reserve(map_patches_.size());
    for (const auto& [id, entry] : map_patches_)
      ages.emplace_back(entry.last_seen, id);
    const size_t retire = ages.size() - 7 * limit / 8;
    std::nth_element(ages.begin(), ages.begin() + retire, ages.end());
    for (size_t i = 0; i < retire; ++i) map_patches_.erase(ages[i].second);
  } else {
    while (map_patches_.size() > limit) map_patches_.erase(map_patches_.begin());
  }
}

void FrameTracker::RecoverMapObservations(StereoFrame& frame,
                                          const LocalMapSnapshot& snapshot,
                                          const cv::Mat& image,
                                          int history_added, double meters_per_unit,
                                          const cv::Mat& mask,
                                          bool independent_motion,
                                          TrackingWorkStatistics* work) const {
  if (map_patches_.empty()) return;
  if (!mask.empty() && (mask.type() != CV_8UC1 || mask.size() != image.size()))
    throw std::invalid_argument("Invalid patch recovery mask");
  // A cached patch can predate a landmark merge. Resolve both the
  // temporal cohort and the proposed measurement in this snapshot.
  const bool resolve_aliases = history_added || config_.MonoMapMatching();
  std::unordered_set<int> present;
  for (const auto& observation : frame.observations) {
    const auto* p = resolve_aliases ? snapshot.FindPoint(observation.point) : nullptr;
    present.insert(p ? p->canonical_id : observation.point);
  }
  constexpr int kRadius = 5;
  const int patch_w = 2 * kRadius + 1, patch_h = 2 * kRadius + 1;
  const int search = 8;
  const auto& budget = config_.tracking_budget;
  const auto& context = *factory_->geometry()->workingModel();
  const auto& model = context.rig().left();
  const bool raw = factory_->kind() == StereoFactorKind::kModelPixel;
  struct Search {
    int point;
    cv::Rect roi;
    const cv::Mat* patch;
    std::optional<cv::Point2f> match;
  };
  constexpr size_t kBatchSize = 96;
  std::vector<Search> jobs;
  jobs.reserve(kBatchSize);
  int added = 0, tested = 0;
  const auto can_add = [&] {
    return history_added + added < budget.max_local_additions &&
           frame.observations.size() < static_cast<size_t>(budget.max_observations);
  };
  const auto correlate = [&](size_t begin, size_t end) {
    cv::Mat search_image, result;
    for (size_t i = begin; i < end; ++i) {
      auto& job = jobs[i];
      image(job.roi).convertTo(search_image, CV_32F);
      cv::matchTemplate(search_image, *job.patch, result, cv::TM_CCOEFF_NORMED);
      double maximum;
      cv::Point peak;
      cv::minMaxLoc(result, nullptr, &maximum, nullptr, &peak);
      if (maximum < .60) continue;
      job.match.emplace(static_cast<float>(job.roi.x + peak.x + patch_w / 2),
                        static_cast<float>(job.roi.y + peak.y + patch_h / 2));
    }
  };
  auto next = map_patches_.begin();
  while (can_add() && next != map_patches_.end() &&
         tested < budget.max_local_candidates) {
    jobs.clear();
    while (next != map_patches_.end() && jobs.size() < kBatchSize &&
           tested < budget.max_local_candidates) {
      const auto& [point, entry] = *next++;
      const auto* selected = snapshot.FindPoint(point);
      if (!selected) continue;
      const int id = resolve_aliases ? selected->canonical_id : point;
      if (present.count(id)) continue;
      ++tested;
      const auto& world = selected->position;
      if (!world.allFinite()) continue;
      const Vector3 local = frame.pose.Transform(world);
      const double range = meters_per_unit * (raw ? local.norm() : local.z());
      Eigen::Vector2d projected;
      if (!(range >= context.minLandmarkRange() && range <= 60) ||
          !model.project(local, projected) ||
          projected.x() < 0 || projected.y() < 0 ||
          projected.x() >= image.cols || projected.y() >= image.rows)
        continue;
      const int left = cvRound(projected.x()) - search - patch_w / 2;
      const int top = cvRound(projected.y()) - search - patch_h / 2;
      if (left < 0 || top < 0 || left + patch_w + 2 * search > image.cols ||
          top + patch_h + 2 * search > image.rows)
        continue;
      jobs.push_back({id, {left, top, patch_w + 2 * search, patch_h + 2 * search},
                      &entry.patch, std::nullopt});
    }
    if (work) work->map_patch_attempts += jobs.size();
    if (parallel_ && jobs.size() >= 16)
      parallel_->Run(jobs.size(), correlate);
    else
      correlate(0, jobs.size());

    // Correlation is independent. Apply the original prefix in traversal
    // order so duplicates and the addition budget resolve identically.
    for (const auto& job : jobs) {
      if (!can_add()) break;
      if (!job.match || present.count(job.point)) continue;
      const auto pixel = *job.match;
      // Check the strongest match in the original search area. Cropping
      // first could promote an unrelated secondary peak. Resolve the
      // budget and diagnostic count serially after parallel correlation.
      if (independent_motion) {
        const cv::Point2f predicted(job.roi.x + search + patch_w / 2,
                                    job.roi.y + search + patch_h / 2);
        if (cv::norm(pixel - predicted) > 4.) {
          if (work) ++work->map_patch_motion_rejected;
          continue;
        }
      }
      // Check the measured centre. The projected centre can lie on the
      // opposite side of a moving mask boundary after row correction.
      if (!mask.empty() && !mask.at<uchar>(cvRound(pixel.y), cvRound(pixel.x)))
        continue;
      const bool duplicate = std::any_of(
          frame.observations.begin(), frame.observations.end(),
          [&](const auto& observation) {
            return std::abs(observation.pixel.x - pixel.x) < 3 &&
                   std::abs(observation.pixel.y - pixel.y) < 3;
          });
      if (duplicate) continue;
      frame.observations.push_back({job.point, pixel, -1, -1});
      present.insert(job.point);
      ++added;
    }
  }
  if (work) work->map_patch_matches += added;
}

int FrameTracker::RefineReplayMap(const StereoImages& images,
                                  StereoFrame& frame,
                                  const std::vector<StereoFrame>& history,
                                  const std::vector<Landmark>& points) {
  const int added = local_map_.Refine(images, frame, history, points);
  local_map_.Remember(images.left, frame);
  return added;
}
}  // namespace keyframe
