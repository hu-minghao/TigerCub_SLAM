#include "tiger_vslam/frame_tracker.h"
#include "tiger_vslam/raw_stereo_frontend.h"

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <unordered_set>

#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/online_vislam.h"
#include "tiger_vslam/stereo_pipeline_config.h"

namespace keyframe {
FrameTracker::FrameTracker(
    Camera camera, const StereoConfig& config,
    FeatureParallelExecutor* parallel,
    std::shared_ptr<const StereoModelContext> raw_context,
    std::shared_ptr<const StereoFactorFactory> factory)
    : config_(ValidateStereoPipelineConfig(config)),
      factory_(std::move(factory)),
      parallel_(parallel),
      frontend_(camera, config.photometric_stereo, parallel, raw_context),
      optimizer_(camera, factory_, config_.tracking_budget),
      anchors_(camera, parallel, raw_context),
      local_map_(camera, raw_context, factory_, config_.tracking_budget,
                 raw_context ? parallel : nullptr) {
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
  const auto& previous = input.previous;
  const bool raw = config_.image_mode == StereoImageMode::kRawModel;
  const bool mono = config_.monocular;
  if (id > 0 && !callbacks.prepare)
    throw std::invalid_argument("FrameTracker requires prepare callback");
  FrameTrackingOutput output;
  auto& frame = output.tracking.frame;
  auto& diagnostics = output.diagnostics;
  frame.id = id;
  frame.timestamp = input.timestamp;
  std::vector<ObservationGroupId> cohort;
  std::unique_ptr<StereoTemporalCycle> temporal_cycle;
  const auto measure = [&telemetry](Stage stage, auto&& callable) {
    return telemetry.Measure(stage, std::forward<decltype(callable)>(callable));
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
        *factory_, success, false, reason);
    result.map_version = snapshot->token().revision;
    result.geometry_generation = snapshot->token().geometry_generation;
    result.reference_timestamp = snapshot->token().reference_timestamp;
    result.source_token = snapshot->token();
    expired();
    work.orb_appearance_compared = appearance.compared;
    work.orb_appearance_rejected = appearance.rejected;
    work.orb_anchor_changes = appearance.changed;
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
    if (bounded < last.observations.size()) {
      work.observations_dropped += last.observations.size() - bounded;
      work.truncated = true;
    }
    if (config_.stereo_temporal_cycle && !mono)
      temporal_cycle = std::make_unique<StereoTemporalCycle>(
          previous.right, images.right, previous_observations, raw);
    frame.pose = last.pose;
    if (const auto* older = snapshot->FindFrame(last.id - 1))
      frame.pose = Compose(Compose(last.pose, Inverse(older->pose)), last.pose);
    const auto prediction = callbacks.vislam
        ? callbacks.vislam->Predict(last, frame.timestamp, frame.pose)
        : std::nullopt;
    if (prediction) frame.pose = *prediction;
    frame.observations = measure(Stage::kOpticalFlow, [&] {
      std::vector<cv::Point2f> predictions;
      if (raw || prediction) {
        const auto& rig = factory_->geometry()->workingModel()->rig();
        predictions.reserve(previous_observations.size());
        for (const auto& observation : previous_observations) {
          Eigen::Vector2d projected;
          const auto* point = snapshot->FindPoint(observation.point);
          if (point && rig.ProjectLeft(frame.pose.Transform(point->position), projected) &&
              (projected - Eigen::Vector2d(observation.pixel.x, observation.pixel.y)).norm() <
                  (prediction ? 120 : 25))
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
          1., predictions);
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
    const auto flow_observations = frame.observations.size();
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
    std::vector<Observation> before_right_check;
    // Keep visual recovery available even if VI withheld a suspect seed.
    // Left-only retry and local-map refinement verify their own geometry.
    const bool allow_visual_retry = raw || callbacks.vislam;
    if (allow_visual_retry && temporal_cycle)
      before_right_check = frame.observations;
    if (temporal_cycle)
      measure(Stage::kTemporalCycle,
              [&] { temporal_cycle->Filter(frame.observations); });
    const auto temporal_observations = frame.observations.size();
    if ((mono || temporal_observations < 40) && !expired())
      measure(Stage::kLocalMap, [&] {
        RecoverMapObservations(frame, *snapshot, images.left);
      });
    stamp(frame);
    if (callbacks.capture_candidates)
      diagnostics.candidates = frame.observations;
    if (!measure(Stage::kPose, [&] {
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
          return (prefer_flow && track_flow()) ||
                 optimizer_.TrackWithSnapshot(frame, *snapshot, &diagnostics.pose) ||
                 (can_retry_flow && !prefer_flow && track_flow());
        })) {
      bool recovered_with_left = false;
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
          recovered_with_left = measure(Stage::kPose, [&] {
            return optimizer_.TrackWithSnapshot(retry, *snapshot, &diagnostics.pose);
          });
          if (recovered_with_left) {
            frame = std::move(retry);
            cohort = retry_cohort;
          }
        }
      }
      if (!recovered_with_left && allow_visual_retry && !mono && !expired())
        output.local_map_observations = measure(Stage::kLocalMap, [&] {
          return local_map_.Refine(stereo_flow, frame, *snapshot, frontend_, optimizer_,
                                   stamp, &work, abrupt_changes, &diagnostics.pose);
        });
      if (recovered_with_left || output.local_map_observations > 0) {
        if (!recovered_with_left)
          cohort = CaptureTrackingCohort(frame);
        if (callbacks.capture_candidates) diagnostics.candidates = frame.observations;
      } else {
        if (!measure(Stage::kRelocalization, [&] {
              return relocalizer_.Recover(images.left, frame, *snapshot,
                                          optimizer_, stamp,
                                          budget.max_recovery_entries);
            })) {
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
          output.failure = FrameTrackingFailure::kRecoveryStereo;
          output.error = "Stereo recovery validation failed";
          output.tracking = describe(false, output.error);
          return output;
        }
      }
    }
  }
  if (id > 0 && frame.observations.size() < 50 && !expired()) {
    StereoFrame recovered = frame;
    bool stronger = measure(Stage::kRelocalization, [&] {
          return relocalizer_.Recover(images.left, recovered, *snapshot,
                                      optimizer_, stamp,
                                      budget.max_recovery_entries);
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
    measure(Stage::kStereo,
            [&] { frontend_.MatchStereo(stereo_flow, frame.observations); });
    if (temporal_cycle)
      measure(Stage::kTemporalCycle,
              [&] { temporal_cycle->Filter(frame.observations); });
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
  const bool weak_stereo = (raw || callbacks.vislam) && frame.observations.size() < 40;
  if ((config_.local_map_tracking || weak_stereo) && !mono && id > 0 &&
      output.local_map_observations == 0 && !expired())
    output.local_map_observations += measure(Stage::kLocalMap, [&] {
      return local_map_.Refine(stereo_flow, frame, *snapshot, frontend_, optimizer_,
                               stamp, &work, drifted_points);
    });
  if (callbacks.vislam && id > 0 &&
      callbacks.vislam->RecoverTranslation(frame, *snapshot))
    diagnostics.pose.refined_inliers = static_cast<int>(frame.observations.size());
  const bool track_candidates = mono || config_.cross_keyframe_landmarks.value_or(false);
  if (id > 0 && (track_candidates || config_.temporal_orb_check)) {
    const int target = EffectiveFeatureTarget(config_);
    const int capacity = mono ? std::max(target, 400) : std::min(target, 64);
    frontend_.TrackMonoCandidates(previous, images, frame.observations,
                                  config_.temporal_orb_check ? &appearance : nullptr,
                                  &drifted, config_.temporal_orb_max_hamming);
    work.orb_corners_redetected = frontend_.RedetectDriftedCorners(
        images.left, frame.observations, drifted, capacity);
    // Continue tracking every candidate. On raw VI, amortize the second
    // full-image corner/CLAHE pass instead of rerunning it for a few slots.
    const bool fisheye_vi = callbacks.vislam && callbacks.vislam->RealtimeFisheye();
    // When lagging, keep measured tracks and leave new detection to
    // stereo seed preparation. It includes its own weak-frame CLAHE pass.
    const bool refill = !fisheye_vi ||
        (!callbacks.vislam->Behind() &&
         (frame.observations.size() < 40 ||
          frontend_.monoCandidates().size() < static_cast<size_t>(capacity / 2)));
    if (track_candidates && refill &&
        (mono || frame.observations.size() < kWeakTrackingObservations))
      frontend_.RefillTemporalCandidates(images.left, frame.observations, capacity);
  }
  stamp(frame);
  if (callbacks.capture_candidates) diagnostics.accepted = frame.observations;

  // DescribeTracking copies the final frame before assignment replaces storage.
  auto result = describe(id > 0);
  if (id == 0) result.state = TrackingState::kInitializing;
  diagnostics.tracking_state = result.state;
  diagnostics.tracking_quality = result.quality;
  diagnostics.relocalized = result.relocalized;
  diagnostics.tracking_reason = result.reason;
  output.tracking = std::move(result);
  if (temporal_cycle) output.cycle_statistics = temporal_cycle->statistics();
  return output;
}
SnapshotRequirements FrameTracker::Requirements(
    const TrackingBudget& budget) const {
  auto requirements = anchors_.Requirements(budget.max_frames);
  auto recovery = relocalizer_.Requirements(budget.max_recovery_entries,
                                            budget.max_observations,
                                            budget.max_points);
  requirements.host_frames.insert(requirements.host_frames.end(),
                                  recovery.host_frames.begin(),
                                  recovery.host_frames.end());
  requirements.point_ids = std::move(recovery.point_ids);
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
  requirements.copy_history_observations =
      config_.image_mode == StereoImageMode::kRawModel ||
      (!config_.monocular &&
       (config_.local_map_tracking || config_.online_vislam));
  requirements.host_frames.insert(requirements.host_frames.end(),
                                  local.host_frames.begin(),
                                  local.host_frames.end());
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
  telemetry.Measure(FrontendStage::kPatchCache,
                    [&] { RememberMapPatches(images.left, frame); });
  if (config_.anchor_tracking && !config_.monocular)
    telemetry.Measure(FrontendStage::kPatchCache,
                      [&] { anchors_.Remember(images.left, frame); });
  if (config_.local_map_tracking || config_.online_vislam ||
      (config_.image_mode == StereoImageMode::kRawModel && !config_.monocular))
    telemetry.Measure(FrontendStage::kLocalMap,
                      [&] { local_map_.Remember(images.left, frame); });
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
    patch8.convertTo(cached.patch, CV_32F);
  }
  while (map_patches_.size() > 4000) map_patches_.erase(map_patches_.begin());
}

void FrameTracker::RecoverMapObservations(StereoFrame& frame,
                                      const LocalMapSnapshot& snapshot,
                                      const cv::Mat& image) const {
  if (map_patches_.empty()) return;
  std::unordered_set<int> present;
  for (const auto& observation : frame.observations)
    present.insert(observation.point);
  constexpr int kRadius = 5;
  const int patch_w = 2 * kRadius + 1, patch_h = 2 * kRadius + 1;
  const int search = 8;
  const auto& budget = config_.tracking_budget;
  const auto& model = factory_->geometry()->workingModel()->rig().left();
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
    return added < budget.max_local_additions &&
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
      if (present.count(point)) continue;
      const auto* selected = snapshot.FindPoint(point);
      if (!selected) continue;
      ++tested;
      const auto& world = selected->position;
      if (!world.allFinite()) continue;
      const Vector3 local = frame.pose.Transform(world);
      const double range = raw ? local.norm() : local.z();
      Eigen::Vector2d projected;
      if (!(range >= .3 && range <= 60) || !model.project(local, projected) ||
          projected.x() < 0 || projected.y() < 0 ||
          projected.x() >= image.cols || projected.y() >= image.rows)
        continue;
      const int left = cvRound(projected.x()) - search - patch_w / 2;
      const int top = cvRound(projected.y()) - search - patch_h / 2;
      if (left < 0 || top < 0 || left + patch_w + 2 * search > image.cols ||
          top + patch_h + 2 * search > image.rows)
        continue;
      jobs.push_back({point, {left, top, patch_w + 2 * search, patch_h + 2 * search},
                      &entry.patch, std::nullopt});
    }
    if (parallel_ && jobs.size() >= 16)
      parallel_->Run(jobs.size(), correlate);
    else
      correlate(0, jobs.size());

    // Correlation is independent. Apply the original prefix in traversal
    // order so duplicates and the addition budget resolve identically.
    for (const auto& job : jobs) {
      if (!can_add()) break;
      if (!job.match) continue;
      const auto pixel = *job.match;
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
