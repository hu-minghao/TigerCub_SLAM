#include "tiger_vslam/euroc_keyframe_mapping.h"

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "tiger_vslam/stereo_pipeline_config.h"

namespace keyframe {
namespace {
// At startup there is no temporal support. A weak stereo pair may yield
// only a few valid depths even when many left corners are available.
// Search more candidates without increasing the accepted feature budget.
int CandidateTarget(const StereoConfig& config, bool initial, int target) {
  if (initial && config.online_vislam &&
      config.image_mode == StereoImageMode::kRectified)
    return std::min(config.tracking_budget.max_observations, std::max(400, target));
  return target;
}
}  // namespace

FrameCommitDecision PrepareFrameCommit(
    const LocalMapSnapshot& snapshot,
    const std::optional<StereoFrame>& last_keyframe,
    const BackendResources& resources, const KeyframePolicy& policy,
    const StereoFrontend& frontend, const StereoImages& images,
    const TrackingResult& tracked, const StereoConfig& config,
    std::optional<std::chrono::steady_clock::time_point> deadline) {
  FrameCommitDecision decision;
  decision.source = tracked.source_token.value_or(snapshot.token());
  const StereoFrame* last = last_keyframe ? &*last_keyframe : nullptr;
  decision.gap = last ? tracked.frame.id - last->id : 0;
  decision.pre_add_count = tracked.frame.observations.size();
  if (config.online_vislam && (tracked.frame.status == "imu_bridge" ||
                               tracked.frame.status == "imu_supported")) {
    // Keep the image timestamp and predicted pose, without seeding the map
    // from missing or sparse evidence.
    decision.ordinary = tracked.frame;
    return decision;
  }
  decision.demand =
      policy.Evaluate(tracked, last, config.keyframe_gap, {}, false, resources);
  const int feature_target = std::min(EffectiveFeatureTarget(config),
                                      config.tracking_budget.max_observations);
  const bool probe =
      !(config.tracking_budget.soft_time_ms > 0 && deadline &&
        std::chrono::steady_clock::now() >= *deadline) &&
      policy.NeedsNearProbe(tracked, last, decision.demand, feature_target);
  if (!config.monocular && (decision.demand.requested || probe)) {
    // Seed the relocalizer more densely once, then use the realtime target for
    // subsequent frames. A large jump can occur before the second keyframe.
    const int seed_target =
        !last && !config.features && config.realtime_priority.value_or(false) &&
                config.image_mode == StereoImageMode::kRectified
            ? std::min(config.tracking_budget.max_observations,
                       std::max(400, feature_target))
            : feature_target;
    decision.stereo_seed_request = StereoKeyframeSeedRequest{
        seed_target, probe, CandidateTarget(config, !last, seed_target)};
  }
  decision.fallback_eligible = last && tracked.frame.id > 0 &&
                               tracked.pose_valid &&
                               tracked.state != TrackingState::kInitializing &&
                               tracked.frame.observations.size() >= 15;
  if (decision.demand.requested || probe) {
    KeyframeProposal proposal{
        tracked.frame,
        {},
        decision.source,
        decision.demand,
        {images.left_exposure_seconds, images.right_exposure_seconds}, {}};
    if (config.monocular || config.cross_keyframe_landmarks.value_or(false))
      proposal.candidates = frontend.monoCandidates();
    if (config.monocular) proposal.temporal_matches = tracked.temporal_matches;
    decision.keyframe = std::move(proposal);
  }
  // A requested promotion can still fail after stereo seed validation.
  if (!decision.demand.requested || decision.fallback_eligible)
    decision.ordinary = tracked.frame;
  return decision;
}

bool PrepareStereoKeyframeSeeds(KeyframeProposal& proposal,
                                const StereoKeyframeSeedRequest& request,
                                const KeyframePolicy& policy,
                                const StereoFrontend& frontend,
                                StereoLkPyramids& stereo_flow,
                                FrontendTelemetry& telemetry) {
  proposal.seeds = telemetry.Measure(FrontendStage::kKeyframeMapping, [&] {
    auto seeds = frontend.PrepareSeeds(stereo_flow, proposal.frame,
                                       std::max(request.target, request.candidate_target));
    if (seeds.size() > static_cast<size_t>(request.target))
      seeds.resize(request.target);
    return seeds;
  });
  if (request.require_near_supply)
    policy.AddNearSupply(proposal.demand, proposal.seeds);
  return proposal.demand.requested;
}
TrackingResult CommitTrackedFrame(
    LocalMappingBackend& backend, KeyframeEventStream& events,
    const KeyframePolicy& policy, StereoFrontend& frontend,
    const StereoImages& images, const TrackingResult& tracked,
    const StereoConfig& config, const PipelineHooks& hooks,
    FrontendTelemetry& telemetry, StereoSupportLog* support,
    const StereoFactorFactory& factory,
    std::optional<std::chrono::steady_clock::time_point> deadline,
    bool allow_ancestor_source) {
  const auto map = backend.Read();
  const auto source = tracked.source_token.value_or(backend.CurrentToken());
  const auto describe = [&](const StereoFrame& frame,
                            const LocalMapSnapshot& snapshot, bool success,
                            bool initializing, const std::string& reason) {
    auto result = DescribeTrackingWithPointLookup(
        frame, CaptureTrackingCohort(frame),
        [&](int point) { return snapshot.Point(point); }, factory, success,
        initializing, reason);
    result.source_token = snapshot.token();
    result.map_version = snapshot.token().revision;
    result.geometry_generation = snapshot.token().geometry_generation;
    result.reference_timestamp = snapshot.token().reference_timestamp;
    result.work = tracked.work;
    if (config.tracking_budget.soft_time_ms > 0 && deadline &&
        std::chrono::steady_clock::now() >= *deadline)
      result.work.soft_time_exceeded = true;
    result.work.truncated |= snapshot.statistics().truncated;
    result.work.observations_dropped +=
        snapshot.statistics().observations_dropped;
    result.work.snapshot_frames = snapshot.statistics().frames_retained;
    result.work.quality_ranked_frames +=
        snapshot.statistics().quality_ranked_frames;
    result.work.snapshot_points = snapshot.statistics().points_retained;
    result.work.snapshot_observations =
        snapshot.statistics().observations_retained;
    return result;
  };
  const StereoFrame* last =
      map.keyframes.empty() ? nullptr : &map.frames[map.keyframes.back()];
  const int gap = last ? tracked.frame.id - last->id : 0;
  const size_t pre_add_count = tracked.frame.observations.size();
  auto demand = policy.Evaluate(tracked, last, config.keyframe_gap, {}, false,
                                backend.Resources());
  const int feature_target = std::min(EffectiveFeatureTarget(config),
                                      config.tracking_budget.max_observations);
  std::vector<StereoSeed> seeds;
  try {
    const bool probe =
        !(config.tracking_budget.soft_time_ms > 0 && deadline &&
          std::chrono::steady_clock::now() >= *deadline) &&
        policy.NeedsNearProbe(tracked, last, demand, feature_target);
    if (demand.requested || probe) {
      seeds = telemetry.Measure(FrontendStage::kKeyframeMapping, [&] {
        if (config.monocular) return std::vector<StereoSeed>{};
        auto seeds = frontend.PrepareSeeds(
            images, tracked.frame, CandidateTarget(config, !last, feature_target));
        if (seeds.size() > static_cast<size_t>(feature_target))
          seeds.resize(feature_target);
        return seeds;
      });
      if (probe) policy.AddNearSupply(demand, seeds);
    }
    if (demand.requested) {
      KeyframeProposal proposal{
          tracked.frame,
          std::move(seeds),
          source,
          demand,
          {images.left_exposure_seconds, images.right_exposure_seconds}, {}};
      if (config.monocular || config.cross_keyframe_landmarks.value_or(false))
        proposal.candidates = frontend.monoCandidates();
      const auto admission =
          backend.Admit(std::move(proposal), allow_ancestor_source);
      events.Flush();
      if (admission.stage != KeyframeStage::kAccepted)
        throw std::runtime_error("Synchronous keyframe admission failed: " +
                                 admission.reason);
      // Explicit cancellation boundary after acceptance, before formal
      // allocation.
      if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
      telemetry.Measure(FrontendStage::kKeyframeMapping, [&] {
        try {
          backend.Process(*admission.ticket);
        } catch (const InsufficientKeyframeSupport&) {
          if (!last || tracked.frame.id <= 0 || !tracked.pose_valid ||
              tracked.state == TrackingState::kInitializing ||
              tracked.frame.observations.size() < 15)
            throw;
          backend.CommitOrdinary(tracked.frame, source, allow_ancestor_source);
        }
      });
    } else {
      backend.CommitOrdinary(tracked.frame, source, allow_ancestor_source);
    }
  } catch (const std::exception& e) {
    events.CancelPending(e.what());
    if (tracked.frame.id == 0 && hooks.tracking) {
      auto failed = DescribeTrackingWithPointLookup(
          tracked.frame, {},
          [](int) {
            throw std::out_of_range("uncommitted initialization point");
            return Vector3::Zero().eval();
          },
          factory, false, true, "Stereo initialization failed");
      failed.source_token = source;
      failed.map_version = source.revision;
      failed.geometry_generation = source.geometry_generation;
      failed.reference_timestamp = source.reference_timestamp;
      failed.work = tracked.work;
      hooks.tracking(failed);
    }
    throw;
  } catch (...) {
    events.CancelPending("Keyframe mapping failed");
    throw;
  }
  events.Flush();
  const auto committed_map = backend.Read();
  const auto& committed = committed_map.frames.back();
  TrackingResult result = tracked;
  if (committed.id == 0) {
    const auto snapshot = backend.CaptureSnapshot({}, config.tracking_budget);
    result =
        describe(*snapshot->FindFrame(committed.id), *snapshot, true, true, {});
    if (hooks.tracking) hooks.tracking(result);
  }
  const auto has = [&](KeyframeReason reason) {
    return (demand.reasons & static_cast<uint32_t>(reason)) != 0;
  };
  if (support)
    support->Record(committed, committed_map.points, pre_add_count, gap,
                    has(KeyframeReason::kFrameGap),
                    has(KeyframeReason::kLowSupport),
                    has(KeyframeReason::kNearSupply));
  return result;
}
}  // namespace keyframe
