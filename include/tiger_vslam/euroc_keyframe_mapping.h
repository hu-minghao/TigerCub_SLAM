#ifndef TIGER_VSLAM_EUROC_KEYFRAME_MAPPING_H_
#define TIGER_VSLAM_EUROC_KEYFRAME_MAPPING_H_
#include "tiger_vslam/frame_tracker.h"
#include "tiger_vslam/keyframe_event_stream.h"
#include "tiger_vslam/keyframe_policy.h"
#include "tiger_vslam/local_mapping_types.h"
#include "tiger_vslam/runtime_data.h"
#include "tiger_vslam/stereo_support.h"
namespace keyframe {
class LocalMapSnapshot;
struct StereoKeyframeSeedRequest {
  int target;
  bool require_near_supply;
  int candidate_target = 0;
};
struct FrameCommitDecision {
  std::optional<KeyframeProposal> keyframe;
  std::optional<StereoKeyframeSeedRequest> stereo_seed_request;
  StereoFrame ordinary;
  LocalMapToken source;
  KeyframeDemand demand;
  int gap = 0;
  size_t pre_add_count = 0;
  bool fallback_eligible = false;
};
FrameCommitDecision PrepareFrameCommit(
    const LocalMapSnapshot& snapshot,
    const std::optional<StereoFrame>& last_keyframe,
    const BackendResources& resources, const KeyframePolicy& policy,
    const StereoFrontend& frontend, const StereoImages& images,
    const TrackingResult& tracked, const StereoConfig& config,
    std::optional<std::chrono::steady_clock::time_point> deadline);
bool PrepareStereoKeyframeSeeds(KeyframeProposal& proposal,
                                const StereoKeyframeSeedRequest& request,
                                const KeyframePolicy& policy,
                                const StereoFrontend& frontend,
                                StereoLkPyramids& stereo_flow,
                                FrontendTelemetry& telemetry);
TrackingResult CommitTrackedFrame(
    LocalMappingBackend& backend, KeyframeEventStream& events,
    const KeyframePolicy& policy, StereoFrontend& frontend,
    const StereoImages& images, const TrackingResult& tracked,
    const StereoConfig& config, const PipelineHooks& hooks,
    FrontendTelemetry& telemetry, StereoSupportLog* support,
    const StereoFactorFactory& factory,
    std::optional<std::chrono::steady_clock::time_point> deadline = {},
    bool allow_ancestor_source = false);
}  // namespace keyframe
#endif
