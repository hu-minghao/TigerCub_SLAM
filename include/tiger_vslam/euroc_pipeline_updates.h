#ifndef TIGER_VSLAM_EUROC_PIPELINE_UPDATES_H_
#define TIGER_VSLAM_EUROC_PIPELINE_UPDATES_H_
#include <iosfwd>

#include "tiger_vslam/async_loop_session.h"
#include "tiger_vslam/frame_tracker.h"
#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/online_odometry.h"
#include "tiger_vslam/runtime_data.h"
#include "tiger_vslam/stereo_joint.h"
namespace keyframe {
class CrossKeyframeTracker;
class LocalBaController;
class OnlineVislam;
struct EurocPipelineUpdates {
  const StereoConfig& config;
  const PipelineHooks& hooks;
  const StereoSequence& reader;
  FrameTracker& tracker;
  LocalMappingBackend& backend;
  FrontendTelemetry& telemetry;
  JointStereoOptimizer& joint_optimizer;
  LocalBaController* local_ba = nullptr;
  CrossKeyframeTracker* cross_keyframe = nullptr;
  std::ostream* landmark_maintenance = nullptr;
  const StereoFactorFactory* factory = nullptr;
  size_t* model_multiview_cursor = nullptr;
  OnlineVislam* vislam = nullptr;
};
void RefreshBackendLoad(LocalMappingBackend& backend,
                        LocalBaController* local_ba, const StereoConfig& config,
                        FrontendTelemetry& telemetry, int frame,
                        const char* sample);
void RefreshBackendLoad(const EurocPipelineUpdates& context, int frame,
                        const char* sample);
std::shared_ptr<const LocalMapSnapshot> CaptureTrackingSnapshot(
    const EurocPipelineUpdates& context);
// Exact alias-coordinate comparison avoids turning no-op synchronization into
// a geometry generation, without copying the archive.
bool SynchronizePointAliases(LocalMapWriteView map,
                             const StereoMapFusion& fusion);
}  // namespace keyframe
#endif
