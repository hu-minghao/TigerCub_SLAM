#ifndef TIGER_VSLAM_EUROC_PIPELINE_FINISH_H_
#define TIGER_VSLAM_EUROC_PIPELINE_FINISH_H_
#include <chrono>

#include "tiger_vslam/async_loop_session.h"
#include "tiger_vslam/frontend_telemetry.h"
#include "tiger_vslam/keyframe_lifecycle.h"
#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/online_odometry.h"
#include "tiger_vslam/pipeline_diagnostics.h"
#include "tiger_vslam/stereo_run_summary.h"
namespace keyframe {
namespace prior { class Session; }
class LocalBaController;
namespace inertial {
struct BatchSeed;
}  // namespace inertial
struct PipelineHooks;
struct EurocPipelineFinishContext {
  const std::filesystem::path& dataset;
  const std::filesystem::path& output;
  const StereoConfig& config;
  const PipelineHooks& hooks;
  const StereoSequence& reader;
  StereoOptimizer& optimizer;
  LocalMappingBackend& backend;
  Relocalizer& relocalizer;
  LocalBaController* local_ba = nullptr;
  KeyframeLifecycleStatistics keyframe_lifecycle;
  AsyncLoopSession* async_session;
  OnlineOdometryLog* online_log;
  FrontendTelemetry& telemetry;
  std::chrono::steady_clock::time_point started;
  double frontend_finished_ms;
  int count;
  int local_map_observations;
  const TemporalCycleStatistics& cycle_stats;
  const AsyncLoopSession::EventHandler& async_event_handler;
  std::shared_ptr<const StereoObservationGeometry> geometry;
  SessionId session;
  std::shared_ptr<const ObservationNoise> noise;
  PipelineDiagnostics* diagnostics = nullptr;
  std::function<void()> drain_landmark_creation;
  std::optional<CameraPose> gravity_from_map = std::nullopt;
  CameraPose body_from_camera = {};
  double metric_scale = 1;
  const inertial::BatchSeed* batch_seed = nullptr;
  const MetricLoopStats* metric_loops = nullptr;
  prior::Session* prior_session = nullptr;
};
void FinishEurocPipeline(const EurocPipelineFinishContext& context);
}  // namespace keyframe
#endif
