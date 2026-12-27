#ifndef TIGER_VSLAM_STEREO_RUN_SUMMARY_H_
#define TIGER_VSLAM_STEREO_RUN_SUMMARY_H_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

#include "tiger_vslam/async_loop_session.h"
#include "tiger_vslam/euroc.h"
#include "tiger_vslam/keyframe_lifecycle.h"
#include "tiger_vslam/local_ba_scheduler.h"
#include "tiger_vslam/local_bundle_budget.h"
#include "tiger_vslam/metric_loop.h"
#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/stereo_temporal_cycle.h"

namespace keyframe {
struct StereoRunSummaryContext {
  StereoConfig config;
  Camera camera;
  size_t frames = 0, keyframes = 0, landmarks = 0;
  double seconds = 0;
  int local_map_observations = 0;
  TemporalCycleStatistics cycle_stats;
  bool map_replayed = false;
  const AsyncLoopSession* async_session = nullptr;
  std::shared_ptr<const StereoObservationGeometry> geometry;
  SessionId session = 0;
  LocalBaRunStatistics local_ba_statistics;
  LocalBaScheduleStatistics local_ba_schedule_statistics;
  bool keyframe_lifecycle_evaluation = false;
  KeyframeLifecycleStatistics keyframe_lifecycle_statistics;
  size_t relocalizer_bytes = 0;
  double ordinary_refine_ms = 0;
  bool final_loop_refinement_committed = false;
  bool gravity_aligned = false;
  double imu_metric_scale = 1.;
  bool synchronized_replay_mapping = false;
  const MetricLoopStats* metric_loops = nullptr;
  bool vi_final_executed = false;
  double vi_final_ground_height_m = 0.;
};

void WriteStereoRunSummary(const std::filesystem::path& output,
                           const StereoRunSummaryContext& context);
}  // namespace keyframe

#endif  // TIGER_VSLAM_STEREO_RUN_SUMMARY_H_
