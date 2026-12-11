#ifndef TIGER_VSLAM_ASYNC_LOOP_TYPES_H_
#define TIGER_VSLAM_ASYNC_LOOP_TYPES_H_

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/local_mapping_types.h"
#include "tiger_vslam/loop_constraint.h"
#include "tiger_vslam/loop_event.h"
#include "tiger_vslam/sim3.h"
#include "tiger_vslam/stereo_loop_geometry.h"
#include "tiger_vslam/stereo_map_fusion.h"
#include "tiger_vslam/stereo_pose_graph.h"

namespace keyframe {

struct AsyncLoopTask {
  StereoFrame frame;
  CameraPose previous_from_current;
  bool has_previous = false;
  uint64_t source_epoch = 0;
  LocalMapToken source;
  double queue_wait_ms = 0.0;
  std::optional<StereoImages> images;
  size_t remaining_tasks = 0;

  bool DetectionIsOverBudget(double maximum_wait_ms, size_t stride) const {
    return maximum_wait_ms > 0 && queue_wait_ms > maximum_wait_ms &&
           remaining_tasks >= stride;
  }
};

struct AsyncLoopProposal {
  uint64_t sequence = 0;
  uint64_t base_epoch = 0;
  std::vector<int> keyframe_ids;
  std::vector<CameraPose> before_poses;
  std::vector<CameraPose> after_poses;
  // Filled for monocular (scale-aware) proposals; empty for stereo.
  std::vector<Sim3> before_sim3;
  std::vector<Sim3> after_sim3;
  int mono_active_start_frame = -1;
  bool monocular = false;
  LoopGeometryResult geometry;
  StereoPoseGraphResult solve;
  double score = 0.0;
  LoopConstraint constraint;
  bool request_live_poses = false;
  bool based_on_live_poses = false;
  struct Endpoint {
    int frame = -1;
    std::vector<int> points;
  };
  std::array<Endpoint, 2> mono_endpoints;
  std::chrono::steady_clock::time_point enqueued_at, proposed_at;
};

struct AsyncLoopAck {
  uint64_t sequence = 0;
  uint64_t base_epoch = 0;
  bool accepted = false;
  std::shared_ptr<const StereoMapFusion> fusion_snapshot;
  LoopEvent event;
  std::vector<CameraPose> live_poses;
  std::array<std::vector<Vector3>, 2> mono_camera_points;
  LocalMapToken live_source;
};

struct AsyncLoopStatistics {
  uint64_t enqueued = 0;
  uint64_t processed = 0;
  uint64_t cancelled = 0;
  uint64_t failed_tasks = 0;
  uint64_t accepted_proposals = 0;
  bool processor_active = false;
  bool proposal_pending = false;
  size_t queue_size = 0;
  size_t peak_queue_size = 0;
  size_t cached_images = 0;
  size_t peak_cached_images = 0;
};

}  // namespace keyframe

#endif  // TIGER_VSLAM_ASYNC_LOOP_TYPES_H_
