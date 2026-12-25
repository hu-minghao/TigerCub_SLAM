#ifndef TIGER_VSLAM_LOCAL_MAPPING_MESSAGES_H_
#define TIGER_VSLAM_LOCAL_MAPPING_MESSAGES_H_

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

#include "tiger_vslam/aliases.h"
#include "tiger_vslam/euroc.h"
#include "tiger_vslam/landmark_manager.h"
#include "tiger_vslam/local_mapping_types.h"
#include "tiger_vslam/mapping_correction.h"
#include "tiger_vslam/online_odometry.h"
#include "tiger_vslam/stereo.h"
#include "tiger_vslam/tracking_budget.h"
#include "tiger_vslam/tracking_result.h"
#include "tiger_vslam/trajectory_output.h"

namespace keyframe {
class BundleWorker;
class LocalBaScheduler;
class LocalMappingBackend;
class LocalMapSnapshot;
struct BundleSubmitMetrics;
struct SnapshotRequirements;

// Value messages for the M4c worker thread. They own their payloads; no
// borrowed map views cross the thread boundary.
struct InitializeMessage {
  KeyframeProposal proposal;
};
struct OrdinaryMessage {
  StereoFrame frame;
  LocalMapToken source;
};
struct KeyframeMessage {
  KeyframeProposal proposal;
};
struct SnapshotMessage {
  std::shared_ptr<const SnapshotRequirements> requirements;
  TrackingBudget budget;
  std::function<int(int)> canonicalize;
};
struct PrepareSnapshotMessage {
  std::shared_ptr<const SnapshotRequirements> requirements;
  TrackingBudget budget;
  std::function<int(int)> canonicalize;
  bool drain_local_ba = true;
  std::function<void(const BundleSubmitMetrics&)> on_feedback;
  // Serialize local BA to the frame boundary: wait for the current solve,
  // apply it, then publish the snapshot. Scheduler-owned paths are unchanged.
  bool wait_for_local_ba = true;
  uint64_t request_id = 0;
};
struct CommitFrameMessage {
  std::optional<KeyframeProposal> keyframe;
  StereoFrame ordinary;
  LocalMapToken source;
  std::function<void(const BundleSubmitMetrics&)> on_feedback;
  // Serial post-commit worker phase (maintenance/BA/legacy updates). Runs on
  // the worker thread while the caller waits.
  std::function<void(LocalMappingBackend&)> after_commit;
  // Optional full commit callback used by the frontend transaction. When set,
  // it owns admission/ordinary commit and returns the committed tracking
  // result; the keyframe/ordinary fields above are ignored.
  std::function<TrackingResult(LocalMappingBackend&)> commit;
  bool fallback_eligible = false;
  bool capture_points = false;
  std::function<void()> after_admission;
  uint64_t request_id = 0;
  // Complete a frontend keyframe proposal on the owner before admission.
  // Returning false selects the ordinary-frame payload instead.
  std::function<bool(KeyframeProposal&)> prepare_keyframe;
  bool capture_display_map = false;
  // Stop after admission and VI input capture. No publication until the
  // frontend has solved and submitted the matching completion.
  bool defer_for_vislam = false;
};
struct CompleteVislamMessage {
  int frame;
  uint64_t request_id;
  std::function<void(LocalMappingBackend&)> install;
};
struct VislamPreparedResult {
  int frame;
  uint64_t request_id;
};
struct ReadMapMessage {
  bool frames = false;
  bool points = false;
  bool keyframes = false;
  bool aliases = false;
  bool last_frame = false;
  bool previous_keyframe = false;
  bool landmark_display = false;
  uint64_t request_id = 0;
  bool poses = false;
};
struct BoundaryMessage {
  int frame = -1;
};
struct AsyncFrameMessage {
  int frame = -1;
  double total_ms = 0;
};
struct RunMessage {
  std::function<void(LocalMappingBackend&)> operation;
};
// Apply in-flight local BA before acknowledging this barrier. Later messages
// can still be submitted.
struct DrainMessage {};
struct ShutdownMessage {};

using LocalMappingMessage =
    std::variant<InitializeMessage, OrdinaryMessage, KeyframeMessage,
                 SnapshotMessage, PrepareSnapshotMessage, CommitFrameMessage,
                 ReadMapMessage, BoundaryMessage, AsyncFrameMessage, RunMessage,
                 DrainMessage, ShutdownMessage, CompleteVislamMessage>;

enum class LocalMappingSubmit { kAccepted, kRetryRequired, kClosed };

struct ReadyResult {
  LocalMapToken token;
  std::shared_ptr<const LocalMapSnapshot> snapshot;
};
struct CommitResult {
  int frame = -1;
  bool keyframe = false;
  bool old_snapshot = false;
  LocalMapToken token;
  StereoFrame committed;
  std::vector<Landmark> points;
  bool fell_back = false;
  MappingCorrection correction;
  CameraPose odometry_pose;
  double enqueue_ms = 0;
  uint64_t request_id = 0;
  std::optional<OnlinePoseSample> online_pose = std::nullopt;
  TrajectoryPoseRow published_row;
  size_t point_count_before = 0, point_count = 0, keyframe_count = 0;
  std::shared_ptr<const DisplayMapSample> display_map;
};
struct SnapshotResult {
  std::shared_ptr<const LocalMapSnapshot> snapshot;
  std::optional<StereoFrame> last_keyframe;
  BackendResources resources;
  uint64_t request_id = 0;
};
struct MapReadResult {
  size_t frame_count = 0;
  size_t point_count = 0;
  std::vector<StereoFrame> frames;
  std::vector<Landmark> points;
  std::vector<LandmarkDisplaySample> landmark_display;
  std::vector<int> keyframes;
  std::shared_ptr<const AliasRevision> aliases;
  std::optional<StereoFrame> last_frame;
  std::optional<StereoFrame> previous_keyframe;
  uint64_t request_id = 0;
  std::vector<TrajectoryPoseRow> poses;
};
struct RunResult {};
struct DrainedResult {};
struct FailureResult {
  std::string reason;
  std::exception_ptr exception = {};

  [[noreturn]] void Rethrow() const {
    if (exception) std::rethrow_exception(exception);
    throw std::runtime_error(reason);
  }
};
struct CancelledResult {};
using LocalMappingResult =
    std::variant<ReadyResult, CommitResult, SnapshotResult, MapReadResult,
                 RunResult, DrainedResult, FailureResult, CancelledResult, VislamPreparedResult>;

// Single ordered bounded queue. Mandatory frames are never dropped: a full
// queue reports kRetryRequired and the caller retries the same value.
class LocalMappingMessageQueue {
 public:
  explicit LocalMappingMessageQueue(size_t capacity);
  LocalMappingMessageQueue(const LocalMappingMessageQueue&) = delete;
  LocalMappingMessageQueue& operator=(const LocalMappingMessageQueue&) = delete;

  LocalMappingSubmit TryPush(LocalMappingMessage message);
  bool TryPop(LocalMappingMessage& message);
  // Blocks until a message is available or the queue is closed and empty.
  bool WaitPop(LocalMappingMessage& message);
  void Close();
  bool closed() const;
  size_t size() const;

 private:
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<LocalMappingMessage> queue_;
  const size_t capacity_;
  bool closed_ = false;
};
}  // namespace keyframe
#endif  // TIGER_VSLAM_LOCAL_MAPPING_MESSAGES_H_
