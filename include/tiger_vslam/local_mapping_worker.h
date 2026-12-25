#ifndef TIGER_VSLAM_LOCAL_MAPPING_WORKER_H_
#define TIGER_VSLAM_LOCAL_MAPPING_WORKER_H_

#include <condition_variable>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "tiger_vslam/async_loop_session.h"
#include "tiger_vslam/euroc.h"
#include "tiger_vslam/keyframe_lifecycle.h"
#include "tiger_vslam/local_mapping_messages.h"
#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/online_odometry.h"
#include "tiger_vslam/stereo.h"

namespace keyframe {
class FrontendTelemetry;
class LocalBaController;
class KeyframeEventStream;
class LocalMappingBackend;
class StereoFactorFactory;
class CrossKeyframeTracker;
struct EurocPipelineUpdates;
struct KeyframeEvent;

// Accuracy replay uses exposure boundaries for map feedback. A live IMU
// subscriber, runtime playback and independently scheduled local BA retain
// the normal non-blocking policy.
inline bool SynchronizeReplayMapping(const StereoConfig& config,
                                     const PipelineHooks& hooks) {
  return config.multiview_odometry && hooks.offline_imu && !hooks.imu_odometry &&
         !config.historical_ba;
}

enum class LocalMappingWorkerMode { kOwnerThread, kDedicatedThread };

// M4 ownership seam. kOwnerThread lets tests drive the same owner state inline.
// kDedicatedThread constructs and owns the map and local-BA schedule on its own
// thread; production drives it through frame transactions.
class LocalMappingWorker {
 public:
  LocalMappingWorker(
      Camera camera, const StereoConfig& config, SessionId session,
      std::shared_ptr<const StereoFactorFactory> factory,
      std::filesystem::path output,
      LocalMappingWorkerMode mode = LocalMappingWorkerMode::kOwnerThread,
      const StereoSequence* reader = nullptr,
      std::filesystem::path dataset = {}, PipelineHooks hooks = {},
      Relocalizer* relocalizer = nullptr,
      FrontendTelemetry* telemetry = nullptr);
  ~LocalMappingWorker();
  LocalMappingWorker(const LocalMappingWorker&) = delete;
  LocalMappingWorker& operator=(const LocalMappingWorker&) = delete;

  LocalMappingBackend& backend();
  LocalBaController& local_ba();
  AsyncLoopSession* async_session();
  const KeyframeLifecycleStatistics& keyframe_lifecycle_statistics() const;
  AsyncLoopPumpResult ApplyBoundary(int frame, FrontendTelemetry& telemetry);
  void RecordAsyncFrontendFrame(int frame, double total_ms);
  // Serial owner-thread mapping cycle: drain finished local BA, run M3
  // maintenance, legacy updates, submit local BA and synchronize aliases.
  void RunCommittedFrame(const EurocPipelineUpdates& updates,
                         const StereoImages& images);
  void CompleteVislamFrame(const EurocPipelineUpdates& updates,
                           const StereoImages& images);
  void DrainLandmarkCreation();
  // Dedicated-thread value-message entry. kRetryRequired keeps the caller's
  // value for a later retry; kClosed rejects after shutdown.
  LocalMappingSubmit Submit(LocalMappingMessage message);
  std::optional<LocalMappingResult> WaitResult();
  // Non-blocking result poll for the future asynchronous frame pipeline.
  std::optional<LocalMappingResult> TryTakeResult();
  size_t ResultQueueSize() const;
  // Blocking owner operation. kOwnerThread executes inline; kDedicatedThread
  // runs the value operation on the worker thread and waits for completion.
  void Run(const std::function<void(LocalMappingBackend&)>& operation);
  void OpenKeyframeEvents(const std::filesystem::path& output,
                          std::function<void(const KeyframeEvent&)> consumer);
  KeyframeEventStream* keyframe_events();

 private:
  void FinishFrame(const EurocPipelineUpdates& updates,
                   const StereoImages& images);
  void CheckOwner() const;
  void Construct();
  void Loop();
  void PushResult(LocalMappingResult result);
  void LaunchLandmarkCreation(const CrossKeyframeTracker& tracker,
                              const cv::Mat& image, const cv::Mat& mask,
                              const OnlineVislam* vi);
  void ApplyLandmarkCreation(bool drain = false);
  struct LandmarkCreation;
  const LocalMappingWorkerMode mode_;
  Camera camera_;
  StereoConfig config_;
  SessionId session_;
  std::shared_ptr<const StereoFactorFactory> factory_;
  std::filesystem::path output_, retired_observation_archive_;
  const StereoSequence* reader_ = nullptr;
  PipelineHooks hooks_;
  Relocalizer* relocalizer_ = nullptr;
  FrontendTelemetry* telemetry_ = nullptr;
  uint64_t frame_start_epoch_ = 0;
  int frame_start_id_ = -1;
  mutable std::mutex owner_mutex_;
  std::thread::id owner_;
  std::thread thread_;
  LocalMappingMessageQueue messages_;
  mutable std::mutex result_mutex_;
  std::condition_variable result_ready_;
  std::condition_variable result_space_;
  std::deque<LocalMappingResult> results_;
  bool stopped_ = false;
  bool results_closed_ = false;
  const size_t result_capacity_ = 8;
  std::unique_ptr<KeyframeEventStream> keyframe_events_;
  std::unique_ptr<LocalMappingBackend> backend_;
  std::shared_ptr<BackgroundBudget> budget_;
  std::unique_ptr<LocalBaController> local_ba_;
  std::unique_ptr<KeyframeLifecycleEvaluator> lifecycle_;
  std::unique_ptr<AsyncLoopSession> async_session_;
  std::unique_ptr<LandmarkCreation> landmark_creation_;
  OnlineOdometryBridge odometry_bridge_;
  uint64_t global_epoch_ = 0;
  double last_enqueue_ms_ = 0;
  AsyncLoopPumpResult last_async_pump_;
};
}  // namespace keyframe
#endif  // TIGER_VSLAM_LOCAL_MAPPING_WORKER_H_
