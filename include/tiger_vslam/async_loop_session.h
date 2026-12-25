#ifndef TIGER_VSLAM_ASYNC_LOOP_SESSION_H_
#define TIGER_VSLAM_ASYNC_LOOP_SESSION_H_

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "tiger_vslam/async_loop_backend.h"
#include "tiger_vslam/async_loop_correction.h"
#include "tiger_vslam/async_loop_metrics.h"
#include "tiger_vslam/trajectory_output.h"

namespace keyframe {

struct AsyncLoopPumpResult {
  int applied = 0;
  AsyncLoopApplyTiming apply_timing;
  AsyncLoopStatistics statistics;
};

class BackgroundBudget;
class AsyncLoopSession {
 public:
  using Processor = AsyncLoopWorker::Processor;
  using EventHandler = std::function<void(const LoopEvent&)>;
  using Checkpoint = std::function<void()>;

  AsyncLoopSession(const Camera& camera, const StereoConfig& config,
                   const StereoSequence& sequence,
                   const std::filesystem::path& output,
                   bool profile_frontend = false,
                   Matrix3 rectification = Matrix3::Identity(),
                   std::shared_ptr<BackgroundBudget> budget = {});
  AsyncLoopSession(Processor processor, const std::filesystem::path& output,
                   bool profile_frontend = false,
                   Matrix3 rectification = Matrix3::Identity(),
                   bool defer_fusion = false);
  ~AsyncLoopSession() noexcept;

  AsyncLoopSession(const AsyncLoopSession&) = delete;
  AsyncLoopSession& operator=(const AsyncLoopSession&) = delete;

  double EnqueueKeyframe(const StereoFrame& frame,
                         const StereoFrame* previous_keyframe,
                          const StereoImages& images,
                          const LocalMapToken& source = {});
  void Canonicalize(StereoFrame& frame) const;
  void Synchronize(std::vector<Landmark>& points) const;
  AsyncLoopPumpResult Pump(LocalMappingBackend& owner, Relocalizer& relocalizer,
                           const EventHandler& event_handler = {},
                           const Checkpoint& checkpoint = {},
                           int online_effect_frame = -1);
  // Finish the current prefix without closing the queue. The owner must
  // acknowledge pose queries and corrections while the worker is active.
  AsyncLoopPumpResult PumpUntilIdle(LocalMappingBackend& owner,
                                    Relocalizer& relocalizer,
                                    const EventHandler& event_handler = {},
                                    const Checkpoint& checkpoint = {},
                                    int online_effect_frame = -1);
  void Drain(LocalMappingBackend& owner, Relocalizer& relocalizer,
             const EventHandler& event_handler = {},
             const Checkpoint& checkpoint = {});
  double DrainAfterSavingFrontendSnapshot(
      const std::filesystem::path& output, LocalMappingBackend& owner,
      Relocalizer& relocalizer, const Matrix3& rectification,
      double frontend_elapsed_ms, const EventHandler& event_handler = {},
      const Checkpoint& checkpoint = {});

  void CloseInput();
  void CloseInput(double frontend_elapsed_ms);
  void Cancel() noexcept;
  void Join();
  void ThrowIfFailed() const;
  bool IsFinished() const;
  bool WaitForActivity(std::chrono::milliseconds timeout);
  uint64_t epoch() const { return epoch_; }
  int applied_corrections() const { return applied_; }
  const std::string& vocabulary_sha256() const { return vocabulary_sha256_; }
  const StereoMapFusion& fusion() const { return fusion_; }
  bool HasDetectionBackend() const { return bool(backend_); }
  const std::vector<StereoPoseGraphEdge>& FinalGraphEdges() const;
  const std::vector<int>& FinalGraphKeyframeIds() const;
  void CommitFinalLoopFusion(StereoMapFusion& candidate) noexcept {
    fusion_.Swap(candidate);
  }
  AsyncLoopStatistics Statistics() const;
  void RecordFrontendFrame(int frame_id, double total_ms, double enqueue_ms,
                           const AsyncLoopPumpResult& pump);
  void FinishMetrics(double drain_ms);
  void FinishMetrics(double drain_ms, double system_elapsed_ms);

 private:
  void WriteEvent(const LoopEvent& event);
  void DeliverEvents(const EventHandler& event_handler);
  void WritePendingEvidence();

  struct PendingEvidence {
    int current = 0;
    std::vector<TrajectoryPoseRow> before;
    std::vector<TrajectoryPoseRow> after;
  };
  struct PendingFusion {
    LoopGeometryResult geometry;
    std::chrono::steady_clock::time_point enqueued_at;
  };

  std::filesystem::path output_;
  Matrix3 rectification_ = Matrix3::Identity();
  bool correction_fast_path_ = true;
  bool correction_targeted_observers_ = true;
  bool defer_fusion_ = false;
  std::unique_ptr<AsyncLoopBackend> backend_;
  std::unique_ptr<AsyncLoopWorker> worker_;
  std::unique_ptr<AsyncLoopMetrics> metrics_;
  std::ofstream events_;
  std::string vocabulary_sha256_;
  StereoMapFusion fusion_;
  uint64_t epoch_ = 0;
  int applied_ = 0;
  std::chrono::steady_clock::time_point started_;
  double frontend_finished_ms_ = 0.0;
  bool frontend_finished_recorded_ = false;
  std::vector<PendingEvidence> pending_evidence_;
  std::vector<PendingFusion> pending_fusions_;
};

}  // namespace keyframe

#endif  // TIGER_VSLAM_ASYNC_LOOP_SESSION_H_
