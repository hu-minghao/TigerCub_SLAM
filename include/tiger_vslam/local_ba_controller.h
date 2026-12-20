#ifndef TIGER_VSLAM_LOCAL_BA_CONTROLLER_H_
#define TIGER_VSLAM_LOCAL_BA_CONTROLLER_H_

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>

#include "tiger_vslam/backend_load.h"
#include "tiger_vslam/euroc.h"
#include "tiger_vslam/local_ba_scheduler.h"

namespace keyframe {
class BackgroundBudget;
class BundleWorker;
class FrontendTelemetry;
class JointStereoOptimizer;
class LocalMappingBackend;
class OnlineVislam;
struct PipelineHooks;
struct BundleSubmitMetrics;
struct StereoFactorFactory;

// M4d single local-BA scheduling owner. It selects background tagged BA,
// deferred scheduling, or bounded inline BA from configuration; callers never
// choose or hold the underlying scheduler.
class LocalBaController {
 public:
  LocalBaController(Camera camera, const StereoConfig& config,
                    std::shared_ptr<const StereoFactorFactory> factory,
                    std::filesystem::path output,
                    std::shared_ptr<BackgroundBudget> budget = {});
  // Non-owning adapter for tests that drive the underlying scheduler directly.
  LocalBaController(BundleWorker* worker, LocalBaScheduler* scheduler);
  ~LocalBaController();
  LocalBaController(const LocalBaController&) = delete;
  LocalBaController& operator=(const LocalBaController&) = delete;

  bool background() const { return worker_ != nullptr; }
  bool scheduled() const { return scheduler_ != nullptr; }
  std::optional<BundleLoadSnapshot> Load() const;
  // Only poses of released keyframes can change after tracking. The next
  // VI snapshot will read their updated fixed boundary poses.
  bool PoseOnlyHistory() const { return historical_ && history_pose_only_; }
  void WaitUntilIdle();
  BundleSubmitMetrics ApplyFeedback(LocalMappingBackend& backend,
                                    bool finish = false);
  BundleSubmitMetrics Drain(LocalMappingBackend& backend);
  void ApplyBoundary(LocalMappingBackend& backend, int frame,
                     FrontendTelemetry& telemetry);
  void ScheduleHistory(LocalMappingBackend& backend, const OnlineVislam& vi,
                       const StereoConfig& config, FrontendTelemetry& telemetry,
                       bool has_aliases);
  void ScheduleKeyframe(LocalMappingBackend& backend,
                        StereoOptimizer& optimizer,
                        JointStereoOptimizer& joint_optimizer,
                        const StereoConfig& config, const PipelineHooks& hooks,
                        bool keyframe, int frame, FrontendTelemetry& telemetry);
  void Finish(LocalMappingBackend& backend,
              const std::function<void()>& cancel_checkpoint,
              FrontendTelemetry& telemetry);
  void Flush();
  LocalBaScheduleStatistics Statistics() const;
  void CancelPending(const std::string& reason);

 private:
  std::shared_ptr<BackgroundBudget> budget_;
  bool historical_ = false;
  bool history_pose_only_ = false;
  std::vector<int> released_;
  std::unique_ptr<BundleWorker> owned_worker_;
  std::unique_ptr<LocalBaScheduler> owned_scheduler_;
  BundleWorker* worker_ = nullptr;
  LocalBaScheduler* scheduler_ = nullptr;
};
}  // namespace keyframe
#endif  // TIGER_VSLAM_LOCAL_BA_CONTROLLER_H_
