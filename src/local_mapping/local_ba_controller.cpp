#include "tiger_vslam/local_ba_controller.h"

#include <algorithm>
#include <stdexcept>

#include "tiger_vslam/frontend_telemetry.h"
#include "tiger_vslam/historical_bundle.h"
#include "tiger_vslam/local_ba_neighborhood.h"
#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/online_vislam.h"
#include "tiger_vslam/runtime_data.h"
#include "tiger_vslam/stereo_joint.h"
#include "tiger_vslam/stereo_pipeline_config.h"

namespace keyframe {
LocalBaController::LocalBaController(
    Camera camera, const StereoConfig& config,
    std::shared_ptr<const StereoFactorFactory> factory,
    std::filesystem::path output, std::shared_ptr<BackgroundBudget> budget)
    : budget_(std::move(budget)) {
  historical_ = config.online_vislam && config.historical_ba;
  if (config.online_vislam && !historical_) return;
  if (config.bundle_adjustment && !config.dense_local_adjustment)
    owned_worker_ = std::make_unique<BundleWorker>(
        camera, config.ba_window, EffectiveLocalBaIterations(config), factory,
        config.local_ba_budget);
  if (config.defer_local_ba && !historical_)
    owned_scheduler_ =
        std::make_unique<LocalBaScheduler>(output, config.profile_frontend);
  worker_ = owned_worker_.get();
  scheduler_ = owned_scheduler_.get();
  if (scheduler_ && !worker_)
    throw std::invalid_argument(
        "Deferred local BA requires a background worker");
}

LocalBaController::LocalBaController(BundleWorker* worker,
                                     LocalBaScheduler* scheduler)
    : worker_(worker), scheduler_(scheduler) {}

LocalBaController::~LocalBaController() = default;

std::optional<BundleLoadSnapshot> LocalBaController::Load() const {
  if (!worker_) return std::nullopt;
  return worker_->Load();
}

void LocalBaController::WaitUntilIdle() {
  if (worker_ && !scheduler_ && !historical_) worker_->WaitUntilIdle();
}

BundleSubmitMetrics LocalBaController::ApplyFeedback(
    LocalMappingBackend& backend, bool finish) {
  if (!worker_) return {};
  return backend.ApplyBundleFeedback(*worker_, finish);
}

BundleSubmitMetrics LocalBaController::Drain(LocalMappingBackend& backend) {
  if (!worker_) return {};
  worker_->WaitUntilIdle();
  auto feedback = ApplyFeedback(backend);
  if (scheduler_) scheduler_->CancelPending("mapping drain");
  Flush();
  return feedback;
}

void LocalBaController::ApplyBoundary(LocalMappingBackend& backend, int frame,
                                      FrontendTelemetry& telemetry) {
  if (!worker_) return;
  const auto applied = telemetry.Measure(FrontendStage::kLocalBa, [&] {
    return backend.ApplyBundleFeedback(*worker_);
  });
  if (applied.applied_previous) telemetry.AddBundle(applied.timing);
  telemetry.RecordLocalBundle(frame, "boundary", applied);
}

void LocalBaController::ScheduleHistory(LocalMappingBackend& backend,
                                        const OnlineVislam& vi,
                                        const StereoConfig& config,
                                        FrontendTelemetry& telemetry,
                                        bool has_aliases) {
  if (!historical_ || !worker_) return;
  const int id = vi.ReleasedKeyframe();
  if (id < 0) return;
  released_.erase(std::remove(released_.begin(), released_.end(), id),
                  released_.end());
  released_.push_back(id);
  if (released_.size() > kLocalBaCandidateFrameLimit)
    released_.erase(released_.begin());
  const auto token = backend.CurrentToken();
  const auto metrics = telemetry.Measure(FrontendStage::kLocalBa, [&] {
    if (!worker_->Load().submission_available) {
      BundleSubmitMetrics busy;
      busy.busy = true;
      return busy;
    }
    auto lease = budget_ ? budget_->TryReserve() : BackgroundBudget::Lease{};
    if (budget_ && !lease) {
      BundleSubmitMetrics busy;
      busy.busy = true;
      busy.rejection_reason = "background budget busy";
      return busy;
    }
    auto selection =
        SelectHistoricalBundle(backend, released_, vi.ActiveFrames(),
                               config.local_ba_budget, has_aliases);
    const auto& fixed = selection.data.fixed_points;
    const bool pose_only = std::all_of(fixed.begin(), fixed.end(),
                                       [](bool value) { return value; });
    auto submitted = worker_->SubmitHistorical(
        std::move(selection),
        {token, token.reference_frame, token.reference_timestamp}, std::move(lease));
    // A skipped submission must not overwrite the outstanding job's policy.
    if (submitted.submitted) history_pose_only_ = pose_only;
    return submitted;
  });
  telemetry.RecordLocalBundle(token.reference_frame, "history_submit", metrics);
}

void LocalBaController::ScheduleKeyframe(LocalMappingBackend& backend,
                                         StereoOptimizer& optimizer,
                                         JointStereoOptimizer& joint_optimizer,
                                         const StereoConfig& config,
                                         const PipelineHooks& hooks,
                                         bool keyframe, int frame,
                                         FrontendTelemetry& telemetry) {
  if (config.online_vislam) return;
  if (scheduler_) {
    const auto serviced = telemetry.Measure(FrontendStage::kLocalBa, [&] {
      if (keyframe) scheduler_->Request(backend);
      return scheduler_->Service(backend, *worker_, frame);
    });
    if (serviced.feedback.applied_previous)
      telemetry.AddBundle(serviced.feedback.timing);
    if (serviced.feedback.applied_previous || serviced.feedback.stale_rejected)
      telemetry.RecordLocalBundle(frame, "before_submit", serviced.feedback);
    if (serviced.attempted)
      telemetry.RecordLocalBundle(frame, "submit", serviced.submission);
    return;
  }
  if (!keyframe || !config.bundle_adjustment) return;
  if (worker_) {
    // Finish any previous result in its own owner update before capturing a
    // fresh source. SubmitTagged is const and never hides an Apply.
    const auto applied = telemetry.Measure(FrontendStage::kLocalBa, [&] {
      return backend.ApplyBundleFeedback(*worker_);
    });
    telemetry.RecordLocalBundle(frame, "before_submit", applied);
    if (applied.applied_previous) telemetry.AddBundle(applied.timing);
    const auto token = backend.CurrentToken();
    const auto map = backend.Read();
    const auto submitted = telemetry.Measure(FrontendStage::kLocalBa, [&] {
      return worker_->SubmitTagged(map.frames, map.points, map.keyframes,
                                   MapFeedbackTag{token, token.reference_frame,
                                                  token.reference_timestamp});
    });
    telemetry.RecordLocalBundle(frame, "submit", submitted);
    return;
  }
  BundleSubmitMetrics metrics;
  backend.ApplyLegacyUpdate(
      "bounded synchronous local BA", [&](LocalMapWriteView map) {
        metrics.geometry_changed =
            telemetry.Measure(FrontendStage::kLocalBa, [&] {
              return optimizer.BundleLocal(
                  map.frames, map.points, map.keyframes, config.ba_window,
                  EffectiveLocalBaIterations(config), config.local_ba_budget,
                  config.dense_local_adjustment ? &joint_optimizer : nullptr,
                  hooks.cancel_checkpoint, &metrics.timing, &metrics.selection);
            });
        metrics.applied_previous = !metrics.selection.skipped &&
                                   EffectiveLocalBaIterations(config) > 0;
        return metrics.geometry_changed;
      });
  telemetry.AddBundle(metrics.timing);
  telemetry.RecordLocalBundle(frame, "inline", metrics);
}

void LocalBaController::Finish(LocalMappingBackend& backend,
                               const std::function<void()>& cancel_checkpoint,
                               FrontendTelemetry& telemetry) {
  const int frame = backend.CurrentToken().reference_frame;
  const auto record = [&](const char* event,
                          const BundleSubmitMetrics& metrics) {
    if (metrics.applied_previous) telemetry.AddBundle(metrics.timing);
    if (metrics.applied_previous || metrics.stale_rejected)
      telemetry.RecordLocalBundle(frame, event, metrics);
  };
  if (scheduler_) {
    const auto finished =
        scheduler_->Finish(backend, *worker_, cancel_checkpoint);
    record("finish_before_submit", finished.service.feedback);
    if (finished.service.attempted)
      telemetry.RecordLocalBundle(frame, "finish_submit",
                                  finished.service.submission);
    record("finish", finished.finished);
    scheduler_->Flush();
  } else if (worker_) {
    record("finish", backend.ApplyBundleFeedback(*worker_, true));
  }
}

void LocalBaController::Flush() {
  if (scheduler_) scheduler_->Flush();
}

LocalBaScheduleStatistics LocalBaController::Statistics() const {
  return scheduler_ ? scheduler_->Statistics() : LocalBaScheduleStatistics{};
}

void LocalBaController::CancelPending(const std::string& reason) {
  if (scheduler_) scheduler_->CancelPending(reason);
}
}  // namespace keyframe
