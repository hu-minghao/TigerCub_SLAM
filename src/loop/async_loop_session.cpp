#include "tiger_vslam/async_loop_session.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/loop_bow.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/trajectory_output.h"

namespace keyframe {
namespace {
using Clock = std::chrono::steady_clock;

const char* FusionStatusLabel(LoopFusionStatus status) {
  switch (status) {
    case LoopFusionStatus::kNotRequested:
      return "";
    case LoopFusionStatus::kUnchanged:
      return "unchanged";
    case LoopFusionStatus::kCommitted:
      return "committed";
    case LoopFusionStatus::kFailed:
      return "failed";
    case LoopFusionStatus::kDeferred:
      return "deferred";
  }
  return "";
}

double ElapsedMilliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void FillProposalEvent(const AsyncLoopProposal& proposal, LoopEvent& event) {
  event.reference = proposal.geometry.reference;
  event.current = proposal.geometry.current;
  event.stage = "async-graph-proposal";
  event.reason = proposal.geometry.reason;
  event.score = proposal.score;
  event.matches = proposal.geometry.matches;
  event.inliers = proposal.geometry.inliers;
  event.match_pixels = proposal.geometry.match_pixels;
  event.constraint = proposal.constraint;
  event.initial_cost = proposal.solve.initial_cost;
  event.final_cost = proposal.solve.final_cost;
  event.iterations = proposal.solve.iterations;
  event.iteration_limit = 50;
}

std::vector<CameraPose> CaptureLoopPoses(const AsyncLoopProposal& request,
                                         LocalMapReadView map) {
  if (request.keyframe_ids.empty() ||
      request.keyframe_ids.size() > map.keyframes.size() ||
      !std::equal(request.keyframe_ids.begin(), request.keyframe_ids.end(),
                  map.keyframes.begin()))
    return {};
  std::vector<CameraPose> poses;
  poses.reserve(request.keyframe_ids.size());
  for (int id : request.keyframe_ids) poses.push_back(map.frames.at(id).pose);
  return poses;
}

std::vector<Vector3> CaptureMonoLoopPoints(
    const AsyncLoopProposal::Endpoint& endpoint, LocalMapReadView map,
    const StereoFactorFactory& factory) {
  const auto& frame = map.frames.at(endpoint.frame);
  std::unordered_map<int, const Observation*> observed;
  for (const auto& obs : frame.observations)
    if (obs.point >= 0) observed.try_emplace(obs.point, &obs);
  std::vector<Vector3> points(endpoint.points.size(), Vector3::Constant(
      std::numeric_limits<double>::quiet_NaN()));
  for (size_t i = 0; i < endpoint.points.size(); ++i) {
    const int point = endpoint.points[i];
    const auto found = observed.find(point);
    if (found != observed.end() &&
        factory.Inlier(frame.pose, *found->second, map.points.at(point), 2.5))
      points[i] = frame.pose.Transform(map.points[point].position);
  }
  return points;
}

}  // namespace

AsyncLoopSession::AsyncLoopSession(const Camera& camera,
                                   const StereoConfig& config,
                                   const StereoSequence& sequence,
                                   const std::filesystem::path& output,
                                   bool profile_frontend, Matrix3 rectification,
                                   std::shared_ptr<BackgroundBudget> budget)
    : output_(output),
      rectification_(std::move(rectification)),
      correction_fast_path_(config.async_correction_fast_path),
      correction_targeted_observers_(
          config.async_correction_targeted_observers),
      defer_fusion_(config.realtime_priority.value_or(true)),
      backend_(std::make_unique<AsyncLoopBackend>(
          camera, config, sequence, output,
          [this](const LoopEvent& event) {
            if (!worker_)
              throw std::logic_error("Async loop worker is not ready");
            worker_->RecordEvent(event);
          }, std::move(budget))),
      metrics_(
          std::make_unique<AsyncLoopMetrics>(output, profile_frontend, true)),
      started_(Clock::now()) {
  vocabulary_sha256_ = LoopVocabularySha256(config.loop_vocabulary);
  worker_ = std::make_unique<AsyncLoopWorker>(
      [this](const AsyncLoopTask& task,
             const AsyncLoopWorker::PublishProposal& publish,
             const AsyncLoopWorker::Checkpoint& checkpoint) {
        backend_->Process(task, publish, checkpoint);
      });
  std::filesystem::create_directories(output);
  events_.open(output / "global_loop_events.csv");
  if (!events_) throw std::runtime_error("Cannot write global loop events");
  events_ << "reference,current,stage,reason,score,matches,inliers,accepted,"
             "correction_m,correction_rad,initial_cost,final_cost,iterations,"
             "iteration_limit,fusion_status,online_effect_frame,"
             "enqueue_to_apply_ms,proposal_to_apply_ms,enqueue_to_ready_ms,scale\n"
          << std::setprecision(16);
}

AsyncLoopSession::AsyncLoopSession(Processor processor,
                                   const std::filesystem::path& output,
                                   bool profile_frontend, Matrix3 rectification,
                                   bool defer_fusion)
    : output_(output),
      rectification_(std::move(rectification)),
      defer_fusion_(defer_fusion),
      worker_(std::make_unique<AsyncLoopWorker>(std::move(processor))),
      metrics_(
          std::make_unique<AsyncLoopMetrics>(output, profile_frontend, true)),
      started_(Clock::now()) {
  std::filesystem::create_directories(output);
  events_.open(output / "global_loop_events.csv");
  if (!events_) throw std::runtime_error("Cannot write global loop events");
  events_ << "reference,current,stage,reason,score,matches,inliers,accepted,"
             "correction_m,correction_rad,initial_cost,final_cost,iterations,"
             "iteration_limit,fusion_status,online_effect_frame,"
             "enqueue_to_apply_ms,proposal_to_apply_ms,enqueue_to_ready_ms,scale\n"
          << std::setprecision(16);
}

AsyncLoopSession::~AsyncLoopSession() noexcept {
  Cancel();
  try {
    Join();
  } catch (...) {
  }
}

double AsyncLoopSession::EnqueueKeyframe(
    const StereoFrame& frame, const StereoFrame* previous_keyframe,
    const StereoImages& images, const LocalMapToken& source) {
  const Clock::time_point started = Clock::now();
  AsyncLoopTask task;
  task.frame = frame;
  task.has_previous = previous_keyframe != nullptr;
  if (previous_keyframe)
    task.previous_from_current =
        Compose(previous_keyframe->pose, Inverse(frame.pose));
  task.source_epoch = epoch_;
  task.source = source;
  task.images = images;
  worker_->Enqueue(task);
  return ElapsedMilliseconds(started);
}

void AsyncLoopSession::Canonicalize(StereoFrame& frame) const {
  fusion_.Canonicalize(frame);
}

void AsyncLoopSession::Synchronize(std::vector<Landmark>& points) const {
  fusion_.Synchronize(points);
}

AsyncLoopPumpResult AsyncLoopSession::Pump(LocalMappingBackend& owner,
                                           Relocalizer& relocalizer,
                                           const EventHandler& event_handler,
                                           const Checkpoint& checkpoint,
                                           int online_effect_frame) {
  if (checkpoint) checkpoint();
  worker_->ThrowIfFailed();
  AsyncLoopPumpResult result;
  auto proposal = worker_->TryTakeProposal();
  if (proposal) {
    AsyncLoopAck acknowledgement;
    acknowledgement.sequence = proposal->sequence;
    acknowledgement.base_epoch = proposal->base_epoch;
    if (proposal->request_live_poses) {
      if (proposal->base_epoch == epoch_) {
        const auto map = owner.Read();
        acknowledgement.live_poses = CaptureLoopPoses(*proposal, map);
        if (!acknowledgement.live_poses.empty() && proposal->monocular) {
          for (size_t i = 0; i < proposal->mono_endpoints.size(); ++i) {
            const auto& endpoint = proposal->mono_endpoints[i];
            if (!std::binary_search(proposal->keyframe_ids.begin(),
                                    proposal->keyframe_ids.end(), endpoint.frame))
              break;
            acknowledgement.mono_camera_points[i] =
                CaptureMonoLoopPoints(endpoint, map, owner.FactorFactory());
          }
          acknowledgement.live_source = owner.CurrentToken();
        }
      }
      worker_->Acknowledge(std::move(acknowledgement));
      DeliverEvents(event_handler);
      result.statistics = worker_->Statistics();
      return result;
    }
    FillProposalEvent(*proposal, acknowledgement.event);
    std::optional<PendingEvidence> evidence;
    bool accepted;
    try {
      accepted = ApplyAsyncLoopCorrection(
          *proposal, epoch_, owner, fusion_, relocalizer, acknowledgement.event,
          &result.apply_timing, &acknowledgement.fusion_snapshot,
          [&](const auto& before, const auto& corrected_poses) {
            pending_evidence_.reserve(pending_evidence_.size() + 1);
            if (defer_fusion_ && !proposal->monocular &&
                pending_fusions_.size() == pending_fusions_.capacity())
              pending_fusions_.reserve(1 + 2 * pending_fusions_.size());
            auto before_rows = CaptureTrajectoryPoseRows(before);
            auto after_rows = before_rows;
            for (size_t i = 0; i < after_rows.size(); ++i)
              after_rows[i].pose = corrected_poses[i];
            evidence.emplace(PendingEvidence{proposal->geometry.current,
                                             std::move(before_rows),
                                             std::move(after_rows)});
            if (checkpoint) checkpoint();
          });
    } catch (...) {
      acknowledgement.event.stage = "rejected";
      acknowledgement.event.reason = "owner_commit_failed";
      worker_->Acknowledge(std::move(acknowledgement));
      throw;
    }
    if (!accepted && acknowledgement.event.stage != "rejected") {
      acknowledgement.event.stage = "rejected";
      acknowledgement.event.reason = "frontend_rejected";
    }
    if (accepted) {
      const auto now = Clock::now();
      acknowledgement.event.online_effect_frame = online_effect_frame;
      acknowledgement.event.enqueue_to_apply_ms =
          std::chrono::duration<double, std::milli>(now - proposal->enqueued_at)
              .count();
      acknowledgement.event.proposal_to_apply_ms =
          std::chrono::duration<double, std::milli>(now - proposal->proposed_at)
              .count();
    }
    std::exception_ptr fusion_error;
    if (accepted && defer_fusion_ && !proposal->monocular) {
      pending_fusions_.push_back(
          {std::move(proposal->geometry), proposal->enqueued_at});
      acknowledgement.event.fusion_status = LoopFusionStatus::kDeferred;
    } else if (accepted && !proposal->monocular) {
      try {
        acknowledgement.event.fusion_status = ApplyAsyncLoopFusion(
            proposal->geometry, owner, fusion_, acknowledgement.fusion_snapshot,
            correction_fast_path_, correction_targeted_observers_);
      } catch (...) {
        acknowledgement.event.fusion_status = LoopFusionStatus::kFailed;
        fusion_error = std::current_exception();
      }
    } else if (accepted) {
      // Monocular online correction is geometry-only: remapping landmark IDs
      // here would invalidate the live relocalizer/local-map aliases.
      acknowledgement.event.fusion_status = LoopFusionStatus::kUnchanged;
    }
    acknowledgement.accepted = accepted;
    if (accepted && (!defer_fusion_ || proposal->monocular))
      acknowledgement.event.enqueue_to_ready_ms =
          std::chrono::duration<double, std::milli>(Clock::now() -
                                                    proposal->enqueued_at)
              .count();
    worker_->Acknowledge(std::move(acknowledgement));
    if (accepted) {
      pending_evidence_.push_back(std::move(*evidence));
      ++applied_;
      result.applied = 1;
    }
    if (fusion_error) std::rethrow_exception(fusion_error);
  }
  DeliverEvents(event_handler);
  result.statistics = worker_->Statistics();
  return result;
}

AsyncLoopPumpResult AsyncLoopSession::PumpUntilIdle(
    LocalMappingBackend& owner, Relocalizer& relocalizer,
    const EventHandler& event_handler, const Checkpoint& checkpoint,
    int online_effect_frame) {
  AsyncLoopPumpResult total;
  for (;;) {
    const auto update =
        Pump(owner, relocalizer, event_handler, checkpoint, online_effect_frame);
    total.applied += update.applied;
    total.apply_timing.total_ms += update.apply_timing.total_ms;
    total.apply_timing.prepare_ms += update.apply_timing.prepare_ms;
    total.apply_timing.publish_ms += update.apply_timing.publish_ms;
    total.statistics = update.statistics;
    const auto& state = total.statistics;
    if (!state.processor_active && !state.queue_size && !state.proposal_pending) {
      worker_->ThrowIfFailed();
      return total;
    }
    // Do not join here. The processor can ask for live poses and then
    // submit a correction for the same task before it becomes idle.
    worker_->WaitForActivity(std::chrono::milliseconds(1));
  }
}

void AsyncLoopSession::Drain(LocalMappingBackend& owner,
                             Relocalizer& relocalizer,
                             const EventHandler& event_handler,
                             const Checkpoint& checkpoint) {
  CloseInput();
  while (!worker_->IsFinished()) {
    Pump(owner, relocalizer, event_handler, checkpoint);
    if (!worker_->IsFinished())
      worker_->WaitForActivity(std::chrono::milliseconds(10));
  }
  Pump(owner, relocalizer, event_handler, checkpoint);
  Join();
  ThrowIfFailed();
  for (const auto& pending : pending_fusions_) {
    if (checkpoint) checkpoint();
    LoopEvent event;
    event.reference = pending.geometry.reference;
    event.current = pending.geometry.current;
    event.stage = "fusion-drained";
    event.reason = "deferred_fusion";
    event.match_pixels = pending.geometry.match_pixels;
    std::shared_ptr<const StereoMapFusion> snapshot;
    event.fusion_status = ApplyAsyncLoopFusion(pending.geometry, owner, fusion_,
                                               snapshot, correction_fast_path_,
                                               correction_targeted_observers_);
    event.enqueue_to_ready_ms = ElapsedMilliseconds(pending.enqueued_at);
    WriteEvent(event);
  }
  pending_fusions_.clear();
  WritePendingEvidence();
}

double AsyncLoopSession::DrainAfterSavingFrontendSnapshot(
    const std::filesystem::path& output, LocalMappingBackend& owner,
    Relocalizer& relocalizer, const Matrix3& rectification,
    double frontend_elapsed_ms, const EventHandler& event_handler,
    const Checkpoint& checkpoint) {
  CloseInput(frontend_elapsed_ms);
  WriteTrajectoryFiles(output, "frontend_finished.csv", "frontend_finished.tum",
                       owner.Read().frames, rectification);
  const Clock::time_point drain_started = Clock::now();
  Drain(owner, relocalizer, event_handler, checkpoint);
  return ElapsedMilliseconds(drain_started);
}

void AsyncLoopSession::WritePendingEvidence() {
  for (const auto& evidence : pending_evidence_) {
    const auto loop_output =
        output_ / "loops" / std::to_string(evidence.current);
    WriteTrajectoryFiles(loop_output, "before_graph.csv", "before_graph.tum",
                         evidence.before, rectification_);
    WriteTrajectoryFiles(loop_output, "after_graph.csv", "after_graph.tum",
                         evidence.after, rectification_);
  }
  pending_evidence_.clear();
}

void AsyncLoopSession::CloseInput() {
  CloseInput(ElapsedMilliseconds(started_));
}

void AsyncLoopSession::CloseInput(double frontend_elapsed_ms) {
  if (!frontend_finished_recorded_) {
    frontend_finished_ms_ = frontend_elapsed_ms;
    frontend_finished_recorded_ = true;
  }
  worker_->CloseInput();
}

void AsyncLoopSession::Cancel() noexcept {
  if (worker_) worker_->Cancel();
}

void AsyncLoopSession::Join() {
  if (worker_) worker_->Join();
}

void AsyncLoopSession::ThrowIfFailed() const {
  if (worker_) worker_->ThrowIfFailed();
}

bool AsyncLoopSession::IsFinished() const {
  return !worker_ || worker_->IsFinished();
}

bool AsyncLoopSession::WaitForActivity(std::chrono::milliseconds timeout) {
  return worker_ && worker_->WaitForActivity(timeout);
}

const std::vector<StereoPoseGraphEdge>& AsyncLoopSession::FinalGraphEdges()
    const {
  if (!IsFinished())
    throw std::logic_error("Cannot read loop graph before the worker drains");
  static const std::vector<StereoPoseGraphEdge> empty;
  return backend_ ? backend_->graph().edges() : empty;
}

const std::vector<int>& AsyncLoopSession::FinalGraphKeyframeIds() const {
  if (!IsFinished())
    throw std::logic_error("Cannot read loop graph before the worker drains");
  static const std::vector<int> empty;
  return backend_ ? backend_->graph().keyframe_ids() : empty;
}

AsyncLoopStatistics AsyncLoopSession::Statistics() const {
  return worker_ ? worker_->Statistics() : AsyncLoopStatistics{};
}

void AsyncLoopSession::RecordFrontendFrame(int frame_id, double total_ms,
                                           double enqueue_ms,
                                           const AsyncLoopPumpResult& pump) {
  metrics_->RecordFrontendFrame(
      frame_id, total_ms, enqueue_ms, pump.apply_timing.total_ms,
      pump.apply_timing.prepare_ms, pump.apply_timing.publish_ms, Statistics(),
      applied_, epoch_);
}

void AsyncLoopSession::FinishMetrics(double drain_ms) {
  FinishMetrics(drain_ms, ElapsedMilliseconds(started_));
}

void AsyncLoopSession::FinishMetrics(double drain_ms,
                                     double system_elapsed_ms) {
  metrics_->WriteSummary(Statistics(), applied_, drain_ms,
                         frontend_finished_ms_, system_elapsed_ms,
                         vocabulary_sha256_);
}

void AsyncLoopSession::WriteEvent(const LoopEvent& event) {
  events_ << event.reference << ',' << event.current << ',' << event.stage
          << ',' << event.reason << ',' << event.score << ',' << event.matches
          << ',' << event.inliers << ',' << (event.accepted ? "true" : "false")
          << ',' << event.correction_m << ',' << event.correction_rad << ','
          << event.initial_cost << ',' << event.final_cost << ','
          << event.iterations << ',' << event.iteration_limit << ','
          << FusionStatusLabel(event.fusion_status) << ',';
  if (event.online_effect_frame >= 0) events_ << event.online_effect_frame;
  events_ << ',';
  if (event.enqueue_to_apply_ms >= 0) events_ << event.enqueue_to_apply_ms;
  events_ << ',';
  if (event.proposal_to_apply_ms >= 0) events_ << event.proposal_to_apply_ms;
  events_ << ',';
  if (event.enqueue_to_ready_ms >= 0) events_ << event.enqueue_to_ready_ms;
  events_ << ',';
  if (event.constraint.accepted) events_ << event.constraint.scale;
  events_ << '\n';
  events_.flush();
  if (!events_)
    throw std::runtime_error("Cannot write asynchronous global loop event");
}

void AsyncLoopSession::DeliverEvents(const EventHandler& event_handler) {
  for (const LoopEvent& event : worker_->TakeEvents()) {
    WriteEvent(event);
    if (event_handler) event_handler(event);
  }
}

}  // namespace keyframe
