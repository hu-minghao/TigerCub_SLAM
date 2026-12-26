#include "tiger_vslam/local_mapping_worker.h"

#include <algorithm>
#include <future>
#include <stdexcept>
#include <utility>

#include "tiger_vslam/bundle_worker.h"
#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/euroc_pipeline_updates.h"
#include "tiger_vslam/keyframe_event_stream.h"
#include "tiger_vslam/keyframe_lifecycle.h"
#include "tiger_vslam/keyframe_observation_archive.h"
#include "tiger_vslam/local_ba_controller.h"
#include "tiger_vslam/local_ba_scheduler.h"
#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/local_multiview_refinement.h"
#include "tiger_vslam/online_odometry.h"
#include "tiger_vslam/online_vislam.h"
#include "tiger_vslam/runtime_cancellation.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/stereo_pipeline_config.h"
#include "tiger_vslam/stereo_triangulation.h"

namespace keyframe {
namespace {
std::shared_ptr<const DisplayMapSample> CaptureDisplayMap(
    const LocalMapReadView& map, const LocalMappingBackend& owner) {
  const auto started = std::chrono::steady_clock::now();
  constexpr size_t kTrajectorySamples = 2048;
  constexpr size_t kRecentPoses = 120;
  constexpr size_t kAssociationFrames = 8;
  constexpr size_t kAssociationPoints = 256;
  auto sample = std::make_shared<DisplayMapSample>();
  const size_t tail = map.frames.size() - std::min(map.frames.size(), kRecentPoses);
  const size_t stride = std::max(size_t{1},
                                 (tail + kTrajectorySamples - 1) / kTrajectorySamples);
  auto key = map.keyframes.end() - std::min(map.keyframes.size(), kAssociationFrames);
  std::vector<size_t> ids;
  for (size_t i = 0; i < tail; i += stride) ids.push_back(i);
  for (size_t i = tail; i < map.frames.size(); ++i) ids.push_back(i);
  ids.insert(ids.end(), key, map.keyframes.end());
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  sample->frames.reserve(ids.size());
  for (const size_t id : ids) {
    const auto& frame = map.frames[id];
    if (frame.status == "placeholder") continue;
    StereoFrame display;
    display.id = frame.id;
    display.timestamp = frame.timestamp;
    display.pose = frame.pose;
    display.keyframe = frame.keyframe;
    if (key != map.keyframes.end() && frame.id == *key) {
      sample->keyframe_slots.push_back(static_cast<int>(sample->frames.size()));
      const size_t observations = std::min(frame.observations.size(), kAssociationPoints);
      for (size_t i = 0; i < observations; ++i)
        display.observations.push_back({frame.observations[i].point, {}});
      ++key;
    }
    sample->frames.push_back(std::move(display));
  }
  sample->landmarks = owner.SampleLandmarksForDisplay(768, 64);
  sample->capture_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - started).count();
  return sample;
}
}  // namespace

struct LocalMappingWorker::LandmarkCreation {
  struct Result {
    int keyframe;
    std::vector<CrossKeyframeMatch> lk, orb;
    cv::Mat gray;
    std::vector<cv::Point2f> deferred;
    size_t lk_matches, orb_matches;
    double elapsed_ms;
  };
  std::future<Result> pending;
  std::deque<Result> ready;
  std::optional<int64_t> last_launch_ns;
  int launched_frame = -1;
  std::ofstream log;

  void Collect(bool drain) {
    if (!pending.valid() ||
        (!drain && pending.wait_for(std::chrono::seconds(0)) !=
                       std::future_status::ready))
      return;
    auto result = pending.get();
    if (result.lk.empty() && result.orb.empty()) {
      log << result.keyframe << ",-1,no_points," << result.elapsed_ms << ','
          << result.lk_matches << ',' << result.orb_matches << ",0,0,0\n";
    } else {
      ready.push_back(std::move(result));
    }
  }
};

void LocalMappingWorker::LaunchLandmarkCreation(
    const CrossKeyframeTracker& tracker, const cv::Mat& image,
    const cv::Mat& mask, const OnlineVislam* vi) {
  if (!landmark_creation_) {
    landmark_creation_ = std::make_unique<LandmarkCreation>();
    auto& log = landmark_creation_->log;
    log.open(output_ / "landmark_creation.csv");
    if (!log) throw std::runtime_error("Cannot open landmark creation log");
    log << "keyframe,applied_frame,status,compute_ms,lk_matches,orb_matches,"
           "lk_created,orb_created,cross_created_near_weak_stereo\n";
  }
  auto& creation = *landmark_creation_;
  const auto map = backend_->Read();
  const int frame = map.frames.back().id;
  const bool fisheye_vi = vi && vi->RealtimeFisheye();
  const bool behind = fisheye_vi && vi->Behind();
  const auto timestamp = map.frames.back().timestamp;
  // Remember() already retained this host. Limit only new searches while
  // catching up. Existing delayed results still go through normal validation.
  if (behind && creation.last_launch_ns &&
      timestamp - *creation.last_launch_ns < 150000000 &&
      map.frames.back().observations.size() >= 40) {
    creation.log << frame << ",-1,catch_up,0,0,0,0,0,0\n";
    return;
  }
  if (creation.pending.valid() || creation.ready.size() >= 2) {
    creation.log << frame << ",-1,busy,0,0,0,0,0,0\n";
    return;
  }
  auto lease = budget_ ? budget_->TryReserve() : BackgroundBudget::Lease{};
  if (budget_ && !lease) {
    creation.log << frame << ",-1,budget_busy,0,0,0,0,0,0\n";
    return;
  }
  auto work = tracker.CaptureWork(map.frames.back(), map.frames, map.points);
  if (work.frames.size() < 3) return;
  creation.last_launch_ns = timestamp;
  creation.launched_frame = frame;
  // ORB is a fallback on KB4. Never read the live VI state on the worker.
  const size_t orb_threshold = !fisheye_vi ? kCrossKeyframeBirthLimit
                                           : (behind ? 1 : 3);
  creation.pending = std::async(
      std::launch::async,
      [work = std::move(work), gray = image.clone(),
       current_mask = mask.clone(), frame, factory = factory_,
       deferred = backend_->DeferredStereoPixels(),
       orb_threshold, reservation = std::move(lease)]() mutable {
        // A future can retain its callable past completion.
        auto active = std::move(reservation);
        const auto started = std::chrono::steady_clock::now();
        auto& current = work.frames.back();
        auto lk = work.tracker.Propose(gray, current, work.frames, work.points,
                                       *factory, deferred, work.candidates,
                                       current_mask);
        for (const auto& match : lk) {
          work.frames[match.host].observations.push_back(
              {-1, match.host_pixel});
          work.frames[match.support_frame].observations.push_back(
              {-1, match.support_pixel});
          current.observations.push_back({-1, match.current_pixel});
        }
        std::vector<CrossKeyframeMatch> orb;
        if (lk.size() < orb_threshold)
          orb = work.tracker.ProposeOrb(
              gray, current, work.frames, work.points, *factory,
              kCrossKeyframeBirthLimit - lk.size(), deferred, current_mask);
        for (auto* batch : {&lk, &orb})
          for (auto& match : *batch) {
            match.host = work.frame_ids.at(match.host);
            match.support_frame = work.frame_ids.at(match.support_frame);
          }
        const double elapsed = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - started)
                                   .count();
        return LandmarkCreation::Result{frame,
                                        std::move(lk),
                                        std::move(orb),
                                        std::move(gray),
                                        std::move(deferred),
                                        work.tracker.statistics().matched,
                                        work.tracker.orb_statistics().matched,
                                        elapsed};
      });
}

void LocalMappingWorker::ApplyLandmarkCreation(bool drain) {
  if (!landmark_creation_) return;
  auto& creation = *landmark_creation_;
  // Creation runs on an immutable snapshot. The next offline transaction
  // observes these validated matches even when the host is under load.
  // A GNSS solve or a slow renderer can otherwise decide which host is
  // visible to tracking. Give the worker two exposures to overlap search,
  // then observe that exact transaction, independent of completion order.
  if (!drain && config_.deterministic_vi_replay && creation.pending.valid() &&
      backend_->CurrentToken().reference_frame < creation.launched_frame + 2)
    return;
  creation.Collect(drain || config_.deterministic_vi_replay ||
                   SynchronizeReplayMapping(config_, hooks_));
  if (creation.ready.empty()) return;
  if (!drain) {
    const auto load = local_ba_->Load();
    if (load && !load->submission_available) return;
  }
  do {
    auto result = std::move(creation.ready.front());
    creation.ready.pop_front();
    const size_t first = backend_->Read().points.size();
    const auto lk = backend_->CommitCrossKeyframeLandmarks(
        backend_->CurrentToken(), result.lk, result.keyframe);
    const auto orb = backend_->CommitCrossKeyframeLandmarks(
        backend_->CurrentToken(), result.orb, result.keyframe);
    size_t rescued = 0;
    if (lk + orb) {
      const auto& source = backend_->Read().frames.at(result.keyframe);
      StereoFrame added;
      added.id = source.id;
      added.pose = source.pose;
      for (const auto& observation : source.observations) {
        if (observation.point < 0 ||
            static_cast<size_t>(observation.point) < first)
          continue;
        added.observations.push_back(observation);
        rescued += std::any_of(result.deferred.begin(), result.deferred.end(),
                               [&](auto weak) {
                                 const auto delta = observation.pixel - weak;
                                 return delta.dot(delta) <= 25;
                               });
      }
      if (relocalizer_) relocalizer_->Remember(result.gray, added, true);
    }
    creation.log << result.keyframe << ','
                 << backend_->CurrentToken().reference_frame << ','
                 << (lk || orb ? "applied" : "no_points") << ','
                 << result.elapsed_ms << ',' << result.lk_matches << ','
                 << result.orb_matches << ',' << lk << ',' << orb << ','
                 << rescued << '\n';
  } while (drain && !creation.ready.empty());
  if (drain) creation.log.flush();
  if (!creation.log)
    throw std::runtime_error("Cannot write landmark creation log");
}

void LocalMappingWorker::DrainLandmarkCreation() {
  CheckOwner();
  ApplyLandmarkCreation(true);
  if (landmark_creation_) landmark_creation_->log.flush();
}

LocalMappingWorker::LocalMappingWorker(
    Camera camera, const StereoConfig& config, SessionId session,
    std::shared_ptr<const StereoFactorFactory> factory,
    std::filesystem::path output, LocalMappingWorkerMode mode,
    const StereoSequence* reader, std::filesystem::path, PipelineHooks hooks,
    Relocalizer* relocalizer, FrontendTelemetry* telemetry)
    : mode_(mode),
      camera_(camera),
      config_(config),
      session_(session),
      factory_(std::move(factory)),
      output_(std::move(output)),
      reader_(reader),
      hooks_(std::move(hooks)),
      relocalizer_(relocalizer),
      telemetry_(telemetry),
      messages_(2) {
  if (mode_ == LocalMappingWorkerMode::kOwnerThread) {
    {
      std::lock_guard<std::mutex> lock(owner_mutex_);
      owner_ = std::this_thread::get_id();
    }
    Construct();
  } else {
    thread_ = std::thread([this] { Loop(); });
  }
}
LocalMappingWorker::~LocalMappingWorker() {
  if (mode_ == LocalMappingWorkerMode::kDedicatedThread && thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(result_mutex_);
      results_closed_ = true;
    }
    result_space_.notify_all();
    Submit(ShutdownMessage{});
    messages_.Close();
    thread_.join();
  }
}

void LocalMappingWorker::Construct() {
  // Only visual mapping fuses landmarks into the live map here. VISLAM
  // owns its metric graph separately, after gravity initialization.
  const bool has_loop = reader_ && !config_.online_vislam &&
                        ResolveLoopModel(config_) != LoopModel::kOff;
  const bool loop_fusion = has_loop && !config_.monocular;
  if (config_.reclaim_retired_payloads)
    retired_observation_archive_ =
        CreateKeyframeObservationArchive(output_ / "retired_keyframes");
  backend_ = std::make_unique<LocalMappingBackend>(camera_, config_, session_,
                                                   factory_, loop_fusion);
  if (config_.online_vislam) budget_ = std::make_shared<BackgroundBudget>();
  local_ba_ = std::make_unique<LocalBaController>(camera_, config_, factory_,
                                                   output_, budget_);
  if (config_.keyframe_lifecycle_evaluation)
    lifecycle_ = std::make_unique<KeyframeLifecycleEvaluator>(
        output_, static_cast<size_t>(std::max(0, config_.ba_window)),
        config_.local_ba_budget.fixed_frames,
        static_cast<size_t>(config_.tracking_budget.max_observations), 64, 8,
        camera_.baseline > 0 ? camera_.baseline : .05,
        config_.keyframe_lifecycle_apply_tracking &&
            !config_.keyframe_lifecycle_apply_local_ba);
  if (has_loop) {
    if (!relocalizer_)
      throw std::invalid_argument("Async loop closure requires relocalizer");
    async_session_ = std::make_unique<AsyncLoopSession>(
        camera_, config_, *reader_, output_, config_.profile_frontend,
        reader_->rectification(), budget_);
  }
}

void LocalMappingWorker::CheckOwner() const {
  std::thread::id owner;
  {
    std::lock_guard<std::mutex> lock(owner_mutex_);
    owner = owner_;
  }
  if (std::this_thread::get_id() != owner)
    throw std::logic_error("Local mapping worker accessed off owner thread");
}

void LocalMappingWorker::PushResult(LocalMappingResult result) {
  {
    std::unique_lock<std::mutex> lock(result_mutex_);
    result_space_.wait(lock, [&] {
      return results_closed_ || results_.size() < result_capacity_;
    });
    if (results_closed_) return;
    results_.push_back(std::move(result));
  }
  result_ready_.notify_all();
}

LocalMappingSubmit LocalMappingWorker::Submit(LocalMappingMessage message) {
  if (mode_ != LocalMappingWorkerMode::kDedicatedThread)
    throw std::logic_error(
        "Local mapping messages require the dedicated-thread mode");
  return messages_.TryPush(std::move(message));
}

std::optional<LocalMappingResult> LocalMappingWorker::TryTakeResult() {
  if (mode_ != LocalMappingWorkerMode::kDedicatedThread)
    throw std::logic_error(
        "Local mapping results require the dedicated-thread mode");
  std::lock_guard<std::mutex> lock(result_mutex_);
  if (results_.empty()) return std::nullopt;
  auto result = std::move(results_.front());
  results_.pop_front();
  result_space_.notify_one();
  return result;
}

std::optional<LocalMappingResult> LocalMappingWorker::WaitResult() {
  if (mode_ != LocalMappingWorkerMode::kDedicatedThread)
    throw std::logic_error(
        "Local mapping results require the dedicated-thread mode");
  std::unique_lock<std::mutex> lock(result_mutex_);
  result_ready_.wait(lock, [&] { return stopped_ || !results_.empty(); });
  if (results_.empty()) return std::nullopt;
  auto result = std::move(results_.front());
  results_.pop_front();
  result_space_.notify_one();
  return result;
}

size_t LocalMappingWorker::ResultQueueSize() const {
  std::lock_guard<std::mutex> lock(result_mutex_);
  return results_.size();
}

void LocalMappingWorker::OpenKeyframeEvents(
    const std::filesystem::path& output,
    std::function<void(const KeyframeEvent&)> consumer) {
  CheckOwner();
  keyframe_events_ = std::make_unique<KeyframeEventStream>(*backend_, output,
                                                           std::move(consumer));
}

KeyframeEventStream* LocalMappingWorker::keyframe_events() {
  CheckOwner();
  return keyframe_events_.get();
}

void LocalMappingWorker::Run(
    const std::function<void(LocalMappingBackend&)>& operation) {
  if (mode_ == LocalMappingWorkerMode::kOwnerThread) {
    CheckOwner();
    operation(*backend_);
    return;
  }
  if (Submit(RunMessage{operation}) != LocalMappingSubmit::kAccepted)
    throw std::runtime_error("Local mapping worker is not accepting work");
  const auto result = WaitResult();
  if (!result) throw std::runtime_error("Local mapping worker stopped");
  if (std::holds_alternative<CancelledResult>(*result)) throw Cancelled{};
  if (const auto* failure = std::get_if<FailureResult>(&*result))
    failure->Rethrow();
  if (!std::holds_alternative<RunResult>(*result))
    throw std::logic_error("Unexpected local mapping result for Run");
}

void LocalMappingWorker::Loop() {
  {
    std::lock_guard<std::mutex> lock(owner_mutex_);
    owner_ = std::this_thread::get_id();
  }
  const auto cancel_pending = [&](const char* reason) {
    messages_.Close();
    try {
      if (keyframe_events_)
        keyframe_events_->CancelPending(reason);
      else if (backend_)
        backend_->CancelPending(reason);
    } catch (...) {
      // Preserve the original worker failure if cleanup also fails.
    }
  };
  try {
    Construct();
    PushResult(ReadyResult{
        backend_->CurrentToken(),
        backend_->CaptureSnapshot(SnapshotRequirements{}, TrackingBudget{})});
    const auto handle_proposal = [&](KeyframeProposal proposal) {
      auto admission = backend_->Admit(std::move(proposal));
      if (admission.stage != KeyframeStage::kAccepted || !admission.ticket) {
        PushResult(
            FailureResult{"keyframe admission rejected: " + admission.reason});
        return;
      }
      const auto& frame = backend_->Process(*admission.ticket);
      PushResult(CommitResult{frame.id, frame.keyframe, false,
                              backend_->CurrentToken()});
    };
    // Only scalar publication metadata and owned values survive a handoff.
    // The caller's frame callbacks are never retained as continuations.
    std::optional<CommitResult> pending;
    bool capture_points = false, capture_display = false;
    const auto publish = [&](CommitResult result, bool points, bool display) {
      result.correction.epoch = global_epoch_;
      result.correction.applied = global_epoch_ != frame_start_epoch_;
      result.correction.global_loop_closures = last_async_pump_.applied;
      const auto map = backend_->Read();
      const auto& frame = map.frames.at(result.frame);
      if (config_.online_vislam) {
        result.committed = frame;
        if (points) result.points = map.points;
      }
      result.token = backend_->CurrentToken();
      // VI refines the live state in a common gravity frame. Re-anchoring
      // every local solve would integrate the errors of all first estimates.
      // ApplyOnlineCorrectionAtBoundary already rebases global loop changes.
      result.odometry_pose = config_.online_vislam
          ? odometry_bridge_.Pose(frame.pose)
          : odometry_bridge_.Publish(map.frames, result.frame,
                                     result.token.geometry_generation);
      // The VI caller can resolve the accepted rig only after Finish().
      if (reader_ && !config_.online_vislam)
        result.online_pose = MakeOnlinePoseSample(
            frame, result.odometry_pose, reader_->model()->bodyFromLeft(),
            result.token, result.correction.epoch);
      result.enqueue_ms = result.keyframe ? last_enqueue_ms_ : 0;
      result.published_row = CaptureTrajectoryPoseRow(frame);
      result.point_count = map.points.size();
      result.keyframe_count = map.keyframes.size();
      if (display) result.display_map = CaptureDisplayMap(map, *backend_);
      PushResult(std::move(result));
    };
    LocalMappingMessage message;
    while (messages_.WaitPop(message)) {
      bool stop = false;
      if (pending && !std::holds_alternative<CompleteVislamMessage>(message) &&
          !std::holds_alternative<ShutdownMessage>(message) &&
          !std::holds_alternative<AsyncFrameMessage>(message))
        throw std::logic_error("VI transaction awaiting completion");
      if (auto* m = std::get_if<CompleteVislamMessage>(&message)) {
        if (!pending || pending->frame != m->frame ||
            pending->request_id != m->request_id || !m->install)
          throw std::logic_error("Unmatched VI completion");
        m->install(*backend_);
        publish(std::move(*pending), capture_points, capture_display);
        pending.reset();
      } else if (auto* m = std::get_if<InitializeMessage>(&message))
        handle_proposal(std::move(m->proposal));
      else if (auto* m = std::get_if<KeyframeMessage>(&message))
        handle_proposal(std::move(m->proposal));
      else if (auto* m = std::get_if<OrdinaryMessage>(&message)) {
        const auto& frame =
            backend_->CommitOrdinary(std::move(m->frame), m->source);
        PushResult(
            CommitResult{frame.id, false, false, backend_->CurrentToken()});
      } else if (auto* m = std::get_if<SnapshotMessage>(&message)) {
        const SnapshotRequirements requirements =
            m->requirements ? *m->requirements : SnapshotRequirements{};
        PushResult(SnapshotResult{backend_->CaptureSnapshot(
            requirements, m->budget, m->canonicalize)});
      } else if (auto* m = std::get_if<PrepareSnapshotMessage>(&message)) {
        if (m->wait_for_local_ba) local_ba_->WaitUntilIdle();
        if (m->drain_local_ba && local_ba_->background()) {
          const auto feedback = local_ba_->ApplyFeedback(*backend_);
          if (m->on_feedback) m->on_feedback(feedback);
        }
        // Install completed work against current poses before freezing the
        // pixels shared by tracking and VI. Never admit it mid-transaction.
        ApplyLandmarkCreation();
        local_ba_->Flush();
        const SnapshotRequirements requirements =
            m->requirements ? *m->requirements : SnapshotRequirements{};
        auto canonicalize = m->canonicalize;
        if (async_session_) {
          auto downstream = std::move(canonicalize);
          canonicalize = [this, downstream = std::move(downstream)](int point) {
            point = async_session_->fusion().Representative(point);
            return downstream ? downstream(point) : point;
          };
        }
        const auto map = backend_->Read();
        std::optional<StereoFrame> last_keyframe;
        if (!map.keyframes.empty())
          last_keyframe = map.frames[map.keyframes.back()];
        PushResult(SnapshotResult{
            backend_->CaptureSnapshot(requirements, m->budget, canonicalize),
            std::move(last_keyframe), backend_->Resources(), m->request_id});
      } else if (auto* m = std::get_if<CommitFrameMessage>(&message)) {
        if (m->defer_for_vislam && (!config_.online_vislam || !m->request_id))
          throw std::logic_error("Invalid deferred VI transaction");
        if (m->keyframe && m->prepare_keyframe &&
            !m->prepare_keyframe(*m->keyframe))
          m->keyframe.reset();
        if (telemetry_ && !m->commit) {
          const int frame =
              m->keyframe ? m->keyframe->frame.id : m->ordinary.id;
          RefreshBackendLoad(*backend_, local_ba_.get(), config_, *telemetry_,
                             frame, "before_admission");
        }
        // The previous reference still owns its history job here. After
        // append, its ownership proof expires. Only accept a late VI job
        // when it cannot move any tracked XYZ or active navigation pose.
        if (local_ba_->background() &&
            (!config_.online_vislam || local_ba_->PoseOnlyHistory())) {
          const auto feedback = local_ba_->ApplyFeedback(*backend_);
          if (m->on_feedback) m->on_feedback(feedback);
        }
        const size_t old_before = backend_->OldSnapshotCommits();
        const size_t point_count_before = backend_->Read().points.size();
        int frame_id = -1;
        bool keyframe = false;
        bool committed = false;
        bool fell_back = false;
        StereoFrame committed_frame;
        if (m->commit) {
          const auto result = m->commit(*backend_);
          frame_id = result.frame.id;
          keyframe = result.frame.keyframe;
          committed_frame = result.frame;
          committed = true;
        } else if (m->keyframe) {
          auto admission = backend_->Admit(std::move(*m->keyframe), true);
          if (keyframe_events_) keyframe_events_->Flush();
          if (admission.stage == KeyframeStage::kAccepted && admission.ticket) {
            if (m->after_admission) m->after_admission();
            try {
              const auto& frame = backend_->Process(*admission.ticket);
              frame_id = frame.id;
              keyframe = true;
              committed_frame = frame;
              committed = true;
            } catch (const InsufficientKeyframeSupport&) {
              if (!m->fallback_eligible) throw;
              const auto& frame = backend_->CommitOrdinary(
                  std::move(m->ordinary), m->source, true);
              frame_id = frame.id;
              committed_frame = frame;
              fell_back = true;
              committed = true;
            }
            if (keyframe_events_) keyframe_events_->Flush();
          } else {
            PushResult(FailureResult{"keyframe admission rejected: " +
                                     admission.reason});
          }
        } else {
          const auto& frame =
              backend_->CommitOrdinary(std::move(m->ordinary), m->source, true);
          frame_id = frame.id;
          committed_frame = frame;
          committed = true;
          if (keyframe_events_) keyframe_events_->Flush();
        }
        if (committed) {
          const bool old_snapshot = backend_->OldSnapshotCommits() > old_before;
          std::vector<Landmark> points;
          if (m->capture_points && !config_.online_vislam)
            points = backend_->Read().points;
          if (m->after_commit) m->after_commit(*backend_);
          CommitResult result;
          result.frame = frame_id;
          result.keyframe = keyframe;
          result.old_snapshot = old_snapshot;
          result.committed = std::move(committed_frame);
          result.points = std::move(points);
          result.fell_back = fell_back;
          result.point_count_before = point_count_before;
          result.request_id = m->request_id;
          if (m->defer_for_vislam) {
            pending.emplace(std::move(result));
            capture_display = m->capture_display_map;
            capture_points = m->capture_points;
            PushResult(VislamPreparedResult{frame_id, m->request_id});
          } else {
            publish(std::move(result), m->capture_points,
                    m->capture_display_map);
          }
        }
      } else if (auto* m = std::get_if<BoundaryMessage>(&message)) {
        if (!telemetry_)
          throw std::logic_error("Boundary message requires telemetry");
        frame_start_epoch_ = global_epoch_;
        frame_start_id_ = m->frame;
        ApplyBoundary(m->frame, *telemetry_);
        PushResult(RunResult{});
      } else if (auto* m = std::get_if<AsyncFrameMessage>(&message)) {
        // Telemetry must not add a round-trip wait after frame publication.
        RecordAsyncFrontendFrame(m->frame, m->total_ms);
      } else if (auto* m = std::get_if<ReadMapMessage>(&message)) {
        const auto map = backend_->Read();
        MapReadResult result;
        result.frame_count = map.frames.size();
        result.point_count = map.points.size();
        if (m->frames) result.frames = map.frames;
        if (m->poses) result.poses = CaptureTrajectoryPoseRows(map.frames);
        if (m->points) result.points = map.points;
        if (m->landmark_display)
          result.landmark_display = backend_->SampleLandmarksForDisplay();
        if (m->keyframes) result.keyframes = map.keyframes;
        if (m->aliases) result.aliases = backend_->LocalLandmarkAliases();
        if (m->last_frame && !map.frames.empty())
          result.last_frame = map.frames.back();
        if (m->previous_keyframe && map.keyframes.size() > 1)
          result.previous_keyframe =
              map.frames[map.keyframes[map.keyframes.size() - 2]];
        result.request_id = m->request_id;
        PushResult(std::move(result));
      } else if (auto* m = std::get_if<RunMessage>(&message)) {
        m->operation(*backend_);
        PushResult(RunResult{});
      } else if (std::holds_alternative<DrainMessage>(message)) {
        const auto feedback = local_ba_->Drain(*backend_);
        DrainLandmarkCreation();
        if (telemetry_) {
          if (feedback.applied_previous) telemetry_->AddBundle(feedback.timing);
          telemetry_->RecordLocalBundle(
              backend_->CurrentToken().reference_frame, "drain", feedback);
        }
        if (keyframe_events_) keyframe_events_->Flush();
        PushResult(DrainedResult{});
      } else if (std::holds_alternative<ShutdownMessage>(message)) {
        PushResult(DrainedResult{});
        stop = true;
      }
      if (stop) break;
    }
  } catch (const Cancelled&) {
    cancel_pending("cancelled");
    PushResult(CancelledResult{});
  } catch (const std::exception& error) {
    cancel_pending(error.what());
    PushResult(FailureResult{error.what(), std::current_exception()});
  } catch (...) {
    cancel_pending("Non-standard local mapping worker exception");
    PushResult(FailureResult{"Non-standard local mapping worker exception"});
  }
  keyframe_events_.reset();
  lifecycle_.reset();
  async_session_.reset();
  local_ba_.reset();
  backend_.reset();
  {
    std::lock_guard<std::mutex> lock(result_mutex_);
    stopped_ = true;
  }
  result_ready_.notify_all();
}

LocalMappingBackend& LocalMappingWorker::backend() {
  CheckOwner();
  return *backend_;
}

LocalBaController& LocalMappingWorker::local_ba() {
  CheckOwner();
  return *local_ba_;
}

AsyncLoopSession* LocalMappingWorker::async_session() {
  CheckOwner();
  return async_session_.get();
}

AsyncLoopPumpResult LocalMappingWorker::ApplyBoundary(
    int frame, FrontendTelemetry& telemetry) {
  CheckOwner();
  AsyncLoopPumpResult pump;
  if (async_session_)
    ApplyOnlineCorrectionAtBoundary(
        odometry_bridge_, backend_->Read().frames,
        PreviousPublishedFrameIndex(frame), global_epoch_,
        [&]() -> std::optional<uint64_t> {
          pump = telemetry.Measure(FrontendStage::kMapUpdate, [&] {
            if (SynchronizeReplayMapping(config_, hooks_))
              return async_session_->PumpUntilIdle(
                  *backend_, *relocalizer_, hooks_.loop,
                  hooks_.cancel_checkpoint, frame);
            return async_session_->Pump(*backend_, *relocalizer_, hooks_.loop,
                                        hooks_.cancel_checkpoint, frame);
          });
          if (!pump.applied) return std::nullopt;
          return async_session_->epoch();
        });
  local_ba_->ApplyBoundary(*backend_, frame, telemetry);
  RefreshBackendLoad(*backend_, local_ba_.get(), config_, telemetry, frame,
                     "after_boundary");
  last_async_pump_ = pump;
  return pump;
}

void LocalMappingWorker::RecordAsyncFrontendFrame(int frame, double total_ms) {
  CheckOwner();
  if (async_session_)
    async_session_->RecordFrontendFrame(frame, total_ms, last_enqueue_ms_,
                                        last_async_pump_);
}

const KeyframeLifecycleStatistics&
LocalMappingWorker::keyframe_lifecycle_statistics() const {
  CheckOwner();
  static const KeyframeLifecycleStatistics empty;
  return lifecycle_ ? lifecycle_->statistics() : empty;
}
namespace {
void UpdateLandmarks(const EurocPipelineUpdates& c, const StereoImages& images,
                     int keyframe, bool bundle_busy, bool async_creation) {
  CrossKeyframeStatistics cross_stats, orb_stats, link_stats;
  size_t created = 0, orb_created = 0, linked = 0;
  const auto& deferred = c.backend.DeferredStereoPixels();
  const auto& candidates = c.backend.TemporalCandidates(keyframe);
  const auto first_new_point = c.backend.Read().points.size();
  const bool create_landmarks =
      c.config.cross_keyframe_landmarks.value_or(false);
  if (c.config.cross_keyframe_association) {
    const auto token = c.backend.CurrentToken();
    const auto map = c.backend.Read();
    const auto links = c.cross_keyframe->ProposeLinks(
        images.left, map.frames.back(), map.frames, map.points, *c.factory,
        images.left_mask);
    link_stats = c.cross_keyframe->link_statistics();
    if (!links.empty())
      linked = c.backend.CommitCrossKeyframeLinks(token, links);
  }
  if (create_landmarks && !bundle_busy && !async_creation) {
    const auto token = c.backend.CurrentToken();
    const auto map = c.backend.Read();
    const auto matches =
        c.cross_keyframe->Propose(images.left, map.frames.back(), map.frames,
                                  map.points, *c.factory, deferred, candidates,
                                  images.left_mask);
    cross_stats = c.cross_keyframe->statistics();
    if (!matches.empty())
      created = c.backend.CommitCrossKeyframeLandmarks(token, matches);
    if (created < kCrossKeyframeBirthLimit) {
      const auto remaining = kCrossKeyframeBirthLimit - created;
      const auto updated = c.backend.Read();
      const auto orb_matches = c.cross_keyframe->ProposeOrb(
          images.left, updated.frames.back(), updated.frames, updated.points,
          *c.factory, remaining, deferred, images.left_mask);
      orb_stats = c.cross_keyframe->orb_statistics();
      if (!orb_matches.empty())
        orb_created = c.backend.CommitCrossKeyframeLandmarks(
            c.backend.CurrentToken(), orb_matches);
    }
  }
  LocalMultiviewStatistics multiview;
  if (c.config.model_multiview) {
    multiview = c.backend.RefineLocalLandmarks(c.backend.CurrentToken(),
                                               *c.model_multiview_cursor);
    *c.model_multiview_cursor = multiview.next_cursor;
  }
  if (c.cross_keyframe)
    c.cross_keyframe->Remember(images.left, c.backend.Read().frames.back(),
                               deferred, async_creation, candidates,
                               images.left_mask);
  size_t near_weak_stereo = 0;
  if (!deferred.empty() && created + orb_created > 0) {
    for (const auto& o : c.backend.Read().frames.back().observations) {
      if (o.point < 0 || static_cast<size_t>(o.point) < first_new_point)
        continue;
      near_weak_stereo +=
          std::any_of(deferred.begin(), deferred.end(), [&](cv::Point2f pixel) {
            const auto delta = o.pixel - pixel;
            return delta.dot(delta) <= 25;
          });
    }
  }
  auto& out = *c.landmark_maintenance;
  out << keyframe << ',' << cross_stats.candidate_hosts << ','
      << cross_stats.neighborhood_scans << ',' << cross_stats.attempted << ','
      << cross_stats.matched << ',' << cross_stats.triangulated << ','
      << created + orb_created << ',' << cross_stats.host_cursor << ','
      << cross_stats.budget_exhausted << ',' << link_stats.candidate_hosts
      << ',' << link_stats.neighborhood_scans << ',' << link_stats.point_scans
      << ',' << link_stats.attempted << ',' << link_stats.matched << ','
      << linked << ',' << link_stats.host_cursor << ','
      << link_stats.budget_exhausted << ',' << multiview.candidate_frames << ','
      << multiview.neighborhood_scans << ',' << multiview.observation_scans
      << ',' << multiview.candidates << ',' << multiview.refined << ','
      << multiview.next_cursor << ',' << multiview.budget_exhausted << ','
      << cross_stats.support_attempted << ',' << cross_stats.support_inliers
      << ',' << (create_landmarks && bundle_busy) << ',' << deferred.size()
      << ',' << created << ',' << orb_stats.attempted << ','
      << orb_stats.matched << ',' << orb_stats.triangulated << ','
      << orb_stats.support_inliers << ',' << orb_created << ','
      << near_weak_stereo << '\n';
  if (!out) throw std::runtime_error("Cannot write landmark maintenance log");
}
}  // namespace

void LocalMappingWorker::RunCommittedFrame(const EurocPipelineUpdates& c,
                                           const StereoImages& images) {
  CheckOwner();
  // The formal map owner and the single local-BA schedule owner are this
  // worker.
  if (&c.backend != &backend())
    throw std::logic_error(
        "Local mapping cycle does not match worker map ownership");

  using Stage = FrontendStage;
  const int id = c.backend.CurrentToken().reference_frame;
  const bool keyframe = c.backend.Read().frames.back().keyframe;
  // M3 maintenance changes geometry_generation. Consume any finished local BA
  // result first, otherwise the next maintenance commit makes it stale and the
  // local optimization is silently discarded.
  if (!c.vislam && keyframe && c.local_ba && c.local_ba->background() &&
      c.landmark_maintenance) {
    const auto applied = c.telemetry.Measure(
        Stage::kLocalBa, [&] { return c.local_ba->ApplyFeedback(c.backend); });
    if (applied.applied_previous) c.telemetry.AddBundle(applied.timing);
    c.telemetry.RecordLocalBundle(id, "before_maintenance", applied);
  }
  const bool async_creation =
      keyframe && c.landmark_maintenance &&
      mode_ == LocalMappingWorkerMode::kDedicatedThread &&
      c.config.cross_keyframe_landmarks.value_or(false);
  if (!c.vislam) ApplyLandmarkCreation();
  if (keyframe && c.landmark_maintenance) {
    const auto load = c.local_ba ? c.local_ba->Load() : std::nullopt;
    // A birth also changes older keyframe observations. Leave an in-flight
    // local solve alone and retain this image for the next creation attempt.
    const bool bundle_busy = load && !load->submission_available;
    c.telemetry.Measure(Stage::kTriangulation, [&] {
      UpdateLandmarks(c, images, id, bundle_busy, async_creation);
    });
  }
  c.tracker.RememberTrackingCaches(images, c.backend.Read().frames.back(),
                                   c.telemetry);
  if (keyframe && c.config.multiview_triangulation)
    c.backend.ApplyLegacyUpdate(
        "multiview triangulation", [&](LocalMapWriteView map) {
          return c.telemetry.Measure(Stage::kTriangulation, [&] {
            return Retriangulate(
                c.reader.camera(), map.frames, map.points,
                std::max(0, id - c.config.ba_window * c.config.keyframe_gap));
          });
        });
  // Only before metric alignment, refine two-view depths and keyframe
  // rotations with the existing visual solver. Finish on the map owner
  // before capturing the VI input so no visual job outlives the switch.
  if (c.vislam && c.config.monocular && keyframe && c.local_ba &&
      !c.vislam->GravityFromMap()) {
    auto visual = c.config;
    visual.online_vislam.reset();
    c.local_ba->ScheduleKeyframe(c.backend, c.tracker.optimizer(),
                                c.joint_optimizer, visual, c.hooks, true,
                                id, c.telemetry);
  }
  if (c.vislam && id > 0) {
    c.telemetry.Measure(Stage::kLocalBa,
                        [&] { c.vislam->Prepare(c.backend); });
    if (mode_ == LocalMappingWorkerMode::kDedicatedThread) return;
    // The inline owner has no message queue to resume the transaction.
    c.telemetry.Measure(Stage::kLocalBa, [&] {
      c.vislam->Solve(c.hooks.cancel_checkpoint);
      c.vislam->Commit(c.backend, &odometry_bridge_);
      c.vislam->Finish();
    });
  }
  FinishFrame(c, images);
}

void LocalMappingWorker::CompleteVislamFrame(const EurocPipelineUpdates& c,
                                             const StereoImages& images) {
  CheckOwner();
  if (!c.vislam || &c.backend != &backend())
    throw std::logic_error("VI completion requires the owning map");
  c.telemetry.Measure(FrontendStage::kLocalBa,
                      [&] { c.vislam->Commit(c.backend, &odometry_bridge_); });
  FinishFrame(c, images);
}

void LocalMappingWorker::FinishFrame(const EurocPipelineUpdates& c,
                                     const StereoImages& images) {
  using Stage = FrontendStage;
  const int id = c.backend.CurrentToken().reference_frame;
  const bool keyframe = c.backend.Read().frames.back().keyframe;
  const bool async_creation = keyframe && c.landmark_maintenance &&
      mode_ == LocalMappingWorkerMode::kDedicatedThread &&
      c.config.cross_keyframe_landmarks.value_or(false);
  // Free the worker slot without exposing new historical measurements
  // between VI commit and publication. The next snapshot owns admission.
  if (c.vislam && landmark_creation_ && !config_.deterministic_vi_replay)
    landmark_creation_->Collect(false);
  if (c.local_ba && !c.local_ba->scheduled() &&
      !config_.reclaim_retired_payloads)
    c.local_ba->ScheduleKeyframe(c.backend, c.tracker.optimizer(),
                                 c.joint_optimizer, c.config, c.hooks, keyframe,
                                 id, c.telemetry);
  if (async_session_ && (keyframe || c.vislam))
    c.telemetry.Measure(Stage::kAliasSync, [&] {
      c.backend.SynchronizeLandmarkAliases(async_session_->fusion());
    });
  c.tracker.RememberRelocalizer(images, c.backend.Read().frames.back(),
                                c.telemetry);
  if (lifecycle_ && keyframe) {
    const auto aliases = c.backend.LocalLandmarkAliases();
    const auto canonicalize = [&](int point) {
      if (aliases) point = aliases->Canonical(point);
      if (async_session_)
        point = async_session_->fusion().Representative(point);
      return point;
    };
    const auto evidence = lifecycle_->Evaluate(c.backend, id, canonicalize);
    if (evidence && evidence->status == KeyframeLifecycleStatus::kEvaluated) {
      bool retired = false;
      if (config_.keyframe_lifecycle_apply_tracking) {
        c.backend.RetireTrackingKeyframe(evidence->candidate);
        retired = true;
      }
      if (config_.keyframe_lifecycle_apply_local_ba) {
        c.backend.RetireLocalBaKeyframe(evidence->candidate);
        retired = true;
      }
      if (retired) {
        lifecycle_->RecordRetired();
      }
    }
  }
  if (keyframe && !retired_observation_archive_.empty()) {
    auto requirements = c.tracker.Requirements(config_.tracking_budget);
    if (c.vislam) c.vislam->ProtectObservations(requirements.host_frames);
    const auto load = c.local_ba ? c.local_ba->Load() : std::nullopt;
    if (!load || load->submission_available) {
      size_t bytes = 0;
      const auto reclaimed = c.backend.ReclaimRetiredKeyframePayloads(
          retired_observation_archive_, requirements.host_frames, &bytes);
      if (lifecycle_) lifecycle_->RecordReclaimed(reclaimed, bytes);
    }
  }
  if (c.local_ba &&
      (c.local_ba->scheduled() || config_.reclaim_retired_payloads))
    c.local_ba->ScheduleKeyframe(c.backend, c.tracker.optimizer(),
                                 c.joint_optimizer, c.config, c.hooks, keyframe,
                                 id, c.telemetry);
  // Alternate first refusal on keyframes when both producers are enabled.
  // In offline multiview replay reserve the shared slot before enqueuing
  // this frame for loop detection. A race for the slot can otherwise skip
  // an entire batch of observations based on thread scheduling.
  const bool creation_first =
      async_creation && budget_ &&
      (SynchronizeReplayMapping(config_, hooks_) ||
       (config_.historical_ba && c.backend.Read().keyframes.size() % 2 == 0));
  if (creation_first)
    LaunchLandmarkCreation(*c.cross_keyframe, images.left, images.left_mask,
                           c.vislam);
  if (c.vislam && c.local_ba && config_.historical_ba)
    c.local_ba->ScheduleHistory(
        c.backend, *c.vislam, c.config, c.telemetry,
        async_session_ && async_session_->fusion().HasAliases());
  if (async_session_ && keyframe) {
    const auto map = c.backend.Read();
    const StereoFrame* previous =
        map.keyframes.size() > 1
            ? &map.frames[map.keyframes[map.keyframes.size() - 2]]
            : nullptr;
    last_enqueue_ms_ = c.telemetry.Measure(FrontendStage::kEnqueue, [&] {
      return async_session_->EnqueueKeyframe(map.frames.back(), previous,
                                             images, c.backend.CurrentToken());
    });
  }
  if (async_creation && !creation_first)
    LaunchLandmarkCreation(*c.cross_keyframe, images.left, images.left_mask,
                           c.vislam);
}
}  // namespace keyframe
