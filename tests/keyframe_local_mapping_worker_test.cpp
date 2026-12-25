#include <condition_variable>
#include <filesystem>
#include <future>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <variant>

#include "keyframe_backend_load_fixture.h"
#include "keyframe_landmark_origins_fixture.h"
#include "tiger_vslam/bundle_worker.h"
#include "tiger_vslam/euroc_keyframe_mapping.h"
#include "tiger_vslam/frontend_telemetry.h"
#include "tiger_vslam/local_ba_controller.h"
#include "tiger_vslam/local_ba_scheduler.h"
#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/local_mapping_worker.h"
#include "tiger_vslam/runtime_cancellation.h"
#include "tiger_vslam/stereo_joint.h"

namespace {
using namespace keyframe;
using origins_test::Check;
std::filesystem::path g_output;

void Ownership() {
  origins_test::Fixture fixture;
  LocalMappingWorker worker(fixture.camera, fixture.config, fixture.session,
                            fixture.factory, g_output);
  Check(worker.local_ba().background(), "background BA worker missing");
  Check(!worker.local_ba().scheduled(), "scheduler enabled by default");
  auto& backend = worker.backend();
  backend.Process(*backend.Admit(fixture.Proposal(backend)).ticket);
  Check(backend.Read().frames.size() == 1, "worker backend did not commit");
  size_t point_count = 0;
  worker.Run([&](LocalMappingBackend& owner) {
    point_count = owner.Read().points.size();
  });
  Check(point_count > 0, "owner-thread Run did not reach the backend");
  bool off_thread_rejected = false;
  std::thread other([&] {
    try {
      worker.backend();
    } catch (const std::logic_error&) {
      off_thread_rejected = true;
    }
  });
  other.join();
  Check(off_thread_rejected, "off-thread worker access was accepted");
}

void DedicatedThread() {
  origins_test::Fixture fixture;
  LocalMappingWorker worker(fixture.camera, fixture.config, fixture.session,
                            fixture.factory, g_output,
                            LocalMappingWorkerMode::kDedicatedThread);
  auto ready = worker.WaitResult();
  Check(ready && std::holds_alternative<ReadyResult>(*ready),
        "dedicated worker did not publish ready");
  const auto token = std::get<ReadyResult>(*ready).token;
  Check(worker.Submit(InitializeMessage{fixture.Proposal(token)}) ==
            LocalMappingSubmit::kAccepted,
        "initialize message rejected");
  auto committed = worker.WaitResult();
  Check(committed && std::holds_alternative<CommitResult>(*committed) &&
            std::get<CommitResult>(*committed).frame == 0 &&
            !std::get<CommitResult>(*committed).correction.applied,
        "dedicated worker did not commit initialization");
  auto proposal = fixture.Proposal(token);
  proposal.frame.id = 1;
  proposal.frame.timestamp = 200;
  bool after_commit_called = false;
  bool feedback_called = false;
  std::thread::id after_commit_thread;
  const auto old_source = token;
  worker.Run([&](LocalMappingBackend& backend) {
    backend.ApplyLegacyUpdate("transaction geometry change",
                              [](LocalMapWriteView map) {
                                map.points[0].position.x() += .01;
                                return true;
                              });
  });
  Check(worker.Submit(CommitFrameMessage{
            proposal,
            {},
            old_source,
            [&](const BundleSubmitMetrics&) { feedback_called = true; },
            [&](LocalMappingBackend&) {
              after_commit_called = true;
              after_commit_thread = std::this_thread::get_id();
            }}) == LocalMappingSubmit::kAccepted,
        "commit-frame transaction rejected");
  auto transaction = worker.WaitResult();
  Check(
      transaction && std::holds_alternative<CommitResult>(*transaction) &&
          std::get<CommitResult>(*transaction).frame == 1 &&
          std::get<CommitResult>(*transaction).keyframe &&
          std::get<CommitResult>(*transaction).old_snapshot &&
          std::get<CommitResult>(*transaction).committed.id == 1 &&
          std::get<CommitResult>(*transaction).committed.keyframe &&
          std::get<CommitResult>(*transaction).published_row.timestamp == 200 &&
          std::get<CommitResult>(*transaction).keyframe_count == 2 &&
          std::get<CommitResult>(*transaction).correction.epoch == 0 &&
          std::get<CommitResult>(*transaction)
                  .correction.global_loop_closures == 0,
      "old-snapshot commit transaction was not accepted");
  Check(after_commit_called && feedback_called &&
            after_commit_thread != std::this_thread::get_id(),
        "post-commit/feedback phase did not run on the worker thread");
  bool prepare_feedback_called = false;
  auto prepare = std::make_shared<SnapshotRequirements>();
  Check(worker.Submit(PrepareSnapshotMessage{
            prepare,
            TrackingBudget{},
            {},
            true,
            [&](const BundleSubmitMetrics&) { prepare_feedback_called = true; },
            true,
            42}) == LocalMappingSubmit::kAccepted,
        "prepare snapshot transaction rejected");
  auto prepared = worker.WaitResult();
  Check(prepared && std::holds_alternative<SnapshotResult>(*prepared) &&
            std::get<SnapshotResult>(*prepared).snapshot != nullptr &&
            std::get<SnapshotResult>(*prepared).last_keyframe &&
            std::get<SnapshotResult>(*prepared).last_keyframe->id == 1 &&
            std::get<SnapshotResult>(*prepared).request_id == 42 &&
            prepare_feedback_called,
        "prepare snapshot did not publish a snapshot/context or feedback");
  const auto& context = std::get<SnapshotResult>(*prepared);
  TrackingResult tracked;
  tracked.frame = std::get<CommitResult>(*transaction).committed;
  tracked.frame.id = 2;
  tracked.frame.timestamp = 300;
  tracked.frame.observations.resize(22);
  tracked.state = TrackingState::kDegraded;
  tracked.pose_valid = true;
  const cv::Mat blank = cv::Mat::zeros(480, 640, CV_8U);
  StereoFrontend frontend(fixture.camera);
  FrontendTelemetry telemetry(g_output, false);
  const KeyframePolicy policy(fixture.camera);
  const StereoImages images{blank, blank};
  StereoLkPyramids flow(images);
  auto decision = PrepareFrameCommit(
      *context.snapshot, context.last_keyframe, context.resources,
      policy, frontend, flow.images(), tracked, fixture.config, {});
  Check(
      decision.keyframe && decision.keyframe->seeds.empty() &&
          decision.stereo_seed_request && decision.fallback_eligible,
      "Tracking must propose a keyframe before the worker prepares its seeds");
  auto probe_frame = tracked;
  probe_frame.state = TrackingState::kTracking;
  probe_frame.frame.observations.resize(250);
  auto probe = PrepareFrameCommit(
      *context.snapshot, context.last_keyframe, context.resources, policy,
      frontend, images, probe_frame, fixture.config, {});
  Check(probe.keyframe && probe.stereo_seed_request &&
            probe.stereo_seed_request->require_near_supply &&
            probe.ordinary.id == probe_frame.frame.id &&
            !PrepareStereoKeyframeSeeds(*probe.keyframe,
                                       *probe.stereo_seed_request, policy,
                                       frontend, flow, telemetry),
        "A near-supply proposal with no new near points must stay ordinary");
  bool after_admission_called = false;
  std::thread::id seed_thread;
  CommitFrameMessage fallback_message;
  fallback_message.keyframe = std::move(decision.keyframe);
  fallback_message.prepare_keyframe = [&](KeyframeProposal& proposed) {
    seed_thread = std::this_thread::get_id();
    return PrepareStereoKeyframeSeeds(proposed, *decision.stereo_seed_request,
                                      policy, frontend, flow, telemetry);
  };
  fallback_message.ordinary = std::move(decision.ordinary);
  fallback_message.source = decision.source;
  fallback_message.fallback_eligible = decision.fallback_eligible;
  fallback_message.capture_points = true;
  fallback_message.after_admission = [&] { after_admission_called = true; };
  fallback_message.request_id = 41;
  Check(worker.Submit(std::move(fallback_message)) ==
            LocalMappingSubmit::kAccepted,
        "fallback commit transaction rejected");
  auto fallback = worker.WaitResult();
  Check(fallback && std::holds_alternative<CommitResult>(*fallback) &&
            std::get<CommitResult>(*fallback).frame == 2 &&
            !std::get<CommitResult>(*fallback).keyframe &&
            std::get<CommitResult>(*fallback).fell_back &&
            std::get<CommitResult>(*fallback).committed.observations.size() ==
                22 &&
            !std::get<CommitResult>(*fallback).points.empty() &&
            std::get<CommitResult>(*fallback).request_id == 41 &&
            after_admission_called && seed_thread != std::thread::id{} &&
            seed_thread != std::this_thread::get_id(),
        "keyframe failure did not fall back to an ordinary frame");

  bool off_thread_rejected = false;
  try {
    worker.backend();
  } catch (const std::logic_error&) {
    off_thread_rejected = true;
  }
  Check(off_thread_rejected, "dedicated worker exposed the map off-thread");
  size_t point_count = 0;
  worker.Run([&](LocalMappingBackend& owner) {
    point_count = owner.Read().points.size();
  });
  Check(point_count > 0, "dedicated Run did not reach the worker map");
  auto requirements = std::make_shared<SnapshotRequirements>();
  requirements->point_ids = {0};
  Check(worker.Submit(SnapshotMessage{requirements, TrackingBudget{}}) ==
            LocalMappingSubmit::kAccepted,
        "snapshot message rejected");
  auto snapshot = worker.WaitResult();
  Check(snapshot && std::holds_alternative<SnapshotResult>(*snapshot) &&
            std::get<SnapshotResult>(*snapshot).snapshot != nullptr,
        "dedicated worker did not publish a snapshot");
  ReadMapMessage read;
  read.frames = read.keyframes = read.last_frame = true;
  read.request_id = 77;
  Check(worker.Submit(std::move(read)) == LocalMappingSubmit::kAccepted,
        "map read message rejected");
  auto map = worker.WaitResult();
  Check(map && std::holds_alternative<MapReadResult>(*map) &&
            std::get<MapReadResult>(*map).request_id == 77 &&
            std::get<MapReadResult>(*map).frame_count ==
                std::get<MapReadResult>(*map).frames.size() &&
            std::get<MapReadResult>(*map).frame_count >= 2 &&
            !std::get<MapReadResult>(*map).keyframes.empty() &&
            std::get<MapReadResult>(*map).last_frame &&
            std::get<MapReadResult>(*map).last_frame->id ==
                static_cast<int>(std::get<MapReadResult>(*map).frame_count - 1),
        "map read did not return owned values");
  ReadMapMessage progress;
  progress.poses = true;
  Check(worker.Submit(progress) == LocalMappingSubmit::kAccepted,
        "trajectory request rejected");
  auto trajectory = worker.WaitResult();
  const auto& poses = std::get<MapReadResult>(*trajectory);
  const auto& frames = std::get<MapReadResult>(*map).frames;
  Check(poses.frames.empty() && poses.points.empty() &&
            poses.poses.size() == frames.size() &&
            poses.poses.back().timestamp == frames.back().timestamp &&
            poses.poses.back().observations == frames.back().observations.size(),
        "progress must retain observations counts without cloning the whole map");
  Check(worker.Submit(DrainMessage{}) == LocalMappingSubmit::kAccepted,
        "drain message rejected");
  auto drained = worker.WaitResult();
  Check(drained && std::holds_alternative<DrainedResult>(*drained),
        "dedicated worker did not drain");
}

void QueueFullRetryAndDrain() {
  origins_test::Fixture fixture;
  LocalMappingWorker worker(fixture.camera, fixture.config, fixture.session,
                            fixture.factory, g_output,
                            LocalMappingWorkerMode::kDedicatedThread);
  auto ready = worker.WaitResult();
  Check(ready && std::holds_alternative<ReadyResult>(*ready),
        "queue fixture worker did not become ready");
  std::mutex gate;
  std::condition_variable gate_ready;
  bool entered = false, release = false;
  Check(worker.Submit(RunMessage{[&](LocalMappingBackend&) {
    std::unique_lock<std::mutex> lock(gate);
    entered = true;
    gate_ready.notify_all();
    gate_ready.wait(lock, [&] { return release; });
  }}) == LocalMappingSubmit::kAccepted,
        "blocking worker operation rejected");
  {
    std::unique_lock<std::mutex> lock(gate);
    gate_ready.wait(lock, [&] { return entered; });
  }
  Check(worker.Submit(DrainMessage{}) == LocalMappingSubmit::kAccepted,
        "first queued drain rejected");
  Check(worker.Submit(DrainMessage{}) == LocalMappingSubmit::kAccepted,
        "second queued drain rejected");
  Check(worker.Submit(DrainMessage{}) == LocalMappingSubmit::kRetryRequired,
        "full worker queue did not request retry");
  {
    std::lock_guard<std::mutex> lock(gate);
    release = true;
  }
  gate_ready.notify_all();
  auto operation = worker.WaitResult();
  Check(operation && std::holds_alternative<RunResult>(*operation),
        "blocking worker operation did not finish");
  for (int i = 0; i < 2; ++i) {
    auto drained = worker.WaitResult();
    Check(drained && std::holds_alternative<DrainedResult>(*drained),
          "queued drain result missing");
  }
}

void NonBlockingResults() {
  origins_test::Fixture fixture;
  LocalMappingWorker worker(fixture.camera, fixture.config, fixture.session,
                            fixture.factory, g_output,
                            LocalMappingWorkerMode::kDedicatedThread);
  auto ready = worker.WaitResult();
  Check(ready && std::holds_alternative<ReadyResult>(*ready),
        "nonblocking fixture worker did not become ready");
  Check(worker.Submit(DrainMessage{}) == LocalMappingSubmit::kAccepted,
        "nonblocking drain rejected");
  std::optional<LocalMappingResult> result;
  for (int attempt = 0; attempt < 1000 && !result; ++attempt) {
    result = worker.TryTakeResult();
    if (!result) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  Check(result && std::holds_alternative<DrainedResult>(*result),
        "nonblocking result poll did not observe drain");
}

void AsyncSubmissionOrder() {
  origins_test::Fixture fixture;
  LocalMappingWorker worker(fixture.camera, fixture.config, fixture.session,
                            fixture.factory, g_output,
                            LocalMappingWorkerMode::kDedicatedThread);
  auto ready = worker.WaitResult();
  Check(ready && std::holds_alternative<ReadyResult>(*ready),
        "async submission worker did not become ready");
  const auto token = std::get<ReadyResult>(*ready).token;
  Check(worker.Submit(InitializeMessage{fixture.Proposal(token)}) ==
            LocalMappingSubmit::kAccepted,
        "async initialize rejected");
  auto requirements = std::make_shared<SnapshotRequirements>();
  Check(worker.Submit(PrepareSnapshotMessage{
            requirements, TrackingBudget{}, {}, true, {}, true, 2}) ==
            LocalMappingSubmit::kAccepted,
        "async prepare rejected while commit is queued");
  std::vector<LocalMappingResult> results;
  for (int attempt = 0; attempt < 1000 && results.size() < 2; ++attempt) {
    while (auto result = worker.TryTakeResult())
      results.push_back(std::move(*result));
    if (results.size() < 2)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  Check(results.size() == 2 &&
            std::holds_alternative<CommitResult>(results[0]) &&
            std::get<CommitResult>(results[0]).frame == 0 &&
            std::holds_alternative<SnapshotResult>(results[1]) &&
            std::get<SnapshotResult>(results[1]).request_id == 2,
        "async submissions were not processed in order");
}

void BoundedResultQueue() {
  origins_test::Fixture fixture;
  LocalMappingWorker worker(fixture.camera, fixture.config, fixture.session,
                            fixture.factory, g_output,
                            LocalMappingWorkerMode::kDedicatedThread);
  auto ready = worker.WaitResult();
  Check(ready && std::holds_alternative<ReadyResult>(*ready),
        "bounded-result worker did not become ready");
  for (int submitted = 0, attempt = 0; submitted < 10 && attempt < 5000;
       ++attempt) {
    const auto state = worker.Submit(DrainMessage{});
    if (state == LocalMappingSubmit::kAccepted) {
      ++submitted;
    } else if (state == LocalMappingSubmit::kRetryRequired) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } else {
      Check(false, "bounded-result drain closed");
    }
  }
  for (int attempt = 0; attempt < 1000 && worker.ResultQueueSize() < 8;
       ++attempt)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Check(worker.ResultQueueSize() == 8,
        "result queue did not apply backpressure at capacity");
  int drained = 0;
  for (int attempt = 0; attempt < 2000 && drained < 10; ++attempt) {
    if (worker.TryTakeResult())
      ++drained;
    else
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  Check(drained == 10, "bounded-result queue lost committed results");
}

void TwoFrameLookahead() {
  origins_test::Fixture fixture;
  LocalMappingWorker worker(fixture.camera, fixture.config, fixture.session,
                            fixture.factory, g_output,
                            LocalMappingWorkerMode::kDedicatedThread);
  auto ready = worker.WaitResult();
  Check(ready && std::holds_alternative<ReadyResult>(*ready),
        "lookahead worker did not become ready");
  const auto token = std::get<ReadyResult>(*ready).token;
  Check(worker.Submit(InitializeMessage{fixture.Proposal(token)}) ==
            LocalMappingSubmit::kAccepted,
        "lookahead initialize rejected");
  auto initialized = worker.WaitResult();
  Check(initialized && std::holds_alternative<CommitResult>(*initialized),
        "lookahead initialization failed");
  const auto current = std::get<CommitResult>(*initialized).token;
  const auto base = std::get<CommitResult>(*initialized).committed;
  StereoFrame first = base;
  first.id = 1;
  first.timestamp = 200;
  StereoFrame second = base;
  second.id = 2;
  second.timestamp = 300;
  for (int request = 1; request <= 2; ++request) {
    CommitFrameMessage message;
    message.ordinary = request == 1 ? first : second;
    message.source = current;
    message.request_id = static_cast<uint64_t>(request);
    Check(worker.Submit(std::move(message)) == LocalMappingSubmit::kAccepted,
          "lookahead commit rejected");
  }
  std::vector<CommitResult> results;
  for (int attempt = 0; attempt < 1000 && results.size() < 2; ++attempt) {
    while (auto result = worker.TryTakeResult()) {
      Check(std::holds_alternative<CommitResult>(*result),
            "lookahead produced a non-commit result");
      results.push_back(std::get<CommitResult>(*result));
    }
    if (results.size() < 2)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  Check(results.size() == 2 && results[0].frame == 1 &&
            results[0].request_id == 1 && !results[0].old_snapshot &&
            results[1].frame == 2 && results[1].request_id == 2 &&
            results[1].old_snapshot,
        "two-frame lookahead did not rebase the second commit");
}

void TypedCancellation() {
  origins_test::Fixture fixture;
  LocalMappingWorker worker(fixture.camera, fixture.config, fixture.session,
                            fixture.factory, g_output,
                            LocalMappingWorkerMode::kDedicatedThread);
  auto ready = worker.WaitResult();
  Check(ready && std::holds_alternative<ReadyResult>(*ready),
        "cancellation fixture worker did not become ready");
  bool cancelled = false;
  try {
    worker.Run([&](LocalMappingBackend&) { throw Cancelled{}; });
  } catch (const Cancelled&) {
    cancelled = true;
  }
  Check(cancelled, "worker cancelled operation lost its typed cancellation");
}

void DrainWaitsForBundleFeedback(bool deferred) {
  using namespace std::chrono_literals;
  backend_load_test::Fixture fixture;
  StereoConfig config;
  config.ba_window = 2;
  config.ba_iterations = 3;
  config.defer_local_ba = deferred;
  FrontendTelemetry telemetry(g_output, false);
  LocalMappingWorker worker(fixture.camera, config, fixture.session,
                            fixture.factory, g_output,
                            LocalMappingWorkerMode::kDedicatedThread);
  backend_load_test::ReleaseGate release{*fixture.gate};
  Check(std::holds_alternative<ReadyResult>(worker.WaitResult().value()),
        "drain fixture worker did not become ready");
  worker.Run([&](LocalMappingBackend& backend) {
    backend.Import(fixture.frames, fixture.points, fixture.keys);
    StereoOptimizer stereo(fixture.camera, fixture.factory);
    JointStereoOptimizer joint(fixture.camera, fixture.factory);
    fixture.gate->Arm(false, std::this_thread::get_id());
    worker.local_ba().ScheduleKeyframe(backend, stereo, joint, config, {}, true,
                                       2, telemetry);
  });
  fixture.gate->WaitEntered();
  Check(worker.Submit(DrainMessage{}) == LocalMappingSubmit::kAccepted,
        "drain request rejected");
  auto result =
      std::async(std::launch::async, [&] { return worker.WaitResult(); });
  const bool returned_early =
      result.wait_for(100ms) == std::future_status::ready;
  fixture.gate->Release();
  Check(!returned_early, "drain completed before the local BA solve ended");
  Check(std::holds_alternative<DrainedResult>(result.get().value()),
        "drain did not return a completion result");
  worker.Run([&](LocalMappingBackend& backend) {
    const auto feedback = backend.TakeFeedbackEvents();
    const auto load = worker.local_ba().Load();
    Check(feedback.size() == 1 && feedback.front().applied && load &&
              load->submission_available && !load->stopping,
          "drain must apply feedback and leave the BA worker accepting work");
  });
}

void OnlinePoseUsesPostCommitGeometry() {
  origins_test::Fixture fixture;
  fixture.config.bundle_adjustment = false;
  LocalMappingWorker worker(fixture.camera, fixture.config, fixture.session,
                            fixture.factory, g_output,
                            LocalMappingWorkerMode::kDedicatedThread);
  const auto ready = std::get<ReadyResult>(worker.WaitResult().value());
  CommitFrameMessage commit;
  commit.keyframe = fixture.Proposal(ready.token);
  commit.source = ready.token;
  const Vector3 inserted = commit.keyframe->frame.pose.translation;
  const Vector3 update(.05, 0, 0);
  commit.after_commit = [&](LocalMappingBackend& backend) {
    backend.ApplyLegacyUpdate("test in-transaction pose update",
                              [&](LocalMapWriteView view) {
                                view.frames.back().pose.translation += update;
                                return true;
                              });
  };
  Check(worker.Submit(std::move(commit)) == LocalMappingSubmit::kAccepted,
        "pose test commit rejected");
  const auto result = std::get<CommitResult>(worker.WaitResult().value());
  Check(result.odometry_pose.translation.isApprox(inserted + update),
        "online odometry published the pose from before the update");
  Check(result.committed.pose.translation.isApprox(inserted),
        "pre-maintenance frame no longer matches the initialization payload");
}

void OnlinePosePreservesLastPublicationAcrossLocalBa() {
  backend_load_test::Fixture fixture;
  StereoConfig config;
  config.ba_window = 2;
  config.ba_iterations = 3;
  FrontendTelemetry telemetry(g_output, false);
  LocalMappingWorker worker(fixture.camera, config, fixture.session,
                            fixture.factory, g_output,
                            LocalMappingWorkerMode::kDedicatedThread);
  Check(std::holds_alternative<ReadyResult>(worker.WaitResult().value()),
        "odometry BA fixture worker did not become ready");
  LocalMapToken token;
  worker.Run([&](LocalMappingBackend& backend) {
    backend.Import({fixture.frames[0], fixture.frames[1]}, fixture.points,
                   {0, 1});
    token = backend.CurrentToken();
  });

  CommitFrameMessage keyframe;
  keyframe.keyframe.emplace();
  keyframe.keyframe->frame = fixture.frames[2];
  keyframe.keyframe->source = keyframe.source = token;
  keyframe.keyframe->demand.requested = true;
  keyframe.after_commit = [&](LocalMappingBackend& backend) {
    StereoOptimizer stereo(fixture.camera, fixture.factory);
    JointStereoOptimizer joint(fixture.camera, fixture.factory);
    worker.local_ba().ScheduleKeyframe(backend, stereo, joint, config, {}, true,
                                       2, telemetry);
  };
  Check(worker.Submit(std::move(keyframe)) == LocalMappingSubmit::kAccepted,
        "odometry reference commit rejected");
  const auto published = std::get<CommitResult>(worker.WaitResult().value());
  CameraPose corrected;
  worker.Run([&](LocalMappingBackend& backend) {
    const auto applied = worker.local_ba().Drain(backend);
    corrected = backend.Read().frames[2].pose;
    token = backend.CurrentToken();
    Check(applied.applied_previous && applied.geometry_changed &&
              (corrected.translation - published.odometry_pose.translation)
                      .norm() > 1e-4,
          "test requires local BA to move the published reference");
  });

  CameraPose current_from_reference;
  current_from_reference.rotation =
      Eigen::AngleAxisd(.21, Vector3::UnitY()).toRotationMatrix();
  current_from_reference.translation = {.03, .02, -.01};
  CommitFrameMessage current;
  current.source = token;
  current.ordinary.id = 3;
  current.ordinary.timestamp = fixture.frames[2].timestamp + 1;
  current.ordinary.pose = Compose(current_from_reference, corrected);
  Check(worker.Submit(std::move(current)) == LocalMappingSubmit::kAccepted,
        "post-BA odometry commit rejected");
  const auto result = std::get<CommitResult>(worker.WaitResult().value());
  const auto expected =
      Compose(current_from_reference, published.odometry_pose);
  Check(result.odometry_pose.rotation.isApprox(expected.rotation, 1e-10) &&
            result.odometry_pose.translation.isApprox(expected.translation,
                                                      1e-10),
        "local BA leaked a map-frame jump into the published odometry");
  Check(result.correction.epoch == published.correction.epoch &&
            result.token.geometry_generation >
                published.token.geometry_generation,
        "local BA must advance geometry without advancing the global epoch");
}

void VislamHandoff() {
  for (int scenario = 0; scenario < 6; ++scenario) {
    origins_test::Fixture fixture;
    fixture.config.online_vislam = PreintegrationMethod::kTangent;
    LocalMappingWorker worker(fixture.camera, fixture.config, fixture.session,
                              fixture.factory, g_output,
                              LocalMappingWorkerMode::kDedicatedThread);
    const auto ready = std::get<ReadyResult>(worker.WaitResult().value());
    CommitFrameMessage begin;
    begin.keyframe = fixture.Proposal(ready.token);
    begin.source = ready.token;
    begin.defer_for_vislam = true;
    begin.capture_points = true;
    begin.request_id = scenario == 5 ? 0 : 76;
    std::thread::id owner;
    LocalMapToken source;
    begin.after_commit = [&](LocalMappingBackend& backend) {
      owner = std::this_thread::get_id();
      source = backend.CurrentToken();
    };
    Check(worker.Submit(std::move(begin)) == LocalMappingSubmit::kAccepted,
          "VI setup failed");
    if (scenario == 5) {
      Check(
          std::holds_alternative<FailureResult>(worker.WaitResult().value()) &&
              owner == std::thread::id{},
          "invalid request executed admission callbacks");
      continue;
    }
    const auto ready_vi =
        std::get<VislamPreparedResult>(worker.WaitResult().value());
    Check(ready_vi.frame == 0 && ready_vi.request_id == 76 &&
              owner != std::this_thread::get_id() && !worker.TryTakeResult(),
          "unconfirmed geometry published before VI completion");
    if (scenario == 1) continue;  // cancellation during solve must not hang
    const int frame = scenario == 2 ? 1 : ready_vi.frame;
    const uint64_t request = scenario == 3 ? 77 : ready_vi.request_id;
    int installs = 0;
    const auto install = [&](LocalMappingBackend& backend) {
      ++installs;
      auto pose = backend.Read().frames[0].pose;
      pose.translation.x() = 1.03;
      Check(owner == std::this_thread::get_id() &&
                backend.CommitVislamGeometry(source, {{0, pose}}, {}),
            "VI geometry not installed by the original owner");
      Check(!backend.CommitVislamGeometry(source, {{0, pose}}, {}),
            "stale geometry installed twice");
    };
    if (scenario == 4)
      worker.Submit(ReadMapMessage{});
    else
      worker.Submit(CompleteVislamMessage{frame, request, install});
    const auto result = worker.WaitResult().value();
    if (scenario != 0) {
      Check(std::holds_alternative<FailureResult>(result) && !installs,
            "mismatched VI completion or premature map read accepted");
      continue;
    }
    const auto& committed = std::get<CommitResult>(result);
    Check(committed.request_id == request && installs == 1 &&
              committed.committed.pose.translation.x() == 1.03 &&
              committed.published_row.pose.translation.x() == 1.03 &&
              committed.odometry_pose.translation.x() == 1.03 &&
              committed.points.size() == 30,
          "VI result used pre-solve geometry");
    worker.Submit(CompleteVislamMessage{frame, request, install});
    Check(std::holds_alternative<FailureResult>(worker.WaitResult().value()) &&
              installs == 1,
          "duplicate completion ran twice");
  }
}

void BackgroundExclusion() {
  BackgroundBudget budget;
  std::promise<void> started;
  std::future<bool> loop;
  {
    auto owner = budget.TryReserve();
    Check(owner && !budget.TryReserve(), "two concurrent reservations");
    loop = std::async(std::launch::async, [&] {
      started.set_value();
      auto running = budget.ReserveLoop();
      return running && !budget.TryReserve();
    });
    started.get_future().wait();
    Check(loop.wait_for(std::chrono::milliseconds(5)) ==
              std::future_status::timeout,
          "loop started during background BA");
  }
  Check(loop.get() && budget.TryReserve(), "loop did not release budget");
}

void OptionalComponents() {
  origins_test::Fixture fixture;
  auto deferred = fixture.config;
  deferred.defer_local_ba = true;
  LocalMappingWorker scheduled(fixture.camera, deferred, fixture.session,
                               fixture.factory, g_output);
  Check(scheduled.local_ba().scheduled(), "scheduler missing when requested");
  auto dense = fixture.config;
  dense.dense_local_adjustment = true;
  LocalMappingWorker no_bundle(fixture.camera, dense, fixture.session,
                               fixture.factory, g_output);
  Check(!no_bundle.local_ba().background(),
        "dense path retained a background bundle worker");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const std::filesystem::path root =
        argc > 1 ? argv[1]
                 : std::filesystem::temp_directory_path() /
                       "vslam_local_mapping_worker_test";
    std::filesystem::create_directories(root);
    g_output = root;
    Ownership();
    DedicatedThread();
    QueueFullRetryAndDrain();
    NonBlockingResults();
    AsyncSubmissionOrder();
    BoundedResultQueue();
    TwoFrameLookahead();
    TypedCancellation();
    DrainWaitsForBundleFeedback(false);
    DrainWaitsForBundleFeedback(true);
    OnlinePoseUsesPostCommitGeometry();
    OnlinePosePreservesLastPublicationAcrossLocalBa();
    VislamHandoff();
    BackgroundExclusion();
    OptionalComponents();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
