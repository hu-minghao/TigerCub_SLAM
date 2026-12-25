#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "helpers/async_loop_correction_test_support.h"
#include "keyframe_backend_load_fixture.h"
#include "tiger_vslam/async_loop_session.h"
#include "tiger_vslam/frontend_telemetry.h"
#include "tiger_vslam/local_ba_controller.h"
#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/local_mapping_worker.h"
#include "tiger_vslam/runtime_data.h"
#include "tiger_vslam/stereo_joint.h"
#include "tiger_vslam/stereo_pipeline_config.h"
#include "tiger_vslam/trajectory_output.h"

namespace keyframe {
int RunEuroc(int argc, char** argv);
}

namespace {
using namespace std::chrono_literals;
using keyframe::AsyncLoopProposal;
using keyframe::AsyncLoopSession;
using keyframe::Relocalizer;
using keyframe::StereoConfig;
using keyframe::StereoImages;

std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream input(path);
  std::stringstream contents;
  contents << input.rdbuf();
  return contents.str();
}

void BindProposal(AsyncLoopProposal& proposal,
                  const keyframe::LocalMappingBackend& owner) {
  const auto token = owner.CurrentToken();
  const auto map = owner.Read();
  auto& constraint = proposal.constraint;
  constraint.reference = proposal.geometry.reference;
  constraint.current = proposal.geometry.current;
  constraint.reference_timestamp =
      map.frames.at(constraint.reference).timestamp;
  constraint.current_timestamp = map.frames.at(constraint.current).timestamp;
  constraint.session = token.session;
  constraint.map_revision = token.revision;
  constraint.geometry_generation = token.geometry_generation;
  constraint.camera_version = token.calibration_version;
  constraint.accepted = true;
}

void TestDrainPumpsAndAcknowledgesOnFrontendThread(
    const std::filesystem::path& output) {
  std::vector<keyframe::StereoFrame> frames;
  std::vector<keyframe::Landmark> points;
  Relocalizer relocalizer;
  Setup(frames, points, relocalizer);
  const std::vector<int> keyframes{0, 2, 4};
  AsyncLoopProposal proposal = MakeProposal(frames);
  proposal.base_epoch = 0;
  std::promise<bool> acknowledged;
  std::promise<bool> replay_acknowledged;
  std::promise<std::string> foreign_reason;
  std::promise<std::string> future_reason;
  std::promise<std::string> timestamp_reason;
  std::promise<bool> captured_pose;
  const std::thread::id frontend_thread = std::this_thread::get_id();
  std::thread::id processor_thread;
  AsyncLoopSession session(
      [&](const auto&, const auto& publish, const auto&) {
        processor_thread = std::this_thread::get_id();
        AsyncLoopProposal request;
        request.request_live_poses = true;
        request.keyframe_ids = {0, 2, 4};
        const auto snapshot = publish(request);
        captured_pose.set_value(
            !snapshot.accepted && snapshot.live_poses.size() == 3 &&
            SamePose(snapshot.live_poses[1], proposal.before_poses[1]));
        auto foreign = proposal;
        ++foreign.constraint.session;
        const auto rejected = publish(foreign);
        foreign_reason.set_value(rejected.accepted ? "accepted"
                                                   : rejected.event.reason);
        auto future = proposal;
        ++future.constraint.map_revision;
        const auto future_ack = publish(future);
        future_reason.set_value(future_ack.accepted ? "accepted"
                                                    : future_ack.event.reason);
        auto wrong_time = proposal;
        ++wrong_time.constraint.reference_timestamp;
        const auto timestamp_ack = publish(wrong_time);
        timestamp_reason.set_value(
            timestamp_ack.accepted ? "accepted" : timestamp_ack.event.reason);
        const auto ack = publish(proposal);
        acknowledged.set_value(
            ack.accepted &&
            ack.event.enqueue_to_apply_ms >= ack.event.proposal_to_apply_ms &&
            ack.event.proposal_to_apply_ms >= 0.0 &&
            ack.event.online_effect_frame == -1 &&
            ack.event.constraint.session == proposal.constraint.session &&
            ack.event.constraint.current_timestamp ==
                proposal.constraint.current_timestamp);
        replay_acknowledged.set_value(publish(proposal).accepted);
      },
      output);
  const StereoImages images{cv::Mat::zeros(2, 2, CV_8U),
                            cv::Mat::zeros(2, 2, CV_8U)};
  backend_load_test::Fixture fixture;
  keyframe::LocalMappingBackend owner(fixture.camera, StereoConfig{},
                                      fixture.session, fixture.factory);
  for (auto& frame : frames) frame.timestamp = 100 + frame.id;
  owner.Import(frames, points, keyframes);
  const auto frontend_snapshot = owner.Read().frames;
  const auto initial_token = owner.CurrentToken();
  BindProposal(proposal, owner);
  session.EnqueueKeyframe(frames.back(), &frames[2], images);
  const double drain_ms = session.DrainAfterSavingFrontendSnapshot(
      output, owner, relocalizer, keyframe::Matrix3::Identity(), 0.0);
  frames = owner.Read().frames;
  Check(drain_ms >= 0.0, "Drain duration must be nonnegative");
  Check(captured_pose.get_future().get(),
        "Snapshot handshake must return the live keyframe prefix");
  Check(foreign_reason.get_future().get() == "foreign_loop_context",
        "An otherwise usable loop from another session must be rejected");
  Check(future_reason.get_future().get() == "invalid_loop_source_version" &&
            timestamp_reason.get_future().get() == "invalid_loop_endpoints",
        "Future versions and mismatched acquisition times must be rejected");
  Check(acknowledged.get_future().get(),
        "Frontend drain must accept and acknowledge a valid proposal");
  Check(!replay_acknowledged.get_future().get(),
        "Frontend drain must reject a proposal from the superseded epoch");
  Check(processor_thread != frontend_thread,
        "Loop processing must run away from the frontend thread");
  Check(session.epoch() == 1 && session.applied_corrections() == 1,
        "Accepted drain proposal must publish exactly one correction");
  Check(owner.CurrentToken().geometry_generation ==
                initial_token.geometry_generation + 2 &&
            owner.Observers(1).empty(),
        "Accepted correction must publish the map version and fusion index");
  const auto loop_output = output / "loops" / "2";
  Check(std::filesystem::exists(loop_output / "before_graph.csv") &&
            std::filesystem::exists(loop_output / "before_graph.tum") &&
            std::filesystem::exists(loop_output / "after_graph.csv") &&
            std::filesystem::exists(loop_output / "after_graph.tum"),
        "Accepted correction must save before/after graph trajectories");
  Check(session.Statistics().processed == 1,
        "Drain must wait for every queued keyframe task");
  keyframe::WriteTrajectoryFiles(output, "expected_frontend.csv",
                                 "expected_frontend.tum", frontend_snapshot,
                                 keyframe::Matrix3::Identity());
  Check(ReadFile(output / "frontend_finished.csv") ==
            ReadFile(output / "expected_frontend.csv"),
        "Frontend-finished trajectory must preserve the pre-drain state");
  Check(ReadFile(loop_output / "before_graph.csv") ==
            ReadFile(output / "expected_frontend.csv"),
        "Deferred before-graph evidence must match the pre-correction state");
  keyframe::WriteTrajectoryFiles(output, "expected_after.csv",
                                 "expected_after.tum", frames,
                                 keyframe::Matrix3::Identity());
  Check(ReadFile(loop_output / "after_graph.csv") ==
            ReadFile(output / "expected_after.csv"),
        "Deferred after-graph evidence must match the corrected state");
  session.FinishMetrics(0.0);
  std::ifstream summary(output / "async_summary.json");
  std::stringstream contents;
  contents << summary.rdbuf();
  Check(
      contents.str().find("\"input_tasks\":1") != std::string::npos &&
          contents.str().find("\"processed_tasks\":1") != std::string::npos &&
          contents.str().find("\"applied_corrections\":1") != std::string::npos,
      "Async summary must distinguish input, processing and application");
}

void TestBeforePublishFailureLeavesFrontendStateUnchanged() {
  std::vector<keyframe::StereoFrame> frames;
  std::vector<keyframe::Landmark> points;
  Relocalizer relocalizer;
  Setup(frames, points, relocalizer);
  const std::vector<int> keyframes{0, 2, 4};
  auto proposal = MakeProposal(frames);
  proposal.base_epoch = 0;
  keyframe::StereoMapFusion fusion;
  keyframe::LoopEvent event;
  uint64_t epoch = 0;
  const auto before =
      Capture(frames, points, fusion, relocalizer, event, epoch);
  bool callback_called = false;
  try {
    keyframe::ApplyAsyncLoopCorrection(
        proposal, epoch, frames, points, keyframes, fusion, relocalizer, event,
        nullptr, nullptr,
        [&](const auto& before_frames, const auto& candidate_frames) {
          callback_called = true;
          Check(&before_frames == &frames &&
                    candidate_frames.size() == frames.size(),
                "Pre-publish callback must observe live and candidate frames");
          throw std::runtime_error("synthetic graph evidence write failure");
        });
    throw std::runtime_error("Pre-publish callback failure must propagate");
  } catch (const std::runtime_error& error) {
    Check(std::string(error.what()).find("synthetic graph evidence") !=
              std::string::npos,
          "Pre-publish failure must propagate without converting to rejection");
  }
  Check(callback_called && SameSnapshot(before, frames, points, fusion,
                                        relocalizer, event, epoch),
        "Pre-publish failure must leave the live frontend transaction intact");
}

void TestReplayBoundaries(const std::filesystem::path& output) {
  StereoConfig config;
  keyframe::PipelineHooks hooks;
  hooks.offline_imu = true;
  Check(!keyframe::SynchronizeReplayMapping(config, hooks),
        "Pure visual replay must keep its scheduling policy");
  config.multiview_odometry = true;
  config.historical_ba = false;
  Check(keyframe::SynchronizeReplayMapping(config, hooks),
        "Offline multiview replay must join completed map work");
  hooks.offline_imu = false;
  Check(!keyframe::SynchronizeReplayMapping(config, hooks),
        "Live input cannot wait for replay work");
  hooks.offline_imu = true;
  hooks.imu_odometry = [](const auto&) {};
  Check(!keyframe::SynchronizeReplayMapping(config, hooks),
        "A real IMU subscriber must never opt into the offline barrier");
  hooks.imu_odometry = {};
  config.historical_ba = true;
  Check(!keyframe::SynchronizeReplayMapping(config, hooks),
        "A separately scheduled BA retains the asynchronous policy");

  std::vector<keyframe::StereoFrame> frames;
  std::vector<keyframe::Landmark> points;
  Relocalizer relocalizer;
  Setup(frames, points, relocalizer);
  for (auto& frame : frames) frame.timestamp = 100 + frame.id;
  backend_load_test::Fixture fixture;
  keyframe::LocalMappingBackend owner(fixture.camera, StereoConfig{},
                                      fixture.session, fixture.factory);
  owner.Import(frames, points, {0, 2, 4});
  auto proposal = MakeProposal(frames);
  proposal.base_epoch = 0;
  BindProposal(proposal, owner);
  AsyncLoopSession session(
      [&](const auto& task, const auto& publish, const auto&) {
        AsyncLoopProposal request;
        request.request_live_poses = true;
        request.base_epoch = task.frame.id == 2 ? 0 : 1;
        request.keyframe_ids = {0, 2, 4};
        Check(publish(request).live_poses.size() == 3,
              "The owner must service pose queries at the boundary");
        if (task.frame.id == 2)
          Check(publish(proposal).accepted,
                "A pose query may precede a correction in the same task");
      },
      output);
  for (const int id : {2, 4}) {
    session.EnqueueKeyframe(frames[id], &frames[id - 2], {});
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    const auto result = session.PumpUntilIdle(owner, relocalizer, {}, [&] {
      Check(std::chrono::steady_clock::now() < deadline,
            "The owner cannot block a pending acknowledgement");
    }, id + 1);
    Check(result.applied == (id == 2 ? 1 : 0) && session.epoch() == 1 &&
              result.statistics.processed == static_cast<uint64_t>(id / 2) &&
              !result.statistics.processor_active && !session.IsFinished(),
          "A replay boundary must finish its prefix and keep input open");
  }
  session.Drain(owner, relocalizer);
}

void TestCancelStopsQueuedWorkAndJoins(const std::filesystem::path& output) {
  std::promise<void> started;
  AsyncLoopSession session(
      [&](const auto&, const auto&, const auto& checkpoint) {
        started.set_value();
        while (true) {
          checkpoint();
          std::this_thread::yield();
        }
      },
      output);
  keyframe::StereoFrame frame;
  frame.id = 0;
  frame.keyframe = true;
  session.EnqueueKeyframe(frame, nullptr, {});
  started.get_future().wait();
  session.Cancel();
  session.Join();
  const auto statistics = session.Statistics();
  Check(session.IsFinished() && statistics.cancelled == 1,
        "Cancel must stop the active task and Join must finish the worker");
}

void TestCorrectionWithAndWithoutLandmarkFusion(
    const std::filesystem::path& output, bool empty_fusion,
    bool invalid_fusion = false, bool defer_fusion = false) {
  std::vector<keyframe::StereoFrame> frames;
  std::vector<keyframe::Landmark> points;
  Relocalizer relocalizer;
  Setup(frames, points, relocalizer);
  const std::vector<int> keyframes{0, 2, 4};
  AsyncLoopProposal proposal = MakeProposal(frames);
  proposal.base_epoch = 0;
  if (invalid_fusion) proposal.geometry.pairs.front().reference_point = 999;
  if (empty_fusion)
    for (auto& pair : proposal.geometry.pairs) pair.current_point = -1;
  std::promise<bool> acknowledged;
  std::promise<keyframe::LoopFusionStatus> fusion_status;
  AsyncLoopSession session(
      [&](const auto&, const auto& publish, const auto&) {
        const auto ack = publish(proposal);
        acknowledged.set_value(ack.accepted);
        fusion_status.set_value(ack.event.fusion_status);
      },
      output, false, keyframe::Matrix3::Identity(), defer_fusion);
  const StereoImages images{cv::Mat::zeros(2, 2, CV_8U),
                            cv::Mat::zeros(2, 2, CV_8U)};
  backend_load_test::Fixture fixture;
  keyframe::LocalMappingBackend owner(fixture.camera, StereoConfig{},
                                      fixture.session, fixture.factory);
  for (auto& frame : frames) frame.timestamp = 100 + frame.id;
  owner.Import(frames, points, keyframes);
  const auto observers = owner.Observers(1);
  const auto* observation_payload = owner.Read().frames[2].observations.data();
  const auto map_version = owner.CurrentToken().geometry_generation;
  const auto original = points[1].position;
  BindProposal(proposal, owner);
  session.EnqueueKeyframe(frames[4], &frames[2], images);
  if (defer_fusion) {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (session.epoch() == 0 &&
           std::chrono::steady_clock::now() < deadline) {
      session.Pump(owner, relocalizer, {}, {}, 5);
      if (!session.epoch()) session.WaitForActivity(1ms);
    }
    Check(session.epoch() == 1 && !session.fusion().HasAliases() &&
              owner.CurrentToken().geometry_generation == map_version + 1 &&
              owner.Observers(1) == observers,
          "Online graph correction must publish before deferred fusion");
  }
  session.Drain(owner, relocalizer);
  points = owner.Read().points;
  Check(acknowledged.get_future().get(),
        "Verified graph proposal must commit independently of fusion");
  const bool should_fuse = !empty_fusion && !invalid_fusion;
  using keyframe::LoopFusionStatus;
  const auto expected_fusion_status =
      defer_fusion   ? LoopFusionStatus::kDeferred
      : empty_fusion ? LoopFusionStatus::kUnchanged
                     : (invalid_fusion ? LoopFusionStatus::kFailed
                                       : LoopFusionStatus::kCommitted);
  Check(fusion_status.get_future().get() == expected_fusion_status,
        "Graph ACK must distinguish independent fusion outcomes");
  if (defer_fusion)
    Check(ReadFile(output / "global_loop_events.csv")
                  .find("fusion-drained,deferred_fusion") != std::string::npos,
          "Deferred fusion must have a separate completion event");
  Check(
      owner.CurrentToken().geometry_generation ==
          map_version + (should_fuse ? 2 : 1),
      "Only a successful fusion may publish a version after graph correction");
  if (!should_fuse) {
    const auto& corrected = owner.Read().frames;
    Check(corrected[2].observations.data() == observation_payload,
          "Graph correction must install geometry in place without copying "
          "observations");
    Check(!session.fusion().HasAliases() && owner.Observers(1) == observers,
          "Graph-only correction must preserve landmark identity and index");
    for (size_t i = 0; i < frames.size(); ++i) {
      Check(corrected[i].observations.size() == frames[i].observations.size(),
            "Graph-only correction must preserve the observation count");
      for (size_t j = 0; j < frames[i].observations.size(); ++j)
        Check(corrected[i].observations[j].point ==
                  frames[i].observations[j].point,
              "Graph-only correction must preserve observation point IDs");
    }
    Check((corrected[3].pose.translation - frames[3].pose.translation).norm() >
                  1e-6 &&
              (points[1].position - original).norm() > 1e-6 &&
              corrected[2]
                  .pose.Transform(points[1].position)
                  .isApprox(frames[2].pose.Transform(original), 1e-10),
          "Ordinary frames and points must follow the corrected host");
    return;
  }
  Check(session.fusion().Representative(1) == 0,
        "Loop correction must fuse point 1 into representative point 0");

  owner.ApplyLegacyUpdate("move the representative", [](auto map) {
    map.points[0].position = {12.0, -7.0, 3.5};
    return true;
  });
  const auto before_sync = owner.CurrentToken();
  const auto* stored_observations = owner.Read().frames[2].observations.data();
  Check(
      owner.SynchronizeLandmarkAliases(session.fusion()) &&
          owner.CurrentToken().geometry_generation ==
              before_sync.geometry_generation + 1 &&
          owner.Read().frames[2].observations.data() == stored_observations &&
          owner.Read().points[1].position == owner.Read().points[0].position &&
          !owner.SynchronizeLandmarkAliases(session.fusion()),
      "Alias-only geometry write must preserve observations and publish once");

  points[0].position = {12.0, -7.0, 3.5};
  session.Synchronize(points);
  Check((points[1].position - points[0].position).norm() < 1e-12,
        "Retired point coordinates must follow a representative moved by BA");
}

void TestGraphCorrectionInvalidatesRunningLocalBa(
    const std::filesystem::path& output, bool fuse_landmarks) {
  backend_load_test::Fixture fixture;
  StereoConfig config;
  config.defer_local_ba = true;
  const int duplicate = static_cast<int>(fixture.points.size());
  if (fuse_landmarks) {
    fixture.points.push_back(fixture.points.front());
    fixture.frames[2].observations.front().point = duplicate;
  }
  keyframe::LocalMappingBackend owner(fixture.camera, config, fixture.session,
                                      fixture.factory, true);
  owner.Import(fixture.frames, fixture.points, fixture.keys);
  keyframe::LocalBaController local_ba(fixture.camera, config, fixture.factory,
                                       output);
  backend_load_test::ReleaseGate release{*fixture.gate};
  keyframe::FrontendTelemetry telemetry(output, false);
  keyframe::StereoOptimizer optimizer(fixture.camera, fixture.factory);
  keyframe::JointStereoOptimizer joint(fixture.camera, fixture.factory);
  fixture.gate->Arm(false, std::this_thread::get_id());
  local_ba.ScheduleKeyframe(owner, optimizer, joint, config, {}, true, 2,
                            telemetry);
  fixture.gate->WaitEntered();

  auto proposal = MakeProposal(fixture.frames);
  proposal.base_epoch = 0;
  proposal.keyframe_ids = fixture.keys;
  proposal.before_poses.insert(proposal.before_poses.begin() + 1,
                               fixture.frames[1].pose);
  proposal.after_poses.insert(proposal.after_poses.begin() + 1,
                              fixture.frames[1].pose);
  proposal.after_poses.back() = fixture.frames[2].pose;
  proposal.after_poses.back().translation.x() += .01;
  if (fuse_landmarks)
    proposal.geometry.pairs.front().current_point = duplicate;
  else
    proposal.geometry.pairs.front().current_point = -1;
  BindProposal(proposal, owner);
  std::promise<bool> accepted;
  Relocalizer relocalizer;
  AsyncLoopSession session(
      [&](const auto&, const auto& publish, const auto&) {
        accepted.set_value(publish(proposal).accepted);
      },
      output);
  session.EnqueueKeyframe(fixture.frames[2], &fixture.frames[1], {});
  session.Drain(owner, relocalizer);
  Check(accepted.get_future().get() && local_ba.Load()->running == 1,
        "Loop must commit while the old local BA solve is still running");
  if (fuse_landmarks)
    Check(session.fusion().Representative(duplicate) == 0 &&
              owner.Observers(duplicate).empty(),
          "Fusion must commit while a pre-correction BA is still running");
  const auto token = owner.CurrentToken();
  const auto pose = owner.Read().frames[2].pose;
  fixture.gate->Release();
  local_ba.Finish(owner, {}, telemetry);
  const auto feedback = owner.TakeFeedbackEvents();
  Check(feedback.size() == 1 && !feedback.front().applied &&
            feedback.front().reason == "stale geometry generation" &&
            owner.CurrentToken().geometry_generation ==
                token.geometry_generation &&
            SamePose(owner.Read().frames[2].pose, pose) &&
            local_ba.Load()->stopping,
        "EOF local BA must drain and reject the pre-correction result");
}

void TestCorrectionUsesReclaimedReference(const std::filesystem::path& output) {
  std::vector<keyframe::StereoFrame> frames;
  std::vector<keyframe::Landmark> points;
  Relocalizer relocalizer;
  Setup(frames, points, relocalizer);
  frames[3].keyframe = true;
  frames[3].anchor = 3;
  for (auto& frame : frames) frame.timestamp = 100 + frame.id;
  const auto directory = output / "observations";
  std::filesystem::create_directories(directory);
  StereoConfig config;
  config.reclaim_retired_payloads = true;
  config.ba_window = 2;
  config.local_ba_budget.fixed_frames = 0;
  backend_load_test::Fixture fixture;
  keyframe::LocalMappingBackend owner(fixture.camera, config, fixture.session,
                                      fixture.factory, true);
  owner.Import(frames, points, {0, 2, 3, 4});
  owner.RetireTrackingKeyframe(2);
  owner.RetireLocalBaKeyframe(2);
  Check(owner.ReclaimRetiredKeyframePayloads(directory, {}) == 1,
        "Test requires a physically reclaimed reference keyframe");

  auto proposal = MakeProposal(frames);
  proposal.base_epoch = 0;
  proposal.keyframe_ids.push_back(3);
  proposal.keyframe_ids.push_back(4);
  proposal.before_poses.push_back(frames[3].pose);
  proposal.before_poses.push_back(frames[4].pose);
  proposal.after_poses.push_back(frames[3].pose);
  proposal.after_poses.push_back(frames[4].pose);
  proposal.geometry.reference = 2;
  proposal.geometry.current = 4;
  proposal.geometry.pairs.front().reference_point = 1;
  proposal.geometry.pairs.front().current_point = 2;
  BindProposal(proposal, owner);

  uint64_t epoch = 0;
  keyframe::StereoMapFusion fusion;
  keyframe::LoopEvent event;
  const auto apply = [&] {
    return keyframe::ApplyAsyncLoopCorrection(proposal, epoch, owner, fusion,
                                              relocalizer, event, nullptr,
                                              nullptr, {});
  };
  const auto hidden_directory = output / "unavailable";
  std::filesystem::rename(directory, hidden_directory);
  const bool missing_archive_accepted = apply();
  std::filesystem::rename(hidden_directory, directory);
  Check(!missing_archive_accepted && epoch == 0 &&
            event.reason == "loop_archive_unavailable",
        "Missing archive payload must reject the proposal before map writes");
  Check(apply(), "Archived reference must participate in correction");
  Check(epoch == 1 && owner.Observations(2).size() == 0 &&
            owner.Read()
                .frames[2]
                .pose.Transform(owner.Read().points[1].position)
                .isApprox(frames[2].pose.Transform(points[1].position), 1e-10),
        "The archived landmark host must determine the point correction");
  Check(!apply() && epoch == 1,
        "Replaying the archived reference constraint must not change the map");
}

void TestFusionUsesArchivedObservationEvidence(
    const std::filesystem::path& output, bool common_archived_observer) {
  backend_load_test::Fixture fixture;
  StereoConfig config;
  config.reclaim_retired_payloads = true;
  config.ba_window = 2;
  config.local_ba_budget.fixed_frames = 0;
  keyframe::LocalMappingBackend owner(fixture.camera, config, fixture.session,
                                      fixture.factory, true);
  std::vector<keyframe::Landmark> points(2);
  points[0].position = points[1].position = {0., 0., 4.};
  std::vector<keyframe::StereoFrame> frames(4);
  for (int i = 0; i < 4; ++i) {
    frames[i].id = frames[i].anchor = i;
    frames[i].timestamp = 100 + i;
    frames[i].keyframe = true;
  }
  const float x = fixture.camera.cx, y = fixture.camera.cy;
  const float right = x - fixture.camera.fx * fixture.camera.baseline / 4.;
  frames[1].observations.push_back({0, {x, y}, right, y});
  if (common_archived_observer) {
    frames[1].observations.push_back({1, {x + .5F, y}, right + .5F, y});
    frames[2].observations.push_back({0, {x, y}, right, y});
  }
  frames[3].observations.push_back({1, {x, y}, right, y});
  owner.Import(frames, points, {0, 1, 2, 3});
  owner.RetireTrackingKeyframe(1);
  owner.RetireLocalBaKeyframe(1);
  const auto directory = output / "observations";
  Check(owner.ReclaimRetiredKeyframePayloads(directory, {}) ==
            frames[1].observations.size(),
        "Fixture must reclaim the endpoint's stereo observations");
  auto geometry = Geometry(3);
  // For the conflict case the only joint observer is an archived frame
  // outside the pair, so loading the endpoints alone cannot see the conflict.
  geometry.reference = common_archived_observer ? 2 : 1;
  keyframe::StereoMapFusion fusion;
  auto snapshot = std::make_shared<const keyframe::StereoMapFusion>();
  const auto initial_token = owner.CurrentToken();
  const auto status = keyframe::ApplyAsyncLoopFusion(geometry, owner, fusion,
                                                     snapshot, true, true);
  using keyframe::LoopFusionStatus;
  Check(status == (common_archived_observer ? LoopFusionStatus::kUnchanged
                                            : LoopFusionStatus::kCommitted),
        "Archived observations must supply endpoint evidence and common "
        "observers");
  Check(owner.Observations(1).size() == 0 &&
            owner.Read().frames[1].observations.capacity() == 0 &&
            owner.Observers(1) == (common_archived_observer
                                       ? std::vector<int>{3}
                                       : std::vector<int>{}) &&
            snapshot->Representative(1) == (common_archived_observer ? 1 : 0) &&
            owner.CurrentToken().geometry_generation ==
                initial_token.geometry_generation +
                    (common_archived_observer ? 0 : 1),
        "Fusion must leave archival payload reclaimed and update the live "
        "index atomically");
}

void TestRawFusionValidatesBothSensorRows(bool wrong_right_row) {
  using namespace keyframe;
  const Camera camera{210, 205, 320, 240, .16};
  const CameraCalibration calibration{CameraProjection::kKannalaBrandt4,
                                      640,
                                      480,
                                      {210, 205, 320, 240},
                                      {.025, -.003, .0004, 0}};
  const Eigen::Matrix4d left = Eigen::Matrix4d::Identity();
  Eigen::Matrix4d right = left;
  right.topLeftCorner<3, 3>() =
      Eigen::AngleAxisd(.09, Vector3::UnitX()).toRotationMatrix();
  right.topRightCorner<3, 1>() = Vector3(.16, .015, .008);
  const auto model = std::make_shared<const StereoModelContext>(
      calibration, calibration, left, right);
  ImageGeometrySpec left_spec;
  left_spec.source_model = left_spec.working_model =
      MakeCameraModel(calibration);
  left_spec.calibration_version = left_spec.working_calibration_version =
      model->fingerprint();
  left_spec.processing_version = "raw-loop-fusion-test";
  auto right_spec = left_spec;
  right_spec.camera_id = right_spec.source_camera_id = 1;
  const auto sensor = std::make_shared<const StereoObservationGeometry>(
      camera, model, model, ImageGeometry(left_spec),
      ImageGeometry(right_spec));
  const auto session = NewObservationSession();
  auto factory =
      std::make_shared<const StereoFactorFactory>(camera, sensor, session);
  StereoConfig config;
  config.image_mode = StereoImageMode::kRawModel;
  LocalMappingBackend owner(camera, config, session, factory, true);
  std::vector<Landmark> points(2);
  points[0].position = points[1].position = {1.1, .6, 2.4};
  std::vector<StereoFrame> frames(2);
  frames[1].pose.translation.x() = -.15;
  for (int i = 0; i < 2; ++i) {
    auto& frame = frames[i];
    frame.id = frame.anchor = i;
    frame.timestamp = 100 + i;
    frame.keyframe = true;
    Eigen::Vector2d l, r;
    const auto p = frame.pose.Transform(points[i].position);
    Check(model->rig().ProjectLeft(p, l) && model->rig().ProjectRight(p, r),
          "Raw stereo fixture point must project in both physical cameras");
    frame.observations.push_back(
        {i,
         {float(l.x()), float(l.y())},
         float(r.x()),
         float(r.y() + (i && wrong_right_row ? 12 : 0))});
  }
  owner.Import(frames, points, {0, 1});
  auto geometry = Geometry(1);
  StereoMapFusion fusion;
  auto snapshot = std::make_shared<const StereoMapFusion>();
  const auto status =
      ApplyAsyncLoopFusion(geometry, owner, fusion, snapshot, true, true);
  Check(status == (wrong_right_row ? LoopFusionStatus::kUnchanged
                                   : LoopFusionStatus::kCommitted),
        "Raw fusion must check the actual right row with the camera model");
  Check(snapshot->Representative(1) == (wrong_right_row ? 1 : 0),
        "Bad raw fusion must preserve formal map point IDs");
}

std::string RunCliAndCaptureError(std::vector<std::string> arguments) {
  std::vector<char*> argv;
  argv.reserve(arguments.size());
  for (std::string& argument : arguments) argv.push_back(argument.data());
  try {
    keyframe::RunEuroc(static_cast<int>(argv.size()), argv.data());
  } catch (const std::exception& error) {
    return error.what();
  }
  return {};
}

void TestMandatoryAsyncCli() {
  for (const std::string option :
       {"--loop-closure", "--no-loop-closure", "--global-loop-closure",
        "--async-loop-closure", "--loop-detect-only", "--pose-graph",
        "--async-pose-graph-only", "--local-landmark-fusion"})
    Check(RunCliAndCaptureError({"async-loop-test", option}) ==
              "Unknown EuRoC option: " + option,
          "Removed alternative loop CLI must fail");
  Check(RunCliAndCaptureError(
            {"async-loop-test", "--async-loop-keyframe-stride", "0"}) ==
            "--async-loop-keyframe-stride must be positive",
        "A nonpositive sampling stride must be rejected");
  Check(RunCliAndCaptureError({"async-loop-test", "--loop-vocabulary",
                               "missing-loop-vocab.fbow", "--baseline",
                               "--euroc-dir", "missing-euroc"})
                .find("FBoW vocabulary") != std::string::npos,
        "Baseline must still require a vocabulary before opening the dataset");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::filesystem::path output =
        argc > 1 ? argv[1] : "test_output/async_loop_integration";
    TestDrainPumpsAndAcknowledgesOnFrontendThread(output / "drain");
    TestReplayBoundaries(output / "replay");
    TestCancelStopsQueuedWorkAndJoins(output / "cancel");
    TestCorrectionWithAndWithoutLandmarkFusion(output / "fusion_sync", false);
    TestCorrectionWithAndWithoutLandmarkFusion(output / "invalid_fusion", false,
                                               true);
    TestCorrectionWithAndWithoutLandmarkFusion(output / "no_fusion_pairs",
                                               true);
    TestCorrectionWithAndWithoutLandmarkFusion(output / "fusion_deferred",
                                               false, false, true);
    TestGraphCorrectionInvalidatesRunningLocalBa(output / "parallel_ba", false);
    TestGraphCorrectionInvalidatesRunningLocalBa(output / "parallel_fusion_ba",
                                                 true);
    TestCorrectionUsesReclaimedReference(output / "archived_reference");
    TestFusionUsesArchivedObservationEvidence(output / "archived_fusion",
                                              false);
    TestFusionUsesArchivedObservationEvidence(output / "archived_conflict",
                                              true);
    TestRawFusionValidatesBothSensorRows(false);
    TestRawFusionValidatesBothSensorRows(true);
    TestBeforePublishFailureLeavesFrontendStateUnchanged();
    TestMandatoryAsyncCli();
    std::cout << "Async loop integration tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
