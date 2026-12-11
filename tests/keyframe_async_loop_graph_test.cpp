#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "tiger_vslam/async_loop_graph.h"

namespace {
using keyframe::AsyncLoopAck;
using keyframe::AsyncLoopGraph;
using keyframe::AsyncLoopTask;
using keyframe::CameraPose;
using keyframe::LoopGeometryResult;
using keyframe::PreparedAsyncLoopGraph;
using keyframe::Vector3;

void Check(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

CameraPose Pose(const Vector3& translation, const Vector3& axis, double angle) {
  CameraPose pose;
  pose.rotation =
      Eigen::AngleAxisd(angle, axis.normalized()).toRotationMatrix();
  pose.translation = translation;
  return pose;
}

AsyncLoopTask Keyframe(int id, const CameraPose& frontend_pose,
                       uint64_t source_epoch = 0) {
  AsyncLoopTask task;
  task.frame.id = id;
  task.frame.keyframe = true;
  task.frame.pose = frontend_pose;
  task.source_epoch = source_epoch;
  return task;
}

LoopGeometryResult Loop(const AsyncLoopGraph& graph) {
  const auto& ids = graph.keyframe_ids();
  const auto& poses = graph.graph_poses();
  const CameraPose predicted =
      keyframe::Compose(poses[0], keyframe::Inverse(poses.back()));
  LoopGeometryResult geometry;
  geometry.reference = ids.front();
  geometry.current = ids.back();
  geometry.accepted = true;
  geometry.matches = 42;
  geometry.inliers = 31;
  geometry.reason = "synthetic";
  geometry.constraint.information_diagonal = {
      277.777777777778, 277.777777777778, 277.777777777778,
      4444.44444444444, 4444.44444444444, 4444.44444444444};
  geometry.current_from_reference =
      keyframe::Compose(Pose({.035, -.018, .012}, {.3, 1, -.2}, .013),
                        keyframe::Inverse(predicted));
  return geometry;
}

void TestMonocularLoopKeepsTheActiveWindowInOneChart() {
  AsyncLoopGraph graph;
  graph.SetMonocular(true, 3);
  std::vector<CameraPose> live;
  for (int i = 0; i < 6; ++i) {
    live.push_back(Pose({-.3 * i, .04 * i, .02 * i}, {0, 1, 0}, .025 * i));
    auto task = Keyframe(10 * i, live.back());
    if (i > 0) {
      task.has_previous = true;
      task.previous_from_current =
          keyframe::Compose(live[i - 1], keyframe::Inverse(live[i]));
    }
    graph.Remember(task);
  }
  auto geometry = Loop(graph);
  geometry.constraint.scale = .95;
  const auto prepared = graph.PrepareLoop(geometry, .73, {}, {}, &live);
  Check(prepared.usable(), "A small loop discrepancy must be solvable");
  const auto& proposal = prepared.proposal();
  Check(proposal.mono_active_start_frame == 30 &&
            proposal.after_sim3.size() == live.size(),
        "Graph must restore the full list of keyframes after optimization");
  const Vector3 point(.3, 1.2, 2.0);
  const auto correction = [&](size_t i) {
    return keyframe::Sim3::Compose(proposal.after_sim3[i],
                                   proposal.before_sim3[i].inverse());
  };
  const auto active = correction(3);
  Check(std::abs(active.scale - 1.) > 1e-3 &&
            (active * point - correction(4) * point).norm() < 1e-10 &&
            (active * point - correction(5) * point).norm() < 1e-10,
        "All active keyframes must receive the same nontrivial Sim3");
  Check((correction(0) * point - point).norm() < 1e-10,
        "The fixed first keyframe must keep its original scale and pose");
}

void TestRelativeGraphProposalAndAckCommit() {
  AsyncLoopGraph graph;
  const CameraPose root = Pose({.2, -.4, .1}, {1, 2, .5}, .17);
  AsyncLoopTask first = Keyframe(10, root);
  graph.Remember(first);

  AsyncLoopTask second = Keyframe(30, Pose({4, 2, -1}, {.1, 1, .3}, -.2));
  second.has_previous = true;
  second.previous_from_current = Pose({-.8, .14, .03}, {.2, .8, 1}, .08);
  graph.Remember(second);
  const CameraPose expected_second =
      keyframe::Compose(keyframe::Inverse(second.previous_from_current), root);
  Check(
      (graph.graph_poses()[1].translation - expected_second.translation)
                  .norm() < 1e-12 &&
          (graph.graph_poses()[1].rotation - expected_second.rotation).norm() <
              1e-12,
      "Graph must integrate relative odometry from the fixed root pose");

  AsyncLoopTask third = Keyframe(50, Pose({8, -1, .2}, {1, -.2, .4}, .31));
  third.has_previous = true;
  third.previous_from_current = Pose({-.9, .06, -.04}, {.7, .2, 1}, -.11);
  graph.Remember(third);
  Check(graph.edges().size() == 2 &&
            graph.keyframe_ids() == std::vector<int>({10, 30, 50}),
        "Each appended keyframe must add one odometry edge in frame-ID order");
  Check(std::abs(graph.edges()[0].translation_sigma_m - .03) < 1e-12 &&
            std::abs(graph.edges()[0].rotation_sigma_rad - .01) < 1e-12,
        "Odometry weights must retain the approved units and values");

  PreparedAsyncLoopGraph rejected_candidate =
      graph.PrepareLoop(Loop(graph), .73);
  Check(rejected_candidate.usable(), "Synthetic loop should solve");
  auto live = graph.graph_poses();
  live[1].translation += Vector3(.18, -.07, .03);
  live[2].translation += Vector3(.30, -.09, .02);
  auto live_geometry = Loop(graph);
  live_geometry.current_from_reference =
      keyframe::Compose(live.back(), keyframe::Inverse(live.front()));
  const auto snapshot = graph.PrepareLoop(live_geometry, .73, {}, {}, &live);
  Check(snapshot.usable() &&
            snapshot.proposal().before_poses[2].translation.isApprox(
                live[2].translation) &&
            snapshot.proposal().solve.initial_cost < 1e-12,
        "A loop agreeing with the live map must start with consistent edges");
  auto stronger = Loop(graph);
  for (auto& weight : stronger.constraint.information_diagonal) weight *= 4;
  const auto stronger_candidate = graph.PrepareLoop(stronger, .73);
  Check(stronger_candidate.usable() &&
            stronger_candidate.proposal().solve.initial_cost >
                rejected_candidate.proposal().solve.initial_cost,
        "Constraint information must affect the graph residual");
  stronger.constraint.information_diagonal[0] = -1;
  Check(!graph.PrepareLoop(stronger, .73).usable(),
        "Invalid information must reject the loop proposal");
  auto inconsistent = Loop(graph);
  inconsistent.current_from_reference.translation.x() += 50;
  Check(!graph.PrepareLoop(inconsistent, .73).usable(),
        "A gross post-fit loop residual must reject an otherwise usable solve");
  auto overconfident = live_geometry;
  overconfident.current_from_reference.translation.x() += 2;
  for (auto& weight : overconfident.constraint.information_diagonal)
    weight *= 1e6;
  const auto stretched = graph.PrepareLoop(overconfident, .73, {}, {}, &live);
  Check(stretched.proposal().solve.usable && !stretched.usable() &&
            stretched.proposal().constraint.reason ==
                "graph_odometry_residual_rejected",
        "Fitting a loop must not severely stretch an adjacent odometry edge");
  Check((rejected_candidate.proposal().before_poses.front().translation -
         rejected_candidate.proposal().after_poses.front().translation)
                    .norm() == 0 &&
            (rejected_candidate.proposal().before_poses.front().rotation -
             rejected_candidate.proposal().after_poses.front().rotation)
                    .norm() == 0,
        "Pose-graph optimization must preserve the fixed gauge exactly");
  AsyncLoopAck nack;
  nack.sequence = 7;
  nack.base_epoch = graph.committed_epoch();
  nack.accepted = false;
  Check(!graph.Commit(rejected_candidate, nack) &&
            graph.committed_epoch() == 0 && graph.edges().size() == 2,
        "A rejected ACK must not commit loop edges or corrected poses");

  PreparedAsyncLoopGraph accepted_candidate =
      graph.PrepareLoop(Loop(graph), .73);
  AsyncLoopAck ack;
  ack.sequence = 8;
  ack.base_epoch = 0;
  ack.accepted = true;
  ack.event.reference = 10;
  ack.event.current = 50;
  AsyncLoopAck wrong_endpoints = ack;
  wrong_endpoints.event.current = 30;
  Check(!graph.Commit(accepted_candidate, wrong_endpoints) &&
            graph.committed_epoch() == 0 && graph.edges().size() == 2,
        "ACK event endpoints must match its prepared loop transaction");
  Check(graph.Commit(accepted_candidate, ack),
        "A matching accepted ACK must commit the prepared graph");
  Check(graph.committed_epoch() == 1 && graph.edges().size() == 3,
        "Accepted graph commit must add one loop edge and advance one epoch");
  Check(!graph.Commit(accepted_candidate, ack),
        "A committed graph candidate must not be committed twice");

  AsyncLoopTask old_snapshot = Keyframe(70, Pose({9, 2, 1}, {1, 1, .2}, .2));
  old_snapshot.source_epoch = 0;
  old_snapshot.has_previous = true;
  old_snapshot.previous_from_current = Pose({-.6, .02, .08}, {.3, 1, .4}, .05);
  graph.Remember(old_snapshot);
  Check(
      graph.keyframe_ids().back() == 70 && graph.edges().size() == 4,
      "A queued old-epoch packet must extend the graph without dropping loops");

  AsyncLoopTask future_snapshot = Keyframe(90, CameraPose{}, 2);
  future_snapshot.has_previous = true;
  future_snapshot.previous_from_current = CameraPose{};
  bool future_rejected = false;
  try {
    graph.Remember(future_snapshot);
  } catch (const std::invalid_argument&) {
    future_rejected = true;
  }
  Check(future_rejected && graph.keyframe_ids().back() == 70,
        "A future-epoch packet must be rejected without graph mutation");

  AsyncLoopTask invalid = Keyframe(90, CameraPose{});
  invalid.has_previous = true;
  invalid.previous_from_current.translation.x() =
      std::numeric_limits<double>::quiet_NaN();
  bool invalid_rejected = false;
  try {
    graph.Remember(invalid);
  } catch (const std::invalid_argument&) {
    invalid_rejected = true;
  }
  Check(invalid_rejected && graph.keyframe_ids().back() == 70,
        "Non-finite relative odometry must leave graph state unchanged");
}
void TestIndependentLoopEvidence() {
  std::vector<keyframe::StereoPoseGraphEdge> edges(3);
  edges[0].from = 11;
  edges[0].to = 31;
  edges[1].from = 10;
  edges[1].to = 21;
  edges[1].loop = true;
  edges[2].from = 7;
  edges[2].to = 20;
  edges[2].loop = true;
  Check(keyframe::FindNearbyCommittedLoop(edges, 11, 31) == &edges[1],
        "Committed support must remain reachable after the detector cooldown");
  Check(!keyframe::FindNearbyCommittedLoop(edges, 11, 70),
        "A distant or purely odometry edge is not independent loop support");
  std::vector<CameraPose> poses{Pose({.5, .2, .1}, {1, 0, 1}, .35),
                                Pose({.7, -.1, .1}, {0, 1, 1}, .16),
                                Pose({1., .3, -.4}, {0, 1, 0}, .21),
                                Pose({1.4, .1, -.3}, {1, 0, 0}, .11)};
  using keyframe::Compose;
  using keyframe::Inverse;
  const auto supporting = Compose(poses[2], Inverse(poses[0]));
  const auto proposed = Compose(poses[3], Inverse(poses[1]));
  const auto honest = keyframe::CompareLoopEvidence(
      proposed, supporting, poses[1], poses[3], poses[0], poses[2]);
  Check(honest.consistent && honest.translation_error_m < 1e-10 &&
            honest.rotation_error_rad < 1e-10,
        "Nearby independent edge must transport into the candidate chart");
  const auto wrong = Compose(Pose({.8, 0., 0.}, {0, 0, 1}, .35), proposed);
  const auto conflict = keyframe::CompareLoopEvidence(
      wrong, supporting, poses[1], poses[3], poses[0], poses[2]);
  Check(!conflict.consistent && conflict.translation_error_m > .5 &&
            conflict.rotation_error_rad > .2,
        "A conflicting independent edge must veto the candidate before PGO");
}

void TestPoseGraphBudgetRejectsAnUnstartedSolve() {
  const std::vector<CameraPose> poses(2);
  keyframe::StereoPoseGraphEdge edge;
  edge.from = 0;
  edge.to = 1;
  const auto result = keyframe::OptimizeStereoPoseGraph(
      poses, {edge}, 50,
      [] { std::this_thread::sleep_for(std::chrono::milliseconds(3)); }, {},
      1.0);
  Check(!result.usable && result.budget_exhausted && result.iterations == 0,
        "An expired graph budget must not publish an unstarted solve");
}
}  // namespace

int main() {
  try {
    TestMonocularLoopKeepsTheActiveWindowInOneChart();
    TestRelativeGraphProposalAndAckCommit();
    TestIndependentLoopEvidence();
    TestPoseGraphBudgetRejectsAnUnstartedSolve();
    std::cout << "Async loop graph tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
