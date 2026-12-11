#include "helpers/async_loop_correction_test_support.h"
#include "tiger_vslam/sim3_segment_correction.h"

namespace {
void TestMonocularCorrectionPreservesTailProjection() {
  using namespace keyframe;
  std::vector<StereoFrame> frames;
  std::vector<Landmark> points;
  Relocalizer relocalizer;
  Setup(frames, points, relocalizer);
  frames[4].observations.push_back({1, {123, 102}});
  StereoMapFusion fusion;
  uint64_t epoch = 5;
  LoopEvent event;
  auto proposal = MakeProposal(frames);
  proposal.monocular = true;
  for (const auto& pose : proposal.before_poses)
    proposal.before_sim3.push_back(CameraPoseToSim3(pose));
  proposal.after_sim3 = proposal.before_sim3;
  proposal.after_sim3[1].scale = 1.3;
  auto bad_gauge = proposal;
  bad_gauge.after_sim3.front().scale = 1.1;
  const auto before = Capture(frames, points, fusion, relocalizer, event, epoch);
  Check(!ApplyAsyncLoopCorrection(bad_gauge, epoch, frames, points, {0, 2, 4},
                                  fusion, relocalizer, event) &&
            SameSnapshot(before, frames, points, fusion, relocalizer, event,
                         epoch),
        "A displaced scale gauge must leave all live state untouched");
  const auto old_tail = frames[4].pose.Transform(points[1].position);
  const auto old_pose = frames[4].pose;
  Check(ApplyAsyncLoopCorrection(proposal, epoch, frames, points, {0, 2, 4},
                                 fusion, relocalizer, event),
        "A valid scale-aware correction must commit");
  Check((frames[4].pose.Transform(points[1].position) - 1.3 * old_tail).norm() <
            1e-9 && !SamePose(frames[4].pose, old_pose),
        "The live tail poses and their shared points must use the same scale");
  Check(fusion.Representative(1) == 1 && epoch == 6 &&
            SamePose(RelocalizerTestPeer::Pose(relocalizer, 2), frames[4].pose),
        "Scale-aware commit must preserve point IDs and refresh relocalization");
}

void TestSecondCorrectionUsesLatestBackendAndFrontendStates() {
  std::vector<StereoFrame> frames;
  std::vector<Landmark> points;
  Relocalizer relocalizer;
  Setup(frames, points, relocalizer);
  StereoMapFusion fusion;
  uint64_t epoch = 5;
  LoopEvent event;

  AsyncLoopProposal first = MakeProposal(frames);
  Check(
      keyframe::ApplyAsyncLoopCorrection(first, epoch, frames, points,
                                         {0, 2, 4}, fusion, relocalizer, event),
      "First accepted proposal must apply");
  Check(epoch == 6, "First accepted proposal must advance epoch once");

  // Frames 5 and 6 arrived after the first graph snapshot and commit.
  StereoFrame ordinary;
  ordinary.id = 5;
  ordinary.anchor = 4;
  ordinary.pose = keyframe::Compose(Pose({-.3, .11, .04}, {.7, .2, 1}, .08),
                                    frames[4].pose);
  ordinary.observations.push_back({2, {125, 102}, 115, 102, 1});
  frames.push_back(ordinary);
  points.push_back({{1.7, -.2, 5.8}});
  StereoFrame new_keyframe;
  new_keyframe.id = 6;
  new_keyframe.keyframe = true;
  new_keyframe.anchor = 6;
  new_keyframe.pose = keyframe::Compose(Pose({-.9, .3, .16}, {.3, -.6, 1}, .12),
                                        frames[4].pose);
  new_keyframe.observations.push_back({5, {100.5F, 100}, 90.5F, 100, 1});
  points.push_back({{2.1, .4, 6.2}});
  frames.push_back(new_keyframe);
  keyframe::RelocalizerTestPeer::Add(relocalizer, 6);

  const CameraPose graph_b0 = first.after_poses[0];
  const CameraPose graph_b2 = first.after_poses[1];
  const CameraPose enqueue_live_kf2 = frames[2].pose;
  const CameraPose enqueue_live_kf4 = frames[4].pose;
  const CameraPose enqueue_live_kf6 = frames[6].pose;
  const CameraPose relative_2_to_4 =
      keyframe::Compose(enqueue_live_kf2, keyframe::Inverse(enqueue_live_kf4));
  const CameraPose graph_b4 =
      keyframe::Compose(keyframe::Inverse(relative_2_to_4), graph_b2);
  const CameraPose relative_4_to_6 =
      keyframe::Compose(enqueue_live_kf4, keyframe::Inverse(enqueue_live_kf6));
  const CameraPose graph_b6 =
      keyframe::Compose(keyframe::Inverse(relative_4_to_6), graph_b4);

  // The frontend has since made a local BA update. The first node remains the
  // shared fixed gauge, while other nodes carry body-side offsets.
  frames[2].pose = keyframe::Compose(Pose({.05, -.02, .03}, {.2, 1, .4}, .027),
                                     frames[2].pose);
  frames[4].pose = keyframe::Compose(
      Pose({-.03, .04, .02}, {1, .5, -.2}, -.019), frames[4].pose);
  frames[5].pose = keyframe::Compose(Pose({.02, .01, -.03}, {.4, .1, 1}, .012),
                                     frames[5].pose);

  AsyncLoopProposal second;
  second.sequence = 2;
  second.base_epoch = epoch;
  second.keyframe_ids = {0, 2, 4, 6};
  second.before_poses = {graph_b0, graph_b2, graph_b4, graph_b6};
  second.after_poses = {
      graph_b0,
      keyframe::Compose(Pose({.12, -.03, .02}, {.8, .4, -.1}, .031), graph_b2),
      keyframe::Compose(Pose({-.08, .07, .04}, {.2, 1, .7}, -.043), graph_b4),
      keyframe::Compose(Pose({.06, .02, -.05}, {1, -.3, .2}, .026), graph_b6)};
  second.geometry = Geometry(6, 5);
  second.solve.usable = true;
  second.solve.initial_cost = 4;
  second.solve.final_cost = 1;
  second.solve.iterations = 21;

  const CameraPose live_b2 = frames[2].pose;
  const CameraPose live_b4 = frames[4].pose;
  const CameraPose live_b6 = frames[6].pose;
  const CameraPose expected2 = keyframe::Compose(
      live_b2,
      keyframe::Compose(keyframe::Inverse(graph_b2), second.after_poses[1]));
  const CameraPose expected4 = keyframe::Compose(
      live_b4,
      keyframe::Compose(keyframe::Inverse(graph_b4), second.after_poses[2]));
  const CameraPose expected6 = keyframe::Compose(
      live_b6,
      keyframe::Compose(keyframe::Inverse(graph_b6), second.after_poses[3]));
  const CameraPose ordinary_relative =
      keyframe::Compose(frames[5].pose, keyframe::Inverse(frames[4].pose));

  Check(keyframe::ApplyAsyncLoopCorrection(second, epoch, frames, points,
                                           {0, 2, 4, 6}, fusion, relocalizer,
                                           event),
        "Second accepted proposal must apply after local BA and new keyframe");
  Check(epoch == 7, "Second accepted proposal must advance epoch once");
  Check(SamePose(frames[0].pose, graph_b0) &&
            SamePose(frames[2].pose, expected2) &&
            SamePose(frames[4].pose, expected4) &&
            SamePose(frames[6].pose, expected6),
        "Second correction must use each current live pose against graph B/C");
  Check(SamePose(keyframe::Compose(frames[5].pose,
                                   keyframe::Inverse(frames[4].pose)),
                 ordinary_relative),
        "Ordinary tail must retain its latest anchor-relative pose");
  Check(SamePose(keyframe::RelocalizerTestPeer::Pose(relocalizer, 3),
                 frames[6].pose),
        "New relocalizer entry must receive the second committed pose");
  Check(fusion.Representative(5) == 0 &&
            frames[6].observations.front().point == 0,
        "Second proposal must fuse against the latest live map state");
}

}  // namespace

int main() {
  try {
    TestMonocularCorrectionPreservesTailProjection();
    TestSecondCorrectionUsesLatestBackendAndFrontendStates();
    std::cout << "Async loop correction gauge tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
