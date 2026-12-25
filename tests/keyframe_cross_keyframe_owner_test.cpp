#include <iostream>

#include "keyframe_landmark_origins_fixture.h"
#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/depth_loss.h"
#include "tiger_vslam/local_map_snapshot.h"

namespace {
using namespace origins_test;
void DelayedRelocalizerIndex() {
  Relocalizer index;
  const cv::Mat image(240, 320, CV_8U, cv::Scalar(90));
  StereoFrame first, second;
  first.observations = {{0, {100, 100}}};
  second.id = 1;
  second.observations = {{1, {110, 110}}};
  index.Remember(image, first);
  index.Remember(image, second);
  first.observations = {{2, {120, 120}}};
  index.Remember(image, first, true);
  const auto entries = index.ExportEntries();
  Check(entries.size() == 2 && entries[0].frame_id == 0 &&
            entries[0].point_ids == std::vector<int>({0, 2}) &&
            entries[0].descriptors.rows == 2 && entries[1].frame_id == 1,
        "delayed birth did not extend the original relocalization entry");
}
void PreferReliableStereo(bool raw) {
  Fixture fixture(raw);
  fixture.config.cross_keyframe_landmarks = true;
  LocalMappingBackend owner(fixture.camera, fixture.config, fixture.session,
                            fixture.factory);
  fixture.Initialize(owner);
  auto proposed = fixture.Proposal(owner);
  const auto& rig = fixture.factory->geometry()->workingModel()->rig();
  const Vector3 far(4, -2, 45);
  Eigen::Vector2d left, right;
  Check(rig.ProjectLeft(far, left) && rig.ProjectRight(far, right),
        "invalid far stereo seed fixture");
  proposed.seeds.push_back({{-1,
                             {float(left.x()), float(left.y())},
                             float(right.x()),
                             float(right.y())},
                            far});
  owner.Process(*owner.Admit(std::move(proposed)).ticket);
  Consistent(owner, 60, 2);
  Check(owner.DeferredStereoPixels() ==
            std::vector<cv::Point2f>{{float(left.x()), float(left.y())}},
        "weak stereo observation unavailable for temporal matching");

  auto recovery = fixture.Proposal(owner);
  const auto& old = owner.Read().frames.back().observations;
  recovery.frame.observations.assign(old.begin(), old.begin() + 25);
  recovery.seeds.assign(5, {{-1,
                             {float(left.x()), float(left.y())},
                             float(right.x()),
                             float(right.y())},
                            far});
  const auto& recovered =
      owner.Process(*owner.Admit(std::move(recovery)).ticket);
  Check(recovered.keyframe && recovered.observations.size() == 25 &&
            owner.Read().points.size() == 60,
        "weak stereo vetoed a recovery keyframe or entered the map");
}
void SparseStereoRefill() {
  // Exercise the admission boundary itself. Two new good depths can
  // complement a surviving visual pose. Neither creates the pose.
  const auto check = [](int tracked, int strong, int weak, bool vi,
                        bool history, const char* status, bool expected) {
    Fixture fixture;
    fixture.config.stereo_depth_filter = true;
    fixture.config.weak_depth_rescue = true;
    if (vi) fixture.config.online_vislam = PreintegrationMethod::kTangent;
    fixture.config.multiview_odometry = history;
    LocalMappingBackend owner(fixture.camera, fixture.config, fixture.session,
                              fixture.factory);
    fixture.Initialize(owner);
    auto proposal = fixture.Proposal(owner.CurrentToken(), strong);
    proposal.frame.status = status;
    const auto& previous = owner.Read().frames.back().observations;
    proposal.frame.observations.assign(previous.end() - tracked, previous.end());
    for (int i = 0; i < weak; ++i) {
      const Vector3 p(i + 1., -1., 25.);
      const auto& rig = fixture.factory->geometry()->workingModel()->rig();
      Eigen::Vector2d a, b;
      Check(rig.ProjectLeft(p, a) && rig.ProjectRight(p, b), "weak seed");
      proposal.seeds.push_back({{-1, {float(a.x()), float(a.y())},
                                 float(b.x()), float(b.y())}, p});
    }
    const auto ticket = owner.Admit(std::move(proposal)).ticket;
    Check(ticket.has_value(), "sparse proposal unexpectedly rejected");
    try {
      const auto& frame = owner.Process(*ticket);
      Check(expected && frame.observations.size() == size_t(tracked + strong + weak),
            "invalid sparse keyframe promotion");
      Consistent(owner, 30 + strong + weak, 2);
    } catch (const InsufficientKeyframeSupport&) {
      Check(!expected, "useful stereo refill discarded");
      Consistent(owner, 30, 1);
    }
  };
  check(16, 2, 0, true, true, "tracking", true);
  check(16, 1, 1, true, true, "tracking", false);
  check(15, 2, 0, true, true, "tracking", false);
  check(14, 4, 0, true, true, "tracking", false);
  check(16, 2, 0, true, true, "imu_supported", false);
  check(16, 2, 0, true, false, "tracking", false);
  check(16, 2, 0, false, false, "tracking", false);
}
void WeakDepthRescue(bool raw) {
  Fixture fixture(raw);
  fixture.config.cross_keyframe_landmarks = false;
  fixture.config.stereo_depth_filter = true;
  fixture.config.weak_depth_rescue = true;
  LocalMappingBackend owner(fixture.camera, fixture.config, fixture.session,
                            fixture.factory);
  fixture.Initialize(owner);
  const auto& rig = fixture.factory->geometry()->workingModel()->rig();
  const auto weak = [&](double depth) {
    const Vector3 p(1, -1, depth);
    Eigen::Vector2d a, b;
    Check(rig.ProjectLeft(p, a) && rig.ProjectRight(p, b), "weak seed");
    return StereoSeed{{-1, {float(a.x()), float(a.y())}, float(b.x()),
                       float(b.y())}, p};
  };
  // Weak candidates precede reliable seeds. The decision must not depend on
  // arrival order, and only the best weak candidates should fill the budget.
  auto proposal = fixture.Proposal(owner);
  proposal.seeds.insert(proposal.seeds.begin(), 120, weak(20));
  proposal.seeds.insert(proposal.seeds.begin(), weak(45));
  const auto& frame = owner.Process(*owner.Admit(std::move(proposal)).ticket);
  Check(frame.observations.size() == 150 &&
            owner.DeferredStereoPixels().size() == 1 &&
            owner.DeferredStereoPixels().front() == weak(45).measurement.pixel,
        "rescue must cap refill and defer the least reliable candidate");
  Consistent(owner, 180, 2);
  const auto& obs = frame.observations.front();
  const float info = owner.Read().points.at(obs.point).depth_information;
  Check(info > 0 && info < 1 && obs.weight == 1 &&
            owner.Read().points.back().depth_information == 1,
        "rescue must scale only weak points and preserve patch weights");
  SnapshotRequirements request;
  request.point_ids = {obs.point};
  const auto snapshot = owner.CaptureSnapshot(request, {});
  Check(snapshot->FindPoint(obs.point) &&
            snapshot->FindPoint(obs.point)->depth_information == info,
        "tracking snapshot lost depth information");
  std::unique_ptr<ceres::LossFunction> loss(DepthWeightedHuber(2.5, info));
  for (double e : {1., 16.}) {
    double weighted[3], reference[3];
    loss->Evaluate(e, weighted);
    ceres::HuberLoss(2.5).Evaluate(e, reference);
    for (int i = 0; i < 3; ++i)
      Check(std::abs(weighted[i] - info * reference[i]) < 1e-10,
            "depth multiplier changed the robust kernel");
  }
  const auto source = owner.CurrentToken();
  const auto xyz = owner.Read().points.at(obs.point).position;
  const auto poses = std::vector<std::pair<int, CameraPose>>{{frame.id, frame.pose}};
  Check(!owner.CommitVislamGeometry(source, poses, {{obs.point, xyz, info}}) &&
            owner.CurrentToken().revision == source.revision,
        "non-increasing promotion was accepted");
  Check(owner.CommitVislamGeometry(source, poses, {{obs.point, xyz, 1.f}}) &&
            !owner.CommitVislamGeometry(source, poses, {{obs.point, xyz}}) &&
            owner.CaptureSnapshot(request, {})->FindPoint(obs.point)
                    ->depth_information == 1.f &&
            snapshot->FindPoint(obs.point)->depth_information == info,
        "promotion changed the old snapshot or accepted a stale solve");
  auto stable = fixture.Proposal(owner);
  stable.frame.observations.assign(frame.observations.end() - 75,
                                   frame.observations.end());
  stable.seeds.insert(stable.seeds.begin(), weak(20));
  const auto& normal = owner.Process(*owner.Admit(std::move(stable)).ticket);
  Check(normal.observations.size() == 105 &&
            owner.DeferredStereoPixels().size() == 1,
        "stable support should restore the usual depth gate");

  // The same 45 reliable observations trigger rescue after a sudden drop,
  // then return to strict selection once support stops declining.
  for (bool falling : {true, false}) {
    auto batch = fixture.Proposal(owner);
    const auto& previous = owner.Read().frames.back().observations;
    batch.frame.observations.assign(previous.begin(), previous.begin() + 15);
    batch.seeds.push_back(weak(20));
    const auto& result = owner.Process(*owner.Admit(std::move(batch)).ticket);
    Check(result.observations.size() == (falling ? 46u : 45u) &&
              owner.DeferredStereoPixels().empty() == falling,
          "rescue did not adapt to the support drop");
  }

  fixture.config.cross_keyframe_landmarks = true;
  fixture.config.stereo_depth_filter = false;
  fixture.config.weak_depth_rescue = false;
  LocalMappingBackend unfiltered(fixture.camera, fixture.config, fixture.session,
                                 fixture.factory);
  fixture.Initialize(unfiltered);
  auto all = fixture.Proposal(unfiltered);
  all.seeds.push_back(weak(20));
  unfiltered.Process(*unfiltered.Admit(std::move(all)).ticket);
  Check(unfiltered.Read().points.size() == 61 &&
            unfiltered.Read().points.back().depth_information == 1 &&
            unfiltered.DeferredStereoPixels().empty(),
        "temporal triangulation forced depth filtering");
}
void AtomicBirth(bool raw) {
  Fixture fixture(raw);
  LocalMappingBackend owner(fixture.camera, fixture.config, fixture.session,
                            fixture.factory);
  fixture.Initialize(owner);
  auto intermediate = fixture.Proposal(owner);
  intermediate.frame.pose.translation.x() -= .25;
  intermediate.exposure_seconds = {.015, .025};
  owner.Process(*owner.Admit(std::move(intermediate)).ticket);
  auto current = fixture.Proposal(owner);
  current.frame.pose.translation.x() -= .5;
  current.exposure_seconds = {.02, .03};
  owner.Process(*owner.Admit(std::move(current)).ticket);
  Consistent(owner, 90, 3);
  const auto token = owner.CurrentToken();
  const auto old_host = owner.Observations(0);
  const auto old_support = owner.Observations(1);
  const auto old_current = owner.Observations(2);
  const auto& rig = fixture.factory->geometry()->workingModel()->rig();
  const Vector3 truth(.45, -.8, 3);
  Eigen::Vector2d a, b, c;
  Check(rig.ProjectLeft(owner.Read().frames[0].pose.Transform(truth), a) &&
            rig.ProjectLeft(owner.Read().frames[1].pose.Transform(truth), b) &&
            rig.ProjectLeft(owner.Read().frames[2].pose.Transform(truth), c),
        "invalid image point in cross-keyframe fixture");
  const CrossKeyframeMatch match{0,
                                 {float(a.x()), float(a.y())},
                                 {float(c.x()), float(c.y())},
                                 1,
                                 {float(b.x()), float(b.y())}};
  auto conflict = match;
  conflict.host_pixel = old_host.at(0).pixel;
  auto unsupported = match;
  unsupported.support_frame = -1;
  auto bad_support = match;
  bad_support.support_pixel.y += 8;
  Check(owner.CommitCrossKeyframeLandmarks(token, {unsupported, bad_support}) ==
                0 &&
            owner.CurrentToken().revision == token.revision,
        "missing or inconsistent support modified the map");
  const auto count =
      owner.CommitCrossKeyframeLandmarks(token, {conflict, match, match});
  Check(count == 1, "duplicate or conflicting cross-keyframe birth");
  Consistent(owner, 91, 3);
  const auto& point = owner.Read().points.back().position;
  Check((point - truth).norm() < 1e-4, "inaccurate cross-keyframe point");
  Check(owner.Observers(90) == std::vector<int>({0, 1, 2}) &&
            owner.KeyframeSupport(90) == 3 &&
            owner.PointState(90) == LandmarkState::kConfirmed &&
            owner.CurrentToken().geometry_generation ==
                token.geometry_generation + 1 &&
            old_host.size() == 30 && old_support.size() == 30 &&
            old_current.size() == 30,
        "index or generation inconsistent with atomic birth");
  const auto x = owner.Observations(0).at(30);
  const auto y = owner.Observations(1).at(30);
  const auto z = owner.Observations(2).at(30);
  Check(x.right < 0 && y.right < 0 && z.right < 0 &&
            x.binding->track == y.binding->track &&
            y.binding->track == z.binding->track &&
            x.binding->group != y.binding->group &&
            x.binding->measurements[0] != y.binding->measurements[0] &&
            x.binding->exposure_seconds[0] == .01 &&
            y.binding->measurements[0] != z.binding->measurements[0] &&
            y.binding->exposure_seconds[0] == .015 &&
            z.binding->exposure_seconds[0] == .02,
        "cross-frame measurements lost track, independent IDs or exposure");
  const auto origins = owner.LandmarkOrigins();
  const auto& origin = origins.origins[90];
  Check(origin.source == LandmarkSource::kCrossKeyframe &&
            origin.birth_keyframe == 2 && origin.cross_keyframe &&
            origin.cross_keyframe->host_keyframe == 0 &&
            origin.cross_keyframe->support_keyframe == 1 &&
            SameObservation(origin.cross_keyframe->host_measurement, x) &&
            SameObservation(origin.cross_keyframe->support_measurement, y) &&
            SameObservation(origin.measurement, z) &&
            origin.cross_keyframe->relative_sigma > 0 &&
            origin.cross_keyframe->parallax_radians > 0,
        "three-view origin missing");
  Reject([&] { owner.CommitCrossKeyframeLandmarks(token, {match}); });
  const auto fresh = owner.CurrentToken();
  Check(owner.CommitCrossKeyframeLandmarks(fresh, {match}) == 0 &&
            owner.CurrentToken().revision == fresh.revision,
        "repeat attachment unexpectedly changed the map");
  const auto snapshot =
      owner.CaptureSnapshot({}, fixture.config.tracking_budget);
  Check(snapshot->FindPoint(90) != nullptr, "new point missing in snapshot");
  const auto observation = [&](int id, const Vector3& position) {
    Eigen::Vector2d pixel;
    Check(rig.ProjectLeft(owner.Read().frames[id].pose.Transform(position),
                          pixel),
          "invalid budget fixture point");
    return cv::Point2f(float(pixel.x()), float(pixel.y()));
  };
  std::vector<CrossKeyframeMatch> more;
  for (int i = 0; i < 8; ++i) {
    const Vector3 position(-.75 + i * .22, -1.18, 3.);
    more.push_back({0, observation(0, position), observation(2, position), 1,
                    observation(1, position)});
  }
  auto ordinary = fixture.Proposal(owner).frame;
  owner.CommitOrdinary(std::move(ordinary), fresh);
  const auto latest = owner.CurrentToken();
  Reject([&] { owner.CommitCrossKeyframeLandmarks(fresh, more, 2); });
  Check(owner.CommitCrossKeyframeLandmarks(latest, more, 2) == 7 &&
            owner.Observations(3).size() == 0 &&
            owner.CurrentToken().reference_frame == 3,
        "multiple batches exceeded the per-keyframe birth budget");
  Consistent(owner, 98, 4);
}
void SupplementalAssociation(bool raw) {
  Fixture fixture(raw);
  LocalMappingBackend owner(fixture.camera, fixture.config, fixture.session,
                            fixture.factory);
  fixture.Initialize(owner);
  fixture.Initialize(owner);
  auto current = fixture.Proposal(owner);
  current.frame.pose.translation.x() -= .5;
  current.exposure_seconds = {.02, .03};
  owner.Process(*owner.Admit(std::move(current)).ticket);

  const auto token = owner.CurrentToken();
  const auto host = owner.Observations(0);
  const auto before = owner.Observations(2);
  const auto& rig = fixture.factory->geometry()->workingModel()->rig();
  Eigen::Vector2d pixel;
  Check(rig.ProjectLeft(owner.Read().frames[2].pose.Transform(
                            owner.Read().points[0].position),
                        pixel),
        "invalid supplemental projection fixture");
  const CrossKeyframeLink link{0, 0, {float(pixel.x()), float(pixel.y())}};
  const CrossKeyframeLink conflict{0, 0, before.at(0).pixel};
  const CrossKeyframeLink no_host{0, 30, link.current_pixel};
  CrossKeyframeLink inconsistent = link;
  inconsistent.current_pixel.y += 8;
  Check(owner.CommitCrossKeyframeLinks(
            token, {conflict, no_host, inconsistent, link, link}) == 1,
        "supplemental links accepted a conflict or lost a valid inlier");
  Consistent(owner, 90, 3);
  const auto added = owner.Observations(2).at(30);
  Check(owner.Observers(0) == std::vector<int>({0, 2}) &&
            owner.PointState(0) == LandmarkState::kConfirmed &&
            owner.CurrentToken().geometry_generation ==
                token.geometry_generation + 1 &&
            host.size() == 30 && before.size() == 30 &&
            owner.Observations(0).size() == 30 &&
            owner.ObservationStatistics().last_updated_frames == 1 &&
            added.right < 0 && added.right_y < 0 &&
            added.pixel == link.current_pixel &&
            added.binding->track == host.at(0).binding->track &&
            added.binding->group != host.at(0).binding->group &&
            added.binding->exposure_seconds[0] == .02,
        "supplemental link lost binding, index, or generation semantics");
  Reject([&] { owner.CommitCrossKeyframeLinks(token, {link}); });
  const auto fresh = owner.CurrentToken();
  Check(owner.CommitCrossKeyframeLinks(fresh, {link}) == 0 &&
            owner.CurrentToken().revision == fresh.revision,
        "repeat link unexpectedly changed the map");
}
}  // namespace
int main() {
  try {
    DelayedRelocalizerIndex();
    PreferReliableStereo(false);
    PreferReliableStereo(true);
    SparseStereoRefill();
    WeakDepthRescue(false);
    WeakDepthRescue(true);
    AtomicBirth(false);
    AtomicBirth(true);
    SupplementalAssociation(false);
    SupplementalAssociation(true);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
