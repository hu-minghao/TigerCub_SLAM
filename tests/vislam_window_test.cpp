#include <ceres/normal_prior.h>

#include <algorithm>
#include <stdexcept>

#include "../src/frontend/vi_translation_recovery.h"
#include "../src/optimization/vislam_factors.h"
#include "../src/optimization/vislam_right_yaw.h"
#include "../src/optimization/vislam_refit.h"
#include "../src/optimization/vislam_tracking.h"
#include "../src/optimization/vislam_history.h"
#include "../src/optimization/vislam_history_tracking.h"
#include "../src/optimization/vislam_projection.h"
#include "../src/optimization/vislam_landmark_precision.h"
#include "../src/optimization/vislam_motion_scale.h"
#include "tiger_vslam/local_map_snapshot.h"
#include "../src/optimization/vislam_bootstrap.h"
#include "../src/optimization/vislam_inverse_depth.h"
#include "../src/optimization/vislam_load.h"
#include "../src/optimization/vislam_startup_scale.h"
#include "../src/optimization/vislam_rig.h"
#include "tiger_vslam/depth_loss.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace {
using namespace keyframe;
using namespace keyframe::inertial;
void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
const Camera camera{400, 400, 320, 240, .1};

void VisualFallbackOrigin() {
  auto pose = [](double yaw, double x) {
    return CameraPose{Eigen::AngleAxisd(yaw, Vector3::UnitZ()).toRotationMatrix(),
                      Vector3{x, .5 * x, -.1 * x}};
  };
  auto same = [](const CameraPose& a, const CameraPose& b) {
    return (a.translation - b.translation).norm() < 1.e-10 &&
           (a.rotation - b.rotation).norm() < 1.e-10;
  };
  VisualFallback bridge;
  const auto visual = pose(.4, 12.);
  const auto metric = pose(-.1, 1.);
  Check(same(bridge.Publish(1, visual, std::nullopt), visual) &&
            !bridge.Origin(1, visual),
        "No metric origin before the first VI publication");
  Check(same(bridge.Publish(2, visual, metric), metric),
        "A real VI output must pass through unchanged");
  const auto motion = pose(.03, .1);
  const auto expected = Compose(motion, metric);
  Check(same(bridge.Publish(3, Compose(motion, visual), std::nullopt), expected),
        "Timeout must preserve both visual motion and the VI origin");
  const auto updated_map = pose(.8, -2.);
  const auto origin = bridge.Origin(3, updated_map);
  Check(origin && same(Compose(updated_map, Inverse(*origin)), expected) &&
            !bridge.Origin(2, updated_map) && !bridge.Origin(4, updated_map),
        "Restart must use the matching published reference after a map change");
  // Velocity can survive a local restart even when the last joint fit
  // expires. Retain its gravity basis and re-anchor the IMU centre, not
  // just the left optical centre, to the last published exposure.
  const CameraPose bc = pose(.03, .14);
  CameraPose retained = pose(.7, -8.);
  retained.rotation = Eigen::AngleAxisd(.05, Vector3::UnitX()) * retained.rotation;
  const auto reset = bridge.Recenter(3, updated_map, bc, retained);
  const auto body = Compose(bc, Compose(updated_map, Inverse(reset)));
  Check((reset.rotation - retained.rotation).norm() < 1.e-12 &&
            (body.Center() - Compose(bc, expected).Center()).norm() < 1.e-10 &&
            same(bridge.Recenter(4, updated_map, bc, retained), retained),
        "Restart with velocity changed gravity or jumped to the visual origin");
  const auto recovered = pose(.5, 2.);
  Check(same(bridge.Publish(4, visual, recovered), recovered) &&
            same(bridge.Publish(5, visual, std::nullopt), recovered),
        "A fresh VI update must replace the fallback alignment");
}

void RecoveredAliases() {
  const Vector3 p(0, 0, 4);
  auto map = LocalMapSnapshot::Create({1, 0, 0, -1, 0, "camera", "noise"}, {},
                                      {{0, p}, {1, p, 0}, {2, p}, {3, p, 2},
                                       {4, p}, {5, p}}, {});
  StereoFrame frame;
  frame.observations.push_back({1, {10, 10}});
  std::vector<Observation> matches{{0, {50, 50}}, {6, {40, 40}},
                                   {3, {11, 11}}, {3, {30, 30}},
                                   {2, {55, 55}}, {4, {29, 31}},
                                   {4, {80, 80}}, {5, {90, 90}}};
  Check(AppendHistoryTracks(frame, *map, matches, 3) == 2 &&
            frame.observations[0].point == 1 &&
            frame.observations[1].point == 2 &&
            frame.observations[1].pixel == cv::Point2f(30, 30) &&
            frame.observations[2].point == 4 &&
            frame.observations[2].pixel == cv::Point2f(80, 80),
        "Recovered duplicate or retired landmarks in the local map");
  Check(AppendHistoryTracks(frame, *map, matches, 3) == 0 &&
            frame.observations.size() == 3,
        "Ignored the combined tracking budget");
  frame.observations.resize(1);
  cv::Mat allowed(90, 90, CV_8UC1, cv::Scalar(255));
  allowed.at<uchar>(30, 30) = 0;
  Check(AppendHistoryTracks(frame, *map, matches, 10, allowed) == 2 &&
            frame.observations[1].point == 2 &&
            frame.observations[1].pixel == cv::Point2f(55, 55) &&
            frame.observations[2].point == 4,
        "Masked or out-of-bounds history pixels must not reserve landmark IDs");
}

void HistoryStartup() {
  Check(ConsistentStartupBias(.012, .11, .025) &&
            !ConsistentStartupBias(.012, .11, .1) &&
            !ConsistentStartupBias(.012, .03, .01) &&
            !ConsistentStartupBias(.012, .25, .01) &&
            !ConsistentStartupBias(.04, .11, .02) &&
            !ConsistentStartupBias(.002, .11, .01),
        "A short start only permits a consistent tilt and bias adjustment");
  const std::array<double, 3> stable{.874, .865, .870};
  Check(StableDepthRatio(stable, 12, 160, true) == .870 &&
            StableDepthRatio({1.13, 1.12, 1.125}, 12, 160, true) == 1.125 &&
            StableDepthRatio({.915, .921, .925}, 12, 160, true) == .921,
        "Three agreeing depth fits can detect a large startup scale error");
  Check(!StableDepthRatio(stable, 11, 200, true) &&
            !StableDepthRatio(stable, 12, 159, true) &&
            !StableDepthRatio(stable, 12, 160, false) &&
            !StableDepthRatio({.865, .870, .89}, 12, 160, true) &&
            !StableDepthRatio({.976, .981, .980}, 12, 160, true),
        "An early scale proposal needs strong and consistent RS support");
  Check(StableDepthRatio({.865, .870, .89}, 14, 40, false) == .870 &&
            !StableDepthRatio({.865, .870, .91}, 14, 40, true) &&
            !StableDepthRatio(stable, 14, 39, true),
        "Retain the standard depth agreement and support checks");
  Check(SignificantDepthChange(.929, false, .24) &&
            SignificantDepthChange(.875, true, .03) &&
            SignificantDepthChange(1.09, true, .22),
        "A clear scale or scale-and-bias discrepancy should trigger a rebuild");
  Check(!SignificantDepthChange(1.072, true, .088) &&
            !SignificantDepthChange(.929, true, .022) &&
            SignificantDepthChange(.89, true, .02) ==
                SignificantDepthChange(1. / .89, true, .02),
        "Alternating marginal depth votes discarded a valid VI prior");
  State last, moved;
  last.SetPose(Matrix3::Identity(), Vector3(100., 20., -7.));
  moved.SetPose(last.Rotation(), last.Position() + Vector3(.11, 0., 0.));
  StereoFrame host, overlap;
  for (int j = 0; j < 180; ++j) {
    host.observations.push_back({j, {0.f, 0.f}});
    overlap.observations.push_back({j + 140, {0.f, 0.f}});
  }
  Check(HistorySchedule::LosingTracks(host, overlap, 60) &&
            !HistorySchedule::LosingTracks(host, overlap, 24),
        "New landmarks must not hide loss of temporal support");
  host.timestamp = 1000000000;
  overlap.timestamp = host.timestamp + 150000000;
  State driving, turning;
  driving.SetPose(last.Rotation(), last.Position() + Vector3(.18, 0., 0.));
  turning.SetPose(Eigen::AngleAxisd(.22, Vector3::UnitX()).toRotationMatrix(),
                  last.Position());
  Check(!HistorySchedule::EarlyView(host, overlap, last, driving, true) &&
            HistorySchedule::EarlyView(host, overlap, last, turning, true),
        "Monocular overlap loss alone must not shorten the scale baseline");
  overlap.timestamp = host.timestamp + 100000000;
  Check(!HistorySchedule::EarlyView(host, overlap, last, turning, true),
        "Rapid turns must respect the minimum spacing");
  for (int j = 0; j < 40; ++j)
    overlap.observations.push_back({178, {5.f, 7.f}});
  Check(HistorySchedule::LosingTracks(host, overlap, 60),
        "Count each shared landmark once");
  for (int j = 0; j < 20; ++j)
    overlap.observations.push_back({j, {5.f, 7.f}});
  Check(!HistorySchedule::LosingTracks(host, overlap, 60),
        "Keep the normal spacing while overlap is sufficient");

  Check(!HistorySchedule::Baseline(last, moved, 250000000) &&
            HistorySchedule::Baseline(last, moved, 600000000),
        "Lost the maximum interval during a stop");
  moved.SetPose(last.Rotation(), last.Position() + Vector3(.13, 0., 0.));
  Check(HistorySchedule::Baseline(last, moved, 250000000),
        "A translating VI frame supplied no new baseline");
  Check(!HistorySchedule::Baseline(last, moved, 250000000, .8, Vector3::Zero()),
        "Monocular baseline was measured in uncorrected map units");
  const Vector3 lever(0., 0., .5);
  const auto turn = Eigen::AngleAxisd(.06, Vector3::UnitY()).toRotationMatrix();
  moved.SetPose(turn, last.Position() + Vector3(.16, 0., 0.));
  Check(!HistorySchedule::Baseline(last, moved, 250000000, .75, lever),
        "A scale update rescaled the known camera lever arm");
  moved.SetPose(Eigen::AngleAxisd(.09, Vector3::UnitX()).toRotationMatrix(),
                last.Position());
  Check(HistorySchedule::Baseline(last, moved, 250000000),
        "Rotating in place provided no inertial excitation");
  using Work = HistorySchedule::Work;
  Check(HistorySchedule::Next(false, false, 5, 0, 500000000) == Work::kRetain &&
            HistorySchedule::Next(true, false, 8, 0, 500000000) == Work::kSolve,
        "Startup must not starve behind an incoming view");
  // A later selected exposure can be an intermediate view, without a
  // solve request. Only the next full request may replace the current one.
  Check(HistorySchedule::Next(true, true, 2, 0, 0) == Work::kSolve &&
            HistorySchedule::Next(true, true, 2, 0, 500000000) == Work::kCoalesce &&
            HistorySchedule::Next(false, true, 3, 250000000, 500000000) == Work::kRetain &&
            HistorySchedule::Next(true, true, 4, 500000000, 500000000) == Work::kSolve,
        "Backlog shifted the history solve cadence to an intermediate view");
  Check(HistorySchedule::Next(true, true, 1, 500000000, 500000000) == Work::kRetain,
        "Re-anchoring on a newer view must not double the solve frequency");
  Bias bias = Bias::Zero();
  bias.head<3>().setConstant(.21);
  bias[4] = 4. * kMonoAccelSigma;
  const auto nominal = HistorySchedule::ForStartup(true, bias);
  Check(!RejectAccelSeed(bias) && nominal.capacity == 56 && nominal.fixed == 3,
        "Gyro bias must not decide accelerometer seed validity");
  bias[3] = -kMonoAccelSigma;
  const auto weak = HistorySchedule::ForStartup(true, bias);
  const auto stereo = HistorySchedule::ForStartup(false, bias);
  Check(RejectAccelSeed(bias) && weak.capacity > nominal.capacity &&
            weak.min_spacing_ns > nominal.min_spacing_ns && weak.fixed == 1 &&
            stereo.capacity == nominal.capacity && stereo.fixed == nominal.fixed,
        "Only uncertain monocular scale needs an extended history");
  StereoConfig config;
  config.multiview_history_noise.accel = 3.;
  Check(weak.Noise(config).accel == 3., "Missing sparse-noise fallback");
  config.multiview_weak_history_noise = ImuNoiseScale{.8, 3., .6, .25};
  Check(weak.Noise(config).accel_walk == .25 &&
            nominal.Noise(config).accel_walk == 1. &&
            stereo.Noise(config).accel_walk == 1.,
        "Rejected-bias model leaked into a different schedule");
}

void ConditionalHistoryTracking() {
  Preintegration delta;
  delta.dt = .25;
  delta.information *= 10000.;
  const auto quiet = HistoryMotionPrior(delta, Matrix3::Identity(), {});
  delta.information(6, 6) = 20.;
  const auto noisy = HistoryMotionPrior(delta, Matrix3::Identity(), {});
  Check(quiet.information(3, 3) > 2 * noisy.information(3, 3) &&
            std::abs(quiet.information(4, 4) - noisy.information(4, 4)) < 1.e-6,
        "Conditional tracking ignored the actual preintegrated covariance");
  Check(quiet.velocity_gain(0, 3) < 0. && quiet.velocity_gain(0, 3) > -4.01,
        "A camera-coordinate displacement should correct world velocity with opposite sign");
  CameraPose bc;
  bc.translation = {0., .3, .1};
  const auto lever = HistoryMotionPrior(delta, Matrix3::Identity(), bc);
  Check(lever.information.topRightCorner<3, 3>().norm() > 1. &&
            lever.information.llt().info() == Eigen::Success,
        "Missing camera lever arm or singular motion prior");
  ViewProjection projection(camera, nullptr);
  std::unordered_map<int, Vector3> points;
  StereoFrame frame;
  for (int i = 0; i < 45; ++i) {
    const Vector3 p(.18 * (i % 9 - 4), .16 * (i / 9 - 2), 2. + .25 * (i % 4));
    points[i] = p;
    cv::Point2f left, right;
    Check(projection.Left(p, left) && projection.Right(p, right), "stereo projection");
    left.x += .6f;
    frame.observations.push_back({i, left, right.x});
  }
  State state{};
  auto fit = [&] { return TrackMetric(projection, state, delta, {}, points, frame, state); };
  const auto stereo = fit();
  {
    auto stale = delta;
    stale.dt = 1.3;
    State propagated = state;
    propagated.SetPose(state.Rotation(), Vector3(.35, 0., 0.));
    const auto held = TrackMetric(projection, propagated, stale, {}, points,
                                  StereoFrame{}, state, nullptr, nullptr, .5);
    Check((held.Position() - state.Position()).norm() < 1.e-9,
          "stale inertial estimate replaced local VI without visual support");
  }
  for (auto& obs : frame.observations) obs.right = -1.f;
  const auto mono = fit();
  Check(stereo.Position().norm() < mono.Position().norm() &&
            mono.Position().x() < -.0001 && stereo.Velocity().x() < 0.,
        "Consistent right pixels must reduce a biased left-only correction");
  // Rapid motion can turn over almost all three-view tracks. A fresh,
  // well-triangulated pair may help this prediction only. It must not
  // compete with mature support or create depth on a stationary rig.
  std::vector<Landmark> xyz;
  std::vector<int> ids;
  for (int i = 0; i < 45; ++i) {
    xyz.push_back({points.at(i)});
    ids.push_back(i);
  }
  std::vector<StereoFrame> pair{frame, frame};
  std::vector<size_t> support(ids.size(), 2);
  Check(RecentPairs(projection, pair, xyz, ids, support).empty(),
        "A repeated centre incorrectly supplied range information");
  pair.back().pose.translation.x() = .2;
  for (auto& o : pair.back().observations)
    Check(projection.Left(pair.back().pose.Transform(xyz[o.point].position), o.pixel),
          "project pair");
  support.front() = 3;
  pair.back().observations[1].pixel.x += 4.f;
  auto young = RecentPairs(projection, pair, xyz, ids, support);
  Check(young.size() == 43 && !young.count(0) && !young.count(1),
        "Pair selection accepted a bad or already mature depth");
  HistoryTracking report;
  const auto weak = TrackMetric(projection, state, delta, {}, {}, frame, state,
                                &report, &young);
  auto half = frame;
  for (auto& pixel : half.observations) pixel.weight *= .5f;
  const auto downweighted = TrackMetric(projection, state, delta, {}, young, half, state);
  Check(report.pair_inliers == 43 && weak.Position().x() < -.0001,
        "A weak VI image lost usable two-view constraints");
  Check(weak.Position().isApprox(downweighted.Position(), 1.e-10) &&
            weak.Velocity().isApprox(downweighted.Velocity(), 1.e-10),
        "Two-view support must use a quarter of the mature information");
  const auto strong = TrackMetric(projection, state, delta, {}, points, frame, state,
                                  &report, &young);
  Check(report.pair_inliers == 0 && strong.Position().isApprox(mono.Position(), 1.e-10),
        "Already mature points were counted twice");
  for (auto& obs : frame.observations) obs.right = 9999.f;
  Check(fit().Position().isApprox(mono.Position(), 1.e-6),
        "Inconsistent right pixels leaked into metric tracking");
}

void OdometryCorrection() {
  State posterior;
  const Matrix3 attitude =
      Eigen::AngleAxisd(.8, Vector3::UnitZ()).toRotationMatrix();
  posterior.SetPose(attitude, Vector3(1., -.3, .2));
  posterior.Velocity() << 4., -1., .2;
  posterior.BiasValues().setConstant(.02);
  const Vector3 motion = .05 * posterior.Velocity();
  State published = posterior;
  Vector3 predicted = posterior.Position() - Vector3(.1, .05, .1);
  for (int frame = 0; frame < 40; ++frame) {
    const Vector3 last = published.Position();
    published = posterior;
    const double applied =
        CorrectOdometryPosition(predicted, frame ? .05 : .4, published);
    Check(applied < .01 &&
              std::abs((published.Position() - predicted).norm() - applied) < 1.e-10,
          "Excessive correction to the propagated IMU origin");
    if (frame)
      Check((published.Position() - last - motion).norm() < .01,
            "Physical motion clipped during a visual correction");
    Check(published.Rotation().isApprox(attitude) &&
              published.BiasValues() == posterior.BiasValues() &&
              published.Velocity() == posterior.Velocity(),
          "Origin change altered an inertial state");
    if (frame == 39) break;
    predicted = published.Position() + motion;
    posterior.SetPose(attitude, posterior.Position() + motion);
  }
  Check(published.Position().isApprox(posterior.Position()),
        "Correction failed to converge to the moving metric map");
}

void LocalRetryAnchor() {
  VislamWindow committed;
  committed.keyframe_capacity = 8;
  committed.recent_full_states = 6;
  committed.fixed_capacity = 3;
  committed.boundary.push_back({2, {30}});
  committed.prior.emplace();
  committed.frames.emplace_back().id = 4;
  auto& anchor = committed.frames.emplace_back();
  anchor.id = 7;
  anchor.state.SetPose(Matrix3::Identity(), {1., 2., 3.});
  anchor.state.Velocity() = Vector3(.2, -.3, .1);
  anchor.state.BiasValues().setConstant(.01);
  anchor.from_previous.resize(3);
  anchor.rejected.insert(55);
  anchor.absorbed.insert(60);
  const BiasMatrix covariance = BiasMatrix::Identity() * .001;
  auto retry = RetryFromAccepted(committed, covariance);
  Check(retry.frames.size() == 1 && retry.frames.front().id == 7 &&
            !retry.prior && retry.frames.front().from_previous.empty() &&
            retry.frames.front().rejected.count(55) &&
            retry.frames.front().absorbed.empty() &&
            retry.frames.front().visual.reference.Position() == anchor.state.Position() &&
            retry.bias_center == anchor.state.BiasValues() &&
            retry.restart_velocity && *retry.restart_velocity == anchor.state.Velocity() &&
            retry.restart_covariance && *retry.restart_covariance == covariance &&
            retry.restart_speed_sigma > 0. && retry.boundary.size() == 1 &&
            retry.boundary.front().id == 2 &&
            retry.keyframe_capacity == 8 && retry.recent_full_states == 6,
        "Local retry must preserve the accepted state and independent fixed views");
  Check(committed.frames.size() == 2 && committed.prior &&
            anchor.from_previous.size() == 3 && anchor.absorbed.count(60),
        "Preparing a retry mutated the rollback state");
}

void WeakVisualCoast() {
  LocalRetryAnchor();
  Check(CoversMetricRestart(0, 0, 150000000, false, "inliers") &&
            CoversMetricRestart(0, 150000000, 200000000, true, "inliers") &&
            CoversMetricRestart(0, 200000000, 250000000, true, "support"),
        "A covered retry can retain speed across a second weak image");
  Check(!CoversMetricRestart(0, 150000000, 200000000, false, "inliers") &&
            !CoversMetricRestart(0, 200000000, 250000000, true, "rotation") &&
            !CoversMetricRestart(0, 250000000, 300000000, true, "inliers") &&
            !CoversMetricRestart(150000000, 0, 200000000, true, "support"),
        "Rebuilding must not refresh the accepted time or restore stale speed");
  Check(WeakVisualRejection(17, "inliers", "visual_rejected") &&
            WeakVisualRejection(4, "ok", "weak_visual"),
        "Sparse visual evidence should permit a short inertial coast");
  Check(!WeakVisualRejection(17, "translation", "visual_rejected") &&
            !WeakVisualRejection(17, "rotation", "visual_rejected") &&
            !WeakVisualRejection(40, "inliers", "visual_rejected") &&
            !WeakVisualRejection(15, "ok", "invalid_integration"),
        "A strong visual conflict or a bad IMU edge cannot request a coast");
  State anchor;
  anchor.SetPose(Eigen::AngleAxisd(.8, Vector3::UnitY()).toRotationMatrix(),
                 Vector3::Zero());
  Preintegration edge;
  edge.dt = .1;
  edge.velocity = -anchor.Rotation().transpose() * VislamWindow::Gravity() * edge.dt;
  Check(CanCoastAfterRejection(1, 100000000, anchor, edge),
        "A stationary tilted IMU has zero net velocity change");
  Check(!CanCoastAfterRejection(2, 100000000, anchor, edge) &&
            !CanCoastAfterRejection(1, 50000000, anchor, edge),
        "Do not roll the propagation anchor forward at rejected exposures");
  edge.rotation = Eigen::AngleAxisd(.2, Vector3::UnitZ());
  Check(!CanCoastAfterRejection(1, 100000000, anchor, edge), "Reject a gyro spike");
  edge.rotation = Eigen::Quaterniond::Identity();
  edge.velocity.x() += 1.5;
  Check(!CanCoastAfterRejection(1, 100000000, anchor, edge), "Reject an accel spike");
  edge.dt = .25;
  edge.velocity = -anchor.Rotation().transpose() * VislamWindow::Gravity() * edge.dt;
  Check(!CanCoastAfterRejection(1, 250000000, anchor, edge), "Bound the rejection horizon");
  edge.dt = .207;
  edge.velocity = -anchor.Rotation().transpose() * VislamWindow::Gravity() * edge.dt;
  Check(!CanCoastAfterRejection(1, 207000000, anchor, edge) &&
        CanCoastAfterRejection(1, 207000000, anchor, edge, 220000000) &&
        !CanCoastAfterRejection(2, 207000000, anchor, edge, 220000000),
        "A low-rate camera should bridge one rejection, not multiple failures");
}

void InverseDepthChart() {
  const CameraPose anchor{Eigen::AngleAxisd(.5, Vector3::UnitY()).toRotationMatrix(),
                          {.1, -.2, .3}};
  const Vector3 point = anchor.rotation * Vector3(.6, -.4, 5.) + anchor.translation;
  InverseDepth chart(anchor);
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> jac;
  Check(chart.ComputeJacobian(point.data(), jac.data()), "Invalid chart");
#if TIGER_CERES_HAS_MANIFOLD
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> inverse;
  Check(chart.MinusJacobian(point.data(), inverse.data()) &&
            (inverse * jac).isIdentity(1.e-12), "Inconsistent inverse depth tangent");
#endif
  for (int i = 0; i < 3; ++i) {
    Vector3 d = 1e-6 * Vector3::Unit(i), a, b;
    Check(chart.Plus(point.data(), d.data(), a.data()), "Positive step");
    d = -d;
    Check(chart.Plus(point.data(), d.data(), b.data()), "Negative step");
    Check(((a - b) / 2e-6 - jac.col(i)).norm() < 1e-8, "Depth Jacobian");
  }
  for (double dz : {-1e6, std::log(2.), 1e6}) {
    const Vector3 delta(.01, -.03, dz);
    Vector3 moved;
    Check(chart.Plus(point.data(), delta.data(), moved.data()), "Depth step");
    const Vector3 p = anchor.rotation.transpose() * (moved - anchor.translation);
    Check(p.z() > 0 && p.allFinite(), "Depth crossed zero");
    if (std::abs(dz) < 1)
      Check(p.isApprox(Vector3(.325, -.275, 2.5)), "Wrong bearing or depth");
  }
}

StereoFactorFactory PinholeFactory(bool monocular = true) {
  StereoRigCalibration rig{};
  rig.left = {CameraProjection::kPinhole, 640, 480, {400, 400, 320, 240}, {}};
  rig.monocular = monocular;
  if (!monocular) {
    rig.right = rig.left;
    rig.body_from_right(0, 3) = .1;
  }
  StereoSequence seq(rig, {1}, [](int) { return StereoImages{}; });
  auto model = std::make_shared<const StereoObservationGeometry>(
      seq.camera(), seq.physicalModel(), seq.model(), seq.leftGeometry(),
      seq.rightGeometry());
  return StereoFactorFactory(seq.camera(), model, NewObservationSession(),
                             DefaultObservationNoise(false));
}

void DelayedKeyframe(bool gap = false) {
  const auto factory = PinholeFactory();
  VislamWindow w;
  w.keyframe_capacity = 2;
  const ImuNoise noise{.002, .03, .00002, .003};
  // With no usable parallax, allow a single overflow while the poses are
  // frozen. The next joint update must retire both kinds of frames.
  for (int i = 0; i <= 6; ++i) {
    auto& f = w.frames.emplace_back();
    // A blackout before frame 5 consumes no visual slots. All three
    // ordinary states must survive the first recovered keyframe.
    f.id = gap && i >= 5 ? i + 6 : i;
    if (gap) f.visual_index = i;
    f.keyframe = i == 0 || i == 1 || i == 5;
    if (!i) {
      f.visual.root.diagonal().setConstant(1e5);
      continue;
    }
    for (int j = 0; j <= 10; ++j)
      f.from_previous.push_back(
          {(10 * (i - 1) + j) * 5000000LL, Vector3::Zero(), -w.Gravity()});
    WindowGeometry geometry;
    geometry.factory = &factory;
    Check(w.Solve(noise, PreintegrationMethod::kTangent, &geometry, 4, 0, {},
                  i == 5 ? WindowUpdate::kLatest : WindowUpdate::kJoint),
          "Delayed keyframe solve failed");
    if (i == 5)
      Check(w.frames.size() == 6 && w.dropped_id < 0, "Premature eviction");
  }
  Check(w.frames.size() == 5 && w.dropped_id >= 0 && w.dropped_id <= 1 &&
            w.expired_id == 2 && w.prior && w.prior->ids.size() == 5,
        "Joint update failed to retire both surplus frames");
}

void RestartUncertainty() {
  WindowPrior prior;
  prior.ids = {2, 7};
  prior.pose_only = 1;
  prior.rig.emplace().setZero();
  prior.root = Eigen::MatrixXd::Identity(28, 28);
  // First full Bg is coupled to an uncertain calibration parameter.
  prior.root(15, 15) = 1000;
  prior.root(15, 21) = 2;
  prior.root(18, 18) = 20;
  const auto p = prior.BiasCovariance();
  Check(p && std::abs((*p)(0, 0) - 5e-6) < 1e-14 &&
            std::abs((*p)(3, 3) - .0025) < 1e-14,
        "Restart must marginalize calibration, not condition it to zero");
  prior.root(16, 16) = prior.root(17, 17) = 1000;
  prior.reference.resize(2);
  prior.reference[1].BiasValues()[0] = .01;
  prior.offset = Eigen::VectorXd::Zero(28);
  prior.offset[15] = 1.;
  prior.offset[21] = -.5;
  GyroHistory history;
  history.Capture(prior, 1000000000, 1200000000);
  prior.reference[1].BiasValues()[0] = .02;
  history.Capture(prior, 1600000000, 1800000000);
  VislamWindow rebuilt;
  rebuilt.bias_center.tail<3>().setConstant(.12);
  Check(!history.Restore(rebuilt, 1220000000, .001),
        "Replayed IMU interval was also included in the gyro prior");
  Check(history.Restore(rebuilt, 1800000000, .001) &&
            std::abs(rebuilt.bias_center[0] - .008) < 1e-12 &&
            rebuilt.bias_center.tail<3>().isConstant(.12) &&
            std::abs((*rebuilt.restart_covariance)(0, 0) - 5.84e-6) < 1e-12 &&
            (*rebuilt.restart_covariance)(3, 3) == .25,
        "Refit lost marginal mean, calibration uncertainty or random walk");
  Check(!history.Restore(rebuilt, 2000000000, .001),
        "Duplicated a retained gyro marginal");
  rebuilt.restart_covariance.reset();
  rebuilt.prior = prior;
  Check(!history.Restore(rebuilt, 2000000000, .001),
        "Restored overlapping gyro marginal alongside the old QR");
  prior.root(18, 18) = 0;
  Check(!prior.BiasCovariance(), "Unobservable restart prior accepted");
}
void MonocularBatchStart() {
  const Vector3 gravity = VislamWindow::Gravity();
  std::vector<StartupInterval> intervals;
  constexpr size_t pivot = 10;
  const auto velocity = [](size_t i) -> Vector3 {
    return {.25 * std::cos(1.6 * i), .35 * std::sin(1.6 * i), .10};
  };
  for (size_t i = 0; i < 24; ++i) {
    const double dt = i % 2 ? .3 : .2;
    const Vector3 v = (i < pivot ? 20. : 1.) * velocity(i);
    // Constant tilt in the early map and non-uniform camera times.
    const Vector3 tilt = i < pivot ? Vector3(.3, .1, 0.) : Vector3::Zero();
    intervals.push_back({dt, v, v, velocity(i + 1) - velocity(i) + .25 * tilt});
  }
  const auto fit = EstimateStartupScale(intervals, pivot + 2, gravity);
  Check(fit && fit->pivot == pivot && std::abs(fit->ratio - .05) < 1.e-8,
        "Failed to recover a large pre-alignment visual scale change");
  Check(!EstimateStartupScale(intervals, 5, gravity),
        "Do not refit an already metric part of the map");
  std::vector<StereoFrame> views(intervals.size() + 1);
  std::vector<State> states(views.size());
  for (size_t i = 0; i < views.size(); ++i) {
    views[i].pose.translation = {-double(i), .5, 0.};
    states[i].SetPose(Matrix3::Identity(), 2. * views[i].pose.Center() + Vector3(.05, 0., 0.));
    if (i < intervals.size()) states[i].Velocity() = intervals[i].body_velocity;
  }
  std::vector<Landmark> points(2);
  points[0].position = {1., .2, 2.};
  points[1].position = {2., 1., 3.};
  views[0].observations.push_back({0, {}});
  views[pivot + 1].observations.push_back({1, {}});
  const auto later = views[pivot + 1].pose;
  const Vector3 bearing = views[0].pose.Transform(points[0].position).normalized();
  RescaleStartup(*fit, 2., intervals, views, points, states);
  Check(views[0].pose.Transform(points[0].position).normalized().isApprox(bearing) &&
            states[0].Velocity().isApprox(velocity(0)) &&
            (states[0].Position() - 2. * views[0].pose.Center()).isApprox(Vector3(.05, 0., 0.)) &&
            views[pivot + 1].pose.Center().isApprox(later.Center()) &&
            points[1].position.isApprox(Vector3(2., 1., 3.)),
        "Batch seed must preserve rays, lever arm and later metric geometry");
  for (size_t i = 0; i < intervals.size(); ++i)
    intervals[i].body_velocity = intervals[i].camera_velocity = velocity(i);
  Check(!EstimateStartupScale(intervals, pivot, gravity),
        "A consistent initial trajectory must keep its scale");
  intervals[2].camera_velocity.x() += 30.;
  intervals[2].body_velocity.x() += 30.;
  Check(!EstimateStartupScale(intervals, pivot, gravity),
        "An isolated visual jump must not rescale the earlier map");
}

void DelayedMonoAlignment() {
  StereoConfig fast;
  fast.monocular = fast.mono_fast_init = fast.async_history = true;
  fast.multiview_odometry = true;
  fast.rolling_shutter = true;
  fast.estimate_time_offset = false;
  std::vector<StereoFrame> early(21);
  for (int i = 0; i < 21; ++i) {
    early[i].id = i;
    early[i].timestamp = (i / 2) * 100000000LL + (i % 2) * 33333333LL;
  }
  Check(ShortMonoStart(early, fast) == 2, "Wrong recent short alignment span");
  auto ineligible = fast;
  ineligible.rolling_shutter = false;
  Check(!ShortMonoStart(early, ineligible), "Global shutter lost its ordinary alignment");
  ineligible = fast;
  ineligible.mono_scale_window_s = 6.;
  Check(!ShortMonoStart(early, ineligible), "Short fit bypassed a long motion baseline");
  ineligible = fast;
  ineligible.online_calibration = true;
  Check(!ShortMonoStart(early, ineligible), "Short fit bypassed online calibration");
  ineligible = fast;
  ineligible.monocular = false;
  Check(!ShortMonoStart(early, ineligible), "Stereo must keep its original startup");
  ineligible = fast;
  ineligible.estimate_time_offset = true;
  Check(!ShortMonoStart(early, ineligible), "Do not bypass camera clock calibration");
  ineligible = fast;
  ineligible.estimate_extrinsic_rotation = true;
  Check(!ShortMonoStart(early, ineligible), "Do not bypass camera rotation calibration");
  ineligible = fast;
  ineligible.mono_fast_init = false;
  Check(!ShortMonoStart(early, ineligible), "Disabled fast startup was used");
  early.pop_back();
  Check(!ShortMonoStart(early, fast), "Short fits should be two images apart");
  early.pop_back();
  Check(ShortMonoStart(early, fast) == 0, "First complete short interval was missed");
  early.back().timestamp -= 100000000;
  Check(!ShortMonoStart(early, fast), "Insufficient short span was accepted");
  early.pop_back();
  Check(!ShortMonoStart(early, fast) && !ShortMonoStart({}, fast),
        "Insufficient short-window observations were accepted");
  std::vector<StereoFrame> poses(81);
  for (size_t i = 0; i < poses.size(); ++i)
    poses[i].timestamp = 4000000000LL + i * 50000000LL;
  Check(!RecentMonoStart(poses, 1) && RecentMonoStart(poses, 0) == 40,
        "Do not change the ordinary scale fit during initial alignment");
  poses[40].timestamp += 10000000;
  Check(RecentMonoStart(poses, 0) == 39,
        "Allow for nonuniform image sampling when choosing the recent span");
  poses.erase(poses.begin(), poses.begin() + 39);
  Check(!RecentMonoStart(poses, 0) && !RecentMonoStart({}, 0),
        "Do not repeat the whole fit on a short history");
  MonoAlignmentGate full, recent;
  Calibration a;
  a.scale = .15;
  a.scale_observable = true;
  a.gravity_local = {0, 0, 9.81};
  MonoAlignmentGate quick;
  auto noisy = a;
  noisy.scale *= 1.06;
  Check(!quick.Observe(a, .05) && !quick.Observe(noisy, .05) &&
            quick.Observe(noisy, .05),
        "A short span needs two scales within five percent");
  Check(!full.Observe(a) && !recent.Observe(a) && recent.Observe(a),
        "Independent windows must confirm their own previous fit");
  Check(!recent.Observe({}) && !recent.Observe(a),
        "A missing fit interrupts the sequence");
  a.scale *= 1.09;
  Check(!recent.Observe(a), "Inconsistent scale must delay initialization");
  a.gravity_local.x() += .36;
  Check(!recent.Observe(a), "Inconsistent gravity must delay initialization");
  a.scale_observable = false;
  Check(!recent.Observe(a), "No alignment at rest");
  a.scale_observable = true;
  Check(!recent.Observe(a) && recent.Observe(a),
        "Require two new observable estimates after a weak interval");
}

void Cadence() {
  constexpr int64_t ms = 1000000;
  Check(ReplayHorizon(100 * ms, 150 * ms, 350 * ms) == 200 * ms &&
            ReplayHorizon(100 * ms, 120 * ms, 350 * ms) == 140 * ms &&
            ReplayHorizon(100 * ms, 150 * ms, 165 * ms) == 165 * ms &&
            ReplayHorizon(100 * ms, 166 * ms, 350 * ms) == 200 * ms,
        "Packet overlap exceeded two camera periods, the segment or 100 ms");
  Check(ReplayHorizon(100 * ms, 301 * ms, 350 * ms) == 100 * ms &&
            ReplayHorizon(100 * ms, 0, 350 * ms) == 100 * ms,
        "Packet clock advanced without a valid next exposure");
  Check(ReplayHorizon(100 * ms, 204 * ms, 350 * ms, 150 * ms) == 250 * ms &&
            ReplayHorizon(100 * ms, 204 * ms, 204 * ms, 150 * ms) == 204 * ms &&
            ReplayHorizon(100 * ms, 301 * ms, 350 * ms, 150 * ms) == 100 * ms,
        "Low-rate camera overlap stopped the IMU clock or crossed an outage");
  FisheyeLoad load;
  load.Observe(250000000, 250000000);
  Check(!load.behind && load.Joint(true, false) && !load.Joint(false, false),
        "Normal camera spacing must not trigger catch-up");
  load.Observe(160000000, 50000000);
  Check(load.behind && !load.Joint(true, false) && load.Joint(false, true),
        "Catch-up must respect mandatory joint corrections");
  load.Accepted(true, true);
  load.Observe(110000000, 50000000);
  Check(load.behind && !load.Joint(false, false), "Missing load hysteresis");
  load.Accepted(true, false);
  Check(load.Joint(false, false), "Catch-up starved the joint solver");
  load.Accepted(false, false);
  load.Accepted(true, false);
  load.Accepted(true, false);
  Check(!load.Joint(false, false) && load.Joint(true, false),
        "No pending solve on a faster camera must preserve nominal cadence");
  load.Observe(60000000, 50000000);
  Check(!load.behind && load.Joint(true, false), "Failed to restore cadence");
  WindowCadence cadence;
  constexpr int64_t start = 1403636579813555456;
  for (int i = 0; i < 80; ++i)
    Check(cadence.JointDue(start + i * 50000000LL, 15) == (i % 4 != 1),
          "15 Hz schedule lost fractional camera periods");
  Check(cadence.JointDue(start, 15) &&
            !cadence.JointDue(start + 30000000, 15) &&
            cadence.JointDue(start + 70000000, 15) &&
            cadence.JointDue(start + 400000000, 15) &&
            !cadence.JointDue(start + 410000000, 15),
        "A discontinuity caused catch-up solves or lost the first update");
  WindowCadence ten;
  for (int i = 0; i < 80; ++i)
    Check(ten.JointDue(start + i * 50000000LL - (i % 2) * 128, 10) ==
              (i % 2 == 0),
          "10 Hz schedule must alternate full and conditional updates");
  for (int hz : {0, 20, 30}) {
    WindowCadence every;
    for (int i = 0; i < 20; ++i)
      Check(every.JointDue(start + i * 50000000LL - (i % 2) * 128, hz),
            "Unexpected throttling below the configured rate");
  }
}

void StoppedBaseline() {
  VislamWindow window;
  window.keyframe_capacity = 3;
  // The first, even more distant frame has no overlap. Frame 1 sees the
  // same scene as the stop. Subsequent keyframes have almost zero motion.
  for (int i = 0; i < 100; ++i) {
    auto& f = window.frames.emplace_back();
    f.id = i;
    const double x = i == 0 ? -2. : i == 1 ? -1. : .001 * (i % 3);
    f.state.SetPose(Matrix3::Identity(), {x, 0, 0});
    WindowGeometry geometry;
    for (int p = 0; p < 30; ++p) {
      auto& track = geometry.tracks.emplace_back();
      track.position = {.01 * p, .2, 4. + .01 * p};
      for (size_t j = 0; j < window.frames.size(); ++j) {
        const int id = window.frames[j].id;
        // First lose all support, then change feature ids at the stop.
        if (!id || (i >= 20 && i < 25) || id >= 40) continue;
        track.observations.emplace_back(j, Observation{});
      }
    }
    const auto drop = window.SelectRemoval(geometry);
    if (i < 3) {
      Check(!drop, "Premature keyframe removal");
      continue;
    }
    Check(drop && window.protected_id == 1 && window.frames[*drop].id != 1 &&
              window.frames[*drop].id != i,
          "Lost the only useful baseline at a prolonged stop");
    window.frames.erase(window.frames.begin() + *drop);
    if (i >= 40)
      Check(window.frames[1].id < 40, "Lost the supporting endpoint");
  }
  auto& moving = window.frames.emplace_back();
  moving.id = 100;
  moving.state.SetPose(Matrix3::Identity(), {3., 0, 0});
  Check(window.SelectRemoval({}) && window.protected_id == -1,
        "Disconnected baseline stayed locked after departure");
  WindowGeometry same;
  for (size_t j = 0; j < window.frames.size(); ++j)
    window.frames[j].state.SetPose(
        Eigen::AngleAxisd(.3 * j, Vector3::UnitY()).toRotationMatrix(),
        Vector3::Zero());
  for (int p = 0; p < 10; ++p) {
    auto& track = same.tracks.emplace_back();
    track.position = {0., .1 * p, 4.};
    for (size_t j = 0; j < window.frames.size(); ++j)
      track.observations.emplace_back(j, Observation{});
  }
  Check(window.SelectRemoval(same) && window.protected_id == -1,
        "Pure rotation reported a triangulation baseline");
}

void CheckJacobian(ceres::CostFunction* raw, std::vector<double*> params) {
  const std::unique_ptr<ceres::CostFunction> cost(raw);
  const int n = cost->num_residuals();
  Eigen::VectorXd r(n), plus(n), minus(n);
  using Rows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                             Eigen::RowMajor>;
  std::vector<Rows> all(params.size());
  std::vector<double*> full(params.size());
  for (size_t b = 0; b < params.size(); ++b) {
    all[b].resize(n, cost->parameter_block_sizes()[b]);
    full[b] = all[b].data();
  }
  Check(cost->Evaluate(params.data(), r.data(), full.data()),
        "Joint factor evaluation failed");
  for (size_t b = 0; b < params.size(); ++b) {
    const int cols = cost->parameter_block_sizes()[b];
    Rows j(n, cols);
    std::vector<double*> jac(params.size(), nullptr);
    jac[b] = j.data();
    Check(cost->Evaluate(params.data(), r.data(), jac.data()),
          "Factor evaluation failed");
    Check(j.isApprox(all[b], 1e-12), "Conditional and joint Jacobians differ");
    for (int k = 0; k < cols; ++k) {
      double& value = params[b][k];
      const double old = value, h = 1e-6;
      value = old + h;
      Check(cost->Evaluate(params.data(), plus.data(), nullptr),
            "Positive perturbation");
      value = old - h;
      Check(cost->Evaluate(params.data(), minus.data(), nullptr),
            "Negative perturbation");
      value = old;
      Check(((plus - minus) / (2 * h) - j.col(k)).norm() < 1e-5,
            "Wrong window factor Jacobian");
    }
  }
}
void FisheyeJacobians() {
  CameraCalibration kb{CameraProjection::kKannalaBrandt4,
                       512,
                       512,
                       {190., 192., 255., 257.},
                       {.003, .001, -.002, .0002}};
  Eigen::Matrix4d left = Eigen::Matrix4d::Identity();
  left.topLeftCorner<3, 3>() =
      Eigen::AngleAxisd(.4, Vector3::UnitX()).toRotationMatrix();
  left.topRightCorner<3, 1>() = Vector3(.04, -.07, -.04);
  Eigen::Matrix4d right = left;
  right.topRightCorner<3, 1>() +=
      left.topLeftCorner<3, 3>() * Vector3(.1, .04, 0);
  StereoSequence seq({kb, kb, left, right, StereoImageMode::kRawModel}, {1},
                     [](int) { return StereoImages{}; });
  auto geometry = std::make_shared<const StereoObservationGeometry>(
      seq.camera(), seq.physicalModel(), seq.model(), seq.leftGeometry(),
      seq.rightGeometry());
  const auto session = NewObservationSession();
  auto noise = DefaultObservationNoise(true);
  StereoFactorFactory factory(seq.camera(), geometry, session, noise);
  // Off-axis ray with vertical disparity. Both raw rows enter the factor.
  const Vector3 pc(1.6, .3, 1.2);
  Eigen::Vector2d l, r;
  Check(seq.model()->rig().ProjectLeft(pc, l) &&
            seq.model()->rig().ProjectRight(pc, r) &&
            std::abs(l.y() - r.y()) > 1.,
        "Invalid KB4 fixture");
  StereoFrame frame;
  frame.timestamp = 1;
  frame.observations.push_back(
      {0, {float(l.x()), float(l.y())}, float(r.x()), float(r.y())});
  ObservationPublisher(session, geometry, noise).Stamp(frame);
  const auto& obs = frame.observations.front();
  WindowGeometry window;
  window.factory = &factory;
  window.body_from_camera = {left.topLeftCorner<3, 3>(),
                             left.topRightCorner<3, 1>()};
  window.scale = 1.03;
  State state;
  const Vector3 position(.2, .1, -.3);
  state.SetPose(Eigen::AngleAxisd(.21, Vector3::UnitY()).toRotationMatrix(),
                position);
  Vector3 point =
      position +
      state.Rotation() * window.body_from_camera.Transform(window.scale * pc);
  std::unique_ptr<ceres::CostFunction> cost(PixelCost(window, obs));
  const double* params[] = {state.pose.data(), point.data()};
  Eigen::Vector4d error;
  Check(cost->num_residuals() == 4 &&
            cost->Evaluate(params, error.data(), nullptr) &&
            error.norm() < 5e-5,
        "KB4 stereo projection must use the physical IMU-to-camera transform");
  CheckJacobian(cost.release(), {state.pose.data(), point.data()});
  Vector3 angle(.004, -.003, .002);
  CheckJacobian(RotatingStereoCost(window, obs),
                {state.pose.data(), point.data(), angle.data()});
  // Check the rotation sign, the fixed optical centre and the raw inlier
  // gate independently of the finite difference test.
  const Matrix3 corrected = RotationIncrement(angle).transpose();
  const auto& pair = seq.model()->rig();
  Eigen::Vector2d target;
  Check(pair.right().project(corrected * (pair.rotation() * pc + pair.translation()), target),
        "raw right projection");
  StereoFrame shifted;
  shifted.timestamp = 2;
  shifted.observations.push_back({0, obs.pixel, float(target.x()), float(target.y())});
  ObservationPublisher(session, geometry, noise).Stamp(shifted);
  const auto& changed = shifted.observations.front();
  const double* rotated[] = {state.pose.data(), point.data(), angle.data()};
  std::unique_ptr<ceres::CostFunction> joint_cost(RotatingStereoCost(window, changed));
  Check(joint_cost->Evaluate(rotated, error.data(), nullptr) && error.norm() < 5e-5 &&
            !ViewProjection(seq).Visible(pc, changed, 1., .1) &&
            ViewProjection(seq).Visible(pc, changed, 1., .1, 0., &corrected),
        "raw right rotation must preserve the camera centre in the projection and gate");
  const auto upper = std::make_shared<StereoModelContext>(kb, right);
  CheckJacobian(RotatingAuxiliaryCost(upper, obs.pixel, .75),
                {state.pose.data(), point.data(), angle.data()});
  RigState rig;
  rig.nominal = window.body_from_camera;
  rig.x << .01, -.02, .005, .02, .01, -.025, .002;
  CheckJacobian(PixelCost(window, obs, &rig), {state.pose.data(), point.data(),
                                               rig.x.data(), rig.x.data() + 3});

  // Both the direct VI evaluation and the factory path must apply the
  // patch weight and the camera-specific whitening exactly once.
  StereoNoiseConfig correlated;
  correlated.left = {.7, 1.5, -.25};
  correlated.right = {1.3, .8, .2};
  for (auto pixels : {noise, std::make_shared<const ObservationNoise>(
                                 correlated, "raw_sensor_pixel")}) {
    StereoFactorFactory calibrated(seq.camera(), geometry, session, pixels);
    WindowGeometry direct;
    direct.factory = &calibrated;
    State identity;
    identity.SetPose(Matrix3::Identity(), Vector3::Zero());
    for (bool stereo : {false, true}) {
      StereoFrame image;
      image.timestamp = 2;
      image.observations.push_back({0, {328.f, 369.f}, stereo ? 322.f : -1.f,
                                    stereo ? 355.f : -1.f, .63f});
      ObservationPublisher(session, geometry, pixels).Stamp(image);
      const auto& measurement = image.observations.front();
      auto camera_cost = calibrated.MakeCost(measurement);
      std::unique_ptr<ceres::CostFunction> vi(PixelCost(direct, measurement));
      const int n = stereo ? 4 : 2;
      Check(vi->num_residuals() == n, "Raw VI pixel dimension changed");
      Vector3 ray(.8, 1., -.04);
      const double* blocks[] = {identity.pose.data(), ray.data()};
      Eigen::VectorXd a(n), b(n);
      Check(camera_cost->Evaluate(blocks, a.data(), nullptr) &&
                vi->Evaluate(blocks, b.data(), nullptr) && a.isApprox(b, 1e-12),
            "Raw pixel residual disagrees with the visual map");
      if (stereo) {
        Vector3 delta = Vector3::Zero();
        std::unique_ptr<ceres::CostFunction> adjusted(RotatingStereoCost(direct, measurement));
        const double* joint[] = {identity.pose.data(), ray.data(), delta.data()};
        Eigen::Vector4d prediction;
        Check(adjusted->Evaluate(joint, prediction.data(), nullptr) &&
                  prediction.isApprox(b, 1.e-12),
              "Nominal rotation must preserve whitening and the raw pair");
        delta = angle;
        CheckJacobian(adjusted.release(), {identity.pose.data(), ray.data(), delta.data()});
      }
      if (n == 2) {
        Eigen::Matrix2d w;
        w << .37, 0., -.12, .49;
        std::unique_ptr<ceres::CostFunction> fixed(
            ArchivedPixelCost(direct, measurement, ray, w));
        Eigen::Vector2d whitened;
        Check(fixed->Evaluate(blocks, whitened.data(), nullptr) &&
                  whitened.isApprox(w * b, 1.e-10),
              "Fixed fisheye residual must include projected map uncertainty");
        CheckJacobian(fixed.release(), {identity.pose.data()});
      }
      CheckJacobian(vi.release(), {identity.pose.data(), ray.data()});
    }
  }
}

void PinholeProjection(bool monocular, bool right) {
  const auto factory = PinholeFactory(monocular);
  StereoFrame frame;
  frame.timestamp = 1;
  frame.observations.push_back(
      {0, {348.f, 217.f}, right ? 338.f : -1.f, -1.f, .75f});
  ObservationPublisher(factory.session(), factory.geometry(), factory.noise())
      .Stamp(frame);
  const auto& obs = frame.observations.front();
  WindowGeometry window;
  window.factory = &factory;
  State state;
  state.SetPose(Matrix3::Identity(), Vector3::Zero());
  const double identity[6]{};
  for (double depth : {4., .005}) {
    Vector3 point(.3, -.2, depth);
    const double* params[] = {identity, point.data()};
    std::unique_ptr<ceres::CostFunction> cost(PixelCost(window, obs));
    Check(cost->num_residuals() == (right ? 3 : 2), "Wrong VI pixel dimension");
    Eigen::VectorXd expected(cost->num_residuals()), actual(cost->num_residuals());
    Check(factory.MakeCost(obs)->Evaluate(params, expected.data(), nullptr) &&
              cost->Evaluate(params, actual.data(), nullptr) &&
              actual.isApprox(expected, 1e-12),
          "VI projection differs from the calibrated pixel factor");
  }
  state.SetPose(Eigen::AngleAxisd(.1, Vector3::UnitY()).toRotationMatrix(),
                {.1, -.1, .2});
  window.scale = 1.04;
  Vector3 point(.25, -.5, 4.);
  CheckJacobian(PixelCost(window, obs), {state.pose.data(), point.data()});
  if (!right) {
    Eigen::Matrix2d w;
    w << .42, 0., .11, .51;
    CheckJacobian(ArchivedPixelCost(window, obs, point, w), {state.pose.data()});
  }
}

void RightYawCalibration() {
  const auto source = PinholeFactory(false);
  StereoNoiseConfig cfg;
  cfg.right.sigma_u = 1.7;
  cfg.left.correlation = -.25;
  const auto noise = std::make_shared<ObservationNoise>(cfg, "rectified_pixel");
  StereoFactorFactory factory(camera, source.geometry(), NewObservationSession(),
                              noise);
  WindowGeometry window;
  window.factory = &factory;
  StereoFrame view;
  view.timestamp = 1;
  view.observations.push_back({0, {458, 217}, 447, -1, .75f});
  ObservationPublisher(factory.session(), factory.geometry(), noise).Stamp(view);
  const auto& obs = view.observations.front();
  State state;
  state.SetPose(Eigen::AngleAxisd(.1, Vector3::UnitY()).toRotationMatrix(),
                {.1, -.1, .2});
  Vector3 point(.25, -.5, 4.);
  double angle = .00021;
  CheckJacobian(RightYawPixelCost(window, obs),
                {state.pose.data(), point.data(), &angle});
  std::unique_ptr<ceres::CostFunction> calibrated(RightYawPixelCost(window, obs));
  std::unique_ptr<ceres::CostFunction> nominal(PixelCost(window, obs));
  const double* params[] = {state.pose.data(), point.data(), &angle};
  Vector3 a, b;
  const Vector3 measured((obs.right - camera.cx) / camera.fx, .3, 1.);
  const auto rectified = (Eigen::AngleAxisd(-angle, Vector3::UnitY()) * measured).eval();
  const double right = camera.cx + camera.fx * rectified.x() / rectified.z();
  Check(nominal->Evaluate(params, a.data(), nullptr) &&
            calibrated->Evaluate(params, b.data(), nullptr) &&
            (a.head<2>() - b.head<2>()).norm() < 1.e-10 &&
            std::abs(RectifiedRightU(camera, obs.right, angle) - right) < 1.e-10 &&
            std::abs(b[2] - a[2] - (obs.right - right) * obs.weight /
                                      cfg.right.sigma_u) < 1.e-10,
        "Right rotation must preserve the left rows and whiten only once");
  angle = 0.;
  Check(calibrated->Evaluate(params, b.data(), nullptr) && a == b,
        "Zero correction must retain the original pixel factor");

  // Even with parallax, a single disparity at the same bearing cannot
  // separate a right yaw error from a simultaneous change in scale.
  const auto geometry = [&](bool moving, bool spread, double prior) {
    std::vector<StereoFrame> frames(28);
    std::vector<Landmark> points;
    for (int j = 0; j < 240; ++j) {
      const double z = spread ? 1.5 + .45 * (j % 15) : 4.;
      points.push_back({{spread ? .05 * (j % 17 - 8) : .1,
                         .04 * (j % 11 - 5), z}});
    }
    for (size_t i = 0; i < frames.size(); ++i) {
      auto& frame = frames[i];
      frame.id = i;
      frame.timestamp = i * 400000000LL;
      frame.pose.translation.y() = moving ? .03 * (double(i) - 14.) : 0.;
      for (size_t j = 0; j < points.size(); ++j) {
        const auto p = frame.pose.Transform(points[j].position);
        const float u = camera.cx + camera.fx * p.x() / p.z();
        const float v = camera.cy + camera.fy * p.y() / p.z();
        const float r = u - camera.fx * camera.baseline / p.z();
        frame.observations.push_back({int(j), {u, v}, r});
      }
    }
    RightYawFit fit;
    fit.Initialize(prior, camera, *noise, .5, frames, points);
    return fit;
  };
  Check(!geometry(false, true, .0002).Active() &&
            !geometry(true, false, .0002).Active() &&
            !geometry(true, true, 0.).Active(),
        "Unobservable or disabled right yaw must remain fixed");
  auto fit = geometry(true, true, .0002);
  Check(fit.Active() && fit.tracks == 240 && fit.angle == 0.,
        "Right yaw should be free with sufficient independent depth evidence");
  for (double sign : {-1., 1.}) {
    fit.angle = 0.;
    ceres::Problem problem;
    fit.AddPrior(problem);
    Check(problem.NumResidualBlocks() == 1, "Only one right yaw prior per batch");
    problem.AddResidualBlock(
        new ceres::NormalPrior(Eigen::MatrixXd::Constant(1, 1, 1.e6),
                               Eigen::VectorXd::Constant(1, sign * .01)),
        nullptr, &fit.angle);
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    Check(summary.IsSolutionUsable() &&
              std::abs(fit.angle - sign * 3. * fit.sigma) < 1.e-9,
          "A strong outlier must not exceed the three-sigma right yaw bound");
  }
}

struct CommonError {
  double sign;
  template <class T>
  bool operator()(const T* pose, const T* shared, T* r) const {
    for (int k = 0; k < 6; ++k)
      r[k] = (pose[k] - T(sign) * shared[k]) / T(std::sqrt(1e-5));
    return true;
  }
};

void JointRelativeCovariance() {
  // Each pose has 10 mm std and shares a nuisance variable with +/-0.9
  // correlation. Conditioning on the nuisance would lose the sign.
  for (double sign : {1., -1.}) {
    State a, b;
    double shared[6]{};
    ceres::Problem problem;
    problem.AddResidualBlock(
        new ceres::NormalPrior(BiasMatrix::Identity() / std::sqrt(9e-5),
                               Bias::Zero()), nullptr, shared);
    for (auto* pose : {&a, &b})
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<CommonError, 6, 6, 6>(
              new CommonError{pose == &a ? 1. : sign}),
          nullptr, pose->pose.data(), shared);
    const auto p = RelativeMarginal(problem, a, b);
    Check(p && (*p - RelativeCovariance::Identity() * (2e-4 - sign * 1.8e-4))
                       .norm() < 1e-12, "Missing pose correlation or nuisance");
    problem.SetParameterBlockConstant(a.pose.data());
    Check(!RelativeMarginal(problem, a, b), "Conditional poses reported as joint");
  }
  State a, b;
  a.SetPose(Eigen::AngleAxisd(.8, Vector3::UnitY()).toRotationMatrix(), {1., 2., 3.});
  b.SetPose(Eigen::AngleAxisd(-.6, Vector3::UnitX()).toRotationMatrix(), {2., 3., 1.});
  const auto relative = [](const State& i, const State& j) {
    return Compose(Inverse({i.Rotation(), i.Position()}), {j.Rotation(), j.Position()});
  };
  const auto base = relative(a, b);
  const auto d = RelativeJacobian(a, b);
  for (int k = 0; k < 12; ++k) {
    auto i = a, j = b;
    (k < 6 ? i : j).pose[k % 6] += 1e-7;
    const auto delta = Compose(Inverse(base), relative(i, j));
    const Eigen::AngleAxisd aa(delta.rotation);
    Bias dx;
    dx << delta.translation, aa.angle() * aa.axis();
    Check((dx / 1e-7 - d.col(k)).norm() < 5e-7, "Relative SE3 Jacobian chart");
  }
}

void TrackingPosePrior() {
  State last;
  last.SetPose(Eigen::AngleAxisd(.7, Vector3::UnitZ()).toRotationMatrix(),
               {.5, -.4, .3});
  Preintegration d;
  d.dt = .1;
  d.information *= 1000.;
  d.information(6, 0) = 300.;
  d.information(6, 6) = 100.;
  d.bias_jacobian(6, 3) = -.005;
  auto prior = TrackingPrior(last, d, Vector3::Zero());
  Check(prior.has_value(), "Missing covariance prior");
  const BiasMatrix covariance =
      (prior->root.transpose() * prior->root).inverse();
  const Vector3 cross = last.Rotation().col(0) * -3e-6;
  Check((covariance.bottomLeftCorner<3, 3>().col(0) - cross).norm() < 1e-12,
        "Lost theta/position covariance or wrong position chart");
  Check(std::abs(covariance(0, 0) - 2e-6) < 1e-12, "Conditional rotation variance");
  CheckJacobian(PoseAnchorCost(*prior), {last.pose.data()});
  State drift = prior->reference;
  Check(TrackingInnovation(*prior, drift) < 1.e-20,
        "Predicted pose must have no normalized innovation");
  drift.SetPose(drift.Rotation() *
                    Eigen::AngleAxisd(.01, Vector3::UnitX()).toRotationMatrix(),
                drift.Position() + Vector3(.008, -.003, .002));
  Bias motion;
  motion << .01, 0., 0., .008, -.003, .002;
  const double expected = motion.dot(covariance.ldlt().solve(motion));
  Check(std::abs(TrackingInnovation(*prior, drift) - expected) < 1.e-7 &&
            expected > 25.,
        "IMU and visual agreement must include the full pose covariance");
  d.information(0, 0) = 0;
  Check(!TrackingPrior(last, d, Vector3::Zero()), "Accepted singular IMU root");

  StereoFactorFactory factory(camera);
  WindowGeometry geometry;
  geometry.factory = &factory;
  geometry.scale = .5;
  geometry.body_from_camera.translation = {.05, -.02, 0};
  const CameraPose transform{last.Rotation(), {.1, -.2, .3}};
  const auto reference = Compose(transform, Inverse(geometry.body_from_camera));
  StereoFrame frame;
  std::vector<SnapshotPoint> points;
  std::unordered_set<int> support;
  for (int i = 0; i < 16; ++i) {
    const Vector3 p((i % 4 - 1.5) * .6, (i / 4 - 1.5) * .5, 3. + (i % 3));
    points.push_back({i, p});
    frame.observations.push_back({i, {float(320 + 400 * p.x() / p.z()),
                                      float(240 + 400 * p.y() / p.z())}});
    support.insert(i);
  }
  auto map = LocalMapSnapshot::Create({1, 0, 0, -1, 0, "camera", "noise"},
                                      {}, std::move(points), {});
  prior->reference.SetPose(reference.rotation,
                           reference.translation + last.Rotation().col(0) * .01);
  const auto fit = RefineTrackingPose(*prior, geometry, transform, *map, support, frame);
  Check(fit.used && fit.anchors == support.size() && frame.pose.Center().norm() < .01,
        "BA pixel fit did not recover metric body pose");
  const auto original = frame.pose;
  prior->reference.SetPose(reference.rotation, reference.translation + Vector3::UnitX());
  Check(!RefineTrackingPose(*prior, geometry, transform, *map, support, frame).used &&
        frame.pose.translation == original.translation,
        "Conflicting propagation overwrote good visual estimate");
}

void Jacobians() {
  StereoFactorFactory factory(camera);
  WindowGeometry geometry;
  geometry.factory = &factory;
  geometry.scale = 1.01;
  geometry.body_from_camera = {
      Eigen::AngleAxisd(.25, Vector3::UnitX()).toRotationMatrix(),
      {.1, .2, .15}};
  State a, b;
  a.SetPose(Eigen::AngleAxisd(.21, Vector3::UnitY()).toRotationMatrix(),
            {.2, .1, -.3});
  b.SetPose(Eigen::AngleAxisd(-.54, Vector3::UnitZ()).toRotationMatrix(),
            {.5, .2, .3});
  Vector3 point(.25, .1, 4.);
  CheckJacobian(PixelCost(geometry, {1, {310, 235}, 300}),
                {a.pose.data(), point.data()});
  CheckJacobian(PixelCost(geometry, {1, {310, 235}, -1}),
                {a.pose.data(), point.data()});
  WindowPrior prior;
  prior.ids = {1, 2};
  prior.reference = {b, a};
  prior.root = Eigen::MatrixXd::Random(30, 30);
  prior.offset = Eigen::VectorXd::Random(30);
  CheckJacobian(PriorCost(prior), {a.pose.data(), a.pose.data() + 6,
                                   b.pose.data(), b.pose.data() + 6});
  prior.pose_only = 1;
  prior.root = Eigen::MatrixXd::Random(21, 21);
  prior.offset = Eigen::VectorXd::Random(21);
  CheckJacobian(PriorCost(prior),
                {a.pose.data(), b.pose.data(), b.pose.data() + 6});
  RigState rig;
  rig.nominal = geometry.body_from_camera;
  rig.x << .01, -.02, .005, .02, .01, -.025, .002;
  double* x = rig.x.data();
  CheckJacobian(PixelCost(geometry, {1, {310, 235}, 300}, &rig),
                {a.pose.data(), point.data(), x, x + 3});
  prior.rig = RigVector::Random();
  prior.root = Eigen::MatrixXd::Random(28, 28);
  prior.offset = Eigen::VectorXd::Random(28);
  CheckJacobian(PriorCost(prior), {a.pose.data(), b.pose.data(),
                                  b.pose.data() + 6, x, x + 3, x + 6});
}

// Compare the mixed QR against an independently ordered dense Schur
// complement. Remove one 6D pose and one 15D state while reducing a third.
void PartialSchur() {
  VislamWindow w;
  w.recent_full_states = 2;
  auto& p = w.prior.emplace();
  p.pose_only = 1;
  ceres::Problem problem;
  std::vector<double*> params;
  for (int i = 0; i < 5; ++i) {
    auto& f = w.frames.emplace_back();
    f.id = i;
    p.ids.push_back(i);
    p.reference.push_back(f.state);
    params.push_back(f.state.pose.data());
  }
  p.root = Eigen::MatrixXd::Random(66, 66).triangularView<Eigen::Upper>();
  p.root.diagonal().array() += 8;
  p.offset = Eigen::VectorXd::Random(66);
  const auto blocks = AddPriorCosts(problem, p, params);
  // This linear factor stands in for a velocity update on state 1. Its
  // pose-only visual observation must stay live, entirely outside the prior.
  std::vector<MotionRows> motion(5);
  // State 1 loses only its motion block. State 2 leaves entirely.
  // Both velocity constraints are disconnected from their pose blocks.
  const auto velocity = [&](size_t i, double weight) {
    motion[i].velocity = problem.AddResidualBlock(
        new ceres::NormalPrior(weight * Eigen::MatrixXd::Identity(3, 9),
                               Eigen::VectorXd::Zero(9)),
        nullptr, params[i] + 6);
  };
  velocity(1, 5.);
  velocity(2, 11.);
  problem.AddResidualBlock(
      new ceres::NormalPrior(7. * Eigen::MatrixXd::Identity(3, 6),
                             Eigen::VectorXd::Zero(6)),
      nullptr, params[1]);
  Eigen::MatrixXd h = p.root.transpose() * p.root;
  h.diagonal().segment(12, 3).array() += 25.;
  h.diagonal().segment(27, 3).array() += 121.;
  const Eigen::VectorXd g = p.root.transpose() * p.offset;
  // Retain pose 1 (columns 6..11) and all of states 3 and 4 (36..65).
  Eigen::MatrixXd permutation = Eigen::MatrixXd::Zero(66, 66);
  int remove = 0, keep = 30;
  for (int i = 0; i < 66; ++i)
    permutation(i, (i >= 6 && i < 12) || i >= 36 ? keep++ : remove++) = 1;
  const Eigen::MatrixXd a = permutation.transpose() * h * permutation;
  const Eigen::VectorXd b = permutation.transpose() * g;
  const Eigen::MatrixXd gain = a.topLeftCorner(30, 30)
                                   .ldlt()
                                   .solve(a.topRightCorner(30, 36))
                                   .transpose();
  Check(Marginalize(problem, w, {0, 2}, blocks, {}, motion),
        "Partial marginalization failed");
  const auto& r = w.prior->root;
  Check(w.prior->ids == std::vector<int>({1, 3, 4}) && w.PoseOnlyCount() == 1 &&
            r.cols() == 36 &&
            (r.transpose() * r)
                .isApprox(a.bottomRightCorner(36, 36) -
                              gain * a.topRightCorner(30, 36),
                          1e-10) &&
            (r.transpose() * w.prior->offset)
                .isApprox(b.tail(36) - gain * b.head(30), 1e-10),
        "Mixed prior differs from dense Schur complement");
}

// Retiring an ordinary frame must produce the same quadratic prior whether
// constant historical pixels were constructed before the solve or on demand.
WindowPrior RetireMonoPixels(bool deferred, bool weak_pair = false) {
  const auto factory = PinholeFactory();
  WindowGeometry geometry;
  geometry.factory = &factory;
  geometry.tracks.resize(2);
  VislamWindow w;
  w.fixed_capacity = 0;
  WindowPrior prior;
  std::vector<double*> params;
  for (int i = 0; i < 3; ++i) {
    auto& f = w.frames.emplace_back();
    f.id = i;
    f.keyframe = i != 0;
    f.state.SetPose(Matrix3::Identity(), {(weak_pair ? .025 : .1) * i, 0., 0.});
    prior.ids.push_back(i);
    prior.reference.push_back(f.state);
    params.push_back(f.state.pose.data());
  }
  prior.root = 4. * Eigen::MatrixXd::Identity(45, 45);
  prior.root.block<6, 6>(0, 15).diagonal().setConstant(-2.);
  prior.offset = Eigen::VectorXd::Constant(45, .1);
  ceres::Problem problem;
  auto blocks = AddPriorCosts(problem, prior, params);
  std::vector<TrackRows> tracks;
  ObservationPublisher publisher(factory.session(), factory.geometry(),
                                 factory.noise());
  for (int k = 0; k < 2; ++k) {
    auto& t = geometry.tracks[k];
    t.point = k;
    t.fixed = t.requires_boundary = k == 1;
    t.position = {.2 * k, .1, 4.};
    t.depth_information = .7f;
    problem.AddParameterBlock(t.position.data(), 3);
    if (t.fixed) problem.SetParameterBlockConstant(t.position.data());
    auto& rows = tracks.emplace_back(TrackRows{&t, {}});
    for (size_t i = 0; i < 3; ++i) {
      if (weak_pair && !t.fixed && i == 1) continue;
      StereoFrame frame;
      frame.id = int(i);
      frame.timestamp = i + 1;
      const float u = 320.25f + 20 * k - (weak_pair ? 2.5f : 10.f) * i;
      frame.observations.push_back({k, {u, 250.5f}});
      publisher.Stamp(frame);
      const auto& obs = frame.observations.front();
      t.observations.emplace_back(i, obs);
      rows.rows.push_back(deferred && i != 2 ? nullptr :
          problem.AddResidualBlock(PixelCost(geometry, obs),
              DepthWeightedHuber(2.5, t.depth_information),
              params[i], t.position.data()));
    }
  }
  w.stats.latest_only = deferred;
  Check(Marginalize(problem, w, {0}, blocks, tracks, std::vector<MotionRows>(3),
                    &geometry),
        "Failed to retire a monocular frame");
  Check(w.frames.front().absorbed.size() == size_t(!weak_pair) &&
            w.frames.back().absorbed.size() == size_t(!weak_pair),
        "Retired mono observations must be consumed exactly once");
  return *w.prior;
}

void DeferredMonoPrior() {
  const auto full = RetireMonoPixels(false);
  const auto lazy = RetireMonoPixels(true);
  Check(full.ids == lazy.ids &&
            (full.root.transpose() * full.root).isApprox(
                lazy.root.transpose() * lazy.root, 1e-10) &&
            (full.root.transpose() * full.offset).isApprox(
                lazy.root.transpose() * lazy.offset, 1e-10),
        "Deferring historical pixel factors changed the marginal prior");
#ifndef VSLAM_EXPERIMENTAL_MONO_INVERSE_DEPTH
  // 0.05 m of baseline at 4 m passes the live 0.01 parallax check, but
  // two noisy measurements still have over 25% relative range uncertainty.
  const auto weak = RetireMonoPixels(true, true);
  const auto eager = RetireMonoPixels(false, true);
  Check(weak.root.isApprox(eager.root, 1e-10) &&
            weak.offset.isApprox(eager.offset, 1e-10),
        "Weak-depth rejection depends on the pixel construction order");
#endif
}

void TemporalDepth() {
  VislamWindow window;
  WindowGeometry geometry;
  WindowTrack track;
  track.position = Vector3(0, 0, 5);
  Observation pixel;
  pixel.right = -1;
  for (size_t i = 0; i < 3; ++i) {
    auto& frame = window.frames.emplace_back();
    frame.state.SetPose(Matrix3::Identity(), Vector3::Zero());
    track.observations.emplace_back(i, pixel);
  }
  Check(!geometry.HasDepth(track, window.frames), "Depth from a static track");
  window.frames[0].state.SetPose(Matrix3::Identity(), {.2, 0, 0});
  Check(geometry.HasDepth(track, window.frames), "Missed temporal baseline");
  track.observations.erase(track.observations.begin());
  Check(!geometry.HasDepth(track, window.frames), "Lost baseline stayed active");
  const auto mono = PinholeFactory();
  geometry.factory = &mono;
  Check(!geometry.HasDepth(track, window.frames), "Static mono pair has depth");
  window.frames[1].state = window.frames[0].state;
  Check(geometry.HasDepth(track, window.frames), "Internal mono pair was fixed");
  auto single = track;
  single.observations.pop_back();
  Check(!geometry.HasDepth(single, window.frames), "One pixel supplied depth");
  track.requires_boundary = true;
  Check(!geometry.HasDepth(track, window.frames), "Ignored missing boundary");
  track.requires_boundary = false;
  StereoFactorFactory stereo(camera);
  geometry.factory = &stereo;
  Check(!geometry.HasDepth(track, window.frames), "Changed stereo depth policy");
  window.frames[1].state = window.frames[2].state;
  geometry.fixed_states.push_back(window.frames[0].state);
  track.boundary.emplace_back(0, pixel);
  Check(geometry.HasDepth(track, window.frames), "Missed boundary baseline");
}

void FixedBoundaryAndOutliers() {
  StereoFactorFactory factory(camera);
  VislamWindow w;
  w.keyframe_capacity = 2;
  w.fixed_capacity = 1;
  const ImuNoise noise{.002, .03, .00002, .003};
  const auto add = [&](int i) {
    auto& f = w.frames.emplace_back();
    f.id = i;
    f.state.SetPose(Matrix3::Identity(), {.05 * i, 0, 0});
    f.state.Velocity() = Vector3::UnitX();
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1e5);
    if (i)
      for (int j = 0; j <= 10; ++j)
        f.from_previous.push_back(
            {(10 * (i - 1) + j) * 5000000LL, Vector3::Zero(), -w.Gravity()});
  };
  const auto pixel = [](int p, int id) {
    const float u = 320 - 5 * id;
    return Observation{p, {u, 240.f}, u - 10};
  };
  for (int i = 0; i <= 2; ++i) add(i);
  WindowGeometry first;
  first.factory = &factory;
  for (int p = 0; p < 3; ++p) {
    auto& t = first.tracks.emplace_back();
    t.point = p;
    t.position = {0, 0, 4};
    for (int i = 0; i < 3; ++i) t.observations.emplace_back(i, pixel(p, i));
  }
  first.tracks[2].fixed = true;
  first.tracks[2].observations.back().second.pixel.y += 50;
  Check(w.Solve(noise, PreintegrationMethod::kTangent, &first) &&
            w.dropped_id == 0 && w.boundary.size() == 1 &&
            w.boundary.front().id == 0 &&
            w.boundary.front().measurements ==
                std::unordered_set<uint64_t>{0, 1} &&
            w.frames.front().absorbed.empty() &&
            w.frames.back().absorbed.empty(),
        "A fixed boundary must not duplicate absorbed pixels");
  Check(first.rejected == 1 && first.tracks[2].observations.size() == 2 &&
            w.frames.back().rejected.count(2),
        "One bad pixel must not discard a whole track");
  add(3);
  WindowGeometry second;
  second.factory = &factory;
  second.fixed_states.push_back(first.solved.front());
  for (int p = 0; p < 2; ++p) {
    auto& t = second.tracks.emplace_back();
    t.point = p;
    t.position = {.01, 0, 4.02};
    for (int i = 1; i <= 3; ++i)
      t.observations.emplace_back(i - 1, pixel(p, i));
    t.boundary.emplace_back(0, pixel(p, 0));
  }
  second.tracks[1].boundary.front().second.pixel.y += 50;
  Check(w.Solve(noise, PreintegrationMethod::kTangent, &second) &&
            second.rejected == 1 && second.tracks[1].boundary.empty() &&
            (second.tracks[0].position - Vector3(0, 0, 4)).norm() < 1e-4 &&
            second.fixed_states[0].pose == first.solved.front().pose &&
            w.boundary.size() == 1 && w.boundary.front().id == 1,
        "Fixed poses, rejected boundary pixels or capacity violated");
}

void RebuildVelocity() {
  State start;
  start.SetPose(Eigen::AngleAxisd(.4, Vector3::UnitY()).toRotationMatrix(),
                {2., 3., 4.});
  const Vector3 speed{.6, -.4, .2};
  start.Velocity() = speed;
  Preintegration edge;
  edge.dt = .35;
  edge.position = {.01, .08, -.58};
  edge.rotation = Eigen::AngleAxisd(.1, Vector3::UnitZ());
  edge.velocity = {.3, -.4, 2.9};
  start.BiasValues() << .01, .02, .03, .1, .2, .3;
  const auto end = Propagate(start, edge, VislamWindow::Gravity());
  const State recovered = PropagateBackward(end, edge, VislamWindow::Gravity());
  Check(recovered.Position().isApprox(start.Position(), 1e-12) &&
            recovered.Rotation().isApprox(start.Rotation(), 1e-12) &&
            recovered.Velocity().isApprox(start.Velocity(), 1e-12) &&
            recovered.BiasValues().isApprox(start.BiasValues(), 1e-12),
        "Backward propagation must invert the forward IMU interval");
  start.Velocity().setConstant(99.);
  Check(VislamWindow::InitialVelocity(start, end, edge).isApprox(speed, 1e-12),
        "Refit reused stale velocity or used the wrong gravity frame");
}

void SparseKeyframeRefit() {
  const ImuNoise noise{.002, .03, .00002, .003};
  const Vector3 speed(.2, .1, -.05);
  const auto refit = [&](bool gap) {
    VislamWindow trial;
    for (int id : {0, 80, 81}) {
      auto& frame = trial.frames.emplace_back();
      frame.id = id;
      frame.state.SetPose(Matrix3::Identity(), id * .05 * speed);
      frame.state.Velocity().setConstant(99.);
    }
    const auto slice = [&](int begin, int end) {
      std::vector<ImuSample> packets;
      for (int i = 10 * begin; i <= 10 * end; ++i) {
        if (gap && i >= 200 && i < 210) continue;
        packets.push_back({i * 5000000LL, Vector3::Zero(), -trial.Gravity()});
      }
      return packets;
    };
    RestoreMotion(trial, 1, noise, PreintegrationMethod::kTangent,
                  Matrix3::Identity(), slice);
    return trial;
  };
  const auto trial = refit(false);
  Check(trial.frames[0].state.Velocity().isApprox(speed, 1e-8) &&
            trial.frames[1].state.Velocity().isConstant(99.) &&
            trial.frames[1].from_previous.size() == 801,
        "Restore only eliminated velocity and keep the entire cross-baseline edge");
  bool refused = false;
  try {
    refit(true);
  } catch (const std::runtime_error&) {
    refused = true;
  }
  Check(refused, "Refit bridged a missing IMU interval");
}

void TranslationRecovery() {
  const CameraPose reference{Eigen::AngleAxisd(.4, Vector3::UnitY()).toRotationMatrix(),
                             Vector3(.1, -.8, .2)};
  const CameraPose step{Eigen::AngleAxisd(.03, Vector3::UnitZ()).toRotationMatrix(),
                        Vector3(.08, 0., .02)};
  const CameraPose shifted{Eigen::AngleAxisd(-.2, Vector3::UnitX()).toRotationMatrix(),
                           Vector3(.3, -.2, .4)};
  const auto prediction = Compose(step, reference);
  auto fused = Compose(step, shifted);
  Check(ConsistentViMotion(reference, prediction, shifted, fused, 1.),
        "Common map change invalidated relative VI motion");
  fused.translation.x() += .03;
  Check(!ConsistentViMotion(reference, prediction, shifted, fused, 1.) &&
            ConsistentViMotion(reference, prediction, shifted, fused, .5),
        "Motion agreement must use the metric scale");
  fused.rotation = Eigen::AngleAxisd(.02, Vector3::UnitY()) * fused.rotation;
  Check(!ConsistentViMotion(reference, prediction, shifted, fused, .5),
        "Inconsistent relative rotation passed the VI gate");

  Check(!UseHistoryMotion(true, false, .22) &&
            UseHistoryMotion(true, true, .02) &&
            UseHistoryMotion(false, false, .22) &&
            !UseHistoryMotion(false, false, .02),
        "A delayed solve replaced the short IMU prediction during normal tracking");
  ViVisualSupport votes;
  for (int i = 0; i < 180; ++i) votes.Observe(true, true, true, true);
  for (int i = 0; i < 20; ++i) votes.Observe(false, true, i < 8, i < 5);
  votes.Observe(false, false, false, false);
  Check(votes.checked == 21 && votes.inliers == 5 && votes.remaining == 8 &&
            votes.two_view == 180 && votes.two_view_inliers == 180 &&
            votes.mature == 20 && votes.mature_inliers == 5,
        "New monocular depths masked a conflicting independent map");

  ViInlierCoverage distributed(640, 480), cluster(640, 480);
  for (int i = 0; i < 72; ++i) {
    distributed.Add({float(80 + (i % 4) * 160), float(80 + (i / 4 % 3) * 160)});
    cluster.Add({float(80 + i), 80.f});
  }
  Check(distributed.SupportsUpdate(186, 272, 177, .007, .001, true) &&
            !cluster.SupportsUpdate(186, 272, 177, .007, .001, true) &&
            !distributed.SupportsUpdate(186, 272, 177, .007, .001, false) &&
            !distributed.SupportsUpdate(186, 272, 177, .04, .001, true) &&
            !distributed.SupportsUpdate(186, 272, 177, .007, .03, true) &&
            !distributed.SupportsUpdate(186, 272, 5, .007, .001, true) &&
            !distributed.SupportsUpdate(116, 292, 107, .007, .001, true),
        "Only distributed, motion-consistent majority support can preserve VIBA");

  ViInlierCoverage corner(640, 480), strip(640, 480);
  for (int i = 0; i < 60; ++i) {
    corner.Add({float(80 + (i % 3 == 0) * 160), float(80 + (i % 3 == 1) * 160)});
    strip.Add({float(80 + i % 4 * 160), 80.f});
  }
  Check(corner.SupportsUpdate(64, 94, 64, .031, .017, true) &&
            !corner.SupportsUpdate(64, 97, 64, .031, .017, true) &&
            !corner.SupportsUpdate(64, 94, 64, .031, .017, false) &&
            !corner.SupportsUpdate(64, 94, 64, .031, .021, true) &&
            !corner.SupportsUpdate(64, 94, 64, .042, .017, true) &&
            !strip.SupportsUpdate(64, 94, 64, .031, .017, true),
        "Reduced angular coverage needs a two-thirds majority with 2D support");

  // The current frame can place most surviving tabletop features inside
  // one coarse cell. Only a 2-D spread and independent mature votes justify
  // spending the remaining budget on a second, fully gated solve.
  ViInlierCoverage tabletop(960, 768);
  for (int i = 0; i < 23; ++i)
    tabletop.Add({float(250 + 22 * (i % 5)), float(290 + 15 * (i / 5))});
  ViVisualSupport support;
  for (int i = 0; i < 34; ++i) support.Observe(false, true, i < 23, i < 30);
  for (int i = 0; i < 200; ++i) support.Observe(true, true, true, true);
  const auto retry = ViRetryLimits::ForMotion(false, .067, .012, .012);
  Check(tabletop.cells() == 1 && tabletop.SpansArea() && !cluster.SpansArea() &&
            retry.Decide(support, tabletop.cells(), true, .002, .006, false) ==
                ViRetry::kRefit &&
            retry.Decide(support, cluster.cells(), false, .002, .006, false) ==
                ViRetry::kNone &&
            retry.Decide(support, 4, true, .05, .001, false) == ViRetry::kNone &&
            retry.Decide(support, 4, true, .001, .05, false) == ViRetry::kNone,
        "RS retry accepted narrow support or large innovation");
  const auto restart = ViRetryLimits::ForMotion(false, .21, .03, .02);
  Check(restart.Decide(support, 3, true, .021, .03, true) == ViRetry::kReanchor &&
            !ViRetryLimits::ForMotion(true, .21, .03, .02).Eligible() &&
            !ViRetryLimits::ForMotion(false, .25, .01, .01).Eligible() &&
            !ViRetryLimits::ForMotion(false, .1, .051, .01).Eligible() &&
            !ViRetryLimits::ForMotion(false, .1, .01, .036).Eligible(),
        "Only a bounded stereo motion can try a fresh inertial prior");
  const auto covered = ViRetryLimits::ForMotion(false, .4, .029, .021, true);
  Check(covered.Decide(support, 3, true, .015, .021, true) == ViRetry::kReanchor &&
            covered.Decide(support, 1, true, .015, .021, true) == ViRetry::kNone &&
            covered.Decide(support, 3, true, .021, .021, true) == ViRetry::kNone &&
            covered.Decide(support, 3, true, .015, .021, false) == ViRetry::kNone &&
            !ViRetryLimits::ForMotion(true, .4, .01, .01, true).Eligible() &&
            !ViRetryLimits::ForMotion(false, .500001, .01, .01, true).Eligible(),
        "Extended retry lost its distributed stereo support or blind deadline");
  ViVisualSupport sparse;
  for (int i = 0; i < 20; ++i) sparse.Observe(false, true, i < 5, i < 5);
  for (int i = 0; i < 80; ++i) sparse.Observe(true, true, true, true);
  const auto mono_refit = ViRetryLimits::ForMotion(true, .4, .06, .04, false, true);
  ViVisualSupport retry_votes;
  for (int i = 0; i < 80; ++i)
    retry_votes.Observe(false, true, i < 40, i < 48);
  Check(mono_refit.Decide(retry_votes, 3, true, .02, .012, true) == ViRetry::kRefit &&
            mono_refit.Decide(retry_votes, 2, true, .02, .012, true) == ViRetry::kNone &&
            mono_refit.Decide(retry_votes, 3, false, .02, .012, true) == ViRetry::kNone &&
            mono_refit.Decide(retry_votes, 3, true, .02, .022, true) == ViRetry::kNone &&
            retry_votes.WeakRecovery(.03, .04) && !retry_votes.WeakRecovery(.08, .04) &&
            !retry_votes.WeakRecovery(.03, .08),
        "Retry requires mature spread and a limited correction");
  retry_votes.Observe(false, true, false, false);
  Check(mono_refit.Decide(retry_votes, 4, true, .01, .01, true) == ViRetry::kNone,
        "Retry accepted less than sixty percent support");
  Check(mono_refit.Decide(support, 2, true, .023, .027, true) == ViRetry::kRefit &&
            mono_refit.Decide(support, 1, true, .023, .027, true) == ViRetry::kNone &&
            mono_refit.Decide(support, 3, true, .026, .01, true) == ViRetry::kNone &&
            !ViRetryLimits::ForMotion(true, .4, .06, .04).Eligible() &&
            !ViRetryLimits::ForMotion(true, .500001, .06, .04, false, true).Eligible() &&
            !ViRetryLimits::ForMotion(true, .4, .075, .04, false, true).Eligible() &&
            !ViRetryLimits::ForMotion(true, .4, .06, .055, false, true).Eligible() &&
            !ViRetryLimits::ForMotion(false, .4, .06, .04, false, true).Eligible(),
        "A covered monocular retry needs distributed support and bounded IMU disagreement");
  auto immature = support;
  immature.mature_inliers = 14;
  Check(mono_refit.Decide(immature, 3, true, .01, .01, true) == ViRetry::kNone &&
            support.DecliningMonoSupport(.022, .03) &&
            !support.DecliningMonoSupport(.025, .03) &&
            !support.DecliningMonoSupport(.022, .035),
        "Monocular recovery excludes fresh two-view points and large motion conflicts");
  Check(sparse.SparseConflict(1, .02, .1, false) &&
            !sparse.SparseConflict(1, .085, .1, true) &&
            !sparse.SparseConflict(1, .02, .16, true) &&
            !support.SparseConflict(1, .01, .01, false) &&
            !ViVisualSupport{}.SparseConflict(0, 0., 0., false),
        "Rejected measurements with ample support or extreme motion counted as sparse");
  support.mature_inliers = 9;
  Check(retry.Decide(support, 4, true, .002, .006, false) == ViRetry::kNone,
        "Newly triangulated pixels counted as independent support for a retry");

  // The prior is still valid when joint and inertial relative motion
  // agree but the visual map shifted too far to commit the solution.
  Check(corner.SupportsCoast(80, 108, .041, .020, true, false) &&
            corner.SupportsCoast(63, 97, .048, .023, false, true) &&
            !corner.SupportsCoast(80, 108, .041, .020, false, false) &&
            !corner.SupportsCoast(50, 108, .041, .020, true, false) &&
            !corner.SupportsCoast(80, 108, .041, .031, true, false) &&
            !corner.SupportsCoast(80, 108, .061, .020, true, true) &&
            !cluster.SupportsCoast(80, 108, .041, .020, true, false),
        "A rejected joint solve can coast only inside a bounded map discrepancy");

  StereoFactorFactory factory(camera);
  StereoFrame frame;
  frame.pose.translation.x() = .2;
  for (int i = 0; i < 18; ++i) {
    const float u = 320 + i;
    frame.observations.push_back({i, {u, i < 12 ? 240.f : 260.f}, u - 10});
  }
  const auto inlier = [&](const CameraPose& pose, const Observation& obs) {
    return factory.Inlier(pose, obs, {{obs.point * .01, 0, 4}}, 2.5);
  };
  const CameraPose predicted{};
  // Many distant inliers can still support an erroneous translation. In a
  // metric monocular solve this should request a joint fit, never overwrite
  // the dense PnP pose as in the sparse recovery below.
  auto dense = frame;
  dense.observations.resize(120);
  Check(DenseViTranslationConflict(dense, predicted, 1.) &&
            !DenseViTranslationConflict(dense, predicted, .4) &&
            !RecoverViTranslation(dense, predicted, 1., inlier) &&
            dense.pose.translation.x() == .2 && dense.observations.size() == 120,
        "Dense translation conflict should request refinement in metres");
  dense.pose.rotation = Eigen::AngleAxisd(.04, Vector3::UnitZ()).toRotationMatrix();
  Check(!DenseViTranslationConflict(dense, predicted, 1.) &&
            !DenseViTranslationConflict(frame, predicted, 1.),
        "Rotation conflict and sparse tracks have separate recovery paths");
  auto test = frame;
  test.observations.erase(test.observations.begin());
  Check(!RecoverViTranslation(test, predicted, 1., inlier) &&
            test.observations.size() == 17 && test.pose.translation.x() == .2,
        "A rejected IMU hypothesis changed the visual result");
  test = frame;
  test.status = "relocalized";
  Check(!RecoverViTranslation(test, predicted, 1., inlier),
        "IMU prediction overrode relocalization");
  test = frame;
  test.pose.rotation = Eigen::AngleAxisd(.1, Vector3::UnitZ()).toRotationMatrix();
  Check(!RecoverViTranslation(test, predicted, 1., inlier) &&
            !RecoverViTranslation(frame, predicted, .4, inlier),
        "Inconsistent rotation or sub-threshold metric displacement");
  Check(RecoverViTranslation(frame, predicted, 1., inlier) &&
            frame.observations.size() == 12 && frame.pose.translation.isZero(),
        "Pixel-supported translation recovery failed");
}

void BoundaryConsistency() {
  WindowGeometry geometry;
  State latest;
  WindowTrack t;
  t.position = {0, 0, 4};
  for (double x : {0., .001, .002, .4, -.4, -.401}) {
    auto& s = geometry.fixed_states.emplace_back();
    s.SetPose(Matrix3::Identity(), {x, 0, 0});
    const float u = 320 - 100 * x;
    t.boundary.emplace_back(t.boundary.size(),
                            Observation{0, {u, 240}, u - 10});
  }
  auto no_room = t;
  geometry.SelectBoundary(no_room, latest, 0);
  Check(no_room.boundary.empty() && no_room.validation.size() == 6,
        "The zero budget lost validation observations");
  auto limited = t;
  geometry.SelectBoundary(limited, latest, 1);
  Check(limited.boundary.size() == 1 && limited.validation.size() == 5 &&
            limited.boundary.front().first == 5,
        "The pixel budget discarded the long baseline");
  geometry.SelectBoundary(t, latest, 8);
  Check(t.boundary.size() == 2 && t.validation.size() == 4 &&
            t.boundary[0].first == 5 && t.boundary[1].first == 3,
        "Redundant fixed views overconstrained a shared point");
  WindowTrack spread;
  spread.position = t.position;
  for (size_t i = 0; i < 5; ++i) {
    geometry.fixed_states[i].SetPose(Matrix3::Identity(), {.1 * (i + 1), 0, 0});
    spread.boundary.emplace_back(i, Observation{});
  }
  geometry.SelectBoundary(spread, latest, 8);
  Check(spread.boundary.size() == 5 && spread.validation.empty(),
        "Distinct baselines should survive up to the pixel budget");

  WindowTrack clustered;
  clustered.position = t.position;
  for (int i = 0; i < 5; ++i) {
    geometry.fixed_states[i].SetPose(Matrix3::Identity(), {.4 + .03 * i, 0, 0});
    clustered.boundary.emplace_back(i, Observation{});
  }
  geometry.fixed_states[5].SetPose(Matrix3::Identity(), {-1., 0, 0});
  clustered.boundary.emplace_back(5, Observation{});
  geometry.SelectBoundary(clustered, latest, 8);
  Check(clustered.boundary.size() == 2 && clustered.validation.size() == 4 &&
            clustered.boundary[0].first == 5 && clustered.boundary[1].first == 4,
        "Clustered bearings crowded out the opposite baseline");

  StereoFactorFactory factory(camera);
  VislamWindow w;
  w.fixed_capacity = 2;
  w.boundary = {{1, {0, 1}}, {2, {0}}};
  WindowGeometry work;
  work.factory = &factory;
  work.fixed_states.resize(2);
  for (int i = 0; i < 3; ++i) {
    auto& f = w.frames.emplace_back();
    f.id = 3 + i;
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1e5);
    if (i)
      for (int j = 0; j <= 10; ++j)
        f.from_previous.push_back(
            {(10 * (i - 1) + j) * 5000000LL, Vector3::Zero(), -w.Gravity()});
  }
  for (int p = 0; p < 2; ++p) {
    auto& track = work.tracks.emplace_back();
    track.point = p;
    track.requires_boundary = true;
    track.position = {0, 0, 4};
    // The selected views agree on a shift that would invalidate the
    // held-out pixel. The second point loses its sole historical inlier.
    const float u = p ? 320 : 325;
    for (int i = 0; i < 3; ++i)
      track.observations.emplace_back(i, Observation{p, {u, 240}, u - 10});
    track.boundary.emplace_back(0,
                                Observation{p, {u, p ? 290.f : 240.f}, u - 10});
    if (!p) track.validation.emplace_back(1, Observation{p, {320, 240}, 310});
  }
  const ImuNoise noise{.002, .03, .00002, .003};
  Check(w.Solve(noise, PreintegrationMethod::kTangent, &work) &&
            work.held_out == 1 && work.blocked_points == 2 &&
            work.rejected == 1 && w.boundary[0].measurements.count(1) == 0 &&
            w.boundary[1].measurements.count(0) == 1,
        "Lost or conflicting historical support was ignored");
  for (const auto& track : work.tracks)
    Check(track.fixed && track.observations.empty() &&
              track.position.isApprox(Vector3(0, 0, 4)),
          "An inconsistent shared point would be written to the map");
}

void TemporaryWeakBias() {
  VislamWindow w;
  w.keyframe_capacity = 2;
  const ImuNoise sensor{.002, .03, .00002, .003};
  for (int i = 0; i < 3; ++i) {
    auto& f = w.frames.emplace_back();
    f.id = i;
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1e5);
    if (i)
      for (int k = 0; k <= 10; ++k)
        f.from_previous.push_back(
            {(10 * i + k) * 5000000LL, Vector3::Zero(), -w.Gravity()});
  }
  auto reference = w;
  auto biased = w;
  w.accel_reference = Vector3::Zero();
  biased.accel_reference = Vector3(.05, 0, .2);
  Check(w.Solve(sensor, PreintegrationMethod::kTangent) && w.weak_axes == 2 &&
            reference.Solve(sensor, PreintegrationMethod::kTangent) &&
            w.prior->root.isApprox(reference.prior->root, 1e-9),
        "Temporary weak-direction information leaked into the QR prior");
  Check(biased.Solve(sensor, PreintegrationMethod::kTangent) &&
            biased.frames.back().state.BiasValues()[3] > .02 &&
            std::abs(biased.frames.back().state.BiasValues()[5]) < .001,
        "Weak bias prior must leave the gravity-parallel component free");
}

void MotionScaleFeedback() {
  const Vector3 ray(.1, .2, 1.);
  CameraPose relative;
  relative.rotation = Eigen::AngleAxisd(.2, Vector3::UnitY()).toRotationMatrix();
  relative.translation = Vector3(-.3, 0., -.7);
  const Vector3 match = relative.Transform(7. * ray);
  Check(ConsistentViRay(relative, ray.normalized(), match.normalized()) &&
        !ConsistentViRay(relative, ray.normalized(), (match + Vector3(0., .3, 0.)).normalized()),
        "The gyro-compensated epipolar check lost rotation or the translation direction");
  relative.translation *= 4.;
  Check(ConsistentViRay(relative, ray.normalized(), match.normalized()),
        "An unknown depth or metric scale must not change epipolar consistency");
  // After a long IMU outage there may be no usable marginalized bias
  // covariance. A moving restart must not silently revert to 0.02 rad/s.
  VislamWindow restart;
  const ImuNoise noise{.0004, .02, .00002, .002};
  MovingBiasSeed seed{1000000000LL, Bias::Constant(.0005), 6.};
  seed.Restore(restart, 101000000000LL, noise);
  Check(restart.restart_covariance && restart.bias_center == seed.mean &&
        restart.accel_reference && *restart.accel_reference == seed.mean.tail<3>() &&
        restart.restart_covariance->diagonal()[0] < 1.e-6 &&
        restart.restart_covariance->diagonal()[0] > 100. * noise.gyro_walk * noise.gyro_walk,
        "Moving restart discarded gyro calibration or ignored bias diffusion");
  restart.prior.emplace();
  restart.restart_covariance.reset();
  seed.Restore(restart, 102000000000LL, noise);
  Check(!restart.restart_covariance, "Stacked the startup prior on a live QR marginal");
  // Eliminate unknown initial velocity and constant gravity. A uniform
  // drive must not produce a metric observation, even with a large speed.
  std::vector<MotionScaleSample> straight, turning;
  for (int i = 0; i <= 90; ++i) {
    const double t = .1 * i;
    const Vector3 translation(8 * t, .5 * t * t, 0.);
    const Vector3 motion = translation + Vector3(std::sin(2. * t), std::cos(t), 0.);
    const Vector3 nuisance(3. * t, .3 * t, 4.905 * t * t);
    straight.push_back({t, translation, 1.1 * translation + nuisance});
    turning.push_back({t, motion, 1.1 * motion + nuisance});
  }
  Check(!FitMotionScale(straight, 6.),
        "Initial velocity and constant acceleration cannot identify scale");
  auto measured = FitMotionScale(turning, 6.);
  Check(measured && std::abs(*measured - 1.1) < 1.e-9,
        "Independent inertial curvature should recover the metric scale");
  auto rescaled = turning;
  for (auto& s : rescaled) s.camera *= .25;
  auto recovery = FitMotionScale(rescaled, 6.);
  Check(recovery && *recovery > 1. && *recovery < 2.,
        "A coherent out-of-range scale cannot recover after a long outage");
  turning.back().camera.x() += 9.;
  Check(!FitMotionScale(turning, 6.), "Outlier changed the scale of a moving VIO");
  MotionScaleGate motion_gate;
  Check(!motion_gate.Confirm(1000000000LL, 1.2, 1., 6.) &&
        !motion_gate.Confirm(1500000000LL, .8, 1., 6.),
        "A single or contradictory scale vote changed the window");
  const auto step = motion_gate.Confirm(2000000000LL, .81, 1., 6.);
  Check(step && *step >= .9 && *step < 1. &&
        !motion_gate.Confirm(2500000000LL, .81, 1., 6.),
        "Large scale changes must be limited and confirmed again");
  // A fit over the last six seconds measures approximately the midpoint
  // scale. Use only past fits, in map units, including across earlier
  // corrections. An isolated noisy fit must not dominate the drift rate.
  MotionScaleGate falling;
  double scale = 1.;
  for (int i = 0; i <= 60; ++i) {
    const double t = .5 * i;
    const double observed = std::exp(-.009 * (t - 3.)) * (i == 54 ? 1.2 : 1.);
    if (const auto s = falling.Confirm(i * 500000000LL, observed / scale, scale, 6.))
      scale *= *s;
  }
  Check(std::abs(std::log(scale) + .009 * 30.) < .026,
        "Scale feedback kept the lag of the moving baseline");
  Check(!falling.Confirm(31000000000LL, std::nullopt, scale, 6.),
        "Unsupported coast extrapolated an inertial scale");
  MetricHistory::ScaleCorrection feedback{1.08, false, 100, 5000000000LL, {}, {}};
  Check(feedback.Current(5300000000LL, 99) &&
            !feedback.Current(5300000000LL, 100) &&
            !feedback.Current(4999999999LL, -1) &&
            !feedback.Current(6500000001LL, -1),
        "A delayed scale proposal crossed a gap or left its measurement interval");
  // Solver jitter must not choose the image on which a marginal is discarded.
  const HistorySchedule nominal;
  ScaleFeedback startup_gate;
  Check(!startup_gate.Advance(feedback, 5100000000LL, nominal, false, {}) &&
            startup_gate.Advance({}, 5150000000LL, nominal, false, {}).has_value(),
        "Bootstrap should correct depth within half a history interval");
  auto motion = feedback;
  motion.from_motion = true;
  for (const int64_t elapsed : {50000000, 150000000, 200000000}) {
    ScaleFeedback gate;
    Check(!gate.Advance(motion, 5000000000LL + elapsed, nominal, true, {}),
          "A motion-scale update followed wall time");
    auto ready = gate.Advance({}, 5250000000LL, nominal, true, {});
    Check(ready && ready->frame == 100 && ready->from_motion &&
              !gate.Advance({}, 5300000000LL, nominal, true, {}),
          "Confirmed displacement must be consumed once at the scheduled exposure");
  }
  Check(!startup_gate.Advance(motion, 5150000000LL, nominal, true, {}) &&
            !startup_gate.Advance({}, 5250000000LL, nominal, true,
                                  std::make_pair(5200000000LL, .97)),
        "A newer contradictory depth failed to veto displacement feedback");
  for (const int64_t elapsed : {150000000, 350000000}) {
    ScaleFeedback gate;
    Check(!gate.Advance(feedback, 5000000000LL + elapsed, nominal, true, {}),
          "Early scale refit followed wall time");
    auto ready = gate.Advance({}, 5500000000LL, nominal, true, {});
    Check(ready && ready->frame == 100 &&
              !gate.Advance({}, 5550000000LL, nominal, true, {}),
          "Scale refit must trigger once at the next solve epoch");
  }
  ScaleFeedback gate;
  gate.Advance(feedback, 5200000000LL, nominal, true, {});
  Check(!gate.Advance({}, 5500000000LL, nominal, true,
                      std::make_pair(5400000000LL, .98)),
        "Newer contradictory depths must veto an old scale correction");
  gate.Advance(feedback, 5200000000LL, nominal, true, {});
  gate = {};
  Check(!gate.Advance({}, 5500000000LL, nominal, true, {}),
        "Pending scale crossed a gauge change");
  const Vector3 arm(.09, -.05, .03);
  const Matrix3 yaw =
      Eigen::AngleAxisd(.8, Vector3::UnitZ()).toRotationMatrix();
  const auto sample = [&](MotionScaleCheck& check, int64_t now, double scale,
                          double speed = 1., double sideways = 0.,
                          double depth_scale = 1., size_t support = 25,
                          int64_t depth_age = 0) {
    std::array<State, 25> local, metric;
    std::vector<ScaleView> views;
    for (size_t i = 0; i < local.size(); ++i) {
      const int64_t age = (24 - i) * 250000000LL;
      const double dt = -age * 1.e-9;
      const auto r = Eigen::AngleAxisd(dt, Vector3::UnitY()).toRotationMatrix();
      const Vector3 camera = dt * speed * Vector3::UnitX();
      local[i].SetPose(r, camera - r * arm + Vector3(5., .3, -1.));
      const double k = i == 21 ? scale + .12 : scale;
      metric[i].SetPose(yaw * r, yaw * (k * camera - r * arm) +
                                     Vector3(2., 7. + dt * sideways, .5));
      views.push_back({now - age, local[i], metric[i]});
    }
    return check.Observe(
        views, arm, support, .02, .003,
        MotionScaleCheck::DepthEstimate{now - depth_age, depth_scale});
  };
  constexpr int64_t t = 10000000000LL, half = 500000000LL;
  MotionScaleCheck check;
  Check(!sample(check, t, 1.08), "One solve cannot trigger a scale refit");
  const auto confirmed = sample(check, t + half, 1.09);
  Check(confirmed && std::abs(*confirmed - 1.09) < 1.e-10,
        "Camera-centre scale must ignore body rotation and one bad baseline");
  check.Refit(t + half);
  Check(!sample(check, t + 2 * half, 1.09) &&
            !sample(check, t + 3 * half, 1.09),
        "A refit must discard earlier displacement evidence");
  Check(!sample(check, t + 8 * half, 1.09) &&
            !sample(check, t + 9 * half, .91) &&
            !sample(check, t + 10 * half, .91, 1., 0., 1.08) &&
            !sample(check, t + 11 * half, .91, 1., 0., 1., 200),
        "Stale, contradictory or well-supported views must not refit");
  for (int i = 0; i < 3; ++i) {
    const auto now = t + (12 + i) * half;
    Check(!sample(check, now, .91, 0.) &&
              !sample(check, now, .91, 1., .22),
          "Pure rotation or inconsistent travel direction supplied scale");
  }
  check = {};
  Check(!sample(check, t, .91) &&
            !sample(check, t + half, .91, 1., 0., 1.08, 25, 1800000000LL) &&
            sample(check, t + 2 * half, .91, 1., 0., 1.08, 25, 1800000001LL),
        "Only a recent contradictory depth can veto confirmed travel");
  check = {};
  Check(!sample(check, t, 1.1) && !sample(check, t + 4 * half, 1.1),
        "An old fit cannot confirm a new scale");
}

void LockedGyroWindow() {
  const ImuNoise noise{.002, .03, .00002, .003};
  const Matrix3 response =
      Eigen::AngleAxisd(.025, Vector3::UnitY()).toRotationMatrix();
  const Vector3 rate(.8, -.2, 1.2);
  for (auto method : {PreintegrationMethod::kTangent,
                      PreintegrationMethod::kMidpoint}) {
    VislamWindow w;
    w.bias_center.head<3>() = Vector3(.006, -.003, .002);
    auto& start = w.frames.emplace_back();
    start.id = 0;
    start.state.BiasValues() = w.bias_center;
    start.visual.reference = start.state;
    start.visual.root.diagonal().setConstant(1e5);
    w.restart_velocity = Vector3::Zero();
    w.restart_speed_sigma = .02;
    auto& next = w.frames.emplace_back();
    next.id = 1;
    for (int i = 0; i <= 20; ++i)
      next.from_previous.push_back(
          {i * 5000000LL, rate + w.bias_center.head<3>(), -w.Gravity()});
    // A prediction made before calibration locked can remain in the cache.
    const auto raw = next.integration.Get(next.from_previous, noise, method,
                                          w.bias_center);
    next.state = Propagate(start.state, raw, w.Gravity());
    const auto corrected = PreintegrateWithGyroResponse(
        next.from_previous, noise, w.bias_center, method, response);
    Check(w.Solve(noise, method, nullptr, 8, 0., {}, WindowUpdate::kJoint, 1,
                  response) &&
              w.stats.integrated == 1 && w.stats.reused == 0,
          "A gyro calibration change must re-integrate live edges");
    Check(corrected.rotation.angularDistance(
              Eigen::Quaterniond(w.frames.back().state.Rotation())) < 1.e-6 &&
              corrected.rotation.angularDistance(raw.rotation) > .001,
          "Short-window rotation disagrees with calibrated propagation");
    bool reused = false;
    w.frames.back().integration.Get(w.frames.back().from_previous, noise,
                                    method, w.bias_center, &reused, response);
    Check(reused, "Identical calibrated intervals must remain reusable");
  }
}

void RigSolve() {
  const ImuNoise noise{.0002, .02, .00002, .003};
  VislamWindow window;
  window.recent_full_states = 3;
  window.keyframe_capacity = 6;
  auto& rig = window.rig.emplace();
  rig.clock = rig.rotation = rig.translation = true;
  rig.nominal = {Eigen::AngleAxisd(.0003, Vector3::UnitY()).toRotationMatrix(),
                 {0., .00035, 0.}};
  const auto packets = [](int i, int64_t shift) {
    std::vector<ImuSample> edge;
    for (int j = 0; j <= 50; ++j) {
      const auto stamp = (50 * (i - 1) + j) * 1000000LL + shift;
      const double t = stamp * 1e-9;
      edge.push_back({stamp,
                      {sin(31 * t), cos(18 * t), sin(27 * t)},
                      {cos(23 * t), .2, -9.81}});
    }
    return edge;
  };
  StereoFactorFactory factory(camera);
  WindowGeometry geometry;
  geometry.factory = &factory;
  geometry.body_from_camera = rig.nominal;
  for (int i = 0; i < 8; ++i) {
    auto& f = window.frames.emplace_back();
    f.id = i;
    if (i) {
      f.from_previous = packets(i, 0);
      const auto truth = TangentPreintegrate(packets(i, 150000), noise);
      f.state = Propagate(window.frames[i - 1].state, truth, window.Gravity());
      const auto delta = TangentPreintegrate(f.from_previous, noise);
      const auto j = ClockDerivative(delta, f.from_previous.front(),
                                     f.from_previous.back());
      const Eigen::AngleAxisd angle(delta.rotation.conjugate() *
                                    truth.rotation);
      Eigen::Matrix<double, 9, 1> observed;
      observed << angle.axis() * angle.angle(), truth.velocity - delta.velocity,
          truth.position - delta.position;
      Check((observed / .00015 - j).norm() < .02, "Clock endpoint Jacobian");
      const auto response =
          Eigen::AngleAxisd(.1, Vector3::UnitX()).toRotationMatrix();
      const auto shifted = [&](int64_t dt) {
        return PreintegrateWithGyroResponse(packets(i, dt), noise, Bias::Zero(),
                                            PreintegrationMethod::kTangent,
                                            response);
      };
      const auto a = shifted(0), b = shifted(150000);
      const Eigen::AngleAxisd diff(a.rotation.conjugate() * b.rotation);
      observed << diff.axis() * diff.angle(), b.velocity - a.velocity,
          b.position - a.position;
      const auto corrected = ClockDerivative(
          a, f.from_previous.front(), f.from_previous.back(), response);
      Check((observed / .00015 - corrected).norm() < .02,
            "Calibrated clock Jacobian must use both corrected endpoints");
    }
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1e6);
  }
  for (int p = 0; p < 60; ++p) {
    auto& track = geometry.tracks.emplace_back();
    track.point = p;
    track.fixed = true;
    track.position = {.13 * (p % 10) - .6, .15 * (p / 10) - .4,
                      2. + .25 * (p % 8)};
    for (int i = 0; i < 8; ++i) {
      const auto& s = window.frames[i].state;
      const Vector3 pc =
          s.Rotation().transpose() * (track.position - s.Position());
      const float u = 320 + 400 * pc.x() / pc.z(),
                  v = 240 + 400 * pc.y() / pc.z();
      track.observations.emplace_back(
          i, Observation{p, {u, v}, float(u - 40 / pc.z())});
    }
  }
  Check(window.Solve(noise, PreintegrationMethod::kTangent, &geometry),
        "Shared rig solve failed");
  Check(std::abs(rig.x[6] - .00015) < .00003 &&
            Eigen::AngleAxisd(rig.Pose().rotation).angle() < .0001 &&
            rig.Pose().translation.norm() < .0002,
        "Shared rig correction failed to recover injected clock and pose");
  Check(window.prior && window.prior->rig &&
            window.prior->root.rightCols(7).norm() > 0,
        "Lost calibration information in marginalization");
}

void RigGates() {
  RigSchedule schedule;
  StereoConfig c;
  c.estimate_extrinsic_rotation = true;
  c.estimate_extrinsic_translation = true;
  RigState rig;
  WindowFrame f;
  f.from_previous.resize(2);
  Preintegration d;
  d.dt = .05;
  State prev;
  int tick = 0;
  const auto step = [&](const Vector3& w, bool bad) {
    d.rotation =
        Eigen::Quaterniond(Eigen::AngleAxisd(.05 * w.norm(), w.normalized()));
    f.from_previous.back().timestamp = ++tick * 50000000LL;
    f.from_previous.front().gyro = w;
    f.from_previous.back().gyro = 1.15 * w;
    f.state = Propagate(prev, d, VislamWindow::Gravity());
    if (bad) f.state.pose[3] += .03;
    return schedule.Prepare(c, d, f, prev, true, rig);
  };
  f.stationary = true;
  for (int i = 0; i < 30; ++i)
    Check(!step(Vector3::UnitX(), false), "Stationary rig changed");
  f.stationary = false;
  for (int i = 0; i < 35; ++i) {
    step(Vector3::UnitX() * cos(i), false);
    Check(!rig.rotation && !rig.translation, "Single-axis calibration");
  }
  int count = 0;
  for (int i = 0; i < 130; ++i) {
    if (step({sin(i * .21), cos(i * .4), sin(i * .5)}, false)) {
      Check(rig.rotation && rig.clock && rig.translation,
            "Lost rig excitation");
      ++count;
      schedule.Accepted(rig, rig);
    }
  }
  Check(count == 6 && schedule.frozen(), "Stable rig did not freeze");
  bool resumed = false;
  for (int i = 0; i < 70; ++i)
    resumed |= step({sin(i * .21), cos(i * .4), sin(i * .5)}, true);
  Check(resumed && !schedule.frozen(),
        "Persistent innovations did not reopen calibration");
}

void MixedWindow(size_t recent = 0, bool throttle = false, bool rig = false) {
  StereoFactorFactory factory(camera);
  VislamWindow window;
  window.keyframe_capacity = 3;
  window.recent_full_states = recent;
  if (rig) window.rig.emplace();
  const ImuNoise noise{.002, .03, .00002, .003};
  for (int i = 0; i <= 32; ++i) {
    auto& f = window.frames.emplace_back();
    f.id = i;
    f.keyframe = i % 2 == 0 || i > 22;
    f.state.SetPose(Matrix3::Identity(), {.05 * i, 0, 0});
    f.state.Velocity() = Vector3::UnitX();
    if (!i) {
      f.visual.reference = f.state;
      f.visual.root.diagonal().setConstant(1e5);
      continue;
    }
    for (int j = 0; j <= 10; ++j)
      f.from_previous.push_back(
          {(10 * (i - 1) + j) * 5000000LL, Vector3::Zero(), -window.Gravity()});
    WindowGeometry geometry;
    geometry.factory = &factory;
    const bool latest = throttle && i % 4 == 3;
    if (latest) f.state.Velocity().y() += .01;
    for (int p = 0; p <= 24; ++p) {
      auto& t = geometry.tracks.emplace_back();
      t.point = p;
      const Vector3 truth(.15 * (p % 6) - .3, .2 * (p / 6) - .3, 4.);
      t.position = latest ? truth : truth + Vector3(.01, -.01, .02);
      for (size_t j = 0; j < window.frames.size(); ++j) {
        const int id = window.frames[j].id;
        // Track 24 is born on ordinary frame 1, retired at step 7.
        if (p == 24 && (id == 0 || i > 7)) continue;
        const float u = 320 + 100 * (truth.x() - .05 * id),
                    v = 240 + 100 * truth.y();
        t.observations.emplace_back(j, Observation{p, {u, v}, u - 10});
      }
    }
    const auto previous = window.frames[window.frames.size() - 2].state;
    Check(
        window.Solve(noise, PreintegrationMethod::kTangent, &geometry, 8, 0, {},
                     latest ? WindowUpdate::kLatest : WindowUpdate::kJoint) &&
            window.stats.latest_only == latest,
        "Stereo/IMU solve failed");
    if (latest)
      Check(geometry.solved[geometry.solved.size() - 2].pose == previous.pose &&
                geometry.tracks.front().position == Vector3(-.3, -.3, 4.) &&
                std::abs(window.frames.back().state.Velocity().y()) < 1e-5,
            "Conditional update changed history or failed to correct velocity");
    if (i == 1)
      Check(!geometry.tracks.back().fixed && !geometry.rejected,
            "A valid stereo singleton must not become a pose anchor");
    Check((geometry.tracks.front().position - Vector3(-.3, -.3, 4.)).norm() <
              1e-4,
          "Joint solve did not recover shared XYZ");
    Check(std::abs(window.frames.back().state.Position().x() - .05 * i) < 1e-5,
          "Interior marginalization changed constant velocity");
    if (i < 6) continue;
    const size_t expected = i <= 22 ? 6 : i <= 24 ? 5 : i <= 26 ? 4 : 3;
    Check(window.prior && window.frames.size() == expected &&
              window.prior->ids.size() == expected &&
              window.frames.front().id == 0 && window.protected_id == 0,
          "Wrong surviving baseline/prior");
    if (i > 22 && i <= 27 && i % 2)
      Check(window.expired_id == i - 6 && window.dropped_id >= 0,
            "Ordinary expiration must coexist with keyframe removal");
    if (i <= 22 && i % 2)
      Check(window.dropped_id == i - 6, "Wrong ordinary frame removed");
    if (i == 7)
      Check(window.frames.back().absorbed.count(24),
            "Retired pixels were not consumed");
    const size_t compact = window.PoseOnlyCount();
    Check((recent ? compact > 0 : compact == 0) &&
              window.prior->root.cols() ==
                  int(15 * expected - 9 * compact) + (rig ? 7 : 0) &&
              window.prior->rig.has_value() == rig,
          "Wrong active navigation dimension");
    for (size_t j = 1; j < window.frames.size(); ++j) {
      const auto& state = window.frames[j];
      Check(window.prior->ids[j] == state.id &&
                state.from_previous.empty() ==
                    (j <= compact || state.id > window.frames[j - 1].id + 1),
            "Duplicate or missing IMU edge after interior removal");
    }
  }
}
}  // namespace
void TestVislamWindow() {
  VisualFallbackOrigin();
  RecoveredAliases();
  HistoryStartup();
  ConditionalHistoryTracking();
  OdometryCorrection();
  WeakVisualCoast();
  InverseDepthChart();
  DelayedKeyframe();
  DelayedKeyframe(true);
  RestartUncertainty();
  DelayedMonoAlignment();
  MonocularBatchStart();
  Cadence();
  StoppedBaseline();
  Jacobians();
  JointRelativeCovariance();
  TrackingPosePrior();
  FisheyeJacobians();
  PinholeProjection(true, false);
  PinholeProjection(false, false);
  PinholeProjection(false, true);
  RightYawCalibration();
  PartialSchur();
  DeferredMonoPrior();
  TemporalDepth();
  FixedBoundaryAndOutliers();
  RebuildVelocity();
  SparseKeyframeRefit();
  TranslationRecovery();
  BoundaryConsistency();
  TemporaryWeakBias();
  MixedWindow();
  MixedWindow(2);
  MixedWindow(2, true);
  MixedWindow(2, true, true);
  MotionScaleFeedback();
  LockedGyroWindow();
  RigSolve();
  RigGates();
}
