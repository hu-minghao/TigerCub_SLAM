#include <ceres/normal_prior.h>

#include <algorithm>
#include <stdexcept>

#include "../src/frontend/vi_translation_recovery.h"
#include "../src/optimization/vislam_factors.h"
#include "../src/optimization/vislam_load.h"
#include "../src/optimization/vislam_rig.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace {
using namespace keyframe;
using namespace keyframe::inertial;
void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
const Camera camera{400, 400, 320, 240, .1};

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
void Cadence() {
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
  for (size_t b = 0; b < params.size(); ++b) {
    const int cols = cost->parameter_block_sizes()[b];
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> j(
        n, cols);
    std::vector<double*> jac(params.size(), nullptr);
    jac[b] = j.data();
    Check(cost->Evaluate(params.data(), r.data(), jac.data()),
          "Factor evaluation failed");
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
  RigState rig;
  rig.nominal = window.body_from_camera;
  rig.x << .01, -.02, .005, .02, .01, -.025, .002;
  CheckJacobian(PixelCost(window, obs, &rig), {state.pose.data(), point.data(),
                                               rig.x.data(), rig.x.data() + 3});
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
    motion[i].stationary = problem.AddResidualBlock(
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
  const auto end = Propagate(start, edge, VislamWindow::Gravity());
  start.Velocity().setConstant(99.);
  Check(VislamWindow::InitialVelocity(start, end, edge).isApprox(speed, 1e-12),
        "Refit reused stale velocity or used the wrong gravity frame");
}

void TranslationRecovery() {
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
  RestartUncertainty();
  Cadence();
  StoppedBaseline();
  Jacobians();
  FisheyeJacobians();
  PartialSchur();
  TemporalDepth();
  FixedBoundaryAndOutliers();
  RebuildVelocity();
  TranslationRecovery();
  BoundaryConsistency();
  TemporaryWeakBias();
  MixedWindow();
  MixedWindow(2);
  MixedWindow(2, true);
  MixedWindow(2, true, true);
  RigSolve();
  RigGates();
}
