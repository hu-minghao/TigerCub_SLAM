#include <Eigen/QR>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "tiger_vslam/imu_playback.h"
#include "tiger_vslam/inertial_residuals.h"
#include "tiger_vslam/vislam_calibration.h"
#include "tiger_vslam/vislam_observability.h"

namespace {
using namespace keyframe;
using namespace keyframe::inertial;
const ImuNoise noise{.002, .03, .00002, .003};
void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void RotatingSpecificForce() {
  // Constant body-x force under constant yaw has a closed-form world integral.
  std::vector<ImuSample> samples;
  for (int k = 0; k <= 100; ++k)
    samples.push_back({k * 5000000LL, {0, 0, 2}, {1, 0, 0}});
  const auto d = TangentPreintegrate(samples, noise);
  const Vector3 v(std::sin(1.) / 2, (1 - std::cos(1.)) / 2, 0);
  const Vector3 p((1 - std::cos(1.)) / 4, (1 - std::sin(1.)) / 4, 0);
  Check((d.velocity - v).norm() < 3e-6 && (d.position - p).norm() < 3e-6,
        "Rotating force integration is phase shifted");
}

void EmptyDeadline() {
  VislamWindow window;
  window.frames.resize(2);
  window.frames[0].id = 0;
  window.frames[1].id = 1;
  for (auto& f : window.frames) f.visual.root.diagonal().setConstant(1e4);
  auto& latest = window.frames.back();
  latest.state.SetPose(Matrix3::Identity(), {.2, 0., 0.});
  for (int i = 0; i <= 10; ++i)
    latest.from_previous.push_back(
        {i * 5000000LL, Vector3::Zero(), -window.Gravity()});
  Check(
      !window.Solve(noise, PreintegrationMethod::kTangent, nullptr, 4, 1e-9) &&
          window.stats.timed_out && !window.prior && !window.stats.steps,
      "Deadline before the first update committed a prediction");
}

void CachedEdge() {
  std::vector<ImuSample> samples;
  for (int k = 0; k <= 10; ++k)
    samples.push_back({k * 5000000LL, {.4, .3, -.2}, {1., .1, -9.7}});
  for (auto method :
       {PreintegrationMethod::kTangent, PreintegrationMethod::kMidpoint}) {
    ImuEdgeCache cache;
    bool hit = true;
    Bias b = Bias::Zero();
    const auto first = cache.Get(samples, noise, method, b, &hit);
    Check(!hit, "Cold cache must integrate");
    b[0] = .0003;
    b[4] = .003;
    const auto delta = cache.Get(samples, noise, method, b, &hit);
    Check(hit && delta.bias == first.bias, "Lost edge linearization");
    auto integrate = method == PreintegrationMethod::kTangent
                         ? TangentPreintegrate
                         : Preintegrate;
    State from;
    from.BiasValues() = b;
    auto to =
        Propagate(from, integrate(samples, noise, b), VislamWindow::Gravity());
    to.BiasValues() = b;
    Eigen::Matrix<double, 15, 1> residual;
    NavigationResidual{{delta, noise, true}}(from.pose.data(), to.pose.data(),
                                             VislamWindow::Gravity().data(),
                                             residual.data());
    Check(residual.norm() < .001, "Wrong cached bias correction");
    b[4] += .04;
    Check(cache.Get(samples, noise, method, b, &hit).bias == b && !hit,
          "Large accelerometer bias change reused stale integration");
    b[0] += .01;
    cache.Get(samples, noise, method, b, &hit);
    Check(!hit, "Large gyro change reused stale integration");
    samples[4].gyro.y() += .01;
    cache.Get(samples, noise, method, b, &hit);
    Check(!hit, "Changed IMU sample reused stale integration");
    auto changed = noise;
    changed.acceleration *= 2;
    cache.Get(samples, changed, method, b, &hit);
    Check(!hit, "Changed IMU noise reused stale information");
    cache.Get(samples, changed,
              method == PreintegrationMethod::kTangent
                  ? PreintegrationMethod::kMidpoint
                  : PreintegrationMethod::kTangent,
              b, &hit);
    Check(!hit, "Different integrator reused an old delta");
  }
}
void TangentBiasAndFisher() {
  std::vector<ImuSample> samples;
  for (int k = 0; k <= 40; ++k)
    samples.push_back({k * 5000000, {.1 * k, 1., -.7}, {.4, .03 * k, -9.7}});
  const auto base = TangentPreintegrate(samples, noise);
  for (int j = 0; j < 6; ++j) {
    Bias db = Bias::Zero();
    db[j] = 1e-6;
    const auto shifted = TangentPreintegrate(samples, noise, db);
    Eigen::AngleAxisd da(base.rotation.conjugate() * shifted.rotation);
    Eigen::Matrix<double, 9, 1> change;
    change << da.axis() * da.angle(), shifted.velocity - base.velocity,
        shifted.position - base.position;
    Check((change - base.bias_jacobian * db).norm() < 1e-11,
          "Tangent bias transport");
  }
  State start;
  auto end = Propagate(start, base, VislamWindow::Gravity());
  const Matrix3 e =
      Eigen::AngleAxisd(1.4, Vector3(1, 2, 3).normalized()).toRotationMatrix();
  end.SetPose(end.Rotation() * e, end.Position());
  Eigen::Matrix<double, 15, 1> r;
  NavigationResidual{{base, noise, true}}(start.pose.data(), end.pose.data(),
                                          VislamWindow::Gravity().data(),
                                          r.data());
  const Matrix3 l = base.information.topLeftCorner<3, 3>();
  const Matrix3 a = l.transpose() * l;
  const Matrix3 s = .5 * a.trace() * Matrix3::Identity() - a;
  const double expected = (s * (Matrix3::Identity() - e)).trace();
  Check(std::abs(.5 * r.head<3>().squaredNorm() / expected - 1) < 1e-10,
        "Matrix Fisher rotation likelihood");
  samples[2].timestamp += 30000000;
  bool rejected = false;
  try {
    TangentPreintegrate(samples, noise);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  Check(rejected, "Must reject large IMU gaps");
}
void TiltObservability() {
  std::vector<State> states(41);
  Check(WeakTiltProjector(states).isApprox(Eigen::Matrix2d::Identity()),
        "Stationary tilt and accelerometer bias are ambiguous");
  const Vector3 axis = Vector3(1, 2, 0).normalized();
  const Matrix3 initial =
      Eigen::AngleAxisd(.8, Vector3::UnitY()).toRotationMatrix();
  for (int i = 0; i < 41; ++i)
    states[i].SetPose(Eigen::AngleAxisd(.02 * (i - 20), axis) * initial,
                      Vector3::Zero());
  // Perturbations normal to the horizontal rotation axis produce a
  // specific force parallel to that axis, constant in body coordinates.
  const auto weak = WeakTiltProjector(states);
  Check((weak * axis.head<2>()).norm() < 1e-10 &&
            std::abs(weak.trace() - 1.) < 1e-10,
        "A single horizontal axis leaves exactly one weak tilt mode");
  for (int i = 0; i < 41; ++i)
    states[i].SetPose(
        Eigen::AngleAxisd(.02 * (i - 20), Vector3::UnitZ()) * initial,
        Vector3::Zero());
  Check(WeakTiltProjector(states).isZero(1e-10),
        "Yaw excitation distinguishes both horizontal gravity components");
}
void SquareRootPrior() {
  Eigen::MatrixXd system = Eigen::MatrixXd::Random(38, 31);
  system.col(4) = system.col(3);
  const auto prior = Eliminate(system, 15);
  const Eigen::MatrixXd a = system.leftCols(15);
  const Eigen::MatrixXd b = system.rightCols(16);
  const Eigen::MatrixXd projected = b - a * a.colPivHouseholderQr().solve(b);
  const Eigen::MatrixXd error =
      prior.transpose() * prior - projected.transpose() * projected;
  Check(error.topRows(15).norm() < 1e-10,
        "Prior must preserve curvature and gradient");
}

void StationaryGravityWindow() {
  VislamWindow window;
  const Matrix3 r = Eigen::AngleAxisd(
                        .8, Vector3(1, 2, 3).normalized()).toRotationMatrix();
  const Vector3 gravity =
      Vector3(1.2, -2.1, -3.3).normalized() * 9.81;
  const Vector3 specific = -r.transpose() * gravity;
  for (int i = 0; i < 8; ++i) {
    auto& f = window.frames.emplace_back();
    f.state.SetPose(r, Vector3(.4, -.2, .1));
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1e3);
    f.state.Velocity() = Vector3(.3, -.1, .2);
    if (i)
      for (int j = 0; j <= 10; ++j)
        f.from_previous.push_back(
            {(10 * (i - 1) + j) * 5000000, Vector3::Zero(), specific});
  }
  const auto transform =
      window.AlignGravity(noise, PreintegrationMethod::kTangent, gravity);
  Check(transform && (transform->rotation * gravity - window.Gravity()).norm() < 1e-9,
        "Stationary gravity must align the measured specific force");
  const auto& start = window.frames.front().state;
  Check(start.Position().isZero() && start.Velocity().isZero() &&
            (start.Rotation() * specific + window.Gravity()).norm() < 1e-9,
        "Stationary alignment must zero velocity and preserve the anchor");
}

void GravityWindow(PreintegrationMethod method, size_t recent = 0) {
  VislamWindow window;
  window.keyframe_capacity = 8;
  window.recent_full_states = recent;
  const Matrix3 r = Eigen::AngleAxisd(.8, Vector3::UnitX()).toRotationMatrix();
  const Vector3 g(0., 9.81, 0.);
  const Vector3 specific = -r.transpose() * g;
  const Vector3 origin(3, 2, -1);
  const Vector3 velocity(.3, -.2, .5);
  for (int i = 0; i < 8; ++i) {
    auto& f = window.frames.emplace_back();
    f.state.SetPose(r, origin + velocity * (.05 * i));
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1e3);
    if (i)
      for (int j = 0; j <= 10; ++j)
        f.from_previous.push_back(
            {(10 * (i - 1) + j) * 5000000, Vector3::Zero(), specific});
  }
  const auto transform = window.AlignGravity(noise, method);
  Check(transform && (transform->rotation * g - window.Gravity()).norm() < 1e-9,
        "Positive Z must point down");
  const auto& start = window.frames.front().state;
  Check(start.Position().norm() < 1e-9 &&
            (start.Velocity() - transform->rotation * velocity).norm() < 1e-9,
        "Navigation frame must rotate velocity and translate origin");
  Check((start.Rotation() * specific + window.Gravity()).norm() < 1e-9,
        "At rest specific force cancels gravity");
  for (int i = 8; i < 28; ++i) {
    WindowFrame f;
    for (int j = 0; j <= 10; ++j)
      f.from_previous.push_back(
          {(10 * (i - 1) + j) * 5000000, Vector3::Zero(), specific});
    f.state.SetPose(transform->rotation * r,
                    transform->rotation * velocity * (.05 * i));
    f.state.Velocity() = transform->rotation * velocity;
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1e3);
    f.state.pose[3] += .002;
    window.frames.push_back(f);
    Check(window.Solve(noise, method) && window.prior &&
              window.frames.size() == 8,
          "Repeated marginalization failed");
    Check(
        (window.frames.back().state.Position() - f.visual.reference.Position())
                .norm() < 1e-5,
        "Marginal prior changed constant-velocity solution");
  }
}
void PlaybackTest(const std::filesystem::path& dir) {
  ImuData imu(dir);
  constexpr int64_t start = 1000000000, tick = 5000000;
  State state;
  const Matrix3 r = Eigen::AngleAxisd(.4, Vector3::UnitZ()).toRotationMatrix();
  state.SetPose(r, {1, 0, 0});
  state.Velocity() = r * Vector3::UnitX();
  state.BiasValues().head<3>() = Vector3(.01, -.02, .04);
  std::vector<ImuOdometrySample> out;
  std::promise<std::thread::id> eighth;
  ImuPlayback clock(imu, [&](const auto& s) {
    out.push_back(s);
    if (out.size() == 8) eighth.set_value(std::this_thread::get_id());
  });
  const ImuDisplayAnchor display{12, {r.transpose(), {0, .3, 0}}, 2};
  clock.Correct(start, state, 1, start + 40 * tick, {}, display);
  auto sent = eighth.get_future();
  Check(sent.wait_for(std::chrono::seconds(2)) == std::future_status::ready &&
            sent.get() != std::this_thread::get_id(),
        "No independent IMU publication while the camera is idle");
  state.SetPose(r, {2, 0, 0});
  clock.Correct(start + 4 * tick, state, 1, start + 40 * tick, {}, display);
  clock.WaitForImage(start + 40 * tick);
  clock.Stop();
  Check(out.size() == 40 && out.back().published_steady_ns -
            out.front().published_steady_ns >= 150000000,
        "IMU publication was batched or lost packets");
  for (size_t i = 0; i < out.size(); ++i) {
    const auto& s = out[i];
    Check(s.timestamp_ns == start + int64_t(i + 1) * tick &&
              (s.BodyVelocity() - Vector3::UnitX()).norm() < 1e-8 &&
              s.reference_frame == 12 &&
              (s.reference_from_body.rotation - Matrix3::Identity()).norm() < 1e-8 &&
              (s.reference_from_body.translation -
               display.camera_from_gravity.Transform(
                   s.GravityFromBody().translation) / 2).norm() < 1e-8,
          "Incorrect IMU time, body velocity or relative display frame");
  }
  Check((out.back().GravityFromBody().translation - state.Position() -
         .18 * state.Velocity()).norm() < 1e-8,
        "Delayed correction did not replay packets");
  out.clear();
  ImuPlayback paused(imu, [&](const auto& s) { out.push_back(s); },
                     [] { return -1.; });
  paused.Correct(start, state, 1, start + 40 * tick);
  paused.WaitForImage(start + 3 * tick);
  paused.Stop();
  Check(out.size() == 3, "Paused IMU step crossed the requested boundary");

  out.clear();
  ImuPlayback shifted(imu, [&](const auto& s) { out.push_back(s); },
                      [] { return -1.; });
  shifted.Correct(start, state, 1, start + 3 * tick - 1);
  shifted.WaitForImage(start + 3 * tick - 1);
  shifted.Correct(start + 3 * tick + 1, state, 1, start + 3 * tick + 1);
  shifted.Stop();
  Check(out.size() == 3 && out.back().timestamp_ns == start + 3 * tick &&
            out.back().last_update_ns == start,
        "Clock adjustment at the last image skipped a physical IMU packet");
}
void IndependentClock(const std::filesystem::path& dir) {
  ImuData imu(dir);
  constexpr int64_t start = 1000000000, tick = 5000000;
  State state;
  state.BiasValues().head<3>() = Vector3(.01, -.02, .04);
  // Hold the first callback for more than 500 ms of sensor time. The other
  // sink and the clock must make progress without any image request.
  for (bool slow_log : {false, true}) {
    std::promise<void> release, ready;
    auto gate = release.get_future();
    auto progress = ready.get_future();
    std::vector<ImuOdometrySample> slow, fast;
    ImuOdometryCallback blocked = [&](const auto& s) {
      if (slow.empty()) gate.wait_for(std::chrono::seconds(3));
      slow.push_back(s);
    };
    ImuOdometryCallback independent = [&](const auto& s) {
      fast.push_back(s);
      if (fast.size() == 120) ready.set_value();
    };
    ImuPlayback clock(imu, slow_log ? independent : blocked, {},
                      slow_log ? blocked : independent);
    clock.Correct(start, state, 1, start + 120 * tick);
    const auto result = progress.wait_for(std::chrono::seconds(2));
    const auto head = clock.Latest();
    release.set_value();
    clock.Stop();
    Check(result == std::future_status::ready && head && head->InertialOnly() &&
              head->timestamp_ns == start + 120 * tick && slow.size() == 120 &&
              fast.size() == 120 && !fast[99].InertialOnly() &&
              fast[100].InertialOnly(),
          "Slow sink, stale anchor or 400 ms barrier blocked propagation");
    for (size_t i = 0; i < fast.size(); ++i) {
      const auto& s = fast[i];
      Check(s.timestamp_ns == start + int64_t(i + 1) * tick &&
                s.timestamp_ns == slow[i].timestamp_ns &&
                s.published_steady_ns == slow[i].published_steady_ns &&
                s.scheduled_steady_ns <= s.received_steady_ns &&
                s.received_steady_ns <= s.published_steady_ns &&
                s.published_steady_ns <= s.dispatched_steady_ns,
            "Sink lost or reordered a packet or its timestamp");
    }
  }

  // Replay past the live history capacity using the original file. A
  // delayed correction must catch up without republishing the past.
  std::vector<ImuOdometrySample> received;
  ImuPlayback stepped(imu, [&](const auto& s) { received.push_back(s); },
                      [] { return -1.; });
  const auto end = start + 1300 * tick;
  stepped.Correct(start, state, 1, end);
  stepped.WaitForImage(start + 1200 * tick);
  state.Velocity().x() = 1.;
  stepped.Correct(start + 10 * tick, state, 1, end);
  stepped.WaitForImage(start + 1201 * tick);
  const auto delayed = stepped.Latest();
  state.Velocity().setZero();
  stepped.Correct(start + 1200 * tick, state, 1, end);
  stepped.WaitForImage(start + 1202 * tick);
  stepped.Stop();
  Check(delayed && delayed->InertialOnly() &&
            std::abs(delayed->odom_from_body.translation.x() - 5.955) < 1e-8 &&
            received.size() == 1202 && !received.back().InertialOnly() &&
            received.back().odom_from_body.translation.norm() < 1e-8,
        "Long delay lost history, duplicated publication or failed to recover");
}

void CalibrationTest(const std::filesystem::path& dir, bool dynamic) {
  std::filesystem::create_directories(dir / "imu0");
  std::ofstream(dir / "imu0/sensor.yaml")
      << "T_BS: [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]\n"
      << "gyroscope_noise_density: .002\naccelerometer_noise_density: .03\n"
      << "gyroscope_random_walk: .00002\naccelerometer_random_walk: .003\n";
  std::ofstream csv(dir / "imu0/data.csv");
  csv << std::setprecision(16);
  const Vector3 bg(.01, -.02, .04);
  const auto omega = [&](double t) -> Vector3 {
    if (!dynamic) return Vector3::Zero();
    return {2 * std::sin(t * 7), 1.7 * std::cos(t * 9), 2.3 * std::sin(t * 5)};
  };
  for (int k = -10; k <= 1610; ++k) {
    const auto w = (omega(.005 * k) + bg).eval();
    const double ax = dynamic ? 4 * std::cos(.031 * k) : 0.;
    csv << 1000000000LL + k * 5000000LL << ',' << w.x() << ',' << w.y() << ','
        << w.z() << "," << ax << ",0,-9.81\n";
  }
  csv.close();
  ImuData imu(dir);
  const CameraPose bc{
      Eigen::AngleAxisd(.56, Vector3::UnitY()).toRotationMatrix(),
      {.1, .05, .01}};
  Bias bias = Bias::Zero();
  bias.head<3>() = bg;
  if (dynamic) bias.tail<3>() = Vector3(.1, -.06, .08);
  std::vector<StereoFrame> poses(41);
  State state;
  for (int i = 0; i <= 40; ++i) {
    const auto stamp = 1000000000LL + i * 50000000LL;
    poses[i].timestamp = stamp - 4000000;
    if (i)
      state = Propagate(state,
                        TangentPreintegrate(
                            imu.Between(stamp - 50000000, stamp), noise, bias),
                        VislamWindow::Gravity());
    poses[i].pose = Inverse(Compose({state.Rotation(), state.Position()}, bc));
  }
  StereoConfig config;
  config.online_vislam = PreintegrationMethod::kTangent;
  config.estimate_imu_extrinsics = true;
  // Exercise the later tilt refinement separately from startup calibration.
  auto extended = poses;
  for (int i = 41; i <= 160; ++i) {
    const auto stamp = 1000000000LL + i * 50000000LL;
    state = Propagate(
        state,
        TangentPreintegrate(imu.Between(stamp - 50000000, stamp), noise, bias),
        VislamWindow::Gravity());
    auto& f = extended.emplace_back();
    f.timestamp = stamp - 4000000;
    f.pose = Inverse(Compose({state.Rotation(), state.Position()}, bc));
  }
  Calibration initial;
  initial.body_from_camera = bc;
  initial.offset_ns = 4000000;
  initial.bias.head<3>() = bg;
  if (dynamic) initial.bias.tail<3>() = Vector3(.03, .02, -.01);
  initial.scale = 1.004;
  const Matrix3 tilt =
      Eigen::AngleAxisd(.02, Vector3::UnitX()).toRotationMatrix();
  for (auto& f : extended) f.pose.rotation *= tilt.transpose();
  const auto gravity = RefineGravity(extended, imu, config, initial);
  if (dynamic) {
    Check(gravity &&
              (*gravity - tilt * VislamWindow::Gravity()).norm() < .005 &&
              (initial.bias - bias).norm() < .005 && initial.scale == 1.004 &&
              initial.offset_ns == 4000000 &&
              initial.body_from_camera.rotation == bc.rotation,
          "Refinement failed to recover tilt and bias with a frozen rig");
    auto occasional = extended;
    for (int i : {48, 71, 93, 114})
      occasional[i].pose.translation.x() += .07;
    auto robust = initial;
    robust.bias.tail<3>() = Vector3(.03, .02, -.01);
    auto robust_g = RefineGravity(occasional, imu, config, robust);
    Check(robust_g && (robust.bias - bias).norm() < .005 &&
              (*robust_g - tilt * VislamWindow::Gravity()).norm() < .005,
          "Sparse visual defects biased the gravity fit");
    // A transient map deformation must not be explained by a new tilt.
    auto tail = extended;
    tail.back().pose.translation.x() += .18;
    auto checked = initial;
    Check(!RefineGravity(tail, imu, config, checked) && checked.bias == initial.bias,
          "A held-out 18 cm endpoint innovation was diluted by the fit history");
    auto corrupt = extended;
    corrupt[84].pose.translation.x() += .5;
    const auto accepted = initial.bias;
    Check(!RefineGravity(corrupt, imu, config, initial) &&
              initial.bias == accepted,
          "Inconsistent visual history replaced the trusted gravity fit");
  } else {
    Check(!gravity && initial.bias == bias,
          "Unexcited refit changed calibration");
  }
  const auto fit = Calibrate(poses, imu, config, bc);
  Check(fit && (fit->bias.head<3>() - bg).norm() < .001, "Gyro bias recovery");
  Check(
      fit->offset_observable == dynamic && fit->rotation_observable == dynamic,
      "Calibration observability");
  const auto stereo =
      Calibrate(poses, imu, config, bc, CalibrationMode::kStereo);
  Check(stereo && (stereo->bias.head<3>() - bg).norm() < .001 &&
            stereo->scale == 1. && !stereo->scale_observable &&
            stereo->stationary == !dynamic,
        "Stereo calibration must keep the calibrated baseline scale");
  if (!dynamic)
    Check((stereo->gravity_local - VislamWindow::Gravity()).norm() < 1e-9 &&
              stereo->bias.tail<3>().isZero(),
          "Stationary startup must use the mean specific force for gravity");
  const std::vector<StereoFrame> shortPoses(
      poses.begin(), poses.begin() + kStereoStartupFrames);
  const auto shortStereo =
      Calibrate(shortPoses, imu, config, bc, CalibrationMode::kStereo);
  Check(shortStereo && (shortStereo->bias.head<3>() - bg).norm() < .001 &&
            shortStereo->scale == 1.,
        "Short stereo startup failed to initialize IMU");
  if (dynamic)
    Check(std::abs(fit->offset_ns - 4000000) < 200000, "Offset sign and units");
  else
    Check(!fit->translation_observable && !fit->acceleration_observable &&
              fit->offset_ns == 0,
          "Static calibration must freeze ambiguous parameters");
  config.estimate_imu_extrinsics = false;
  config.estimate_time_offset = false;
  config.camera_imu_offset_s = .004;
  const auto fixed = Calibrate(poses, imu, config, bc);
  Check(fixed && fixed->offset_ns == 4000000 &&
            fixed->body_from_camera.rotation == bc.rotation &&
            fixed->body_from_camera.translation == bc.translation,
        "Fixed calibration changed");
  if (dynamic) {
    Check(fixed->acceleration_observable &&
              (fixed->bias.tail<3>() - bias.tail<3>()).norm() < .05,
          "Acceleration bias with multi-axis excitation");
    auto scaled = poses;
    for (auto& pose : scaled) pose.pose.translation /= 1.01;
    const auto metric = Calibrate(scaled, imu, config, bc);
    Check(metric && metric->scale_observable && metric->scale > fixed->scale,
          "Visual-inertial scale correction has wrong sign");
    const auto stereoMetric = Calibrate(
        scaled, imu, config, bc, CalibrationMode::kStereo);
    Check(stereoMetric && stereoMetric->scale == 1. &&
              !stereoMetric->scale_observable,
          "Stereo calibration must not fit scale");
    config.estimate_imu_extrinsics = true;
    auto wrong = bc;
    wrong.translation.x() += .01;
    wrong.rotation = Eigen::AngleAxisd(.01, Vector3::UnitX()) * bc.rotation;
    const auto extrinsic = Calibrate(poses, imu, config, wrong);
    Check(
        extrinsic && extrinsic->rotation_observable &&
            extrinsic->translation_observable &&
            (extrinsic->body_from_camera.rotation - bc.rotation).norm() <
                (wrong.rotation - bc.rotation).norm() &&
            (extrinsic->body_from_camera.translation - bc.translation).norm() <
                .01,
        "Extrinsic calibration must improve an excited rig");
  }
}
void OdometryRebase() {
  OdometryFrame frame;
  const Vector3 pivot(4, -2, 1);
  const Vector3 v(1, .3, -.2);
  const Matrix3 r = Eigen::AngleAxisd(.02, Vector3::UnitY()).toRotationMatrix();
  const CameraPose correction{r, pivot - r * pivot};
  const CameraPose start{
      Eigen::AngleAxisd(.4, Vector3::UnitZ()).toRotationMatrix(), pivot};
  ImuOdometrySample raw{1000000000, start, v, 990000000, 1};
  const auto before = frame.Project(raw);
  frame.Rebase(correction, raw.timestamp_ns);
  raw.odom_from_body = Compose(correction, start);
  raw.velocity = r * v;
  const auto after = frame.Project(raw);
  Check(
      after.odom_from_body.rotation.isApprox(before.odom_from_body.rotation) &&
          after.odom_from_body.translation.isApprox(pivot) &&
          after.velocity.isApprox(v),
      "Gravity refit jumped in odometry");
  // A real angular increment on the next packet must not be low-pass filtered.
  raw.timestamp_ns += 5000000;
  const Matrix3 turn =
      Eigen::AngleAxisd(.01, Vector3::UnitX()).toRotationMatrix();
  raw.odom_from_body.rotation *= turn;
  raw.odom_from_body.translation += .005 * raw.velocity;
  const auto next = frame.Project(raw);
  const auto recovered = Compose(next.gravity_from_odom, next.odom_from_body);
  Check(
      (next.odom_from_body.rotation - start.rotation * turn).norm() < .0001 &&
          (next.odom_from_body.translation - pivot - .005 * v).norm() < 3e-7 &&
          recovered.rotation.isApprox(raw.odom_from_body.rotation) &&
          recovered.translation.isApprox(raw.odom_from_body.translation) &&
          (next.gravity_from_odom.rotation * next.velocity)
              .isApprox(raw.velocity),
      "Output frame distorted motion or lost the exact gravity transform");
  const Matrix3 r2 =
      Eigen::AngleAxisd(-.015, Vector3::UnitX()).toRotationMatrix();
  const CameraPose change{r2, pivot - r2 * pivot};
  frame.Rebase(change, raw.timestamp_ns);
  raw.odom_from_body = Compose(change, raw.odom_from_body);
  raw.velocity = (r2 * raw.velocity).eval();
  const auto again = frame.Project(raw);
  Check(again.odom_from_body.rotation.isApprox(next.odom_from_body.rotation) &&
            again.odom_from_body.translation.isApprox(
                next.odom_from_body.translation) &&
            again.velocity.isApprox(next.velocity),
        "Successive refits failed to compose");
  raw.velocity.setZero();
  raw.timestamp_ns += 60000000000LL;
  const auto settled = frame.Project(raw);
  Check(settled.gravity_from_odom.rotation.isApprox(
            again.gravity_from_odom.rotation) &&
            settled.odom_from_body.translation.isApprox(
                again.odom_from_body.translation),
        "Gravity refit changed the odometry axes while stationary");
  // An origin correction must never be mistaken for physical motion.
  OdometryFrame recovery;
  const CameraPose shift{Matrix3::Identity(), Vector3(.1, 0, 0)};
  recovery.Rebase(shift, 0);
  ImuOdometrySample test{0, shift, Vector3::Zero(), 0, 1};
  const auto stopped = recovery.Project(test);
  test.timestamp_ns = 1000000000;
  Check(recovery.Project(test).odom_from_body.translation.isApprox(
            stopped.odom_from_body.translation),
        "Rebase introduced motion at rest");
  test.velocity = Vector3::UnitX();
  test.timestamp_ns += 5000000;
  test.odom_from_body.translation.x() += .005;
  const auto moving = recovery.Project(test);
  Check(std::abs(moving.odom_from_body.translation.x() - .005) < 1e-10 &&
            (moving.gravity_from_odom.Transform(
                 moving.odom_from_body.translation) -
             test.odom_from_body.translation)
                    .norm() < 1e-10,
        "Rebase changed physical travel or lost its inverse");
}
void DelayedCorrection() {
  ImuOdometry odom;
  State state;
  const auto packet = [](int k) {
    return ImuSample{k * 5000000LL, Vector3::Zero(), -VislamWindow::Gravity()};
  };
  Check(odom.Correct(packet(0), state, 1), "Initial odometry anchor");
  for (int k = 1; k <= 10; ++k)
    Check(bool(odom.Push(packet(k))), "Each sensor packet should publish once");
  state.Velocity().x() = 1;
  Check(odom.Correct(packet(6), state, 1) && !odom.Push(packet(10)),
        "Replay must not duplicate odometry");
  auto result = odom.Push(packet(11));
  Check(
      result && std::abs(result->odom_from_body.translation.x() - .025) < 1e-10,
      "Delayed correction must replay subsequent samples");
  Check(!odom.Push(packet(18)) && !odom.Push(packet(19)),
        "Block propagation across gaps");
  Check(!odom.Correct(packet(9), state, 1) &&
            !odom.Correct(packet(11), state, 2) &&
            odom.Correct(packet(19), state, 2) && odom.Push(packet(20)),
        "Late correction must not reopen the interval before a gap");
  Check(!odom.Correct(packet(21), state, 1) &&
            !odom.Correct(packet(19), state, 3),
        "Reject retired segments and overlapping restarts");
  for (int k = 21; k <= 1300; ++k)
    Check(bool(odom.Push(packet(k))), "Stale update or history eviction stopped IMU");
  Check(!odom.Correct(packet(30), state, 2) && odom.Push(packet(1301)) &&
            odom.Correct(packet(1299), state, 2),
        "Evicted correction corrupted live propagation");
  const auto fresh = odom.Push(packet(1302));
  Check(fresh && !fresh->InertialOnly() &&
            std::abs(fresh->odom_from_body.translation.x() - .015) < 1e-10,
        "Recent anchor did not recover from inertial-only mode");
  auto bad = packet(1303);
  bad.gyro[0] = std::numeric_limits<double>::quiet_NaN();
  Check(!odom.Push(bad) && !odom.Push(packet(1304)),
        "Nonfinite measurement did not invalidate propagation");
}
void ContinuousAccelBias(size_t recent = 0) {
  VislamWindow window;
  window.keyframe_capacity = 4;
  window.recent_full_states = recent;
  const ImuNoise sensor{.0002, .002, .00002, .01};
  const Vector3 gyro(.01, -.02, .04);
  window.bias_center.head<3>() = gyro;
  double early = 0;
  for (int i = 0; i <= 50; ++i) {
    auto& f = window.frames.emplace_back();
    f.id = i;
    f.stationary = true;
    f.state.BiasValues() =
        i ? window.frames[window.frames.size() - 2].state.BiasValues().eval()
          : window.bias_center;
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1e5);
    if (!i) continue;
    for (int k = 0; k <= 10; ++k) {
      int tick = 10 * (i - 1) + k;
      const double bz = .06 + .0001 * tick;
      f.from_previous.push_back({tick * 5000000LL, gyro, {0, 0, -9.81 + bz}});
    }
    Check(window.Solve(sensor, PreintegrationMethod::kTangent),
          "Continuous accel bias solve failed");
    if (i == 10) early = window.frames.back().state.BiasValues()[5];
  }
  const auto latest = window.frames.back().state.BiasValues();
  Check(window.prior && std::abs(early - .07) < .01 &&
            latest[5] > early + .025 && std::abs(latest[5] - .11) < .01 &&
            (latest.head<3>() - gyro).norm() < 1e-5,
        "Accel bias stopped following drift after marginalization");
}
void ZeroVelocityTest() {
  VislamWindow w;
  for (int i = 0; i < 6; ++i) {
    auto& f = w.frames.emplace_back();
    f.state.SetPose(Matrix3::Identity(), {.002 * i, 0, 0});
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(50);
    if (i)
      for (int k = 0; k <= 10; ++k)
        f.from_previous.push_back(
            {(10 * i + k) * 5000000, Vector3::Zero(), -w.Gravity()});
  }
  auto constrained = w;
  for (auto& f : constrained.frames) f.stationary = true;
  Check(w.Solve(noise, PreintegrationMethod::kTangent) &&
            constrained.Solve(noise, PreintegrationMethod::kTangent) &&
            w.frames.back().state.Velocity().norm() > .03 &&
            constrained.frames.back().state.Velocity().norm() < .002,
        "ZUPT must suppress apparent drift only on stationary frames");
}
}  // namespace
void TestVislamWindow();
int main(int argc, char** argv) {
  try {
    Check(argc == 2, "Expected test directory");
    CalibrationTest(argv[1], false);
    PlaybackTest(argv[1]);
    IndependentClock(argv[1]);
    CalibrationTest(argv[1], true);
    TestVislamWindow();
    ContinuousAccelBias();
    ContinuousAccelBias(2);
    ZeroVelocityTest();
    OdometryRebase();
    DelayedCorrection();
    RotatingSpecificForce();
    EmptyDeadline();
    CachedEdge();
    TangentBiasAndFisher();
    TiltObservability();
    SquareRootPrior();
    GravityWindow(PreintegrationMethod::kTangent);
    GravityWindow(PreintegrationMethod::kMidpoint);
    GravityWindow(PreintegrationMethod::kTangent, 4);
    GravityWindow(PreintegrationMethod::kMidpoint, 4);
    StationaryGravityWindow();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
