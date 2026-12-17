#include <Eigen/QR>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "tiger_vslam/imu_odometry.h"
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

void GravityWindow(PreintegrationMethod method) {
  VislamWindow window;
  window.keyframe_capacity = 8;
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
}
void ContinuousAccelBias() {
  VislamWindow window;
  window.keyframe_capacity = 4;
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
    CalibrationTest(argv[1], true);
    TestVislamWindow();
    ContinuousAccelBias();
    ZeroVelocityTest();
    DelayedCorrection();
    RotatingSpecificForce();
    TangentBiasAndFisher();
    TiltObservability();
    SquareRootPrior();
    GravityWindow(PreintegrationMethod::kTangent);
    GravityWindow(PreintegrationMethod::kMidpoint);
    StationaryGravityWindow();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
