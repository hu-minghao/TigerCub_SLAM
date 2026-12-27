#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "../src/optimization/vislam_batch.h"
#include "../src/optimization/vislam_bootstrap.h"
#include "../src/optimization/vislam_history.h"
#include "../src/optimization/vislam_ground.h"
#include "../src/optimization/vislam_loop.h"
#include "../src/optimization/vislam_motion_scale.h"
#include "../src/optimization/vislam_refit.h"
#include "../src/optimization/vislam_rig.h"
#include "../src/optimization/vislam_tracking.h"
#include "../src/optimization/vislam_vehicle.h"
#include "tiger_vslam/loop_bow.h"
#include "tiger_vslam/metric_loop.h"
#include "tiger_vslam/online_worker.h"
#include "tiger_vslam/stereo_model_context.h"

namespace {
using namespace keyframe;
using namespace keyframe::inertial;

void Require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

void VisualGapScale() {
  constexpr int64_t t0 = 1000000000, dt = 100000000;
  const Matrix3 R = Eigen::AngleAxisd(.7, Vector3::UnitZ()).toRotationMatrix();
  const Vector3 origin(31., -2., 4.);
  auto track = [&](double ratio, std::optional<double> depth, double step = 1.) {
    VehicleGapScale bridge;
    for (int i = 0; i <= 6; ++i) {
      const Vector3 p(step * i, 0., 0.);
      bridge.Observe(t0 + dt * i, Inverse({Matrix3::Identity(), p}),
                     Inverse({R, origin + R * (p * ratio)}), depth);
    }
    return bridge;
  };
  for (const double ratio : {.87, 1.1}) {
    auto scale = track(ratio, ratio + .01);
    Require(std::abs(scale.Continue(t0 + 7 * dt) - ratio) < 1.e-9 &&
                std::abs(scale.Continue(t0 + 8 * dt) - ratio) < 1.e-9,
            "lost metric scale during a continuous visual bridge");
    scale.Observe(t0 + 9 * dt, {}, {}, ratio);
    Require(scale.Continue(t0 + 10 * dt) == 1.,
            "reused motion from a different inertial segment");
  }
  for (auto invalid : {track(.85, 1.1), track(.85, .93), track(.85, {}),
                       track(.85, .85, .01), track(-.85, .85), track(1.01, 1.01)})
    Require(invalid.Continue(t0 + 7 * dt) == 1.,
            "unsupported depth or displacement changed scale");
  Require(track(.9, .9).Continue(t0 + 6 * dt) == 1. &&
              track(.9, .9).Continue(t0 + 11 * dt) == 1.,
          "non-contiguous camera timestamps transferred scale");
  auto prolonged = track(.9, .9);
  for (int i = 7; i <= 26; ++i)
    Require(std::abs(prolonged.Continue(t0 + i * dt) - .9) < 1.e-9,
            "premature expiry of a continuous bridge");
  Require(prolonged.Continue(t0 + 27 * dt) == 1. &&
              prolonged.Continue(t0 + 28 * dt) == 1.,
          "scale persisted after the two-second bridge limit");

  // A turn changes the camera rotation. Scale only the optical baseline,
  // once per increment, even when the two maps have very different origins.
  VisualFallback output;
  const CameraPose metric = Inverse({R, origin});
  const Vector3 p(15., 10., 0.);
  output.Publish(t0, Inverse({Matrix3::Identity(), p}), metric);
  for (int i = 1; i <= 3; ++i) {
    const Vector3 d(i, -.1 * i * i, 0.);
    const CameraPose visual = Inverse({R, p + d});
    const auto camera = output.Publish(t0 + i * dt, visual, {}, .9);
    Require((camera.Center() - (origin + R * (.9 * d))).norm() < 1.e-9 &&
                (camera.rotation.transpose() - R * R).norm() < 1.e-9,
            "gap correction changed rotation, origin or previous travel");
    const auto alignment = output.Origin(t0 + i * dt, visual);
    Require(alignment && (alignment->Transform(visual.Center()) - camera.Center()).norm() < 1.e-9,
            "restart origin lost corrected visual displacement");
  }
  Require((output.Publish(t0 + 4 * dt, {}, metric, .9).Center() - origin).norm() < 1.e-9,
          "a measured pose was rescaled");
}

void Excitation() {
  for (double acceleration : {0., .8, -1.2}) {
    std::vector<MotionScaleSample> motion;
    for (int i = 0; i <= 90; ++i) {
      const double t = i * .1;
      const Vector3 center(14. * t + .5 * acceleration * t * t, 0, 0);
      motion.push_back({t, center * 1.2, center + Vector3(2. * t, 0., -4.905 * t * t)});
    }
    Require(!FitMotionScale(motion, 6.), "constant acceleration released monocular scale");
  }
  // A yaw manoeuvre with small high-frequency body vibration can have
  // good raw variance on every axis without a second sustained rotation.
  StereoConfig config;
  config.vehicle_motion = config.estimate_time_offset = config.estimate_extrinsic_rotation = true;
  config.estimate_extrinsic_translation = true;
  auto excite = [&](bool rich) {
    RigSchedule schedule;
    WindowFrame f;
    f.from_previous.resize(2);
    State previous;
    RigState rig;
    Preintegration d;
    d.dt = .1;
    int mask = 0;
    for (int i = 0; i < 100; ++i) {
      const double phase = i * .33;
      Vector3 w = rich ? Vector3(.55 * std::cos(phase), .35 * std::sin(.61 * i),
                                 .6 * std::sin(phase))
                       : Vector3(.08 * std::sin(2.7 * i), .08 * std::cos(2.7 * i),
                                 .4 * std::sin(phase));
      d.rotation = Eigen::AngleAxisd(.1 * w.norm(), w.normalized());
      f.from_previous.front().timestamp = 100000000LL * i;
      f.from_previous.back().timestamp = 100000000LL * (i + 1);
      f.from_previous.front().gyro = w;
      f.from_previous.back().gyro = w + Vector3(.14 * std::cos(i), .22 * std::sin(i),
                                               .23 * std::cos(phase));
      f.state = Propagate(previous, d, VislamWindow::Gravity());
      if (schedule.Prepare(config, d, f, previous, true, rig))
        mask |= int(rig.rotation) + 2 * int(rig.translation) + 4 * int(rig.clock);
    }
    return mask;
  };
  Require(!(excite(false) & 3), "single-axis turn with vibration released vehicle extrinsics");
  Require((excite(true) & 5) == 5, "multi-axis vehicle motion never released rotation and clock");
}

void Sensor(const std::filesystem::path& root) {
  std::filesystem::create_directories(root / "imu0");
  std::ofstream(root / "imu0/sensor.yaml")
      << "T_BS: [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]\n"
      << "gyroscope_noise_density: .001\naccelerometer_noise_density: .02\n"
      << "gyroscope_random_walk: .00002\naccelerometer_random_walk: .002\n";
}

void UniformStartup(const std::filesystem::path& root) {
  Sensor(root);
  constexpr int64_t t0 = 1000000000;
  StereoConfig config;
  config.vehicle_motion = config.monocular = true;
  config.online_vislam = PreintegrationMethod::kTangent;
  config.mono_scale_window_s = 6.;
  config.estimate_time_offset = false;
  for (double a : {0., .75}) {
    // A long, straight approach followed by changing acceleration.
    // Only the second stretch contains metric excitation.
    std::ofstream csv(root / "imu0/data.csv");
    for (int i = 0; i <= 1400; ++i) {
      const double t = i * .01;
      const double accel = t < 7. ? a : 2. * std::cos(1.5 * (t - 7.));
      csv << t0 + i * 10000000LL << ",0,0,0.001," << accel << ",0,-9.81\n";
    }
    csv.close();
    ImuData imu(root);
    State state;
    state.Velocity().x() = 10.;
    state.BiasValues().z() = .001;
    std::vector<StereoFrame> frames;
    for (int i = 0; i <= 140; ++i) {
      const auto now = t0 + i * 100000000LL;
      if (i) {
        const auto d = TangentPreintegrate(imu.Between(now - 100000000, now), imu.noise(),
                                           state.BiasValues());
        state = Propagate(state, d, VislamWindow::Gravity());
      }
      auto& f = frames.emplace_back();
      f.id = i;
      f.timestamp = now;
      f.pose.translation = -state.Position() / 2.3;
    }
    MonoAlignmentGate gate;
    for (int start : {0, 5, 70, 75}) {
      const std::vector<StereoFrame> range(frames.begin() + start, frames.begin() + start + 61);
      const auto cal = Calibrate(range, imu, config, {});
      if (start < 70) {
        Require(!gate.Observe(cal) && (!cal || !cal->scale_observable),
                "unobservable startup published a metric scale");
      } else {
        Require(cal && cal->scale_observable && std::abs(cal->scale - 2.3) < .04,
                "monocular scale did not recover after changing acceleration");
        Require(std::abs(cal->bias.z() - .001) < .0001, "gyro bias not recovered");
        Require(gate.Observe(cal) == (start == 75), "missing scale confirmation");
      }
    }
  }
}

void StartupExcitation(const std::filesystem::path& root) {
  Sensor(root);
  constexpr int64_t t0 = 1000000000;
  for (bool rich : {false, true}) {
    std::ofstream csv(root / "imu0/data.csv");
    for (int i = -2; i <= 802; ++i) {
      const double t = .01 * i;
      // Distinct frequencies separate a clock derivative from a fixed
      // axis rotation. In the weak case only yaw is sustained.
      const double wx = rich ? .55 * std::sin(4. * t) : .35 * std::sin(22. * t);
      const double wy = rich ? .45 * std::cos(3. * t) : .35 * std::cos(22. * t);
      const double wz = rich ? .6 * std::sin(6.1 * t) : .4 * std::sin(3. * t);
      csv << t0 + i * 10000000LL << ',' << wx << ',' << wy << ',' << wz << ",0,0,-9.81\n";
    }
    csv.close();
    ImuData imu(root);
    StereoConfig config;
    config.vehicle_motion = config.estimate_time_offset = config.estimate_imu_extrinsics = true;
    config.online_vislam = PreintegrationMethod::kTangent;
    State state;
    state.Velocity() = Vector3(10., 0., 0.);
    std::vector<StereoFrame> frames;
    for (int i = 0; i <= 80; ++i) {
      const int64_t now = t0 + i * 100000000LL;
      if (i) {
        auto delta = TangentPreintegrate(imu.Between(now - 100000000, now), imu.noise(),
                                         Bias::Zero());
        state = Propagate(state, delta, VislamWindow::Gravity());
      }
      auto& f = frames.emplace_back();
      f.id = i;
      f.timestamp = now;
      f.pose = Inverse({state.Rotation(), state.Position()});
    }
    auto cal = Calibrate(frames, imu, config, {}, CalibrationMode::kStereo);
    Require(cal && !cal->stationary, "moving vehicle rejected at startup");
    if (rich) {
      Require(cal->rotation_observable, "sustained multi-axis startup cannot calibrate rotation");
      Require(cal->offset_observable, "sustained multi-axis startup cannot calibrate clock");
    } else
      Require(!cal->rotation_observable && !cal->translation_observable,
              "vehicle startup mistook vibration for rig excitation");
  }
}

void LoopGravity() {
  State a, b;
  const Matrix3 tilted = Eigen::AngleAxisd(1.1, Vector3::UnitX()).toRotationMatrix();
  const Matrix3 pitch = Eigen::AngleAxisd(.08, Vector3::UnitY()).toRotationMatrix();
  a.SetPose(tilted, {1., 2., 3.});
  b.SetPose(pitch * tilted, Vector3(1., 2., 3.) + tilted * Vector3::UnitX());
  StereoPoseGraphEdge edge;
  edge.measurement.translation = Vector3::UnitX();
  LoopMeasurement<true> gravity(edge);
  LoopMeasurement<false> full(edge);
  double r[6];
  gravity(a.pose.data(), b.pose.data(), r);
  Require(Eigen::Map<Eigen::Vector4d>(r).norm() < 1.e-8,
          "4DoF loop applied pitch or used world translation");
  full(a.pose.data(), b.pose.data(), r);
  Require(std::abs(r[4] * edge.rotation_sigma_rad + .08) < 1.e-8, "SE3 lost pitch");
  b.SetPose(Eigen::AngleAxisd(.11, Vector3::UnitZ()) * pitch * tilted, b.Position());
  gravity(a.pose.data(), b.pose.data(), r);
  Require(std::abs(r[3] * edge.rotation_sigma_rad + .11) < 1.e-8, "4DoF lost yaw");
  const Vector3 center(256., -540., -3.);
  CameraPose applied;
  const CameraPose target{Eigen::AngleAxisd(.21, Vector3::UnitZ()).toRotationMatrix(),
                          {2., -5., 0.}};
  AdvanceMetricCorrection(target, center, .1, applied, 0.);
  Require(applied.translation.isZero() && applied.rotation.isIdentity(),
          "a pending car loop created motion at a stop");
  AdvanceMetricCorrection(target, center, .1, applied, .7);
  const double shift = (applied.Transform(center) - center).norm();
  Require(shift > .01 && shift < .022,
          "car loop release was not limited by distance at the current body center");
  Require(Eigen::AngleAxisd(applied.rotation).angle() <= .0008,
          "a map correction overwhelmed the angular motion of the vehicle");
  const auto prior = applied.Transform(center);
  AdvanceMetricCorrection(target, center, 2., applied, 22.);
  Require((applied.Transform(center) - prior).norm() <= .051,
          "a camera timeout released the whole loop displacement");
}

void MetricScaleHistory() {
  const auto driving = HistorySchedule::ForStartup(true, Bias::Zero(), true);
  const auto other = HistorySchedule::ForStartup(true, Bias::Zero());
  Require(driving.fixed == 1 && driving.min_spacing_ns < 200000000 &&
              driving.min_spacing_ns > 105000000 && driving.capacity >= other.capacity,
          "forward vehicle history lost temporal overlap or the older baseline");
  Require(other.fixed == 3 && other.min_spacing_ns == 250000000,
          "vehicle schedule changed a generic monocular window");
  const ImuNoise imu_noise{.001, .06, .00002, .002};
  MovingBiasSeed startup{1000000000LL, Bias::Zero(), 6.};
  const auto weak = startup.Variance(startup.epoch, imu_noise);
  Require(!startup.Limits(startup.epoch, imu_noise),
          "a moving initialization cannot claim measured stationary bias bounds");
  auto stopped = startup;
  stopped.stationary_gyro_variance = 1.e-8;
  const auto early_limit = stopped.Limits(stopped.epoch, imu_noise);
  const auto late_limit = stopped.Limits(stopped.epoch + 30000000000LL, imu_noise);
  Require(early_limit && late_limit && early_limit->gyro > 0 &&
              late_limit->gyro > early_limit->gyro && late_limit->accel > early_limit->accel,
          "stationary bias limits must grow with the random walk");
  startup.UseObservedAcceleration(imu_noise);
  const auto excited = startup.Variance(startup.epoch, imu_noise);
  const auto after_gap = startup.Variance(startup.epoch + 80000000000LL, imu_noise);
  Require(weak.first == excited.first && excited.second < weak.second &&
              excited.second >= .06 * .06 / 6. &&
              std::abs(after_gap.second - excited.second - 80 * .002 * .002) < 1.e-10,
          "observed startup acceleration or subsequent bias diffusion lost");
  MotionScaleGate gate;
  Require(!MotionScaleGate::RoadFallback(.88, 1.13) &&
              !MotionScaleGate::RoadFallback(1.1, 1.11) &&
              !MotionScaleGate::RoadFallback({}, 1.01) &&
              MotionScaleGate::RoadFallback({}, 1.2) == 1.08 &&
              MotionScaleGate::RoadFallback({}, .8) == .92,
          "height bypassed motion confirmation or applied an unbounded step");
  for (int i = 1; i <= 4; ++i)
    Require(!gate.Confirm(i * 500000000LL, 1.15, 1., 6., .99),
            "conflicting height and motion triggered a map rescale");
  Require(!gate.Confirm(2500000000LL, 1.08, 1., 6., 1.06) &&
              gate.Confirm(3000000000LL, 1.08, 1., 6., 1.06),
          "consistent evidence did not re-enable the motion scale check");
  gate = {};
  // Map refits move the active centres about their oldest camera. Each
  // archived baseline needs exactly the factors it missed, in order.
  gate.Rebase(30, .94);
  gate.Rebase(44, .97);
  for (int end = 10; end <= 65; ++end) {
    double baseline = 1.25;
    if (end > 30) baseline *= .94;
    if (end > 44) baseline *= .97;
    Require(std::abs(gate.BaselineScale(end) * baseline - 1.25 * .94 * .97) < 1e-9,
            "a retired baseline changed the estimated acceleration");
  }
  gate = {};
  Require(gate.BaselineScale(15) == 1., "scale corrections crossed an IMU gap");

  // The innovation limit controls the gauge, not real forward motion.
  State car;
  car.SetPose(Matrix3::Identity(), Vector3(301, 0, 0));
  car.Velocity() = Vector3(13., 0., 0.);
  const auto step = CorrectOdometryPosition(Vector3(300, 0, 0), .1, car, true);
  Require(step >= .04 && step <= .12 &&
              std::abs(car.Position().x() - 300. - step) < 1.e-9,
          "vehicle correction limited to indoor speed or instant teleport");
  // The IMU has already measured a fast turn. Only the additional
  // gravity adjustment of the asynchronous graph may be spread over time.
  const Matrix3 turn = Eigen::AngleAxisd(.4, Vector3::UnitZ()).toRotationMatrix();
  const Matrix3 graph = Eigen::AngleAxisd(.02, Vector3::UnitX()) * turn;
  car.SetPose(graph, Vector3(6., 2., 1.));
  const Vector3 forward(13., 0., 0.);
  car.Velocity() = graph * forward;
  auto noisy = car;
  const double angle = CorrectVehicleAttitude(turn, .1, excited, imu_noise.gyro, car);
  Require(angle > 0. && angle < .002 &&
              std::abs(Eigen::AngleAxisd(car.Rotation() * turn.transpose()).angle() -
                       angle) < 1.e-9 &&
              car.Position() == noisy.Position() &&
              (car.Rotation().transpose() * car.Velocity() - forward).norm() < 1.e-9,
          "attitude update delayed the physical turn or changed body velocity");
  Require(CorrectVehicleAttitude(turn, .1, excited, .02, noisy) > 5. * angle,
          "noisy gyro kept the same trust as a stable measurement");
  for (int i = 0; i < 300; ++i) {
    const Matrix3 prediction = car.Rotation();
    car.SetPose(graph, car.Position());
    CorrectVehicleAttitude(prediction, .1, excited, imu_noise.gyro, car);
  }
  Require(Eigen::AngleAxisd(graph * car.Rotation().transpose()).angle() < .0002,
          "repeated visual-inertial observations could not correct a gyro error");
}

void RoadSupport() {
  const Matrix3 mounting = Eigen::AngleAxisd(.45, Vector3::UnitX()).toRotationMatrix();
  const Matrix3 grade = Eigen::AngleAxisd(.09, Vector3::UnitY()).toRotationMatrix();
  State s;
  s.SetPose(grade * mounting, Vector3::Zero());
  s.Velocity() = grade * Vector3(7., 0., 0.);
  std::vector<Landmark> xyz;
  for (int y = -2; y <= 2; ++y)
    for (int x = 6; x <= 12; ++x)
      xyz.emplace_back().position = Vector3(x, y * .6, 1.8 + .01 * std::sin(x + y));
  for (int k = 0; k < 8; ++k)
    xyz.emplace_back().position = Vector3(7 + k, 1., 1.1);
  const auto h = MeasureRoad(s, mounting.transpose(), xyz);
  Require(h && std::abs(h->height - 1.8) < .02 && h->support.size() == 35,
          "slope, camera mounting or a foreground object changed road height");
  const Vector3 lever(.8, -.3, .05), origin(3., -4., 5.);
  s.SetPose(s.Rotation(), origin);
  GroundDistance factor{h->down, lever, .08};
  const Vector3 point = origin + s.Rotation() * (lever + mounting.transpose() * Vector3(7., 1., 1.8));
  double height = 1.8, residual;
  factor(s.pose.data(), point.data(), &height, &residual);
  Require(std::abs(residual) < 1.e-8, "road factor scaled or ignored camera lever");
  height -= .08;
  factor(s.pose.data(), point.data(), &height, &residual);
  Require(std::abs(residual - 1.) < 1.e-8, "wrong road weight");
  RoadCalibration learned;
  for (int i = 0; i < 30; ++i) learned.Retire(i * 1000000LL, 1.8);
  Require(!learned.Height(), "one short patch became a persistent calibration");
  for (int i = 1; i <= 32; ++i)
    learned.Retire(i * 500000000LL, i % 4 == 0 ? .9 : 1.8 + .02 * std::sin(i));
  Require(learned.Height() && std::abs(*learned.Height() - 1.8) < .03,
          "robust height estimate followed foreground depth");
  RoadCalibration noisy;
  for (int i = 0; i < 24; ++i) noisy.Retire(i * 500000000LL, 1.8 + .12 * std::sin(i));
  double steady_sigma = 0., noisy_sigma = 0.;
  Require(learned.Height(&steady_sigma) && noisy.Height(&noisy_sigma) &&
              steady_sigma >= .01 && noisy_sigma > steady_sigma * 1.5,
          "calibration confidence ignored scatter or lost its uncertainty floor");
  RoadCalibration overlapping;
  for (int i = 0; i < 24; ++i)
    overlapping.Retire(i * 500000000LL, 1.8 + .002 * std::sin(i));
  Require(overlapping.Height() && !overlapping.Height(nullptr, 6.),
          "overlapping motion estimates counted as independent height calibrations");
  for (int i = 24; i < 160; ++i) {
    overlapping.Retire(i * 500000000LL, 1.8 + .002 * std::sin(i));
    noisy.Retire(i * 500000000LL, 1.8 + .12 * std::sin(i));
  }
  Require(overlapping.Height(nullptr, 6.) && !noisy.Height(nullptr, 6.),
          "high-uncertainty motion calibration displaced the stable reference");
  RoadScaleCheck check;
  constexpr int64_t start = 18000000000LL, dt = 310000000;
  for (int i = 0; i < 3; ++i) check.Observe(start + i * dt, 2.04);
  Require(!check.Ratio(start + 3 * dt, learned.Height()), "isolated patch set scale");
  check.Observe(start + 3 * dt, 2.03);
  check.Observe(start + 4 * dt, 1.23);
  Require(!check.Ratio(start + 5 * dt, {}), "a road alone initialized metric scale");
  const auto ratio = check.Ratio(start + 5 * dt, learned.Height());
  Require(ratio && std::abs(*ratio - 1.8 / 2.04) < .02,
          "lost repeated road evidence of a weak-motion scale error");
  Require(!check.Ratio(start + 8 * dt, learned.Height()), "stale ground observations");
  check.Clear();
  Require(!check.Ratio(start + 5 * dt, learned.Height()),
          "scale proposal crossed an IMU cut or a map rescale");
  for (int i = 0; i < 6; ++i) check.Observe(start + i * dt, i % 2 ? 2.1 : 1.7);
  Require(!check.Ratio(start + 6 * dt, learned.Height()),
          "inconsistent ground patches supported a scale correction");
  check.Clear();
  for (int i = 0; i < 6; ++i) check.Observe(start + i * dt, i % 2 ? 2.19 : 2.01);
  Require(!check.Ratio(start + 6 * dt, learned.Height()) &&
              !check.Ratio(start + 6 * dt, learned.Height(), 1.14),
          "noisy patches could override the history scale");
  const auto agreed = check.Ratio(start + 6 * dt, learned.Height(), .855);
  Require(agreed && std::abs(*agreed - .855) < .02 &&
              !check.Ratio(start + 6 * dt, {}, .855) &&
              !check.Ratio(start + 9 * dt, learned.Height(), .855),
          "a large history scale error needed recent, calibrated road support");
  check.Clear();
  // A supported motion fit covers several recent camera baselines. The
  // heights must first be brought into the very same local map scale.
  for (int i = 0; i < 9; ++i) check.Observe(start + i * dt, 2.4);
  check.Rebase(.75);
  Require(!check.Ratio(start + 9 * dt, learned.Height()),
          "a local rescale allowed the same short road vote twice");
  for (int i = 9; i < 17; ++i) check.Observe(start + i * dt, i == 12 ? 2.7 : 1.8);
  const auto physical = check.MotionHeight(start, start + 17 * dt, .9);
  Require(physical && std::abs(*physical - 1.62) < 1.e-8 &&
              !check.MotionHeight(start, start + 17 * dt, 1.9) &&
              !check.MotionHeight(start + 13 * dt, start + 17 * dt, .9),
          "road calibration mixed scales or used unsupported patches");
  check.Clear();
  Require(!check.MotionHeight(start, start + 17 * dt, .9),
          "motion calibration crossed an IMU gap");
  auto wall = xyz;
  for (auto& p : wall) p.position.x() = 8.;
  Require(!MeasureRoad(s, mounting.transpose(), wall), "flat wall mistaken for road");
  s.Velocity().setZero();
  Require(!MeasureRoad(s, mounting.transpose(), xyz), "vehicle at rest supplied a new baseline");
}

void CheckGroundStopAnchor() {
  GroundStopAnchor stop;
  StereoFrame frame;
  frame.timestamp = 2000000000;
  frame.ground_velocity = GroundVelocity{{.006, .002}, .03};
  State state;
  const Vector3 start(2., -4., 1.);
  state.SetPose(Matrix3::Identity(), start);
  state.Velocity() = Vector3(.02, 0., .001);
  Require(stop.Update(frame, true, state) && state.Velocity().isZero() &&
          state.Position().isApprox(start), "a measured stop changed the entry position");
  const Matrix3 r = Eigen::AngleAxisd(.02, Vector3::UnitY()).toRotationMatrix();
  Vector3 next(2.1, -4., 1.);
  state.SetPose(r, next);
  state.BiasValues()[2] = .001;
  frame.timestamp += 66666667;
  Require(stop.Update(frame, true, state) && state.Position().isApprox(start) &&
          state.Rotation().isApprox(r) && state.BiasValues()[2] == .001,
          "a conditional pose moved a parked IMU or hid a calibration update");
  auto released = [&](bool stationary) {
    frame.timestamp += 66666667;
    next.x() += .1;
    state.SetPose(r, next);
    state.Velocity() = Vector3::UnitX();
    Require(!stop.Update(frame, stationary, state) && state.Position().isApprox(next) &&
            state.Velocity().isApprox(Vector3::UnitX()), "held the IMU without a measured stop");
    frame.timestamp += 66666667;
    frame.status = "tracking";
    frame.ground_velocity = GroundVelocity{{0., 0.}, .02};
    Require(stop.Update(frame, true, state) && state.Position().isApprox(next),
            "reused the position of a previous stop");
  };
  released(false);
  frame.ground_velocity.reset();
  released(true);
  frame.ground_velocity->metres_per_second.x() = .04;
  released(true);
  frame.ground_velocity->sigma = .10;
  released(true);
  frame.status = "lost";
  released(true);
  frame.timestamp += 300000000;
  state.SetPose(r, start);
  Require(stop.Update(frame, true, state) && state.Position().isApprox(start),
          "a break in the camera stream linked two stops");
}

void CheckVehicleVelocity() {
  StereoConfig policy;
  policy.online_vislam = PreintegrationMethod::kTangent;
  policy.inertial_adjustment = true;
  policy.vi_final_mode = ViFinalMode::kAuto;
  Require(!policy.ShouldRunViFinal(false, false) && policy.ShouldRunViFinal(true, false) &&
              policy.ShouldRunViFinal(false, true),
          "automatic VI finalization needs a verified loop or a usable calibration");
  policy.vi_final_mode = ViFinalMode::kOnLoop;
  Require(!policy.ShouldRunViFinal(false, true) && policy.ShouldRunViFinal(true, false),
          "on-loop mode accepted a calibration without any loop");
  policy.vi_final_mode = ViFinalMode::kAlways;
  Require(policy.ShouldRunViFinal(false, false), "forced VI optimization was skipped");
  policy.inertial_adjustment = false;
  Require(!policy.ShouldRunViFinal(true, true), "online-only mode started terminal optimization");
  // The IMU is mounted off the axle and its Y axis points forward.
  // Do not constrain the speed or assume a level road.
  const Vector3 forward = Vector3::UnitY(), lever(.4, 1.2, -.1), omega(.01, 0., .35);
  const Vector3 bias(.001, -.002, .003);
  VehicleVelocityCost cost(forward, lever, omega + bias, .12);
  const Matrix3 r = (Eigen::AngleAxisd(.55, Vector3::UnitZ()) *
                     Eigen::AngleAxisd(.22, Vector3::UnitX())).toRotationMatrix();
  State state;
  state.SetPose(r, Vector3(81, -13, 3));
  state.BiasValues().head<3>() = bias;
  for (double speed : {-3., 0., 12., 25.}) {
    state.Velocity() = r * (speed * forward - omega.cross(lever));
    Eigen::Vector2d residual;
    cost(state.pose.data(), state.pose.data() + 6, residual.data());
    Require(residual.norm() < 1e-8, "axle factor altered forward velocity");
    state.Velocity() += r * Vector3(.12, 0., 0.);
    cost(state.pose.data(), state.pose.data() + 6, residual.data());
    Require(std::abs(residual.norm() - 1.) < 1e-8, "lateral velocity went unobserved");
  }
  const GroundVelocity measured{{2., -.3}, .08};
  GroundVelocityCost ground{measured};
  state.Velocity() = r * Vector3(2., -.3, .17);
  Eigen::Vector2d error;
  ground(state.pose.data(), state.pose.data() + 6, error.data());
  Require(error.norm() < 1.e-8, "ground velocity constrained heave or used world coordinates");
  state.Velocity() += r * Vector3(.08, -.16, 0.);
  ground(state.pose.data(), state.pose.data() + 6, error.data());
  Require((error - Eigen::Vector2d(1., -2.)).norm() < 1.e-8, "wrong ground velocity whitening");
  // Sparse graph nodes straddle a turn. The interval must include both
  // intervening optical steps, in the axes of the first retained node.
  const Matrix3 turn = Eigen::AngleAxisd(.3, Vector3::UnitZ()).toRotationMatrix();
  GroundPath path;
  path.Add(0, 100000000, turn, {2., 0., 0.}, .08);
  const auto first = path;
  path.Add(100000000, 200000000, turn, {2., 0., 0.}, .08);
  path.Add(200000000, 300000000, turn, {1., 0., 0.}, .08);
  const auto step = path.Since(first);
  Require(step && step->sigma > .008, "ground interval lost uncertainty");
  State next;
  next.SetPose(r * turn * turn, state.Position() +
      r * (Vector3(.2, 0., .2) + turn * Vector3(.1, 0., 0.)));
  GroundDisplacementCost{*step}(state.pose.data(), next.pose.data(), error.data());
  Require(error.norm() < 1.e-8, "ground interval lost a turn or constrained heave");
  next.SetPose(r, next.Position() + r * Vector3(step->sigma, 0., 0.));
  GroundDisplacementCost{*step}(state.pose.data(), next.pose.data(), error.data());
  Require((error - Eigen::Vector2d(1., 0.)).norm() < 1.e-8, "wrong distance whitening");
  path.Add(400000000, 500000000, turn, {1., 0., 0.}, .08);
  Require(!path.Since(first), "optical interval bridged a missing exposure");
  const auto origin = path;
  // At 1.5 m the unit-height flow of 2/s includes a 0.4 m/s
  // lever-arm contribution. Recalibrating height must leave that term metric.
  path.Add(500000000, 600000000, turn, {2.6, 0., 0.}, .08, {2., 0., 0.}, 1.5);
  const auto nominal = path.Since(origin);
  const auto adjusted = path.Since(origin, 1.8);
  Require(nominal && adjusted &&
              (nominal->metres - Eigen::Vector2d(.26, 0.)).norm() < 1.e-9 &&
              (adjusted->metres - Eigen::Vector2d(.32, 0.)).norm() < 1.e-9,
          "calibrated flow rescaled metric lever arm or changed the nominal path");
  path.Add(600000000, 1600000000, turn, {1., 0., 0.}, .08);
  Require(!path.Since(origin), "ground interval exceeded the one second integration bound");
  // Keep the same measurement alive while its velocity is live. A dropped
  // keyframe's incoming edge can already be in the marginal prior.
  VislamWindow window;
  window.keyframe_capacity = 3;
  window.vehicle_velocity = VehicleVelocity{Vector3::UnitX(), Vector3::Zero(), .12};
  const ImuNoise noise{.002, .03, .00002, .003};
  for (int i = 0; i < 12; ++i) {
    auto& f = window.frames.emplace_back();
    f.id = i;
    f.state.SetPose(Matrix3::Identity(), {.8 * i, 0., 0.});
    f.state.Velocity().x() = 8.;
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1.e4);
    if (i)
      for (int k = 0; k <= 10; ++k)
        f.from_previous.push_back({(10 * i + k) * 10000000LL, Vector3::Zero(), -window.Gravity()});
    if (!i) continue;
    Require(window.Solve(noise, PreintegrationMethod::kTangent), "vehicle window failed");
    Require(window.stats.vehicle_factors > 0 &&
                std::abs(window.frames.back().state.Velocity().x() - 8.) < 1.e-5,
            "vehicle velocity factor missing or changed uniform longitudinal motion");
  }
  Require(window.prior.has_value(), "vehicle constraints prevented marginalization");
  VislamWindow stopped;
  stopped.vehicle_velocity = window.vehicle_velocity;
  for (int i = 0; i < 3; ++i) {
    auto& f = stopped.frames.emplace_back();
    f.id = i;
    f.stationary = true;
    f.ground_velocity = measured;
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1.e4);
    if (i)
      for (int k = 0; k <= 10; ++k)
        f.from_previous.push_back({(10 * i + k) * 10000000LL, Vector3::Zero(), -window.Gravity()});
  }
  Require(stopped.Solve(noise, PreintegrationMethod::kTangent), "stopped vehicle solve failed");
  Require(stopped.stats.vehicle_factors == 0,
          "a zero-velocity update must replace both ground and nonholonomic constraints");
}

void CrossSegmentLoop(const std::filesystem::path& root, const std::filesystem::path& vocab,
                      bool same_map) {
  if (!LoopVocabulary::Available()) return;
  std::filesystem::create_directories(root);
  StereoRigCalibration rig;
  rig.monocular = true;
  rig.left = rig.right = {CameraProjection::kPinhole, 640, 480, {400, 400, 320, 240}, {}};
  std::vector<int64_t> times{1, 400000001, 800000001, 13000000001, 13400000001,
                             13800000001, 14200000001};
  std::vector<cv::Mat> images(4);
  cv::RNG random(72);
  for (auto& image : images) {
    image.create(480, 640, CV_8U);
    random.fill(image, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(image, image, {3, 3}, .6);
  }
  std::array<std::promise<void>, 2> read;
  std::array<bool, 2> seen{};
  StereoSequence reader(rig, times, [&](int id) {
    if (id == 2 || id == 6) {
      const int index = id == 2 ? 0 : 1;
      if (!seen[index]) read[index].set_value();
      seen[index] = true;
    }
    return StereoImages{images[id < 3 ? id : id - 3], {}};
  });
  StereoConfig config;
  config.monocular = config.vehicle_motion = true;
  config.online_vislam = PreintegrationMethod::kTangent;
  config.loop_vocabulary = vocab;
  config.loop_features = 500;
  MetricLoopSession session(reader, config, root);
  std::vector<Vector3> xyz;
  StereoFrame frame;
  frame.keyframe = true;
  for (int y = 60; y < 440; y += 40)
    for (int x = 60; x < 600; x += 40) {
      auto& o = frame.observations.emplace_back();
      o.point = int(xyz.size());
      o.pixel = cv::Point2f(x, y);
      xyz.push_back(Vector3((x - 320.) / 400., (y - 240.) / 400., 1.) *
                    (8. + (xyz.size() % 9)));
    }
  for (int i = 0; i < 7; ++i) {
    if (i == 3) session.Reset(true, same_map);
    frame.id = i;
    frame.timestamp = times[i];
    CameraPose pose;
    pose.translation.x() = (i < 3 ? i : i - 3) * 1.5 + (i >= 3 ? 4. : 0.);
    session.Observe(frame, pose, {}, [&](int point) {
      return MetricLoopPoints{xyz.at(point), std::nullopt};
    }, nullptr, i < 2);
    if (i == 2 || i == 6)
      Require(read[i == 2 ? 0 : 1].get_future().wait_for(std::chrono::seconds(10)) ==
                  std::future_status::ready, "loop worker did not reach sentinel frame");
  }
  session.Stop();
  if (!same_map) {
    Require(session.Statistics().accepted == 0 && session.VerifiedLoops().empty(),
            "a new visual map inherited the old loop database");
    return;
  }
  Require(session.Statistics().processed == 7 && session.Statistics().published <= 1,
          "bootstrap poses skipped or emitted as live corrections");
  Require(session.Statistics().accepted >= 1, "no 4DoF revisit across a recovered IMU cut");
  const auto& accepted = session.VerifiedLoops();
  Require(accepted.size() == 2 * session.Statistics().accepted,
          "missing visit or odometry edges leaked into final BA");
  for (const auto& edge : accepted) {
    Require(edge.loop && edge.from >= 0 && edge.from < 3 && edge.to == edge.from + 3,
            "cross-segment frame IDs lost");
    Require(edge.measurement.translation.norm() < .03,
            "copied an optimized pose instead of the visual relative measurement");
  }
}

void FinishQueue() {
  std::vector<int> done;
  OnlineWorker<int, int> worker(4, [&](int i, uint64_t) {
    done.push_back(i);
    return std::optional<int>(i);
  });
  for (int i = 0; i < 4; ++i) worker.Submit(i);
  worker.Finish();
  Require(done == std::vector<int>({0, 1, 2, 3}), "terminal solve missed a queued loop");
}

// A bad tilt learned in a straight must be releasable on the next turn.
// Keep yaw and origin fixed even with an already shifted history.
void RecoverTilt(const std::filesystem::path& root, double yaw_rate) {
  Sensor(root);
  constexpr int64_t t0 = 1000000000;
  std::ofstream csv(root / "imu0/data.csv");
  for (int i = 0; i <= 300; ++i)
    csv << t0 + i * 10000000LL << ",0,0," << yaw_rate << ",0,0,-9.81\n";
  csv.close();
  ImuData imu(root);
  StereoRigCalibration rig;
  rig.monocular = true;
  rig.left = rig.right = {CameraProjection::kPinhole, 640, 480, {400, 400, 320, 240}, {}};
  std::vector<int64_t> times;
  const Matrix3 tilt = Eigen::AngleAxisd(.014, Vector3::UnitX()).toRotationMatrix();
  std::vector<Landmark> points;
  for (int y = -3; y <= 3; ++y)
    for (int x = -1; x < 7; ++x)
      points.emplace_back().position = tilt * Vector3(x, y, 12. + (x + y + 4) % 4);
  std::vector<StereoFrame> frames(16);
  Solution seed;
  seed.gravity = VislamWindow::Gravity();
  std::vector<HistoryEdge> storage(frames.size());
  std::vector<HistoryEdge*> edges;
  for (size_t i = 0; i < frames.size(); ++i) {
    auto& s = seed.states.emplace_back();
    s.SetPose(tilt * Eigen::AngleAxisd(.2 * yaw_rate * i, Vector3::UnitZ()),
              tilt * Vector3(.4 * i, 0., 0.));
    s.Velocity().x() = 2.;
    auto& f = frames[i];
    f.pose = Inverse({s.Rotation(), s.Position()});
    f.id = int(i);
    f.timestamp = t0 + i * 200000000LL;
    times.push_back(f.timestamp);
    for (size_t j = 0; j < points.size(); ++j) {
      const auto p = f.pose.Transform(points[j].position);
      f.observations.push_back({int(j), {float(320. + 400. * p.x() / p.z()),
                                         float(240. + 400. * p.y() / p.z())}});
    }
    edges.push_back(&storage[i]);
  }
  StereoSequence reader(rig, times, [](int) { return StereoImages{}; });
  StereoConfig config;
  config.monocular = config.vehicle_motion = true;
  config.online_vislam = PreintegrationMethod::kTangent;
  HistoryFitOptions options;
  options.first = true;
  options.fixed = 1;
  options.moving_bias = MovingBiasSeed{t0, Bias::Zero(), 2.};
  options.moving_bias->UseObservedAcceleration(imu.noise());
  std::ostringstream trace;
  const auto fit = FitHistory(reader, config, imu, {}, {}, frames, points, seed, edges,
                              options, {}, trace);
  const auto& anchor = seed.states.front();
  Require(fit.usable && anchor.Position().norm() < 1.e-8 &&
              Eigen::AngleAxisd(anchor.Rotation()).angle() < (yaw_rate ? .001 : .004) &&
              anchor.BiasValues().tail<3>().norm() < .04,
          "an old history tilt was mistaken for a measured accelerometer bias");
}

// Constant speed gives the IMU no independent information on the initial
// speed. Once height has been learned on a different baseline, road pixels
// must still constrain this gauge with an offset camera.
void StraightRoad(const StereoSequence& reader, const ImuData& imu,
                  const std::vector<int64_t>& times, int64_t offset) {
  constexpr double height = 1.85, speed = 5., error = 1.12;
  Calibration cal;
  cal.offset_ns = offset;
  auto& bc = cal.body_from_camera;
  bc.rotation << 0., 0., 1., 1., 0., 0., 0., 1., 0.;
  bc.translation = Vector3(.7, -.1, .3);
  std::vector<Landmark> points;
  for (int y = -2; y <= 2; ++y)
    for (int x = 10; x < 20; ++x)
      points.emplace_back().position = bc.translation + error * Vector3(x, y, height);
  std::vector<StereoFrame> frames(9);
  std::vector<HistoryEdge> storage(frames.size());
  std::vector<HistoryEdge*> edges;
  Solution seed;
  seed.gravity = VislamWindow::Gravity();
  for (size_t i = 0; i < frames.size(); ++i) {
    auto& s = seed.states.emplace_back();
    s.SetPose(Matrix3::Identity(), Vector3(.1 * i * speed * error, 0., 0.));
    s.Velocity().x() = speed * error;
    auto& f = frames[i];
    f.pose = Inverse(Compose({s.Rotation(), s.Position()}, bc));
    f.id = int(i);
    f.timestamp = times[i];
    for (size_t j = 0; j < points.size(); ++j) {
      const auto p = f.pose.Transform(points[j].position);
      f.observations.push_back({int(j), {float(320. + 400. * p.x() / p.z()),
                                         float(240. + 400. * p.y() / p.z())}});
    }
    edges.push_back(&storage[i]);
  }
  StereoConfig config;
  config.monocular = config.vehicle_motion = config.vehicle_ground = true;
  config.online_vislam = PreintegrationMethod::kTangent;
  HistoryFitOptions options;
  options.first = true;
  options.fixed = 1;
  options.road_height = height;
  std::ostringstream trace;
  for (size_t fixed : {0u, 1u}) {
    auto copy = frames;
    auto geometry = points;
    auto motion = seed;
    auto no_road = config;
    no_road.vehicle_ground = false;
    auto boundary = options;
    boundary.fixed = fixed;
    boundary.road_height.reset();
    boundary.entry_speed = speed;
    const auto result = FitHistory(reader, no_road, imu, cal, {}, copy, geometry,
                                   motion, edges, boundary, {}, trace);
    Require(result.usable && !result.road_points &&
                std::abs(motion.states.back().Velocity().norm() - speed) < .12,
            "uniform history discarded the speed from the retired inertial chain");
  }
  const auto fit = FitHistory(reader, config, imu, cal, {}, frames, points, seed,
                              edges, options, {}, trace);
  Require(fit.usable && fit.road_points == points.size(),
          "a road landmark was omitted or counted in several frames");
  Require(std::abs(fit.road_height - height) < .02 &&
              std::abs(seed.states.back().Velocity().x() - speed) < .12,
          "joint VI history did not recover speed from the calibrated road");
}

// A camera observes the same static landmarks at 10 Hz throughout. Speed
// changes inside the outage. Neither velocity nor a synthetic delta may
// couple the two runs. The last gap falls strictly between two exposures.
void SegmentedBundle(const std::filesystem::path& root, bool mono) {
  Sensor(root);
  constexpr int64_t t0 = 1000000000, offset = 55000000;
  std::ofstream csv(root / "imu0/data.csv");
  for (int i = 0; i <= 300; ++i) {
    if ((i > 80 && i < 160) || (i > 222 && i < 228)) continue;
    csv << t0 + offset + i * 10000000LL << ",0,0,0,0,0,-9.81\n";
  }
  csv.close();
  StereoRigCalibration rig;
  rig.monocular = mono;
  rig.left = rig.right = {CameraProjection::kPinhole, 640, 480, {400, 400, 320, 240}, {}};
  rig.body_from_right(0, 3) = .25;
  std::vector<int64_t> times;
  for (int i = 0; i <= 30; ++i) times.push_back(t0 + i * 100000000LL);
  StereoSequence reader(rig, times, [&](int) {
    cv::Mat image(480, 640, CV_8U, cv::Scalar(128));
    return StereoImages{image, mono ? cv::Mat{} : image};
  });
  std::vector<Landmark> points;
  for (int y = -2; y <= 2; ++y)
    for (int x = -2; x <= 5; ++x)
      points.emplace_back().position = Vector3(x, y, 10. + (x + y + 4) % 2);
  const auto position = [](int i) { return .05 * i + .1 * std::max(0, i - 12); };
  std::vector<StereoFrame> frames;
  for (int i = 0; i <= 30; ++i) {
    auto& f = frames.emplace_back();
    f.id = i;
    f.timestamp = times[i];
    f.keyframe = (i % 4 == 0);
    f.pose.translation.x() = -position(i);
    for (size_t j = 0; j < points.size(); ++j) {
      const auto p = f.pose.Transform(points[j].position);
      auto& o = f.observations.emplace_back();
      o.point = static_cast<int>(j);
      o.pixel = cv::Point2f(320 + 400 * p.x() / p.z(), 240 + 400 * p.y() / p.z());
      if (!mono) o.right = o.pixel.x - 100 / p.z();
    }
  }
  StereoConfig config;
  config.monocular = mono;
  config.vehicle_motion = true;
  config.loop_model = LoopModel::kGravity4DoF;
  config.online_vislam = PreintegrationMethod::kTangent;
  config.global_iterations = 4;
  config.inertial_rounds = 1;
  Calibration cal;
  cal.offset_ns = offset;
  if (mono) {
    // In a straight line the latest warm start can carry a spurious
    // horizontal accelerometer bias. Replaying the same pixels must not
    // convert this guess into the independent bias prior.
    std::vector<StereoFrame> views(frames.begin(), frames.begin() + 9);
    Solution seed;
    seed.gravity = VislamWindow::Gravity();
    std::vector<HistoryEdge> storage(views.size());
    std::vector<HistoryEdge*> edges;
    for (size_t i = 0; i < views.size(); ++i) {
      auto& s = seed.states.emplace_back();
      s.SetPose(Matrix3::Identity(), views[i].pose.Center());
      s.Velocity().x() = .5;
      s.BiasValues()[3] = -.2;
      edges.push_back(&storage[i]);
    }
    auto local = points;
    ImuData imu(root);
    {
      VislamWindow restart;
      restart.fixed_capacity = 4;
      restart.frames.emplace_back().id = 16;
      SeedVisualGap(restart, frames, imu, offset);
      Require(restart.boundary.size() == 1 && restart.boundary.front().id == 12 &&
              restart.boundary.front().measurements.size() == points.size() &&
              restart.frames.size() == 1 && !restart.prior,
              "missing or duplicate visual hosts at the first covered edge");
      restart.boundary.clear();
      restart.frames.front().id = 17;
      SeedVisualGap(restart, frames, imu, offset);
      Require(restart.boundary.empty(), "continuous interval consumed old pixels twice");
      restart.frames.front().id = 16;
      frames[14].status = "relocalized";
      SeedVisualGap(restart, frames, imu, offset);
      Require(restart.boundary.empty(), "new visual map inherited hosts from before recovery");
      frames[14].status.clear();
      frames[12].local_ba_retired = true;
      SeedVisualGap(restart, frames, imu, offset);
      Require(restart.boundary.empty(), "retired landmark observations returned to VI");
      frames[12].local_ba_retired = false;
      restart.prior.emplace();
      SeedVisualGap(restart, frames, imu, offset);
      Require(restart.boundary.empty(), "gap pixels added alongside a live marginal prior");
    }
    {
      // The older graph begins exactly at the end of a packet gap.
      // A new camera clock can be valid for the short live interval
      // yet leave an older, still active history knot inside that gap.
      MetricHistory graph(reader, imu, config, {});
      graph.Observe(frames[16], State{}, cal,
                    [&](int id) { return points.at(id); }, false, true, {}, nullptr);
      Require(imu.CoversInterval(times[17] + offset - 1, times[18] + offset - 1) &&
                  graph.CoversClock(times[18], offset) &&
                  !graph.CoversClock(times[18], offset - 1) &&
                  !graph.CoversClock(times[24], offset),
              "a calibration step put an active history edge across a packet gap");
      graph.Reset();
      Require(graph.CoversClock(times[18], offset - 1),
              "a discarded inertial segment prevented calibration");
    }
    StraightRoad(reader, imu, times, offset);
    HistoryFitOptions options;
    options.first = true;
    options.moving_bias = MovingBiasSeed{t0, Bias::Zero(), 1.};
    std::ostringstream trace;
    const auto fit = FitHistory(reader, config, imu, cal, {}, views, local, seed,
                                edges, options, {}, trace);
    Require(fit.usable && seed.states.back().BiasValues().tail<3>().norm() < .005,
            "history reused its warm-start bias as calibration");
    const auto early = options.moving_bias->Variance(t0, imu.noise());
    const auto late = options.moving_bias->Variance(t0 + 30000000000LL, imu.noise());
    Require(late.first > early.first && late.second > early.second,
            "moving vehicle bias covariance did not diffuse with time");
  }
  // The closure uses two exposures that normal thinning would skip.
  // Two disjoint sets of pixels straddle the gap. Only the geometric
  // closure can place the second set in its correct translation gauge.
  if (!mono) {
    const size_t count = points.size();
    const Vector3 offset(.45, -.25, .09);
    for (size_t j = 0; j < count; ++j) {
      auto point = points[j];
      point.position += offset;
      points.push_back(point);
    }
    for (size_t i = 13; i < frames.size(); ++i) {
      frames[i].pose.translation -= offset;
      for (auto& o : frames[i].observations) o.point += int(count);
    }
  }
  CameraPose closure;
  closure.translation.x() = position(19) - position(1);
  std::vector<StereoPoseGraphEdge> loops;
  if (!mono) loops.push_back({1, 19, closure, .06, .003, true});
  if (mono) {
    config.loop_model = LoopModel::kOff;
    config.vi_revisits = false;
  }
  auto solution = SolveMultiviewBatch(reader, root, root, frames, points, config, {}, {}, cal,
                                     loops);
  if (mono) {
    std::ifstream log(root / "multiview.csv");
    std::string line;
    std::getline(log, line);
    bool local = false;
    while (std::getline(log, line)) {
      std::istringstream stream(line);
      std::string stage, column;
      std::getline(stream, stage, ',');
      local |= stage == "local";
      Require(stage != "links" && stage != "revisits", "loop-off ran a cross-visit search");
      for (int i = 1; i <= 5; ++i) {
        std::getline(stream, column, ',');
        if (i >= 3) Require(column == "0", "loop-off used a cross-visit association");
      }
    }
    Require(local, "loop-off did not refine existing geometry");
  }
  Require(solution.states.size() == 31, "dropped an exposure at an IMU boundary");
  for (int i = 0; i <= 30; ++i) {
    const State& s = solution.states[i];
    Require((s.Position() - Vector3(position(i), 0, 0)).norm() < .02,
            "visual geometry lost across outage at " + std::to_string(i));
    if (i <= 8 || i >= 16)
      Require(std::abs(s.Velocity().x() - (i <= 8 ? .5 : 1.5)) < .02,
              "inertial segment used the wrong velocity at " + std::to_string(i));
  }
  std::ifstream coverage(root / "multiview_coverage.csv");
  std::string row;
  std::getline(coverage, row);
  for (int i = 0; i <= 30; ++i) {
    Require(bool(std::getline(coverage, row)), "missing IMU coverage record");
    const bool covered = (i > 0 && i <= 8) || (i > 16 && i != 23);
    Require(row.rfind(std::to_string(i) + "," + std::to_string(times[i]) + "," +
                          (covered ? "1," : "0,"), 0) == 0,
            "incorrect integration boundary at " + std::to_string(i));
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    Require(argc == 2 || argc == 3, "expected test output directory");
    MetricScaleHistory();
    VisualGapScale();
    LoopGravity();
    FinishQueue();
    StartupExcitation(std::filesystem::path(argv[1]) / "startup");
    UniformStartup(std::filesystem::path(argv[1]) / "uniform");
    CheckVehicleVelocity();
    CheckGroundStopAnchor();
    RoadSupport();
    RecoverTilt(std::filesystem::path(argv[1]) / "tilt", .4);
    RecoverTilt(std::filesystem::path(argv[1]) / "straight", 0.);
    SegmentedBundle(std::filesystem::path(argv[1]) / "mono", true);
    SegmentedBundle(std::filesystem::path(argv[1]) / "stereo", false);
    if (argc == 3) {
      CrossSegmentLoop(std::filesystem::path(argv[1]) / "revisit", argv[2], true);
      CrossSegmentLoop(std::filesystem::path(argv[1]) / "new-map", argv[2], false);
    }
    Excitation();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
