#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "tiger_vslam/gnss.h"
#include "vislam_gnss.h"
#include "vislam_motion_scale.h"

namespace {
using namespace keyframe;
constexpr int64_t second = 1000000000;
constexpr double c = 299792458., omega = 7.2921151467e-5;
const Vector3 origin{49.013, 8.412, 120.};
const Matrix3 ecef_from_enu = GnssEnuFromEcef(origin).transpose();
const Vector3 center = GnssEcef(origin);
const Matrix3 world =
    Eigen::AngleAxisd(.7, Vector3::UnitZ()).toRotationMatrix() *
    Vector3(1., -1., -1.).asDiagonal();

void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void Earth() {
  Check((GnssEcef({0., 0., 0.}) - Vector3(6378137., 0., 0.)).norm() < 1.e-6,
        "WGS84 equator");
  Check((GnssEcef({90., 0., 0.}) - Vector3(0., 0., 6356752.314245)).norm() <
            1.e-5,
        "WGS84 pole");
  for (Vector3 p :
       {origin, Vector3(-77., 179.99, -90.), Vector3(0., -179.99, 4500.)})
    Check((GnssGeodetic(GnssEcef(p)) - p).norm() < 1.e-5, "WGS84 round trip");
  Check((GnssEnuFromEcef({0., 0., 0.}) * Vector3(1., 2., 3.) -
         Vector3(2., 3., 1.))
                .norm() < 1.e-9,
        "ENU axis order");
}

GnssEpoch Fix(int64_t time, const Vector3& position, int status = 0) {
  GnssEpoch e;
  e.timestamp_ns = time;
  e.fix = GnssFix{GnssGeodetic(center + ecef_from_enu * position),
                  Vector3(.2, .2, .5), status};
  return e;
}

void FixMode() {
  GnssSettings s;
  s.mode = GnssMode::kFix;
  s.window_size = 6;
  s.body_to_antenna_m = {1., .4, 1.5};
  s.time_offset_ns = -50000000;
  std::vector<GnssEvent> log;
  GnssNavigator nav(s, [&](const GnssEvent& e) { log.push_back(e); });
  auto at = [](double t) {
    CameraPose local;
    local.rotation =
        Eigen::AngleAxisd(.13 * t, Vector3::UnitZ()).toRotationMatrix();
    local.translation = Vector3(4. * t, t, -.2 * t);
    return local;
  };
  // Fixes are halfway between camera exposures on an independent clock.
  for (int i = 0; i < 24; ++i) {
    if (i >= 9 && i < 14) continue;
    const auto local = at(i + .05);
    Vector3 antenna = world * local.Transform(s.body_to_antenna_m);
    if (i == 7 || i == 20) antenna.y() += 150.;
    auto e = Fix(i * second + second / 10, antenna, i == 7 ? -1 : 0);
    Check(nav.Push(e), "Fresh epoch refused");
    Check(!nav.Push(e), "Duplicate GNSS epoch consumed twice");
  }
  int valid = 0, coasts = 0;
  for (int i = 0; i <= 239; ++i) {
    const auto local = at(.1 * i);
    const auto output = nav.Advance(i * second / 10, local);
    if (i < 20) Check(!output, "Future measurements entered alignment");
    if (!output) continue;
    Check(output->last_gnss_ns <= i * second / 10, "Noncausal GNSS update");
    const Vector3 ecef = GnssEcef(output->body_geodetic);
    Check((ecef - center - ecef_from_enu * world * local.translation).norm() <
              .05,
          "Fix timing, antenna lever arm, gravity sign or outlier handling");
    Check((output->enu_from_body.rotation - world * local.rotation).norm() <
              1.e-4,
          "Incorrect global heading");
    Check((output->enu_from_odom.Transform(local.translation) -
           output->enu_from_body.translation)
                  .norm() < 1.e-8,
          "Frame transform");
    coasts += output->coasting;
    ++valid;
  }
  Check(valid > 150 && coasts >= 25 && nav.Aligned(),
        "Fix outage and reacquisition");
  Check(!nav.Push(Fix(0, Vector3::Zero())), "Accepted a stale epoch");
  Check(log.size() >= 19, "Missing measurement diagnostics");
  GnssNavigator still(s);
  for (int i = 0; i < 100; ++i) {
    if (i % 10 == 0) still.Push(Fix(i * second / 10, Vector3::Zero()));
    Check(!still.Advance(i * second / 10, CameraPose{}),
          "Stationary yaw was invented");
  }
}

// After an IMU outage the monocular front end can keep tracking with half
// the real speed and a heading error. A stream of good positions must not
// be locked out by the very odometry the receiver is meant to correct.
void RecoverMetricDrift() {
  GnssSettings s;
  s.mode = GnssMode::kFix;
  GnssEvent last;
  int recoveries = 0;
  GnssNavigator nav(s, [&](const auto& e) {
    last = e;
    if (e.recovery_sigma_m > 0.) {
      Check(e.status == "fused" && e.timestamp_ns > 6 * second,
            "Recovery weakened a nominal or rejected measurement");
      ++recoveries;
    }
  });
  const Vector3 velocity{9., 1., 0.};
  const Matrix3 turn =
      Eigen::AngleAxisd(.26, Vector3::UnitZ()).toRotationMatrix();
  std::optional<GlobalPose> previous;
  int64_t max_age = 0;
  double worst = 0., largest_step = 0.;
  for (int i = 0; i <= 400; ++i) {
    const auto t = i * second / 10;
    const double dt = .1 * i;
    CameraPose local;
    local.translation = std::min(dt, 6.) * velocity;
    if (dt > 6.) {
      local.rotation = turn;
      local.translation +=
          turn * velocity *
          (.48 * std::min(dt - 6., 14.) + std::max(0., dt - 20.));
    }
    const Vector3 truth = world * (dt * velocity);
    if (i % 2 == 0) {
      Vector3 fix = truth;
      if (i == 112 || i == 114) fix.y() -= 90.;
      Check(nav.Push(Fix(t, fix)), "Receiver queue rejected ordered fixes");
    }
    const auto g = nav.Advance(t, local);
    if (!g) continue;
    if (i == 112 || i == 114)
      Check(last.status == "innovation", "Recovery accepted a GNSS jump");
    if (previous) {
      Check((previous->origin_geodetic - g->origin_geodetic).norm() < 1.e-9,
            "Recovery moved the ENU origin");
      largest_step = std::max(
          largest_step,
          (previous->enu_from_body.translation - g->enu_from_body.translation)
              .norm());
    }
    max_age = std::max(max_age, t - g->last_gnss_ns);
    worst = std::max(
        worst,
        (GnssEcef(g->body_geodetic) - center - ecef_from_enu * truth).norm());
    previous = g;
  }
  Check(previous && max_age < 2 * second,
        "Healthy GNSS fixes locked out by VIO drift");
  Check(worst < 4. && largest_step < 4., "Unbounded GNSS recovery correction");
  Check(recoveries > 0, "Missing coherent-motion recovery diagnostics");
}

void WalkingStart() {
  GnssSettings s;
  s.mode = GnssMode::kFix;
  GnssNavigator nav(s);
  // At 10 Hz a window of the last 32 samples spans less than 2 m here.
  // Retain enough history for heading, including after a stationary start.
  std::optional<GlobalPose> latest;
  for (int i = 0; i <= 230; ++i) {
    CameraPose local;
    local.translation.x() = .05 * std::max(i - 105, 0);
    const auto t = i * second / 10;
    Check(nav.Push(Fix(t, world * local.translation)),
          "Valid walking fix refused");
    latest = nav.Advance(t, local);
    if (local.translation.x() < s.min_baseline_m)
      Check(!latest, "Heading before baseline");
  }
  Check(latest && (latest->enu_from_odom.rotation - world).norm() < 1.e-5,
        "Low-speed GNSS never reached the heading baseline");
}

GnssEpoch Raw(int i, const Vector3& body, const Vector3& velocity,
              int satellites) {
  GnssEpoch e;
  e.timestamp_ns = i * second;
  for (int j = 0; j < satellites; ++j) {
    const double az = 2. * M_PI * j / 11., el = .23 + .33 * (j % 4);
    const Vector3 ray =
        ecef_from_enu * Vector3(std::cos(az) * std::cos(el),
                                std::sin(az) * std::cos(el), std::sin(el));
    GnssSignal sv;
    sv.satellite = std::string(j % 2 ? "G" : "E") + std::to_string(j + 1);
    sv.position_m = body + (21000000. + j * 15000.) * ray;
    sv.velocity_mps = Vector3(1030. - j * 80., 1600., -800.);
    sv.clock_s = 1.2e-5;
    sv.clock_drift = -1.8e-10;
    sv.code_delay_m = 9.;
    sv.carrier_hz = 1575420000.;
    sv.sigma_range_m = 1.;
    sv.sigma_rate_mps = .1;
    sv.cn0_dbhz = 45.;
    const auto cross = [](Vector3 a, Vector3 b) {
      return a.x() * b.y() - a.y() * b.x();
    };
    const double sagnac = omega / c * cross(sv.position_m, body);
    const double rate =
        (sv.velocity_mps - velocity).dot(ray) + 1.2 - c * sv.clock_drift +
        omega / c *
            (cross(sv.velocity_mps, body) + cross(sv.position_m, velocity));
    sv.pseudorange_m = (sv.position_m - body).norm() + sagnac - c * sv.clock_s +
                       sv.code_delay_m + 1.2 * i + (j % 2 ? 65000. : 70000.);
    sv.doppler_hz = -rate * sv.carrier_hz / c;
    if (i == 12 && j == 3) sv.pseudorange_m += 600.;
    e.satellites.push_back(sv);
  }
  return e;
}

void RawMode() {
  GnssSettings s;
  s.mode = GnssMode::kRaw;
  s.window_size = 7;
  std::vector<GnssEvent> log;
  GnssNavigator nav(s, [&](const GnssEvent& event) { log.push_back(event); });
  const Vector3 v{4., 1., -.1};
  const Vector3 velocity = ecef_from_enu * world * v;
  int n = 0;
  for (int i = 0; i <= 300; ++i) {
    if (i % 10 == 0)
      nav.Push(Raw(i / 10, center + (i / 10) * velocity, velocity,
                   i >= 160 && i <= 180 ? 2 : 11));
    CameraPose p;
    p.translation = (.1 * i) * v;
    auto g = nav.Advance(i * second / 10, p);
    if (!g) continue;
    if (i == 180)
      Check(g->last_gnss_ns == 18 * second, "Dropped sparse raw epoch");
    Check((GnssEcef(g->body_geodetic) - center - velocity * (.1 * i)).norm() <
              .15,
          "Satellite position, Doppler or receiver clock");
    ++n;
  }
  Check(n > 225 && nav.Aligned(), "No raw alignment");
  const auto& last = log.back();
  Check(std::abs(last.clock_m[0] - 65036.) < .15 &&
            std::abs(last.clock_m[2] - 70036.) < .15 &&
            std::abs(last.drift_mps - 1.2) < .02,
        "Inter-system biases or clock drift");
}

void RawClockRecovery() {
  GnssSettings s;
  s.mode = GnssMode::kRaw;
  GnssEvent event;
  GnssNavigator nav(s, [&](const auto& e) { event = e; });
  const Vector3 v{4., 1., -.1};
  const Vector3 velocity = ecef_from_enu * world * v;
  for (int i = 0; i <= 250; ++i) {
    if (i % 10 == 0) {
      const int t = i / 10;
      auto raw = Raw(t, center + t * velocity, velocity, 11);
      for (auto& sat : raw.satellites) {
        if (t >= 8 && sat.satellite[0] == 'E') {
          sat.satellite[0] = 'C';
          sat.pseudorange_m += 8000.;
        }
        if (t >= 15) sat.pseudorange_m += .001 * c;
      }
      Check(nav.Push(raw), "New constellation refused");
    }
    CameraPose p;
    p.translation = (.1 * i) * v;
    auto g = nav.Advance(i * second / 10, p);
    if (i < 60 || i % 10) continue;
    Check(g && g->last_gnss_ns == i * second / 10,
          "Receiver clock step interrupted updates");
    Check(event.satellite_count == (i == 120 ? 10 : 11),
          "New constellation was lost");
    const double clk = .12 * i + (i >= 150 ? .001 * c : 0.);
    Check(std::abs(event.clock_m[0] - 65000. - clk) < .15 &&
              (i < 80 || std::abs(event.clock_m[3] - 78000. - clk) < .15),
          "Clock discontinuity remained in the prior");
    Check((GnssEcef(g->body_geodetic) - center - (.1 * i) * velocity).norm() <
              .15,
          "Clock step displaced the odometry");
  }
}

void RawMotionRecovery() {
  GnssSettings s;
  s.mode = GnssMode::kRaw;
  GnssNavigator nav(s);
  const Vector3 v(24., -2., 0.);
  const Vector3 velocity = ecef_from_enu * world * v;
  int64_t max_age = 0;
  std::optional<GlobalPose> current;
  for (int i = 0; i <= 300; ++i) {
    const int64_t stamp = i * second / 10;
    const double t = i * .1;
    if (i % 10 == 0) {
      auto epoch = Raw(i / 10, center + t * velocity, velocity, 11);
      Check(nav.Push(std::move(epoch)), "Raw drift epoch refused");
    }
    CameraPose local;
    local.translation = (std::min(t, 8.) + .5 * std::max(0., t - 8.)) * v;
    current = nav.Advance(stamp, local);
    if (current) max_age = std::max(max_age, stamp - current->last_gnss_ns);
  }
  Check(
      current && max_age < 4 * second &&
          (GnssEcef(current->body_geodetic) - center - 30. * velocity).norm() <
              2.,
      "Consistent standalone fixes and Doppler failed to recover raw mode");
}

// An outage can leave a constant position offset even when the current
// velocity is accurate again. The first excellent-looking fix is a gross
// outlier. Require a track before correcting the absolute position.
void LongOutage(GnssMode mode) {
  GnssSettings settings;
  settings.mode = mode;
  GnssNavigator nav(settings);
  const Vector3 velocity(10., 0., 0.);
  const Vector3 ecef_velocity = ecef_from_enu * world * velocity;
  std::optional<GlobalPose> previous;
  double max_step = 0.;
  bool corrected = false;
  for (int i = 0; i <= 420; ++i) {
    const double t = .1 * i;
    const int64_t stamp = i * second / 10;
    if (i % 10 == 0 && (i <= 60 || i >= 260)) {
      Vector3 truth = world * (t * velocity);
      if (i == 260) truth.y() += 32.;
      auto epoch = mode == GnssMode::kFix
                       ? Fix(stamp, truth)
                       : Raw(i / 10, center + ecef_from_enu * truth,
                             ecef_velocity, 11);
      // A noisy height must not weaken horizontal jump detection.
      if (epoch.fix && i == 260) epoch.fix->sigma_enu_m.z() = 20.;
      Check(nav.Push(std::move(epoch)), "Reacquisition input refused");
    }
    CameraPose local;
    local.translation = (t + .07 * std::clamp(t - 6., 0., 20.)) * velocity;
    const auto pose = nav.Advance(stamp, local);
    if (!pose) continue;
    if (i == 260)
      Check(pose->coasting && pose->last_gnss_ns == 6 * second,
            "First outlier after coasting reset global localization");
    if (pose->Correcting()) {
      const auto joint = nav.JointInput(*pose, false);
      Check(!joint.seed.Correcting() &&
                (joint.seed.enu_from_body.translation -
                 pose->enu_from_body.translation - pose->pending_enu_m)
                        .norm() < 1.e-7 &&
                (joint.seed.enu_from_odom.Transform(local.translation) -
                 joint.seed.enu_from_body.translation)
                        .norm() < 1.e-7,
            "Publication transition delayed the GNSS seed in the VI window");
      corrected = true;
    }
    if (previous)
      max_step = std::max(max_step, (pose->enu_from_body.translation -
                                     previous->enu_from_body.translation)
                                        .norm());
    Check((pose->enu_from_odom.Transform(local.translation) -
           pose->enu_from_body.translation)
                  .norm() < 1.e-7,
          "Reacquisition produced inconsistent body and odometry transforms");
    previous = pose;
  }
  Check(previous && !previous->coasting && corrected &&
            !previous->Correcting() &&
            (GnssEcef(previous->body_geodetic) - center - 42. * ecef_velocity)
                    .norm() < .5,
        "A constant translation error prevented reacquisition");
  Check(max_step < 2., "Discontinuous position correction after GNSS outage");
}

// Compare antenna observations with the IMU centre. The trajectories are
// independent of the graph's initial lever arm, including during alignment.
void AntennaCalibration(GnssMode mode, int axes, bool estimate) {
  const Vector3 truth(.62, -.31, .47);
  GnssSettings s;
  s.mode = mode;
  s.window_size = 5;
  s.estimate_lever_arm = estimate;
  s.body_to_antenna_m = {.16, -.05, .12};
  s.lever_arm_prior_sigma_m = .8;
  GnssEvent last;
  GnssNavigator nav(s, [&](const auto& e) { last = e; });
  const auto pose = [&](double t) {
    CameraPose local;
    local.translation = {2.1 * t, 1.2 * std::sin(.3 * t),
                         .1 * std::sin(.7 * t)};
    const double yaw = axes == 2 ? 2.6 * t : (axes ? .65 * t : 0.),
                 pitch = axes == 3 ? .68 * std::sin(.79 * t) : 0.;
    local.rotation = (Eigen::AngleAxisd(yaw, Vector3::UnitZ()) *
                      Eigen::AngleAxisd(pitch, Vector3::UnitY()))
                         .toRotationMatrix();
    return local;
  };
  std::optional<GlobalPose> latest;
  for (int i = 0; i <= 800; ++i) {
    const auto stamp = i * second / 10;
    const double t = i * .1;
    const auto local = pose(t);
    if (i % 10 == 0) {
      const Vector3 p = world * local.Transform(truth);
      if (mode == GnssMode::kFix) {
        auto epoch = Fix(stamp, p);
        epoch.fix->sigma_enu_m.setConstant(.06);
        Check(nav.Push(epoch), "Rejected a valid antenna fix");
      } else {
        // The receiver measures instantaneous velocity. Generate it
        // independently of the 10 Hz exposure interval used by the graph.
        const double h = 1.e-4;
        const Vector3 v =
            world *
            (pose(t + h).Transform(truth) - pose(t - h).Transform(truth)) /
            (2. * h);
        Check(nav.Push(Raw(i / 10, center + ecef_from_enu * p,
                           ecef_from_enu * v, 11)),
              "Rejected valid raw antenna observations");
      }
    }
    latest = nav.Advance(stamp, local);
  }
  Check(latest && last.status == "fused",
        "Missing calibrated navigation output");
  const auto snapshot = nav.JointInput(*latest);
  const int dimension = (mode == GnssMode::kFix ? 4 : 12) + (estimate ? 3 : 0);
  Check(snapshot.epochs.size() == size_t(s.window_size),
        "GNSS cut lost a live epoch");
  for (const auto& epoch : snapshot.epochs) {
    const auto& prior = epoch.incoming;
    Check(prior && prior->anchor.size() == dimension &&
              prior->gradient.size() == dimension &&
              prior->information.rows() == dimension &&
              prior->information.isApprox(prior->information.transpose()) &&
              prior->information.allFinite(),
          "Incoming prior lost shared arm or receiver cross-information");
  }
  const auto result = nav.Calibration();
  Check(result.lever_arm_observable_rank == (estimate ? axes : 0),
        "Incorrect antenna observability rank");
  Check((last.calibration.body_to_antenna_m - result.body_to_antenna_m).norm() <
            1.e-10,
        "GNSS calibration event and current result disagree");
  const auto arm = result.body_to_antenna_m;
  std::cout << (mode == GnssMode::kRaw ? "raw" : "fix") << " graph rank "
            << result.lever_arm_observable_rank << " arm (m) "
            << arm.transpose() << " error (m) " << (arm - truth).norm() << '\n';
  if (!estimate || !axes) {
    Check((arm - s.body_to_antenna_m).norm() < 1.e-10,
          "Fixed or unobservable lever arm changed");
    return;
  }
  Check((arm - truth).head<2>().norm() < .04,
        "Horizontal lever arm failed to converge");
  if (axes == 2) {
    Check(std::abs(arm.z() - s.body_to_antenna_m.z()) < 1.e-7,
          "Planar yaw invented a vertical lever arm");
  } else {
    Check(std::abs(arm.z() - truth.z()) < .055,
          "Vertical lever arm failed to converge");
    Check((GnssEcef(latest->body_geodetic) - center -
           ecef_from_enu * world * pose(80.).translation)
                  .norm() < .08,
          "Published antenna position instead of IMU position");
    Check((result.anchor_ecef_m - center).norm() < .4 &&
              std::abs(result.yaw_enu_local_rad - .7) < .005,
          "Incorrect optimized global anchor or yaw");
  }
  if (mode == GnssMode::kFix) {
    nav.Push(Fix(81 * second, Vector3(1.e3, 0., 0.)));
    for (int i = 801; i <= 810; ++i) nav.Advance(i * second / 10, pose(i * .1));
    Check(last.status == "innovation" &&
              (nav.Calibration().body_to_antenna_m - arm).norm() == 0.,
          "Rejected fix modified calibration");
  }
}

void JointWindow(GnssMode mode) {
  using namespace keyframe::inertial;
  GnssJointInput input;
  input.settings.mode = mode;
  input.settings.max_bracket_s = .6;
  input.settings.body_to_antenna_m = {.8, -.1, .25};
  input.seed.origin_geodetic = origin;
  input.seed.timestamp_ns = input.seed.last_gnss_ns = 5 * second;
  input.seed.calibration.body_to_antenna_m = input.settings.body_to_antenna_m;
  const Vector3 speed{4., 0., 0.}, shift{10., 8., 3.};
  const Vector3 target = shift + world * (5. * speed);
  input.seed.enu_from_body = {
      Eigen::AngleAxisd(.02, Vector3::UnitZ()).toRotationMatrix() * world,
      target + Vector3(.5, -.2, .1)};
  VislamWindow window;
  std::vector<int64_t> times;
  for (int i = 0; i <= 10; ++i) {
    auto& f = window.frames.emplace_back();
    f.id = i;
    const auto t = i * second / 2;
    times.push_back(t);
    f.state.SetPose(Matrix3::Identity(), (.5 * i * 1.02) * speed);
    f.state.Velocity() = speed * 1.02;
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(!i ? 1.e4 : .5);
    if (i)
      for (int j = 0; j <= 50; ++j)
        f.from_previous.push_back(
            {t + (j - 50) * second / 100, Vector3::Zero(), -window.Gravity()});
    if (i % 2) continue;
    auto& sample = input.epochs.emplace_back();
    const Vector3 p =
        shift + world * (.5 * i * speed + input.settings.body_to_antenna_m);
    if (mode == GnssMode::kFix) {
      sample.measurement = Fix(t, p);
      sample.measurement.fix->sigma_enu_m.setConstant(.07);
    } else {
      sample.measurement = Raw(i / 2, center + ecef_from_enu * p,
                               ecef_from_enu * world * speed, 11);
      constexpr char systems[] = "GRECERCGRCE";
      const double reset = i >= 6 ? .001 * c : 0.;
      sample.clock_reset = i == 6;
      for (int j = 0; j < 11; ++j) {
        auto& s = sample.measurement.satellites[j];
        s.satellite[0] = systems[j];
        const double bias = systems[j] == 'G'   ? 65000.
                            : systems[j] == 'R' ? 66500.
                            : systems[j] == 'E' ? 70000.
                                                : 67000.;
        s.pseudorange_m += bias - (j % 2 ? 65000. : 70000.) + reset;
      }
      sample.clock_m << 65002., 66498., 69999., 67001.;
      sample.clock_m.array() += reset + .6 * i;
      sample.drift_mps = 1.5;
    }
  }
  GnssJointFit fit;
  WindowGeometry geometry;
  const ImuNoise noise{.002, .03, .00002, .003};
  GnssWindow joint(input, times);
  Check(joint.Optimize(window, geometry, noise, PreintegrationMethod::kTangent,
                       Matrix3::Identity(), fit),
        "Joint VI and GNSS solve failed");
  Check(fit.epochs == 6 && fit.yaw_active &&
            (fit.enu_from_body.translation - target).norm() < .075 &&
            (fit.enu_from_body.rotation - world).norm() < .005,
        "Global anchor and heading were not adjusted in the VI solve");
  Check((fit.velocity - world * speed).norm() < .035 &&
            (window.frames.back().state.Velocity() - speed).norm() < .06,
        "Receiver factors did not update VI velocity");
  if (mode == GnssMode::kRaw) {
    const Eigen::Vector4d expected(65000., 66500., 70000., 67000.);
    const auto clock_error = (fit.clock_m - expected).array() - (.001 * c + 6.);
    Check(fit.satellites == 66 && clock_error.abs().maxCoeff() < .15 &&
              std::abs(fit.drift_mps - 1.2) < .03,
          "GNSS clock states were fixed or not connected to joint Doppler");
  }
  times.back() -= 1;
  GnssWindow stale(input, times);
  Check(!stale.Optimize(window, geometry, noise, PreintegrationMethod::kTangent,
                        Matrix3::Identity(), fit),
        "A future GNSS epoch entered the live VI window");
}

// An imperfect antenna survey and a changing yaw, with VI poses tightly
// constrained by the rest of the window. The joint factors must see the
// observable components of the same arm in both code and Doppler.
void JointAntenna(GnssMode mode) {
  using namespace keyframe::inertial;
  GnssJointInput input;
  auto& settings = input.settings;
  settings.mode = mode;
  settings.max_bracket_s = .6;
  settings.estimate_lever_arm = true;
  settings.lever_arm_prior_sigma_m = 1.;
  settings.body_to_antenna_m = {.14, -.08, .32};
  const Vector3 truth{.65, -.35, .32}, speed{2., .4, 0.};
  const auto pose = [&](int i) {
    return CameraPose{
        Eigen::AngleAxisd(.52 * i, Vector3::UnitZ()).toRotationMatrix(),
        (.5 * i) * speed};
  };
  input.seed.origin_geodetic = origin;
  input.seed.timestamp_ns = input.seed.last_gnss_ns = 10 * second;
  input.seed.enu_from_body = {world * pose(20).rotation,
                              world * pose(20).translation};
  input.seed.calibration.body_to_antenna_m = settings.body_to_antenna_m;
  input.seed.calibration.lever_arm_observable_rank = 2;
  input.arm_projector.diagonal() << 1., 1., 0.;
  VislamWindow window;
  window.keyframe_capacity = 21;
  std::vector<int64_t> times;
  for (int i = 0; i <= 20; ++i) {
    const auto t = i * second / 2;
    times.push_back(t);
    auto& f = window.frames.emplace_back();
    f.id = i;
    f.state.SetPose(pose(i).rotation, pose(i).translation);
    f.state.Velocity() = speed;
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1.e3);
    if (i)
      for (int j = 0; j <= 50; ++j)
        f.from_previous.push_back({t + (j - 50) * second / 100,
                                   1.04 * Vector3::UnitZ(), -window.Gravity()});
    if (i % 2) continue;
    auto& obs = input.epochs.emplace_back();
    const Vector3 p = world * pose(i).Transform(truth);
    if (mode == GnssMode::kFix) {
      obs.measurement = Fix(t, p);
      obs.measurement.fix->sigma_enu_m.setConstant(.05);
    } else {
      const Vector3 vel =
          world *
          (speed + 1.04 * Vector3::UnitZ().cross(pose(i).rotation * truth));
      obs.measurement =
          Raw(i / 2, center + ecef_from_enu * p, ecef_from_enu * vel, 11);
      obs.clock_m << 65000. + .6 * i, 0., 70000. + .6 * i, 0.;
      obs.drift_mps = 1.2;
    }
  }
  WindowGeometry geometry;
  GnssJointFit fit;
  GnssWindow joint(input, times);
  Check(
      joint.Optimize(window, geometry, {.002, .03, .00002, .003},
                     PreintegrationMethod::kTangent, Matrix3::Identity(), fit),
      "Joint antenna estimate failed");
  std::cout << (mode == GnssMode::kRaw ? "raw" : "fix") << " joint arm (m) "
            << fit.body_to_antenna_m.transpose() << " error (m) "
            << (fit.body_to_antenna_m - truth).norm() << '\n';
  Check((fit.body_to_antenna_m - truth).norm() < .06 &&
            fit.body_to_antenna_m.z() == settings.body_to_antenna_m.z(),
        "Joint VI failed to calibrate the observable antenna displacement");
}

void JointPrior(GnssMode mode) {
  using namespace keyframe::inertial;
  GnssSettings settings;
  settings.mode = mode;
  settings.estimate_lever_arm = true;
  settings.body_to_antenna_m = {.6, .15, .8};
  settings.max_bracket_s = .6;
  settings.window_size = 8;
  GnssNavigator nav(settings);
  VislamWindow window;
  std::vector<int64_t> times;
  const Vector3 speed{4., -.4, 0.};
  std::optional<GlobalPose> seed;
  for (int i = 0; i <= 40; ++i) {
    const int64_t t = i * second / 2;
    const CameraPose pose{Matrix3::Identity(), (.5 * i) * speed};
    if (i % 2 == 0) {
      const Vector3 p = world * pose.Transform(settings.body_to_antenna_m);
      const auto epoch = mode == GnssMode::kFix
                             ? Fix(t, p)
                             : Raw(i / 2, center + ecef_from_enu * p,
                                   ecef_from_enu * world * speed, 11);
      Check(nav.Push(epoch), "Prior test dropped an epoch");
    }
    seed = nav.Advance(t, pose);
    if (i < 30) continue;
    auto& f = window.frames.emplace_back();
    f.id = i;
    times.push_back(t);
    f.state.SetPose(pose.rotation, pose.translation);
    f.state.Velocity() = speed;
    if (i == 30) {
      f.visual.reference = f.state;
      f.visual.root.diagonal().setConstant(1.e4);
    } else {
      for (int j = 0; j <= 50; ++j)
        f.from_previous.push_back(
            {t + (j - 50) * second / 100, Vector3::Zero(), -window.Gravity()});
    }
  }
  Check(bool(seed), "Missing prior test seed");
  const auto input = nav.JointInput(*seed);
  WindowGeometry geometry;
  GnssJointFit fit;
  GnssWindow joint(input, times);
  Check(joint.Optimize(window, geometry, {.002, .03, .00002, .003},
                       PreintegrationMethod::kTangent, Matrix3::Identity(),
                       fit) &&
            fit.epochs == 6 && fit.incoming_prior &&
            (fit.enu_from_body.translation - seed->enu_from_body.translation)
                    .norm() < .001 &&
            (fit.velocity - seed->enu_from_odom.rotation * speed).norm() < .001,
        "Incoming receiver prior altered an exact VI trajectory");

  // A 1 Hz receiver often contributes just one epoch inside the live
  // 10 Hz VI window. Earlier receiver rows are in the incoming cut.
  VislamWindow recent;
  std::vector<int64_t> exposures;
  for (int i = 196; i <= 200; ++i) {
    const int64_t t = i * second / 10;
    exposures.push_back(t);
    auto& f = recent.frames.emplace_back();
    f.id = i;
    f.state.SetPose(Matrix3::Identity(), (.1 * i) * speed);
    f.state.Velocity() = speed;
    if (i == 196) {
      f.visual.reference = f.state;
      f.visual.root.diagonal().setConstant(1.e4);
    } else {
      for (int j = 0; j <= 10; ++j)
        f.from_previous.push_back(
            {t + (j - 10) * second / 100, Vector3::Zero(), -recent.Gravity()});
    }
  }
  WindowGeometry short_geometry;
  GnssJointFit short_fit;
  GnssWindow single(input, exposures);
  Check(single.Optimize(recent, short_geometry, {.002, .03, .00002, .003},
                        PreintegrationMethod::kTangent, Matrix3::Identity(),
                        short_fit) &&
            short_fit.incoming_prior && short_fit.epochs == 1 &&
            !short_fit.yaw_active &&
            (short_fit.enu_from_body.translation -
             seed->enu_from_body.translation)
                    .norm() < .001,
        "One low-rate GNSS epoch with an incoming prior was lost");
  auto unsupported = input;
  unsupported.epochs.back().incoming.reset();
  GnssWindow no_prior(unsupported, exposures);
  Check(!no_prior.Optimize(recent, short_geometry, {.002, .03, .00002, .003},
                           PreintegrationMethod::kTangent, Matrix3::Identity(),
                           short_fit),
        "Single GNSS epoch established its own global frame");
  if (mode == GnssMode::kRaw) {
    auto sparse = input;
    // Four observations split between two constellations do not constrain
    // three position components and both receiver clock offsets.
    sparse.epochs.back().measurement.satellites.resize(4);
    GnssWindow weak(sparse, exposures);
    Check(!weak.Optimize(recent, short_geometry, {.002, .03, .00002, .003},
                         PreintegrationMethod::kTangent, Matrix3::Identity(),
                         short_fit) &&
              short_fit.status == "insufficient_satellites",
          "A mixed-constellation epoch was counted as a complete code fix");
  }
}
void MetricBaseline() {
  const Vector3 camera{1.1, -.35, .7}, antenna{-.2, .51, .34};
  const auto run = [&](double ratio, double speed, bool bad, double sigma,
                       double yaw = 0.) {
    inertial::GnssScaleGate gate;
    GnssJointInput input;
    input.settings.mode = GnssMode::kFix;
    input.seed.enu_from_odom.rotation =
        Eigen::AngleAxisd(yaw, Vector3::UnitZ()) * world;
    input.seed.origin_geodetic = origin;
    input.seed.calibration.body_to_antenna_m = antenna;
    std::optional<double> correction;
    const auto rotation = [](double t) {
      return Eigen::AngleAxisd(.4 * t, Vector3::UnitZ()).toRotationMatrix();
    };
    const auto optical = [speed](double t) -> Vector3 {
      return {speed * t, .1 * speed * std::sin(t), 1.};
    };
    for (int i = 0; i <= 60; ++i) {
      const double t = .1 * i;
      const auto r = rotation(t);
      gate.Pose(i * second / 10, {r, optical(t) / ratio - r * camera});
      if (!i || i % 2) continue;
      const double u = t - .05;
      Vector3 measured =
          world * (optical(u) + rotation(u) * (antenna - camera));
      measured += Vector3(103., -7., 19.);
      if (bad && i % 8 == 4) measured.x() += 5.;
      input.seed.timestamp_ns = i * second / 10;
      input.seed.last_gnss_ns = input.seed.timestamp_ns - second / 20;
      auto& epoch = input.epochs.emplace_back();
      epoch.measurement = Fix(input.seed.last_gnss_ns, measured);
      epoch.measurement.fix->sigma_enu_m.setConstant(sigma);
      if (auto fit = gate.Observe(input, camera)) correction = fit;
    }
    return correction.value_or(1.);
  };
  Check(
      std::abs(run(.91, 9., false, .3) - .91) < .005,
      "Did not recover a metric camera baseline with distinct physical levers");
  Check(run(1., 9., false, .2) == 1. && run(.8, 0., false, .2) == 1. &&
            run(.9, 9., true, .2) == 1. && run(.96, 5., false, 4.) == 1.,
        "Unobservable or inconsistent positions triggered a scale correction");
  // A monocular restart can fall outside the ordinary scale gate. Two
  // separate, high-confidence traverses must permit a bounded recovery.
  Check(run(3.3, 9., false, .3) == 1.12 && run(.4, 9., false, .3) == .88 &&
            run(3.3, 9., true, .3) == 1. && run(3.3, 9., false, 3.) == 1.,
        "Large metric drift was locked out or trusted without corroboration");
  Check(run(3.3, 9., false, .5, .45) == 1.12 &&
            run(3.3, 9., false, .5, 2.) == 1. &&
            run(3.3, 9., true, .5, .45) == 1.,
        "Scale recovery must distinguish a common yaw offset from a bad track");
}

void HeadingSupport() {
  using namespace keyframe::inertial;
  VislamWindow window;
  auto& g = window.gnss.emplace();
  g.yaw_active = true;  // The receiver moved before this stop.
  g.retired = 3;
  g.rows.resize(2);
  for (int i = 0; i < 5; ++i) {
    auto& f = window.frames.emplace_back();
    f.id = i;
    f.state.Velocity() = Vector3(0., 0., 3.);
  }
  Check(!GnssWindow::HeadingObservable(window), "Vertical motion released yaw");
  for (auto& f : window.frames) f.state.Velocity() = Vector3(2., 0., 0.);
  Check(GnssWindow::HeadingObservable(window),
        "Horizontal travel left yaw frozen");
  g.rows.pop_front();
  Check(!GnssWindow::HeadingObservable(window), "Single epoch released yaw");
}

// GNSS is accepted after publication. It must correct the next real VI
// solve, survive an interior exposure cut, and never be counted twice.
void LiveReceiver(GnssMode mode) {
  using namespace keyframe::inertial;
  GnssJointInput input;
  input.settings.mode = mode;
  input.settings.max_bracket_s = .55;
  input.seed.origin_geodetic = origin;
  VislamWindow window;
  window.keyframe_capacity = 5;
  window.recent_full_states = 3;
  const Vector3 speed(8., .3, 0.);
  const ImuNoise noise{.002, .03, .00002, .003};
  int64_t last = -1;
  int retired = 0;
  for (int i = 0; i < 35; ++i) {
    auto& f = window.frames.emplace_back();
    f.id = i;
    // The initial VI speed and scale are 8% too high. No visual speed
    // prior or accelerometer excitation can remove this gauge error.
    f.state.SetPose(
        Matrix3::Identity(),
        i ? Vector3(
                window.frames[window.frames.size() - 2].state.Position() +
                .5 * window.frames[window.frames.size() - 2].state.Velocity())
          : Vector3::Zero());
    f.state.Velocity() = 1.08 * speed;
    if (!i) {
      f.visual.reference = f.state;
      f.visual.root.diagonal().setConstant(1.e5);
      continue;
    }
    for (int j = 0; j <= 50; ++j)
      f.from_previous.push_back({(i * 50 + j - 50) * second / 100,
                                 Vector3::Zero(), -window.Gravity()});
    if (i % 2 && i > 1) {
      auto& row = input.epochs.emplace_back();
      const int k = (i - 1) / 2;
      const Vector3 truth = world * (k * speed);
      if (mode == GnssMode::kFix) {
        row.measurement = Fix(k * second, truth);
        row.measurement.fix->sigma_enu_m.setConstant(.08);
      } else {
        row.measurement = Raw(k, center + ecef_from_enu * truth,
                              ecef_from_enu * world * speed, 11);
        if (k == 12)
          row.measurement.satellites.erase(row.measurement.satellites.begin() +
                                           3);
        // A single tracked satellite still provides a useful rate and
        // range with a continuing receiver clock and the VI prior.
        if (k == 7 || k == 8) row.measurement.satellites.resize(1);
        row.clock_m << 65000. + 1.2 * k, 0., 70000. + 1.2 * k, 0.;
        row.drift_mps = 1.2;
        if (k >= 10) {
          row.clock_reset = k == 10;
          row.clock_m.array() += .001 * c;
          for (auto& sat : row.measurement.satellites)
            sat.pseudorange_m += .001 * c;
        }
      }
      last = input.seed.timestamp_ns = input.seed.last_gnss_ns = k * second;
      input.seed.enu_from_body = {world, truth};
    }
    std::vector<int64_t> times;
    for (const auto& frame : window.frames)
      times.push_back(frame.id * second / 2);
    if (i == 3) {
      auto invalid = input;
      const double nan = std::numeric_limits<double>::quiet_NaN();
      if (mode == GnssMode::kFix)
        invalid.epochs.back().measurement.fix->geodetic.y() = nan;
      else
        invalid.epochs.back().drift_mps = nan;
      Check(!GnssWindow(invalid, times).Attach(window) && !window.gnss,
            "Nonfinite receiver data created a VI parameter block");
    }
    if (last >= 0) {
      GnssWindow receiver(input, times);
      const int added = receiver.Attach(window);
      Check(added == int(i % 2), "Live observation count or dropped bracket");
      Check(receiver.Attach(window) == 0, "GNSS epoch reused before QR");
    }
    Check(window.Solve(noise, PreintegrationMethod::kTangent),
          "Failed main VI solve with live GNSS");
    if (window.gnss) {
      Check(window.gnss->retired >= retired, "GNSS cut went backwards");
      retired = window.gnss->retired;
      Check(window.gnss->rows.size() + retired == input.epochs.size(),
            "Lost or duplicated a GNSS factor at marginalization");
      if (mode == GnssMode::kRaw) {
        const auto& knots = window.gnss->clocks;
        Check(!knots.empty() && knots.size() <= window.gnss->rows.size() + 1,
              "Lost or unbounded receiver clock bridge");
        const auto& clock = knots.rbegin()->second;
        if (i == 21) Check(clock.previous < 0, "Smoothed across a clock reset");
        if (i == 15 || i == 17)
          Check(clock.previous >= 0 && std::abs(clock.x[4] - 1.2) < .05,
                "Sparse Doppler lost the prior clock");
      }
    }
  }
  Check(window.prior && window.prior->gnss && retired > 5 &&
            window.prior->root.allFinite() &&
            window.prior->root.rightCols(7).norm() > .1,
        "GNSS calibration and motion left the QR prior");
  Check((window.frames.back().state.Velocity() - speed).norm() < .15,
        "GNSS did not correct the surviving navigation states");
}
}  // namespace
int main() {
  try {
    Earth();
    FixMode();
    RecoverMetricDrift();
    WalkingStart();
    RawMode();
    RawClockRecovery();
    RawMotionRecovery();
    LongOutage(GnssMode::kFix);
    LongOutage(GnssMode::kRaw);
    AntennaCalibration(GnssMode::kFix, 3, false);
    AntennaCalibration(GnssMode::kFix, 0, true);
    AntennaCalibration(GnssMode::kFix, 2, true);
    AntennaCalibration(GnssMode::kFix, 3, true);
    AntennaCalibration(GnssMode::kRaw, 0, true);
    AntennaCalibration(GnssMode::kRaw, 2, true);
    AntennaCalibration(GnssMode::kRaw, 3, true);
    JointWindow(GnssMode::kFix);
    JointWindow(GnssMode::kRaw);
    JointAntenna(GnssMode::kFix);
    JointAntenna(GnssMode::kRaw);
    JointPrior(GnssMode::kFix);
    JointPrior(GnssMode::kRaw);
    LiveReceiver(GnssMode::kFix);
    LiveReceiver(GnssMode::kRaw);
    MetricBaseline();
    HeadingSupport();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
