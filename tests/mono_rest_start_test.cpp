#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "../src/optimization/vislam_rest_start.h"

namespace {
using namespace keyframe;
using namespace keyframe::inertial;
void Require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

void Test(const std::filesystem::path& root) {
  std::filesystem::create_directories(root / "imu0");
  std::ofstream(root / "imu0/sensor.yaml")
      << "T_BS: [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]\n"
         "gyroscope_noise_density: 0.0005\ngyroscope_random_walk: 0.000001\n"
         "accelerometer_noise_density: 0.008\naccelerometer_random_walk: 0.00005\n"
         "timestamp_jitter_ns: 500000\n";
  std::ofstream stream(root / "imu0/data.csv");
  stream.precision(17);
  constexpr int64_t start = 1700000000000000000LL;
  constexpr double g = 9.81007;
  const auto omega = [](double t) { return .18 * std::sin(9. * t) + .14 * std::cos(5. * t); };
  for (int k = 0; k <= 800; ++k) {
    const double wz = k < 400 ? 0. : omega(k * .01);
    stream << start + k * 10000000LL << ",0.001,0," << wz - .002 << ','
           << (k > 100 ? .4 : 0.) << ",0," << g - .02 << '\n';
  }
  stream.close();
  ImuData imu(root);
  auto rest = StationaryPrefix(imu, start, start + 3000000000LL, 0, g);
  Require(rest && rest->end_ns == start + 1000000000 &&
              (rest->gyro - Vector3(.001, 0, -.002)).norm() < 1e-9,
          "the stationary prefix must end before departure");
  Require(!StationaryPrefix(imu, start + 5000000000LL, start + 6500000000LL, 0, g),
          "a moving gyro cannot establish a zero velocity");

  // Constant acceleration after the stop. A free initial velocity and tilt
  // would make this startup ill-conditioned. The first visual pose is moving.
  std::vector<StereoFrame> frames;
  CameraPose bc{Eigen::AngleAxisd(.3, Vector3::UnitY()).toRotationMatrix(), {.2, -.1, .08}};
  for (int i = 0; i <= 40; ++i) {
    const double t = .5 + i * .05;
    auto& f = frames.emplace_back();
    f.timestamp = start + 1500000000LL + i * 50000000LL;
    f.pose.rotation = bc.rotation.transpose();
    f.pose.translation = -f.pose.rotation * Vector3(3 + .2 * (t - .005) * (t - .005) / 2.5, 1, 0);
  }
  StereoConfig config;
  config.online_vislam = PreintegrationMethod::kTangent;
  config.gravity_magnitude = g;
  ScaleDiagnostics fit;
  auto cal = AlignFromRest(frames, imu, config, bc, *rest, fit);
  Require(cal && cal->scale_observable && std::abs(cal->scale - 2.5) < 1.e-4 &&
              cal->initial_velocity && std::abs(cal->initial_velocity->x() - .198) < 1e-6 &&
              std::abs(cal->gravity_local.z() + g) < 1e-8,
          "recover metric scale, gravity and nonzero entry velocity");
  auto drifted = frames;
  drifted.front().pose.translation += Vector3(.5, .2, 0);
  cal = AlignFromRest(drifted, imu, config, bc, *rest, fit);
  Require(cal && !cal->scale_observable && !RecentRestStart(drifted),
          "bad visual origin alone cannot trigger an early scale");
  for (int i = 34; i <= 40; ++i)
    drifted[i].ground_velocity = GroundVelocity{{.4 * (.5 + .05 * i - .005), 0.}, .05};
  const auto begin = RecentRestStart(drifted);
  Require(begin && *begin == 10, "select a time-bounded baseline with nearby visual motion");
  const std::vector<StereoFrame> recent(drifted.begin() + *begin, drifted.end());
  cal = AlignFromRest(recent, imu, config, bc, *rest, fit);
  Require(cal && cal->scale_observable && std::abs(cal->scale - 2.5) < 1.e-4 &&
              cal->initial_velocity && std::abs(cal->initial_velocity->x() - .398) < 1e-6,
          "trimming the visual baseline must preserve integration from the stop");
  for (auto& f : drifted)
    if (f.ground_velocity) f.ground_velocity->metres_per_second.setZero();
  Require(!RecentRestStart(drifted), "a quiet road cannot validate a shorter baseline");
  for (auto& f : frames) f.pose.translation = frames.front().pose.translation;
  cal = AlignFromRest(frames, imu, config, bc, *rest, fit);
  Require(!cal || !cal->scale_observable, "no scale from a stationary visual track");

  constexpr int64_t delay = 42000000;
  std::vector<ImageRate> rates;
  for (int i = 0; i < 48; ++i) {
    const int64_t a = start + 4500000000LL + i * 60000000LL;
    double w = 0;
    for (int j = 0; j < 60; ++j) w += omega((a + delay - start) * 1e-9 + (j + .5) * .001);
    rates.push_back({a, a + 60000000, {0, 0, w / 60 + .012}});
  }
  const auto offset = StartupClock(imu, rates, -10000000);
  Require(offset && std::abs(*offset - delay) <= 2000000,
          "recover clock delay beyond the fine calibration range");
  const Vector3 delta(.035, -.03, 0.);
  const Matrix3 mount = Eigen::AngleAxisd(delta.norm(), delta.normalized()).toRotationMatrix();
  for (auto& rate : rates) {
    rate.angular_velocity.z() -= .012;
    rate.angular_velocity = mount.transpose() * rate.angular_velocity;
  }
  rates[8].angular_velocity.x() += .2;  // an independently moving foreground
  const auto tilt = StartupTilt(imu, rates, delay, rest->gyro);
  Require(tilt && (*tilt - delta).norm() < .001 && tilt->z() == 0.,
          "a turn from rest identifies mounting tilt, not the yaw about the turn axis");
  auto disagree = rates;
  for (size_t i = 1; i < disagree.size(); i += 2)
    disagree[i].angular_velocity.head<2>() *= -1;
  Require(!StartupTilt(imu, disagree, delay, rest->gyro),
          "inconsistent visual angular rates must not change the camera mount");
  for (auto& rate : rates) {
    rate.begin_ns -= 4000000000LL;
    rate.end_ns -= 4000000000LL;
  }
  Require(!StartupTilt(imu, rates, delay, rest->gyro), "no tilt calibration without a turn");
  for (auto& rate : rates) rate.angular_velocity = Vector3(0, 0, .1);
  Require(!StartupClock(imu, rates, 0), "constant optical motion has no timing information");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) return 2;
    Test(argv[1]);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
