#include <Eigen/LU>
#include <array>
#include <iostream>
#include <random>
#include <stdexcept>

#include "tiger_vslam/imu_stationary.h"
#include "tiger_vslam/inertial_batch.h"
#include "tiger_vslam/inertial_residuals.h"

namespace {
using keyframe::Camera;
using keyframe::ImuNoise;
using keyframe::ImuSample;
using keyframe::InertialResidual;
using keyframe::Matrix3;
using keyframe::NavigationReprojection;
using keyframe::NavigationResidual;
using keyframe::Observation;
using keyframe::Preintegrate;
using keyframe::SharedBiasResidual;
using keyframe::Vector3;
namespace inertial = keyframe::inertial;
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
void PreintegrationAndResidual() {
  const ImuNoise noise{1.6968e-4, .002, 1.9393e-5, .003};
  Eigen::Matrix<double, 6, 1> bias;
  bias << .003, -.002, .001, .02, -.03, .04;
  std::vector<ImuSample> samples;
  for (int i = 0; i <= 20; ++i)
    samples.push_back({1000000000 + i * 5000000,
                       Vector3(0, 0, .2) + bias.head<3>(),
                       Vector3(0, 0, 9.81) + bias.tail<3>()});
  const auto delta = Preintegrate(samples, noise, bias);
  Check(std::abs(delta.dt - .1) < 1e-12,
        "Preintegration time must preserve sensor intervals");
  Check((delta.velocity - Vector3(0, 0, .981)).norm() < 1e-12 &&
            (delta.position - Vector3(0, 0, .04905)).norm() < 1e-12,
        "Biased raw acceleration must integrate with the correct gravity sign");
  Check(std::abs(Eigen::AngleAxisd(delta.rotation).angle() - .02) < 1e-12,
        "Gyroscope units and bias removal must produce the known rotation");
  Check(delta.information.allFinite() &&
            delta.information.diagonal().minCoeff() > 0,
        "Whitening must be finite with positive covariance");
  Eigen::Matrix<double, 6, 1> perturbation;
  perturbation << 2e-6, -1e-6, 3e-6, 1e-4, -2e-4, 1e-4;
  const auto shifted = Preintegrate(samples, noise, bias + perturbation);
  const Eigen::Matrix<double, 9, 1> correction =
      delta.bias_jacobian * perturbation;
  Check((shifted.velocity - delta.velocity - correction.segment<3>(3)).norm() <
                1e-8 &&
            (shifted.position - delta.position - correction.tail<3>()).norm() <
                1e-9,
        "First-order bias Jacobians must agree with direct reintegration");
  std::array<double, 6> pi{.1, -.2, .3, 1, -2, .5}, pj{};
  const Vector3 rotation_vector(pi[0], pi[1], pi[2]);
  const Matrix3 ri =
      Eigen::AngleAxisd(rotation_vector.norm(), rotation_vector.normalized())
          .toRotationMatrix();
  const Eigen::AngleAxisd rj(ri * delta.rotation.toRotationMatrix());
  const Vector3 rv = rj.axis() * rj.angle();
  const Vector3 vi(.2, -.1, .03), gravity(.3, -.4, -9.79725);
  const Vector3 vj = vi + gravity * delta.dt + ri * delta.velocity;
  const Vector3 position = Vector3(pi[3], pi[4], pi[5]) + vi * delta.dt +
                           .5 * gravity * delta.dt * delta.dt +
                           ri * delta.position;
  for (int k = 0; k < 3; ++k) {
    pj[k] = rv[k];
    pj[k + 3] = position[k];
  }
  Eigen::Matrix<double, 15, 1> residual;
  const InertialResidual factor{delta, noise};
  factor(pi.data(), vi.data(), bias.data(), pj.data(), vj.data(), bias.data(),
         gravity.data(), residual.data());
  Check(
      residual.norm() < 1e-7,
      "Known body trajectory must satisfy all pose, velocity and bias factors");
  std::array<double, 15> a{}, b{};
  for (int k = 0; k < 6; ++k) {
    a[k] = pi[k];
    b[k] = pj[k];
    a[k + 9] = b[k + 9] = bias[k];
  }
  for (int k = 0; k < 3; ++k) {
    a[k + 6] = vi[k];
    b[k + 6] = vj[k];
  }
  Eigen::Matrix<double, 15, 1> grouped;
  NavigationResidual{{delta, noise}}(a.data(), b.data(), gravity.data(),
                                     grouped.data());
  Check((grouped - residual).norm() < 1e-12,
        "Navigation block grouping must preserve pose, velocity and bias "
        "semantics");
  SharedBiasResidual{{delta, noise}}(a.data(), b.data(), bias.data(),
                                     gravity.data(), grouped.data());
  Check((grouped - residual).norm() < 1e-12,
        "A shared raw-sensor bias must preserve the inertial measurement "
        "equations");
  pj[3] += .001;
  factor(pi.data(), vi.data(), bias.data(), pj.data(), vj.data(), bias.data(),
         gravity.data(), residual.data());
  Check(residual.norm() > 1,
        "A millimetre inconsistency must be observable by inertial factors");
  samples[5].timestamp += 30000000;
  bool rejected = false;
  try {
    Preintegrate(samples, noise, bias);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  Check(rejected, "IMU gaps cannot be silently integrated");
  std::vector<ImuSample> burst(3);
  burst[1].timestamp = 20060043;
  burst[2].timestamp = 20100217;
  rejected = false;
  try {
    TangentPreintegrate(burst, noise);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  Check(rejected, "unconfigured streams must keep the original gap threshold");
  burst[1].max_interval_ns = 20500000;
  Check(std::abs(Preintegrate(burst, noise).dt - .020100217) < 1e-12 &&
            std::abs(TangentPreintegrate(burst, noise).dt - .020100217) < 1e-12,
        "a bounded delivery jitter must preserve both sensor intervals");
}
// With zero specific force the continuous scalar velocity/bias covariance
// has a closed form. Recover it through the actual 15 residuals, including
// the sign of the conditional whitening rows.
void WalkCovariance() {
  const ImuNoise noise{.002, .01, .001, .03};
  for (auto integrate : {Preintegrate, keyframe::TangentPreintegrate}) {
    for (int n : {10, 200, 300}) {
      std::vector<ImuSample> packets(1);
      for (int k = 0; k < n; ++k)
        packets.push_back(
            {packets.back().timestamp + (k % 2 ? 3000000 : 7000000)});
      const auto d = integrate(packets, noise, inertial::Bias::Zero());
      const double t = n * .005;
      const double q = .03 * .03;
      for (bool fisher : {false, true}) {
        const InertialResidual factor{d, noise, fisher};
        Eigen::MatrixXd root(15, 15);
        for (int j = 0; j < 15; ++j) {
          double zero[6]{}, x[15]{};
          x[j] = 1e-6;
          double pose[6]{x[0], x[1], x[2], x[6], x[7], x[8]};
          factor(zero, zero, zero, pose, x + 3, x + 9, zero,
                 root.col(j).data());
        }
        const Eigen::MatrixXd inv = (root / 1e-6).inverse();
        const Eigen::MatrixXd p = inv * inv.transpose();
        Check(std::abs(p(3, 12) + q * t * t / 2) < 1e-11 &&
                  std::abs(p(0, 9) + 1e-6 * t * t / 2) < 1e-12,
              "Missing or reversed motion / bias walk correlation");
        Check(std::abs(p(12, 12) - q * t) < 1e-12 &&
                  std::abs(p(3, 3) - (.0001 * t + q * t * t * t / 3)) < 1e-11,
              "Wrong variable-step bias diffusion or double whitening");
      }
    }
  }
}
// A fixed exposure has the same uncertainty at 200 Hz and 1000 Hz.
// Test the actual preintegration root, including bias diffusion.
void SampleRateInvariance() {
  const ImuNoise noise{.002, .01, .001, .03};
  for (auto integrate : {Preintegrate, keyframe::TangentPreintegrate}) {
    for (const int hz : {200, 1000}) {
      for (const double t : {.05, 1.}) {
        std::vector<ImuSample> samples;
        for (int k = 0; k <= std::lround(hz * t); ++k)
          samples.push_back({1000000000LL * k / hz});
        const auto d = integrate(samples, noise, inertial::Bias::Zero());
        const Eigen::MatrixXd l = Eigen::MatrixXd(d.information).inverse();
        const Eigen::MatrixXd p = l * l.transpose();
        for (const int k : {0, 3}) {
          const double white = k == 0 ? noise.gyro : noise.acceleration;
          const double walk = k == 0 ? noise.gyro_walk : noise.acceleration_walk;
          const double bias = walk * walk * t;
          const double variance = white * white * t + bias * t * t / 3.;
          Check(std::abs(p(k, k) / variance - 1) < 1e-5 &&
                    std::abs(p(k + 9, k + 9) / bias - 1) < 1e-5,
                "IMU uncertainty depends on sample rate instead of duration");
        }
      }
    }
  }
}
// Sample interval mean white noise and Brownian increments independently.
// The reference integrator composes quaternions and never propagates a
// covariance. Check all cross terms after whitening in the tangent chart.
void RotatingWalkMonteCarlo() {
  const ImuNoise noise{.001, .01, .002, .02};
  constexpr int count = 2500;
  std::mt19937 generator(628);
  std::normal_distribution<double> gaussian;
  const auto draw = [&]() -> Vector3 {
    return {gaussian(generator), gaussian(generator), gaussian(generator)};
  };
  const Vector3 gyro(.65, -.4, .25), acc(1., .5, -9.);
  std::vector<ImuSample> packets;
  for (int i = 0; i <= 200; ++i) packets.push_back({i * 5000000LL, gyro, acc});
  const auto baseline = keyframe::TangentPreintegrate(packets, noise);
  Eigen::MatrixXd samples(15, count);
  constexpr double dt = .005;
  const double h = std::sqrt(dt);
  for (int trial = 0; trial < count; ++trial) {
    Vector3 bg = Vector3::Zero(), ba = bg, v = bg, p = bg;
    Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
    for (int step = 0; step < 200; ++step) {
      const Vector3 dg = noise.gyro_walk * h * draw();
      const Vector3 da = noise.acceleration_walk * h * draw();
      const Vector3 angle =
          dt * (gyro + bg + .5 * dg) + noise.gyro * h * draw();
      const Eigen::Quaterniond half(
          Eigen::AngleAxisd(angle.norm() / 2, angle.normalized()));
      const Vector3 dv = (q * half) * (dt * (acc + ba + .5 * da) +
                                       noise.acceleration * h * draw());
      p += dt * (v + .5 * dv);
      v += dv;
      q = q * half * half;
      bg += dg;
      ba += da;
    }
    const Eigen::AngleAxisd error(q.conjugate() * baseline.rotation);
    samples.col(trial) << error.axis() * error.angle(), baseline.velocity - v,
        baseline.position - p, bg, ba;
  }
  samples = (baseline.information * samples).eval();
  const Eigen::MatrixXd error =
      samples * samples.transpose() / count - Eigen::MatrixXd::Identity(15, 15);
  Check(error.cwiseAbs().maxCoeff() < .13 && error.norm() < .55,
        "Rotating IMU Monte Carlo errors are not jointly whitened");
}
void BodyCameraProjection() {
  const Camera camera{430, 440, 320, 240, .11};
  const Vector3 angle(.1, -.2, .3), position(1, -3, .5),
      camera_offset(.04, -.02, -.06);
  const Matrix3 world_from_body =
      Eigen::AngleAxisd(angle.norm(), angle.normalized()).toRotationMatrix();
  const Matrix3 rectified_from_body =
      (Eigen::AngleAxisd(.07, Vector3::UnitZ()) *
       Eigen::AngleAxisd(-.08, Vector3::UnitY()))
          .toRotationMatrix();
  const Vector3 local(.3, -.2, 4.2);
  const Vector3 world =
      position + world_from_body *
                     (camera_offset + rectified_from_body.transpose() * local);
  const double u = camera.fx * local.x() / local.z() + camera.cx;
  Observation feature{
      0, cv::Point2f(u, camera.fy * local.y() / local.z() + camera.cy),
      static_cast<float>(u - camera.fx * camera.baseline / local.z())};
  std::array<double, 15> state{};
  for (int k = 0; k < 3; ++k) {
    state[k] = angle[k];
    state[k + 3] = position[k];
  }
  Vector3 residual;
  NavigationReprojection{{camera, rectified_from_body, camera_offset, feature,
                          .5}}(state.data(), world.data(), residual.data());
  Check(residual.norm() < 1e-3,
        "Inertial body poses must project through the camera lever arm and "
        "rectification");
}
void PropagationUsesRawMotion() {
  const Vector3 angle(.1, -.2, .3), gravity(0, 0, -9.81),
      acceleration(.4, -.2, .1);
  inertial::State initial;
  initial.SetPose(
      Eigen::AngleAxisd(angle.norm(), angle.normalized()).toRotationMatrix(),
      Vector3(1, -2, .5));
  initial.Velocity() = Vector3(.2, -.1, .03);
  std::vector<ImuSample> samples;
  const Vector3 specific_force =
      initial.Rotation().transpose() * (acceleration - gravity);
  for (int i = 0; i <= 20; ++i)
    samples.push_back(
        {1000000000 + i * 5000000, Vector3::Zero(), specific_force});
  const ImuNoise noise{1.6968e-4, .002, 1.9393e-5, .003};
  const auto end =
      inertial::Propagate(initial, Preintegrate(samples, noise), gravity);
  samples.resize(11);
  const auto half =
      inertial::Propagate(initial, Preintegrate(samples, noise), gravity);
  const auto conditioned = inertial::Condition(half, end, initial, end, .5, .1);
  const Vector3 expected = initial.Position() + initial.Velocity() * .05 +
                           .5 * acceleration * .05 * .05;
  Check((conditioned.Position() - expected).norm() < 1e-12 &&
            (conditioned.Velocity() - initial.Velocity() - acceleration * .05)
                    .norm() < 1e-12,
        "Ordinary frames must follow measured inertial acceleration");
  Check(
      (conditioned.Position() - .5 * (initial.Position() + end.Position()))
              .norm() > 1e-5,
      "Raw-IMU propagation cannot be replaced by straight pose interpolation");
  auto target = end;
  target.SetPose(Eigen::AngleAxisd(.001, Vector3::UnitZ()).toRotationMatrix() *
                     end.Rotation(),
                 end.Position() + Vector3(.01, -.02, .03));
  target.Velocity() += Vector3(.02, -.01, .04);
  const auto boundary = inertial::Condition(end, end, initial, target, 1, .1);
  Check((boundary.Position() - target.Position()).norm() < 1e-12 &&
            (boundary.Velocity() - target.Velocity()).norm() < 1e-12 &&
            (boundary.Rotation() - target.Rotation()).norm() < 1e-12,
        "Estimated coarse endpoint constraints must preserve position, "
        "velocity and rotation continuity");
}
void NonCommutingCovariance(bool tangent) {
  const auto integrate = tangent ? keyframe::TangentPreintegrate : Preintegrate;
  const ImuNoise noise{.002, .03, 0, 0};  // Isolate white noise.
  const Vector3 omega(1, -.5, .8), acceleration(.4, .3, 9.81);
  const double dt = .005;
  std::vector<ImuSample> samples;
  for (int i = 0; i < 4; ++i)
    samples.push_back({1000000000 + i * 5000000, omega, acceleration});
  const auto original = integrate(samples, noise, inertial::Bias::Zero());
  Eigen::Matrix<double, 9, 18> jacobian;
  // Independent interval-averaged white-noise perturbations. Adjust the raw
  // endpoints recursively so exactly one interval mean changes at a time.
  constexpr double epsilon = 1e-5;
  for (int j = 0; j < 18; ++j) {
    auto perturbed = samples;
    Vector3 previous_gyro = Vector3::Zero(), previous_accel = Vector3::Zero();
    for (int i = 1; i < 4; ++i) {
      Vector3 gyro = Vector3::Zero(), accel = Vector3::Zero();
      if (i - 1 == j / 6) {
        if (j % 6 < 3)
          gyro[j % 6] = epsilon;
        else
          accel[j % 6 - 3] = epsilon;
      }
      previous_gyro = 2 * gyro - previous_gyro;
      previous_accel = 2 * accel - previous_accel;
      perturbed[i].gyro += previous_gyro;
      perturbed[i].acceleration += previous_accel;
    }
    const auto shifted = integrate(perturbed, noise, inertial::Bias::Zero());
    const Eigen::AngleAxisd rotation(original.rotation.conjugate() *
                                     shifted.rotation);
    jacobian.block<3, 1>(0, j) = rotation.axis() * rotation.angle() / epsilon;
    jacobian.block<3, 1>(3, j) =
        (shifted.velocity - original.velocity) / epsilon;
    jacobian.block<3, 1>(6, j) =
        (shifted.position - original.position) / epsilon;
  }
  Eigen::Matrix<double, 18, 1> variance;
  for (int j = 0; j < 18; ++j)
    variance[j] = std::pow(j % 6 < 3 ? noise.gyro : noise.acceleration, 2) / dt;
  Eigen::Matrix<double, 9, 9> expected =
      jacobian * variance.asDiagonal() * jacobian.transpose();
  expected.diagonal().array() += 1e-14;
  const Eigen::Matrix<double, 9, 9> inverse = original.information.topLeftCorner<9, 9>().inverse();
  const Eigen::Matrix<double, 9, 9> covariance = inverse * inverse.transpose();
  Check(
      (covariance - expected).norm() / expected.norm() < 1e-7,
      "Preintegration covariance must match noncommuting multi-step numerical "
      "noise propagation");
  const Eigen::Matrix<double, 6, 1> shift =
      (Eigen::Matrix<double, 6, 1>() << 2e-5, -1e-5, 3e-5, 0, 0, 0).finished();
  const auto shifted = integrate(samples, noise, shift);
  const Eigen::AngleAxisd rotation(original.rotation.conjugate() *
                                   shifted.rotation);
  Check((rotation.axis() * rotation.angle() -
         original.bias_jacobian.topRows<3>() * shift)
                .norm() < 1e-9,
        "Gyro bias Jacobian must preserve noncommuting rotation increments");
}
void StationaryRequiresVisualAndImuEvidence() {
  std::vector<keyframe::StereoFrame> frames(41);
  for (int i = 0; i < 41; ++i) {
    frames[i].timestamp = 1000000000LL + i * 50000000LL;
    for (int k = 0; k < 120; ++k)
      frames[i].observations.push_back(
          {k, cv::Point2f(30 + k % 12 * 50, 30 + k / 12 * 40), -1});
  }
  std::vector<ImuSample> samples;
  for (int i = 0; i <= 400; ++i)
    samples.push_back({1000000000LL + i * 5000000LL, Vector3(-.003, .021, .08),
                       Vector3(.3, -.2, 9.77)});
  keyframe::StationaryWindow result;
  Check(keyframe::StationaryEvidence(frames, samples, {640, 480}, result),
        "Stationary detection must tolerate a large raw gyro bias");
  auto near = frames;
  std::vector<ImuSample> low_rate;
  for (size_t i = 0; i < samples.size(); i += 2) low_rate.push_back(samples[i]);
  for (auto& f : near) f.observations.resize(60);
  Check(!keyframe::StationaryEvidence(near, low_rate, {640, 480}, result),
        "few far points alone cannot establish a stop");
  for (auto& f : near) f.ground_velocity = keyframe::GroundVelocity{{.003, -.002}, .03};
  Check(keyframe::StationaryEvidence(near, low_rate, {640, 480}, result),
        "confirmed lower-image stillness should supplement sparse mapped tracks");
  auto vibration = near;
  for (size_t i = 1; i < vibration.size(); ++i)
    for (auto& o : vibration[i].observations) o.pixel.x += i % 2 ? .24f : -.24f;
  Check(keyframe::StationaryEvidence(vibration, low_rate, {640, 480}, result),
        "subpixel vibration with a steady road must allow a stop");
  for (auto& f : vibration) f.ground_velocity->metres_per_second.x() = .015;
  Check(!keyframe::StationaryEvidence(vibration, low_rate, {640, 480}, result),
        "slow consistent creep must not be classified as vibration");
  auto creeping = frames;
  for (auto& f : creeping) f.ground_velocity = keyframe::GroundVelocity{{.015, 0.}, .03};
  Check(!keyframe::StationaryEvidence(creeping, low_rate, {640, 480}, result),
        "a stable distant background cannot override sustained near-ground movement");
  near[10].ground_velocity->metres_per_second.x() = .3;
  Check(!keyframe::StationaryEvidence(near, low_rate, {640, 480}, result),
        "moving ground must veto a stationary distant background");
  const Vector3 slow(.01, -.01, .01), moving_fast(.2, 0, 0);
  Check(result.AllowsZeroVelocity(result.gyro_mean, slow, slow) &&
            !result.AllowsZeroVelocity(result.gyro_mean, moving_fast, slow) &&
            !result.AllowsZeroVelocity(result.gyro_mean, slow, moving_fast) &&
            !result.AllowsZeroVelocity(result.gyro_mean, moving_fast, moving_fast) &&
            !result.AllowsZeroVelocity(Vector3::Zero(), slow, slow),
        "ZUPT must reject uniform motion, transitions and uncompensated turns");
  auto misaligned = samples;
  for (auto& sample : misaligned) sample.timestamp += 100000000;
  Check(!keyframe::StationaryEvidence(frames, misaligned, {640, 480}, result),
        "Stationary evidence must use the same image and IMU time interval");
  auto moving = frames;
  for (int i = 0; i < 41; ++i)
    for (auto& feature : moving[i].observations) feature.pixel.x += .02f * i;
  Check(!keyframe::StationaryEvidence(moving, samples, {640, 480}, result),
        "Low IMU variance cannot accept visual drift or constant rotation");
  moving = frames;
  for (auto& feature : moving[20].observations) feature.pixel.x += 1;
  Check(!keyframe::StationaryEvidence(moving, samples, {640, 480}, result),
        "Returning to the same image endpoint cannot hide intermediate motion");
  moving = frames;
  for (auto& frame : moving)
    for (auto& feature : frame.observations) feature.pixel.y *= .01f;
  Check(
      !keyframe::StationaryEvidence(moving, samples, {640, 480}, result),
      "A narrow strip of features cannot establish stationary spatial support");
  samples[100].timestamp += 30000000;
  Check(!keyframe::StationaryEvidence(frames, samples, {640, 480}, result),
        "Stationary detection must reject IMU gaps or unordered samples");
  std::array<double, 15> a{}, b{};
  a[0] = b[0] = .4;
  Vector3 residual;
  keyframe::StationaryRotation{}(a.data(), b.data(), residual.data());
  Check(residual.norm() < 1e-12,
        "An arbitrary stationary body rotation has zero residual");
  b[0] += .001;
  keyframe::StationaryRotation{}(a.data(), b.data(), residual.data());
  Check(std::abs(residual.norm() - 1) < 1e-10,
        "Angular motion must activate the stationary factor");
  a[6] = .02;
  keyframe::StationaryVelocity{}(a.data(), residual.data());
  Check(std::abs(residual.norm() - 1) < 1e-12, "Body velocity uses SI units");
}
}  // namespace
int main() {
  try {
    PreintegrationAndResidual();
    WalkCovariance();
    SampleRateInvariance();
    RotatingWalkMonteCarlo();
    BodyCameraProjection();
    PropagationUsesRawMotion();
    NonCommutingCovariance(false);
    NonCommutingCovariance(true);
    StationaryRequiresVisualAndImuEvidence();
    std::cout << "Raw IMU preintegration, covariance and body-frame residuals "
                 "passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
