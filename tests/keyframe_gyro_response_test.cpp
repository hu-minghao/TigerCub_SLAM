#include <Eigen/LU>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "../src/optimization/vislam_gyro_response.h"

namespace {
using keyframe::ImuNoise;
using keyframe::ImuSample;
using keyframe::Matrix3;
using keyframe::Preintegrate;
using keyframe::Vector3;
namespace inertial = keyframe::inertial;

void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void GyroResponseDerivative(keyframe::PreintegrationMethod method, bool fast) {
  const ImuNoise noise{1.7e-4, .002, 2.e-5, .003};
  Eigen::Matrix<double, 6, 1> bias;
  bias << .01, -.02, .07, .03, .14, .08;
  std::vector<ImuSample> samples;
  for (int i = 0; i <= 80; ++i) {
    const double t = i * .04;
    samples.push_back(
        {int64_t(i) * 5000000,
         Vector3(.9 * std::cos(t), -.6 * std::sin(2. * t), fast ? 9. : .3 * t),
         Vector3(.5 * t, std::sin(t), -9.8 + .1 * t)});
  }
  Matrix3 m;
  m << .998, .003, -.001, -.002, 1.001, .002, -.001, .003, 1.002;
  keyframe::GyroResponseJacobian jacobian;
  const auto d = keyframe::PreintegrateWithGyroResponse(samples, noise, bias,
                                                        method, m, &jacobian);
  const auto difference = [](const keyframe::Preintegration& a,
                             const keyframe::Preintegration& b) {
    Eigen::Matrix<double, 9, 1> diff;
    const Eigen::AngleAxisd angle(a.rotation.conjugate() * b.rotation);
    diff << angle.angle() * angle.axis(), b.velocity - a.velocity,
        b.position - a.position;
    return diff;
  };
  // Independent reference using corrected raw samples. Applying M before
  // subtracting bias would leave a spurious constant rotation here.
  auto corrected = samples;
  for (auto& q : corrected)
    q.gyro = (m * (q.gyro - bias.head<3>()) + bias.head<3>()).eval();
  const auto integrate = method == keyframe::PreintegrationMethod::kTangent
                             ? keyframe::TangentPreintegrate
                             : Preintegrate;
  const auto reference = integrate(corrected, noise, bias);
  Check(difference(reference, d).norm() < 1.e-11,
        "Gyro response belongs after subtracting gyro bias");
  const auto unchanged = keyframe::PreintegrateWithGyroResponse(
      samples, noise, bias, method, Matrix3::Identity());
  const auto nominal = integrate(samples, noise, bias);
  Check(difference(nominal, unchanged).norm() < 1.e-12 &&
            (nominal.information - unchanged.information).norm() < 1.e-8,
        "Identity response must preserve the original motion and covariance");
  constexpr double eps = 1.e-6;
  for (int i = 0; i < 15; ++i) {
    Matrix3 left = m, right = m;
    auto low = bias, high = bias;
    if (i < 9) {
      left(i / 3, i % 3) -= eps;
      right(i / 3, i % 3) += eps;
    } else {
      low[i - 9] -= eps;
      high[i - 9] += eps;
    }
    const auto a = keyframe::PreintegrateWithGyroResponse(samples, noise, low,
                                                          method, left);
    const auto b = keyframe::PreintegrateWithGyroResponse(samples, noise, high,
                                                          method, right);
    Eigen::Matrix<double, 9, 1> analytic;
    if (i < 9)
      analytic = jacobian.col(i);
    else
      analytic = d.bias_jacobian.col(i - 9);
    Check((difference(a, b) / (2. * eps) - analytic).norm() < 5.e-7,
          "Calibrated gyro and bias Jacobians must include force coupling");
  }
  // With zero true motion the variance of the angular increment has
  // closed form, including correlated axes and the integrated bias walk.
  for (auto& q : samples) {
    q.gyro = bias.head<3>();
    q.acceleration = bias.tail<3>();
  }
  const auto still = keyframe::PreintegrateWithGyroResponse(
      samples, noise, bias, method, m, &jacobian);
  const Matrix3 l = still.information.topLeftCorner<3, 3>().inverse();
  const double dt = still.dt;
  const Matrix3 expected =
      (noise.gyro * noise.gyro * dt +
       noise.gyro_walk * noise.gyro_walk * dt * dt * dt / 3.) *
          m * m.transpose() +
      1.e-14 * Matrix3::Identity();
  Check(
      jacobian.isZero(1.e-14) && (l * l.transpose() - expected).norm() < 1.e-16,
      "Gyro response must transform white noise and bias walk together");
}

void FitExcitedMotion() {
  constexpr auto method = keyframe::PreintegrationMethod::kTangent;
  const ImuNoise noise{2.e-5, .002, 2.e-6, .003};
  const size_t count = 121;
  std::vector<inertial::State> states(count), single_axis(count);
  std::vector<keyframe::StereoFrame> frames(count);
  std::vector<std::vector<ImuSample>> samples(count);
  Matrix3 expected;
  expected << .999, .0003, -.0005, -.0006, 1.0008, .0002, -.0007, .0004, 1.0011;
  Vector3 gravity(0., 0., 9.81);
  inertial::Bias bias;
  bias << .01, -.02, .07, .03, .14, .08;
  states.front().BiasValues() = bias;
  for (size_t i = 0; i < count; ++i) {
    auto& frame = frames[i];
    frame.timestamp = static_cast<int64_t>(i) * 200000000;
    frame.observations.resize(36);
    single_axis[i].SetPose(
        Eigen::AngleAxisd(.7 * std::sin(.15 * i), Vector3::UnitZ())
            .toRotationMatrix(),
        Vector3::Zero());
    if (!i) continue;
    for (int j = 0; j <= 40; ++j) {
      const int64_t t = frames[i - 1].timestamp + j * 5000000;
      const double s = t * 1.e-9;
      const Vector3 w{.5 * std::sin(s), .65 * std::cos(1.7 * s),
                      .6 * std::sin(1.25 * s)};
      const Vector3 a{std::cos(3. * s), .2 * std::sin(s), -9.81};
      samples[i].push_back({t, w + bias.head<3>(), a + bias.tail<3>()});
    }
    const auto d = keyframe::PreintegrateWithGyroResponse(
        samples[i], noise, bias, method, expected);
    states[i] = inertial::Propagate(states[i - 1], d, gravity);
  }

  inertial::GyroResponseFit fit;
  fit.Initialize(.001, frames, single_axis);
  Check(!fit.Active(), "One-axis motion cannot calibrate the response matrix");
  fit.Initialize(0., frames, states);
  Check(!fit.Active(), "Disabled calibration must respect the sensor model");
  fit.Initialize(.001, frames, states);
  Check(fit.Active(), "Sustained multi-axis excitation must allow calibration");
  // Condition on known navigation states to isolate the shared gyro block.
  // Rebuilding at the new origin must preserve the second linearization.
  for (int pass = 0; pass < 2; ++pass) {
    ceres::Problem problem;
    fit.AddPrior(problem);
    for (size_t i = 1; i < count; ++i) {
      keyframe::GyroResponseJacobian j;
      const auto d = keyframe::PreintegrateWithGyroResponse(
          samples[i], noise, bias, method, fit.Matrix(), &j);
      double* a = states[i - 1].pose.data();
      double* b = states[i].pose.data();
      problem.AddResidualBlock(fit.Motion(d, noise, j), nullptr, a, a + 6, b,
                               b + 6, gravity.data(), fit.error.data());
      for (double* p : {a, a + 6, b, b + 6, gravity.data()})
        problem.SetParameterBlockConstant(p);
    }
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR;
    ceres::Solver::Summary result;
    ceres::Solve(options, &problem, &result);
    Check(result.IsSolutionUsable() && (expected - fit.Matrix()).norm() < 1.e-5,
          "The calibrated factor must recover known scale and off-axis terms");
  }
  const Vector3 angle(-.004, .0008, -.0013);
  expected =
      Eigen::AngleAxisd(angle.norm(), angle.normalized()).toRotationMatrix();
  for (size_t i = 1; i < count; ++i) {
    const auto d = keyframe::PreintegrateWithGyroResponse(
        samples[i], noise, bias, method, expected);
    states[i] = inertial::Propagate(states[i - 1], d, gravity);
  }
  inertial::GyroRotationFit probe;
  probe.Initialize(.002, frames, single_axis);
  Check(!probe.Active(),
        "Degenerate rotation passed the online excitation gate");
  probe.Initialize(.002, frames, states);
  Check(probe.Active(), "Excited motion must enable the rotation probe");
  ceres::Problem problem;
  probe.AddPrior(problem);
  for (size_t i = 1; i < count; ++i) {
    keyframe::GyroResponseJacobian j;
    const auto delta = keyframe::PreintegrateWithGyroResponse(
        samples[i], noise, bias, method, Matrix3::Identity(), &j);
    double* a = states[i - 1].pose.data();
    double* b = states[i].pose.data();
    problem.AddResidualBlock(probe.Motion(delta, noise, j), nullptr, a, a + 6,
                             b, b + 6, gravity.data(), probe.angle.data());
    for (double* p : {a, a + 6, b, b + 6, gravity.data()})
      problem.SetParameterBlockConstant(p);
  }
  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_QR;
  ceres::Solver::Summary result;
  ceres::Solve(options, &problem, &result);
  Check(result.IsSolutionUsable() && (probe.angle - angle).norm() < 2.e-5,
        "Wrong response-to-rotation chain rule or axis convention");
  inertial::GyroRotationCalibration calibration;
  constexpr int64_t sec = 1000000000;
  calibration.Observe(0, probe);
  calibration.Observe(sec / 3, probe);
  calibration.Observe(sec / 2, probe);
  calibration.Observe(7 * sec, probe);
  calibration.Observe(8 * sec, probe);
  Check(!calibration.Locked() && calibration.Response().isIdentity(),
        "Too close or stale measurements locked the gyro axes");
  auto wrong = probe;
  wrong.angle = -probe.angle;
  calibration.Observe(9 * sec, wrong);
  Check(!calibration.Locked(), "Inconsistent estimates locked the gyro axes");
  for (int i = 10; i <= 12; ++i) calibration.Observe(i * sec, probe);
  Check(calibration.Locked() && !calibration.Due(13 * sec) &&
            (calibration.Response() - expected).norm() < 3.e-5,
        "Three consistent gyro estimates did not install a proper rotation");
  Check(calibration.ActiveAt(12 * sec, false) &&
            !calibration.ActiveAt(12 * sec + sec / 2, true) &&
            !calibration.ActiveAt(12 * sec + 3 * sec / 4, true) &&
            calibration.ActiveAt(13 * sec, true) &&
            calibration.ActiveAt(17 * sec, true),
        "A late calibration must take effect on a sensor-time boundary");
  const Matrix3 installed = calibration.Response();
  calibration.Observe(13 * sec, wrong);
  Check(installed == calibration.Response(), "A locked rotation changed");
  inertial::GyroRotationCalibration invalid;
  wrong.angle = Vector3(.006, 0., 0.);
  for (int i = 0; i < 4; ++i) invalid.Observe(i * sec, wrong);
  Check(!invalid.Locked(), "A bound hit must not lock");
  for (auto& f : frames) f.observations.clear();
  probe.Initialize(.002, frames, states);
  Check(!probe.Active(), "An IMU-only span must not estimate an axis rotation");
  fit.Initialize(.001, frames, states);
  Check(!fit.Active() && fit.Matrix().isIdentity(),
        "An IMU-only span must not calibrate against its own prediction");
}
}  // namespace

int main() {
  try {
    GyroResponseDerivative(keyframe::PreintegrationMethod::kMidpoint, false);
    GyroResponseDerivative(keyframe::PreintegrationMethod::kTangent, false);
    GyroResponseDerivative(keyframe::PreintegrationMethod::kTangent, true);
    FitExcitedMotion();
    std::cout << "Gyroscope response, gating and covariance passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
