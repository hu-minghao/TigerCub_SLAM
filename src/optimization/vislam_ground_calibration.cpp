#include "vislam_ground_calibration.h"

#include <algorithm>
#include <cmath>
#include <Eigen/Cholesky>

namespace keyframe::inertial {
namespace {
constexpr int kLag = 6;        // Seconds between the three velocity estimates.
constexpr int kAverage = 2;    // Average over adjacent one-second blocks.
constexpr double kSigma = .10; // m/s, robust threshold on the velocity difference.
}  // namespace

void GroundCalibration::Observe(int64_t t0, int64_t t1, const Preintegration& edge,
                                const Vector3& lever_speed,
                                const std::optional<Eigen::Vector2d>& optical, double initial) {
  if (blocks_.empty() || end_ != t0) {
    // A lost image can also mean missing inertial coverage. Never construct
    // an equation across this break. Completed equations remain usable.
    blocks_.clear();
    blocks_.emplace_back();
    rotation_.setIdentity();
    impulse_.setZero();
    bias_.setZero();
    first_ = start_ = t0;
  }
  end_ = t1;
  const double t = (t0 - start_) * 1.e-9 + .5 * edge.dt;
  if (t >= 1.) {
    Retire(initial);
    blocks_.emplace_back();
    start_ += 1000000000;
  }
  if (optical) {
    auto& b = blocks_.back();
    b.dt += edge.dt;
    b.time += edge.dt * ((t0 - first_) * 1.e-9 + .5 * edge.dt);
    // v0 + g*t + integral(R*a) - integral(R)*ba + lever = height * flow.
    // h multiplies the de-rotated camera flow, never the IMU-camera lever.
    b.integral.col(0) += edge.dt * rotation_.topLeftCorner<2, 2>() * *optical;
    b.integral.col(1) += edge.dt * (impulse_ + rotation_ *
        (edge.position / edge.dt + lever_speed)).head<2>();
    b.integral.rightCols<3>() += edge.dt * (bias_ + .5 * edge.dt * rotation_).topRows<2>();
  }
  impulse_ += rotation_ * edge.velocity;
  const Matrix3 next = rotation_ * edge.rotation.toRotationMatrix();
  bias_ += .5 * edge.dt * (rotation_ + next);
  rotation_ = next;
}

void GroundCalibration::Retire(double initial) {
  if (blocks_.size() < 2 * kLag + kAverage) return;
  // Average only valid samples. Use their actual time centroids so that a
  // missing optical measurement does not leave a gravity term in the fit.
  Block sample[3];
  for (int k = 0; k < 3; ++k) {
    for (int j = 0; j < kAverage; ++j) {
      const auto& m = blocks_[k * kLag + j];
      sample[k].dt += m.dt;
      sample[k].time += m.time;
      sample[k].integral += m.integral;
    }
  }
  blocks_.pop_front();
  for (auto& x : sample) {
    if (x.dt < .7 * kAverage) return;
    x.time /= x.dt;
    x.integral /= x.dt;
  }
  // Eliminate initial velocity and the unknown constant gravity by
  // subtracting the interpolation of both outer samples from the middle.
  const double f = (sample[1].time - sample[0].time) / (sample[2].time - sample[0].time);
  equations_.push_back(2. * ((1. - f) * sample[0].integral +
                              f * sample[2].integral - sample[1].integral));
  if (equations_.size() > 180) equations_.pop_front();
  if (equations_.size() >= 12) Solve(initial);
}

void GroundCalibration::Solve(double initial) {
  // Estimate height and the residual accelerometer bias together. Keep
  // vertical bias regularized on nearly planar trajectories.
  Eigen::Vector4d fit(initial, 0., 0., 0.);
  double variance = 0.;
  int inliers = 0;
  for (int iter = 0; iter < 5; ++iter) {
    Eigen::Matrix4d normal = Eigen::Vector4d(0., 1., 1., 3.).asDiagonal();
    Eigen::Vector4d rhs = Eigen::Vector4d::Zero();
    inliers = 0;
    for (const auto& e : equations_) {
      Eigen::Matrix<double, 2, 4> design;
      design << e.col(0), e.rightCols<3>();
      const double error = (design * fit - e.col(1)).norm();
      if (error <= 1.5 * kSigma) ++inliers;
      const double w = kSigma / std::max(kSigma, error);
      normal.noalias() += w * design.transpose() * design;
      rhs.noalias() += w * design.transpose() * e.col(1);
    }
    const auto ldlt = normal.ldlt();
    if (ldlt.info() != Eigen::Success || ldlt.vectorD().minCoeff() < 1.e-8) return;
    fit = ldlt.solve(rhs);
    // Adjacent equations share optical and inertial data. Inflate the
    // uncertainty by the lag before testing for usable scale excitation.
    variance = ldlt.solve(Eigen::Vector4d::UnitX())[0] * kSigma * kSigma * kLag;
  }
  if (!fit.allFinite() || !(variance > 0. && variance < std::pow(.06 * initial, 2)) ||
      fit.tail<3>().norm() > .2 || std::abs(fit[0] / initial - 1.) > .15 ||
      inliers < .7 * equations_.size()) return;
  accepted_.push_back(fit[0]);
  if (accepted_.size() < 5) return;
  if (accepted_.size() > 5) accepted_.pop_front();
  auto sorted = accepted_;
  std::sort(sorted.begin(), sorted.end());
  if (sorted.back() - sorted.front() < .035 * initial) height_ = sorted[2];
}
}  // namespace keyframe::inertial
