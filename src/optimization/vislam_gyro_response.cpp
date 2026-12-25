#include "vislam_gyro_response.h"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <fstream>
#include <iomanip>

#include "tiger_vslam/inertial_residuals.h"

namespace keyframe::inertial {
namespace {
template <int N>
struct ResponsePrior {
  double sigma;
  template <class T>
  bool operator()(const T* x, T* residual) const {
    for (int i = 0; i < N; ++i) residual[i] = x[i] / T(sigma);
    return true;
  }
};

template <int N>
struct ResponseEdge {
  InertialResidual factor;
  Eigen::Matrix<double, N, 1> origin;
  Eigen::Matrix<double, 9, N> jacobian;

  template <class T>
  bool operator()(const T* a, const T* va, const T* b, const T* vb, const T* g,
                  const T* response, T* residual) const {
    Eigen::Matrix<T, N, 1> change;
    for (int i = 0; i < N; ++i) change[i] = response[i] - T(origin[i]);
    const Eigen::Matrix<T, 9, 1> correction =
        jacobian.template cast<T>() * change;
    return factor(a, va, va + 3, b, vb, vb + 3, g, residual, correction.data());
  }
};
double Excitation(const std::vector<StereoFrame>& frames,
                  const std::vector<State>& states, int min_count,
                  double min_duration) {
  // Estimate the spread of measured rotations, ignoring unobserved slots.
  // A constant rate is hard to separate from bias. A one-axis sweep leaves
  // two columns of M unconstrained. Bound the influence of isolated jumps.
  Matrix3 scatter = Matrix3::Zero();
  Vector3 mean = Vector3::Zero();
  int count = 0;
  double duration = 0.;
  for (size_t i = 1; i < frames.size(); ++i) {
    if (frames[i - 1].observations.size() < 20 ||
        frames[i].observations.size() < 20)
      continue;
    const double dt = (frames[i].timestamp - frames[i - 1].timestamp) * 1.e-9;
    if (dt < .05 || dt > .6) continue;
    const Eigen::AngleAxisd step(states.at(i - 1).Rotation().transpose() *
                                 states.at(i).Rotation());
    const Vector3 w = step.axis() * std::min(step.angle() / dt, 1.);
    const Vector3 centered = w - mean;
    mean += centered / ++count;
    scatter.noalias() += centered * (w - mean).transpose();
    duration += dt;
  }
  if (count < min_count || duration < min_duration) return 0.;
  const Eigen::SelfAdjointEigenSolver<Matrix3> eig(scatter / count,
                                                   Eigen::EigenvaluesOnly);
  if (eig.info() != Eigen::Success) return 0.;
  return std::sqrt(std::max(0., eig.eigenvalues().minCoeff()));
}
}  // namespace

Matrix3 GyroResponseFit::Matrix() const {
  return Matrix3::Identity() +
         Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
             error.data());
}

void GyroResponseFit::Initialize(double prior,
                                 const std::vector<StereoFrame>& frames,
                                 const std::vector<State>& states) {
  *this = GyroResponseFit{};
  if (prior <= 0.) return;
  excitation = Excitation(frames, states, 60, 10.);
  if (excitation >= .03) sigma = prior;
}

void GyroResponseFit::AddPrior(ceres::Problem& problem) {
  if (!Active()) return;
  problem.AddResidualBlock(
      new ceres::AutoDiffCostFunction<ResponsePrior<9>, 9, 9>(
          new ResponsePrior<9>{sigma}),
      nullptr, error.data());
  for (int i = 0; i < 9; ++i) {
    problem.SetParameterLowerBound(error.data(), i, -3. * sigma);
    problem.SetParameterUpperBound(error.data(), i, 3. * sigma);
  }
}

ceres::CostFunction* GyroResponseFit::Motion(
    const Preintegration& delta, const ImuNoise& noise,
    const GyroResponseJacobian& jacobian) const {
  return new ceres::AutoDiffCostFunction<ResponseEdge<9>, 15, 6, 9, 6, 9, 3, 9>(
      new ResponseEdge<9>{{delta, noise, true}, error, jacobian});
}

void GyroResponseFit::Write(const std::filesystem::path& path) const {
  std::ofstream out(path);
  out << "active,excitation_rad_s,prior_sigma,bound_hits,"
         "m00,m01,m02,m10,m11,m12,m20,m21,m22\n";
  const auto matrix = Matrix();
  const int hits =
      Active() ? (error.cwiseAbs().array() >= 2.999 * sigma).count() : 0;
  out << std::setprecision(16) << int(Active()) << ',' << excitation << ','
      << sigma << ',' << hits;
  for (int k = 0; k < 9; ++k) out << ',' << matrix(k / 3, k % 3);
  out << '\n';
  out.close();
  if (!out) throw std::runtime_error("Failed writing gyro calibration");
}

void GyroRotationFit::Initialize(double prior,
                                 const std::vector<StereoFrame>& frames,
                                 const std::vector<State>& states) {
  *this = GyroRotationFit{};
  if (prior <= 0.) return;
  excitation = Excitation(frames, states, 32, 8.);
  if (excitation >= .07) sigma = prior;
}

void GyroRotationFit::AddPrior(ceres::Problem& problem) {
  if (!Active()) return;
  problem.AddResidualBlock(
      new ceres::AutoDiffCostFunction<ResponsePrior<3>, 3, 3>(
          new ResponsePrior<3>{sigma}),
      nullptr, angle.data());
  for (int k = 0; k < 3; ++k) {
    problem.SetParameterLowerBound(angle.data(), k, -3. * sigma);
    problem.SetParameterUpperBound(angle.data(), k, 3. * sigma);
  }
}

ceres::CostFunction* GyroRotationFit::Motion(
    const Preintegration& delta, const ImuNoise& noise,
    const GyroResponseJacobian& jacobian) const {
  // One trial at the identity. For row-major M = I + [angle]x the
  // derivative w.r.t. angle.x is d/dM21 - d/dM12, and cyclically.
  Eigen::Matrix<double, 9, 3> rotation;
  rotation.col(0) = jacobian.col(7) - jacobian.col(5);
  rotation.col(1) = jacobian.col(2) - jacobian.col(6);
  rotation.col(2) = jacobian.col(3) - jacobian.col(1);
  return new ceres::AutoDiffCostFunction<ResponseEdge<3>, 15, 6, 9, 6, 9, 3, 3>(
      new ResponseEdge<3>{{delta, noise, true}, Vector3::Zero(), rotation});
}

bool GyroRotationCalibration::Due(int64_t timestamp) const {
  return !locked_ && (estimates_.empty() ||
                      timestamp - estimates_.back().first >= kProbeInterval);
}

void GyroRotationCalibration::Observe(int64_t timestamp,
                                      const GyroRotationFit& fit) {
  if (!Due(timestamp) || !fit.Active()) return;
  if (!fit.angle.allFinite() || fit.angle.norm() >= 2.99 * fit.sigma) {
    estimates_.clear();
    return;
  }
  while (!estimates_.empty() &&
         (timestamp - estimates_.front().first > 5000000000LL ||
          estimates_.size() >= 3))
    estimates_.pop_front();
  estimates_.emplace_back(timestamp, fit.angle);
  if (estimates_.size() < 3) return;
  Vector3 mean = Vector3::Zero();
  for (const auto& e : estimates_) mean += e.second;
  mean /= estimates_.size();
  // Require a resolvable signal and agreement across moved windows.
  // An axis with small but consistent amplitude can simply use the factory
  // calibration. Avoid accepting solutions pinned to a parameter limit.
  const double norm = mean.norm();
  if (norm < .0015) return;
  for (const auto& e : estimates_)
    if ((e.second - mean).norm() > std::min(.0015, .5 * norm)) return;
  angle_ = mean;
  response_ = Eigen::AngleAxisd(norm, mean / norm).toRotationMatrix();
  locked_ = true;
}
}  // namespace keyframe::inertial
