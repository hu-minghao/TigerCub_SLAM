#include <Eigen/Cholesky>
#include <cmath>
#include <stdexcept>

#include "tiger_vslam/imu.h"

namespace keyframe {
namespace {
Matrix3 Skew(const Vector3& v) {
  Matrix3 result;
  result << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return result;
}
Eigen::Quaterniond Exp(const Vector3& v) {
  const double angle = v.norm();
  return angle < 1e-12
             ? Eigen::Quaterniond(1, v.x() * .5, v.y() * .5, v.z() * .5)
                   .normalized()
             : Eigen::Quaterniond(Eigen::AngleAxisd(angle, v / angle));
}
Matrix3 RightJacobian(const Vector3& v) {
  const double theta = v.norm();
  const Matrix3 skew = Skew(v);
  if (theta < 1e-5) return Matrix3::Identity() - .5 * skew + skew * skew / 6;
  return Matrix3::Identity() - (1 - std::cos(theta)) / (theta * theta) * skew +
         (theta - std::sin(theta)) / (theta * theta * theta) * skew * skew;
}
using Joint = Eigen::Matrix<double, 15, 15>;
using Motion = Eigen::Matrix<double, 9, 9>;
using Input = Eigen::Matrix<double, 9, 6>;

// Error = true increment minus the prediction made with the initial bias.
// Within a step, the Brownian bias average has variance q*h/3 and
// covariance q*h/2 with the terminal walk. This also handles partial steps
// at camera boundaries. White-noise densities describe interval averages.
void Advance(Joint& p, const Motion& f, const Input& g, const ImuNoise& noise,
             double dt) {
  Eigen::Matrix<double, 6, 1> white, walk;
  white.head<3>().setConstant(noise.gyro * noise.gyro / dt);
  white.tail<3>().setConstant(noise.acceleration * noise.acceleration / dt);
  walk.head<3>().setConstant(noise.gyro_walk * noise.gyro_walk * dt);
  walk.tail<3>().setConstant(noise.acceleration_walk * noise.acceleration_walk *
                             dt);

  // Block form of F=[f,-g;0,I]. Bias covariance stays diagonal.
  const Input cross = f * p.topRightCorner<9, 6>();
  const Input half = cross - g * (.5 * p.diagonal().tail<6>()).asDiagonal();
  Motion next = f * p.topLeftCorner<9, 9>() * f.transpose();
  next.noalias() -= half * g.transpose();
  next.noalias() -= g * half.transpose();
  next.noalias() += g * (white + walk / 3).asDiagonal() * g.transpose();
  p.topLeftCorner<9, 9>() = next;
  p.topRightCorner<9, 6>() =
      cross - g * (p.diagonal().tail<6>() + .5 * walk).asDiagonal();
  p.bottomLeftCorner<6, 9>() = p.topRightCorner<9, 6>().transpose();
  p.diagonal().tail<6>() += walk;
}

void Whiten(Joint& p, Preintegration& result) {
  // A single interval has a rank-deficient position/velocity block.
  p.diagonal().head<9>().array() += 1e-14;
  p.diagonal().tail<6>().array() += 1e-22;
  Eigen::LLT<Joint> llt(p);
  if (!p.allFinite() || llt.info() != Eigen::Success)
    throw std::runtime_error("Invalid IMU covariance");
  result.information = llt.matrixL().solve(Joint::Identity());
}

// G differentiates the discrete step with respect to calibrated omega.
// Each row of M sees the same uncorrected sample (gyro - bg). Transform
// G to the input axes only *after* updating the response derivative.
void ApplyResponse(const Matrix3& response, const Vector3& rate,
                   const Motion& f, Input& g, GyroResponseJacobian* jacobian) {
  if (jacobian) {
    *jacobian = (f * *jacobian).eval();
    for (int k = 0; k < 3; ++k)
      jacobian->middleCols<3>(3 * k).noalias() += g.col(k) * rate.transpose();
  }
  g.leftCols<3>() = (g.leftCols<3>() * response).eval();
}

Preintegration Integrate(const std::vector<ImuSample>& samples,
                         const ImuNoise& noise,
                         const Eigen::Matrix<double, 6, 1>& bias,
                         bool covariance, const Matrix3* response = nullptr,
                         GyroResponseJacobian* jacobian = nullptr) {
  if (jacobian) jacobian->setZero();
  if (samples.size() < 2)
    throw std::runtime_error("Insufficient preintegration samples");
  Preintegration result;
  result.bias = bias;
  Joint p = Joint::Zero();
  for (size_t i = 1; i < samples.size(); ++i) {
    const double dt = (samples[i].timestamp - samples[i - 1].timestamp) * 1e-9;
    if (!samples[i].Follows(samples[i - 1].timestamp))
      throw std::runtime_error("IMU gap or unordered preintegration samples");
    const Vector3 rate =
        .5 * (samples[i - 1].gyro + samples[i].gyro) - bias.head<3>();
    const Vector3 gyro = response ? *response * rate : rate;
    const Vector3 acceleration =
        .5 * (samples[i - 1].acceleration + samples[i].acceleration) -
        bias.tail<3>();
    const Matrix3 r =
        (result.rotation * Exp(gyro * (.5 * dt))).toRotationMatrix();
    if (covariance) {
      Eigen::Matrix<double, 9, 9> f = Eigen::Matrix<double, 9, 9>::Identity();
      f.block<3, 3>(0, 0) = Exp(-gyro * dt).toRotationMatrix();
      const Matrix3 midpoint_transport =
          Exp(-gyro * (.5 * dt)).toRotationMatrix();
      const Matrix3 midpoint_jacobian = RightJacobian(gyro * (.5 * dt));
      f.block<3, 3>(3, 0) = -r * Skew(acceleration) * midpoint_transport * dt;
      f.block<3, 3>(6, 0) =
          -.5 * r * Skew(acceleration) * midpoint_transport * dt * dt;
      f.block<3, 3>(6, 3) = Matrix3::Identity() * dt;
      Eigen::Matrix<double, 9, 6> g = Eigen::Matrix<double, 9, 6>::Zero();
      g.block<3, 3>(0, 0) = RightJacobian(gyro * dt) * dt;
      g.block<3, 3>(3, 0) =
          -.5 * r * Skew(acceleration) * midpoint_jacobian * dt * dt;
      g.block<3, 3>(6, 0) =
          -.25 * r * Skew(acceleration) * midpoint_jacobian * dt * dt * dt;
      g.block<3, 3>(3, 3) = r * dt;
      g.block<3, 3>(6, 3) = .5 * r * dt * dt;
      if (response) {
        ApplyResponse(*response, rate, f, g, jacobian);
        result.bias_jacobian = (f * result.bias_jacobian - g).eval();
      }
      Advance(p, f, g, noise, dt);
    }
    result.position += result.velocity * dt + .5 * r * acceleration * dt * dt;
    result.velocity += r * acceleration * dt;
    result.rotation = (result.rotation * Exp(gyro * dt)).normalized();
    result.dt += dt;
  }
  if (covariance) Whiten(p, result);
  return result;
}
}  // namespace
Preintegration Preintegrate(const std::vector<ImuSample>& samples,
                            const ImuNoise& noise,
                            const Eigen::Matrix<double, 6, 1>& bias) {
  auto result = Integrate(samples, noise, bias, true);
  constexpr double epsilon = 1e-5;
  for (int k = 0; k < 6; ++k) {
    auto shifted = bias;
    shifted[k] += epsilon;
    const auto perturbed = Integrate(samples, noise, shifted, false);
    const Eigen::AngleAxisd rotation(result.rotation.conjugate() *
                                     perturbed.rotation);
    result.bias_jacobian.block<3, 1>(0, k) =
        rotation.axis() * rotation.angle() / epsilon;
    result.bias_jacobian.block<3, 1>(3, k) =
        (perturbed.velocity - result.velocity) / epsilon;
    result.bias_jacobian.block<3, 1>(6, k) =
        (perturbed.position - result.position) / epsilon;
  }
  return result;
}

namespace {
Preintegration Tangent(const std::vector<ImuSample>& samples,
                       const ImuNoise& noise,
                       const Eigen::Matrix<double, 6, 1>& bias,
                       const Matrix3* response, GyroResponseJacobian* jacobian) {
  if (jacobian) jacobian->setZero();
  if (samples.size() < 2) throw std::runtime_error("Insufficient IMU samples");
  Preintegration result;
  result.bias = bias;
  Vector3 theta = Vector3::Zero();
  Joint p = Joint::Zero();
  for (size_t i = 1; i < samples.size(); ++i) {
    const double dt = (samples[i].timestamp - samples[i - 1].timestamp) * 1e-9;
    if (!samples[i].Follows(samples[i - 1].timestamp))
      throw std::runtime_error("IMU gap or unordered samples");
    const Vector3 rate =
        .5 * (samples[i].gyro + samples[i - 1].gyro) - bias.head<3>();
    const Vector3 w = response ? *response * rate : rate;
    const Vector3 a =
        .5 * (samples[i].acceleration + samples[i - 1].acceleration) -
        bias.tail<3>();
    // Integrate rotation coordinates in the initial tangent chart:
    // theta_dot = Jr(theta)^-1 w. Differentiate the same discrete update
    // for the process covariance and both bias Jacobians.
    const double t = theta.norm();
    const Matrix3 h = Skew(theta);
    double c = 1. / 12 + t * t / 720;
    double dc_over_t = 1. / 360 + t * t / 7560;
    if (t > .01) {
      const double half = .5 * t;
      const double cot = 1 / std::tan(half);
      c = (1 - half * cot) / (t * t);
      dc_over_t = (half * half * (1 + cot * cot) - half * cot - 2 * t * t * c) /
                  (t * t * t * t);
    }
    const Matrix3 inverse = Matrix3::Identity() + .5 * h + c * h * h;
    const Matrix3 derivative = -.5 * Skew(w) - c * (Skew(h * w) + h * Skew(w)) +
                               dc_over_t * (h * h * w) * theta.transpose();
    // Evaluate specific force at the same instant as the averaged samples.
    // Include the half-step gyro contribution in both F and G.
    const Vector3 half_step = (.5 * dt) * w;
    const Matrix3 half_rotation = Exp(half_step).toRotationMatrix();
    const Matrix3 r = Exp(theta).toRotationMatrix() * half_rotation;
    const Matrix3 da =
        -r * Skew(a) * half_rotation.transpose() * RightJacobian(theta);
    const Matrix3 dw =
        -.5 * dt * r * Skew(a) * RightJacobian(half_step);
    Motion f = Motion::Identity();
    f.topLeftCorner<3, 3>() += derivative * dt;
    f.block<3, 3>(3, 0) = da * dt;
    f.block<3, 3>(6, 0) = da * (.5 * dt * dt);
    f.block<3, 3>(6, 3) = Matrix3::Identity() * dt;
    Eigen::Matrix<double, 9, 6> g = Eigen::Matrix<double, 9, 6>::Zero();
    g.topLeftCorner<3, 3>() = inverse * dt;
    g.block<3, 3>(3, 0) = dw * dt;
    g.block<3, 3>(6, 0) = dw * (.5 * dt * dt);
    g.block<3, 3>(3, 3) = r * dt;
    g.block<3, 3>(6, 3) = r * (.5 * dt * dt);
    if (response) ApplyResponse(*response, rate, f, g, jacobian);
    result.bias_jacobian = (f * result.bias_jacobian - g).eval();
    Advance(p, f, g, noise, dt);
    result.position += result.velocity * dt + .5 * r * a * dt * dt;
    result.velocity += r * a * dt;
    theta += inverse * w * dt;
    if (!theta.allFinite() || w.squaredNorm() * dt * dt >= 9.)
      throw std::runtime_error("Invalid IMU rotation increment");
    // A sparse keyframe edge may span a half-turn even when every sample
    // is valid. Reintegrate that edge on SO(3) before the log chart wraps.
    // This recomputes the full covariance and both bias Jacobians in the
    // same right perturbation used by the motion factor.
    if (theta.squaredNorm() >= 9.) {
      if (response)
        return Integrate(samples, noise, bias, true, response, jacobian);
      return Preintegrate(samples, noise, bias);
    }
    result.dt += dt;
  }
  result.rotation = Exp(theta);
  // The shared residual uses right rotation perturbations, not additive
  // rotation-vector errors. Transport all off-diagonal blocks as well.
  const Matrix3 transport = RightJacobian(theta);
  if (jacobian)
    jacobian->topRows<3>() = (transport * jacobian->topRows<3>()).eval();
  result.bias_jacobian.topRows<3>() =
      (transport * result.bias_jacobian.topRows<3>()).eval();
  p.topRows<3>() = (transport * p.topRows<3>()).eval();
  p.leftCols<3>() = (p.leftCols<3>() * transport.transpose()).eval();
  Whiten(p, result);
  return result;
}
}  // namespace

Preintegration TangentPreintegrate(const std::vector<ImuSample>& samples,
                                   const ImuNoise& noise,
                                   const Eigen::Matrix<double, 6, 1>& bias) {
  return Tangent(samples, noise, bias, nullptr, nullptr);
}

Preintegration PreintegrateWithGyroResponse(
    const std::vector<ImuSample>& samples, const ImuNoise& noise,
    const Eigen::Matrix<double, 6, 1>& bias, PreintegrationMethod method,
    const Matrix3& response, GyroResponseJacobian* jacobian) {
  if (!response.allFinite() || !(response.determinant() > 0.))
    throw std::invalid_argument("Invalid gyroscope response");
  if (method == PreintegrationMethod::kTangent)
    return Tangent(samples, noise, bias, &response, jacobian);
  return Integrate(samples, noise, bias, true, &response, jacobian);
}
}  // namespace keyframe
