#ifndef TIGER_VSLAM_INERTIAL_RESIDUALS_H_
#define TIGER_VSLAM_INERTIAL_RESIDUALS_H_
#include <ceres/rotation.h>

#include <cmath>

#include "tiger_vslam/imu.h"
namespace keyframe {
// Body state: angle-axis R_WB followed by p_WB. Bias order: gyro, accel.
struct InertialResidual {
  Preintegration integration;
  ImuNoise noise;
  bool matrix_fisher = false;
  template <class T>
  bool operator()(const T* pi, const T* vi, const T* bi, const T* pj,
                  const T* vj, const T* bj, const T* gravity,
                  T* residual, const T* extra_correction = nullptr) const {
    T qi[4], qj[4], inverse[4], relative[4], delta[4], corrected[4];
    ceres::AngleAxisToQuaternion(pi, qi);
    ceres::AngleAxisToQuaternion(pj, qj);
    inverse[0] = qi[0];
    for (int k = 1; k < 4; ++k) inverse[k] = -qi[k];
    ceres::QuaternionProduct(inverse, qj, relative);
    Eigen::Matrix<T, 6, 1> bias;
    for (int k = 0; k < 6; ++k) bias[k] = bi[k] - T(integration.bias[k]);
    Eigen::Matrix<T, 9, 1> correction =
        integration.bias_jacobian.cast<T>() * bias;
    // Time and sensor calibration both linearize in the same right
    // rotation tangent, followed by velocity and position increments.
    if (extra_correction)
      for (int k = 0; k < 9; ++k) correction[k] += extra_correction[k];
    ceres::AngleAxisToQuaternion(correction.data(), delta);
    const auto& r = integration.rotation;
    const T original[4] = {T(r.w()), T(r.x()), T(r.y()), T(r.z())};
    ceres::QuaternionProduct(original, delta, corrected);
    T conjugate[4] = {corrected[0], -corrected[1], -corrected[2],
                      -corrected[3]};
    T error[4];
    ceres::QuaternionProduct(conjugate, relative, error);
    Eigen::Matrix<T, 15, 1> raw;
    ceres::QuaternionToAngleAxis(error, raw.data());
    T velocity[3], position[3], local_velocity[3], local_position[3];
    for (int k = 0; k < 3; ++k) {
      velocity[k] = vj[k] - vi[k] - gravity[k] * T(integration.dt);
      position[k] = pj[k + 3] - pi[k + 3] - vi[k] * T(integration.dt) -
                    gravity[k] * T(.5 * integration.dt * integration.dt);
    }
    ceres::QuaternionRotatePoint(inverse, velocity, local_velocity);
    ceres::QuaternionRotatePoint(inverse, position, local_position);
    for (int k = 0; k < 3; ++k) {
      raw[k + 3] =
          local_velocity[k] - T(integration.velocity[k]) - correction[k + 3];
      raw[k + 6] =
          local_position[k] - T(integration.position[k]) - correction[k + 6];
    }
    for (int k = 0; k < 6; ++k) raw[k + 9] = bj[k] - bi[k];
    // The last six rows condition the walk on the motion error. Keep
    // Log(E) in these rows even when using the Fisher rotation marginal.
    for (int i = 0; i < 15; ++i) {
      residual[i] = T(0);
      for (int j = 0; j <= i; ++j)
        residual[i] += T(integration.information(i, j)) * raw[j];
    }
    if (matrix_fisher) {
      // L is the leading block of the lower triangular whitening matrix.
      // A=L^T L, S=tr(A)/2 I-A. For E=(w,u), tr(S(I-E))=2 u^T A u.
      // Replace only the rotation marginal. The conditional (v,p)|Log(E)
      // above retains the preintegration cross-covariances.
      for (int i = 0; i < 3; ++i) {
        residual[i] = T(0);
        for (int j = 0; j <= i; ++j)
          residual[i] += T(2 * integration.information(i,j)) * error[j+1];
      }
    }
    return true;
  }
};
struct InertialReprojection {
  Camera camera;
  Matrix3 rectified_from_body;
  Vector3 body_camera_translation;
  Observation observation;
  double sigma;
  template <class T>
  bool operator()(const T* pose, const T* point, T* residual) const {
    T inverse[3] = {-pose[0], -pose[1], -pose[2]}, world[3], body[3];
    for (int k = 0; k < 3; ++k) world[k] = point[k] - pose[k + 3];
    ceres::AngleAxisRotatePoint(inverse, world, body);
    Eigen::Matrix<T, 3, 1> offset;
    for (int k = 0; k < 3; ++k)
      offset[k] = body[k] - T(body_camera_translation[k]);
    const Eigen::Matrix<T, 3, 1> local = rectified_from_body.cast<T>() * offset;
    const T z = local.z() > T(.01) ? local.z() : T(.01);
    const T u = T(camera.fx) * local.x() / z + T(camera.cx);
    residual[0] = u - T(observation.pixel.x);
    residual[1] =
        T(camera.fy) * local.y() / z + T(camera.cy) - T(observation.pixel.y);
    residual[2] =
        observation.right >= 0
            ? u - T(camera.fx * camera.baseline) / z - T(observation.right)
            : T(0);
    for (int k = 0; k < 3; ++k) residual[k] *= T(observation.weight / sigma);
    return true;
  }
};
struct BiasPrior {
  template <class T>
  bool operator()(const T* bias, T* residual) const {
    for (int k = 0; k < 6; ++k) residual[k] = bias[k] / T(k < 3 ? .02 : .5);
    return true;
  }
};
struct GravityNorm {
  double sigma;
  template <class T>
  bool operator()(const T* g, T* residual) const {
    residual[0] =
        (sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) - T(9.81)) / T(sigma);
    return true;
  }
};
// One Schur block retains within-state pose/velocity/bias correlations in the
// iterative solver's block preconditioner.
struct NavigationResidual {
  InertialResidual factor;
  template <class T>
  bool operator()(const T* a, const T* b, const T* g, T* residual) const {
    return factor(a, a + 6, a + 9, b, b + 6, b + 9, g, residual);
  }
};
struct NavigationReprojection {
  InertialReprojection factor;
  template <class T>
  bool operator()(const T* state, const T* point, T* residual) const {
    return factor(state, point, residual);
  }
};
struct NavigationBiasPrior {
  template <class T>
  bool operator()(const T* state, T* residual) const {
    return BiasPrior{}(state + 9, residual);
  }
};
struct SharedBiasResidual {
  InertialResidual factor;
  template <class T>
  bool operator()(const T* a, const T* b, const T* bias, const T* gravity,
                  T* residual) const {
    return factor(a, a + 6, bias, b, b + 6, bias, gravity, residual);
  }
};
struct StationaryVelocity {
  template <class T>
  bool operator()(const T* state, T* residual) const {
    for (int k = 0; k < 3; ++k) residual[k] = state[k + 6] / T(.02);
    return true;
  }
};
struct StationaryRotation {
  template <class T>
  bool operator()(const T* a, const T* b, T* residual) const {
    T qa[4], qb[4], inverse[4], relative[4];
    ceres::AngleAxisToQuaternion(a, qa);
    ceres::AngleAxisToQuaternion(b, qb);
    inverse[0] = qa[0];
    for (int k = 1; k < 4; ++k) inverse[k] = -qa[k];
    ceres::QuaternionProduct(inverse, qb, relative);
    ceres::QuaternionToAngleAxis(relative, residual);
    for (int k = 0; k < 3; ++k) residual[k] /= T(.001);
    return true;
  }
};
}  // namespace keyframe
#endif
