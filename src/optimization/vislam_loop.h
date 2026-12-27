#ifndef TIGER_VSLAM_VISLAM_LOOP_H_
#define TIGER_VSLAM_VISLAM_LOOP_H_

#include <ceres/rotation.h>

#include "tiger_vslam/stereo_pose_graph.h"

namespace keyframe::inertial {
// The pixel fit is a relative IMU measurement, expressed in the host.
// BA stores T_WB. For 4 DoF take yaw in the gravity frame, even when
// the IMU is not mounted level. Pitch and roll stay with pixels and IMU.
template <bool gravity>
struct LoopMeasurement {
  explicit LoopMeasurement(const StereoPoseGraphEdge& edge)
      : t(edge.measurement.translation), q(edge.measurement.rotation),
        sigma_m(edge.translation_sigma_m), sigma_rad(edge.rotation_sigma_rad) {}

  template <class T>
  bool operator()(const T* a, const T* b, T* residual) const {
    const T inverse[3] = {-a[0], -a[1], -a[2]};
    const T displacement[3] = {b[3] - a[3], b[4] - a[4], b[5] - a[5]};
    T position[3];
    ceres::AngleAxisRotatePoint(inverse, displacement, position);
    for (int i = 0; i < 3; ++i) residual[i] = (position[i] - T(t[i])) / T(sigma_m);
    const T measured[4] = {T(q.w()), T(q.x()), T(q.y()), T(q.z())};
    const T inverse_b[3] = {-b[0], -b[1], -b[2]};
    T qa[4], qb[4], expected[4], error[4];
    ceres::AngleAxisToQuaternion(a, qa);
    ceres::AngleAxisToQuaternion(inverse_b, qb);
    ceres::QuaternionProduct(qa, measured, expected);
    ceres::QuaternionProduct(expected, qb, error);
    if constexpr (gravity) {
      // Equivalent to atan2(R10-R01, R00+R11) with quaternion sign removed.
      residual[3] = atan2(T(2) * error[0] * error[3],
                          error[0] * error[0] - error[3] * error[3]) / T(sigma_rad);
    } else {
      ceres::QuaternionToAngleAxis(error, residual + 3);
      for (int i = 3; i < 6; ++i) residual[i] /= T(sigma_rad);
    }
    return true;
  }
  Vector3 t;
  Eigen::Quaterniond q;
  double sigma_m, sigma_rad;
};
}  // namespace keyframe::inertial
#endif
