#ifndef TIGER_VSLAM_REPROJECTION_JACOBIAN_INTERNAL_H_
#define TIGER_VSLAM_REPROJECTION_JACOBIAN_INTERNAL_H_

#include <ceres/jet.h>
#include <ceres/rotation.h>

#include <array>

#include "tiger_vslam/euroc.h"

namespace keyframe {
struct ReprojectionRotation {
  Matrix3 rotation;
  std::array<Matrix3, 3> derivatives;
};

// Residual blocks for a single camera pose share the same rotation and its
// derivatives. Ceres can evaluate blocks on different threads.
inline const ReprojectionRotation& ReprojectionRotationFor(const double* pose) {
  struct Cache {
    std::array<double, 3> angle{};
    ReprojectionRotation value;
    bool valid = false;
  };
  thread_local Cache cache;
  const std::array<double, 3> angle{pose[0], pose[1], pose[2]};
  if (cache.valid && angle == cache.angle) return cache.value;
  using Jet = ceres::Jet<double, 3>;
  const Jet axes[]{Jet(angle[0], 0), Jet(angle[1], 1), Jet(angle[2], 2)};
  for (int col = 0; col < 3; ++col) {
    Jet basis[3], rotated[3];
    basis[col] = Jet(1.);
    ceres::AngleAxisRotatePoint(axes, basis, rotated);
    for (int row = 0; row < 3; ++row) {
      cache.value.rotation(row, col) = rotated[row].a;
      for (int axis = 0; axis < 3; ++axis)
        cache.value.derivatives[axis](row, col) = rotated[row].v[axis];
    }
  }
  cache.angle = angle;
  cache.valid = true;
  return cache.value;
}

template <int Rows>
void WriteReprojectionJacobians(
    const Eigen::Matrix<double, Rows, 3>& projection, const double* pose,
    const Eigen::Map<const Vector3>& point, double** jacobians) {
  if (!jacobians || (!jacobians[0] && !jacobians[1])) return;
  const auto& transform = ReprojectionRotationFor(pose);
  if (jacobians[0]) {
    Eigen::Map<Eigen::Matrix<double, Rows, 6, Eigen::RowMajor>> j(jacobians[0]);
    for (int axis = 0; axis < 3; ++axis)
      j.col(axis) = projection * (transform.derivatives[axis] * point);
    j.template rightCols<3>() = projection;
  }
  if (jacobians[1]) {
    Eigen::Map<Eigen::Matrix<double, Rows, 3, Eigen::RowMajor>> j(jacobians[1]);
    j = projection * transform.rotation;
  }
}
}  // namespace keyframe

#endif
