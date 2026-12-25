#ifndef TIGER_VSLAM_CERES_MANIFOLD_COMPAT_H_
#define TIGER_VSLAM_CERES_MANIFOLD_COMPAT_H_

#include <ceres/ceres.h>
#include <ceres/version.h>
#if CERES_VERSION_MAJOR >= 2
#include <ceres/manifold.h>
#include <ceres/sphere_manifold.h>
#endif

#include <vector>

namespace keyframe {
// Ceres 2.2 removed LocalParameterization and Problem::SetParameterization in
// favor of Manifold. These helpers keep one call site spelling for Ceres 1.x
// and 2.x; the fixed-parameter-indices, quaternion and unit-norm-vector
// semantics match.
namespace ceres_compat {

#if CERES_VERSION_MAJOR >= 2
inline void SetManifold(ceres::Problem& problem, double* values,
                        ceres::Manifold* manifold) {
  problem.SetManifold(values, manifold);
}
inline ceres::Manifold* Subset(int size, const std::vector<int>& fixed) {
  return new ceres::SubsetManifold(size, fixed);
}
inline ceres::Manifold* Sphere(int size) {
  return new ceres::SphereManifold<ceres::DYNAMIC>(size);
}
inline ceres::Manifold* Quaternion() { return new ceres::QuaternionManifold; }
#else
inline void SetManifold(ceres::Problem& problem, double* values,
                        ceres::LocalParameterization* local) {
  problem.SetParameterization(values, local);
}
inline ceres::LocalParameterization* Subset(int size,
                                            const std::vector<int>& fixed) {
  return new ceres::SubsetParameterization(size, fixed);
}
inline ceres::LocalParameterization* Sphere(int size) {
  return new ceres::HomogeneousVectorParameterization(size);
}
inline ceres::LocalParameterization* Quaternion() {
  return new ceres::QuaternionParameterization;
}
#endif

// Base class for explicit custom parameterizations. Under Ceres 1.x the
// inherited API is GlobalSize/LocalSize/Plus/ComputeJacobian; under 2.x it is
// AmbientSize/TangentSize/Plus/PlusJacobian/Minus/MinusJacobian. Custom types
// implement both halves behind a CERES_VERSION_MAJOR guard.
#if CERES_VERSION_MAJOR >= 2
using CustomParameterization = ceres::Manifold;
#else
using CustomParameterization = ceres::LocalParameterization;
#endif

}  // namespace ceres_compat
}  // namespace keyframe

#endif  // TIGER_VSLAM_CERES_MANIFOLD_COMPAT_H_
