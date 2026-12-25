#ifndef TIGER_VSLAM_VISLAM_LANDMARK_PRECISION_H_
#define TIGER_VSLAM_VISLAM_LANDMARK_PRECISION_H_

#include <optional>

#include "tiger_vslam/observation_noise.h"
#include "vislam_projection.h"

namespace ceres {
class CostFunction;
}

namespace keyframe::inertial {
struct WindowGeometry;

// The point is constant in the history graph. Only its observing body pose
// belongs to this factor, and the projection's noise is already whitened.
ceres::CostFunction* ArchivedPixelCost(const WindowGeometry& geometry,
                                       const Observation& pixel,
                                       const Vector3& position,
                                       const Eigen::Matrix2d& whitening);

// Conditional on the accepted metric poses. A pose/patch floor is still
// required when the point is reused as a constant outside the window.
struct ArchivedPrecision {
  Matrix3 covariance;
  bool stereo;
  // Conditional square-root information in whitened pixel coordinates.
  std::optional<Eigen::Matrix2d> Whitening(
      const ViewProjection& camera, const ObservationNoise& noise,
      const CameraPose& pose, const Vector3& position) const;
};

class LandmarkPrecision {
 public:
  void Observe(const ViewProjection& camera, const ObservationNoise& noise,
               const CameraPose& pose, const Vector3& position,
               const Observation& observation);
  std::optional<ArchivedPrecision> Freeze(double pixel_sigma) const;

 private:
  Matrix3 information_ = Matrix3::Zero();
  size_t stereo_views_ = 0;
};
}  // namespace keyframe::inertial
#endif
