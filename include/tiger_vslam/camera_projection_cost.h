#ifndef TIGER_VSLAM_CAMERA_PROJECTION_COST_H_
#define TIGER_VSLAM_CAMERA_PROJECTION_COST_H_

#include <ceres/cost_function_to_functor.h>

#include <memory>

#include "tiger_vslam/camera_model.h"
#include "tiger_vslam/euroc.h"

namespace keyframe {
// Share one immutable instance per camera across residuals. Ceres composes the
// camera's exact point Jacobian with the derivatives of its input variables.
class CameraProjectionCost {
 public:
  explicit CameraProjectionCost(std::shared_ptr<const CameraModel> camera);
  template <typename T>
  bool operator()(const T* point, T* pixel) const {
    return projection_(point, pixel);
  }

 private:
  ceres::CostFunctionToFunctor<2, 3> projection_;
};
class StereoModelContext;
class StereoProjectionCosts {
 public:
  explicit StereoProjectionCosts(
      std::shared_ptr<const StereoModelContext> context);
  std::unique_ptr<ceres::CostFunction> MakeCost(
      const Observation& observation) const;
  bool ValidMeasurement(const Observation& observation) const;
  bool Valid(const CameraPose& pose, const Observation& observation,
             const Landmark& point) const;
  bool Inlier(const CameraPose& pose, const Observation& observation,
              const Landmark& point, double threshold) const;

 private:
  std::shared_ptr<const StereoModelContext> context_;
};
}  // namespace keyframe
#endif
