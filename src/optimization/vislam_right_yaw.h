#ifndef TIGER_VSLAM_VISLAM_RIGHT_YAW_H_
#define TIGER_VSLAM_VISLAM_RIGHT_YAW_H_

#include "tiger_vslam/observation_noise.h"
#include "vislam_factors.h"

namespace keyframe::inertial {

// The recorded right bearing is Ry(angle) times the nominal rectified
// bearing. Rotate a measurement back to the rectified pair before scoring.
double RectifiedRightU(const Camera& camera, double right, double angle);

struct RightYawFit {
  double angle = 0.;
  double sigma = 0.;
  double information = 0.;
  size_t tracks = 0;
  bool Active() const { return sigma > 0.; }

  void Initialize(double prior, const Camera& camera,
                  const ObservationNoise& noise, double pixel_sigma,
                  const std::vector<StereoFrame>& frames,
                  const std::vector<Landmark>& points);
  void AddPrior(ceres::Problem& problem);
  void Write(const std::filesystem::path& path) const;
};

// Parameter blocks are a body pose, a metric XYZ landmark and one angle.
ceres::CostFunction* RightYawPixelCost(const WindowGeometry& geometry,
                                       const Observation& observation);
}  // namespace keyframe::inertial
#endif
