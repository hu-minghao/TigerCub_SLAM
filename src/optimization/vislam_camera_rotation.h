#pragma once

#include <iosfwd>
#include <map>
#include <unordered_set>

#include "tiger_vslam/euroc.h"

namespace ceres {
class Problem;
}

namespace keyframe::inertial {
// R_BCi = nominal_R_BCi * Exp(delta_i). Centres and cam0 stay fixed.
using CameraRotations = std::map<int, Vector3>;

struct CameraRotationSupport {
  void Observe(int point, size_t slot, cv::Point2f pixel);
  bool Sufficient() const;

 private:
  size_t pixels = 0;
  std::unordered_set<int> points;
  std::unordered_set<size_t> views;
  cv::Point2f low, high;
};

// One independent nuisance block per supported sensor in this graph. The
// previous stage is only a starting point. Reapply the nominal prior once.
double* AddCameraRotation(ceres::Problem& problem, CameraRotations& angles,
                          const CameraRotations& previous, int id, double sigma,
                          const CameraRotationSupport& support);

Matrix3 RotationIncrement(const Vector3& radians);

// A null map writes column names. Each data row reports activation and
// camera-local angles, including cameras held at nominal for weak support.
void WriteCameraRotations(std::ostream& log, const StereoConfig& config,
                          const CameraRotations* angles = nullptr);
}  // namespace keyframe::inertial
