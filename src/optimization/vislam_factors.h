#ifndef TIGER_VSLAM_VISLAM_FACTORS_H_
#define TIGER_VSLAM_VISLAM_FACTORS_H_
#include <ceres/ceres.h>

#include "tiger_vslam/vislam_window.h"

namespace keyframe::inertial {
Matrix3 RightInverse(const Vector3& a);
ceres::CostFunction* PriorCost(const WindowPrior& prior);
ceres::CostFunction* PixelCost(const WindowGeometry& geometry,
                               const Observation& obs);
struct TrackRows {
  WindowTrack* track;
  std::vector<ceres::ResidualBlockId> rows;
};
bool Marginalize(ceres::Problem& problem, VislamWindow& window,
                 const std::vector<size_t>& drops,
                 ceres::ResidualBlockId previous,
                 const std::vector<TrackRows>& tracks);
}  // namespace keyframe::inertial
#endif
