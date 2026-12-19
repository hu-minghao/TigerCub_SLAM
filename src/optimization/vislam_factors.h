#ifndef TIGER_VSLAM_VISLAM_FACTORS_H_
#define TIGER_VSLAM_VISLAM_FACTORS_H_
#include <ceres/ceres.h>

#include "tiger_vslam/vislam_window.h"

namespace keyframe::inertial {
Matrix3 RightInverse(const Vector3& a);
Eigen::Matrix<double, 9, 1> ClockDerivative(const Preintegration& d,
                                            const ImuSample& start,
                                            const ImuSample& end);
// The diagnostic and split costs borrow the prior for evaluation.
ceres::CostFunction* PriorCost(const WindowPrior& prior);
std::vector<ceres::ResidualBlockId> AddPriorCosts(
    ceres::Problem& problem, const WindowPrior& prior,
    const std::vector<double*>& params, double* rig = nullptr);
ceres::CostFunction* PixelCost(const WindowGeometry& geometry,
                               const Observation& obs, const RigState* rig = nullptr);
struct TrackRows {
  WindowTrack* track;
  std::vector<ceres::ResidualBlockId> rows;
};
struct MotionRows {
  ceres::ResidualBlockId from_previous = nullptr;
  ceres::ResidualBlockId stationary = nullptr;
};
bool Marginalize(ceres::Problem& problem, VislamWindow& window,
                 const std::vector<size_t>& drops,
                 const std::vector<ceres::ResidualBlockId>& previous,
                 const std::vector<TrackRows>& tracks,
                 const std::vector<MotionRows>& motion);
}  // namespace keyframe::inertial
#endif
