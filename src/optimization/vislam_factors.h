#ifndef TIGER_VSLAM_VISLAM_FACTORS_H_
#define TIGER_VSLAM_VISLAM_FACTORS_H_
#include <ceres/ceres.h>

#include "tiger_vslam/vislam_window.h"

namespace keyframe::inertial {
Matrix3 RightInverse(const Vector3& a);
Eigen::Matrix<double, 6, 12> RelativeJacobian(const State& i, const State& j);
std::optional<RelativeCovariance> RelativeMarginal(
    ceres::Problem& problem, State& i, State& j);
Eigen::Matrix<double, 9, 1> ClockDerivative(
    const Preintegration& d, const ImuSample& start, const ImuSample& end,
    const Matrix3& gyro_response = Matrix3::Identity());
// The diagnostic and split costs borrow the prior for evaluation.
ceres::CostFunction* PriorCost(const WindowPrior& prior);
std::vector<ceres::ResidualBlockId> AddPriorCosts(
    ceres::Problem& problem, const WindowPrior& prior,
    const std::vector<double*>& params, double* rig = nullptr,
    GnssState* gnss = nullptr);
ceres::CostFunction* PoseAnchorCost(const LinearFactor<6>& factor);
// Both window and batch use [R, p] and [v, bg, ba] blocks. Splitting them
// keeps motion-only columns out of the landmark elimination.
ceres::CostFunction* MotionCost(const Preintegration& delta, const ImuNoise& noise);
ceres::CostFunction* StoppedCost();
ceres::CostFunction* PixelCost(const WindowGeometry& geometry,
                               const Observation& obs, const RigState* rig = nullptr);
ceres::CostFunction* AuxiliaryPixelCost(
    const std::shared_ptr<const StereoModelContext>& camera,
    cv::Point2f pixel, double sigma);
// The third block is a camera-local angle-axis vector. For raw stereo
// only the right projection changes. A single auxiliary view rotates alone.
ceres::CostFunction* RotatingStereoCost(const WindowGeometry& geometry,
                                        const Observation& observation);
ceres::CostFunction* RotatingAuxiliaryCost(
    const std::shared_ptr<const StereoModelContext>& camera,
    cv::Point2f pixel, double sigma);
struct TrackRows {
  WindowTrack* track;
  // One slot per live observation. Latest-only mono leaves historical
  // slots null until retirement determines which pixels need a Jacobian.
  std::vector<ceres::ResidualBlockId> rows;
};
struct MotionRows {
  ceres::ResidualBlockId from_previous = nullptr;
  ceres::ResidualBlockId velocity = nullptr;  // ZUPT or axle, never both.
};
bool Marginalize(ceres::Problem& problem, VislamWindow& window,
                 const std::vector<size_t>& drops,
                 const std::vector<ceres::ResidualBlockId>& previous,
                 const std::vector<TrackRows>& tracks,
                 const std::vector<MotionRows>& motion,
                 const WindowGeometry* mono = nullptr);
}  // namespace keyframe::inertial
#endif
