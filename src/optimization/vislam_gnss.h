#pragma once

#include <ceres/ordered_groups.h>

#include "tiger_vslam/gnss.h"
#include "tiger_vslam/vislam_window.h"

namespace ceres {
class Problem;
}

namespace keyframe::inertial {

// Receiver observations are timestamped in the camera clock. Attach uses
// a transactional copy of the main VI state, including its marginal prior.
class GnssWindow {
 public:
  GnssWindow(const GnssJointInput& receiver, const std::vector<int64_t>& times)
      : receiver_(receiver), times_(times) {}
  int Attach(VislamWindow& window) const;
  static bool HeadingObservable(const VislamWindow& window);
  static bool AddLive(ceres::Problem& problem,
                      ceres::ParameterBlockOrdering& order,
                      VislamWindow& window, bool latest_only);
  // Standalone conditional refit for snapshot diagnostics. The live
  // estimator always uses Attach/AddLive and the persistent VI marginal.
  bool Optimize(VislamWindow& window, WindowGeometry& geometry,
                const ImuNoise& noise, PreintegrationMethod method,
                const Matrix3& gyro_response, GnssJointFit& result);
  bool AddFactors(ceres::Problem& problem, ceres::ParameterBlockOrdering& order,
                  VislamWindow& window);

 private:
  const GnssJointInput& receiver_;
  const std::vector<int64_t>& times_;
  struct Observation {
    const GnssJointEpoch* epoch;
    size_t right;
    Eigen::Matrix<double, 5, 1> clock;
    Vector3 translation, velocity_delta = Vector3::Zero();
  };
  std::vector<Observation> observations_;
  Matrix3 base_ = Matrix3::Identity();
  Vector3 pivot_, arm_delta_ = Vector3::Zero();
  double yaw_ = 0.;
  bool yaw_active_ = false;
  int satellites_ = 0;
};
}  // namespace keyframe::inertial
