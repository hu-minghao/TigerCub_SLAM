#pragma once

#include <unordered_map>

#include "vislam_ground_calibration.h"
#include "vislam_ground_path.h"
#include "vislam_rest_start.h"

namespace keyframe::inertial {

// Compare the current map revision to metric optical motion over two
// disjoint baselines. This only requests relinearization of the live graph.
std::optional<double> GroundScale(const std::unordered_map<int, StereoFrame>& frames,
                                  int begin, int end, const CameraPose& bc);

// A fixed, forward-looking camera on a ground vehicle. Body +Z points up.
// Calibration uses the departure from a confirmed stop, independently of
// the scale of the visual map. Later excitation can refine the height.
class GroundFlow {
 public:
  GroundFlow(const MonoRestStart& rest, const CameraPose& bc, const StereoConfig& config);
  std::optional<GroundVelocity> Observe(const ImuData& imu, const CameraModel& camera,
                                        const StereoFrame& last, const cv::Mat& previous,
                                        const cv::Mat& current, int64_t stamp);
  double height() const { return height_; }
  bool refining_height() const { return refining_; }
  double batch_height() const { return calibration_.Height(0.); }
  int support() const { return support_; }
  double scatter() const { return scatter_; }

 private:
  void LearnHeight(int64_t time, double dt, const Eigen::Vector2d& visual,
                   const Eigen::Vector2d& inertial);
  bool CanExtend(int64_t time) const;
  const MonoRestStart rest_;
  const CameraPose bc_;
  const PreintegrationMethod method_;
  Eigen::Matrix<double, 6, 1> bias_;
  Vector3 gravity_, velocity_ = Vector3::Zero();
  int64_t propagated_;
  std::vector<std::pair<int64_t, double>> heights_;
  double optical_travel_ = 0.;
  bool refining_ = false;
  double target_height_ = 0.;
  GroundPath path_;
  GroundCalibration calibration_;
  double height_ = 0., scatter_ = 0.;
  int support_ = 0;
};

}  // namespace keyframe::inertial
