#ifndef TIGER_VSLAM_VISLAM_MOTION_SCALE_H_
#define TIGER_VSLAM_VISLAM_MOTION_SCALE_H_

#include <cstdint>
#include <deque>
#include <optional>
#include <utility>
#include <vector>

#include "tiger_vslam/inertial_batch.h"

namespace keyframe {
struct GnssJointInput;
}
namespace keyframe::inertial {

// Independent check of camera travel against screened receiver positions.
// A confirmed scale change requests relinearization, never another residual
// on top of those same fixes in the VI window.
class GnssScaleGate {
 public:
  void Pose(int64_t time, CameraPose body);
  std::optional<double> Observe(const GnssJointInput& input,
                                const Vector3& camera);
  double ratio() const { return ratio_; }
  double sigma() const { return sigma_; }

 private:
  struct Pair {
    int64_t time;
    CameraPose body;
    Vector3 antenna;
    double sigma;
  };
  std::deque<std::pair<int64_t, CameraPose>> poses_;
  std::deque<Pair> pairs_;
  std::optional<std::pair<int64_t, double>> candidate_;
  double ratio_ = 1., sigma_ = 0.;
};

// Both displacements are expressed in the same gyro-propagated frame.
// The second includes the physical lever arm and unknown velocity/gravity.
struct MotionScaleSample {
  double t;
  Vector3 camera, inertial;
};
std::optional<double> FitMotionScale(
    const std::vector<MotionScaleSample>& samples, double window_s);

class MotionScaleGate {
 public:
  // A metric-map refit only moves centres newer than its anchor. Compare
  // archived displacements in the same units without moving the old map.
  void Rebase(int anchor, double ratio);
  double BaselineScale(int end) const;
  static std::optional<double> RoadFallback(std::optional<double> motion,
                                            std::optional<double> road);
  std::optional<double> Confirm(int64_t timestamp, std::optional<double> ratio,
                                double current_scale, double window_s,
                                std::optional<double> road = {});

 private:
  std::optional<std::pair<int64_t, double>> pending_;
  std::optional<int64_t> applied_;
  std::deque<std::pair<int64_t, double>> fits_;
  std::deque<std::pair<int, double>> refits_;
};

// The two states describe the same exposure, in different world frames.
// Their IMU-to-camera lever arm is already in metres in both frames.
struct ScaleView {
  int64_t timestamp;
  const State& local;
  const State& metric;
};

// Preserve the local-to-metric scale only while a continuous monocular
// track bridges an IMU outage. Both inputs precede any loop correction.
class VehicleGapScale {
 public:
  static constexpr int64_t kLookbackNs = 750000000;
  void Observe(int64_t time, const CameraPose& visual, const CameraPose& metric,
               std::optional<double> depth_scale);
  double Continue(int64_t time);

 private:
  struct Pair {
    int64_t time;
    Vector3 visual, metric;
  };
  std::deque<Pair> pairs_;
  Matrix3 metric_from_visual_ = Matrix3::Identity();
  std::optional<double> depth_scale_;
  int64_t last_time_ = 0;
  double scale_ = 1.;
};

// Check the monocular scale when too few mature depths survive a fast
// traverse. This is a relinearization trigger, never another Ceres factor.
class MotionScaleCheck {
 public:
  struct DepthEstimate {
    int64_t timestamp;
    double ratio;
  };
  void Refit(int64_t timestamp);
  std::optional<double> Observe(const std::vector<ScaleView>& views,
                                const Vector3& body_from_camera,
                                size_t supported, double shift, double turn,
                                std::optional<DepthEstimate> depth);

 private:
  std::optional<int64_t> refitted_;
  std::optional<std::pair<int64_t, double>> previous_;
};
}  // namespace keyframe::inertial
#endif
