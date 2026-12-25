#ifndef TIGER_VSLAM_VISLAM_MOTION_SCALE_H_
#define TIGER_VSLAM_VISLAM_MOTION_SCALE_H_

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "tiger_vslam/inertial_batch.h"

namespace keyframe::inertial {

// The two states describe the same exposure, in different world frames.
// Their IMU-to-camera lever arm is already in metres in both frames.
struct ScaleView {
  int64_t timestamp;
  const State& local;
  const State& metric;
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
