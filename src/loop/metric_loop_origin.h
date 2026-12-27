#ifndef TIGER_VSLAM_METRIC_LOOP_ORIGIN_H_
#define TIGER_VSLAM_METRIC_LOOP_ORIGIN_H_

#include "tiger_vslam/metric_loop.h"

namespace keyframe {

// One instance for each pose graph, in the frame of the published IMU.
class MetricLoopOrigin {
 public:
  void Reset(bool retain_origin) {
    // A new graph starts at identity in the uncorrected coordinates.
    // Carry only the part actually applied before the cut.
    if (!retain_origin) applied_ = {};
    origin_ = target_ = applied_;
  }
  void SetTarget(const CameraPose& pose) { target_ = Compose(origin_, pose); }
  void Advance(const Vector3& pivot, double dt, std::optional<double> travel_m = {}) {
    AdvanceMetricCorrection(target_, pivot, dt, applied_, travel_m);
  }
  const CameraPose& Applied() const { return applied_; }
  const CameraPose& Target() const { return target_; }
  const CameraPose& Origin() const { return origin_; }

 private:
  CameraPose origin_, target_, applied_;
};
}  // namespace keyframe
#endif
