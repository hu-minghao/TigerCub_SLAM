#ifndef TIGER_VSLAM_IMU_ODOMETRY_H_
#define TIGER_VSLAM_IMU_ODOMETRY_H_

#include <deque>
#include <mutex>

#include "tiger_vslam/inertial_batch.h"
#include "tiger_vslam/online_vislam.h"

namespace keyframe {
// One Push per sensor packet. Correct may be called by the visual estimator
// after a delay. Replay is internal and never republishes old timestamps.
class ImuOdometry {
 public:
  bool Correct(const ImuSample& at, const inertial::State& state,
               uint64_t segment);
  std::optional<ImuOdometrySample> Push(const ImuSample& packet);

 private:
  void Advance(const ImuSample& packet);
  std::mutex mutex_;
  std::deque<ImuSample> pending_;
  std::optional<ImuSample> previous_;
  std::optional<int64_t> restart_after_gap_ns_;
  inertial::State state_;
  int64_t update_ns_ = 0;
  uint64_t segment_ = 0;
};
}  // namespace keyframe
#endif
