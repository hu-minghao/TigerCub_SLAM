#ifndef TIGER_VSLAM_IMU_ODOMETRY_H_
#define TIGER_VSLAM_IMU_ODOMETRY_H_

#include <deque>
#include <mutex>

#include "tiger_vslam/inertial_batch.h"
#include "tiger_vslam/online_vislam.h"

namespace keyframe {
// Applied once to each newly published sample, never to the integration
// state or to packets being replayed after a delayed visual update.
class OdometryFrame {
 public:
  void Rebase(const CameraPose& new_from_old, int64_t timestamp_ns);
  ImuOdometrySample Project(ImuOdometrySample sample);

 private:
  CameraPose odom_from_gravity_;
  std::optional<int64_t> last_ns_;
};

// A private integration cursor per live or replayed trajectory. Its owner
// installs the whole cursor only after catching up to the propagation head.
struct ImuPropagation {
  ImuSample previous;
  inertial::State state;
  bool Valid() const;
  bool Advance(const ImuSample& packet);
  ImuOdometrySample Sample(int64_t anchor_ns, uint64_t segment) const;
};

// One Push per sensor packet. Correct may be called by the visual estimator
// after a delay. Replay is internal and never republishes old timestamps.
class ImuOdometry {
 public:
  bool Correct(const ImuSample& at, const inertial::State& state,
               uint64_t segment);
  std::optional<ImuOdometrySample> Push(const ImuSample& packet);

 private:
  std::mutex mutex_;
  std::deque<ImuSample> pending_;
  std::optional<ImuPropagation> live_;
  std::optional<int64_t> restart_after_gap_ns_, evicted_ns_;
  int64_t update_ns_ = 0;
  uint64_t segment_ = 0;
};
}  // namespace keyframe
#endif
