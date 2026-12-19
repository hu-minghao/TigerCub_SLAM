#ifndef TIGER_VSLAM_VISLAM_RIG_H_
#define TIGER_VSLAM_VISLAM_RIG_H_

#include "tiger_vslam/vislam_window.h"

namespace keyframe::inertial {
// Excitation is measured on consecutive incoming edges, never on the
// irregular keyframe spacing left by marginalization.
class RigSchedule {
 public:
  bool Prepare(const StereoConfig& config, const Preintegration& edge,
               const WindowFrame& frame, const State& previous, bool joint,
               RigState& rig);
  void Accepted(const RigState& before, const RigState& after);
  bool frozen() const { return stable_ >= 6; }

 private:
  struct Sample {
    int64_t time;
    Vector3 rate, acceleration;
    double angle_error, position_error;
  };
  std::deque<Sample> samples_;
  std::optional<int64_t> last_;
  int stable_ = 0, inconsistent_ = 0;
  int stable_mask_ = 0;
};
}  // namespace keyframe::inertial
#endif
