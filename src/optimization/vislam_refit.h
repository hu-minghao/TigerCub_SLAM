#ifndef TIGER_VSLAM_VISLAM_REFIT_H_
#define TIGER_VSLAM_VISLAM_REFIT_H_

#include "tiger_vslam/vislam_window.h"

namespace keyframe::inertial {
// Called on a trial window after discarding its old marginal. The caller
// supplies the original packets at the updated IMU clock offset.
template <class Slice>
void RestoreMotion(VislamWindow& trial, size_t first_full,
                   const ImuNoise& noise, PreintegrationMethod method,
                   const Matrix3& gyro_response, Slice slice) {
  for (size_t i = 1; i < trial.frames.size(); ++i) {
    auto& frame = trial.frames[i];
    auto& previous = trial.frames[i - 1];
    frame.from_previous = slice(previous.id, frame.id);
    // Keyframes can be seconds apart during a stop. Preintegration
    // validates every IMU step, including gaps inside this interval.
    const auto& edge = frame.integration.Get(
        frame.from_previous, noise, method, previous.state.BiasValues(),
        nullptr, gyro_response);
    // Only the old pose-only keyframes lost their velocity. This is
    // an initial value, never another factor beside the raw packets.
    if (i <= first_full)
      previous.state.Velocity() =
          trial.InitialVelocity(previous.state, frame.state, edge);
  }
}
}  // namespace keyframe::inertial
#endif
