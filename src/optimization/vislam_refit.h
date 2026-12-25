#ifndef TIGER_VSLAM_VISLAM_REFIT_H_
#define TIGER_VSLAM_VISLAM_REFIT_H_

#include "tiger_vslam/vislam_window.h"

namespace keyframe::inertial {
// A moving monocular restart can occur with just two views and no
// velocity. Replacing a retired prior with a broad gyro prior lets the
// first poor visual turn masquerade as a persistent gyro offset. Restore
// the original calibration, diffused to the new epoch, only on a fresh
// window. No bias factor is appended to a live marginalization prior.
struct MovingBiasSeed {
  int64_t epoch;
  Bias mean;
  double duration_s;

  void Restore(VislamWindow& window, int64_t time, const ImuNoise& noise) const {
    if (window.prior) return;
    const double dt = std::abs(double(time - epoch)) * 1.e-9;
    const double gyro_var = noise.gyro * noise.gyro / duration_s +
                            .00025 * .00025 + dt * noise.gyro_walk * noise.gyro_walk;
    const double accel_var = .08 * .08 + dt * noise.acceleration_walk * noise.acceleration_walk;
    auto& covariance = window.restart_covariance.emplace();
    covariance.setZero();
    covariance.diagonal().head<3>().setConstant(gyro_var);
    covariance.diagonal().tail<3>().setConstant(accel_var);
    window.bias_center = mean;
    window.accel_reference = mean.tail<3>();
  }
};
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
