#ifndef TIGER_VSLAM_VISLAM_REFIT_H_
#define TIGER_VSLAM_VISLAM_REFIT_H_

#include <algorithm>
#include <cmath>

#include "tiger_vslam/vislam_window.h"

namespace keyframe::inertial {
// Start the first covered VI edge with the raw pixels of the preceding
// visual-only keyframes. Their triangulated XYZ are initial values, not
// rigid anchors. Neither IMU factors nor a retired QR prior cross the cut.
inline void SeedVisualGap(VislamWindow& window, const std::vector<StereoFrame>& frames,
                          const ImuData& imu, int64_t offset) {
  if (!window.fixed_capacity || !window.boundary.empty() || window.prior ||
      window.frames.size() != 1) return;
  const int reference = window.frames.front().id;
  const auto covered = [&](int i) {
    return imu.CoversInterval(frames.at(i - 1).timestamp + offset, frames.at(i).timestamp + offset);
  };
  if (reference <= 1 || frames.at(reference).status == "relocalized" || covered(reference))
    return;
  for (int i = reference - 1; i > 0 && reference - i <= 64; --i) {
    const auto& f = frames.at(i);
    if (f.status == "relocalized" || f.status == "placeholder" || covered(i)) break;
    if (!f.keyframe || f.local_ba_retired || f.observations.empty() ||
        f.status == "imu_bridge" || f.status == "imu_supported") continue;
    auto& host = window.boundary.emplace_front();
    host.id = i;
    for (const auto& o : f.observations) host.measurements.insert(MeasurementKey(o));
    if (window.boundary.size() == window.fixed_capacity) break;
  }
}

// A moving monocular restart can occur with just two views and no
// velocity. Replacing a retired prior with a broad gyro prior lets the
// first poor visual turn masquerade as a persistent gyro offset. Restore
// the original calibration, diffused to the new epoch, only on a fresh
// window. No bias factor is appended to a live marginalization prior.
struct MovingBiasSeed {
  int64_t epoch;
  Bias mean;
  double duration_s;
  double accel_sigma = .08;
  std::optional<double> stationary_gyro_variance = std::nullopt;

  void UseObservedAcceleration(const ImuNoise& noise) {
    // For an observable calibration, scale the mean's uncertainty with
    // the elapsed sensor time. Keep the same tilt floor as the weak-axis
    // regularizer. Do not tighten an unobservable startup.
    if (duration_s > 0.)
      accel_sigma = std::min(.08, std::hypot(.025, noise.acceleration / std::sqrt(duration_s)));
  }

  std::pair<double, double> Variance(int64_t time, const ImuNoise& noise) const {
    const double dt = std::abs(double(time - epoch)) * 1.e-9;
    const double gyro_var = stationary_gyro_variance.value_or(noise.gyro * noise.gyro / duration_s) +
                            .00025 * .00025 + dt * noise.gyro_walk * noise.gyro_walk;
    const double accel_var = accel_sigma * accel_sigma +
                             dt * noise.acceleration_walk * noise.acceleration_walk;
    return {gyro_var, accel_var};
  }

  std::optional<RestBiasLimits> Limits(int64_t time, const ImuNoise& noise) const {
    if (!stationary_gyro_variance) return {};
    const auto [gyro, accel] = Variance(time, noise);
    return RestBiasLimits{mean, 4. * std::sqrt(gyro), 4. * std::sqrt(accel)};
  }

  void Restore(VislamWindow& window, int64_t time, const ImuNoise& noise) const {
    if (window.prior) return;
    const auto [gyro_var, accel_var] = Variance(time, noise);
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
          trial.InitialVelocity(previous.state, frame.state, edge, trial.gravity_magnitude);
  }
}
}  // namespace keyframe::inertial
#endif
