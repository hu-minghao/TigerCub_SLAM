#ifndef TIGER_VSLAM_VISLAM_BATCH_H_
#define TIGER_VSLAM_VISLAM_BATCH_H_
#include <ceres/rotation.h>

#include "tiger_vslam/vislam_calibration.h"

namespace keyframe::inertial {
// With fixed gravity the gauge is translation and yaw. Only release tilt
// directions distinguishable from a constant accelerometer bias.
struct NavigationAnchor {
  State initial;
  Eigen::Matrix2d weak_tilt;
  double gyro_sigma = .02;
  double accel_sigma = .5;
  double weak_tilt_weight = 1.e4;
  template <class T>
  bool operator()(const T* state, T* residual) const {
    return (*this)(state, state + 6, residual);
  }
  template <class T>
  bool operator()(const T* state, const T* motion, T* residual) const {
    T inverse[3], q0[4], q[4], error[4], world[3];
    for (int i = 0; i < 3; ++i) inverse[i] = T(-initial.pose[i]);
    ceres::AngleAxisToQuaternion(inverse, q0);
    ceres::AngleAxisToQuaternion(state, q);
    ceres::QuaternionProduct(q, q0, error);
    ceres::QuaternionToAngleAxis(error, world);
    residual[0] = T(1e4) * world[2];
    for (int k = 0; k < 2; ++k)
      residual[7 + k] = T(weak_tilt_weight) * (T(weak_tilt(k, 0)) * world[0] +
                                               T(weak_tilt(k, 1)) * world[1]);
    for (int i = 9; i < 15; ++i)
      residual[i - 8] =
          (motion[i - 6] - T(initial.pose[i])) / T(i < 12 ? gyro_sigma : accel_sigma);
    return true;
  }
};

// Monocular bootstrap may leave seconds of unobserved camera slots
// between the first two real poses. Seed the missing navigation states
// with their measured IMU intervals, never the placeholder camera pose.
// This is initialization only. Each interval enters the objective once.
template <class Integrate>
void SeedMonocularGaps(const std::vector<StereoFrame>& frames,
                       const Integrate& delta, const Vector3& gravity,
                       std::vector<State>& states,
                       const std::vector<bool>& connected = {}) {
  for (size_t i = 0; i + 1 < frames.size(); ++i) {
    if (frames[i + 1].status != "placeholder") continue;
    size_t j = i + 1;
    while (j < frames.size() && frames[j].status == "placeholder") ++j;
    // A placeholder without a continuous IMU bridge has no measurement.
    // Leave it invalid, including at a camera-only start.
    if (!connected.empty() &&
        std::find(connected.begin() + i + 1, connected.begin() + std::min(j + 1, frames.size()),
                  false) != connected.begin() + std::min(j + 1, frames.size())) {
      i = j - 1;
      continue;
    }
    if (j == frames.size() || frames[i].status == "placeholder")
      throw std::runtime_error("Unbounded monocular bootstrap interval");
    const double duration = (frames[j].timestamp - frames[i].timestamp) * 1e-9;
    states[i].Velocity().setZero();
    State prediction = states[i];
    for (size_t k = i; k < j; ++k) {
      prediction = Propagate(prediction, delta(k), gravity);
      if (k + 1 < j) states[k + 1] = prediction;
    }
    // Initial velocity enters the integrated displacement linearly.
    const Vector3 v = (states[j].Position() - prediction.Position()) / duration;
    states[i].Velocity() = v;
    prediction.SetPose(prediction.Rotation(), states[j].Position());
    prediction.Velocity() += v;
    for (size_t k = i + 1; k < j; ++k) {
      const double dt = (frames[k].timestamp - frames[i].timestamp) * 1e-9;
      states[k].SetPose(states[k].Rotation(), states[k].Position() + dt * v);
      states[k].Velocity() += v;
      states[k] = Condition(states[k], prediction, states[i], states[j],
                            dt / duration, duration);
    }
    i = j - 1;
  }
}

// Condition the original per-exposure IMU trajectory on both ends of
// each optimized interval. Preserve the metric camera/IMU lever arm.
template <class Integrate>
void ExpandBatchSeed(const std::vector<StereoFrame>& frames,
                     const std::vector<size_t>& indices, const Solution& seed,
                     const Integrate& delta, std::vector<State>& states,
                     const std::vector<bool>& connected = {}) {
  for (size_t k = 1; k < indices.size(); ++k) {
    const size_t a = indices[k - 1], b = indices[k];
    const auto& start = seed.states[k - 1];
    const auto& end = seed.states[k];
    const double duration = (frames[b].timestamp - frames[a].timestamp) * 1e-9;
    states[a] = start;
    if (!connected.empty() && !connected[k]) {
      // SelectViews keeps every camera on both sides of a missing edge.
      if (b != a + 1) throw std::logic_error("Skipped visual pose at IMU gap");
      states[b] = end;
      continue;
    }
    for (size_t i = a; i < b; ++i) {
      const auto d = delta(i, start.BiasValues());
      states[i + 1] = Propagate(states[i], d, seed.gravity);
    }
    for (size_t i = a + 1; i < b; ++i) {
      const double dt = (frames[i].timestamp - frames[a].timestamp) * 1e-9;
      states[i] =
          Condition(states[i], states[b], start, end, dt / duration, duration);
    }
    states[b] = end;
  }
}

Solution SolveMultiviewBatch(
    const StereoSequence& reader, const std::filesystem::path& dataset,
    const std::filesystem::path& output, std::vector<StereoFrame>& frames,
    std::vector<Landmark>& points, const StereoConfig& config,
    const std::vector<StationaryWindow>& stationary,
    const std::function<void()>& checkpoint, const Calibration& calibrated,
    const std::vector<StereoPoseGraphEdge>& loops = {});
}  // namespace keyframe::inertial
#endif
