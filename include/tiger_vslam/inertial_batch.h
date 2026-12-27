#ifndef TIGER_VSLAM_INERTIAL_BATCH_H_
#define TIGER_VSLAM_INERTIAL_BATCH_H_
#include <array>

#include "tiger_vslam/imu.h"
#include "tiger_vslam/imu_stationary.h"
#include "tiger_vslam/stereo_pose_graph.h"
namespace keyframe {
namespace inertial {
struct Calibration;
using Bias = Eigen::Matrix<double, 6, 1>;
struct State {
  std::array<double, 15> pose{};
  Eigen::Map<Vector3> Velocity() {
    return Eigen::Map<Vector3>(pose.data() + 6);
  }
  Eigen::Map<const Vector3> Velocity() const {
    return Eigen::Map<const Vector3>(pose.data() + 6);
  }
  Eigen::Map<Bias> BiasValues() { return Eigen::Map<Bias>(pose.data() + 9); }
  Eigen::Map<const Bias> BiasValues() const {
    return Eigen::Map<const Bias>(pose.data() + 9);
  }
  Matrix3 Rotation() const {
    const Vector3 v(pose[0], pose[1], pose[2]);
    return v.norm() > 1e-12
               ? Eigen::AngleAxisd(v.norm(), v.normalized()).toRotationMatrix()
               : Matrix3::Identity();
  }
  Vector3 Position() const { return {pose[3], pose[4], pose[5]}; }
  void SetPose(const Matrix3& rotation, const Vector3& position) {
    const Eigen::AngleAxisd angle(rotation);
    const Vector3 vector = angle.axis() * angle.angle();
    for (int k = 0; k < 3; ++k) {
      pose[k] = vector[k];
      pose[k + 3] = position[k];
    }
  }
};
struct Solution {
  std::vector<State> states;
  Vector3 gravity = Vector3::Zero();
  bool geometry_changed = false, points_changed = false;
  // Terminal estimates only. A replay must never put these retrospective
  // observations into the live map, initialization or first-publication log.
  std::vector<StereoFrame> startup_frames;
};
State Propagate(const State& initial, const Preintegration& delta,
                const Vector3& gravity);
State PropagateBackward(const State& end, const Preintegration& delta,
                        const Vector3& gravity);
State Condition(const State& predicted, const State& predicted_end,
                const State& start, const State& end, double alpha,
                double duration);
Vector3 InitializeNavigation(
    std::vector<State>& states, const std::vector<StereoFrame>& frames,
    const std::vector<std::vector<ImuSample>>& intervals, const ImuData& imu,
    const StereoConfig& config,
    const std::vector<StationaryWindow>& stationary);
}  // namespace inertial
inertial::Solution SolveInertialBatch(
    const EurocReader& reader, const std::filesystem::path& dataset,
    const std::filesystem::path& output, std::vector<StereoFrame>& frames,
    std::vector<Landmark>& points, const StereoConfig& config,
    const std::vector<StationaryWindow>& stationary,
    const std::function<void()>& checkpoint,
    const inertial::Calibration* calibrated = nullptr,
    const std::vector<StereoPoseGraphEdge>& loops = {});
void WriteInertialSolution(const std::filesystem::path& path,
                           const std::vector<StereoFrame>& frames,
                           const inertial::Solution& solution,
                           size_t first = 0);
}  // namespace keyframe
#endif
