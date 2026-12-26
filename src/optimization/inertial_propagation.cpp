#include <algorithm>
#include <fstream>
#include <iomanip>
#include <stdexcept>

#include "tiger_vslam/inertial_batch.h"

namespace keyframe {
namespace inertial {
State Propagate(const State& initial, const Preintegration& delta,
                const Vector3& gravity) {
  State result = initial;
  result.SetPose(initial.Rotation() * delta.rotation.toRotationMatrix(),
                 initial.Position() + initial.Velocity() * delta.dt +
                     .5 * gravity * delta.dt * delta.dt +
                     initial.Rotation() * delta.position);
  result.Velocity() = initial.Velocity() + gravity * delta.dt +
                      initial.Rotation() * delta.velocity;
  return result;
}
State PropagateBackward(const State& end, const Preintegration& delta,
                        const Vector3& gravity) {
  // The preintegration is still in forward sensor time and expressed in
  // the earlier body frame. Recover the earlier velocity before position.
  const Matrix3 r = end.Rotation() * delta.rotation.toRotationMatrix().transpose();
  const Vector3 v = end.Velocity() - gravity * delta.dt - r * delta.velocity;
  State start = end;
  start.SetPose(r, end.Position() - v * delta.dt -
                       .5 * gravity * delta.dt * delta.dt - r * delta.position);
  start.Velocity() = v;
  return start;
}
State Condition(const State& predicted, const State& predicted_end,
                const State& start, const State& end, double alpha,
                double duration) {
  if (duration <= 0 || alpha < -1e-8 || alpha > 1 + 1e-8)
    throw std::runtime_error("Invalid inertial conditioning interval");
  alpha = std::clamp(alpha, 0.0, 1.0);
  State result = predicted;
  const Eigen::AngleAxisd correction(end.Rotation() *
                                     predicted_end.Rotation().transpose());
  const Matrix3 rotation =
      Eigen::AngleAxisd(alpha * correction.angle(), correction.axis())
          .toRotationMatrix() *
      predicted.Rotation();
  const Vector3 ep = end.Position() - predicted_end.Position();
  const Vector3 ev = end.Velocity() - predicted_end.Velocity();
  const double a2 = alpha * alpha, a3 = a2 * alpha;
  result.SetPose(rotation, predicted.Position() + (3 * a2 - 2 * a3) * ep +
                               (a3 - a2) * duration * ev);
  result.Velocity() +=
      (6 * alpha - 6 * a2) / duration * ep + (3 * a2 - 2 * alpha) * ev;
  result.BiasValues() =
      (1 - alpha) * start.BiasValues() + alpha * end.BiasValues();
  return result;
}
}  // namespace inertial
void WriteInertialSolution(const std::filesystem::path& path,
                           const std::vector<StereoFrame>& frames,
                           const inertial::Solution& solution, size_t first) {
  if (frames.size() != solution.states.size() || first > frames.size())
    throw std::runtime_error("Inertial state coverage mismatch");
  std::ofstream stream(path);
  if (!stream) throw std::runtime_error("Cannot write inertial diagnostics");
  stream << "timestamp_ns,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,gx,gy,gz,px,py,pz,"
            "qw,qx,qy,qz\n"
         << std::setprecision(16);
  for (size_t i = first; i < frames.size(); ++i) {
    const auto& state = solution.states[i];
    stream << frames[i].timestamp;
    for (int k = 0; k < 3; ++k) stream << ',' << state.Velocity()[k];
    for (int k = 0; k < 6; ++k) stream << ',' << state.BiasValues()[k];
    for (int k = 0; k < 3; ++k) stream << ',' << solution.gravity[k];
    for (int k = 0; k < 3; ++k) stream << ',' << state.Position()[k];
    const Eigen::Quaterniond q(state.Rotation());
    stream << ',' << q.w() << ',' << q.x() << ',' << q.y() << ',' << q.z()
           << '\n';
  }
  if (!stream) throw std::runtime_error("Failed writing inertial diagnostics");
}
bool OptimizeStereoInertial(const EurocReader& reader,
                            const std::filesystem::path& dataset,
                            const std::filesystem::path& output,
                            std::vector<StereoFrame>& frames,
                            std::vector<Landmark>& points,
                            const StereoConfig& config,
                            const std::function<void()>& checkpoint) {
  int stride = config.inertial_stride;
  std::vector<StationaryWindow> stationary;
  if (config.inertial_stationary)
    stationary =
        DetectStationary(frames, ImuData(dataset), reader.Read(0).left.size());
  WriteStationary(output / "stationary_windows.csv", stationary);
  if (stride <= 1 || frames.size() < 5) {
    return SolveInertialBatch(reader, dataset, output, frames, points, config,
                              stationary, checkpoint)
        .geometry_changed;
  }
  stride = std::min(stride, static_cast<int>((frames.size() - 1) / 2));
  std::vector<int> indices;
  std::vector<StereoFrame> selected;
  for (int i = 0; i < static_cast<int>(frames.size()); i += stride)
    indices.push_back(i);
  if (indices.back() != static_cast<int>(frames.size()) - 1)
    indices.push_back(static_cast<int>(frames.size()) - 1);
  for (int i : indices) selected.push_back(frames[i]);
  const auto coarse_output = output / "coarse";
  std::filesystem::create_directories(coarse_output);
  const auto solution =
      SolveInertialBatch(reader, dataset, coarse_output, selected, points,
                         config, stationary, checkpoint);
  ImuData imu(dataset);
  inertial::Solution full;
  full.gravity = solution.gravity;
  full.states.resize(frames.size());
  for (size_t k = 0; k + 1 < indices.size(); ++k) {
    if (checkpoint) checkpoint();
    const int begin = indices[k], end = indices[k + 1];
    auto predicted = solution.states[k];
    std::vector<inertial::State> interval{predicted};
    for (int i = begin + 1; i <= end; ++i) {
      const auto delta = Preintegrate(
          imu.Between(frames[i - 1].timestamp, frames[i].timestamp),
          imu.noise(), solution.states[k].BiasValues());
      predicted = inertial::Propagate(predicted, delta, full.gravity);
      interval.push_back(predicted);
    }
    const double duration =
        (frames[end].timestamp - frames[begin].timestamp) * 1e-9;
    for (int i = begin; i <= end; ++i) {
      const double alpha =
          double(frames[i].timestamp - frames[begin].timestamp) /
          (frames[end].timestamp - frames[begin].timestamp);
      full.states[i] = inertial::Condition(
          interval[i - begin], predicted, solution.states[k],
          solution.states[k + 1], alpha, duration);
    }
  }
  const Matrix3 body_from_rectified =
      reader.body_from_camera().topLeftCorner<3, 3>() *
      reader.rectification().transpose();
  const Vector3 camera_in_body =
      reader.body_from_camera().topRightCorner<3, 1>();
  bool changed = solution.points_changed;
  for (size_t i = 0; i < frames.size(); ++i) {
    const Matrix3 rotation = full.states[i].Rotation() * body_from_rectified;
    const Vector3 center =
        full.states[i].Position() + full.states[i].Rotation() * camera_in_body;
    const CameraPose pose{rotation.transpose(), -rotation.transpose() * center};
    changed |= frames[i].pose.rotation != pose.rotation ||
               frames[i].pose.translation != pose.translation;
    frames[i].pose = pose;
  }
  WriteInertialSolution(output / "inertial_states.csv", frames, full);
  return changed;
}
}  // namespace keyframe
