#include "vislam_rig.h"

#include <Eigen/Eigenvalues>

namespace keyframe::inertial {
namespace {
Matrix3 Cross(const Vector3& x) {
  Matrix3 m;
  m << 0, -x.z(), x.y(), x.z(), 0, -x.x(), -x.y(), x.x(), 0;
  return m;
}
int Mask(const RigState& r) {
  return int(r.clock) + 2 * int(r.rotation) + 4 * int(r.translation);
}
}  // namespace

bool RigSchedule::Prepare(const StereoConfig& config,
                          const Preintegration& edge, const WindowFrame& frame,
                          const State& previous, bool joint, RigState& rig) {
  rig.rotation = rig.translation = rig.clock = false;
  if (frame.stationary) {
    samples_.clear();
    inconsistent_ = 0;
    return false;
  }
  const auto prediction = Propagate(previous, edge, VislamWindow::Gravity(config.gravity_magnitude));
  return Observe(config, edge, frame.from_previous, rig, joint,
                 Eigen::AngleAxisd(prediction.Rotation().transpose() *
                                   frame.state.Rotation()).angle(),
                 (prediction.Position() - frame.state.Position()).norm());
}

bool RigSchedule::Observe(const StereoConfig& config, const Preintegration& edge,
                          const std::vector<ImuSample>& packets, RigState& rig,
                          bool joint, double angle_error, double position_error) {
  rig.rotation = rig.translation = rig.clock = false;
  if (packets.size() < 2 || edge.dt <= 0 || edge.dt > .2) {
    samples_.clear();
    inconsistent_ = 0;
    return false;
  }
  const auto stamp = packets.back().timestamp - rig.OffsetNs();
  const Eigen::AngleAxisd aa(edge.rotation);
  samples_.push_back({stamp, aa.axis() * (aa.angle() / edge.dt),
                      (packets.back().gyro - packets.front().gyro) / edge.dt,
                      angle_error, position_error});
  // Keep the full 1.5 s excitation interval after removing both filter
  // margins. Only past measurements are used.
  constexpr int64_t radius = 250000000;
  const int64_t horizon = 1500000000 + (config.vehicle_motion ? 2 * radius : 0);
  while (samples_.size() > 100 || stamp - samples_.front().time > horizon)
    samples_.pop_front();
  if (!joint || samples_.size() < 10 ||
      (last_ && (stamp - *last_ + 1000) * config.calibration_update_hz < 1e9))
    return false;
  last_ = stamp;
  // Chassis vibration creates large, almost isotropic packet derivatives
  // even on a straight road. Test the observable part of the motion over
  // several exposures. Use the same smoothed rate for the lever arm,
  // angular acceleration and clock tests. Never filter the actual IMU edge.
  std::deque<Sample> sustained;
  if (config.vehicle_motion) {
    for (const auto& s : samples_) {
      if (s.time - samples_.front().time < radius ||
          samples_.back().time - s.time < radius) continue;
      Vector3 sum = Vector3::Zero();
      double weight = 0.;
      for (const auto& other : samples_) {
        const double w = 1. - double(std::abs(s.time - other.time)) / radius;
        if (w <= 0.) continue;
        sum += w * other.rate;
        weight += w;
      }
      sustained.push_back(s);
      sustained.back().rate = sum / weight;
    }
    if (sustained.size() < 6) return false;
    for (size_t i = 0; i < sustained.size(); ++i) {
      const auto& a = sustained[i ? i - 1 : i];
      const auto& b = sustained[std::min(i + 1, sustained.size() - 1)];
      if (a.time >= b.time) return false;
      sustained[i].acceleration = (b.rate - a.rate) * (1.e9 / (b.time - a.time));
    }
  }
  const auto& motion = config.vehicle_motion ? sustained : samples_;
  Vector3 rate = Vector3::Zero(), alpha = Vector3::Zero();
  Matrix3 lever = Matrix3::Zero();
  double angular = 0, position = 0;
  const auto lever_jac = [](const Sample& s) -> Matrix3 {
    const Matrix3 w = Cross(s.rate);
    return Cross(s.acceleration) + w * w;
  };
  const double n = motion.size();
  for (const auto& s : motion) {
    rate += s.rate / n;
    alpha += s.acceleration / n;
    lever += lever_jac(s) / n;
    angular += s.angle_error / n;
    position += s.position_error / n;
  }
  // Remove the constant part that could be explained by a bias. A
  // single rotation axis cannot identify all three mounting angles.
  Matrix3 rot = Matrix3::Zero(), arm = Matrix3::Zero();
  Vector3 cross = Vector3::Zero();
  double clock = 0, variance = 0;
  for (const auto& s : motion) {
    const Vector3 w = s.rate - rate, a = s.acceleration - alpha;
    const Matrix3 r = Cross(w), l = lever_jac(s) - lever;
    rot += r.transpose() * r / n;
    arm += l.transpose() * l / n;
    cross += r.transpose() * a / n;
    clock += a.squaredNorm() / n;
    variance += w.squaredNorm() / n;
  }
  const bool multiple_axes =
      rot.selfadjointView<Eigen::Lower>().eigenvalues().minCoeff() > .0025;
  rig.rotation = config.EstimateRotation() && multiple_axes;
  if (rig.rotation) clock -= cross.dot(rot.ldlt().solve(cross));
  rig.clock = config.estimate_time_offset && variance > .0064 && clock > .64;
  rig.translation =
      config.EstimateTranslation() && (!config.vehicle_motion || multiple_axes) &&
      variance > .04 &&
      arm.selfadjointView<Eigen::Lower>().eigenvalues().minCoeff() > 1.;
  const int mask = Mask(rig);
  if (!mask) return false;
  if (frozen()) {
    inconsistent_ = (angular > .003 || position > .015) ? inconsistent_ + 1 : 0;
    if (!(mask & ~stable_mask_) && inconsistent_ < 3) {
      rig.rotation = rig.translation = rig.clock = false;
      return false;
    }
    stable_ = inconsistent_ = 0;
  }
  return true;
}

void RigSchedule::Accepted(const RigState& before, const RigState& after) {
  const int mask = Mask(after);
  if (!mask) return;
  const RigVector dx = after.x - before.x;
  const bool small = dx.head<3>().norm() < .00005 &&
                     dx.segment<3>(3).norm() < .00005 &&
                     std::abs(dx[6]) < .00001;
  stable_ = small ? (mask == stable_mask_ ? stable_ + 1 : 1) : 0;
  stable_mask_ = mask;
}
}  // namespace keyframe::inertial
