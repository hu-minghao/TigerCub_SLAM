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
  if (frame.stationary || frame.from_previous.size() < 2 || edge.dt <= 0 ||
      edge.dt > .2) {
    samples_.clear();
    inconsistent_ = 0;
    return false;
  }
  const auto& packets = frame.from_previous;
  const auto stamp = packets.back().timestamp - rig.OffsetNs();
  const Eigen::AngleAxisd aa(edge.rotation);
  const auto prediction = Propagate(previous, edge, VislamWindow::Gravity());
  samples_.push_back({stamp, aa.axis() * (aa.angle() / edge.dt),
                      (packets.back().gyro - packets.front().gyro) / edge.dt,
                      Eigen::AngleAxisd(prediction.Rotation().transpose() *
                                        frame.state.Rotation())
                          .angle(),
                      (prediction.Position() - frame.state.Position()).norm()});
  while (samples_.size() > 100 || stamp - samples_.front().time > 1500000000)
    samples_.pop_front();
  if (!joint || samples_.size() < 10 ||
      (last_ && (stamp - *last_ + 1000) * config.calibration_update_hz < 1e9))
    return false;
  last_ = stamp;
  Vector3 rate = Vector3::Zero(), alpha = Vector3::Zero();
  Matrix3 lever = Matrix3::Zero();
  double angular = 0, position = 0;
  const auto lever_jac = [](const Sample& s) -> Matrix3 {
    const Matrix3 w = Cross(s.rate);
    return Cross(s.acceleration) + w * w;
  };
  const double n = samples_.size();
  for (const auto& s : samples_) {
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
  for (const auto& s : samples_) {
    const Vector3 w = s.rate - rate, a = s.acceleration - alpha;
    const Matrix3 r = Cross(w), l = lever_jac(s) - lever;
    rot += r.transpose() * r / n;
    arm += l.transpose() * l / n;
    cross += r.transpose() * a / n;
    clock += a.squaredNorm() / n;
    variance += w.squaredNorm() / n;
  }
  rig.rotation =
      config.EstimateRotation() &&
      rot.selfadjointView<Eigen::Lower>().eigenvalues().minCoeff() > .0025;
  if (rig.rotation) clock -= cross.dot(rot.ldlt().solve(cross));
  rig.clock = config.estimate_time_offset && variance > .0064 && clock > .64;
  rig.translation =
      config.EstimateTranslation() && variance > .04 &&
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
