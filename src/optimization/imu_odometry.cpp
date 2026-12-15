#include "tiger_vslam/imu_odometry.h"

#include "tiger_vslam/vislam_window.h"

namespace keyframe {
namespace {
bool Valid(const ImuSample& s) {
  return s.gyro.allFinite() && s.acceleration.allFinite();
}
constexpr int64_t kMaxGapNs = 20000000;
}  // namespace

void ImuOdometry::Advance(const ImuSample& packet) {
  const auto& a = *previous_;
  const double dt = (packet.timestamp - a.timestamp) * 1e-9;
  const Vector3 w = .5 * (a.gyro + packet.gyro) - state_.BiasValues().head<3>();
  const Vector3 acc = .5 * (a.acceleration + packet.acceleration) -
                      state_.BiasValues().tail<3>();
  Matrix3 half = Matrix3::Identity();
  if (w.norm() > 1e-12)
    half = Eigen::AngleAxisd(.5 * dt * w.norm(), w.normalized())
               .toRotationMatrix();
  const Matrix3 mid = state_.Rotation() * half;
  const Vector3 world = mid * acc + inertial::VislamWindow::Gravity();
  state_.SetPose(mid * half, state_.Position() + state_.Velocity() * dt +
                                 .5 * world * dt * dt);
  state_.Velocity() += world * dt;
  previous_ = packet;
}

bool ImuOdometry::Correct(const ImuSample& at, const inertial::State& state,
                          uint64_t segment) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!Valid(at) ||
      !Eigen::Map<const Eigen::VectorXd>(state.pose.data(), 15).allFinite() ||
      segment < segment_ ||
      (restart_after_gap_ns_ && at.timestamp < *restart_after_gap_ns_) ||
      (segment != segment_ && previous_ &&
       at.timestamp < previous_->timestamp) ||
      (segment == segment_ && previous_ && at.timestamp <= update_ns_))
    return false;
  if (segment != segment_) pending_.clear();
  while (!pending_.empty() && pending_.front().timestamp <= at.timestamp)
    pending_.pop_front();
  if (!pending_.empty() &&
      pending_.front().timestamp - at.timestamp > kMaxGapNs)
    return false;
  previous_ = at;
  restart_after_gap_ns_.reset();
  state_ = state;
  segment_ = segment;
  update_ns_ = at.timestamp;
  for (const auto& packet : pending_) Advance(packet);
  return true;
}

std::optional<ImuOdometrySample> ImuOdometry::Push(const ImuSample& packet) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!previous_ || packet.interpolated ||
      packet.timestamp <= previous_->timestamp)
    return std::nullopt;
  if (!Valid(packet) || packet.timestamp - previous_->timestamp > kMaxGapNs ||
      packet.timestamp - update_ns_ > 500000000 || pending_.size() >= 1024) {
    restart_after_gap_ns_ = packet.timestamp;
    previous_.reset();
    pending_.clear();
    return std::nullopt;
  }
  pending_.push_back(packet);
  Advance(packet);
  return ImuOdometrySample{packet.timestamp,
                           {state_.Rotation(), state_.Position()},
                           state_.Velocity(),
                           update_ns_,
                           segment_};
}
}  // namespace keyframe
