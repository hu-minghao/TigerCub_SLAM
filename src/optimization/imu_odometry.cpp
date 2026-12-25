#include "tiger_vslam/imu_odometry.h"

#include <algorithm>
#include <array>

#include "tiger_vslam/vislam_window.h"

namespace keyframe {
namespace {
bool Finite(const ImuSample& s) {
  return s.gyro.allFinite() && s.acceleration.allFinite();
}
constexpr int64_t kMaxGapNs = 20000000;
}  // namespace

void OdometryFrame::Rebase(const CameraPose& new_from_old,
                           int64_t timestamp_ns) {
  // T_ON T_NB = T_OG T_GB, including rotations about a nonzero pivot.
  odom_from_gravity_ = Compose(odom_from_gravity_, Inverse(new_from_old));
  last_ns_ = timestamp_ns;
}

ImuOdometrySample OdometryFrame::Project(ImuOdometrySample sample) {
  if (!last_ns_) return sample;
  if (sample.timestamp_ns < *last_ns_)
    throw std::logic_error("Non-monotonic odometry projection");
  last_ns_ = sample.timestamp_ns;
  // O stays fixed for the entire segment. A gravity refit changes T_GO,
  // not the path travelled in O. Relaxing this transform at packet rate
  // would introduce an apparent velocity absent from IMU propagation.
  const auto& transform = odom_from_gravity_;
  sample.odom_from_body = Compose(transform, sample.odom_from_body);
  sample.velocity = (transform.rotation * sample.velocity).eval();
  sample.gravity_from_odom = Inverse(transform);
  return sample;
}

bool ImuPropagation::Valid() const {
  return Finite(previous) && gyro_response.allFinite() &&
         Eigen::Map<const Eigen::VectorXd>(state.pose.data(), 15).allFinite();
}

bool ImuPropagation::Advance(const ImuSample& packet) {
  const auto& a = previous;
  if (!Finite(packet) || packet.interpolated || packet.timestamp <= a.timestamp ||
      packet.timestamp - a.timestamp > kMaxGapNs)
    return false;
  const double dt = (packet.timestamp - a.timestamp) * 1e-9;
  const Vector3 w = gyro_response *
                    (.5 * (a.gyro + packet.gyro) - state.BiasValues().head<3>());
  const Vector3 acc = .5 * (a.acceleration + packet.acceleration) -
                      state.BiasValues().tail<3>();
  Matrix3 half = Matrix3::Identity();
  if (w.norm() > 1e-12)
    half = Eigen::AngleAxisd(.5 * dt * w.norm(), w.normalized())
               .toRotationMatrix();
  const Matrix3 mid = state.Rotation() * half;
  const Vector3 world = mid * acc + inertial::VislamWindow::Gravity();
  state.SetPose(mid * half, state.Position() + state.Velocity() * dt +
                                 .5 * world * dt * dt);
  state.Velocity() += world * dt;
  previous = packet;
  return Valid();
}

bool ImuPropagation::AlignOutput(const ImuPropagation& old,
                                 OdometryFrame& frame) const {
  auto predicted = old;
  if (previous.timestamp != predicted.previous.timestamp) {
    auto endpoint = previous;
    endpoint.interpolated = false;
    if (!predicted.Advance(endpoint)) return false;
  }
  const CameraPose before{predicted.state.Rotation(), predicted.state.Position()};
  const CameraPose after{state.Rotation(), state.Position()};
  frame.Rebase(Compose(after, Inverse(before)), previous.timestamp);
  return true;
}

ImuOdometrySample ImuPropagation::Sample(int64_t anchor_ns,
                                         uint64_t segment) const {
  return {previous.timestamp, {state.Rotation(), state.Position()},
          state.Velocity(), anchor_ns, segment};
}

bool ImuOdometry::Correct(const ImuSample& at, const inertial::State& state,
                          uint64_t segment, OdometryFrame* continuing_output,
                          const Matrix3& gyro_response) {
  ImuPropagation candidate{at, state, gyro_response};
  if (!candidate.Valid()) return false;
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    if (segment < segment_ ||
        (restart_after_gap_ns_ && at.timestamp < *restart_after_gap_ns_) ||
        (segment != segment_ && live_ && at.timestamp < live_->previous.timestamp) ||
        (segment == segment_ && live_ && at.timestamp <= update_ns_))
      return false;
    if (segment != segment_ || !live_) {
      if (continuing_output &&
          (!live_ || !candidate.AlignOutput(*live_, *continuing_output)))
        *continuing_output = {};
      pending_.clear();
      evicted_ns_.reset();
      break;
    }
    // A late correction must never jump over an evicted physical packet.
    // The live estimate remains usable until a newer correction arrives.
    const auto cursor = candidate.previous.timestamp;
    if (evicted_ns_ && cursor < *evicted_ns_) return false;
    if (live_->previous.timestamp <= cursor) break;
    auto next = std::upper_bound(
        pending_.begin(), pending_.end(), cursor,
        [](int64_t t, const ImuSample& packet) { return t < packet.timestamp; });
    if (next == pending_.end()) return false;
    std::array<ImuSample, 32> batch;
    const auto n = std::min<size_t>(batch.size(), pending_.end() - next);
    std::copy_n(next, n, batch.begin());
    lock.unlock();
    for (size_t i = 0; i < n; ++i)
      if (!candidate.Advance(batch[i])) return false;
    lock.lock();
  }
  live_ = candidate;
  restart_after_gap_ns_.reset();
  segment_ = segment;
  update_ns_ = at.timestamp;
  return true;
}

std::optional<ImuOdometrySample> ImuOdometry::Push(const ImuSample& packet) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!live_ || packet.interpolated ||
      packet.timestamp <= live_->previous.timestamp)
    return std::nullopt;
  if (!live_->Advance(packet)) {
    restart_after_gap_ns_ = packet.timestamp;
    live_.reset();
    pending_.clear();
    evicted_ns_.reset();
    return std::nullopt;
  }
  // Bound replay memory, never the duration of continuous propagation.
  if (pending_.size() == 1024) {
    evicted_ns_ = pending_.front().timestamp;
    pending_.pop_front();
  }
  pending_.push_back(packet);
  return live_->Sample(update_ns_, segment_);
}
}  // namespace keyframe
