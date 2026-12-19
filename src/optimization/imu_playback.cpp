#include "tiger_vslam/imu_playback.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace keyframe {
namespace {
// ImuOdometry refuses propagation beyond 500 ms without a valid anchor.
// Bound file replay before this point instead of extrapolating indefinitely.
constexpr int64_t kMaxLeadNs = 400000000;
constexpr auto kControlPoll = std::chrono::milliseconds(5);
}  // namespace

ImuPlayback::ImuPlayback(const ImuData& imu, ImuOdometryCallback publish,
                         std::function<double()> speed)
    : imu_(imu),
      packets_(imu.packets()),
      publish_(std::move(publish)),
      speed_(std::move(speed)),
      thread_(&ImuPlayback::Run, this) {}

ImuPlayback::~ImuPlayback() {
  try {
    Stop();
  } catch (...) {
    // Stop() reports worker exceptions on normal exit. Never throw on unwind.
  }
}

void ImuPlayback::Check() const {
  if (error_) std::rethrow_exception(error_);
}

void ImuPlayback::Stop() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
    changed_.notify_all();
  }
  if (thread_.joinable()) thread_.join();
  Check();
}

void ImuPlayback::Invalidate() {
  std::lock_guard<std::mutex> lock(mutex_);
  propagation_.reset();
  changed_.notify_all();
}

void ImuPlayback::Correct(int64_t time_ns, const inertial::State& state,
                          uint64_t segment, int64_t end_ns,
                          const std::optional<CameraPose>& rebase,
                          const ImuDisplayAnchor& display) {
  const auto at = imu_.At(time_ns);
  std::lock_guard<std::mutex> lock(mutex_);
  Check();
  if (stopping_ || segment < segment_ ||
      (segment == segment_ && propagation_ && time_ns <= anchor_))
    return;
  if (!propagation_ || segment != segment_) {
    propagation_ = std::make_unique<ImuOdometry>();
    frame_ = {};
    segment_ = segment;
    next_ = std::upper_bound(
                packets_.begin(), packets_.end(), time_ns,
                [](int64_t t, const ImuSample& s) { return t < s.timestamp; }) -
            packets_.begin();
    requested_ = clock_ns_ = time_ns;
    deadline_ = Clock::now();
  }
  if (!propagation_->Correct(at, state, segment))
    throw std::logic_error("Invalid IMU playback correction");
  if (rebase) frame_.Rebase(*rebase, std::max(time_ns, last_sent_));
  display_ = display;
  anchor_ = time_ns;
  end_ = end_ns;
  changed_.notify_all();
}

bool ImuPlayback::HasReached(int64_t time_ns) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return propagation_ && !sending_ && last_sent_ >= time_ns;
}

int64_t ImuPlayback::PredictionAgeNs() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return propagation_ ? std::max<int64_t>(0, last_sent_ - anchor_) : 0;
}

void ImuPlayback::WaitForImage(int64_t time_ns) {
  std::unique_lock<std::mutex> lock(mutex_);
  requested_ = time_ns;
  changed_.notify_all();
  changed_.wait(lock, [&] {
    return error_ || stopping_ || !propagation_ ||
           (next_ < packets_.size() &&
            packets_[next_].timestamp - anchor_ > kMaxLeadNs) ||
           (!sending_ && (next_ == packets_.size() ||
                          packets_[next_].timestamp > std::min(time_ns, end_)));
  });
  Check();
}

void ImuPlayback::Run() {
  try {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stopping_) {
      if (!propagation_ || next_ == packets_.size() ||
          packets_[next_].timestamp > end_) {
        changed_.wait(lock);
        continue;
      }
      const auto& packet = packets_[next_];
      const double speed = speed_ ? speed_() : 1.;
      if (!std::isfinite(speed))
        throw std::invalid_argument("Nonfinite IMU playback rate");
      // A single step while paused may release exactly one image interval.
      if ((speed <= 0 && packet.timestamp > requested_) ||
          packet.timestamp - anchor_ > kMaxLeadNs) {
        changed_.wait_for(lock, kControlPoll);
        deadline_ = Clock::now();
        continue;
      }
      if (packet.timestamp - clock_ns_ > 20000000) {
        propagation_.reset();
        changed_.notify_all();
        continue;
      }
      const auto period = std::chrono::nanoseconds(
          speed > 0 ? std::llround((packet.timestamp - clock_ns_) / speed) : 0);
      const auto due = deadline_ + period;
      const auto now = Clock::now();
      if (due > now) {
        changed_.wait_until(lock, std::min(due, now + kControlPoll));
        continue;
      }
      // Do not generate a burst of overdue packets after a long OS stall.
      deadline_ = now - due > period ? now : due;
      clock_ns_ = packet.timestamp;
      ++next_;
      auto raw = propagation_->Push(packet);
      if (!raw) {
        propagation_.reset();
        changed_.notify_all();
        continue;
      }
      // A new segment can start behind the old propagation head.
      if (packet.timestamp <= last_sent_) {
        changed_.notify_all();
        continue;
      }
      auto sample = frame_.Project(*raw);
      // Before Project(), raw is T_GB. Re-express it at its own VI anchor
      // so a later loop correction can move the displayed segment with cam0.
      sample.reference_frame = display_.frame;
      sample.reference_from_body =
          Compose(display_.camera_from_gravity, raw->odom_from_body);
      sample.reference_from_body.translation /= display_.scale;
      last_sent_ = packet.timestamp;
      sending_ = true;
      lock.unlock();
      sample.published_steady_ns =
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              Clock::now().time_since_epoch())
              .count();
      publish_(sample);
      lock.lock();
      sending_ = false;
      changed_.notify_all();
    }
  } catch (...) {
    std::lock_guard<std::mutex> lock(mutex_);
    error_ = std::current_exception();
    changed_.notify_all();
  }
}
}  // namespace keyframe
