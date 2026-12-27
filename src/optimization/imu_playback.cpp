#include "tiger_vslam/imu_playback.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace keyframe {
namespace {
constexpr auto kControlPoll = std::chrono::milliseconds(5);

int64_t SteadyNs(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch())
      .count();
}
}  // namespace

ImuPlayback::ImuPlayback(const ImuData& imu, ImuOdometryCallback publish,
                         std::function<double()> speed, ImuOdometryCallback record,
                         ClockPolicy policy)
    : imu_(imu),
      packets_(imu.packets()),
      speed_(std::move(speed)),
      policy_(policy),
      subscriber_(std::move(publish)),
      recorder_(std::move(record)) {
  try {
    for (auto* sink : {&subscriber_, &recorder_})
      if (sink->consume)
        sink->worker = std::thread(&ImuPlayback::Drain, this, std::ref(*sink));
    thread_ = std::thread(&ImuPlayback::Run, this);
  } catch (...) {
    Stop();
    throw;
  }
}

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

void ImuPlayback::Fail() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!error_) error_ = std::current_exception();
  stopping_ = true;
  changed_.notify_all();
}

void ImuPlayback::Stop() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
    changed_.notify_all();
  }
  if (thread_.joinable()) thread_.join();
  for (auto* sink : {&subscriber_, &recorder_})
    if (sink->worker.joinable()) sink->worker.join();
  Check();
  if (subscriber_.missed || recorder_.missed)
    throw std::runtime_error("IMU output overflow: callback=" +
                             std::to_string(subscriber_.missed) + " log=" +
                             std::to_string(recorder_.missed));
}

void ImuPlayback::Drain(Sink& sink) {
  try {
    for (;;) {
      std::unique_lock<std::mutex> lock(mutex_);
      changed_.wait(lock, [&] { return stopping_ || sink.size; });
      if (!sink.size) return;
      auto sample = sink.ring[sink.head];
      sink.head = (sink.head + 1) % sink.ring.size();
      --sink.size;
      lock.unlock();
      sample.dispatched_steady_ns = SteadyNs(Clock::now());
      sink.consume(sample);
    }
  } catch (...) {
    Fail();
  }
}

void ImuPlayback::ResetLocked() {
  ++revision_;
  propagation_.reset();
  latest_.reset();
  changed_.notify_all();
}

void ImuPlayback::Invalidate() {
  std::lock_guard<std::mutex> lock(mutex_);
  ResetLocked();
}

void ImuPlayback::Correct(int64_t time_ns, const inertial::State& state,
                          uint64_t segment, int64_t end_ns,
                          const std::optional<CameraPose>& rebase,
                          const ImuDisplayAnchor& display,
                          const Matrix3& gyro_response,
                          const CameraPose& loop_correction,
                          double gravity_magnitude) {
  ImuPropagation candidate{imu_.At(time_ns), state, gyro_response, gravity_magnitude};
  if (!candidate.Valid()) throw std::logic_error("Invalid IMU playback state");
  size_t cursor = std::upper_bound(
      packets_.begin(), packets_.end(), time_ns,
      [](int64_t t, const ImuSample& s) { return t < s.timestamp; }) - packets_.begin();
  std::unique_lock<std::mutex> lock(mutex_);
  Check();
  if (stopping_ || segment < segment_ ||
      (segment == segment_ && propagation_ && time_ns <= anchor_))
    return;
  // A visual-only window rebuild can leave the packet clock running.
  // Reintegrate to its head without rewinding deadlines or republishing.
  const bool continuous = propagation_ && time_ns > anchor_ && cursor <= next_;
  bool reanchored = false;
  if (!propagation_ || (segment != segment_ && !continuous)) {
    frame_ = {};
    latest_.reset();
    segment_ = segment;
    next_ = cursor;
    requested_ = lookahead_ns_ = clock_ns_ = time_ns;
    deadline_ = Clock::now();
  } else {
    // Immutable input allows arbitrarily late corrections without locking
    // the packet clock during re-integration. Catch up again if it moved.
    const auto revision = revision_;
    // A positive clock update at the last camera can extend the previous
    // end of playback across a physical packet. Publish it on the old state
    // before installing the new anchor, including in single-step mode.
    if (cursor > next_ && time_ns > end_ && time_ns <= end_ns) {
      end_ = end_ns;
      requested_ = time_ns;
      changed_.notify_all();
      changed_.wait(lock, [&] {
        return stopping_ || revision != revision_ || next_ >= cursor;
      });
      Check();
      if (stopping_ || revision != revision_) return;
    }
    while (cursor < next_) {
      const auto end = next_;
      lock.unlock();
      for (; cursor < end; ++cursor)
        if (!candidate.Advance(packets_[cursor]))
          throw std::logic_error("Invalid interval in IMU correction");
      lock.lock();
      Check();
      if (stopping_ || revision != revision_) return;
    }
    if (cursor > next_)
      throw std::logic_error("IMU correction ahead of packet clock");
    if (segment != segment_) {
      // Both cursors now describe the same instant, even for a late solve.
      // Keep the odometry pose continuous. The gravity pose still carries
      // the complete correction and the segment marker remains visible.
      reanchored = candidate.AlignOutput(*propagation_, frame_);
      if (!reanchored) frame_ = {};
      segment_ = segment;
      latest_.reset();
    }
  }
  // Install navigation, gravity rebase and display anchor as one revision.
  propagation_ = candidate;
  ++revision_;
  if (rebase && !reanchored)
    frame_.Rebase(*rebase, std::max(time_ns, last_sent_));
  display_ = display;
  loop_correction_ = loop_correction;
  anchor_ = time_ns;
  end_ = end_ns;
  changed_.notify_all();
}

bool ImuPlayback::HasReached(int64_t time_ns) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return propagation_ && last_sent_ >= time_ns;
}

std::optional<ImuOdometrySample> ImuPlayback::Latest() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return latest_;
}

int64_t ImuPlayback::PredictionAgeNs() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return propagation_ ? std::max<int64_t>(0, last_sent_ - anchor_) : 0;
}

void ImuPlayback::WaitForImage(int64_t time_ns, int64_t horizon_ns,
                               bool pace_startup) {
  std::unique_lock<std::mutex> lock(mutex_);
  // The IMU worker has nothing to propagate until Correct() receives the
  // first metric state. Use the actual selected timestamps in the meantime.
  // Correct() resets the clock, so the two pacing mechanisms never overlap.
  if (pace_startup && policy_ == ClockPolicy::kImageSynchronized &&
      !propagation_ && !last_sent_) {
    const auto previous = requested_;
    const auto base = deadline_;
    while (!error_ && !stopping_ && !propagation_) {
      const auto now = Clock::now();
      const double speed = speed_ ? speed_() : 1.;
      if (!std::isfinite(speed))
        throw std::invalid_argument("Nonfinite image playback rate");
      if (base == Clock::time_point{} || speed <= 0 || time_ns <= previous ||
          time_ns - previous > 250000000) {
        deadline_ = now;
        break;
      }
      const auto period = std::chrono::nanoseconds(
          std::llround((time_ns - previous) / speed));
      const auto due = base + period;
      if (now >= due) {
        // Until the first metric state, a slow visual initialization
        // frame must not delay every later exposure by the same amount.
        // Keep the selected camera clock during short overruns. Rebase
        // after a long pause, without changing the IMU packet clock below.
        deadline_ = now - due > std::chrono::seconds(1) ? now : due;
        break;
      }
      changed_.wait_until(lock, std::min(due, now + kControlPoll));
    }
  }
  requested_ = time_ns;
  lookahead_ns_ = std::max(time_ns, horizon_ns);
  changed_.notify_all();
  changed_.wait(lock, [&] {
    return error_ || stopping_ || !propagation_ || next_ == packets_.size() ||
           packets_[next_].timestamp > std::min(time_ns, end_);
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
      // A bounded lead lets the packet clock run during image processing.
      // Correct() replays a late anchor internally, with no duplicate output.
      const auto limit = speed > 0 ? lookahead_ns_ : requested_;
      if (policy_ == ClockPolicy::kImageSynchronized &&
          packet.timestamp > std::max(requested_, limit)) {
        changed_.wait(lock);
        continue;
      }
      if (speed <= 0 && packet.timestamp > requested_) {
        changed_.wait_for(lock, kControlPoll);
        deadline_ = Clock::now();
        continue;
      }
      // A file gap is known before sleeping. Do not wait out a missing
      // interval, especially when the next valid packet is minutes away.
      if (!packet.Follows(clock_ns_)) {
        ResetLocked();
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
      if (!propagation_->Advance(packet)) {
        ResetLocked();
        continue;
      }
      // A new segment can start behind the old propagation head.
      if (packet.timestamp <= last_sent_) {
        changed_.notify_all();
        continue;
      }
      const auto raw = propagation_->Sample(anchor_, segment_);
      auto sample = frame_.Project(raw);
      sample.Reexpress(loop_correction_);
      sample.reference_frame = display_.frame;
      sample.reference_from_body =
          Compose(display_.camera_from_gravity, raw.odom_from_body);
      sample.reference_from_body.translation /= display_.scale;
      sample.scheduled_steady_ns = SteadyNs(due);
      sample.received_steady_ns = SteadyNs(now);
      sample.published_steady_ns = SteadyNs(Clock::now());
      last_sent_ = packet.timestamp;
      latest_ = sample;
      for (auto* sink : {&subscriber_, &recorder_}) {
        if (!sink->consume) continue;
        // Never let a stalled consumer block propagation or its peer.
        // Report any overwritten records explicitly at shutdown.
        if (sink->size == sink->ring.size()) {
          ++sink->missed;
          sink->head = (sink->head + 1) % sink->ring.size();
          --sink->size;
        }
        sink->ring[(sink->head + sink->size) % sink->ring.size()] = sample;
        ++sink->size;
      }
      changed_.notify_all();
    }
  } catch (...) {
    Fail();
  }
}
}  // namespace keyframe
