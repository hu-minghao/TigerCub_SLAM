#include "tiger_vslam/run_logging.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include "tiger_vslam/runtime_cancellation.h"
#include "tiger_vslam/prior_map.h"
#include "../map/vi_map_session.h"

namespace keyframe {
namespace {
const char* Label(LogLevel level) {
  switch (level) {
    case LogLevel::kDebug:
      return "DEBUG";
    case LogLevel::kInfo:
      return "INFO";
    case LogLevel::kWarning:
      return "WARN";
    case LogLevel::kError:
      return "ERROR";
    case LogLevel::kOff:
      return "OFF";
  }
  return "UNKNOWN";
}

class RunLogger {
 public:
  RunLogger(const std::filesystem::path& output, LogLevel level)
      : level_(level) {
    if (level == LogLevel::kOff) return;
    std::filesystem::create_directories(output);
    file_.open(output / "run.log", std::ios::app);
    if (!file_) throw std::runtime_error("Cannot open TigerVSLAM run.log");
    writer_ = std::thread([this] { Drain(); });
  }
  ~RunLogger() {
    if (!writer_.joinable()) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      finished_ = true;
    }
    ready_.notify_one();
    writer_.join();
  }

  bool Enabled(LogLevel level) const {
    return level >= level_ && level_ != LogLevel::kOff;
  }

  void Write(LogLevel level, std::string message) {
    if (!Enabled(level)) return;
    const auto time = std::chrono::system_clock::now().time_since_epoch();
    const auto unix_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(time).count();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      constexpr size_t kQueueCapacity = 256;
      if (events_.size() == kQueueCapacity) {
        // Reserve space for important events by evicting quieter entries.
        const auto quieter = std::find_if(
            events_.begin(), events_.end(),
            [level](const Event& event) { return event.level < level; });
        ++dropped_;
        if (quieter == events_.end()) return;
        events_.erase(quieter);
      }
      events_.push_back({level, unix_ms, std::move(message)});
    }
    ready_.notify_one();
  }

 private:
  struct Event {
    LogLevel level;
    int64_t unix_ms;
    std::string message;
  };
  void Drain() {
    while (true) {
      std::deque<Event> batch;
      size_t dropped = 0;
      bool finished;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return finished_ || !events_.empty(); });
        batch.swap(events_);
        dropped = std::exchange(dropped_, 0);
        finished = finished_;
      }
      for (const auto& event : batch) {
        file_ << event.unix_ms << ' ' << Label(event.level) << ' '
              << event.message << '\n';
        if (event.level >= LogLevel::kInfo)
          std::clog << "[TigerVSLAM " << Label(event.level) << "] "
                    << event.message << '\n';
      }
      std::clog.flush();
      if (dropped) file_ << "WARN log_events_dropped=" << dropped << '\n';
      file_.flush();
      if (finished) return;
    }
  }

  const LogLevel level_;
  std::ofstream file_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Event> events_;
  size_t dropped_ = 0;
  bool finished_ = false;
  std::thread writer_;
};

void LogPose(RunLogger& logger, const StereoFrame& frame,
             const OnlinePoseSample& pose) {
  const Eigen::Quaterniond rotation(pose.map_from_body.rotation);
  std::ostringstream line;
  line << std::fixed << std::setprecision(6) << "pose frame=" << pose.frame
       << " timestamp_ns=" << pose.timestamp_ns << " tracking=" << frame.status
       << " map_xyz_m=[" << pose.map_from_body.translation.transpose()
       << "] map_qxyzw=[" << rotation.coeffs().transpose() << ']';
  if (const auto& prior = pose.prior_map) {
    line << " prior=" << prior->name() << " prior_revision=" << prior->revision;
    if (prior->valid())
      line << " prior_xyz_m=[" << prior->map_from_body.translation.transpose()
           << "] prior_qxyzw=[" << Eigen::Quaterniond(prior->map_from_body.rotation).coeffs().transpose()
           << "] prior_inliers=" << prior->inliers;
  }
  logger.Write(LogLevel::kInfo, line.str());
}

void LogFrame(RunLogger& logger, const StereoFrame& frame,
              const FrameDiagnostics& diagnostics) {
  if (diagnostics.tracking_state == TrackingState::kLost ||
      diagnostics.relocalized) {
    logger.Write(LogLevel::kWarning,
                 "frame=" + std::to_string(frame.id) + " tracking=" +
                     frame.status + " reason=" + diagnostics.tracking_reason);
  }
  if (!logger.Enabled(LogLevel::kDebug)) return;
  std::ostringstream line;
  line << std::setprecision(8) << "frame=" << frame.id
       << " timestamp_ns=" << frame.timestamp << " tracking=" << frame.status
       << " keyframe=" << frame.keyframe
       << " observations=" << frame.observations.size()
       << " stereo=" << diagnostics.tracking_quality.stereo_observations
       << " inliers=" << diagnostics.pose.refined_inliers
       << " new_points=" << diagnostics.new_points
       << " frame_ms=" << diagnostics.milliseconds;
  if (diagnostics.online_pose) {
    const auto& pose = *diagnostics.online_pose;
    const Eigen::Quaterniond q(pose.map_from_body.rotation);
    line << " map_xyz=[" << pose.map_from_body.translation.transpose()
         << "] map_qxyzw=[" << q.coeffs().transpose()
         << "] map_revision=" << pose.map_revision
         << " global_epoch=" << pose.global_epoch;
  }
  if (diagnostics.backend) {
    line << " snapshot_wait_ms=" << diagnostics.backend->snapshot_wait_ms
         << " commit_wait_ms=" << diagnostics.backend->commit_wait_ms;
    if (diagnostics.backend->local_ba && diagnostics.backend->local_ba->worker)
      line << " local_ba_running="
           << diagnostics.backend->local_ba->worker->running;
  }
  logger.Write(LogLevel::kDebug, line.str());
}
}  // namespace

LogLevel ParseLogLevel(const std::string& level) {
  if (level == "debug") return LogLevel::kDebug;
  if (level == "info") return LogLevel::kInfo;
  if (level == "warning" || level == "warn") return LogLevel::kWarning;
  if (level == "error") return LogLevel::kError;
  if (level == "off") return LogLevel::kOff;
  throw std::invalid_argument(
      "Expected log level debug, info, warning, error or off");
}

void RunLoggedStereo(const StereoSequence* sequence,
                     const std::filesystem::path& euroc_dataset,
                     const std::filesystem::path& output,
                     const StereoConfig& config, LogLevel log_level,
                     int pose_every, PipelineHooks hooks) {
  prior::CheckPath(config, output);
  const auto run = [&] {
    // GUI sequences may also carry a dataset directory for ground truth.
    // Only the VI backend consumes it as an IMU source.
    if (sequence)
      RunStereo(*sequence, output, config, hooks,
                config.online_vislam ? euroc_dataset : std::filesystem::path{});
    else
      ProcessEuroc(euroc_dataset, output, config, hooks);
  };
  if (log_level == LogLevel::kOff) {
    run();
    return;
  }
  RunLogger logger(output, log_level);
  hooks.started = [&logger, next = std::move(hooks.started)](
                      const StereoSequence& input, int count) {
    logger.Write(LogLevel::kInfo,
                 "start frames=" + std::to_string(count) +
                     (input.imageMode() == StereoImageMode::kRawModel
                          ? " camera=raw"
                          : " camera=rectified"));
    if (next) next(input, count);
  };
  hooks.frame_summary = [&logger, pose_every,
                         next = std::move(hooks.frame_summary),
                         next_debug = std::chrono::steady_clock::time_point{}](
                            const StereoFrame& frame,
                            const FrameDiagnostics& diagnostics) mutable {
    if (pose_every > 0 && frame.id % pose_every == 0 &&
        diagnostics.online_pose && logger.Enabled(LogLevel::kInfo))
      LogPose(logger, frame, *diagnostics.online_pose);
    const auto now = std::chrono::steady_clock::now();
    if (now >= next_debug || frame.keyframe || diagnostics.relocalized ||
        diagnostics.tracking_state == TrackingState::kLost) {
      LogFrame(logger, frame, diagnostics);
      next_debug = now + std::chrono::milliseconds(50);
    }
    if (next) next(frame, diagnostics);
  };
  hooks.loop = [&logger, next = std::move(hooks.loop)](const LoopEvent& event) {
    logger.Write(event.accepted ? LogLevel::kInfo : LogLevel::kDebug,
                 "loop=" + event.stage +
                     " reference=" + std::to_string(event.reference) +
                     " current=" + std::to_string(event.current) + " inliers=" +
                     std::to_string(event.inliers) + " reason=" + event.reason);
    if (next) next(event);
  };
  hooks.stage = [&logger, next = std::move(hooks.stage)](
                    const std::string& phase, int progress, int total) {
    if (progress == 0 || progress == total)
      logger.Write(LogLevel::kInfo,
                   "phase=" + phase + " progress=" + std::to_string(progress) +
                       "/" + std::to_string(total));
    if (next) next(phase, progress, total);
  };
  try {
    run();
    logger.Write(LogLevel::kInfo, "completed");
  } catch (const Cancelled&) {
    logger.Write(LogLevel::kInfo, "cancelled");
    throw;
  } catch (const std::exception& error) {
    logger.Write(LogLevel::kError, error.what());
    throw;
  }
}
}  // namespace keyframe
