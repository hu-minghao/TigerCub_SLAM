#include "tiger_vslam/runtime_controller.h"

#include <algorithm>
#include <atomic>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "tiger_vslam/map_export.h"
#include "tiger_vslam/runtime_cancellation.h"
#include "tiger_vslam/runtime_metrics.h"
#include "tiger_vslam/stereo_pipeline_config.h"

namespace keyframe {
namespace {
enum class DisplayTask { kFrame, kPreview, kStage, kLoop, kAcceptedLoop, kRequired };

// Lossy live delivery. Only the display thread evaluates or formats data.
class DisplayWorker {
 public:
  using Job = std::function<void(RuntimeRecorder&)>;

  DisplayWorker(const std::filesystem::path& dataset, bool monocular, const std::filesystem::path& rtk)
      : worker_([this, dataset, monocular, rtk] { Run(dataset, monocular, rtk); }) {}
  ~DisplayWorker() { Stop(false); }

  struct BodySample {
    int64_t stamp;
    CameraPose pose;
    int frame;
    std::optional<GlobalPose> global;
    std::optional<CameraPose> body_from_cam0;
    double map_meters_per_unit;
    std::shared_ptr<const ViMapUpdate> vi_map;
    std::shared_ptr<const PriorMapPose> prior;
  };
  void Post(DisplayTask type, Job job, std::optional<BodySample> body = {}) {
    Job dropped;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (closed_) return;
      // Coalesce the heavy images below. Keep the small pose stream, even
      // if the display misses a refresh. Only the display worker reads GT.
      if (body) pending_poses_.push_back(*body);
      auto match = tasks_.end();
      if (type == DisplayTask::kFrame || type == DisplayTask::kPreview ||
          type == DisplayTask::kStage ||
          type == DisplayTask::kLoop) {
        match = std::find_if(tasks_.begin(), tasks_.end(), [type](const auto& task) {
          return task.first == type;
        });
      } else if (type == DisplayTask::kAcceptedLoop && tasks_.size() >= 64) {
        match = std::find_if(tasks_.begin(), tasks_.end(), [](const auto& task) {
          return task.first == DisplayTask::kAcceptedLoop;
        });
      }
      if (match != tasks_.end()) {
        dropped = std::move(match->second);
        tasks_.erase(match);
      }
      tasks_.emplace_back(type, std::move(job));
    }
    ready_.notify_one();
  }

  void Drain() { Stop(true); }
  bool TakeMapSampleRequest() { return frame_consumed_.exchange(false); }

 private:
  void Stop(bool drain) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
      if (!drain) tasks_.clear();
    }
    ready_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  void Run(const std::filesystem::path& dataset, bool monocular, const std::filesystem::path& rtk) {
    using Clock = std::chrono::steady_clock;
    try {
      RuntimeRecorder recorder(dataset, monocular, rtk);
      Clock::time_point next_frame{};
      for (;;) {
        Job job;
        bool frame = false;
        std::deque<BodySample> poses;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          ready_.wait(lock, [&] { return closed_ || !tasks_.empty(); });
          if (tasks_.empty()) return;
          frame = tasks_.front().first == DisplayTask::kFrame;
          if (frame) {
            const auto now = Clock::now();
            if (!closed_ && now < next_frame) {
              ready_.wait_until(lock, next_frame);
              continue;
            }
            // 30 -> 20 Hz selection alternates short and long camera
            // intervals. A 33 ms display gate can drop the short ones
            // after even a small variation in frontend processing time.
            next_frame = now + std::chrono::milliseconds(16);
            poses.swap(pending_poses_);
          }
          job = std::move(tasks_.front().second);
          tasks_.pop_front();
        }
        try {
          for (const auto& p : poses)
            recorder.RecordOdometry(p.stamp, p.pose, p.frame, p.global,
                                    p.body_from_cam0, p.map_meters_per_unit, p.vi_map, p.prior);
          job(recorder);
        } catch (const std::exception& error) {
          std::clog << "[TigerVSLAM WARN] Display update: " << error.what() << '\n';
        }
        if (frame) frame_consumed_ = true;
      }
    } catch (const std::exception& error) {
      std::clog << "[TigerVSLAM WARN] Display initialization: " << error.what() << '\n';
    }
  }

  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<std::pair<DisplayTask, Job>> tasks_;
  std::deque<BodySample> pending_poses_;
  bool closed_ = false;
  std::atomic_bool frame_consumed_{false};
  std::thread worker_;
};

void WriteMetrics(const std::filesystem::path& output,
                  const RuntimeSnapshot& s, bool rtk) {
  std::ofstream stream(output / "runtime_evaluation.json");
  if (!stream) throw std::runtime_error("Cannot write runtime evaluation");
  stream << std::setprecision(16)
         << "{\"final\":true,\"frames\":" << s.trajectory.size()
         << ",\"expected_frames\":" << s.input_total
         << ",\"complete\":" << (s.total == s.input_total ? "true" : "false")
         << ",\"truth_covered_frames\":" << s.metrics.covered
         << ",\"rtk_position_reference\":" << (rtk ? "true" : "false")
         << ",\"live_vi_map\":" << (s.live_vi_map ? "true" : "false")
         << ",\"prior_map_poses\":" << s.prior_track.size()
         << ",\"scale_alignment\":" << (s.relative_scale ? "true" : "false")
         << ",\"rpe_interval_s\":" << kRuntimeRpeIntervalSeconds
         << ",\"pairs\":" << s.metrics.pairs << ",\"translation_rpe_cm\":";
  if (s.metrics.pairs)
    stream << s.metrics.translation_cm;
  else
    stream << "null";
  stream << ",\"rotation_rpe_deg\":";
  if (s.metrics.pairs)
    stream << s.metrics.rotation_deg;
  else
    stream << "null";
  stream << ",\"ate_cm\":";
  if (s.metrics.ate_valid)
    stream << s.metrics.ate_cm;
  else
    stream << "null";
  const auto write_body = [&](const char* name, const RuntimeMetrics& body) {
    stream << ",\"" << name << "\":{\"scale_alignment\":false,\"truth_covered_frames\":"
           << body.covered << ",\"pairs\":" << body.pairs << ",\"ate_cm\":";
    if (body.ate_valid) stream << body.ate_cm;
    else stream << "null";
    stream << ",\"translation_rpe_cm\":";
    if (body.pairs) stream << body.translation_cm;
    else stream << "null";
    stream << ",\"rotation_rpe_deg\":";
    if (body.pairs) stream << body.rotation_deg;
    else stream << "null";
    stream << "}";
  };
  if (s.online_metrics) write_body("online_body", *s.online_metrics);
  if (s.vi_global_metrics) write_body("vi_global_body", *s.vi_global_metrics);
  if (s.global_metrics) write_body("global_body", *s.global_metrics);
  stream << "}\n";
}
}  // namespace
void ImuDisplayQueue::Post(const ImuOdometrySample& packet, int generation) {
  std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
  if (!lock || generation != generation_) return;
  if (packets_.size() == 512) packets_.pop_front();
  packets_.push_back(packet);
}
void ImuDisplayQueue::Reset(int generation) {
  std::lock_guard<std::mutex> lock(mutex_);
  packets_.clear();
  generation_ = generation;
}
std::vector<ImuOdometrySample> ImuDisplayQueue::Take() {
  std::deque<ImuOdometrySample> batch;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    packets_.swap(batch);
  }
  return {batch.begin(), batch.end()};
}
RuntimeController::RuntimeController(
    std::filesystem::path dataset, std::filesystem::path output,
    StereoConfig config, std::shared_ptr<const StereoSequence> sequence,
    LogLevel log_level, int pose_every, std::filesystem::path rtk_reference)
    : dataset_(std::move(dataset)),
      output_(std::move(output)),
      rtk_reference_(std::move(rtk_reference)),
      config_(ValidateStereoPipelineConfig(config)),
      sequence_(std::move(sequence)),
      log_level_(log_level),
      pose_every_(pose_every),
      speed_(config_.online_vislam ? 1. : 0.),
      worker_(&RuntimeController::Worker, this) {}
RuntimeController::~RuntimeController() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  map_capture_done_cv_.notify_all();
  worker_.join();
}
void RuntimeController::Run() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    state_.paused = false;
    imu_speed_.store(speed_);
    steps_ = 0;
    last_start_ = {};
  }
  wake_.notify_all();
}
void RuntimeController::Pause() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    state_.paused = true;
    imu_speed_.store(-1.);
    steps_ = 0;
  }
  wake_.notify_all();
}
void RuntimeController::Step() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    state_.paused = true;
    imu_speed_.store(-1.);
    ++steps_;
  }
  wake_.notify_all();
}
void RuntimeController::Restart() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    state_ = {true, false, state_.generation + 1, {}};
    steps_ = 0;
    restart_ = true;
    latest_.reset();
    imu_display_.Reset(state_.generation);
    imu_speed_.store(-1.);
    map_bundle_.reset();
    frame_pause_ = false;
    map_capture_request_ = false;
    map_capture_done_ = false;
    map_capture_failure_ = nullptr;
    last_start_ = {};
  }
  wake_.notify_all();
  map_capture_done_cv_.notify_all();
}
bool RuntimeController::CanCaptureCurrentMap() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return !stop_ && !restart_ && !state_.finished && frame_pause_ &&
         state_.paused && latest_ != nullptr;
}
std::shared_ptr<const MapBundle> RuntimeController::RequestCurrentMap() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (stop_ || restart_ || state_.finished || !frame_pause_ || !state_.paused ||
      !latest_)
    return nullptr;
  const int generation = state_.generation;
  map_capture_request_ = true;
  map_capture_failure_ = nullptr;
  map_capture_done_ = false;
  wake_.notify_all();
  map_capture_done_cv_.wait(lock, [&] {
    return map_capture_done_ || stop_ || state_.generation != generation ||
           state_.finished;
  });
  if (stop_ || state_.generation != generation || !map_capture_done_)
    return nullptr;
  map_capture_done_ = false;
  if (map_capture_failure_) {
    auto failure = map_capture_failure_;
    map_capture_failure_ = nullptr;
    std::rethrow_exception(failure);
  }
  return map_bundle_;
}
std::shared_ptr<const MapBundle> RuntimeController::CurrentMap() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return map_bundle_;
}
void RuntimeController::SetSpeed(double multiplier) {
  if (multiplier < 0) throw std::invalid_argument("Negative playback speed");
  {
    std::lock_guard<std::mutex> lock(mutex_);
    speed_ = multiplier;
    if (!state_.paused) imu_speed_.store(speed_);
    last_start_ = {};
  }
  wake_.notify_all();
}
std::shared_ptr<const RuntimeSnapshot> RuntimeController::Latest() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return latest_;
}
RuntimeControlState RuntimeController::State() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return state_;
}
std::vector<ImuOdometrySample> RuntimeController::TakeImu() {
  return imu_display_.Take();
}
void RuntimeController::WaitFrame(const std::function<void()>& capture) {
  std::unique_lock<std::mutex> lock(mutex_);
  frame_pause_ = true;
  while (true) {
    if (map_capture_request_) {
      map_capture_request_ = false;
      lock.unlock();
      std::exception_ptr failure;
      try {
        if (capture) capture();
      } catch (...) {
        failure = std::current_exception();
      }
      lock.lock();
      map_capture_failure_ = failure;
      map_capture_done_ = true;
      map_capture_done_cv_.notify_all();
      continue;
    }
    if (stop_ || restart_) {
      frame_pause_ = false;
      throw Cancelled{};
    }
    if (state_.paused && steps_ == 0) {
      wake_.wait(lock);
      continue;
    }
    // VI playback already has an IMU clock. The presence or timing of
    // display callbacks must never decide how images are paced.
    if (!state_.paused && !vislam() && speed_ > 0 &&
        last_start_.time_since_epoch().count()) {
      const auto deadline =
          last_start_ +
          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::duration<double>(period_ / speed_));
      if (std::chrono::steady_clock::now() < deadline) {
        wake_.wait_until(lock, deadline);
        continue;
      }
    }
    if (steps_ > 0) --steps_;
    last_start_ = std::chrono::steady_clock::now();
    frame_pause_ = false;
    return;
  }
}
void RuntimeController::Checkpoint(bool allow_pause) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (allow_pause)
    wake_.wait(lock, [&] {
      return stop_ || restart_ || !state_.paused || steps_ > 0;
    });
  if (stop_ || restart_) throw Cancelled{};
  if (allow_pause && steps_ > 0) --steps_;
}
void RuntimeController::Publish(std::shared_ptr<RuntimeSnapshot> snapshot,
                                int generation) {
  std::shared_ptr<const RuntimeSnapshot> old;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_ || generation != state_.generation) return;
    snapshot->generation = generation;
    state_.preview.reset();
    old = std::move(latest_);
    latest_ = std::move(snapshot);
  }
}
void RuntimeController::Stage(const std::string& phase, int progress,
                              int total, int generation) {
  const auto latest = Latest();
  if (!latest || latest->generation != generation) return;
  if (phase == "refining" && latest->phase == phase &&
      progress - latest->stage_progress < 20)
    return;
  auto snapshot = std::make_shared<RuntimeSnapshot>(*latest);
  snapshot->phase = phase;
  snapshot->stage_progress = progress;
  snapshot->stage_total = total;
  Publish(std::move(snapshot), generation);
}
void RuntimeController::Worker() {
  for (;;) {
    try {
      const int generation = State().generation;
      std::shared_ptr<const StereoSequence> display_reader;
      DisplayWorker display(dataset_, config_.monocular, rtk_reference_);
      PipelineHooks hooks;
      if (vislam()) {
        hooks.imu_playback_speed = [this] { return imu_speed_.load(); };
        hooks.imu_odometry = [this, generation](const ImuOdometrySample& sample) {
          imu_display_.Post(sample, generation);
        };
      }
      hooks.started = [&](const EurocReader& reader, int count) {
        display_reader = std::make_shared<const StereoSequence>(reader);
        const auto receiver = gnss() ? GnssDirectory() / "receiver.csv" : std::filesystem::path{};
        display.Post(DisplayTask::kRequired, [source = display_reader, count, receiver](auto& recorder) {
          recorder.Start(*source, count);
          if (!receiver.empty()) recorder.OpenReceiverLog(receiver);
        });
        // Searching for a monocular initialization pair may take many seconds.
        // Read the first image on the display thread, outside the estimator.
        if (config_.monocular && config_.map_input.empty() && count > 0) {
          display.Post(DisplayTask::kRequired,
                       [this, generation, source = display_reader](auto&) {
            auto preview = std::make_shared<RuntimeSnapshot>();
            preview->generation = generation;
            preview->phase = "mono_preview";
            preview->image_mode = source->imageMode();
            preview->images = source->Read(0);
            std::lock_guard<std::mutex> lock(mutex_);
            if (!stop_ && !restart_ && generation == state_.generation && !latest_)
              state_.preview = std::move(preview);
          });
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (reader.timestamps().size() > 1)
          period_ = (reader.timestamps()[1] - reader.timestamps()[0]) * 1e-9;
      };
      // During the seed search only forward the latest already-decoded
      // exposure. Repeated hypotheses can revisit older frame indices.
      int preview_index = 0;
      std::chrono::steady_clock::time_point next_preview{};
      hooks.initialization_image = [&](int id, const StereoImages& images) {
        const auto now = std::chrono::steady_clock::now();
        if (id <= preview_index || now < next_preview || !display_reader) return;
        preview_index = id;
        next_preview = now + std::chrono::milliseconds(33);
        display.Post(DisplayTask::kPreview,
                     [this, source = display_reader, generation, images, id](auto&) {
          auto preview = std::make_shared<RuntimeSnapshot>();
          preview->generation = generation;
          preview->phase = "mono_preview";
          preview->stage_progress = id + 1;
          preview->timestamp = source->timestamps().at(id);
          preview->image_mode = source->imageMode();
          preview->images = images;
          std::lock_guard<std::mutex> lock(mutex_);
          if (!stop_ && !restart_ && generation == state_.generation && !latest_)
            state_.preview = std::move(preview);
        });
      };
      hooks.before_frame_capture = [this](const auto& capture) {
        WaitFrame(capture);
      };
      std::chrono::steady_clock::time_point next_map_sample{};
      hooks.display_map_requested = [&](int) {
        const auto now = std::chrono::steady_clock::now();
        if (!State().paused &&
            (now < next_map_sample || !display.TakeMapSampleRequest()))
          return false;
        next_map_sample = now + std::chrono::milliseconds(100);
        return true;
      };
      hooks.display_frame = [&](DisplayFrame packet) {
        const auto posted = std::chrono::steady_clock::now();
        std::optional<DisplayWorker::BodySample> body;
        if (vislam() && packet.diagnostics.online_pose) {
          const auto& sample = *packet.diagnostics.online_pose;
          body = DisplayWorker::BodySample{
              sample.timestamp_ns,   sample.odom_from_body,
              sample.frame,          packet.diagnostics.global_pose,
              packet.body_from_cam0, packet.map_meters_per_unit, sample.vi_map,
              sample.prior_map};
        }
        display.Post(DisplayTask::kFrame,
                     [this, generation, posted, packet = std::move(packet)](auto& recorder) mutable {
          const auto started = std::chrono::steady_clock::now();
          auto snapshot = recorder.Frame(std::move(packet));
          snapshot->display_posted = posted;
          snapshot->display_started = started;
          snapshot->display_ready = std::chrono::steady_clock::now();
          Publish(std::move(snapshot), generation);
        }, std::move(body));
      };
      if (gnss()) {
        hooks.gnss_input = [&](const GnssEpoch& epoch, const GnssSettings& settings) {
          // Receiver epochs must survive coalescing of intermediate images.
          // Only the display worker converts them to ENU for drawing.
          display.Post(DisplayTask::kRequired, [epoch = epoch, settings](auto& recorder) mutable {
            recorder.RecordGnssInput(std::move(epoch), settings);
          });
        };
      }
      hooks.cancel_checkpoint = [this] { Checkpoint(false); };
      hooks.optimization_checkpoint = [this] { Checkpoint(true); };
      hooks.map_ready = [this](std::shared_ptr<const MapBundle> bundle) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_ || restart_) return;
        map_bundle_ = std::move(bundle);
      };
      std::vector<LandmarkDisplaySample> landmark_display;
      hooks.landmark_display = [&](std::vector<LandmarkDisplaySample> sample) {
        landmark_display = std::move(sample);
      };
      hooks.final_loop_comparison = [&](FinalLoopStatus status,
                                        const auto& before, const auto& after) {
        display.Post(DisplayTask::kRequired, [status, before, after](auto& recorder) {
          recorder.RecordFinalLoopComparison(status, before, after);
        });
      };
      if (!config_.map_input.empty()) {
        hooks.frame = [&](const StereoImages& images, const auto& frames,
                          const auto& points, const auto& keys,
                          const FrameDiagnostics& diagnostics) {
          display.Post(DisplayTask::kFrame,
                       [this, generation, images, frames, points, keys, diagnostics,
                        samples = landmark_display](auto& recorder) {
            Publish(recorder.Frame(images, frames, points, keys, diagnostics,
                                   samples), generation);
          });
        };
      }
      hooks.stage = [&](const std::string& phase, int progress, int total) {
        display.Post(DisplayTask::kStage, [this, generation, phase, progress, total](auto&) {
          Stage(phase, progress, total, generation);
        });
      };
      hooks.loop = [&](const LoopEvent& event) {
        display.Post(event.accepted ? DisplayTask::kAcceptedLoop : DisplayTask::kLoop,
                     [this, generation, event](auto& recorder) {
          Publish(recorder.Loop(event), generation);
        });
      };
      RuntimeBaseline baseline;
      hooks.before_refinement = [&](const auto& frames, const FinalMapTransform& transform) {
        if (display_reader)
          baseline = CaptureRuntimeBaseline(frames, display_reader->rectification(), transform);
      };
      hooks.finished = [&](const std::vector<StereoFrame>& frames,
                           const std::vector<Landmark>& points,
                           const std::vector<int>& keys) {
        display.Post(DisplayTask::kRequired,
                     [this, generation, frames, points, keys, baseline = std::move(baseline),
                      samples = std::move(landmark_display)](auto& recorder) mutable {
          auto snapshot = recorder.Finish(frames, points, keys, samples, std::move(baseline));
          Publish(snapshot, generation);
          // Keep metrics for the completed generation only.
          if (State().generation == generation) WriteMetrics(output_, *snapshot, rtkReference());
        });
      };
      RunLoggedStereo(sequence_.get(), dataset_, output_, config_, log_level_,
                      pose_every_, std::move(hooks));
      display.Drain();
      std::lock_guard<std::mutex> lock(mutex_);
      if (!restart_) {
        state_.finished = true;
        state_.paused = true;
      }
    } catch (const Cancelled&) {
      // Cancelled runs retain completed:false; restarting resets RNG and all
      // state.
    } catch (const std::exception& error) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!restart_ && !stop_) {
        state_.error = error.what();
        state_.finished = true;
        state_.paused = true;
      }
    }
    map_capture_done_cv_.notify_all();
    std::unique_lock<std::mutex> lock(mutex_);
    wake_.wait(lock, [&] { return stop_ || restart_; });
    if (stop_) return;
    restart_ = false;
  }
}
}  // namespace keyframe
