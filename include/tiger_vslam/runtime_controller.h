#ifndef TIGER_VSLAM_RUNTIME_CONTROLLER_H_
#define TIGER_VSLAM_RUNTIME_CONTROLLER_H_
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#include "tiger_vslam/online_vislam.h"
#include "tiger_vslam/run_logging.h"
#include "tiger_vslam/runtime_data.h"
namespace keyframe {
// One-way, bounded display tap. Rendering, pause and export cannot take
// ownership of the estimator's packet queue or slow its subscriber.
class ImuDisplayQueue {
 public:
  void Post(const ImuOdometrySample& packet, int generation);
  void Reset(int generation);
  std::vector<ImuOdometrySample> Take();

 private:
  std::mutex mutex_;
  std::deque<ImuOdometrySample> packets_;
  int generation_ = 0;
};
struct RuntimeControlState {
  bool paused = true, finished = false;
  int generation = 0;
  std::string error;
  // Image only. Latest() remains empty until a real frame is committed.
  std::shared_ptr<const RuntimeSnapshot> preview = nullptr;
};
class RuntimeController {
 public:
  RuntimeController(std::filesystem::path dataset, std::filesystem::path output,
                    StereoConfig config,
                    std::shared_ptr<const StereoSequence> sequence = {},
                    LogLevel log_level = LogLevel::kInfo,
                    int pose_every = kDefaultPoseInterval,
                    std::filesystem::path rtk_reference = {});
  ~RuntimeController();
  StereoImageMode imageMode() const { return config_.image_mode; }
  bool vislam() const { return config_.online_vislam.has_value(); }
  bool rtkReference() const { return !rtk_reference_.empty(); }
  bool gnss() const { return config_.gnss_mode != GnssMode::kOff; }
  bool loopsEnabled() const { return config_.loop_model != LoopModel::kOff; }
  std::filesystem::path GnssDirectory() const {
    return config_.gnss_dir.empty() ? dataset_ / "gnss0" : config_.gnss_dir;
  }
  std::vector<ImuOdometrySample> TakeImu();
  bool monocular() const { return config_.monocular; }
  std::filesystem::path DisplayTimingPath() const {
    return config_.profile_frontend ? output_ / "display_timing.csv" : std::filesystem::path{};
  }
  void Run();
  void Pause();
  void Step();
  void Restart();
  void SetSpeed(double multiplier);  // Zero means maximum computation speed.
  bool CanCaptureCurrentMap() const;
  std::shared_ptr<const MapBundle> RequestCurrentMap();
  std::shared_ptr<const MapBundle> CurrentMap() const;
  std::shared_ptr<const RuntimeSnapshot> Latest() const;
  RuntimeControlState State() const;

 private:
  void Worker();
  void WaitFrame(const std::function<void()>& capture = {});
  void Checkpoint(bool allow_pause);
  void Publish(std::shared_ptr<RuntimeSnapshot> snapshot, int generation);
  void Stage(const std::string& phase, int progress, int total, int generation);
  const std::filesystem::path dataset_, output_, rtk_reference_;
  const StereoConfig config_;
  const std::shared_ptr<const StereoSequence> sequence_;
  const LogLevel log_level_;
  const int pose_every_;
  mutable std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_ = false, restart_ = false;
  bool frame_pause_ = false;
  bool map_capture_request_ = false, map_capture_done_ = false;
  std::exception_ptr map_capture_failure_;
  std::condition_variable map_capture_done_cv_;
  int steps_ = 0;
  double speed_ = 0, period_ = .05;
  RuntimeControlState state_;
  std::shared_ptr<const RuntimeSnapshot> latest_;
  std::shared_ptr<const MapBundle> map_bundle_;
  std::chrono::steady_clock::time_point last_start_{};
  // Single UI consumer. Only the display copy may be dropped.
  ImuDisplayQueue imu_display_;
  // The packet clock must not contend with GUI snapshot/display work.
  std::atomic<double> imu_speed_{-1.};
  std::thread worker_;
};
}  // namespace keyframe
#endif
