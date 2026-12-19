#ifndef TIGER_VSLAM_IMU_PLAYBACK_H_
#define TIGER_VSLAM_IMU_PLAYBACK_H_

#include <condition_variable>
#include <thread>

#include "tiger_vslam/imu_odometry.h"

namespace keyframe {
struct ImuDisplayAnchor {
  int frame = -1;
  CameraPose camera_from_gravity;
  double scale = 1;
};
// EuRoC IMU clock, independent of image processing. Corrections replay
// pending packets internally without invoking the publication callback.
class ImuPlayback {
 public:
  ImuPlayback(const ImuData& imu, ImuOdometryCallback publish,
              std::function<double()> speed = {});
  ~ImuPlayback();
  ImuPlayback(const ImuPlayback&) = delete;
  ImuPlayback& operator=(const ImuPlayback&) = delete;

  void Correct(int64_t time_ns, const inertial::State& state, uint64_t segment,
               int64_t end_ns, const std::optional<CameraPose>& rebase = {},
               const ImuDisplayAnchor& display = {});
  void Invalidate();
  void WaitForImage(int64_t time_ns);
  int64_t PredictionAgeNs() const;
  bool HasReached(int64_t time_ns) const;
  void Stop();

 private:
  using Clock = std::chrono::steady_clock;
  void Run();
  void Check() const;

  const ImuData& imu_;
  const std::vector<ImuSample>& packets_;
  const ImuOdometryCallback publish_;
  const std::function<double()> speed_;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::exception_ptr error_;
  std::unique_ptr<ImuOdometry> propagation_;
  OdometryFrame frame_;
  ImuDisplayAnchor display_;
  size_t next_ = 0;
  uint64_t segment_ = 0;
  int64_t anchor_ = 0, requested_ = 0, end_ = 0, last_sent_ = 0;
  int64_t clock_ns_ = 0;
  Clock::time_point deadline_;
  bool stopping_ = false, sending_ = false;
  std::thread thread_;
};
}  // namespace keyframe
#endif
