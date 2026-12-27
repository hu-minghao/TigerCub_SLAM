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
  enum class ClockPolicy { kIndependent, kImageSynchronized };
  ImuPlayback(const ImuData& imu, ImuOdometryCallback publish,
              std::function<double()> speed = {}, ImuOdometryCallback record = {},
              ClockPolicy policy = ClockPolicy::kIndependent);
  ~ImuPlayback();
  ImuPlayback(const ImuPlayback&) = delete;
  ImuPlayback& operator=(const ImuPlayback&) = delete;

  void Correct(int64_t time_ns, const inertial::State& state, uint64_t segment,
               int64_t end_ns, const std::optional<CameraPose>& rebase = {},
               const ImuDisplayAnchor& display = {},
               const Matrix3& gyro_response = Matrix3::Identity(),
               const CameraPose& loop_correction = {},
               double gravity_magnitude = 9.81);
  void Invalidate();
  // Permit packet-clock overlap through the supplied upper time bound.
  // Paused single-step playback always stops at time_ns.
  // A rate-limited replay can pace images before the first metric anchor.
  // This never publishes a prediction without an initialized state.
  void WaitForImage(int64_t time_ns, int64_t horizon_ns = 0,
                    bool pace_startup = false);
  int64_t PredictionAgeNs() const;
  bool HasReached(int64_t time_ns) const;
  // Immediately available even if a subscriber or disk writer is behind.
  std::optional<ImuOdometrySample> Latest() const;
  void Stop();

 private:
  using Clock = std::chrono::steady_clock;
  struct Sink {
    explicit Sink(ImuOdometryCallback fn)
        : consume(std::move(fn)), ring(consume ? 4096 : 0) {}
    const ImuOdometryCallback consume;
    std::vector<ImuOdometrySample> ring;
    size_t head = 0, size = 0, missed = 0;
    std::thread worker;
  };
  void Run();
  void Drain(Sink& sink);
  void Fail();
  void Check() const;
  void ResetLocked();

  const ImuData& imu_;
  const std::vector<ImuSample>& packets_;
  const std::function<double()> speed_;
  const ClockPolicy policy_;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::exception_ptr error_;
  std::optional<ImuPropagation> propagation_;
  std::optional<ImuOdometrySample> latest_;
  OdometryFrame frame_;
  ImuDisplayAnchor display_;
  CameraPose loop_correction_;
  size_t next_ = 0;
  uint64_t segment_ = 0, revision_ = 0;
  int64_t anchor_ = 0, requested_ = 0, end_ = 0, last_sent_ = 0;
  int64_t clock_ns_ = 0;
  int64_t lookahead_ns_ = 0;
  Clock::time_point deadline_;
  bool stopping_ = false;
  Sink subscriber_, recorder_;
  std::thread thread_;
};
}  // namespace keyframe
#endif
