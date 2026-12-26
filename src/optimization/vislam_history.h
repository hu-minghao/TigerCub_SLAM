#ifndef TIGER_VSLAM_VISLAM_HISTORY_H_
#define TIGER_VSLAM_VISLAM_HISTORY_H_
#include <array>
#include <iosfwd>
#include <optional>

#include "tiger_vslam/vislam_calibration.h"
#include "tiger_vslam/metric_loop.h"
#include "tiger_vslam/sim3.h"
#include "vislam_gyro_response.h"
#include "vislam_reobservation.h"

namespace keyframe::inertial {

// Share the accelerometer prior with the short-window initialization.
inline constexpr double kMonoAccelSigma = .08;  // m/s²
bool RejectAccelSeed(const Bias& bias);

bool SignificantDepthChange(double ratio, bool refitted, double accel_step);
// A short start cannot fully separate tilt from horizontal accelerometer
// bias. Only allow the first longer metric fit to replace that prior if
// the change in measured specific force agrees with the change in tilt.
inline bool ConsistentStartupBias(double tilt, double accel, double mismatch) {
  return tilt >= .004 && tilt < .035 && accel >= kMonoAccelSigma &&
         accel < 3. * kMonoAccelSigma && mismatch < .75 * accel;
}

std::optional<double> StableDepthRatio(std::array<double, 3> ratios, size_t views,
                                       size_t supported, bool async_rs);

struct HistorySchedule {
  size_t capacity = 56;
  size_t fixed = 3;
  int64_t min_spacing_ns = 250000000;
  bool weak_start = false;
  static HistorySchedule ForStartup(bool monocular, const Bias& bias);

  static bool EarlyView(const StereoFrame& host, const StereoFrame& next,
                        const State& previous, const State& current, bool monocular);
  static bool LosingTracks(const StereoFrame& host, const StereoFrame& current,
                           size_t minimum);
  static bool Baseline(const State& previous, const State& current, int64_t dt,
                       double scale = 1., const Vector3& lever = Vector3::Zero());
  enum class Work { kRetain, kCoalesce, kSolve };
  static Work Next(bool requested, bool has_joint, size_t pending,
                   int64_t timestamp, int64_t latest_request) {
    // Every selected view enters the graph. Only replace a scheduled
    // solve when the next scheduled solve is also waiting. Dropping a
    // single intermediate view from the cadence changes every later pair.
    if (!requested) return Work::kRetain;
    if (!has_joint) return Work::kSolve;
    if (pending < 2) return Work::kRetain;
    return timestamp < latest_request ? Work::kCoalesce : Work::kSolve;
  }

  // Chosen for the entire segment. Changing the model mid-window
  // would invalidate every cached preintegration.
  const ImuNoiseScale& Noise(const StereoConfig& config) const {
    if (weak_start && config.multiview_weak_history_noise)
      return *config.multiview_weak_history_noise;
    return config.multiview_history_noise;
  }
};

// Apply the positional correction in the moving IMU frame. Never clip
// physical motion. The full posterior stays in the joint graph.
double CorrectOdometryPosition(const Vector3& prediction, double dt,
                               State& output);

// An independent, bounded reconstruction from the measurements that have
// arrived so far. Local BA supplies associations and starting geometry.
// No posterior of this graph is added to the tracking window as a prior.
class MetricHistory {
 public:
  using Lookup = std::function<Landmark(int)>;
  using Check = std::function<void()>;
  MetricHistory(const StereoSequence& reader, const ImuData& imu,
                const StereoConfig& config,
                const std::filesystem::path& output);
  ~MetricHistory();

  void Reset();
  void Stop();
  void Observe(const StereoFrame& frame, const State& state,
               const Calibration& calibration, const Lookup& lookup,
               bool stationary, bool bootstrap, const Check& check,
               const CameraPose* predicted_body);
  const State* Anchor() const;
  const Matrix3& GyroResponse() const;
  std::optional<int64_t> LastOutput() const;
  bool RecentJointFit(int64_t camera_ns) const;
  std::vector<Observation> TrackRecent(int id, int64_t timestamp,
                                       const CameraPose& camera_from_metric);
  double DepthScale() const;
  std::optional<Vector3> CameraPoint(int id) const;
  const std::vector<MetricRefit>& Refits() const;

  // Consume once per confirmed estimate. Displacement across multiple
  // baselines can replace a missing depth consensus in a weak interval.
  struct ScaleCorrection {
    double ratio;
    bool from_motion;
    // Own the same-exposure pair. A newer published pose may include a
    // conditional pixel update or inertial propagation during a dropout.
    int frame;
    int64_t timestamp;
    State local, metric;
    bool Current(int64_t now, int last_gap) const {
      return frame > last_gap && now >= timestamp &&
             now - timestamp <= 1500000000LL;
    }
  };
  std::optional<ScaleCorrection> ConfirmedScale() const;
  void LocalRefit(const Sim3& camera_update, const Vector3& camera_arm);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  struct Async;
  std::unique_ptr<Async> async_;
};

// A late Ceres completion must not select which image loses its marginal.
// Keep pose publication immediate and schedule only the local relinearization
// at the next nominal history solve epoch, in camera time.
class ScaleFeedback {
 public:
  using Correction = MetricHistory::ScaleCorrection;
  std::optional<Correction> Advance(
      const std::optional<Correction>& proposal, int64_t now,
      const HistorySchedule& schedule, bool shifted,
      std::optional<std::pair<int64_t, double>> depth);

 private:
  std::optional<Correction> pending_;
};

struct HistoryEdge {
  ImuEdgeCache integration;
  std::vector<MapSighting> sightings;
};

// Shared split blocks, robust projection and 15-D preintegration costs.
// Each invocation starts with the selected raw measurements exactly once.
struct HistoryFitOptions {
  ImuNoiseScale noise;
  size_t fixed = 0;
  bool first = false;
  bool polish = false;
  Matrix3 gyro_response = Matrix3::Identity();
  double gyro_rotation_sigma = 0.;
};
struct HistoryFit {
  size_t pixels = 0;
  size_t supported = 0;
  bool usable = false;
  GyroRotationFit gyro_rotation;
  double ceres_ms = 0., linear_ms = 0.;
  int steps = 0;
};
HistoryFit FitHistory(const StereoSequence& reader, const StereoConfig& config,
                      const ImuData& imu, const Calibration& calibration,
                      const std::vector<StationaryWindow>& stationary,
                      std::vector<StereoFrame>& views,
                      std::vector<Landmark>& points, Solution& seed,
                      const std::vector<HistoryEdge*>& intervals,
                      const HistoryFitOptions& options,
                      const MetricHistory::Check& check, std::ostream& log);

}  // namespace keyframe::inertial
#endif
