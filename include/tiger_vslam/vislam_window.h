#ifndef TIGER_VSLAM_VISLAM_WINDOW_H_
#define TIGER_VSLAM_VISLAM_WINDOW_H_

#include <algorithm>
#include <bitset>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <unordered_set>

#include "tiger_vslam/inertial_batch.h"

namespace keyframe {
struct GnssEpoch;
}
namespace keyframe::inertial {
template <int N>
struct LinearFactor {
  State reference;
  Eigen::Matrix<double, N, N> root = Eigen::Matrix<double, N, N>::Zero();
  Eigen::Matrix<double, N, 1> offset = Eigen::Matrix<double, N, 1>::Zero();
};
// One linearization per live interval. Samples may be re-sliced on refit.
class ImuEdgeCache {
 public:
  const Preintegration& Get(const std::vector<ImuSample>& samples,
                            const ImuNoise& noise, PreintegrationMethod method,
                            const Bias& bias, bool* reused = nullptr,
                            const Matrix3& gyro_response = Matrix3::Identity());
 private:
  struct Entry {
    std::vector<ImuSample> samples;
    ImuNoise noise;
    PreintegrationMethod method;
    Matrix3 gyro_response;
    Preintegration delta;
  };
  std::shared_ptr<const Entry> entry_;
};

struct WindowFrame {
  State state;
  int id = -1;
  bool keyframe = true;
  bool stationary = false;
  LinearFactor<6> visual;  // Only the initial gauge anchor in map-backed BA.
  // Empty between retained states when that edge has entered the prior.
  std::vector<ImuSample> from_previous;
  ImuEdgeCache integration;
  void RetireInterval() {
    from_previous.clear();
    integration = {};
  }
  std::unordered_set<uint64_t> absorbed, rejected;
  // Age ordinary views by accepted observations. Unobserved images still
  // advance the IMU clock, but cannot replace real visual constraints.
  int visual_index = -1;
  int VisualIndex() const { return visual_index < 0 ? id : visual_index; }
  // Keep the angular rate at this exposure while its velocity remains
  // live, even if the incoming preintegration has already entered QR.
  struct VehicleSample {
    Vector3 gyro;
    double dt;
  };
  std::optional<VehicleSample> vehicle;
  std::optional<GroundVelocity> ground_velocity;
};
uint64_t MeasurementKey(const Observation& obs);
// One set of corrections relative to the same rig throughout a segment.
// Blocks are left rotation (rad), lever arm in B (m), clock shift (s).
using RigVector = Eigen::Matrix<double, 7, 1>;
struct RigState {
  CameraPose nominal;
  int64_t nominal_ns = 0;
  RigVector x = RigVector::Zero();
  double clock_sigma = .003;
  bool rotation = false, translation = false, clock = false;
  CameraPose Pose() const;
  int64_t OffsetNs() const {
    return nominal_ns + std::llround(x[6] * 1e9);
  }
};
using BiasMatrix = Eigen::Matrix<double, 6, 6>;
// One gravity-preserving transform for the entire VI segment, never one
// translation per fix. x = [ENU position of pivot, yaw, antenna arm in B].
using GnssVector = Eigen::Matrix<double, 7, 1>;
using ReceiverClock =
    Eigen::Matrix<double, 5, 1>;  // G/R/E/C metres, common m/s.
struct GnssState {
  struct Clock {
    ReceiverClock x;
    int64_t previous =
        -1;  // Exact edge endpoint. Never bridge an eliminated knot.
    std::bitset<4> systems;
  };
  struct Row {
    int left, right;  // Frame IDs, unchanged by deque compaction.
    double fraction, dt;
    std::shared_ptr<const GnssEpoch> epoch;
    int64_t clock_ns = -1;  // A position fix has no receiver clock state.
  };
  std::deque<Row> rows;
  // Keep the newest knot even after its range rows leave the VI window.
  // Otherwise low-rate receivers would lose all clock continuity.
  std::map<int64_t, Clock> clocks;
  GnssVector x = GnssVector::Zero();
  Vector3 origin_ecef, pivot, surveyed_arm;
  Vector3 zero_velocity = Vector3::Zero();
  Matrix3 enu_from_ecef, base, arm_projector = Matrix3::Zero();
  double arm_sigma = .25;
  bool yaw_active = false, estimate_arm = false;
  int64_t through_ns = -1;
  int retired = 0;
  Matrix3 Rotation() const {
    return Eigen::AngleAxisd(x[3], Vector3::UnitZ()).toRotationMatrix() * base;
  }
  Vector3 Enu(const Vector3& p) const {
    return x.head<3>() + Rotation() * (p - pivot);
  }
};
struct WindowPrior {
  // Marginal at the oldest full navigation state, without live factors.
  std::optional<BiasMatrix> BiasCovariance(Bias* mean = nullptr) const;
  std::optional<RigVector> rig;
  std::optional<GnssVector> gnss;
  std::map<int64_t, ReceiverClock> clocks;
  int SharedColumns() const {
    return 7 * (int(rig.has_value()) + int(gnss.has_value())) +
           5 * int(clocks.size());
  }
  std::vector<int> ids;
  std::vector<State> reference;
  Eigen::MatrixXd root;
  Eigen::VectorXd offset;
  // Oldest K retained keyframes have pose columns only. The remaining
  // states, including all ordinary frames, have full navigation columns.
  size_t pose_only = 0;
  int Dimension(size_t i) const { return i < pose_only ? 6 : 15; }
  int Column(size_t i) const {
    return static_cast<int>(15 * i - 9 * (i < pose_only ? i : pose_only));
  }
};
// Only pixels that never entered the prior may cross this boundary.
struct FixedView {
  int id = -1;
  std::unordered_set<uint64_t> measurements;
};
struct WindowTrack {
  int point = -1;
  Vector3 position = Vector3::Zero();  // Gravity frame, metres
  bool fixed = false;
  bool requires_boundary = false;
  std::vector<std::pair<size_t, Observation>> observations;
  std::vector<std::pair<size_t, Observation>> boundary;
  // Inliers from the original map snapshot held out of the objective.
  std::vector<std::pair<size_t, Observation>> validation;
  float depth_information = 1.f;
  bool HasStereo() const {
    const auto stereo = [](const auto& view) { return view.second.right >= 0; };
    return std::any_of(observations.begin(), observations.end(), stereo) ||
           std::any_of(boundary.begin(), boundary.end(), stereo);
  }
};
// Right perturbation of T_WBi^-1 T_WBj in Bj, ordered [metres, radians].
using RelativeCovariance = Eigen::Matrix<double, 6, 6>;
struct RelativeMotionReport {
  int from = -1, to = -1;
  std::optional<RelativeCovariance> covariance;
};
class GnssWindow;
// A confirmed stationary prefix provides bounds on plausible bias
// changes. Bounds are not residuals and cannot accumulate in the QR prior.
struct RestBiasLimits {
  Bias center;
  double gyro, accel;
};
struct WindowGeometry {
  const StereoFactorFactory* factory = nullptr;
  CameraPose body_from_camera;
  double scale = 1;
  std::vector<WindowTrack> tracks;
  std::vector<State> fixed_states;  // Same indices as VislamWindow::boundary.
  size_t rejected = 0, held_out = 0, blocked_points = 0;
  bool HasDepth(const WindowTrack& track,
                const std::deque<WindowFrame>& live) const;
  void SelectBoundary(WindowTrack& track, const State& latest, size_t room);
  std::vector<State> solved;  // includes the departing frame for writeback
  RelativeMotionReport* relative = nullptr;  // Optional, joint solves only.
  GnssWindow* gnss = nullptr;  // Only on an isolated copy for global output.
  std::optional<RestBiasLimits> rest_bias;
};
// Count fractional periods on the sensor clock. Taking a frame never
// discards the remainder (20 Hz input and 15 Hz target give 3 of every 4).
class WindowCadence {
 public:
  bool JointDue(int64_t timestamp_ns, int hz) {
    constexpr int64_t second = 1000000000;
    const auto previous = previous_;
    previous_ = timestamp_ns;
    if (!hz || !previous || timestamp_ns <= *previous ||
        timestamp_ns - *previous >= second) {
      // EuRoC timestamps rounded at epoch scale alternate by 128 ns.
      // Allow 1 us of jitter so an equal-rate stream cannot lose every
      // second update at a period boundary.
      phase_ = std::min<int64_t>(1000LL * hz, second / 2);
      return true;
    }
    phase_ += (timestamp_ns - *previous) * hz;
    const bool due = phase_ >= second;
    phase_ %= second;  // Never enqueue catch-up solves.
    return due;
  }

 private:
  std::optional<int64_t> previous_;
  int64_t phase_ = 0;
};

enum class WindowUpdate { kJoint, kLatest };
struct VislamWindow {
  static constexpr size_t kRecentOrdinary = 3;
  // Keep at most three ordinary frames in the most recent six images.
  // Consecutive keyframes must not leave stale ordinary states in the solve.
  static constexpr int kRecentSpan = 2 * kRecentOrdinary;
  size_t keyframe_capacity = 10;
  size_t recent_full_states = 0;
  size_t PoseOnlyCount() const { return prior ? prior->pose_only : 0; }
  std::deque<WindowFrame> frames;
  size_t fixed_capacity = 0;
  std::deque<FixedView> boundary;
  std::optional<Vector3> accel_reference;
  int weak_axes = 0;
  struct SolveStats {
    int reused = 0, integrated = 0, steps = 0;
    int vehicle_factors = 0;
    bool latest_only = false;
    double ceres_ms = 0, linear_ms = 0, marginalization_ms = 0;
    bool warm = false, early_stop = false, polished = false, timed_out = false;
  } stats;
  Bias bias_center = Bias::Zero();
  std::optional<BiasMatrix> restart_covariance;
  std::optional<Vector3> restart_velocity;
  double restart_speed_sigma = 0;
  double gravity_magnitude = 9.81;
  static Vector3 Gravity(double magnitude = 9.81) { return {0, 0, magnitude}; }
  Vector3 LocalGravity() const { return Gravity(gravity_magnitude); }
  // Invert the propagation position equation on a freshly integrated edge.
  // Used only when the initial velocity has not survived marginalization.
  static Vector3 InitialVelocity(const State& start, const State& end,
                                 const Preintegration& edge, double magnitude = 9.81) {
    return (end.Position() - start.Position() - start.Rotation() * edge.position -
            .5 * Gravity(magnitude) * edge.dt * edge.dt) / edge.dt;
  }
  std::optional<WindowPrior> prior;
  std::optional<RigState> rig;
  std::optional<GnssState> gnss;
  std::optional<VehicleVelocity> vehicle_velocity;
  int dropped_id = -1;
  int expired_id = -1;
  int protected_id = -1;
  int partner_id = -1;
  size_t shared_points = 0;
  double median_parallax = 0.;
  Vector3 baseline_center = Vector3::Zero();

  std::optional<CameraPose> AlignGravity(
      const ImuNoise& noise, PreintegrationMethod method,
      const std::optional<Vector3>& measured_gravity = std::nullopt,
      const std::optional<Vector3>& initial_velocity = std::nullopt);
  // Choose a redundant frame using the optimized camera centres and shared
  // bearings. Indices are into the current chronological deque.
  std::optional<size_t> SelectRemoval(const WindowGeometry& geometry);
  bool Solve(const ImuNoise& noise, PreintegrationMethod method,
             WindowGeometry* geometry = nullptr, int iterations = 8,
             double time_budget_ms = 0,
             const std::function<void()>& checkpoint = {},
             WindowUpdate update = WindowUpdate::kJoint,
             int backend_threads = 1,
             const Matrix3& gyro_response = Matrix3::Identity());
};

// Keep alternative checkpoints for a gravity refit. Each one summarizes
// retired rows only, with an upper bound on their measurement timestamps.
class GyroHistory {
 public:
  void Capture(const WindowPrior& prior, int64_t epoch_ns, int64_t through_ns);
  bool Restore(VislamWindow& rebuilt, int64_t begin_ns, double walk) const;

 private:
  struct Sample {
    int64_t epoch_ns, through_ns;
    Vector3 mean;
    Matrix3 covariance;
  };
  std::optional<int64_t> last_attempt_ns_;
  std::deque<Sample> samples_;
};

Eigen::MatrixXd Eliminate(const Eigen::MatrixXd& augmented, int drop);
}  // namespace keyframe::inertial
#endif
