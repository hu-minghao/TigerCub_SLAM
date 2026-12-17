#ifndef TIGER_VSLAM_VISLAM_WINDOW_H_
#define TIGER_VSLAM_VISLAM_WINDOW_H_

#include <deque>
#include <unordered_set>

#include "tiger_vslam/inertial_batch.h"

namespace keyframe::inertial {
template <int N>
struct LinearFactor {
  State reference;
  Eigen::Matrix<double, N, N> root = Eigen::Matrix<double, N, N>::Zero();
  Eigen::Matrix<double, N, 1> offset = Eigen::Matrix<double, N, 1>::Zero();
};
struct WindowFrame {
  State state;
  int id = -1;
  bool keyframe = true;
  bool stationary = false;
  LinearFactor<6> visual;  // Only the initial gauge anchor in map-backed BA.
  // Empty between retained states when that edge has entered the prior.
  std::vector<ImuSample> from_previous;
  std::unordered_set<uint64_t> absorbed;
};
uint64_t MeasurementKey(const Observation& obs);
struct WindowPrior {
  std::vector<int> ids;
  std::vector<State> reference;
  Eigen::MatrixXd root;
  Eigen::VectorXd offset;
};
struct WindowTrack {
  int point = -1;
  Vector3 position = Vector3::Zero();  // Gravity frame, metres
  bool fixed = false;
  std::vector<std::pair<size_t, Observation>> observations;
};
struct WindowGeometry {
  const StereoFactorFactory* factory = nullptr;
  CameraPose body_from_camera;
  double scale = 1;
  std::vector<WindowTrack> tracks;
  std::vector<State> solved;  // includes the departing frame for writeback
};
struct VislamWindow {
  static constexpr size_t kRecentOrdinary = 3;
  // Keep at most three ordinary frames in the most recent six images.
  // Consecutive keyframes must not leave stale ordinary states in the solve.
  static constexpr int kRecentSpan = 2 * kRecentOrdinary;
  size_t keyframe_capacity = 10;
  std::deque<WindowFrame> frames;
  Bias bias_center = Bias::Zero();
  static Vector3 Gravity() { return {0, 0, 9.81}; }
  std::optional<WindowPrior> prior;
  int dropped_id = -1;
  int expired_id = -1;
  int protected_id = -1;
  int partner_id = -1;
  size_t shared_points = 0;
  double median_parallax = 0.;
  Vector3 baseline_center = Vector3::Zero();

  std::optional<CameraPose> AlignGravity(
      const ImuNoise& noise, PreintegrationMethod method,
      const std::optional<Vector3>& measured_gravity = std::nullopt);
  // Choose a redundant frame using the optimized camera centres and shared
  // bearings. Indices are into the current chronological deque.
  std::optional<size_t> SelectRemoval(const WindowGeometry& geometry);
  bool Solve(const ImuNoise& noise, PreintegrationMethod method,
             WindowGeometry* geometry = nullptr, int iterations = 8);
};

Eigen::MatrixXd Eliminate(const Eigen::MatrixXd& augmented, int drop);
}  // namespace keyframe::inertial
#endif
