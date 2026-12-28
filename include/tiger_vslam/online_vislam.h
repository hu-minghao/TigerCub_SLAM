#ifndef TIGER_VSLAM_ONLINE_VISLAM_H_
#define TIGER_VSLAM_ONLINE_VISLAM_H_

#include <utility>
#include <vector>

#include "tiger_vslam/euroc.h"

namespace keyframe {
class LocalMappingBackend;
class OnlineOdometryBridge;
class MetricLoopSession;
class ImuData;
namespace inertial {
struct BatchSeed;
struct MonoRestStart;
}  // namespace inertial
struct ImuOdometrySample {
  int64_t timestamp_ns;
  // T_OB maps IMU coordinates to the continuous metric odometry frame.
  CameraPose odom_from_body;
  Vector3 velocity;
  int64_t last_update_ns;
  uint64_t segment;
  // Exact transform back to the estimator's +Z-down frame at this timestamp.
  CameraPose gravity_from_odom{};
  int64_t published_steady_ns = 0;
  // Relative to the matched physical cam0 pose, in visual map units. For
  // display only. The odometry itself never depends on future map changes.
  int reference_frame = -1;
  CameraPose reference_from_body{};
  // Wall-clock times in the same steady clock as published_steady_ns.
  // Zero for offline operation. Each consumer sets its own dispatch time.
  int64_t scheduled_steady_ns = 0;
  int64_t received_steady_ns = 0;
  int64_t dispatched_steady_ns = 0;
  // Re-express only the publication. Propagation and the exact inverse
  // transform to the gravity frame are independent of the loop model.
  void Reexpress(const CameraPose& next_from_current) {
    odom_from_body = Compose(next_from_current, odom_from_body);
    velocity = (next_from_current.rotation * velocity).eval();
    gravity_from_odom = Compose(gravity_from_odom, Inverse(next_from_current));
  }
  bool InertialOnly() const { return timestamp_ns - last_update_ns > 500000000; }
  Vector3 BodyVelocity() const {
    return odom_from_body.rotation.transpose() * velocity;
  }
  CameraPose GravityFromBody() const {
    return Compose(gravity_from_odom, odom_from_body);
  }
};
using ImuOdometryCallback = std::function<void(const ImuOdometrySample&)>;

// Only image correspondences cross the VI commit. Poses and landmark
// positions must be read from the post-commit tracking snapshot.
struct ViFlow {
  int target = -1;
  std::vector<Observation> source, matches;
  std::vector<cv::Point2f> predictions;
  bool reused = false;
};

// Exclusive handoff via the mapping queues: the owner captures the input,
// tracking solves it, the owner installs geometry, then tracking completes
// the update. No borrowed map storage reaches the solver.
struct GnssJointInput;
struct GnssJointFit;
class OnlineVislam {
 public:
  OnlineVislam(const std::filesystem::path& dataset,
               const std::filesystem::path& output,
               std::shared_ptr<const StereoFactorFactory> factory,
               const StereoConfig& config, ImuOdometryCallback callback = {},
               const StereoSequence* sequence = nullptr);
  ~OnlineVislam();
  void CheckClockOverlap(int64_t first_camera_ns, int64_t last_camera_ns) const;
  void StartPlayback(int64_t last_camera_ns, std::function<double()> speed);
  void WaitForImage(int64_t camera_ns, int64_t next_camera_ns = 0);
  void StopPlayback();
  MetricLoopSession* Loops() const;
  bool RealtimeFisheye() const;
  bool Behind() const;
  std::optional<ViFlow> PredictNextFlow(int target, int64_t timestamp);
  const inertial::BatchSeed* FinalSeed() const;
  const ImuData& Measurements() const;
  void SetMonoRestStart(const inertial::MonoRestStart& rest);
  void ObserveGround(const StereoFrame& last, const cv::Mat& previous,
                     const cv::Mat& image, StereoFrame& frame);
  double Scale() const;
  int64_t CameraOffsetNs() const;
  uint64_t OdometrySegment() const;
  CameraPose BodyFromCamera() const;
  // Called once per published exposure. Both camera poses are in metres.
  CameraPose PublishCameraOdometry(int64_t camera_ns,
                                   const CameraPose& camera_from_visual,
                                   bool tracked = true);
  std::optional<CameraPose> GravityFromMap() const;
  // Last committed geometric baseline for the next tracking snapshot.
  std::pair<int, int> TrackingBaseline() const;
  // Per-exposure diagnostics only, between Predict and Prepare. Match by
  // observation group so landmark fusion cannot alter the measurement ID.
  void RecordMapMatches(std::vector<uint64_t> aligned, std::vector<uint64_t> recovered);
  // Query after Predict, before capturing the map for the current solve.
  bool NeedsVisualBundle() const;
  std::optional<CameraPose> Predict(const StereoFrame& reference,
                                    int64_t timestamp,
                                    const CameraPose& constant_motion);
  // Only valid between Predict and Prepare on the same tracking snapshot.
  bool CanBridge() const;
  // A previous visual update failed and has not yet been replaced by
  // an accepted state. Does not by itself authorize IMU propagation.
  bool WeakVisualRejectionPending() const;
  // Recover pixels from recently fitted VI views before the visual pose
  // solver runs. All IDs must still belong to this map snapshot.
  size_t RecoverHistoryTracks(StereoFrame& frame, const LocalMapSnapshot& map,
                              const cv::Mat& allowed_mask = {});
  void RefineTracking(StereoFrame& frame, const LocalMapSnapshot& map);
  bool RecoverTranslation(StereoFrame& frame, const LocalMapSnapshot& map);
  void Prepare(LocalMappingBackend& backend);
  void Solve(const std::function<void()>& checkpoint = {});
  void SetGnssInput(std::shared_ptr<const GnssJointInput> input);
  const GnssJointFit& GnssResult() const;
  void Commit(LocalMappingBackend& backend,
              OnlineOdometryBridge* odometry = nullptr);
  void Finish(const std::function<void()>& checkpoint = {});
  // Keyframe released by the latest committed VI update, or -1.
  int ReleasedKeyframe() const;
  std::vector<int> ActiveFrames() const;
  void ProtectObservations(std::vector<int>& hosts) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace keyframe
#endif
