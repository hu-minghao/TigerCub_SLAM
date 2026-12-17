#ifndef TIGER_VSLAM_FRAME_TRACKER_H_
#define TIGER_VSLAM_FRAME_TRACKER_H_

#include <chrono>
#include <unordered_map>

#include "tiger_vslam/frontend_telemetry.h"
#include "tiger_vslam/gyro_rotation.h"
#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/runtime_data.h"
#include "tiger_vslam/stereo_anchor.h"
#include "tiger_vslam/stereo_local_map.h"
#include "tiger_vslam/stereo_temporal_cycle.h"
#include "tiger_vslam/track_ray_outlier.h"
#include "tiger_vslam/tracking_result.h"

namespace keyframe {
struct TrackingFrameInput {
  int id;
  int64_t timestamp;
  const StereoImages& images;
  const StereoImages& previous;
  StereoLkPyramids* stereo_flow = nullptr;
  // Monocular frame-to-frame tracking reference (previous tracked frame).
};
struct FrameTrackingCallbacks {
  std::function<void(StereoFrame&)> prepare, canonicalize_recovery;
  bool capture_candidates = false;
  std::optional<std::chrono::steady_clock::time_point> deadline;
};
enum class FrameTrackingFailure {
  kNone,
  kTrackingAndRecovery,
  kRecoveryStereo
};
struct FrameTrackingOutput {
  TrackingResult tracking;
  FrameDiagnostics diagnostics;
  TemporalCycleStatistics cycle_statistics;
  int local_map_observations = 0;
  FrameTrackingFailure failure = FrameTrackingFailure::kNone;
  std::string error;
};
class FrameTracker {
 public:
  FrameTracker(Camera camera, const StereoConfig& config,
               FeatureParallelExecutor* parallel,
               std::shared_ptr<const StereoModelContext> raw_context,
               std::shared_ptr<const StereoFactorFactory> factory,
               std::shared_ptr<GyroRotation> gyro = nullptr);
  FrameTrackingOutput Process(const TrackingFrameInput& input,
                              std::shared_ptr<const LocalMapSnapshot> snapshot,
                              const FrameTrackingCallbacks& callbacks,
                              FrontendTelemetry& telemetry);
  SnapshotRequirements Requirements(const TrackingBudget& budget) const;
  void RememberTrackingCaches(const StereoImages& images,
                              const StereoFrame& frame,
                              FrontendTelemetry& telemetry);
  void RememberRelocalizer(const StereoImages& images, const StereoFrame& frame,
                           FrontendTelemetry& telemetry);
  void RememberMapPatches(const cv::Mat& image, const StereoFrame& frame);
  void RecoverMapObservations(StereoFrame& frame,
                          const LocalMapSnapshot& snapshot,
                          const cv::Mat& image) const;
  int RefineReplayMap(const StereoImages& images, StereoFrame& frame,
                      const std::vector<StereoFrame>& history,
                      const std::vector<Landmark>& points);
  StereoFrontend& frontend() { return frontend_; }
  StereoOptimizer& optimizer() { return optimizer_; }
  Relocalizer& relocalizer() { return relocalizer_; }

 private:
  StereoConfig config_;
  std::shared_ptr<const StereoFactorFactory> factory_;
  FeatureParallelExecutor* parallel_;
  StereoFrontend frontend_;
  StereoOptimizer optimizer_;
  AnchorPatchTracker anchors_;
  RecentMapTracker local_map_;
  Relocalizer relocalizer_;
  TemporalOrbAppearance temporal_appearance_;
  TrackRayOutlierFilter track_ray_filter_;
  std::shared_ptr<GyroRotation> gyro_;
  std::vector<std::pair<int64_t, Eigen::Matrix3d>> gyro_calibration_;
  bool gyro_time_offset_locked_ = false;
  void UpdateGyroTimeOffset(const StereoFrame& frame);
  struct MapPatch {
    cv::Point2f pixel;
    cv::Mat patch;
  };
  std::unordered_map<int, MapPatch> map_patches_;
};
}  // namespace keyframe
#endif
