#ifndef TIGER_VSLAM_STEREO_H_
#define TIGER_VSLAM_STEREO_H_

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/gnss.h"
#include "tiger_vslam/landmark_manager.h"
#include "tiger_vslam/loop_event.h"
#include "tiger_vslam/mapping_correction.h"
#include "tiger_vslam/online_odometry.h"
#include "tiger_vslam/online_vislam.h"
#include "tiger_vslam/prior_map.h"
#include "tiger_vslam/tracking_result.h"

namespace keyframe {
struct MapBundle;
struct KeyframeEvent;
enum class FinalLoopStatus {
  kPending,
  kUnavailable,
  kNoNewLoop,
  kRejected,
  kCommitted
};
struct RuntimeBackendDiagnostics {
  double snapshot_wait_ms = 0, commit_wait_ms = 0;
  std::optional<BackendLoadFeedback> local_ba;
};
struct FrameDiagnostics {
  PoseDiagnostics pose;
  std::vector<Observation> candidates, accepted;
  int new_points = 0;
  double milliseconds = 0;
  MappingCorrection correction;
  std::optional<OnlinePoseSample> online_pose = std::nullopt;
  std::optional<GlobalPose> global_pose = std::nullopt;
  TrackingState tracking_state = TrackingState::kLost;
  TrackingQuality tracking_quality;
  bool relocalized = false;
  std::string tracking_reason;
  std::optional<RuntimeBackendDiagnostics> backend;
};
struct DisplayMapSample {
  std::vector<StereoFrame> frames;
  std::vector<int> keyframe_slots;
  std::vector<LandmarkDisplaySample> landmarks;
  double capture_ms = 0.;
};
struct DisplayFrame {
  StereoImages images;
  std::shared_ptr<const StereoFrame> frame, previous;
  FrameDiagnostics diagnostics;
  std::shared_ptr<const DisplayMapSample> map;
  size_t keyframe_count = 0, landmark_count = 0;
  // Physical cam0 extrinsics at this publication. Display only.
  std::optional<CameraPose> body_from_cam0 = std::nullopt;
  double map_meters_per_unit = 1.;
};
// Exact change of coordinates performed on export, independent of any BA.
// A live map point x becomes scale * gravity_from_map.Transform(x).
struct FinalMapTransform {
  CameraPose gravity_from_map;
  double scale = 1.;
  bool keep_live_vi = false;
};
// Callbacks run synchronously at the relevant pipeline boundary, including the
// mapping worker for some events. References are valid only during the call.
struct PipelineHooks {
  std::function<void(const StereoSequence&, int)> started;
  std::function<void()> before_frame, cancel_checkpoint,
      optimization_checkpoint;
  std::function<void(const std::function<void()>&)> before_frame_capture;
  std::function<void(const StereoFrame&, const FrameDiagnostics&)>
      frame_summary;
  // Current images and feature diagnostics without a full-map snapshot.
  std::function<void(const StereoImages&, const StereoFrame&,
                     const FrameDiagnostics&)>
      frame_images;
  // Live observers receive an owned packet for the latest committed frame.
  // Map samples are bounded and produced during the existing commit.
  std::function<bool(int)> display_map_requested;
  std::function<void(DisplayFrame)> display_frame;
  // If provided, limits expensive full-map snapshots to selected frames.
  std::function<bool(int)> frame_snapshot_requested;
  std::function<void(const StereoImages&, const std::vector<StereoFrame>&,
                     const std::vector<Landmark>&, const std::vector<int>&,
                     const FrameDiagnostics&)>
      frame;
  std::function<void(const std::string&, int, int)> stage;
  std::function<void(const LoopEvent&)> loop;
  std::function<void(const std::vector<StereoFrame>&,
                     const std::vector<Landmark>&, const std::vector<int>&)>
      finished;
  std::function<void(std::shared_ptr<const MapBundle>)> map_ready;
  // Synchronous early tracking result. Copy for use after the callback returns.
  std::function<void(const TrackingResult&)> tracking;
  // Offline benchmarking is opt-in and only available without subscribers.
  bool offline_imu = false;
  // Ordered on a dedicated subscriber thread, independent of propagation
  // and logging. A slow subscriber delays its own delivery. Stop drains it.
  ImuOdometryCallback imu_odometry;
  // Optional playback control. Negative pauses, zero runs unpaced.
  std::function<double()> imu_playback_speed;
  std::function<void(const KeyframeEvent&)> keyframe;
  std::function<void(const GlobalPose&)> global_pose;
  std::function<void(std::vector<LandmarkDisplaySample>)> landmark_display;
  std::function<void(FinalLoopStatus, const std::vector<StereoFrame>&,
                     const std::vector<StereoFrame>&)>
      final_loop_comparison;
  std::function<void(const std::vector<StereoFrame>&, const FinalMapTransform&)>
      before_refinement;
  GnssInputCallback gnss_input;
  // Image only. A monocular seed search must not publish an unverified pose.
  std::function<void(int, const StereoImages&)> initialization_image;
  // Separate global fixes. The original VI output frame stays continuous.
  // The IMU callback uses packet time, the image callback uses camera time.
  std::function<void(const PriorMapPose&)> prior_pose, prior_imu_odometry;
};
// For online VI, imu_root contains imu0/{sensor.yaml,data.csv}. Image
// timestamps must share the IMU clock up to the configured time offset.
void RunStereo(const StereoSequence& sequence,
               const std::filesystem::path& output, const StereoConfig& config,
               const PipelineHooks& hooks = {},
               const std::filesystem::path& imu_root = {});
void ProcessEuroc(const std::filesystem::path& dataset,
                  const std::filesystem::path& output,
                  const StereoConfig& config, const PipelineHooks& hooks = {});
}  // namespace keyframe
#endif
