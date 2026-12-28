#ifndef TIGER_VSLAM_ONLINE_ODOMETRY_H_
#define TIGER_VSLAM_ONLINE_ODOMETRY_H_

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <vector>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/vi_map.h"

namespace keyframe {

struct LocalMapToken;
struct PriorMapPose;

// First online publication for an image. The transforms map coordinates from
// the suffix frame to the prefix frame. Body uses the calibrated sensor rig.
struct OnlinePoseSample {
  int frame = -1;
  int64_t timestamp_ns = 0;
  uint64_t frontend_seq = 0;
  uint64_t session = 0;
  uint64_t map_revision = 0;
  uint64_t geometry_generation = 0;
  uint64_t global_epoch = 0;
  CameraPose map_from_body;
  CameraPose odom_from_body;
  CameraPose map_from_odom;
  // Independent global VI graph. The existing map fields continue to
  // describe the local BA frame, including when GNSS owns the global pose.
  std::shared_ptr<const ViMapUpdate> vi_map;
  // Only present when loading a prior. Consumers must check valid().
  std::shared_ptr<const PriorMapPose> prior_map;
};

OnlinePoseSample MakeOnlinePoseSample(const StereoFrame& frame,
                                      const CameraPose& camera_from_odom,
                                      const Eigen::Matrix4d& body_from_camera,
                                      const LocalMapToken& token,
                                      uint64_t global_epoch);

class OnlineOdometryBridge {
 public:
  CameraPose Pose(const CameraPose& global_pose) const;
  void Rebase(const CameraPose& reference_before,
              const CameraPose& reference_after);
  // Anchor the new output to the pose actually published for the previous
  // image, before any accepted owner writes changed its map geometry.
  CameraPose Publish(const std::vector<StereoFrame>& frames, int frame,
                     uint64_t geometry_generation);

 private:
  struct PublishedReference {
    int frame;
    uint64_t geometry_generation;
    CameraPose camera_from_odom;
  };
  CameraPose global_from_odometry_;
  std::optional<PublishedReference> published_;
};

std::optional<size_t> PreviousPublishedFrameIndex(int current_frame_id);

// Applies one global correction while preserving the online pose of the last
// published frame. A missing reference is allowed before the first output row.
bool ApplyOnlineCorrectionAtBoundary(
    OnlineOdometryBridge& bridge, const std::vector<StereoFrame>& frames,
    std::optional<size_t> published_frame_index, uint64_t& global_epoch,
    const std::function<std::optional<uint64_t>()>& apply_correction);

struct TrajectoryPoseRow;

class OnlineOdometryLog {
 public:
  OnlineOdometryLog(const std::filesystem::path& output,
                    const Matrix3& rectification, bool delayed_start = false);
  void Append(const StereoFrame& first_output, const CameraPose& odometry_pose,
              const OnlinePoseSample& sample);
  void Append(int frame_id, TrajectoryPoseRow row,
              const CameraPose& odometry_pose, const OnlinePoseSample& sample);
  void Finish();

 private:
  void CheckStreams() const;
  std::ofstream csv_, tum_, state_, poses_;
  std::filesystem::path output_;
  std::ofstream vi_global_;
  ViMapTrack live_map_;
  Matrix3 rectification_ = Matrix3::Identity();
  bool delayed_start_ = false;
  int previous_frame_ = -1;
  int64_t previous_timestamp_ = -1;
  uint64_t previous_sequence_ = 0;
  bool finished_ = false;
};

}  // namespace keyframe

#endif  // TIGER_VSLAM_ONLINE_ODOMETRY_H_
