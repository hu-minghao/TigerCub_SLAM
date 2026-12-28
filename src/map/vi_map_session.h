#pragma once

#include <deque>
#include <mutex>

#include "tiger_vslam/prior_map.h"
#include "tiger_vslam/stereo.h"
#include "tiger_vslam/trajectory_output.h"

namespace keyframe {
class LocalMappingBackend;
}

namespace keyframe::prior {
struct SubmapSnapshot;

void CheckPath(const StereoConfig& config, const std::filesystem::path& output);
void CheckInputs(const StereoConfig& config,
                 const std::filesystem::path& output);

class ImuProjection {
 public:
  explicit ImuProjection(int64_t period_ns = 250000000);
  void Install(PriorMapPose pose, int64_t offset_ns, int64_t installed_ns,
               uint64_t segment);
  PriorMapPose Project(const ImuOdometrySample& sample);

 private:
  struct Revision {
    PriorMapPose pose;
    int64_t installed;
    uint64_t segment;
  };
  std::mutex mutex_;
  const int64_t coast_after_;
  std::deque<Revision> history_;
};

// Owns one immutable prior, its bounded query worker and a separate pending
// session. Destruction never publishes a map (including cancel and restart).
class Session {
 public:
  Session(const StereoSequence& reader, const StereoConfig& config,
          const std::filesystem::path& output, bool synchronous);
  ~Session();
  // Called only by the local mapping owner during the VI handoff. Advance
  // receives the immutable value after the frame has been acknowledged.
  std::shared_ptr<const SubmapSnapshot> CaptureLocal(
      const LocalMappingBackend& backend, int frame, int64_t timestamp,
      double scale, uint64_t segment) const;
  void Advance(const StereoImages& images, bool tracked,
               const CameraPose& body_from_camera, int64_t offset_ns,
               uint64_t odometry_segment, OnlinePoseSample& sample,
               std::shared_ptr<const SubmapSnapshot> snapshot);
  ImuOdometryCallback Subscriber(const PipelineHooks& hooks);
  void Drain();
  void SetBodyTrajectory(std::vector<TrajectoryPoseRow> rows);
  void Finish(const std::vector<StereoFrame>& frames,
              const std::vector<Landmark>& points, bool gravity_ready,
              const PipelineHooks& hooks);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace keyframe::prior
