#pragma once

#include <memory>
#include <vector>

#include "tiger_vslam/euroc.h"

namespace keyframe {

// A solved graph, shared read-only between the loop worker, logger and GUI.
// Each correction maps the original (pre-loop) IMU pose into the solved
// graph. This includes revisions of VI history since that exposure.
struct ViMapSolution {
  struct Knot {
    int64_t timestamp;
    CameraPose correction;
  };
  std::vector<Knot> knots;
  CameraPose Apply(int64_t timestamp, const CameraPose& raw) const;
};

struct ViMapUpdate {
  uint64_t segment = 0;
  CameraPose origin;   // Retained gauge at graph creation.
  CameraPose applied;  // Smoothed correction in the odometry output.
  CameraPose target;   // Full correction, including the retained origin.
  std::shared_ptr<const ViMapSolution> solution;
  int64_t camera_offset_ns = 0;

  CameraPose Global(const CameraPose& odom) const {
    return Compose(target, Compose(Inverse(applied), odom));
  }
};

// Append is O(1) amortized on the sensor path. Apply a new revision to
// history only on the display thread or when saving the final live map.
class ViMapTrack {
 public:
  struct Pose {
    int frame;
    int64_t timestamp;
    CameraPose world_from_body;
  };
  void Append(int frame, int64_t timestamp, const CameraPose& odom, const ViMapUpdate& update);
  const std::vector<Pose>& Poses();

 private:
  struct Section {
    uint64_t segment;
    size_t begin, end, dirty;
    CameraPose origin;
    std::shared_ptr<const ViMapSolution> solution;
  };
  std::vector<Section> sections_;
  std::vector<CameraPose> raw_;
  std::vector<Pose> poses_;
};

}  // namespace keyframe
