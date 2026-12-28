#pragma once

#include "tiger_vslam/euroc.h"

namespace keyframe {

// Image- or IMU-clock publication for an IMU body. A valid pose is expressed in
// the original, gravity-aligned VI map, in metres. Never mix that gauge
// with ENU, the current SLAM graph or the continuous local odometer.
struct PriorMapPose {
  enum class State { kSearching, kConfirming, kTracking, kCoasting, kExpired };
  State state = State::kSearching;
  uint64_t revision = 0, epoch = 0;
  int64_t timestamp_ns = 0, last_constraint_ns = 0;
  int inliers = 0;
  CameraPose map_from_odom, map_from_body;
  // Immutable, bounded sample shared by the display packets for a run.
  std::shared_ptr<const std::vector<Vector3>> landmarks;

  bool coasting() const { return state == State::kCoasting; }
  bool valid() const { return state == State::kTracking || coasting(); }
  const char* name() const {
    switch (state) {
      case State::kConfirming:
        return "confirming";
      case State::kTracking:
        return "tracking";
      case State::kCoasting:
        return "coasting";
      case State::kExpired:
        return "expired";
      default:
        return "searching";
    }
  }
};

}  // namespace keyframe
