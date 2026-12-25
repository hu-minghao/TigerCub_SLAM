#pragma once

#include "tiger_vslam/euroc.h"

namespace keyframe {
struct GnssCalibration {
  Vector3 body_to_antenna_m = Vector3::Zero();
  bool estimate_lever_arm = false;
  int lever_arm_observable_rank = 0;
  // ECEF position of the local odometry origin and heading in the fixed
  // plotting ENU frame. These are meaningful only after alignment.
  Vector3 anchor_ecef_m = Vector3::Zero();
  double yaw_enu_local_rad = 0.;
};

struct GlobalPose {
  int64_t timestamp_ns = 0, last_gnss_ns = 0;
  Vector3 origin_geodetic = Vector3::Zero(), body_geodetic = Vector3::Zero();
  CameraPose enu_from_body, enu_from_odom;
  bool coasting = false;
  GnssCalibration calibration;
  // Only during reacquisition. The graph estimate at this exposure is
  // the published body position plus this ENU difference, with yaw added
  // about ENU Up. Local odometry never receives a world-frame jump.
  Vector3 pending_enu_m = Vector3::Zero();
  double pending_yaw_rad = 0.;
  bool Correcting() const {
    return !pending_enu_m.isZero() || pending_yaw_rad != 0.;
  }
};
}  // namespace keyframe
