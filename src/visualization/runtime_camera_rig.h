#pragma once

#include <QPainter>
#include <functional>

#include "tiger_vslam/runtime_data.h"

namespace keyframe {
struct CameraRigPoses {
  CameraPose cam0;
  std::optional<CameraPose> cam1, imu;
  std::optional<Vector3> antenna;
};

// One exposure, all transforms in the same 3D coordinate system. Positions
// are exact here. Screen magnification is applied only when drawing glyphs.
CameraRigPoses CameraRigInScene(const RuntimeSnapshot& frame, bool enu,
                                bool imu);
double DrawCameraRig(QPainter& painter, const CameraRigPoses& rig,
                     const std::function<QPointF(const Vector3&)>& project,
                     double pixels_per_unit, bool magnify);
}  // namespace keyframe
