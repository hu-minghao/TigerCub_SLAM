#pragma once
#include "tiger_vslam/auxiliary_tracks.h"
#include "vislam_camera_rotation.h"

namespace keyframe {
// A primary index refers to the current graph, never to a persistent map ID.
// Otherwise position is a new XYZ, private to this solve.
struct AuxiliaryLandmark {
  struct Sample {
    size_t slot;
    cv::Point2f pixel;
  };
  std::shared_ptr<const StereoModelContext> model;
  int camera_id = -1;
  int primary = -1;
  Vector3 position = Vector3::Zero();
  std::vector<Sample> samples;
};
std::vector<AuxiliaryLandmark> BuildAuxiliaryLandmarks(
    const std::vector<StereoFrame>& frames,
    const std::vector<CameraPose>& world_from_body,
    const std::vector<Vector3>& metric,
    const inertial::CameraRotations& rotations = {});
}  // namespace keyframe
