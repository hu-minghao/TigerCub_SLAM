#ifndef TIGER_VSLAM_POSE_REFINEMENT_INTERNAL_H_
#define TIGER_VSLAM_POSE_REFINEMENT_INTERNAL_H_

#include "tiger_vslam/euroc.h"

namespace keyframe {
// A prediction must earn support from the current image. On failure the
// caller can run the usual PnP on the original, untouched measurements.
bool TryRefineInertialPrediction(
    const StereoFactorFactory& factory, StereoFrame& frame,
    const LocalMapSnapshot& snapshot, const TrackingBudget& budget,
    double meters_per_unit, PoseDiagnostics& diagnostics);

// Hypothesis generation and measurement validation belong to the caller.
// The final pose and inliers are selected together after each robust solve.
bool RefineTrackingPose(
    const StereoFactorFactory& factory, CameraPose& pose,
    std::vector<Observation>& inliers,
    const std::vector<Observation>& measurements,
    const std::vector<Landmark>& points, const TrackingBudget& budget,
    const std::function<bool(const CameraPose&, const Observation&)>& inlier);
bool RecoverTrackingPose(
    const StereoFactorFactory& factory, const StereoFrame& frame,
    const CameraPose* pnp, const std::vector<Landmark>& points,
    const TrackingBudget& budget,
    const std::function<bool(const CameraPose&, const Observation&)>& inlier,
    CameraPose& pose, std::vector<Observation>& inliers);
}  // namespace keyframe

#endif  // TIGER_VSLAM_POSE_REFINEMENT_INTERNAL_H_
