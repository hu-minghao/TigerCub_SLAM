#ifndef TIGER_VSLAM_SIM3_SEGMENT_CORRECTION_H_
#define TIGER_VSLAM_SIM3_SEGMENT_CORRECTION_H_

#include <optional>
#include <utility>
#include <vector>
#include <unordered_map>

#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/sim3.h"

namespace keyframe {

Sim3 CameraPoseToSim3(const CameraPose& pose);
CameraPose Sim3ToCameraPose(const Sim3& sim);

// World-frame similarity that aligns the segment after `reference` to the loop
// constraint M (current_from_reference: X_current = M X_reference).
Sim3 LoopCorrectionFromConstraint(const CameraPose& reference,
                                  const CameraPose& current,
                                  const Sim3& current_from_reference);

CameraPose TransformPoseBySim3(const CameraPose& pose, const Sim3& world);

// Applies the world similarity to all frames with id > reference_frame and to
// landmarks first observed there. Poses keep their SE3 form (uniform scale is
// absorbed into the map), so reprojections of unchanged observations are
// preserved. Returns true when anything changed.
bool ApplySim3SegmentCorrection(LocalMapWriteView map, int reference_frame,
                                const Sim3& correction);

// Applies per-keyframe world Sim3 corrections (keyed by keyframe id) to all
// anchored frames and to landmarks via their first-observation host's anchor.
bool ApplySim3PoseGraphCorrection(
    LocalMapWriteView map,
    const std::unordered_map<int, Sim3>& old_keyframe_poses,
    const std::unordered_map<int, Sim3>& new_keyframe_poses);

// Merges duplicate loop landmarks: unions each point pair, sets the fused
// position to the group mean, and remaps all observations to the group root.
bool FuseLoopLandmarks(LocalMapWriteView map,
                       const std::vector<std::pair<int, int>>& pairs);

}  // namespace keyframe

#endif  // TIGER_VSLAM_SIM3_SEGMENT_CORRECTION_H_
