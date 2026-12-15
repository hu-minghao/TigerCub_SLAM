#ifndef TIGER_VSLAM_MONO_MAP_REFINEMENT_H_
#define TIGER_VSLAM_MONO_MAP_REFINEMENT_H_

#include "tiger_vslam/local_mapping_backend.h"

namespace keyframe {

// Monocular landmark lifecycle: re-triangulate points observed in >=2 keyframes
// (largest-parallax pair, positive depth, reprojection gate) and drop outlier
// observations. Mutates positions/observations in place; point/frame counts are
// unchanged.
bool RefineMonocularLandmarks(LocalMapWriteView map, const Camera& camera);

}  // namespace keyframe

#endif  // TIGER_VSLAM_MONO_MAP_REFINEMENT_H_
