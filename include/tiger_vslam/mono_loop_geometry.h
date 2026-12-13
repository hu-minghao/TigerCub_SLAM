#ifndef TIGER_VSLAM_MONO_LOOP_GEOMETRY_H_
#define TIGER_VSLAM_MONO_LOOP_GEOMETRY_H_

#include "tiger_vslam/loop_features.h"
#include "tiger_vslam/stereo_loop_geometry.h"

namespace keyframe {

// Monocular loop verification: ORB descriptor matching followed by robust
// 3D-3D similarity (Sim3) estimation from associated map landmarks. The
// inlier threshold is relative to the median matched landmark range.
LoopGeometryResult VerifyMonoSim3Loop(const LoopFeatures& reference,
                                      const LoopFeatures& current,
                                      double relative_inlier_threshold = 0.05,
                                      int ransac_iterations = 200,
                                      int min_inliers = 15,
                                      const CameraModel* camera = nullptr);

}  // namespace keyframe

#endif  // TIGER_VSLAM_MONO_LOOP_GEOMETRY_H_
