#ifndef TIGER_VSLAM_LANDMARK_RANGE_H_
#define TIGER_VSLAM_LANDMARK_RANGE_H_

namespace keyframe {
// Triangulated landmark range limits in metres. The original 0.3 m floor
// rejected legitimate close-range observations in indoor manipulation scenes
// (tabletop / gripper at 0.12-0.25 m); 0.1 m matches sensehub-forge's anchor
// depth floor. Upper limit unchanged.
inline constexpr double kMinLandmarkRange = 0.1;
inline constexpr double kMaxLandmarkRange = 65.0;
}  // namespace keyframe

#endif  // TIGER_VSLAM_LANDMARK_RANGE_H_
