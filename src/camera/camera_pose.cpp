#include "tiger_vslam/euroc.h"

namespace keyframe {
CameraPose Compose(const CameraPose& a, const CameraPose& b) {
  return {a.rotation * b.rotation, a.rotation * b.translation + a.translation};
}

CameraPose Inverse(const CameraPose& pose) {
  return {pose.rotation.transpose(), pose.Center()};
}
}  // namespace keyframe
