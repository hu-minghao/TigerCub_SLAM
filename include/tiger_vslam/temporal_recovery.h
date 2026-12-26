#ifndef TIGER_VSLAM_TEMPORAL_RECOVERY_H_
#define TIGER_VSLAM_TEMPORAL_RECOVERY_H_

#include <cstddef>
#include <cstdint>

#include "tiger_vslam/euroc.h"

namespace keyframe {
// Cache one recent image and four older visual hosts. An IMU-only
// exposure can be the middle image, but cannot supply the first baseline.
inline constexpr std::size_t kTemporalViewLimit = 5;
inline constexpr int kTemporalHostFrames = 10;
inline constexpr int64_t kTemporalHostAgeNs = 500000000LL;

inline bool ValidTemporalHost(const StereoFrame& frame, int id, int64_t timestamp) {
  return id >= 0 && id < frame.id && frame.id - id <= kTemporalHostFrames &&
         timestamp < frame.timestamp && frame.timestamp - timestamp <= kTemporalHostAgeNs;
}
}  // namespace keyframe
#endif
