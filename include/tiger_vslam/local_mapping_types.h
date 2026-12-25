#ifndef TIGER_VSLAM_LOCAL_MAPPING_TYPES_H_
#define TIGER_VSLAM_LOCAL_MAPPING_TYPES_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "tiger_vslam/backend_load.h"
#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/euroc.h"
#include "tiger_vslam/observation_contract.h"

namespace keyframe {
// Posting entries count unique frame-point memberships; observation updates
// count all measurements, including duplicates. Last fields describe the most
// recent nonempty index installation; totals count installed frame records.
struct ObservationIndexStatistics {
  size_t stored_frames = 0, posting_entries = 0;
  size_t last_updated_frames = 0, last_updated_observations = 0;
  uint64_t total_updated_frames = 0;
};
struct LocalMapToken {
  SessionId session = 0;
  uint64_t revision = 0, geometry_generation = 0;
  int reference_frame = -1;
  int64_t reference_timestamp = 0;
  std::string calibration_version, noise_version;
};
struct MapFeedbackTag {
  LocalMapToken source;
  int reference_frame = -1;
  int64_t reference_timestamp = 0;
};
enum class KeyframeReason : uint32_t {
  kInitial = 1u << 0,
  kFrameGap = 1u << 1,
  kLowSupport = 1u << 2,
  kDegraded = 1u << 3,
  kRelocalized = 1u << 4,
  kMotion = 1u << 5,
  kParallax = 1u << 6,
  kElapsed = 1u << 7,
  kLowCoverage = 1u << 8,
  kLowStereo = 1u << 9,
  kNearSupply = 1u << 10
};
struct BackendResources {
  bool mapping_available = true, optimization_busy = false;
  size_t pending = 0;
  std::optional<BackendLoadFeedback> optimization;
};
struct KeyframeDemand {
  bool requested = false, urgent = false;
  uint32_t reasons = 0;
  size_t tracked_near = 0, added_near = 0;
  double translation = 0, rotation = 0, parallax = 0, elapsed_seconds = 0;
};
struct KeyframeProposal {
  StereoFrame frame;
  std::vector<StereoSeed> seeds;
  LocalMapToken source;
  KeyframeDemand demand;
  std::array<double, 2> exposure_seconds{0, 0};
  // Unmapped left-image tracks with measurements in this keyframe.
  std::vector<MonoCandidate> candidates;
  // Three measured pixels. The map owner triangulates in its own revision.
  std::vector<CrossKeyframeMatch> temporal_matches = {};
  // Committed VI scale at proposal time. Zero denotes an unscaled seed.
  double meters_per_unit = 0.;
};
}  // namespace keyframe
#endif
