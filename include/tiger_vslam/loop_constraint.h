#ifndef TIGER_VSLAM_LOOP_CONSTRAINT_H_
#define TIGER_VSLAM_LOOP_CONSTRAINT_H_

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/observation_contract.h"

namespace keyframe {
// Pixel correspondence on the left image for the reference and current frames.
struct LoopMatchPixel {
  float reference_x = 0, reference_y = 0;
  float current_x = 0, current_y = 0;
};
// Unified value carried from geometric verification through graph proposal and
// commit. Information is a six-axis diagonal in the graph's
// reference-from-current residual coordinates, in translation/rotation order.
struct LoopConstraint {
  int reference = -1;
  int current = -1;
  int64_t reference_timestamp = 0;
  int64_t current_timestamp = 0;
  CameraPose current_from_reference;
  // Similarity scale of current_from_reference (monocular loops).
  std::array<double, 6> information_diagonal{};
  SessionId session = 0;
  uint64_t map_revision = 0;
  uint64_t geometry_generation = 0;
  std::string camera_version;
  int matches = 0;
  int inliers = 0;
  double coverage = 0;
  double scale = 1.0;
  double median_reprojection_px = 0;
  bool accepted = false;
  std::string reason;
};
}  // namespace keyframe
#endif  // TIGER_VSLAM_LOOP_CONSTRAINT_H_
