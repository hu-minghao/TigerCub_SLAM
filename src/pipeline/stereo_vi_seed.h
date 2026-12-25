#ifndef TIGER_VSLAM_STEREO_VI_SEED_H_
#define TIGER_VSLAM_STEREO_VI_SEED_H_
#include "tiger_vslam/euroc.h"

namespace keyframe {
struct StereoPitch {
  size_t fit = 0, check = 0;
  double radians = 0., before_px = 0., after_px = 0.;
  bool accepted = false;
};

// Estimate only the right-camera rotation about the baseline. All evidence
// comes from the first simultaneous exposure, before constructing the map.
StereoPitch EstimateStereoPitch(const Camera& camera, const StereoImages& images);
}  // namespace keyframe
#endif
