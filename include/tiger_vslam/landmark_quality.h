#ifndef TIGER_VSLAM_LANDMARK_QUALITY_H_
#define TIGER_VSLAM_LANDMARK_QUALITY_H_

#include <limits>

#include "tiger_vslam/euroc.h"

namespace keyframe {
class StereoFactorFactory;
inline constexpr double kWeakDepthRelativeSigma = .25;
enum class LandmarkQualityReason {
  kAvailable,
  kUnknownBirth,
  kNoReference,
  kNoInlierReference,
  kMonocular,
  kInvalidMeasurement,
  kInvalidGeometry,
  kNonpositiveRange,
  kDegenerate,
  kNonfinite
};

// Single-measurement local covariance conditional on fixed pose/calibration.
// Missing scalars are NaN sentinels; serializers must emit null/empty values.
struct LandmarkQuality {
  LandmarkQualityReason reason = LandmarkQualityReason::kNoReference;
  int dof = 0;
  double distance = std::numeric_limits<double>::quiet_NaN();
  double sigma = std::numeric_limits<double>::quiet_NaN();
  double relative_sigma = std::numeric_limits<double>::quiet_NaN();
  double parallax_radians = std::numeric_limits<double>::quiet_NaN();
  double squared_error = std::numeric_limits<double>::quiet_NaN();
  double chi_square_threshold = std::numeric_limits<double>::quiet_NaN();
  bool inlier = false;
  bool weak_depth = false;
  bool available() const { return reason == LandmarkQualityReason::kAvailable; }
};

LandmarkQuality EvaluateLandmarkQuality(const StereoFactorFactory& factory,
                                        const Observation& observation,
                                        const Vector3& point_left);
const char* LandmarkQualityReasonName(LandmarkQualityReason reason);
}  // namespace keyframe
#endif
