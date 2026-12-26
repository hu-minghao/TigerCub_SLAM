#ifndef TIGER_VSLAM_STEREO_MODEL_CONTEXT_H_
#define TIGER_VSLAM_STEREO_MODEL_CONTEXT_H_
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/stereo_camera_rig.h"
namespace keyframe {
class StereoModelContext {
 public:
  StereoModelContext(const CameraCalibration& left,
                     const CameraCalibration& right,
                     const Eigen::Matrix4d& body_from_left,
                     const Eigen::Matrix4d& body_from_right);
  StereoModelContext(const CameraCalibration& camera,
                     const Eigen::Matrix4d& body_from_camera);
  // Preserve calibrated model ownership, including specialized model
  // decorators.
  StereoModelContext(std::shared_ptr<const CameraModel> left,
                     std::shared_ptr<const CameraModel> right,
                     const Eigen::Matrix4d& body_from_left,
                     const Eigen::Matrix4d& body_from_right);
  explicit StereoModelContext(const Camera& camera, int width = 1,
                              int height = 1);
  static std::shared_ptr<const StereoModelContext> FromCanonicalRecord(
      const std::string& record);
  const Eigen::Matrix4d& bodyFromRight() const { return body_from_right_; }
  const StereoCameraRig& rig() const { return *rig_; }
  const std::shared_ptr<const StereoCameraRig>& rigPtr() const { return rig_; }
  const Camera& nominalCamera() const { return camera_; }
  int width() const { return width_; }
  int height() const { return height_; }
  const Eigen::Matrix4d& bodyFromLeft() const { return body_from_left_; }
  const std::string& canonicalRecord() const { return canonical_; }
  const std::string& fingerprint() const { return fingerprint_; }
  bool legacyCompatible() const { return legacy_compatible_; }
  // Only the RS input path opts into close-range wrist tracking.
  bool rollingShutter() const { return rolling_shutter_; }
  double minLandmarkRange() const { return rolling_shutter_ ? .1 : .3; }
  // Extending the range before VI alignment admits weak background
  // triangulations in an arbitrary gauge. Only extend a known short scale.
  double maxLandmarkRange(double meters_per_unit = 0.) const {
    if (!rolling_shutter_ || !monocular() || meters_per_unit <= 0. ||
        !std::isfinite(meters_per_unit))
      return 65.;
    return std::clamp(3. / meters_per_unit, 65., 180.);
  }
  // Long-start monocular maps enforce physical bounds. The RS close-range
  // profile keeps the original visual gauge until VI initializes and may
  // then extend the far bound for short wrist motion.
  bool validLandmarkRange(double range, double meters_per_unit = 1.) const {
    if (!rolling_shutter_) range *= meters_per_unit;
    return range >= minLandmarkRange() && range <= maxLandmarkRange(meters_per_unit);
  }
  double minKeyframeBaseline() const {
    return rig_->baseline() * (rolling_shutter_ ? .25 : 1.);
  }
  bool monocular() const { return rig_->baseline() == 0; }

 private:
  friend class StereoSequence;
  bool rolling_shutter_ = false;
  StereoModelContext(std::shared_ptr<const CameraModel> left,
                     std::shared_ptr<const CameraModel> right,
                     const Eigen::Matrix4d& body_from_left,
                     const Eigen::Matrix4d& body_from_right, bool monocular);
  std::shared_ptr<const StereoCameraRig> rig_;
  Camera camera_;
  int width_, height_;
  bool legacy_compatible_ = false;
  Eigen::Matrix4d body_from_left_, body_from_right_;
  std::string canonical_, fingerprint_;
};
}  // namespace keyframe
#endif
