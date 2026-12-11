#ifndef TIGER_VSLAM_STEREO_CAMERA_RIG_H_
#define TIGER_VSLAM_STEREO_CAMERA_RIG_H_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <memory>

#include "tiger_vslam/camera_model.h"

namespace keyframe {

// Two cameras with independent projection models with a rigid relative pose.
// Every geometric test runs on unit bearings; there is no rectification and no
// shared focal length.
class StereoCameraRig {
 public:
  StereoCameraRig(std::shared_ptr<const CameraModel> left,
                  std::shared_ptr<const CameraModel> right,
                  const Eigen::Matrix3d& rotation,
                  const Eigen::Vector3d& translation, bool monocular = false);
  const CameraModel& left() const { return *left_; }
  const CameraModel& right() const { return *right_; }
  const Eigen::Matrix3d& rotation() const { return rotation_; }
  const Eigen::Vector3d& translation() const { return translation_; }
  double baseline() const { return baseline_; }

  bool UnprojectLeft(const Eigen::Vector2d& pixel,
                     Eigen::Vector3d& bearing) const;
  bool UnprojectRight(const Eigen::Vector2d& pixel,
                      Eigen::Vector3d& bearing) const;
  // Points are given in the LEFT camera frame.
  bool ProjectLeft(const Eigen::Vector3d& point, Eigen::Vector2d& pixel) const;
  bool ProjectRight(const Eigen::Vector3d& point, Eigen::Vector2d& pixel) const;

  // |r1^T [t/|t|]x R r0| is a unit-free epipolar residual,
  // and valid for bearings with z < 0 — which is the whole reason the pinhole
  // "vertical parity" gate cannot be reused here.
  double EpipolarResidual(const Eigen::Vector2d& left_pixel,
                          const Eigen::Vector2d& right_pixel) const;

  // Diagnostic only: distance in right-image pixels from the right match to
  // the epipolar curve traced by the left pixel. Costs one projection per
  // depth sample, so it is not used as a per-frame gate.
  double EpipolarPixelDistance(const Eigen::Vector2d& left_pixel,
                               const Eigen::Vector2d& right_pixel,
                               int samples = 40) const;

  // Closest-ray triangulation requires positive ranges in both cameras and
  // a left range inside [lambda_min, lambda_max], in metres. Both model
  // reprojection errors must be at most 3.5 pixels.
  bool Triangulate(const Eigen::Vector2d& left_pixel,
                   const Eigen::Vector2d& right_pixel, double lambda_min,
                   double lambda_max, Eigen::Vector3d& point_left) const;

 private:
  std::shared_ptr<const CameraModel> left_, right_;
  Eigen::Matrix3d rotation_, essential_;
  Eigen::Vector3d translation_;
  double baseline_;
};

}  // namespace keyframe
#endif
