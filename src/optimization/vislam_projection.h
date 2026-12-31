#ifndef TIGER_VSLAM_VISLAM_PROJECTION_H_
#define TIGER_VSLAM_VISLAM_PROJECTION_H_

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/stereo_camera_rig.h"

namespace keyframe::inertial {

// Projection conventions shared by bootstrap, conditional tracking and
// multiview data association. Coordinates are in the working left camera.
// The sequence (and its calibrated rig) outlives the projection object.
class ViewProjection {
 public:
  explicit ViewProjection(const StereoSequence& reader);
  ViewProjection(Camera camera, const StereoCameraRig* raw)
      : camera_(camera), raw_(raw) {}

  const Camera& nominal() const { return camera_; }
  bool raw() const { return raw_ != nullptr; }
  double Depth(const Vector3& p) const { return raw_ ? p.norm() : p.z(); }
  bool Bearing(cv::Point2f pixel, Vector3& ray) const;
  bool Left(const Vector3& point, cv::Point2f& pixel) const;
  double Error(const Vector3& point, cv::Point2f pixel) const;
  bool LeftJacobian(const Vector3& point, Eigen::Vector2d& pixel,
                    Eigen::Matrix<double, 2, 3>& jacobian) const;

  // The physical stereo translation is in metres. A right measurement
  // from a raw rig has two independent pixel coordinates.
  bool Right(const Vector3& metric, cv::Point2f& pixel) const;
  // Jacobian with respect to the point in the left camera, in metres.
  bool RightJacobian(const Vector3& metric, Eigen::Vector2d& pixel,
                     Eigen::Matrix<double, 2, 3>& jacobian) const;
  bool StereoMatch(cv::Point2f left, cv::Point2f right, double tolerance) const;
  bool Visible(const Vector3& point, const Observation& observation,
               double scale, double gate, double right_yaw = 0.,
               const Matrix3* corrected_from_right = nullptr) const;

  // Differential transfer of a left-image patch onto the left or right
  // sensor. A singular or invisible projection returns a zero warp.
  Eigen::Matrix2d Warp(const Vector3& point, const CameraPose& host,
                       const CameraPose& target, bool right = false,
                       double scale = 1.) const;
  std::vector<uchar> TemporalInliers(const std::vector<cv::Point2f>& from,
                                     const std::vector<cv::Point2f>& to,
                                     const Matrix3& target_from_host) const;

 private:
  Camera camera_;
  const StereoCameraRig* raw_;
};

}  // namespace keyframe::inertial
#endif
