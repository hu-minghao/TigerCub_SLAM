#ifndef TIGER_VSLAM_MODEL_PROJECTION_INTERNAL_H_
#define TIGER_VSLAM_MODEL_PROJECTION_INTERNAL_H_

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/stereo_camera_rig.h"

namespace keyframe {
// Raw camera pixels, in left-camera coordinates. Both BA implementations
// use the same projection domain, rig transform and patch weight. A stereo
// observation contributes both right image coordinates, even for z <= 0.
template <int Rows>
bool ModelPixel(const StereoCameraRig& rig, const Vector3& local,
                const cv::Point2f& left, double weight, double right,
                double right_y, double* residual,
                Eigen::Matrix<double, Rows, 3>* derivative) {
  static_assert(Rows == 2 || Rows == 4);
  Eigen::Matrix<double, 2, 3> projection;
  Eigen::Vector2d pixel;
  if (!(derivative ? rig.left().ProjectWithJacobian(local, pixel, projection)
                   : rig.left().project(local, pixel)))
    return false;
  residual[0] = weight * (pixel.x() - left.x);
  residual[1] = weight * (pixel.y() - left.y);
  if (derivative) derivative->template topRows<2>() = projection;
  if constexpr (Rows == 4) {
    Vector3 other = rig.translation();
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) other[i] += rig.rotation()(i, j) * local[j];
    if (!(derivative ? rig.right().ProjectWithJacobian(other, pixel, projection)
                     : rig.right().project(other, pixel)))
      return false;
    residual[2] = weight * (pixel.x() - right);
    residual[3] = weight * (pixel.y() - right_y);
    if (derivative)
      derivative->template bottomRows<2>() = projection * rig.rotation();
  }
  if (derivative) *derivative *= weight;
  return true;
}
}  // namespace keyframe
#endif
