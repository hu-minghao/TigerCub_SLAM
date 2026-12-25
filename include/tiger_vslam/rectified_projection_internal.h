#ifndef TIGER_VSLAM_RECTIFIED_PROJECTION_INTERNAL_H_
#define TIGER_VSLAM_RECTIFIED_PROJECTION_INTERNAL_H_

#include "tiger_vslam/euroc.h"

namespace keyframe {
// The caller supplies camera coordinates and handles the pose Jacobian.
// The same depth clamp and patch weights apply to both visual and VI BA.
template <int Residuals>
void RectifiedPixel(const Camera& camera, const Vector3& local,
                    const cv::Point2f& pixel, double weight, double right,
                    double* residuals,
                    Eigen::Matrix<double, Residuals, 3>* derivative) {
  static_assert(Residuals == 2 || Residuals == 3);
  const double px = camera.fx;
  const double py = camera.fy;
  const double z = local.z() > .01 ? local.z() : .01;
  const double u = px * local.x() / z + camera.cx;
  residuals[0] = (u - pixel.x) * weight;
  residuals[1] = (py * local.y() / z + camera.cy - pixel.y) * weight;
  if constexpr (Residuals == 3)
    residuals[2] = (u - px * camera.baseline / z - right) * weight;
  if (!derivative) return;
  const double dz = local.z() > .01 ? 1. / (z * z) : 0.;
  derivative->row(0) << px / z, 0., -px * local.x() * dz;
  derivative->row(1) << 0., py / z, -py * local.y() * dz;
  if constexpr (Residuals == 3)
    derivative->row(2) << px / z, 0., px * (camera.baseline - local.x()) * dz;
  *derivative *= weight;
}
}  // namespace keyframe
#endif
