#include "vislam_camera_rotation.h"

#include <ceres/normal_prior.h>
#include <ceres/problem.h>

#include <algorithm>
#include <cmath>
#include <ostream>
#include <stdexcept>

namespace keyframe::inertial {
void CameraRotationSupport::Observe(int point, size_t slot, cv::Point2f p) {
  if (pixels++ == 0) low = high = p;
  low.x = std::min(low.x, p.x);
  low.y = std::min(low.y, p.y);
  high.x = std::max(high.x, p.x);
  high.y = std::max(high.y, p.y);
  points.insert(point);
  views.insert(slot);
}

bool CameraRotationSupport::Sufficient() const {
  // Require several distinct cross-camera landmarks and a spatial extent.
  // Many observations of one temporal track cannot enable calibration.
  return points.size() >= 8 && views.size() >= 3 && pixels >= 24 &&
         cv::norm(high - low) >= 100.;
}

double* AddCameraRotation(ceres::Problem& problem, CameraRotations& angles,
                          const CameraRotations& previous, int id, double sigma,
                          const CameraRotationSupport& support) {
  if (sigma == 0. || !support.Sufficient()) return nullptr;
  if (id < 1 || !(sigma > 0. && sigma <= .01))
    throw std::invalid_argument("Invalid non-reference camera rotation prior");
  auto [it, inserted] = angles.emplace(id, Vector3::Zero());
  if (!inserted) throw std::logic_error("Repeated camera rotation prior");
  auto old = previous.find(id);
  if (old != previous.end()) it->second = old->second;
  double* x = it->second.data();
  problem.AddResidualBlock(
      new ceres::NormalPrior(Matrix3::Identity() / sigma, Vector3::Zero()),
      nullptr, x);
  const double bound = std::min(.01, 3. * sigma);
  for (int k = 0; k < 3; ++k) {
    problem.SetParameterLowerBound(x, k, -bound);
    problem.SetParameterUpperBound(x, k, bound);
  }
  return x;
}

Matrix3 RotationIncrement(const Vector3& radians) {
  const auto t = radians.norm();
  if (t < 1.e-12) return Matrix3::Identity();
  return Eigen::AngleAxisd(t, radians / t).toRotationMatrix();
}

void WriteCameraRotations(std::ostream& log, const StereoConfig& config,
                          const CameraRotations* angles) {
  if (!config.multiview_camera_rotation_sigma_rad) return;
  const auto write = [&](int id) {
    if (!angles) {
      for (const auto* label : {"active", "rx_rad", "ry_rad", "rz_rad"})
        log << ",cam" << id << '_' << label;
    } else if (const auto it = angles->find(id); it != angles->end()) {
      log << ",1," << it->second.x() << ',' << it->second.y() << ','
          << it->second.z();
    } else {
      log << ",0,0,0,0";
    }
  };
  write(1);
  for (int id : config.auxiliary_cameras) write(id);
}
}  // namespace keyframe::inertial
