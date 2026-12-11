#ifndef TIGER_VSLAM_SIM3_H_
#define TIGER_VSLAM_SIM3_H_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <functional>
#include <optional>
#include <vector>

namespace keyframe {

// y = scale * rotation * x + translation
struct Sim3 {
  double scale = 1.0;
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  Eigen::Vector3d translation = Eigen::Vector3d::Zero();

  Eigen::Vector3d operator*(const Eigen::Vector3d& point) const {
    return scale * (rotation * point) + translation;
  }
  Eigen::Vector3d inverseMap(const Eigen::Vector3d& point) const {
    return rotation.transpose() * (point - translation) / scale;
  }
  Sim3 inverse() const;
  static Sim3 Compose(const Sim3& a, const Sim3& b);
};

// Least-squares similarity alignment of src -> dst (Umeyama). Returns nullopt
// for fewer than three finite correspondences or a degenerate configuration.
std::optional<Sim3> UmeyamaSim3(const std::vector<Eigen::Vector3d>& src,
                                const std::vector<Eigen::Vector3d>& dst);

// RANSAC similarity alignment for 3D-3D loop correspondences. Inlier mask (if
// provided) is sized to the input and marks the refined consensus.
std::optional<Sim3> RansacSim3(const std::vector<Eigen::Vector3d>& src,
                               const std::vector<Eigen::Vector3d>& dst,
                               double inlier_threshold, int iterations,
                               std::vector<unsigned char>* inliers = nullptr,
                               const std::function<bool(const Sim3&, size_t)>&
                                   verify = {});

}  // namespace keyframe

#endif  // TIGER_VSLAM_SIM3_H_
