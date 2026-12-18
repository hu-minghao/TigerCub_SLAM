#include "tiger_vslam/stereo_triangulation.h"
#include "tiger_vslam/landmark_range.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace keyframe {
bool Retriangulate(const Camera& camera, const std::vector<StereoFrame>& frames,
                   std::vector<Landmark>& points, int begin) {
  struct System {
    Matrix3 h = Matrix3::Zero();
    Vector3 b = Vector3::Zero();
    int views = 0;
  };
  std::unordered_map<int, System> systems;
  for (int i = std::max(0, begin); i < static_cast<int>(frames.size()); ++i) {
    const auto& frame = frames[i];
    for (const auto& feature : frame.observations) {
      const Vector3 local =
          frame.pose.Transform(points.at(feature.point).position);
      if (local.z() < kMinLandmarkRange ||
          local.z() > kMaxLandmarkRange)
        continue;
      auto& system = systems[feature.point];
      auto add = [&](double u, double v, double baseline, bool vertical) {
        const double x = (u - camera.cx) / camera.fx;
        const double y = (v - camera.cy) / camera.fy;
        const Vector3 a = frame.pose.rotation.row(0).transpose() -
                          x * frame.pose.rotation.row(2).transpose();
        const double rhs = x * frame.pose.translation.z() -
                           frame.pose.translation.x() + baseline;
        const double weight = std::pow(camera.fx / local.z(), 2) *
                              feature.weight * feature.weight;
        system.h.noalias() += weight * a * a.transpose();
        system.b.noalias() += weight * a * rhs;
        if (vertical) {
          const Vector3 b = frame.pose.rotation.row(1).transpose() -
                            y * frame.pose.rotation.row(2).transpose();
          const double rhs_y =
              y * frame.pose.translation.z() - frame.pose.translation.y();
          system.h.noalias() += weight * b * b.transpose();
          system.b.noalias() += weight * b * rhs_y;
        }
      };
      add(feature.pixel.x, feature.pixel.y, 0, true);
      if (feature.right >= 0)
        add(feature.right, feature.pixel.y, camera.baseline, false);
      ++system.views;
    }
  }
  bool changed = false;
  for (const auto& entry : systems) {
    const auto& system = entry.second;
    if (system.views < 3) continue;
    const Eigen::SelfAdjointEigenSolver<Matrix3> spectrum(system.h);
    if (spectrum.info() != Eigen::Success ||
        spectrum.eigenvalues()[0] < 1e-5 * spectrum.eigenvalues()[2])
      continue;
    const Vector3 solution = system.h.ldlt().solve(system.b);
    auto& point = points[entry.first].position;
    if (solution.allFinite() && solution != point &&
        (solution - point).norm() < .2 * std::max(1.0, point.norm())) {
      point = solution;
      changed = true;
    }
  }
  return changed;
}
}  // namespace keyframe
