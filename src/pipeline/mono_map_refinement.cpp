#include "tiger_vslam/mono_map_refinement.h"

#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <unordered_map>
#include <vector>

namespace keyframe {
namespace {
struct ObservationRef {
  const StereoFrame* frame;
  cv::Point2f pixel;
};

cv::Mat Projection(const CameraPose& pose, const cv::Mat& K) {
  cv::Mat R, t;
  cv::eigen2cv(pose.rotation, R);
  cv::eigen2cv(pose.translation, t);
  cv::Mat Rt = cv::Mat::eye(3, 4, CV_64F);
  R.copyTo(Rt(cv::Rect(0, 0, 3, 3)));
  t.copyTo(Rt(cv::Rect(3, 0, 1, 3)));
  return K * Rt;
}
}  // namespace

bool RefineMonocularLandmarks(LocalMapWriteView map, const Camera& camera) {
  if (map.points.empty() || map.keyframes.empty()) return false;
  const cv::Mat K = (cv::Mat_<double>(3, 3) << camera.fx, 0, camera.cx, 0,
                     camera.fy, camera.cy, 0, 0, 1);
  std::unordered_map<int, std::vector<ObservationRef>> observations;
  // Use every committed frame (ordinary frames included), not only keyframes:
  // a candidate born at one keyframe may only be observed by ordinary frames.
  for (const auto& frame : map.frames) {
    if (frame.status == "placeholder") continue;
    for (const auto& observation : frame.observations)
      if (observation.point >= 0)
        observations[observation.point].push_back({&frame, observation.pixel});
  }

  bool changed = false;
  for (auto& entry : observations) {
    auto& list = entry.second;
    if (list.size() < 2) continue;
    if (list.size() > 10) {
      std::vector<ObservationRef> sampled;
      for (size_t k = 0; k < 10; ++k)
        sampled.push_back(list[k * (list.size() - 1) / 9]);
      list.swap(sampled);
    }
    double best_parallax = 0;
    Eigen::Vector3d best_point = Eigen::Vector3d::Zero();
    bool found = false;
    for (size_t i = 0; i < list.size(); ++i) {
      for (size_t j = i + 1; j < list.size(); ++j) {
        const auto& a = *list[i].frame;
        const auto& b = *list[j].frame;
        Eigen::Vector3d ra((list[i].pixel.x - camera.cx) / camera.fx,
                           (list[i].pixel.y - camera.cy) / camera.fy, 1.0);
        Eigen::Vector3d rb((list[j].pixel.x - camera.cx) / camera.fx,
                           (list[j].pixel.y - camera.cy) / camera.fy, 1.0);
        ra.normalize();
        rb.normalize();
        const double parallax =
            std::acos(std::clamp(
                          (a.pose.rotation.transpose() * ra)
                              .dot(b.pose.rotation.transpose() * rb),
                          -1.0, 1.0)) *
            180.0 / M_PI;
        if (parallax < 1.0 || parallax <= best_parallax) continue;
        cv::Mat x1(2, 1, CV_64F), x2(2, 1, CV_64F), X4;
        x1.at<double>(0, 0) = list[i].pixel.x;
        x1.at<double>(1, 0) = list[i].pixel.y;
        x2.at<double>(0, 0) = list[j].pixel.x;
        x2.at<double>(1, 0) = list[j].pixel.y;
        cv::triangulatePoints(Projection(a.pose, K), Projection(b.pose, K), x1,
                              x2, X4);
        const double w = X4.at<double>(3, 0);
        if (std::abs(w) < 1e-12) continue;
        const Eigen::Vector3d X(X4.at<double>(0, 0) / w,
                                X4.at<double>(1, 0) / w,
                                X4.at<double>(2, 0) / w);
        if (!X.allFinite()) continue;
        const Eigen::Vector3d ca = a.pose.Transform(X);
        const Eigen::Vector3d cb = b.pose.Transform(X);
        if (ca.z() <= 0.1 || cb.z() <= 0.1) continue;
        const Eigen::Vector2d ua(camera.fx * ca.x() / ca.z() + camera.cx,
                                 camera.fy * ca.y() / ca.z() + camera.cy);
        const Eigen::Vector2d ub(camera.fx * cb.x() / cb.z() + camera.cx,
                                 camera.fy * cb.y() / cb.z() + camera.cy);
        if ((ua - Eigen::Vector2d(list[i].pixel.x, list[i].pixel.y)).norm() > 3.0)
          continue;
        if ((ub - Eigen::Vector2d(list[j].pixel.x, list[j].pixel.y)).norm() > 3.0)
          continue;
        best_parallax = parallax;
        best_point = X;
        found = true;
      }
    }
    if (!found) continue;
    if ((map.points[entry.first].position - best_point).norm() > 1e-9) {
      map.points[entry.first].position = best_point;
      changed = true;
    }
  }

  // Drop observations that no longer reproject under the refined geometry.
  for (int id : map.keyframes) {
    if (id < 0 || id >= static_cast<int>(map.frames.size())) continue;
    auto& frame = map.frames[id];
    const size_t before = frame.observations.size();
    frame.observations.erase(
        std::remove_if(frame.observations.begin(), frame.observations.end(),
                       [&](const Observation& observation) {
                         if (observation.point < 0 ||
                             observation.point >=
                                 static_cast<int>(map.points.size()))
                           return false;
                         const Eigen::Vector3d local = frame.pose.Transform(
                             map.points[observation.point].position);
                         if (!local.allFinite() || local.z() <= 0.1) return true;
                         const double u = camera.fx * local.x() / local.z() +
                                          camera.cx;
                         const double v = camera.fy * local.y() / local.z() +
                                          camera.cy;
                         return std::hypot(u - observation.pixel.x,
                                           v - observation.pixel.y) > 6.0;
                       }),
        frame.observations.end());
    changed |= frame.observations.size() != before;
  }
  return changed;
}

}  // namespace keyframe
