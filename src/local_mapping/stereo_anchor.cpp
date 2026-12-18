#include "tiger_vslam/stereo_anchor.h"
#include "tiger_vslam/landmark_range.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <unordered_set>

#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/stereo_patch_geometry.h"

namespace keyframe {
namespace {
constexpr int kRadius = 5;
constexpr int kPatchSize = 2 * kRadius + 1;
constexpr int kPatchArea = kPatchSize * kPatchSize;
double Sample(const cv::Mat& image, double x, double y) {
  const int ix = static_cast<int>(x), iy = static_cast<int>(y);
  const double a = x - ix, b = y - iy;
  return (1 - b) * ((1 - a) * image.at<unsigned char>(iy, ix) +
                    a * image.at<unsigned char>(iy, ix + 1)) +
         b * ((1 - a) * image.at<unsigned char>(iy + 1, ix) +
              a * image.at<unsigned char>(iy + 1, ix + 1));
}
}  // namespace
void AnchorPatchTracker::Remember(const cv::Mat& image,
                                  const StereoFrame& frame) {
  std::unordered_set<int> present;
  std::vector<Anchor*> new_anchors;
  for (const auto& feature : frame.observations) {
    present.insert(feature.point);
    auto existing = anchors_.find(feature.point);
    if (existing != anchors_.end() && frame.id - existing->second.frame < 40)
      continue;
    if (feature.pixel.x < 8 || feature.pixel.y < 8 ||
        feature.pixel.x >= image.cols - 8 || feature.pixel.y >= image.rows - 8)
      continue;
    Anchor anchor;
    anchor.frame = frame.id;
    anchor.pixel = feature.pixel;
    cv::getRectSubPix(image, {kPatchSize, kPatchSize}, feature.pixel,
                      anchor.patch, CV_32F);
    auto& stored = anchors_.insert_or_assign(feature.point, std::move(anchor))
                       .first->second;
    if (raw_context_) new_anchors.push_back(&stored);
  }
  for (auto it = anchors_.begin(); it != anchors_.end();) {
    if (!present.count(it->first))
      it = anchors_.erase(it);
    else
      ++it;
  }
  const auto build_rays = [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      auto& anchor = *new_anchors[i];
      anchor.rays.reserve(kPatchArea);
      for (int y = -kRadius; y <= kRadius; ++y) {
        for (int x = -kRadius; x <= kRadius; ++x) {
          Vector3 ray;
          if (!raw_context_->rig().UnprojectLeft(
                  {anchor.pixel.x + x, anchor.pixel.y + y}, ray))
            ray.setZero();
          anchor.rays.push_back(ray);
        }
      }
    }
  };
  if (parallel_ && new_anchors.size() > 1)
    parallel_->Run(new_anchors.size(), build_rays);
  else
    build_rays(0, new_anchors.size());
}
bool AnchorPatchTracker::Align(const cv::Mat& image, const Anchor& anchor,
                               const CameraPose& relative,
                               const Vector3& host_point,
                               Observation& feature) const {
  // A small fronto-parallel patch at the triangulated host depth. Translation
  // and rotation warp the patch; only its centre and affine brightness vary.
  const double depth = host_point.z();
  const auto project = [&](double x, double y) -> Eigen::Vector2d {
    const Vector3 ray((x - camera_.cx) / camera_.fx,
                      (y - camera_.cy) / camera_.fy, 1);
    const Vector3 point =
        relative.rotation * ray * depth + relative.translation;
    if (point.z() <= .1) return Eigen::Vector2d(-1e6, -1e6);
    return {camera_.fx * point.x() / point.z() + camera_.cx,
            camera_.fy * point.y() / point.z() + camera_.cy};
  };
  std::array<Eigen::Vector2d, kPatchArea> offsets;
  if (raw_context_) {
    const Vector3 normal = raw_context_->legacyCompatible()
                               ? Vector3::UnitZ().eval()
                               : host_point.normalized().eval();
    const double plane_distance = normal.dot(host_point);
    const auto warp = [&](size_t index) -> Eigen::Vector2d {
      Eigen::Vector2d result;
      return WarpHostRay(*raw_context_, relative, normal, plane_distance,
                         anchor.rays[index], result)
                 ? result
                 : Eigen::Vector2d(-1e6, -1e6);
    };
    const auto center = warp(kPatchArea / 2);
    for (size_t i = 0; i < offsets.size(); ++i) offsets[i] = warp(i) - center;
  } else {
    const auto center = project(anchor.pixel.x, anchor.pixel.y);
    size_t index = 0;
    for (int y = -kRadius; y <= kRadius; ++y)
      for (int x = -kRadius; x <= kRadius; ++x)
        offsets[index++] =
            project(anchor.pixel.x + x, anchor.pixel.y + y) - center;
  }
  const Eigen::Vector2d initial(feature.pixel.x, feature.pixel.y);
  Eigen::Vector4d parameters(initial.x(), initial.y(), 1, 0);
  double rmse = 1000;
  Eigen::Matrix4d information = Eigen::Matrix4d::Zero();
  for (int iteration = 0; iteration < 12; ++iteration) {
    information.setZero();
    Eigen::Vector4d gradient = Eigen::Vector4d::Zero();
    double squared = 0;
    int index = 0;
    for (int y = 0; y <= 2 * kRadius; ++y) {
      for (int x = 0; x <= 2 * kRadius; ++x, ++index) {
        const Eigen::Vector2d p = parameters.head<2>() + offsets[index];
        if (!p.allFinite() || p.x() < 2 || p.y() < 2 ||
            p.x() >= image.cols - 3 || p.y() >= image.rows - 3)
          return false;
        const double host = anchor.patch.at<float>(y, x);
        const double residual =
            Sample(image, p.x(), p.y()) - parameters[2] * host - parameters[3];
        const double gx = .5 * (Sample(image, p.x() + 1, p.y()) -
                                Sample(image, p.x() - 1, p.y()));
        const double gy = .5 * (Sample(image, p.x(), p.y() + 1) -
                                Sample(image, p.x(), p.y() - 1));
        const Eigen::Vector4d jacobian(gx, gy, -host, -1);
        const double weight =
            std::min(1.0, 10.0 / std::max(1e-9, std::abs(residual)));
        information.noalias() += weight * jacobian * jacobian.transpose();
        gradient.noalias() += weight * jacobian * residual;
        squared += residual * residual;
      }
    }
    if (information.topLeftCorner<2, 2>().determinant() < 1e-3) return false;
    information.diagonal().array() += 1e-6;
    const Eigen::Vector4d step = information.ldlt().solve(-gradient);
    if (!step.allFinite() || step.head<2>().norm() > 2) return false;
    parameters += step;
    if ((parameters.head<2>() - initial).norm() > 2 || parameters[2] < .5 ||
        parameters[2] > 2)
      return false;
    rmse = std::sqrt(squared / offsets.size());
    if (step.head<2>().norm() < 1e-3) break;
  }
  if (rmse > 15 || !parameters.allFinite()) return false;
  feature.pixel = {static_cast<float>(parameters[0]),
                   static_cast<float>(parameters[1])};
  // Keep a bounded information scale: patch noise and edge aperture should not
  // allow one feature to dominate the metric geometry.
  const double minimum = .5 * (information(0, 0) + information(1, 1) -
                               std::hypot(information(0, 0) - information(1, 1),
                                          2 * information(0, 1)));
  feature.weight = static_cast<float>(std::clamp(
      std::sqrt(std::max(0.0, minimum)) / (std::max(2.0, rmse) * 12), .5, 2.0));
  return true;
}
void AnchorPatchTracker::Refine(const cv::Mat& image, StereoFrame& frame,
                                const std::vector<StereoFrame>& history,
                                const std::vector<Landmark>& points) const {
  RefineWithLookup(
      image, frame,
      [&](int id) -> const CameraPose* {
        return id >= 0 && static_cast<size_t>(id) < history.size()
                   ? &history[id].pose
                   : nullptr;
      },
      [&](int id) -> const Vector3* {
        return id >= 0 && static_cast<size_t>(id) < points.size()
                   ? &points[id].position
                   : nullptr;
      },
      nullptr);
}

SnapshotRequirements AnchorPatchTracker::Requirements(size_t max_hosts) const {
  SnapshotRequirements result;
  for (const auto& entry : anchors_)
    result.host_frames.push_back(entry.second.frame);
  std::sort(result.host_frames.begin(), result.host_frames.end(),
            std::greater<int>());
  result.host_frames.erase(
      std::unique(result.host_frames.begin(), result.host_frames.end()),
      result.host_frames.end());
  if (result.host_frames.size() > max_hosts)
    result.host_frames.resize(max_hosts);
  return result;
}
void AnchorPatchTracker::Refine(const cv::Mat& image, StereoFrame& frame,
                                const LocalMapSnapshot& snapshot) const {
  Refine(image, frame, snapshot, nullptr);
}
void AnchorPatchTracker::Refine(const cv::Mat& image, StereoFrame& frame,
                                const LocalMapSnapshot& snapshot,
                                size_t* skipped_hosts) const {
  RefineWithLookup(
      image, frame,
      [&](int id) -> const CameraPose* {
        const auto* host = snapshot.FindFrame(id);
        return host ? &host->pose : nullptr;
      },
      [&](int id) -> const Vector3* {
        const auto* point = snapshot.FindPoint(id);
        return point ? &point->position : nullptr;
      },
      skipped_hosts);
}
void AnchorPatchTracker::RefineWithLookup(
    const cv::Mat& image, StereoFrame& frame,
    const std::function<const CameraPose*(int)>& host_lookup,
    const std::function<const Vector3*(int)>& point_lookup,
    size_t* skipped_hosts) const {
  if (skipped_hosts) {
    std::unordered_set<int> missing;
    for (const auto& feature : frame.observations) {
      const auto it = anchors_.find(feature.point);
      if (it != anchors_.end() && !host_lookup(it->second.frame))
        missing.insert(it->second.frame);
    }
    *skipped_hosts = missing.size();
  }
  for (auto& feature : frame.observations) feature.weight = 1;
  auto refine = [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      auto& feature = frame.observations[i];
      const auto it = anchors_.find(feature.point);
      if (it == anchors_.end()) continue;
      const auto* host = host_lookup(it->second.frame);
      const auto* point = point_lookup(feature.point);
      if (!host || !point) continue;
      const Vector3 host_point = host->Transform(*point);
      if (raw_context_ ? (host_point.allFinite() &&
                             host_point.norm() > kMinLandmarkRange)
                       : host_point.z() > kMinLandmarkRange)
        Align(image, it->second, Compose(frame.pose, Inverse(*host)),
              host_point, feature);
    }
  };
  if (parallel_ && frame.observations.size() > 1)
    parallel_->Run(frame.observations.size(), refine);
  else
    refine(0, frame.observations.size());
}
}  // namespace keyframe
