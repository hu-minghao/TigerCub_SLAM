#include "tiger_vslam/loop_features.h"
#include "tiger_vslam/landmark_range.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <opencv2/features2d.hpp>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "tiger_vslam/stereo_model_context.h"

namespace keyframe {
namespace {
constexpr uint64_t kLoopSeedBase = 0x9e3779b97f4a7c15ULL;
constexpr double kAssociationRadiusSquared = 4.0;

class OpenCvRngScope {
 public:
  explicit OpenCvRngScope(uint64_t seed) : state_(cv::theRNG().state) {
    cv::theRNG().state = seed;
  }
  ~OpenCvRngScope() { cv::theRNG().state = state_; }

  OpenCvRngScope(const OpenCvRngScope&) = delete;
  OpenCvRngScope& operator=(const OpenCvRngScope&) = delete;

 private:
  uint64_t state_;
};

uint64_t FrameSeed(int frame, int ordinal) {
  return kLoopSeedBase ^
         (static_cast<uint64_t>(static_cast<uint32_t>(frame)) << 32) ^
         static_cast<uint32_t>(ordinal);
}

struct Association {
  double distance_squared = 0.0;
  int point = -1;
  size_t feature_index = 0;
  size_t observation_index = 0;
};

void AssociateMapPoints(const StereoFrame& frame, LoopFeatures& features,
                        double radius_squared = kAssociationRadiusSquared) {
  std::vector<Association> candidates;
  for (size_t feature_index = 0; feature_index < features.keypoints.size();
       ++feature_index) {
    const cv::Point2f pixel = features.keypoints[feature_index].pt;
    for (size_t observation_index = 0;
         observation_index < frame.observations.size(); ++observation_index) {
      const Observation& observation = frame.observations[observation_index];
      if (observation.point < 0) continue;
      const double dx = static_cast<double>(pixel.x) - observation.pixel.x;
      const double dy = static_cast<double>(pixel.y) - observation.pixel.y;
      const double distance_squared = dx * dx + dy * dy;
      if (distance_squared <= radius_squared) {
        candidates.push_back({distance_squared, observation.point,
                              feature_index, observation_index});
      }
    }
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const Association& lhs, const Association& rhs) {
              return std::tie(lhs.distance_squared, lhs.point,
                              lhs.feature_index, lhs.observation_index) <
                     std::tie(rhs.distance_squared, rhs.point,
                              rhs.feature_index, rhs.observation_index);
            });

  std::vector<unsigned char> feature_used(features.keypoints.size(), 0);
  std::vector<unsigned char> observation_used(frame.observations.size(), 0);
  std::unordered_set<int> assigned_points;
  for (const Association& candidate : candidates) {
    if (feature_used[candidate.feature_index] ||
        observation_used[candidate.observation_index] ||
        assigned_points.find(candidate.point) != assigned_points.end()) {
      continue;
    }
    features.observations[candidate.feature_index].point = candidate.point;
    feature_used[candidate.feature_index] = 1;
    observation_used[candidate.observation_index] = 1;
    assigned_points.insert(candidate.point);
  }
}

LoopFeatures DescribeLoopImage(const cv::Mat& image, const StereoFrame& frame,
                               int ordinal, int feature_count) {
  LoopFeatures result;
  result.frame = frame.id;
  result.ordinal = ordinal;
  result.timestamp = frame.timestamp;
  result.image_size = image.size();
  const cv::Ptr<cv::ORB> orb = cv::ORB::create(feature_count);
  orb->detectAndCompute(image, cv::noArray(), result.keypoints,
                        result.descriptors);
  result.descriptors = result.descriptors.clone();
  if (result.keypoints.size() != static_cast<size_t>(result.descriptors.rows))
    throw std::runtime_error("ORB descriptors and keypoints are misaligned");
  return result;
}

}  // namespace

cv::Mat ExtractLoopDescriptors(const cv::Mat& left, const StereoFrame& frame,
                               int ordinal, int feature_count) {
  OpenCvRngScope rng_scope(FrameSeed(frame.id, ordinal));
  if (left.empty() || left.type() != CV_8UC1)
    throw std::invalid_argument(
        "Loop descriptor extraction requires a grayscale image");
  return DescribeLoopImage(left, frame, ordinal, feature_count).descriptors;
}

LoopFeatures ExtractLoopFeatures(
    const Camera& camera, const StereoImages& images, const StereoFrame& frame,
    int ordinal, FeatureParallelExecutor* parallel, int feature_count,
    std::shared_ptr<const StereoModelContext> raw) {
  OpenCvRngScope rng_scope(FrameSeed(frame.id, ordinal));
  if (images.left.empty() || images.right.empty() ||
      images.left.size() != images.right.size() ||
      images.left.type() != CV_8UC1 || images.right.type() != CV_8UC1) {
    throw std::invalid_argument(
        "Loop feature extraction requires matching grayscale stereo images");
  }
  if (!std::isfinite(camera.fx) || !std::isfinite(camera.fy) ||
      !std::isfinite(camera.cx) || !std::isfinite(camera.cy) ||
      !std::isfinite(camera.baseline) || camera.fx <= 0.0 || camera.fy <= 0.0 ||
      camera.baseline <= 0.0) {
    throw std::invalid_argument(
        "Loop feature extraction requires a valid camera");
  }

  LoopFeatures result =
      DescribeLoopImage(images.left, frame, ordinal, feature_count);
  result.observations.reserve(result.keypoints.size());
  for (const cv::KeyPoint& keypoint : result.keypoints) {
    result.observations.push_back({-1, keypoint.pt, -1.0F});
  }
  StereoFrontend(camera, false, parallel, raw)
      .MatchStereo(images, result.observations, false);
  AssociateMapPoints(frame, result);

  result.camera_points.assign(result.keypoints.size(), Vector3::Zero());
  result.depth_valid.assign(result.keypoints.size(), 0);
  for (size_t i = 0; i < result.observations.size(); ++i) {
    const Observation& observation = result.observations[i];
    if (raw) {
      result.depth_valid[i] =
          observation.right >= 0 &&
          raw->rig().Triangulate({observation.pixel.x, observation.pixel.y},
                                 {observation.right, observation.right_y},
                                 kMinLandmarkRange, kMaxLandmarkRange,
                                 result.camera_points[i]);
      continue;
    }
    const double disparity = observation.pixel.x - observation.right;
    if (observation.right < 0.0F || !std::isfinite(disparity) ||
        disparity <= 0.0) {
      continue;
    }
    const double depth = camera.fx * camera.baseline / disparity;
    if (!std::isfinite(depth) || depth <= 0.0) {
      continue;
    }
    const Vector3 point((observation.pixel.x - camera.cx) * depth / camera.fx,
                        (observation.pixel.y - camera.cy) * depth / camera.fy,
                        depth);
    if (!point.allFinite() || point.z() <= 0.0) continue;
    result.camera_points[i] = point;
    result.depth_valid[i] = 1;
  }
  return result;
}


LoopFeatures ExtractMonoLoopFeatures(
    const CameraModel* camera, const cv::Mat& left, const StereoFrame& frame,
    int ordinal, const std::function<Vector3(int)>& point_lookup,
    int feature_count) {
  OpenCvRngScope rng_scope(FrameSeed(frame.id, ordinal));
  if (left.empty() || left.type() != CV_8UC1)
    throw std::invalid_argument(
        "Mono loop descriptor extraction requires a grayscale image");
  LoopFeatures result;
  result.frame = frame.id;
  result.ordinal = ordinal;
  result.timestamp = frame.timestamp;
  result.image_size = left.size();
  std::vector<cv::KeyPoint> keypoints;
  std::vector<Observation> observations;
  keypoints.reserve(frame.observations.size());
  observations.reserve(frame.observations.size());
  for (const auto& observation : frame.observations) {
    if (observation.point < 0 || static_cast<int>(keypoints.size()) >= feature_count)
      continue;
    if (!std::isfinite(observation.pixel.x) ||
        !std::isfinite(observation.pixel.y) || observation.pixel.x < 0 ||
        observation.pixel.y < 0 || observation.pixel.x >= left.cols ||
        observation.pixel.y >= left.rows)
      continue;
    const int x = cvRound(observation.pixel.x);
    const int y = cvRound(observation.pixel.y);
    constexpr int kPatchRadius = 15;
    if (x < kPatchRadius || y < kPatchRadius ||
        x >= left.cols - kPatchRadius || y >= left.rows - kPatchRadius)
      continue;
    int moment_x = 0, moment_y = 0;
    for (int dy = -kPatchRadius; dy <= kPatchRadius; ++dy) {
      const int extent = std::sqrt(kPatchRadius * kPatchRadius - dy * dy);
      const auto* row = left.ptr<unsigned char>(y + dy);
      for (int dx = -extent; dx <= extent; ++dx) {
        moment_x += dx * row[x + dx];
        moment_y += dy * row[x + dx];
      }
    }
    keypoints.emplace_back(observation.pixel, 31.f,
                           cv::fastAtan2(moment_y, moment_x), 0.f, 0,
                           static_cast<int>(observations.size()));
    observations.push_back(observation);
  }
  if (keypoints.empty()) return result;
  const cv::Ptr<cv::ORB> orb = cv::ORB::create(std::max(feature_count, 500));
  orb->compute(left, keypoints, result.descriptors);
  for (const auto& keypoint : keypoints)
    result.observations.push_back(observations.at(keypoint.class_id));
  result.keypoints = std::move(keypoints);
  result.camera_points.assign(result.keypoints.size(), Vector3::Zero());
  result.depth_valid.assign(result.keypoints.size(), 0);
  if (point_lookup) {
    for (size_t i = 0;
         i < result.observations.size() && i < result.camera_points.size();
         ++i) {
      const int point = result.observations[i].point;
      if (point < 0) continue;
      const Vector3 world = point_lookup(point);
      if (!world.allFinite()) continue;
      const Vector3 local = frame.pose.Transform(world);
      Eigen::Vector2d projected;
      if (!local.allFinite() ||
          (camera ? !camera->project(local, projected) : local.z() <= 1e-3))
        continue;
      result.camera_points[i] = local;
      result.depth_valid[i] = 1;
    }
  }
  return result;
}

}  // namespace keyframe
