#ifndef TIGER_VSLAM_LOOP_FEATURES_H_
#define TIGER_VSLAM_LOOP_FEATURES_H_

#include <opencv2/features2d.hpp>
#include <functional>
#include <vector>

#include "tiger_vslam/euroc.h"

namespace keyframe {
class FeatureParallelExecutor;

struct LoopFeatures {
  int frame = -1;
  int ordinal = -1;
  int64_t timestamp = 0;
  cv::Size image_size;
  cv::Mat descriptors;
  std::vector<cv::KeyPoint> keypoints;
  std::vector<Observation> observations;
  std::vector<Vector3> camera_points;
  std::vector<unsigned char> depth_valid;
};

cv::Mat ExtractLoopDescriptors(const cv::Mat& left, const StereoFrame& frame,
                               int ordinal, int feature_count);

LoopFeatures ExtractLoopFeatures(
    const Camera& camera, const StereoImages& images, const StereoFrame& frame,
    int ordinal, FeatureParallelExecutor* parallel = nullptr,
    int feature_count = 2000,
    std::shared_ptr<const StereoModelContext> raw = {});

// Monocular loop features: no right image; 3D points come from associated map
// landmarks (point_lookup returns the world position for a landmark id).
LoopFeatures ExtractMonoLoopFeatures(
    const CameraModel* camera, const cv::Mat& left, const StereoFrame& frame,
    int ordinal, const std::function<Vector3(int)>& point_lookup,
    int feature_count = 2000);

}  // namespace keyframe

#endif  // TIGER_VSLAM_LOOP_FEATURES_H_
