#include "tiger_vslam/mono_loop_geometry.h"

#include <algorithm>
#include <cmath>
#include <opencv2/features2d.hpp>
#include <vector>

#include "tiger_vslam/sim3.h"

namespace keyframe {
namespace {
double MedianRange(const std::vector<Vector3>& points) {
  std::vector<double> ranges;
  ranges.reserve(points.size());
  for (const auto& point : points) ranges.push_back(point.norm());
  const auto middle = ranges.begin() + ranges.size() / 2;
  std::nth_element(ranges.begin(), middle, ranges.end());
  return *middle;
}
}  // namespace

LoopGeometryResult VerifyMonoSim3Loop(const LoopFeatures& reference,
                                      const LoopFeatures& current,
                                      double relative_inlier_threshold,
                                      int ransac_iterations, int min_inliers,
                                      const CameraModel* camera) {
  LoopGeometryResult result;
  result.reference = reference.frame;
  result.current = current.frame;
  result.constraint.reference = reference.frame;
  result.constraint.current = current.frame;
  result.constraint.reference_timestamp = reference.timestamp;
  result.constraint.current_timestamp = current.timestamp;
  if (reference.descriptors.empty() || current.descriptors.empty() ||
      reference.descriptors.type() != CV_8U ||
      current.descriptors.type() != CV_8U ||
      reference.descriptors.cols != current.descriptors.cols ||
      reference.camera_points.size() != static_cast<size_t>(reference.descriptors.rows) ||
      current.camera_points.size() != static_cast<size_t>(current.descriptors.rows) ||
      reference.depth_valid.size() != static_cast<size_t>(reference.descriptors.rows) ||
      current.depth_valid.size() != static_cast<size_t>(current.descriptors.rows) ||
      !(relative_inlier_threshold > 0 && std::isfinite(relative_inlier_threshold))) {
    result.reason = "invalid monocular loop features";
    result.constraint.reason = result.reason;
    return result;
  }
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  std::vector<std::vector<cv::DMatch>> knn;
  matcher.knnMatch(reference.descriptors, current.descriptors, knn, 2);
  std::vector<Eigen::Vector3d> src, dst;
  std::vector<int> ref_index, cur_index;
  std::vector<const cv::DMatch*> matches(current.descriptors.rows, nullptr);
  for (const auto& pair : knn) {
    if (pair.size() < 2) continue;
    if (!(pair[0].distance < .75f * pair[1].distance)) continue;
    const int r = pair[0].queryIdx;
    const int c = pair[0].trainIdx;
    if (r < 0 || c < 0 || !reference.depth_valid[r] || !current.depth_valid[c])
      continue;
    if (!matches[c] || pair[0].distance < matches[c]->distance)
      matches[c] = &pair[0];
  }
  for (const auto* match : matches) {
    if (!match) continue;
    const int r = match->queryIdx, c = match->trainIdx;
    if (!reference.camera_points[r].allFinite() ||
        !current.camera_points[c].allFinite())
      continue;
    src.push_back(reference.camera_points[r]);
    dst.push_back(current.camera_points[c]);
    ref_index.push_back(r);
    cur_index.push_back(c);
  }
  result.matches = static_cast<int>(src.size());
  result.constraint.matches = result.matches;
  if (static_cast<int>(src.size()) < std::max(3, min_inliers)) {
    result.reason = "insufficient monocular loop matches";
    result.constraint.reason = result.reason;
    return result;
  }
  const double reference_range = MedianRange(src);
  const double current_range = MedianRange(dst);
  if (!(reference_range > 0 && std::isfinite(reference_range) &&
        current_range > 0 && std::isfinite(current_range))) {
    result.reason = "invalid monocular loop landmark range";
    result.constraint.reason = result.reason;
    return result;
  }
  // The scales of the two local reconstructions can differ. Evaluate 3D
  // consensus in dimensionless camera coordinates and leave the pixel gates
  // in the original camera model. Convert the resulting pose back afterwards.
  for (auto& point : src) point /= reference_range;
  for (auto& point : dst) point /= current_range;
  const double range_ratio = current_range / reference_range;
  const auto reprojects = [&](const Vector3& point, cv::Point2f observed) {
    Eigen::Vector2d projected;
    return camera->project(point, projected) &&
           (projected - Eigen::Vector2d(observed.x, observed.y)).squaredNorm() <= 25.;
  };
  const auto verify = [&](const Sim3& model, size_t i) {
    const double scale = model.scale * range_ratio;
    return scale > 0.1 && scale < 10.0 &&
           (!camera ||
            (static_cast<size_t>(ref_index[i]) < reference.observations.size() &&
             static_cast<size_t>(cur_index[i]) < current.observations.size() &&
             reprojects(current_range * (model * src[i]),
                        current.observations[cur_index[i]].pixel) &&
             reprojects(reference_range * model.inverseMap(dst[i]),
                        reference.observations[ref_index[i]].pixel)));
  };
  std::vector<unsigned char> mask;
  const auto sim3 = RansacSim3(src, dst, relative_inlier_threshold,
                              ransac_iterations, &mask, verify);
  if (!sim3) {
    result.reason = "sim3 estimation failed";
    result.constraint.reason = result.reason;
    return result;
  }
  int inliers = 0;
  for (size_t i = 0; i < mask.size(); ++i) {
    if (!mask[i]) continue;
    ++inliers;
    LoopPointPair pair;
    pair.reference_feature = ref_index[i];
    pair.current_feature = cur_index[i];
    if (ref_index[i] < static_cast<int>(reference.observations.size()))
      pair.reference_point = reference.observations[ref_index[i]].point;
    if (cur_index[i] < static_cast<int>(current.observations.size()))
      pair.current_point = current.observations[cur_index[i]].point;
    result.pairs.push_back(pair);
    if (ref_index[i] < static_cast<int>(reference.keypoints.size()) &&
        cur_index[i] < static_cast<int>(current.keypoints.size())) {
      const auto& a = reference.keypoints[ref_index[i]].pt;
      const auto& b = current.keypoints[cur_index[i]].pt;
      result.match_pixels.push_back({a.x, a.y, b.x, b.y});
    }
  }
  result.inliers = inliers;
  result.constraint.inliers = inliers;
  if (inliers < min_inliers) {
    result.reason = "insufficient sim3 inliers or implausible scale";
    result.constraint.reason = result.reason;
    return result;
  }
  result.accepted = true;
  result.constraint.accepted = true;
  result.current_from_reference.rotation = sim3->rotation;
  result.current_from_reference.translation = current_range * sim3->translation;
  result.constraint.current_from_reference = result.current_from_reference;
  result.constraint.scale = range_ratio * sim3->scale;
  result.reason = "accepted";
  result.constraint.reason = result.reason;
  return result;
}

}  // namespace keyframe
