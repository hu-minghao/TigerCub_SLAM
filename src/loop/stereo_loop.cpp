#include "tiger_vslam/stereo_loop.h"
#include "tiger_vslam/landmark_range.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/video/tracking.hpp>

namespace keyframe {
namespace {
bool Inside(const cv::Point2f& pixel, const cv::Mat& image, int margin = 16) {
  return std::isfinite(pixel.x) && std::isfinite(pixel.y) &&
         pixel.x >= margin && pixel.y >= margin &&
         pixel.x < image.cols - margin && pixel.y < image.rows - margin;
}
double Sample(const cv::Mat& image, const cv::Point2f& pixel) {
  const int x = static_cast<int>(pixel.x), y = static_cast<int>(pixel.y);
  const double a = pixel.x - x, b = pixel.y - y;
  return (1 - b) * ((1 - a) * image.at<unsigned char>(y, x) +
                    a * image.at<unsigned char>(y, x + 1)) +
         b * ((1 - a) * image.at<unsigned char>(y + 1, x) +
              a * image.at<unsigned char>(y + 1, x + 1));
}
// Plane-warped zero-mean correlation tolerates independent affine exposure.
bool ConsistentPatch(const Camera& camera, const cv::Mat& host_image,
                     const cv::Mat& image, const CameraPose& relative,
                     double depth, const cv::Point2f& host,
                     const cv::Point2f& tracked) {
  auto project = [&](const cv::Point2f& pixel) -> cv::Point2f {
    const Vector3 point = relative.Transform(
        Vector3((pixel.x - camera.cx) * depth / camera.fx,
                (pixel.y - camera.cy) * depth / camera.fy, depth));
    if (point.z() <= .1) return {-1000, -1000};
    return {static_cast<float>(camera.fx * point.x() / point.z() + camera.cx),
            static_cast<float>(camera.fy * point.y() / point.z() + camera.cy)};
  };
  const auto center = project(host);
  double sum_a = 0, sum_b = 0, aa = 0, bb = 0, ab = 0;
  for (int y = -4; y <= 4; ++y) {
    for (int x = -4; x <= 4; ++x) {
      const auto p = host + cv::Point2f(x, y);
      const auto q = project(p) - center + tracked;
      if (!Inside(p, host_image, 2) || !Inside(q, image, 2)) return false;
      const double a = Sample(host_image, p), b = Sample(image, q);
      sum_a += a;
      sum_b += b;
      aa += a * a;
      bb += b * b;
      ab += a * b;
    }
  }
  const double var_a = aa - sum_a * sum_a / 81;
  const double var_b = bb - sum_b * sum_b / 81;
  return var_a > 81 * 16 && var_b > 81 * 16 &&
         (ab - sum_a * sum_b / 81) / std::sqrt(var_a * var_b) > .8;
}
bool Spread(const std::vector<Observation>& observations,
            const cv::Size& size) {
  std::array<bool, 12> cells{};
  float min_x = size.width, max_x = 0, min_y = size.height, max_y = 0;
  for (const auto& feature : observations) {
    const auto p = feature.pixel;
    const int x = std::clamp(static_cast<int>(p.x * 4 / size.width), 0, 3);
    const int y = std::clamp(static_cast<int>(p.y * 3 / size.height), 0, 2);
    cells[y * 4 + x] = true;
    min_x = std::min(min_x, p.x);
    max_x = std::max(max_x, p.x);
    min_y = std::min(min_y, p.y);
    max_y = std::max(max_y, p.y);
  }
  return std::count(cells.begin(), cells.end(), true) >= 6 &&
         max_x - min_x > .3 * size.width && max_y - min_y > .25 * size.height;
}
bool PoseAgreement(const CameraPose& a, const CameraPose& b, double distance,
                   double angle) {
  return (a.Center() - b.Center()).norm() < distance &&
         Eigen::AngleAxisd(a.rotation * b.rotation.transpose()).angle() < angle;
}
}  // namespace
bool HistoricalLoopMatcher::Verify(const cv::Mat& historical_image,
                                   const StereoImages& images,
                                   const StereoFrame& historical,
                                   const StereoFrame& current,
                                   const std::vector<Landmark>& points,
                                   StereoFrame& proposal) const {
  if (historical_image.type() != CV_8UC1 || images.left.type() != CV_8UC1 ||
      images.right.type() != CV_8UC1 || historical_image.empty() ||
      images.left.empty() || images.right.empty())
    return false;
  std::vector<cv::Point2f> before, after, reverse;
  std::vector<int> ids;
  for (const auto& feature : historical.observations) {
    const Vector3 local =
        current.pose.Transform(points.at(feature.point).position);
    if (!local.allFinite() || local.z() < kMinLandmarkRange ||
        !Inside(feature.pixel, historical_image))
      continue;
    const cv::Point2f prediction(
        camera_.fx * local.x() / local.z() + camera_.cx,
        camera_.fy * local.y() / local.z() + camera_.cy);
    if (!Inside(prediction, images.left)) continue;
    before.push_back(feature.pixel);
    after.push_back(prediction);
    ids.push_back(feature.point);
  }
  if (ids.size() < 40) return false;
  const auto predicted = after;
  std::vector<unsigned char> forward, backward;
  std::vector<float> errors;
  const cv::TermCriteria criteria(
      cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 40, .001);
  cv::calcOpticalFlowPyrLK(historical_image, images.left, before, after,
                           forward, errors, {31, 31}, 4, criteria,
                           cv::OPTFLOW_USE_INITIAL_FLOW);
  reverse = before;
  cv::calcOpticalFlowPyrLK(images.left, historical_image, after, reverse,
                           backward, errors, {31, 31}, 4, criteria,
                           cv::OPTFLOW_USE_INITIAL_FLOW);
  StereoFrame candidate = current;
  candidate.observations.clear();
  const auto relative = Compose(current.pose, Inverse(historical.pose));
  for (size_t i = 0; i < ids.size(); ++i) {
    if (!forward[i] || !backward[i] || !Inside(after[i], images.left) ||
        cv::norm(reverse[i] - before[i]) >= .5 ||
        cv::norm(after[i] - predicted[i]) >= 12)
      continue;
    const double depth = historical.pose.Transform(points[ids[i]].position).z();
    if (depth > kMinLandmarkRange &&
        ConsistentPatch(camera_, historical_image, images.left, relative,
                        depth, before[i], after[i]))
      candidate.observations.push_back({ids[i], after[i], -1});
  }
  StereoFrontend(camera_).MatchStereo(images, candidate.observations);
  auto& features = candidate.observations;
  features.erase(std::remove_if(features.begin(), features.end(),
                                [](const Observation& feature) {
                                  return feature.right < 0;
                                }),
                 features.end());
  const auto inputs = features.size();
  if (inputs < 40 || !StereoOptimizer(camera_).Track(candidate, points) ||
      features.size() < 40 || features.size() < .5 * inputs ||
      !Spread(features, images.left.size()) ||
      !PoseAgreement(current.pose, candidate.pose, .5, .12))
    return false;
  std::vector<double> left_errors, right_errors;
  for (const auto& feature : features) {
    const Vector3 p = candidate.pose.Transform(points[feature.point].position);
    if (p.z() <= kMinLandmarkRange) return false;
    const double u = camera_.fx * p.x() / p.z() + camera_.cx;
    const double v = camera_.fy * p.y() / p.z() + camera_.cy;
    left_errors.push_back(std::hypot(u - feature.pixel.x, v - feature.pixel.y));
    right_errors.push_back(
        std::abs(u - camera_.fx * camera_.baseline / p.z() - feature.right));
  }
  std::sort(left_errors.begin(), left_errors.end());
  std::sort(right_errors.begin(), right_errors.end());
  if (left_errors[left_errors.size() / 2] > .8 ||
      right_errors[right_errors.size() / 2] > .8)
    return false;
  proposal = std::move(candidate);
  return true;
}
}  // namespace keyframe
