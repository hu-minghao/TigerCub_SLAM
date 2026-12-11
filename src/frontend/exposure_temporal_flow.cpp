#include "tiger_vslam/exposure_temporal_flow.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>

namespace keyframe {
namespace {
const cv::TermCriteria kCriteria(cv::TermCriteria::COUNT |
                                     cv::TermCriteria::EPS,
                                 40, .001);
bool Inside(const cv::Point2f& p, const cv::Size& size) {
  return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= 10 && p.y >= 10 &&
         p.x < size.width - 10 && p.y < size.height - 10;
}
TemporalFlowResult Flow(const cv::Mat& previous, const cv::Mat& current,
                        const std::vector<cv::Point2f>& before,
                        bool strict_reverse, double max_round_trip_pixels) {
  TemporalFlowResult result;
  result.valid.resize(before.size());
  std::vector<unsigned char> status, reverse_status;
  std::vector<float> errors;
  cv::calcOpticalFlowPyrLK(previous, current, before, result.forward, status,
                           errors, {21, 21}, 3, kCriteria);
  std::vector<size_t> indices;
  std::vector<cv::Point2f> input, reverse;
  for (size_t i = 0; i < before.size(); ++i) {
    if (!strict_reverse ||
        (status[i] && Inside(result.forward[i], current.size()))) {
      indices.push_back(i);
      input.push_back(result.forward[i]);
    }
  }
  if (input.empty()) return result;
  cv::calcOpticalFlowPyrLK(current, previous, input, reverse, reverse_status,
                           errors, {21, 21}, 3, kCriteria);
  for (size_t j = 0; j < indices.size(); ++j) {
    const size_t i = indices[j];
    result.valid[i] =
        status[i] && reverse_status[j] &&
        Inside(result.forward[i], current.size()) &&
        (!strict_reverse || Inside(reverse[j], previous.size())) &&
        cv::norm(before[i] - reverse[j]) < max_round_trip_pixels;
  }
  return result;
}
}  // namespace
TemporalFlowResult ExposureTemporalFlow(const cv::Mat& previous,
                                        const cv::Mat& current,
                                        const std::vector<cv::Point2f>& before,
                                        bool strict_reverse,
                                        double previous_over_current_gain,
                                        double max_round_trip_pixels) {
  if (previous.empty() || current.empty() || previous.type() != CV_8UC1 ||
      current.type() != CV_8UC1 || previous.size() != current.size())
    throw std::invalid_argument(
        "Temporal flow needs equal-size grayscale images");
  for (const auto& point : before)
    if (!std::isfinite(point.x) || !std::isfinite(point.y))
      throw std::invalid_argument("Temporal flow point must be finite");
  if (!std::isfinite(previous_over_current_gain) ||
      previous_over_current_gain <= 0)
    throw std::invalid_argument("Exposure ratio must be finite and positive");
  if (before.empty()) return {};
  auto raw = Flow(previous, current, before, strict_reverse, max_round_trip_pixels);
  if (previous_over_current_gain == 1.0) return raw;
  cv::Mat compensated;
  current.convertTo(compensated, CV_8U, previous_over_current_gain);
  auto retry = Flow(previous, compensated, before, strict_reverse, max_round_trip_pixels);
  const auto count = [](const TemporalFlowResult& flow) {
    return std::count(flow.valid.begin(), flow.valid.end(), 1);
  };
  return count(retry) > count(raw) ? std::move(retry) : std::move(raw);
}
}  // namespace keyframe
