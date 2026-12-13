#include "tiger_vslam/exposure_temporal_flow.h"

#include <algorithm>
#include <array>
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
void ValidateImages(const cv::Mat& previous, const cv::Mat& current) {
  if (previous.empty() || current.empty() || previous.type() != CV_8UC1 ||
      current.type() != CV_8UC1 || previous.size() != current.size())
    throw std::invalid_argument("Temporal flow needs equal-size grayscale images");
}
TemporalFlowResult Flow(const cv::Mat& previous, const cv::Mat& current,
                        const std::vector<cv::Point2f>& before,
                        bool strict_reverse, double max_round_trip_pixels,
                        const std::vector<cv::Point2f>& predictions = {}) {
  TemporalFlowResult result;
  result.valid.resize(before.size());
  std::vector<unsigned char> status, reverse_status;
  std::vector<float> errors;
  result.forward = predictions;
  cv::calcOpticalFlowPyrLK(previous, current, before, result.forward, status,
                           errors, {21, 21}, 3, kCriteria,
                           predictions.empty() ? 0 : cv::OPTFLOW_USE_INITIAL_FLOW);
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
std::array<int, 4> BrightnessQuantiles(const cv::Mat& image) {
  std::array<int, 256> histogram{};
  int count = 0;
  for (int y = 0; y < image.rows; y += 4) {
    const auto* row = image.ptr<unsigned char>(y);
    for (int x = 0; x < image.cols; x += 4) {
      ++histogram[row[x]];
      ++count;
    }
  }
  std::array<int, 4> quantiles{};
  for (int value = 0, rank = 0, accumulated = 0; value < 256; ++value) {
    accumulated += histogram[value];
    while (rank < 4 && accumulated * 20 >= count * (15 + rank))
      quantiles[rank++] = value;
  }
  return quantiles;
}

double EstimateBrightnessGain(const cv::Mat& previous, const cv::Mat& current) {
  const auto before = BrightnessQuantiles(previous);
  const auto after = BrightnessQuantiles(current);
  std::vector<double> ratios;
  for (size_t i = 0; i < before.size(); ++i)
    if (before[i] >= 8 && after[i] >= 8 && before[i] < 245 && after[i] < 245)
      ratios.push_back(static_cast<double>(before[i]) / after[i]);
  if (ratios.size() < 2) return 1.;
  std::sort(ratios.begin(), ratios.end());
  const double gain = std::clamp(ratios[ratios.size() / 2], .4, 2.5);
  return std::abs(gain - 1.) >= .07 ? gain : 1.;
}
}  // namespace
TemporalFlowResult ExposureTemporalFlow(const cv::Mat& previous,
                                        const cv::Mat& current,
                                        const std::vector<cv::Point2f>& before,
                                        bool strict_reverse,
                                        double previous_over_current_gain,
                                        double max_round_trip_pixels) {
  ValidateImages(previous, current);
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

TemporalFlowResult ImageTemporalFlow(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<cv::Point2f>& before, bool strict_reverse,
    const std::vector<cv::Point2f>& predictions, double round_trip) {
  ValidateImages(previous, current);
  const double gain = EstimateBrightnessGain(previous, current);
  auto tracked = ExposureTemporalFlow(previous, current, before, strict_reverse,
                                      gain, round_trip);
  if (predictions.empty()) return tracked;
  if (predictions.size() != before.size())
    throw std::invalid_argument("Optical flow predictions must match source points");
  std::vector<cv::Point2f> missing, initial;
  std::vector<size_t> indices;
  for (size_t i = 0; i < before.size() && missing.size() < 64; ++i)
    if (!tracked.valid[i] && Inside(predictions[i], current.size())) {
      indices.push_back(i);
      missing.push_back(before[i]);
      initial.push_back(predictions[i]);
    }
  if (missing.empty()) return tracked;
  cv::Mat adjusted;
  if (gain == 1.)
    adjusted = current;
  else
    current.convertTo(adjusted, CV_8U, gain);
  const auto seeded = Flow(previous, adjusted, missing, strict_reverse, round_trip, initial);
  for (size_t j = 0; j < indices.size(); ++j) {
    cv::Point2f match = seeded.valid[j] ? seeded.forward[j] : initial[j];
    if (cv::norm(match - initial[j]) > 4 ||
        !RefinePhotometricPatch(previous, current, missing[j], match, 3)) continue;
    cv::Point2f back = missing[j];
    if (!RefinePhotometricPatch(current, previous, match, back, 2) ||
        cv::norm(back - missing[j]) >= round_trip) continue;
    tracked.forward[indices[j]] = match;
    tracked.valid[indices[j]] = 1;
  }
  return tracked;
}

bool RefinePhotometricPatch(const cv::Mat& reference, const cv::Mat& current,
                            const cv::Point2f& reference_pixel,
                            cv::Point2f& prediction, int search_radius) {
  constexpr int kWidth = 11;
  if (search_radius < 2 || search_radius > 8 ||
      !Inside(reference_pixel, reference.size()) ||
      !Inside(prediction, current.size())) return false;
  cv::Mat patch, region, scores;
  cv::getRectSubPix(reference, {kWidth, kWidth}, reference_pixel, patch);
  const int width = kWidth + 2 * search_radius;
  const int margin = width / 2 + 1;
  if (prediction.x < margin || prediction.y < margin ||
      prediction.x >= current.cols - margin || prediction.y >= current.rows - margin)
    return false;
  cv::getRectSubPix(current, {width, width}, prediction, region);
  cv::Scalar mean, stddev;
  cv::meanStdDev(patch, mean, stddev);
  if (stddev[0] < 5) return false;
  cv::matchTemplate(region, patch, scores, cv::TM_CCOEFF_NORMED);
  cv::Point best;
  double correlation;
  cv::minMaxLoc(scores, nullptr, &correlation, nullptr, &best);
  if (correlation < .87 || best.x == 0 || best.y == 0 ||
      best.x == scores.cols - 1 || best.y == scores.rows - 1) return false;
  const auto matched = region(cv::Rect(best.x, best.y, kWidth, kWidth));
  cv::meanStdDev(matched, mean, stddev);
  if (stddev[0] < 4 || cv::countNonZero(matched >= 250) > kWidth * kWidth / 3)
    return false;
  for (int y = 0; y < scores.rows; ++y)
    for (int x = 0; x < scores.cols; ++x)
      if ((std::abs(x - best.x) > 1 || std::abs(y - best.y) > 1) &&
          scores.at<float>(y, x) > correlation - .025) return false;
  const auto subpixel = [correlation](double before, double after) {
    const double curvature = 2 * correlation - before - after;
    return curvature > 1e-6 ? std::clamp((after - before) / (2 * curvature), -.5, .5) : 0.;
  };
  prediction += cv::Point2f(
      best.x - search_radius + subpixel(scores.at<float>(best.y, best.x - 1),
                                       scores.at<float>(best.y, best.x + 1)),
      best.y - search_radius + subpixel(scores.at<float>(best.y - 1, best.x),
                                       scores.at<float>(best.y + 1, best.x)));
  return true;
}
}  // namespace keyframe
