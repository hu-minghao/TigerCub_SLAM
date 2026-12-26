#include "tiger_vslam/exposure_temporal_flow.h"
#include "tiger_vslam/euroc.h"
#include "vi_stereo_tracks.h"
#include "tiger_vslam/feature_parallel.h"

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
// Recovery can scan up to 900 temporary corners across several views.
// Bound the iterations for the first pass only. All reverse checks,
// triangulation and reprojection tolerances remain unchanged.
const cv::TermCriteria kRecoveryCriteria(
    cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 20, .01);
const cv::Size kWindow(21, 21);
constexpr int kLevels = 3;
bool Inside(const cv::Point2f& p, const cv::Size& size) {
  return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= 10 && p.y >= 10 &&
         p.x < size.width - 10 && p.y < size.height - 10;
}
void ValidateImages(const cv::Mat& previous, const cv::Mat& current) {
  if (previous.empty() || current.empty() || previous.type() != CV_8UC1 ||
      current.type() != CV_8UC1 || previous.size() != current.size())
    throw std::invalid_argument("Temporal flow needs equal-size grayscale images");
}
std::vector<cv::Mat> BuildPyramid(const cv::Mat& image) {
  std::vector<cv::Mat> pyramid;
  cv::buildOpticalFlowPyramid(image, pyramid, kWindow, kLevels);
  return pyramid;
}

enum class SeedMode { kForward, kBidirectional, kLocal };

TemporalFlowResult FlowRange(const std::vector<cv::Mat>& previous,
                        const std::vector<cv::Mat>& current,
                        const cv::Size& image_size,
                        const std::vector<cv::Point2f>& before,
                        bool strict_reverse, double max_round_trip_pixels,
                        const std::vector<cv::Point2f>& predictions = {},
                        SeedMode mode = SeedMode::kForward,
                        const cv::TermCriteria& criteria = kCriteria) {
  TemporalFlowResult result;
  const bool fine_only = mode == SeedMode::kLocal;
  const bool bidirectional_seed = mode != SeedMode::kForward;
  const auto window = fine_only ? cv::Size(19, 19) : kWindow;
  const int levels = fine_only ? 1 : kLevels;
  result.valid.resize(before.size());
  std::vector<unsigned char> status, reverse_status;
  std::vector<float> errors;
  result.forward = predictions;
  cv::calcOpticalFlowPyrLK(previous, current, before, result.forward, status,
                           errors, window, levels, criteria,
                           predictions.empty() ? 0 : cv::OPTFLOW_USE_INITIAL_FLOW);
  std::vector<size_t> indices;
  std::vector<cv::Point2f> input, reverse;
  for (size_t i = 0; i < before.size(); ++i) {
    if (status[i] && Inside(result.forward[i], image_size)) {
      if (fine_only && (errors[i] > 13 ||
                        cv::norm(result.forward[i] - predictions[i]) > 8.))
        continue;
      indices.push_back(i);
      input.push_back(result.forward[i]);
      // Invert the predicted displacement. Retain the measured forward
      // residual so the return trip can still expose an inconsistent match.
      if (bidirectional_seed)
        reverse.push_back(before[i] + (result.forward[i] - predictions[i]));
    }
  }
  if (input.empty()) return result;
  cv::calcOpticalFlowPyrLK(current, previous, input, reverse, reverse_status,
                           errors, window, levels, criteria,
                           bidirectional_seed ? cv::OPTFLOW_USE_INITIAL_FLOW : 0);
  for (size_t j = 0; j < indices.size(); ++j) {
    const size_t i = indices[j];
    result.valid[i] =
        reverse_status[j] && (!fine_only || errors[j] <= 13) &&
        (!strict_reverse || Inside(reverse[j], image_size)) &&
        cv::norm(before[i] - reverse[j]) < max_round_trip_pixels;
  }
  return result;
}
// Split point-wise LK only. The choice between raw and gain-corrected
// images must still use the consensus over the entire set of tracks.
TemporalFlowResult Flow(const std::vector<cv::Mat>& previous,
                        const std::vector<cv::Mat>& current,
                        const cv::Size& image_size,
                        const std::vector<cv::Point2f>& before,
                        bool strict_reverse, double max_round_trip_pixels,
                        const std::vector<cv::Point2f>& predictions = {},
                        FeatureParallelExecutor* parallel = nullptr,
                        SeedMode mode = SeedMode::kForward,
                        const cv::TermCriteria& criteria = kCriteria) {
  if (!parallel || parallel->threads() <= 1 || before.size() < 80)
    return FlowRange(previous, current, image_size, before, strict_reverse,
                     max_round_trip_pixels, predictions, mode, criteria);
  TemporalFlowResult result;
  result.valid.resize(before.size());
  result.forward.resize(before.size());
  parallel->Run(before.size(), [&](size_t begin, size_t end) {
    std::vector<cv::Point2f> source(before.begin() + begin, before.begin() + end);
    std::vector<cv::Point2f> initial;
    if (!predictions.empty())
      initial.assign(predictions.begin() + begin, predictions.begin() + end);
    const auto flow = FlowRange(previous, current, image_size, source,
                                strict_reverse, max_round_trip_pixels, initial,
                                mode, criteria);
    std::copy(flow.forward.begin(), flow.forward.end(), result.forward.begin() + begin);
    std::copy(flow.valid.begin(), flow.valid.end(), result.valid.begin() + begin);
  });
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
void ValidatePoints(const std::vector<cv::Point2f>& before) {
  for (const auto& point : before)
    if (!std::isfinite(point.x) || !std::isfinite(point.y))
      throw std::invalid_argument("Temporal flow point must be finite");
}

TemporalFlowResult CompareBrightness(
    const cv::Mat& current, const std::vector<cv::Mat>& previous_pyramid,
    const std::vector<cv::Mat>& current_pyramid,
    std::vector<cv::Mat>& adjusted_pyramid,
    const std::vector<cv::Point2f>& before, bool strict_reverse,
    double gain, double round_trip, FeatureParallelExecutor* parallel = nullptr,
    const cv::TermCriteria& criteria = kCriteria) {
  auto raw = Flow(previous_pyramid, current_pyramid, current.size(), before,
                  strict_reverse, round_trip, {}, parallel, SeedMode::kForward, criteria);
  if (gain == 1.) return raw;
  cv::Mat adjusted;
  current.convertTo(adjusted, CV_8U, gain);
  adjusted_pyramid = BuildPyramid(adjusted);
  auto retry = Flow(previous_pyramid, adjusted_pyramid, current.size(), before,
                    strict_reverse, round_trip, {}, parallel, SeedMode::kForward, criteria);
  const auto count = [](const TemporalFlowResult& flow) {
    return std::count(flow.valid.begin(), flow.valid.end(), 1);
  };
  return count(retry) > count(raw) ? std::move(retry) : std::move(raw);
}

TemporalFlowResult TrackBrightness(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<cv::Point2f>& before, bool strict_reverse,
    const std::vector<cv::Point2f>& predictions, double round_trip,
    TemporalPyramids* pyramids, FeatureParallelExecutor* parallel,
    const cv::TermCriteria& criteria) {
  ValidateImages(previous, current);
  ValidatePoints(before);
  if (!predictions.empty() && predictions.size() != before.size())
    throw std::invalid_argument("Optical flow predictions must match source points");
  if (before.empty()) return {};
  const double gain = EstimateBrightnessGain(previous, current);
  TemporalPyramids local;
  auto& pair = pyramids ? *pyramids : local;
  pair.Prepare(previous, current);
  const auto& previous_pyramid = pair.previous;
  const auto& current_pyramid = pair.current;
  std::vector<cv::Mat> adjusted_pyramid;
  auto tracked = CompareBrightness(current, previous_pyramid, current_pyramid,
                                  adjusted_pyramid, before, strict_reverse,
                                  gain, round_trip, parallel, criteria);
  if (predictions.empty()) return tracked;
  std::vector<cv::Point2f> missing, initial;
  std::vector<size_t> indices;
  for (size_t i = 0; i < before.size() && missing.size() < 64; ++i)
    if (!tracked.valid[i] && Inside(predictions[i], current.size())) {
      indices.push_back(i);
      missing.push_back(before[i]);
      initial.push_back(predictions[i]);
    }
  if (missing.empty()) return tracked;
  const auto& seeded_pyramid = adjusted_pyramid.empty()
                                   ? current_pyramid : adjusted_pyramid;
  const auto seeded = Flow(previous_pyramid, seeded_pyramid, current.size(),
                           missing, strict_reverse, round_trip, initial);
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
}  // namespace
void TemporalPyramids::Prepare(const cv::Mat& from, const cv::Mat& to) {
  ValidateImages(from, to);
  const bool same_source = !previous.empty() && source_.data == from.data &&
                           source_.size() == from.size() && source_.step == from.step;
  if (Matches(to) && same_source) return;
  if (Matches(from)) {
    previous = std::move(current);
  } else if (!same_source) {
    previous.clear();
    cv::buildOpticalFlowPyramid(from, previous, kWindow, kLevels);
  }
  // Never reuse writable backing storage handed to a stereo matcher.
  current.clear();
  cv::buildOpticalFlowPyramid(to, current, StereoLkPyramids::kWindow,
                              StereoLkPyramids::kMaxLevel);
  source_ = from;
  retained_ = to;
}

TemporalFlowResult CandidateFlow(const std::vector<cv::Mat>& previous,
                                 const std::vector<cv::Mat>& current,
                                 const std::vector<cv::Point2f>& before) {
  ValidateImages(previous.at(0), current.at(0));
  ValidatePoints(before);
  if (before.empty()) return {};
  return Flow(previous, current, current.front().size(), before, false, .7);
}
TemporalFlowResult ExposureTemporalFlow(const cv::Mat& previous,
                                        const cv::Mat& current,
                                        const std::vector<cv::Point2f>& before,
                                        bool strict_reverse,
                                        double previous_over_current_gain,
                                        double max_round_trip_pixels) {
  ValidateImages(previous, current);
  ValidatePoints(before);
  if (!std::isfinite(previous_over_current_gain) ||
      previous_over_current_gain <= 0)
    throw std::invalid_argument("Exposure ratio must be finite and positive");
  if (before.empty()) return {};
  std::vector<cv::Mat> adjusted_pyramid;
  return CompareBrightness(current, BuildPyramid(previous), BuildPyramid(current),
                           adjusted_pyramid, before, strict_reverse,
                           previous_over_current_gain, max_round_trip_pixels);
}

TemporalFlowResult MotionSeededFlow(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<cv::Point2f>& before,
    const std::vector<cv::Point2f>& predictions, double round_trip,
    TemporalPyramids* pyramids, FeatureParallelExecutor* parallel,
    FlowPass pass) {
  const auto& criteria =
      pass == FlowPass::kRecovery ? kRecoveryCriteria : kCriteria;
  if (predictions.size() != before.size())
    throw std::invalid_argument("Motion seeds must match source points");
  size_t large = 0;
  for (size_t i = 0; i < before.size(); ++i)
    if (Inside(predictions[i], current.size()) &&
        cv::norm(predictions[i] - before[i]) > 15.) ++large;
  if (large < 8 || large * 3 < before.size())
    return TrackBrightness(previous, current, before, false, predictions,
                             round_trip, pyramids, parallel, criteria);
  ValidateImages(previous, current);
  ValidatePoints(before);
  TemporalPyramids local;
  auto& pair = pyramids ? *pyramids : local;
  pair.Prepare(previous, current);
  auto initial = predictions;
  for (size_t i = 0; i < initial.size(); ++i)
    if (!Inside(initial[i], current.size())) initial[i] = before[i];
  auto result = Flow(pair.previous, pair.current, current.size(), before,
                     false, round_trip, initial, parallel, SeedMode::kBidirectional,
                     criteria);
  // A bad translation prior or abrupt exposure change may defeat the
  // seeded search. Keep the original photometric recovery available.
  const auto count = [](const TemporalFlowResult& flow) {
    return std::count(flow.valid.begin(), flow.valid.end(), 1);
  };
  if (count(result) < 15) {
    auto retry = TrackBrightness(previous, current, before, false, predictions,
                                  round_trip, &pair, parallel, criteria);
    if (count(retry) > count(result)) return retry;
  }
  return result;
}

void RetryProjectedFlow(const TemporalPyramids& pair,
                        const std::vector<cv::Point2f>& before,
                        const std::vector<cv::Point2f>& predictions,
                        const cv::Mat& allowed_mask, TemporalFlowResult& flow) {
  if (before.size() != predictions.size() || before.size() != flow.forward.size() ||
      before.size() != flow.valid.size())
    throw std::invalid_argument("Projected flow needs corresponding measurements and seeds");
  if (pair.previous.empty() || pair.current.empty() ||
      std::count(flow.valid.begin(), flow.valid.end(), 1) >= 65)
    return;
  // A coarse patch can span both the moving gripper and a static
  // tabletop. Limit the footprint to two pyramid levels and reuse the
  // existing projection as a search centre, never as a measurement.
  const auto size = pair.current.front().size();
  const auto inside = [&](cv::Point2f p) {
    return p.x >= 14 && p.x < size.width - 14 && p.y >= 14 && p.y < size.height - 14;
  };
  const auto allowed = [&](cv::Point2f p) {
    return allowed_mask.empty() ||
           (allowed_mask.size() == size &&
            allowed_mask.at<uchar>(cvRound(p.y), cvRound(p.x)));
  };
  std::vector<cv::Point2f> missed, initial;
  std::vector<size_t> indices;
  for (size_t i = 0; i < before.size() && missed.size() < 80; ++i) {
    if (flow.valid[i] || !inside(before[i]) || !inside(predictions[i]) ||
        !allowed(predictions[i]))
      continue;
    indices.push_back(i);
    missed.push_back(before[i]);
    initial.push_back(predictions[i]);
  }
  if (missed.empty()) return;
  const auto retry = FlowRange(pair.previous, pair.current, size, missed,
                               true, .5, initial, SeedMode::kLocal);
  for (size_t j = 0; j < indices.size(); ++j) {
    if (!retry.valid[j] || !allowed(retry.forward[j])) continue;
    flow.forward[indices[j]] = retry.forward[j];
    flow.valid[indices[j]] = 1;
  }
}

TemporalFlowResult ImageTemporalFlow(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<cv::Point2f>& before, bool strict_reverse,
    const std::vector<cv::Point2f>& predictions, double round_trip,
    TemporalPyramids* pyramids, FeatureParallelExecutor* parallel) {
  return TrackBrightness(previous, current, before, strict_reverse, predictions,
                         round_trip, pyramids, parallel, kCriteria);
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
