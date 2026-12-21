#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/exposure_temporal_flow.h"
#include "tiger_vslam/landmark_range.h"
#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/raw_stereo_frontend.h"
#include "tiger_vslam/stereo_photometric.h"

namespace keyframe {
namespace {
bool Inside(const cv::Point2f& pixel, const cv::Mat& image, int margin = 10) {
  return std::isfinite(pixel.x) && std::isfinite(pixel.y) &&
         pixel.x >= margin && pixel.y >= margin &&
         pixel.x < image.cols - margin && pixel.y < image.rows - margin;
}
bool MaskAllows(const cv::Mat& mask, const cv::Point2f& pixel) {
  if (mask.empty()) return true;
  if (!std::isfinite(pixel.x) || !std::isfinite(pixel.y)) return false;
  const int x = cvRound(pixel.x), y = cvRound(pixel.y);
  return x >= 0 && y >= 0 && x < mask.cols && y < mask.rows &&
         mask.at<unsigned char>(y, x) != 0;
}
const cv::TermCriteria kCriteria(cv::TermCriteria::COUNT |
                                     cv::TermCriteria::EPS,
                                 40, .001);
}  // namespace
const cv::Size StereoLkPyramids::kWindow(21, 21);

void StereoLkPyramids::BuildLeftIfNeeded() {
  if (left_.empty())
    cv::buildOpticalFlowPyramid(images_.left, left_, kWindow, kMaxLevel);
}

void StereoLkPyramids::BuildIfNeeded() {
  BuildLeftIfNeeded();
  if (right_.empty())
    cv::buildOpticalFlowPyramid(images_.right, right_, kWindow, kMaxLevel);
}

std::vector<Observation> StereoFrontend::Track(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<Observation>& features, double exposure_gain,
    const std::vector<cv::Point2f>& predictions,
    const cv::Mat& allowed_mask) const {
  if (raw_context_)
    return RawStereoFrontend(raw_context_, photometric_stereo_, parallel_)
        .Track(previous, current, features, exposure_gain, predictions,
               allowed_mask);
  if (features.empty()) return {};
  std::vector<cv::Point2f> before, after, reverse;
  for (const auto& feature : features) before.push_back(feature.pixel);
  std::vector<unsigned char> forward_status, reverse_status;
  std::vector<float> errors;
  std::vector<cv::Mat> previous_pyramid, current_pyramid;
  cv::buildOpticalFlowPyramid(previous, previous_pyramid, StereoLkPyramids::kWindow,
                               StereoLkPyramids::kMaxLevel);
  cv::buildOpticalFlowPyramid(current, current_pyramid, StereoLkPyramids::kWindow,
                               StereoLkPyramids::kMaxLevel);
  cv::calcOpticalFlowPyrLK(previous_pyramid, current_pyramid, before, after, forward_status,
                           errors, {21, 21}, 3, kCriteria);
  cv::calcOpticalFlowPyrLK(current_pyramid, previous_pyramid, after, reverse, reverse_status,
                           errors, {21, 21}, 3, kCriteria);
  std::vector<Observation> result;
  for (size_t i = 0; i < features.size(); ++i)
    if (forward_status[i] && reverse_status[i] && Inside(after[i], current) &&
        MaskAllows(allowed_mask, after[i]) &&
        cv::norm(before[i] - reverse[i]) < .6) {
      auto feature = features[i];
      const float disparity =
          feature.right >= 0 ? feature.pixel.x - feature.right : 8.f;
      feature.pixel = after[i];
      feature.right_y = -1;
      feature.right = camera_.baseline > 0 ? after[i].x - disparity : -1.f;
      result.push_back(feature);
    }
  return result;
}
void StereoFrontend::MatchStereo(const StereoImages& images,
                                 std::vector<Observation>& features,
                                 bool refine) const {
  StereoLkPyramids stereo_flow(images);
  MatchStereo(stereo_flow, features, refine);
}

void StereoFrontend::MatchStereo(StereoLkPyramids& stereo_flow,
                                 std::vector<Observation>& features,
                                 bool refine) const {
  if (raw_context_) {
    RawStereoFrontend(raw_context_, photometric_stereo_, parallel_)
        .MatchStereo(stereo_flow, features, refine);
    return;
  }
  if (features.empty()) return;
  const auto& images = stereo_flow.images();
  const size_t count = features.size();
  std::vector<cv::Point2f> left(count), right(count);
  for (size_t i = 0; i < count; ++i) {
    left[i] = features[i].pixel;
    right[i] = {
        features[i].right >= 0 ? features[i].right : features[i].pixel.x - 8,
        features[i].pixel.y};
  }
  std::vector<unsigned char> accepted(count);
  stereo_flow.BuildIfNeeded();
  const auto& left_pyramid = stereo_flow.left_;
  const auto& right_pyramid = stereo_flow.right_;
  auto match = [&](size_t begin, size_t end) {
    std::vector<cv::Point2f> local_left, local_right;
    local_left.reserve(end - begin);
    local_right.reserve(end - begin);
    for (size_t i = begin; i < end; ++i) {
      local_left.push_back(left[i]);
      local_right.push_back(right[i]);
    }
    std::vector<unsigned char> local_forward(local_right.size()),
        local_backward;
    std::vector<float> local_errors(local_right.size()), local_backward_errors;
    cv::calcOpticalFlowPyrLK(
        left_pyramid, right_pyramid, local_left, local_right, local_forward,
        local_errors, StereoLkPyramids::kWindow, StereoLkPyramids::kMaxLevel,
        kCriteria, cv::OPTFLOW_USE_INITIAL_FLOW);
    std::vector<size_t> forward_indices;
    std::vector<cv::Point2f> reverse_input, local_reverse;
    for (size_t i = 0; i < local_right.size(); ++i) {
      const auto& found = local_right[i];
      const double disparity = local_left[i].x - found.x;
      if (local_forward[i] && Inside(found, images.right) &&
          MaskAllows(images.left_mask, local_left[i]) &&
          MaskAllows(images.right_mask, found) && local_errors[i] < 20 &&
          std::abs(local_left[i].y - found.y) < .8 && disparity > .8 &&
          disparity < 180) {
        forward_indices.push_back(i);
        reverse_input.push_back(found);
      }
    }
    if (reverse_input.empty()) return;
    cv::calcOpticalFlowPyrLK(right_pyramid, left_pyramid, reverse_input,
                             local_reverse, local_backward,
                             local_backward_errors, StereoLkPyramids::kWindow,
                             StereoLkPyramids::kMaxLevel, kCriteria);
    for (size_t j = 0; j < forward_indices.size(); ++j) {
      const size_t i = forward_indices[j];
      const size_t index = begin + i;
      right[index] = local_right[i];
      accepted[index] = local_backward[j] &&
                        cv::norm(local_left[i] - local_reverse[j]) < .5;
    }
  };
  if (parallel_ && count > 1)
    parallel_->Run(count, match);
  else
    match(0, count);
  for (size_t i = 0; i < features.size(); ++i) {
    const bool good = accepted[i];
    if (good && refine && photometric_stereo_)
      StereoPhotometricRefiner().Refine(images, left[i], right[i]);
    features[i].right = good ? right[i].x : -1.f;
    features[i].right_y = good ? right[i].y : -1.f;
  }
}


void StereoFrontend::TrackMonoCandidates(
    const StereoImages& previous, const StereoImages& current,
    const std::vector<Observation>& mapped, OrbAppearanceChecks* appearance,
    std::vector<cv::Point2f>* drifted, int max_hamming) {
  if (mono_candidates_.empty()) return;
  std::vector<cv::Point2f> before;
  before.reserve(mono_candidates_.size());
  for (const auto& c : mono_candidates_) before.push_back(c.pixel);
  const auto flow = raw_context_
      ? ImageTemporalFlow(previous.left, current.left, before, false, {}, .7)
      : ExposureTemporalFlow(previous.left, current.left, before, false, 1., .7);
  std::vector<MonoCandidate> kept;
  std::vector<TemporalAppearanceObservation> matches;
  kept.reserve(mono_candidates_.size());
  if (appearance) matches.reserve(mono_candidates_.size());
  for (size_t i = 0; i < mono_candidates_.size(); ++i) {
    if (!flow.valid[i]) continue;
    const cv::Point2f p = flow.forward[i];
    if (!MaskAllows(current.left_mask, p)) continue;
    bool duplicate = false;
    for (const auto& observation : mapped)
      if (std::abs(observation.pixel.x - p.x) < 3 &&
          std::abs(observation.pixel.y - p.y) < 3) {
        duplicate = true;
        break;
      }
    if (duplicate) continue;
    MonoCandidate c = mono_candidates_[i];
    if (appearance) matches.push_back({c.track, c.pixel, p});
    c.pixel = p;
    kept.push_back(c);
  }
  if (appearance) {
    const auto checks = mono_candidate_appearance_.Check(previous.left, current.left,
                                                         matches, *appearance, max_hamming);
    size_t index = 0;
    kept.erase(std::remove_if(kept.begin(), kept.end(), [&](const auto& candidate) {
                 const bool reject = checks[index++] == OrbAppearance::kAbruptChange;
                 if (reject) {
                   ++appearance->rejected;
                   mono_candidate_appearance_.Forget(candidate.track);
                   if (drifted) drifted->push_back(candidate.pixel);
                 }
                 return reject;
               }),
               kept.end());
  }
  mono_candidates_ = std::move(kept);
}

size_t StereoFrontend::RedetectDriftedCorners(
    const cv::Mat& image, const std::vector<Observation>& mapped,
    const std::vector<cv::Point2f>& drifted, size_t candidate_limit,
    const cv::Mat& allowed_mask) {
  if (drifted.empty() || mono_candidates_.size() >= candidate_limit ||
      image.cols <= 32 || image.rows <= 32)
    return 0;
  cv::Mat mask = cv::Mat::zeros(image.size(), CV_8UC1);
  auto interior = mask(cv::Rect(16, 16, image.cols - 32, image.rows - 32));
  for (const auto& pixel : drifted)
    cv::circle(interior, pixel - cv::Point2f(16, 16), 24, 255, cv::FILLED);
  for (const auto& observation : mapped)
    cv::circle(mask, observation.pixel, 9, 0, cv::FILLED);
  for (const auto& candidate : mono_candidates_)
    cv::circle(mask, candidate.pixel, 9, 0, cv::FILLED);
  if (!allowed_mask.empty() && allowed_mask.size() == image.size())
    cv::bitwise_and(mask, allowed_mask, mask);
  const auto count = std::min({drifted.size(), candidate_limit - mono_candidates_.size(),
                               size_t{64}});
  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(image, corners, static_cast<int>(count), .01, 9, mask);
  for (const auto& corner : corners)
    mono_candidates_.push_back({next_mono_candidate_++, corner});
  return corners.size();
}

void StereoFrontend::RefillMonoCandidates(
    const cv::Mat& image, const std::vector<Observation>& mapped, int target,
    const cv::Mat& allowed_mask) {
  RefillTemporalCandidates(image, mapped, std::max(target, 400),
                           allowed_mask);
}

void StereoFrontend::RefillTemporalCandidates(
    const cv::Mat& image, const std::vector<Observation>& mapped, int capacity,
    const cv::Mat& allowed_mask) {
  if (capacity <= 0 || image.rows <= 32 || image.cols <= 32) return;
  const auto limit = static_cast<size_t>(capacity);
  if (mono_candidates_.size() >= limit) return;
  cv::Mat mask;
  if (!allowed_mask.empty() && allowed_mask.size() == image.size())
    allowed_mask.copyTo(mask);
  else
    mask = cv::Mat(image.size(), CV_8UC1, cv::Scalar(255));
  for (const auto& observation : mapped)
    cv::circle(mask, observation.pixel, 8, cv::Scalar(0), -1);
  for (const auto& candidate : mono_candidates_)
    cv::circle(mask, candidate.pixel, 8, cv::Scalar(0), -1);
  std::vector<cv::Point2f> corners;
  const int needed = static_cast<int>(limit - mono_candidates_.size());
  cv::goodFeaturesToTrack(image, corners, needed, .01, 8, mask);
  if (corners.size() < static_cast<size_t>(std::min(needed / 2, 100)))
    cv::goodFeaturesToTrack(image, corners, needed, .0025, 8, mask);
  if (mapped.size() < kWeakTrackingObservations) {
    StereoFrame reserved;
    reserved.observations = mapped;
    for (const auto& candidate : mono_candidates_)
      reserved.observations.push_back({-1, candidate.pixel});
    const auto original = corners.size();
    const auto extra_limit = std::min(needed, 64);
    AppendContrastCorners(
        image, reserved, extra_limit, corners,
        allowed_mask.empty() ? nullptr : &allowed_mask);
    const auto excess = static_cast<int>(corners.size()) - needed;
    if (excess > 0)
      corners.erase(corners.begin() + original - excess,
                    corners.begin() + original);
  }
  for (const auto& corner : corners)
    mono_candidates_.push_back(MonoCandidate{next_mono_candidate_++, corner});
}
std::vector<StereoSeed> StereoFrontend::PrepareSeeds(const StereoImages& images,
                                                     const StereoFrame& frame,
                                                     int target) const {
  StereoLkPyramids stereo_flow(images);
  return PrepareSeeds(stereo_flow, frame, target);
}

std::vector<StereoSeed> StereoFrontend::PrepareSeeds(
    StereoLkPyramids& stereo_flow, const StereoFrame& frame, int target) const {
  if (raw_context_)
    return RawStereoFrontend(raw_context_, photometric_stereo_, parallel_)
        .PrepareSeeds(stereo_flow, frame, target, mono_candidates_);
  const int needed = target - static_cast<int>(frame.observations.size());
  if (needed <= 0) return {};
  const auto& images = stereo_flow.images();
  const cv::Mat* allowed =
      images.left_mask.empty() ? nullptr : &images.left_mask;
  auto corners =
      DetectStereoSeedCorners(images.left, frame, needed, mono_candidates_,
                              allowed);
  if (frame.id > 0 && frame.observations.size() < kWeakTrackingObservations)
    AppendContrastCorners(images.left, frame, 2 * needed, corners, allowed);
  if (corners.empty()) return {};
  cv::cornerSubPix(images.left, corners, {4, 4}, {-1, -1}, kCriteria);
  std::vector<Observation> added;
  for (const auto& corner : corners) added.push_back({-1, corner, -1});
  MatchStereo(stereo_flow, added);
  std::vector<StereoSeed> seeds;
  for (const auto& feature : added) {
    if (static_cast<int>(seeds.size()) == needed) break;
    if (feature.right < 0) continue;
    const double depth =
        camera_.fx * camera_.baseline / (feature.pixel.x - feature.right);
    if (depth < kMinLandmarkRange || depth > kMaxLandmarkRange) continue;
    const Vector3 local((feature.pixel.x - camera_.cx) * depth / camera_.fx,
                        (feature.pixel.y - camera_.cy) * depth / camera_.fy,
                        depth);
    seeds.push_back({feature, local});
  }
  return seeds;
}

std::vector<cv::Point2f> DetectStereoSeedCorners(
    const cv::Mat& image, const StereoFrame& frame, int needed,
    const std::vector<MonoCandidate>& priority,
    const cv::Mat* allowed_mask) {
  if (needed <= 0 || image.cols <= 30 || image.rows <= 30) return {};
  cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(0));
  mask(cv::Rect(15, 15, mask.cols - 30, mask.rows - 30)).setTo(255);
  if (allowed_mask && !allowed_mask->empty() &&
      allowed_mask->size() == image.size())
    cv::bitwise_and(mask, *allowed_mask, mask);
  for (const auto& feature : frame.observations)
    cv::circle(mask, feature.pixel, 9, 0, cv::FILLED);
  std::vector<cv::Point2f> corners;
  for (const auto& candidate : priority) {
    if (static_cast<int>(corners.size()) >= needed) break;
    if (!Inside(candidate.pixel, image, 16) ||
        !mask.at<unsigned char>(cvRound(candidate.pixel.y), cvRound(candidate.pixel.x)))
      continue;
    corners.push_back(candidate.pixel);
    cv::circle(mask, candidate.pixel, 9, 0, cv::FILLED);
  }
  // Try the usual supply as well, in case a replacement has no valid depth.
  std::vector<cv::Point2f> fresh;
  cv::goodFeaturesToTrack(image, fresh, needed, .008, 10, mask, 5);
  corners.insert(corners.end(), fresh.begin(), fresh.end());
  return corners;
}

void AppendContrastCorners(const cv::Mat& image, const StereoFrame& reserved,
                           int limit, std::vector<cv::Point2f>& corners,
                           const cv::Mat* allowed_mask) {
  cv::Mat enhanced;
  cv::createCLAHE(3., {8, 8})->apply(image, enhanced);
  StereoFrame occupied;
  occupied.observations = reserved.observations;
  for (const auto& corner : corners)
    occupied.observations.push_back({-1, corner});
  const auto extra = DetectStereoSeedCorners(enhanced, occupied, limit, {},
                                             allowed_mask);
  corners.insert(corners.end(), extra.begin(), extra.end());
}

}  // namespace keyframe
