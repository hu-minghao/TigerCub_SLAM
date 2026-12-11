#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/exposure_temporal_flow.h"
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
const cv::TermCriteria kCriteria(cv::TermCriteria::COUNT |
                                     cv::TermCriteria::EPS,
                                 40, .001);
}  // namespace
const cv::Size StereoLkPyramids::kWindow(21, 21);

void StereoLkPyramids::BuildIfNeeded() {
  if (built_) return;
  cv::buildOpticalFlowPyramid(images_.left, left_, kWindow, kMaxLevel);
  cv::buildOpticalFlowPyramid(images_.right, right_, kWindow, kMaxLevel);
  built_ = true;
}

std::vector<Observation> StereoFrontend::Track(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<Observation>& features, double exposure_gain) const {
  if (raw_context_)
    return RawStereoFrontend(raw_context_, photometric_stereo_, parallel_)
        .Track(previous, current, features, exposure_gain);
  if (features.empty()) return {};
  std::vector<cv::Point2f> before, after, reverse;
  for (const auto& feature : features) before.push_back(feature.pixel);
  std::vector<unsigned char> forward_status, reverse_status;
  std::vector<float> errors;
  cv::calcOpticalFlowPyrLK(previous, current, before, after, forward_status,
                           errors, {21, 21}, 3, kCriteria);
  cv::calcOpticalFlowPyrLK(current, previous, after, reverse, reverse_status,
                           errors, {21, 21}, 3, kCriteria);
  std::vector<Observation> result;
  for (size_t i = 0; i < features.size(); ++i)
    if (forward_status[i] && reverse_status[i] && Inside(after[i], current) &&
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
  std::vector<cv::Point2f> left(count), right(count), reverse(count);
  for (size_t i = 0; i < count; ++i) {
    left[i] = features[i].pixel;
    right[i] = {
        features[i].right >= 0 ? features[i].right : features[i].pixel.x - 8,
        features[i].pixel.y};
  }
  std::vector<unsigned char> forward_status(count), reverse_status(count);
  std::vector<float> errors(count), backward_errors(count);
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
    std::vector<cv::Point2f> local_reverse(local_right.size());
    std::vector<unsigned char> local_forward(local_right.size()),
        local_backward(local_right.size());
    std::vector<float> local_errors(local_right.size()),
        local_backward_errors(local_right.size());
    cv::calcOpticalFlowPyrLK(
        left_pyramid, right_pyramid, local_left, local_right, local_forward,
        local_errors, StereoLkPyramids::kWindow, StereoLkPyramids::kMaxLevel,
        kCriteria, cv::OPTFLOW_USE_INITIAL_FLOW);
    cv::calcOpticalFlowPyrLK(right_pyramid, left_pyramid, local_right,
                             local_reverse, local_backward,
                             local_backward_errors, StereoLkPyramids::kWindow,
                             StereoLkPyramids::kMaxLevel, kCriteria);
    for (size_t i = 0; i < local_right.size(); ++i) {
      const size_t index = begin + i;
      right[index] = local_right[i];
      reverse[index] = local_reverse[i];
      forward_status[index] = local_forward[i];
      reverse_status[index] = local_backward[i];
      errors[index] = local_errors[i];
      backward_errors[index] = local_backward_errors[i];
    }
  };
  if (parallel_ && count > 1)
    parallel_->Run(count, match);
  else
    match(0, count);
  for (size_t i = 0; i < features.size(); ++i) {
    const double disparity = left[i].x - right[i].x;
    const bool good = forward_status[i] && reverse_status[i] &&
                      Inside(right[i], images.right) && errors[i] < 20 &&
                      cv::norm(left[i] - reverse[i]) < .5 &&
                      std::abs(left[i].y - right[i].y) < .8 && disparity > .8 &&
                      disparity < 180;
    if (good && refine && photometric_stereo_)
      StereoPhotometricRefiner().Refine(images, left[i], right[i]);
    features[i].right = good ? right[i].x : -1.f;
    features[i].right_y = good ? right[i].y : -1.f;
  }
}


void StereoFrontend::TrackMonoCandidates(
    const StereoImages& previous, const StereoImages& current,
    const std::vector<Observation>& mapped) {
  if (mono_candidates_.empty()) return;
  std::vector<cv::Point2f> before;
  before.reserve(mono_candidates_.size());
  for (const auto& c : mono_candidates_) before.push_back(c.pixel);
  const double gain = raw_context_ && previous.left_exposure_seconds > 0 &&
                              current.left_exposure_seconds > 0
                          ? previous.left_exposure_seconds / current.left_exposure_seconds
                          : 1.;
  const auto flow = ExposureTemporalFlow(previous.left, current.left, before,
                                         false, gain, .7);
  std::vector<MonoCandidate> kept;
  kept.reserve(mono_candidates_.size());
  for (size_t i = 0; i < mono_candidates_.size(); ++i) {
    if (!flow.valid[i]) continue;
    const cv::Point2f p = flow.forward[i];
    bool duplicate = false;
    for (const auto& observation : mapped)
      if (std::abs(observation.pixel.x - p.x) < 3 &&
          std::abs(observation.pixel.y - p.y) < 3) {
        duplicate = true;
        break;
      }
    if (duplicate) continue;
    MonoCandidate c = mono_candidates_[i];
    c.pixel = p;
    kept.push_back(c);
  }
  mono_candidates_ = std::move(kept);
}

void StereoFrontend::RefillMonoCandidates(
    const cv::Mat& image, const std::vector<Observation>& mapped, int target) {
  const size_t limit = static_cast<size_t>(std::max(target, 400));
  if (mono_candidates_.size() >= limit) return;
  cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(255));
  for (const auto& observation : mapped)
    cv::circle(mask, observation.pixel, 8, cv::Scalar(0), -1);
  for (const auto& candidate : mono_candidates_)
    cv::circle(mask, candidate.pixel, 8, cv::Scalar(0), -1);
  std::vector<cv::Point2f> corners;
  const int needed = static_cast<int>(limit - mono_candidates_.size());
  cv::goodFeaturesToTrack(image, corners, needed, .01, 8, mask);
  if (corners.size() < static_cast<size_t>(std::min(needed / 2, 100)))
    cv::goodFeaturesToTrack(image, corners, needed, .0025, 8, mask);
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
        .PrepareSeeds(stereo_flow, frame, target);
  const int needed = target - static_cast<int>(frame.observations.size());
  if (needed <= 0) return {};
  const auto& images = stereo_flow.images();
  cv::Mat mask(images.left.size(), CV_8U, cv::Scalar(0));
  mask(cv::Rect(15, 15, mask.cols - 30, mask.rows - 30)).setTo(255);
  for (const auto& feature : frame.observations)
    cv::circle(mask, feature.pixel, 9, cv::Scalar(0), -1);
  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(images.left, corners, needed, .008, 10, mask, 5);
  if (corners.empty()) return {};
  cv::cornerSubPix(images.left, corners, {4, 4}, {-1, -1}, kCriteria);
  std::vector<Observation> added;
  for (const auto& corner : corners) added.push_back({-1, corner, -1});
  MatchStereo(stereo_flow, added);
  std::vector<StereoSeed> seeds;
  for (const auto& feature : added) {
    if (feature.right < 0) continue;
    const double depth =
        camera_.fx * camera_.baseline / (feature.pixel.x - feature.right);
    if (depth < .3 || depth > 65) continue;
    const Vector3 local((feature.pixel.x - camera_.cx) * depth / camera_.fx,
                        (feature.pixel.y - camera_.cy) * depth / camera_.fy,
                        depth);
    seeds.push_back({feature, local});
  }
  return seeds;
}

}  // namespace keyframe
