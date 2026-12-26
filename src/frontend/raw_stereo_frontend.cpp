#include "tiger_vslam/raw_stereo_frontend.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>

#include "tiger_vslam/exposure_temporal_flow.h"
#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/stereo_photometric.h"
#include "vi_motion_support.h"
#include "vi_stereo_tracks.h"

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

size_t VerifyStereoMotion(const StereoCameraRig& rig,
                          const CameraPose& previous_from_current,
                          const cv::Mat& previous, const cv::Mat& current,
                          const cv::Mat& previous_mask, size_t tracked,
                          std::vector<StereoSeed>& seeds) {
  // Left/right agreement only proves depth at one exposure. Follow the
  // measured left patch back to the previous image, seeded at the location
  // predicted from the new depth, host pose and current IMU increment.
  if (previous.empty() || previous.size() != current.size() || seeds.empty()) return 0;
  std::vector<cv::Point2f> from, predicted;
  std::vector<size_t> indices;
  for (size_t i = 0; i < seeds.size(); ++i) {
    Eigen::Vector2d p;
    if (!rig.ProjectLeft(previous_from_current.Transform(seeds[i].position), p))
      continue;
    const cv::Point2f q(p.x(), p.y());
    if (!Inside(q, previous) || !MaskAllows(previous_mask, q)) continue;
    indices.push_back(i);
    from.push_back(seeds[i].measurement.pixel);
    predicted.push_back(q);
  }
  if (indices.size() < 6) return 0;
  auto measured = predicted;
  std::vector<uchar> status;
  std::vector<float> error;
  cv::calcOpticalFlowPyrLK(current, previous, from, measured, status, error,
                           {11, 11}, 0, kCriteria, cv::OPTFLOW_USE_INITIAL_FLOW);
  std::vector<bool> reject(seeds.size());
  size_t bad = 0;
  for (size_t i = 0; i < indices.size(); ++i) {
    if (status[i] && Inside(measured[i], previous) &&
        MaskAllows(previous_mask, measured[i]) && error[i] <= 20.f &&
        cv::norm(measured[i] - predicted[i]) <= 2.5) continue;
    reject[indices[i]] = true;
    ++bad;
  }
  if (bad < 6 || tracked + seeds.size() - bad < 24) return 0;
  size_t n = 0;
  for (size_t i = 0; i < seeds.size(); ++i) {
    if (reject[i]) continue;
    if (n != i) seeds[n] = std::move(seeds[i]);
    ++n;
  }
  seeds.resize(n);
  return bad;
}

std::vector<Observation> RawStereoFrontend::Track(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<Observation>& features,
    double previous_over_current_gain,
    const std::vector<cv::Point2f>& predictions, TemporalPyramids* pyramids,
    const cv::Mat& allowed_mask) const {
  if (features.empty()) return {};
  std::vector<cv::Point2f> before, after, reverse;
  for (const auto& feature : features) before.push_back(feature.pixel);
  TemporalFlowResult flow;
  if (previous_over_current_gain != 1.) {
    flow = ExposureTemporalFlow(previous, current, before, false,
                                previous_over_current_gain);
  } else if (context_->rollingShutter() && !predictions.empty()) {
    TemporalPyramids local;
    auto& pair = pyramids ? *pyramids : local;
    flow = MotionSeededFlow(previous, current, before, predictions, .6,
                            &pair, parallel_);
    RetryProjectedFlow(pair, before, predictions, allowed_mask, flow);
  } else {
    flow = ImageTemporalFlow(previous, current, before, false, predictions,
                             .6, pyramids, parallel_);
  }
  after = std::move(flow.forward);
  std::vector<Observation> result;
  for (size_t i = 0; i < features.size(); ++i)
    if (flow.valid[i] && MaskAllows(allowed_mask, after[i])) {
      auto feature = features[i];
      const auto delta = after[i] - feature.pixel;
      feature.pixel = after[i];
      if (feature.right >= 0) feature.right += delta.x;
      if (feature.right_y >= 0) feature.right_y += delta.y;
      result.push_back(feature);
    }
  return result;
}
void RawStereoFrontend::MatchStereo(const StereoImages& images,
                                    std::vector<Observation>& features,
                                    bool refine) const {
  StereoLkPyramids stereo_flow(images);
  MatchStereo(stereo_flow, features, refine);
}

void RawStereoFrontend::MatchStereo(StereoLkPyramids& stereo_flow,
                                    std::vector<Observation>& features,
                                    bool refine) const {
  MatchStereoAndTriangulate(stereo_flow, features, refine, nullptr);
}

void RawStereoFrontend::MatchStereoAndTriangulate(
    StereoLkPyramids& stereo_flow, std::vector<Observation>& features,
    bool refine, std::vector<Vector3>* points) const {
  if (features.empty()) return;
  const auto& images = stereo_flow.images();
  const size_t count = features.size();
  std::vector<cv::Point2f> left(count), right(count);
  std::vector<unsigned char> valid(count, 0);
  for (size_t i = 0; i < count; ++i) {
    left[i] = features[i].pixel;
    Eigen::Vector3d bearing;
    Eigen::Vector2d seed;
    if (!Inside(left[i], images.left) ||
        !MaskAllows(images.left_mask, left[i]))
      continue;
    if (std::isfinite(features[i].right) && features[i].right >= 0 &&
        std::isfinite(features[i].right_y) && features[i].right_y >= 0) {
      right[i] = {features[i].right, features[i].right_y};
    } else if (context_->rig().UnprojectLeft({left[i].x, left[i].y}, bearing) &&
               context_->rig().ProjectRight(bearing * 5.0, seed)) {
      right[i] = {static_cast<float>(seed.x()), static_cast<float>(seed.y())};
    } else {
      continue;
    }
    if (std::isfinite(right[i].x) && std::isfinite(right[i].y)) valid[i] = 1;
  }
  if (std::any_of(valid.begin(), valid.end(), [](auto value) { return value; }))
    stereo_flow.BuildIfNeeded();
  const auto& left_pyramid = stereo_flow.left_;
  const auto& right_pyramid = stereo_flow.right_;
  auto match = [&](size_t begin, size_t end) {
    std::vector<cv::Point2f> local_left, local_right;
    std::vector<size_t> indices;
    local_left.reserve(end - begin);
    local_right.reserve(end - begin);
    indices.reserve(end - begin);
    for (size_t i = begin; i < end; ++i) {
      features[i].right = features[i].right_y = -1.f;
      if (!valid[i]) continue;
      indices.push_back(i);
      local_left.push_back(left[i]);
      local_right.push_back(right[i]);
    }
    if (local_left.empty()) return;
    std::vector<unsigned char> local_forward(local_right.size()),
        local_backward;
    std::vector<float> local_errors(local_right.size());
    cv::calcOpticalFlowPyrLK(
        left_pyramid, right_pyramid, local_left, local_right, local_forward,
        local_errors, StereoLkPyramids::kWindow, StereoLkPyramids::kMaxLevel,
        kCriteria, cv::OPTFLOW_USE_INITIAL_FLOW);
    std::vector<size_t> forward_indices;
    std::vector<cv::Point2f> reverse_input, local_reverse;
    for (size_t i = 0; i < local_right.size(); ++i)
      if (local_forward[i] && Inside(local_right[i], images.right) &&
          MaskAllows(images.right_mask, local_right[i]) &&
          local_errors[i] < 20) {
        forward_indices.push_back(i);
        reverse_input.push_back(local_right[i]);
      }
    if (reverse_input.empty()) return;
    cv::calcOpticalFlowPyrLK(right_pyramid, left_pyramid, reverse_input,
                             local_reverse, local_backward,
                             cv::noArray(), StereoLkPyramids::kWindow,
                             StereoLkPyramids::kMaxLevel, kCriteria);
    for (size_t j = 0; j < forward_indices.size(); ++j) {
      const size_t i = forward_indices[j];
      const size_t index = indices[i];
      auto& matched = local_right[i];
      Vector3 point;
      const auto triangulate = [&] {
        return context_->rig().Triangulate({left[index].x, left[index].y},
                                           {matched.x, matched.y},
                                           context_->minLandmarkRange(), 65,
                                           point);
      };
      if (!local_backward[j] ||
          !(cv::norm(left[index] - local_reverse[j]) < .5) || !triangulate())
        continue;
      if (refine && photometric_stereo_) {
        StereoPhotometricRefiner().Refine(images, left[index], matched, true);
        if (!Inside(matched, images.right) ||
            !MaskAllows(images.right_mask, matched) || !triangulate())
          continue;
      }
      features[index].right = matched.x;
      features[index].right_y = matched.y;
      if (points) (*points)[index] = point;
    }
  };
  if (parallel_ && count > 1)
    parallel_->Run(count, match);
  else
    match(0, count);
}
std::vector<StereoSeed> RawStereoFrontend::PrepareSeeds(
    const StereoImages& images, const StereoFrame& frame, int target) const {
  StereoLkPyramids stereo_flow(images);
  return PrepareSeeds(stereo_flow, frame, target);
}

std::vector<StereoSeed> RawStereoFrontend::PrepareSeeds(
    StereoLkPyramids& stereo_flow, const StereoFrame& frame, int target,
    const std::vector<MonoCandidate>& priority) const {
  const int needed = target - static_cast<int>(frame.observations.size());
  if (needed <= 0) return {};
  const auto& images = stereo_flow.images();
  const cv::Mat* allowed =
      images.left_mask.empty() ? nullptr : &images.left_mask;
  auto corners =
      DetectStereoSeedCorners(images.left, frame, needed, priority, allowed,
                              context_->rollingShutter() && frame.id > 0,
                              stereo_flow.seed_reference_.has_value());
  std::vector<StereoSeed> seeds;
  const auto append_verified = [&](size_t first) {
    if (first == corners.size()) return;
    std::vector<cv::Point2f> refined(corners.begin() + first, corners.end());
    cv::cornerSubPix(images.left, refined, {4, 4}, {-1, -1}, kCriteria);
    std::vector<Observation> added;
    added.reserve(refined.size());
    for (const auto& corner : refined) added.push_back({-1, corner, -1});
    std::vector<Vector3> triangulated(added.size());
    MatchStereoAndTriangulate(stereo_flow, added, true, &triangulated);
    for (size_t i = 0; i < added.size() && static_cast<int>(seeds.size()) < needed; ++i)
      if (added[i].right >= 0) seeds.push_back({added[i], triangulated[i]});
  };
  append_verified(0);
  // Contrast corners follow the normal corners in the acceptance order.
  // Generate them only if the verified prefix leaves slots to fill.
  // A second full-image CLAHE search is only useful when the first
  // pass still leaves tracking weak. Keep the rescue for sparse views.
  const bool sufficient = context_->rollingShutter() &&
      seeds.size() + frame.observations.size() >= 50;
  if (!sufficient && static_cast<int>(seeds.size()) < needed && frame.id > 0 &&
      frame.observations.size() < kWeakTrackingObservations) {
    const size_t first = corners.size();
    AppendContrastCorners(images.left, frame, 2 * needed, corners, allowed);
    append_verified(first);
  }
  if (stereo_flow.seed_reference_) {
    const auto& reference = *stereo_flow.seed_reference_;
    VerifyStereoMotion(context_->rig(), reference.previous_from_current,
                       reference.previous, images.left, reference.mask,
                       frame.observations.size(), seeds);
    LimitNewTracks(images.left.size(), frame.observations, {}, seeds,
                   [](const StereoSeed& seed) { return seed.measurement.pixel; },
                   images.left_mask);
  }
  return seeds;
}

}  // namespace keyframe
