#include "tiger_vslam/stereo_temporal_cycle.h"

#include <cmath>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>

#include "tiger_vslam/exposure_temporal_flow.h"

namespace keyframe {
namespace {
bool Inside(const cv::Point2f& point, const cv::Size& size) {
  return std::isfinite(point.x) && std::isfinite(point.y) && point.x >= 10 &&
         point.y >= 10 && point.x < size.width - 10 &&
         point.y < size.height - 10;
}
void Validate(const std::vector<Observation>& observations, bool current) {
  for (const auto& observation : observations) {
    if (!std::isfinite(observation.pixel.x) ||
        !std::isfinite(observation.pixel.y) ||
        !std::isfinite(observation.right) ||
        !std::isfinite(observation.right_y) ||
        !std::isfinite(observation.weight) ||
        (current && observation.right >= 0 && observation.right_y < 0))
      throw std::invalid_argument("Malformed temporal cycle observation");
  }
}
const cv::TermCriteria kCriteria(cv::TermCriteria::COUNT |
                                     cv::TermCriteria::EPS,
                                 40, .001);
}  // namespace
TemporalCycleStatistics& TemporalCycleStatistics::operator+=(
    const TemporalCycleStatistics& other) {
  right_tracks_attempted += other.right_tracks_attempted;
  right_tracks_valid += other.right_tracks_valid;
  unassessable_checks += other.unassessable_checks;
  measurement_checks += other.measurement_checks;
  rejection_events += other.rejection_events;
  return *this;
}
StereoTemporalCycle::StereoTemporalCycle(
    const cv::Mat& previous_right, const cv::Mat& current_right,
    const std::vector<Observation>& previous, bool raw_mode,
    double exposure_gain, TemporalPyramids* pyramids)
    : raw_mode_(raw_mode), image_size_(current_right.size()) {
  if (previous_right.empty() || current_right.empty() ||
      previous_right.type() != CV_8UC1 || current_right.type() != CV_8UC1 ||
      previous_right.size() != current_right.size())
    throw std::invalid_argument(
        "Temporal cycle needs equal-size grayscale images");
  if (raw_mode_ && (!std::isfinite(exposure_gain) || exposure_gain <= 0))
    throw std::invalid_argument("Invalid exposure gain");
  Validate(previous, false);
  std::unordered_map<int, size_t> counts;
  for (const auto& observation : previous) ++counts[observation.point];
  std::vector<int> ids;
  std::vector<cv::Point2f> before, forward;
  for (const auto& observation : previous) {
    if (observation.point < 0 || counts[observation.point] != 1 ||
        observation.right < 0 || observation.right_y < 0)
      continue;
    auto& track = tracks_[observation.point];
    track.assessable = true;
    const cv::Point2f right(observation.right, observation.right_y);
    if (!Inside(right, image_size_)) continue;
    ids.push_back(observation.point);
    before.push_back(right);
  }
  if (before.empty()) return;
  statistics_.right_tracks_attempted = before.size();
  if (raw_mode_) {
    auto flow = exposure_gain == 1.
                    ? ImageTemporalFlow(previous_right, current_right, before, true, {}, .6, pyramids)
                    : ExposureTemporalFlow(previous_right, current_right, before,
                                           true, exposure_gain);
    for (size_t i = 0; i < before.size(); ++i)
      if (flow.valid[i]) {
        auto& track = tracks_.at(ids[i]);
        track.right = flow.forward[i];
        track.valid = true;
        ++statistics_.right_tracks_valid;
      }
    return;
  }
  std::vector<unsigned char> status, reverse_status;
  std::vector<float> errors;
  const cv::Size window(21, 21);
  constexpr int levels = 3;
  TemporalPyramids local;
  auto& pair = pyramids ? *pyramids : local;
  pair.Prepare(previous_right, current_right);
  const auto& previous_pyramid = pair.previous;
  const auto& current_pyramid = pair.current;
  cv::calcOpticalFlowPyrLK(previous_pyramid, current_pyramid, before, forward,
                           status, errors, window, levels, kCriteria);
  std::vector<size_t> indices;
  std::vector<cv::Point2f> reverse_input, reverse;
  for (size_t i = 0; i < before.size(); ++i)
    if (status[i] && Inside(forward[i], image_size_)) {
      indices.push_back(i);
      reverse_input.push_back(forward[i]);
    }
  if (indices.empty()) return;
  cv::calcOpticalFlowPyrLK(current_pyramid, previous_pyramid, reverse_input,
                           reverse, reverse_status, errors, window, levels,
                           kCriteria);
  for (size_t j = 0; j < indices.size(); ++j) {
    const size_t i = indices[j];
    if (reverse_status[j] && Inside(reverse[j], image_size_) &&
        cv::norm(reverse[j] - before[i]) < .6) {
      auto& track = tracks_.at(ids[i]);
      track.right = forward[i];
      track.valid = true;
      ++statistics_.right_tracks_valid;
    }
  }
}
void StereoTemporalCycle::Filter(std::vector<Observation>& current) {
  FilterImpl(current, false);
}
void StereoTemporalCycle::FilterRecovered(std::vector<Observation>& current) {
  FilterImpl(current, raw_mode_);
}
void StereoTemporalCycle::FilterImpl(std::vector<Observation>& current,
                                     bool recovered) {
  Validate(current, true);
  std::vector<Observation> survivors;
  survivors.reserve(current.size());
  TemporalCycleStatistics events;
  for (const auto& observation : current) {
    const auto found = tracks_.find(observation.point);
    if (observation.right < 0 || found == tracks_.end() ||
        !found->second.assessable) {
      ++events.unassessable_checks;
      survivors.push_back(observation);
      continue;
    }
    ++events.measurement_checks;
    if (recovered && !found->second.valid) {
      auto mono = observation;
      mono.right = mono.right_y = -1;
      survivors.push_back(mono);
      ++events.rejection_events;
      continue;
    }
    const cv::Point2f right(observation.right, observation.right_y);
    if (found->second.valid && Inside(right, image_size_) &&
        cv::norm(found->second.right - right) < .5)
      survivors.push_back(observation);
    else
      ++events.rejection_events;
  }
  current.swap(survivors);
  statistics_ += events;
}
}  // namespace keyframe
