#include "tiger_vslam/temporal_orb_appearance.h"

#include <algorithm>
#include <cmath>

#include <opencv2/core/hal/hal.hpp>

namespace keyframe {
namespace {
constexpr int kPatchRadius = 15;

void AddKeypoint(const cv::Mat& image, cv::Point2f pixel, int index,
                 std::vector<cv::KeyPoint>& keypoints) {
  if (!std::isfinite(pixel.x) || !std::isfinite(pixel.y) ||
      pixel.x < kPatchRadius + 1 || pixel.y < kPatchRadius + 1 ||
      pixel.x >= image.cols - kPatchRadius - 1 ||
      pixel.y >= image.rows - kPatchRadius - 1)
    return;
  static const auto extents = [] {
    std::array<int, 2 * kPatchRadius + 1> values{};
    for (int y = -kPatchRadius; y <= kPatchRadius; ++y)
      values[y + kPatchRadius] = std::sqrt(kPatchRadius * kPatchRadius - y * y);
    return values;
  }();
  const int x = cvRound(pixel.x), y = cvRound(pixel.y);
  int moment_x = 0, moment_y = 0;
  for (int dy = -kPatchRadius; dy <= kPatchRadius; ++dy) {
    const auto* row = image.ptr<unsigned char>(y + dy) + x;
    const int extent = extents[dy + kPatchRadius];
    for (int dx = -extent; dx <= extent; ++dx) {
      moment_x += dx * row[dx];
      moment_y += dy * row[dx];
    }
  }
  keypoints.emplace_back(pixel, 31.f, cv::fastAtan2(moment_y, moment_x),
                         0.f, 0, index);
}
}  // namespace

std::vector<OrbAppearance> TemporalOrbAppearance::Check(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<TemporalAppearanceObservation>& observations,
    OrbAppearanceChecks& counts, int max_hamming) {
  std::vector<OrbAppearance> result(observations.size(), OrbAppearance::kConsistent);
  if (observations.empty()) {
    anchors_.clear();
    return result;
  }
  std::unordered_map<uint64_t, Descriptor> next;
  next.reserve(observations.size());
  if (!orb_) orb_ = cv::ORB::create(500, 1.2f, 1, kPatchRadius + 1);
  std::vector<cv::KeyPoint> initial, tracked;
  for (size_t i = 0; i < observations.size(); ++i) {
    const auto& observation = observations[i];
    const auto anchor = anchors_.find(observation.track);
    if (anchor == anchors_.end())
      AddKeypoint(previous, observation.before, i, initial);
    else
      next.emplace(observation.track, anchor->second);
    AddKeypoint(current, observation.after, i, tracked);
  }
  cv::Mat descriptors;
  orb_->compute(previous, initial, descriptors);
  for (int row = 0; row < descriptors.rows; ++row) {
    auto& descriptor = next[observations[initial[row].class_id].track];
    std::copy_n(descriptors.ptr<unsigned char>(row), descriptor.size(),
                descriptor.begin());
  }
  descriptors.release();
  orb_->compute(current, tracked, descriptors);
  std::vector<cv::KeyPoint> recent;
  std::vector<int> recent_rows;
  for (int row = 0; row < descriptors.rows; ++row) {
    const int index = tracked[row].class_id;
    const auto id = observations[index].track;
    const auto* sample = descriptors.ptr<unsigned char>(row);
    const auto anchor = next.find(id);
    if (anchor == next.end()) {
      auto& descriptor = next[id];
      std::copy_n(sample, descriptor.size(), descriptor.begin());
      continue;
    }
    ++counts.compared;
    if (cv::hal::normHamming(anchor->second.data(), sample,
                             anchor->second.size()) > max_hamming) {
      ++counts.changed;
      result[index] = OrbAppearance::kChanged;
      AddKeypoint(previous, observations[index].before, recent_rows.size(), recent);
      recent_rows.push_back(row);
    }
  }
  if (!recent.empty()) {
    cv::Mat recent_descriptors;
    orb_->compute(previous, recent, recent_descriptors);
    for (int row = 0; row < recent_descriptors.rows; ++row) {
      const int current_row = recent_rows[recent[row].class_id];
      if (cv::hal::normHamming(recent_descriptors.ptr<unsigned char>(row),
                               descriptors.ptr<unsigned char>(current_row), 32) >
          max_hamming)
        result[tracked[current_row].class_id] = OrbAppearance::kAbruptChange;
    }
  }
  anchors_.swap(next);
  return result;
}
}  // namespace keyframe
