#ifndef TIGER_VSLAM_SEEDED_FLOW_H_
#define TIGER_VSLAM_SEEDED_FLOW_H_

#include <opencv2/video/tracking.hpp>
#include <stdexcept>
#include <vector>

#include "tiger_vslam/feature_parallel.h"

namespace keyframe {
// Track already projected map points. Pyramids are immutable, each range
// owns disjoint rows of the predicted coordinates and output mask.
inline std::vector<unsigned char> SeededFlow(
    const std::vector<cv::Mat>& from, const std::vector<cv::Mat>& to,
    const std::vector<cv::Point2f>& before, std::vector<cv::Point2f>& after,
    FeatureParallelExecutor* parallel) {
  if (before.size() != after.size())
    throw std::invalid_argument("Expected one flow seed per projection");
  if (before.empty()) return {};
  std::vector<unsigned char> status(before.size());
  const cv::Mat source(before);
  cv::Mat target(after), mask(status);
  const auto track = [&](size_t begin, size_t end) {
    const cv::Range range(static_cast<int>(begin), static_cast<int>(end));
    auto dst = target.rowRange(range);
    auto valid = mask.rowRange(range);
    cv::calcOpticalFlowPyrLK(from, to, source.rowRange(range), dst, valid,
                             cv::noArray(), {21, 21}, 3,
                             {cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 40, .001},
                             cv::OPTFLOW_USE_INITIAL_FLOW);
  };
  if (parallel && before.size() >= 48)
    parallel->Run(before.size(), track);
  else
    track(0, before.size());
  return status;
}
}  // namespace keyframe
#endif
