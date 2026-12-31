#pragma once

#include "tiger_vslam/euroc.h"

namespace keyframe {
// The pair (camera_id, track) is unique during one run. The optional
// correspondence refers to an observed cam0 pixel in the same frame, even
// for matches made from cam1. Landmark IDs can change in a compacted graph.
struct AuxiliaryPixel {
  uint64_t track;
  cv::Point2f pixel;
  std::optional<cv::Point2f> primary = {};
};
struct AuxiliaryView {
  int camera_id;
  int64_t capture_ns;
  std::shared_ptr<const StereoModelContext> model;  // single physical sensor
  std::vector<AuxiliaryPixel> pixels;
};
struct AuxiliaryFrame {
  std::vector<AuxiliaryView> views;
};
}  // namespace keyframe
