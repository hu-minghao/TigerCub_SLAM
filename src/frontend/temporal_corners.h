#ifndef TIGER_VSLAM_TEMPORAL_CORNERS_H_
#define TIGER_VSLAM_TEMPORAL_CORNERS_H_

#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace keyframe {

// The Shi–Tomasi response and its local maxima only depend on the
// image. The quality cutoff and minimum-distance selection depend on
// the final set of tracked pixels. Keep those decisions on the tracker.
class TemporalCorners {
 public:
  explicit TemporalCorners(const cv::Mat& image) {
    cv::cornerMinEigenVal(image, response_, 3);
    cv::Mat local;
    cv::dilate(response_, local, cv::Mat());
    for (int y = 1; y + 1 < image.rows; ++y) {
      const float* values = response_.ptr<float>(y);
      const float* peaks = local.ptr<float>(y);
      for (int x = 1; x + 1 < image.cols; ++x)
        if (values[x] > 0 && values[x] == peaks[x])
          maxima_.push_back({values[x], x, y});
    }
    // Match goodFeaturesToTrack's descending raster order on ties.
    std::sort(maxima_.begin(), maxima_.end(), [](const Peak& a, const Peak& b) {
      if (a.value != b.value) return a.value > b.value;
      return a.y == b.y ? a.x > b.x : a.y > b.y;
    });
  }

  std::vector<cv::Point2f> Select(const cv::Mat& mask, int limit,
                                  double quality) const {
    double maximum = 0.;
    cv::minMaxLoc(response_, nullptr, &maximum, nullptr, nullptr, mask);
    const float threshold = static_cast<float>(quality * maximum);
    std::vector<cv::Point2f> result;
    if (limit <= 0 || maximum <= 0.) return result;
    // A weak surface can require a large pool before spatial selection.
    // Index accepted corners by the exclusion radius. Only the neighbouring
    // cells can contain a closer point. Keep the original order and allow
    // points exactly eight pixels apart, just like goodFeaturesToTrack.
    constexpr int radius = 8;
    const int cols = (response_.cols + radius - 1) / radius;
    const int rows = (response_.rows + radius - 1) / radius;
    std::vector<int> heads(cols * rows, -1), next;
    const size_t size = std::min(maxima_.size(), static_cast<size_t>(limit));
    result.reserve(size);
    next.reserve(size);
    for (const auto& p : maxima_) {
      if (p.value <= threshold || static_cast<int>(result.size()) >= limit) break;
      if (!mask.at<uchar>(p.y, p.x)) continue;
      const int x = p.x / radius, y = p.y / radius;
      const auto close = [&] {
        for (int j = std::max(0, y - 1); j <= std::min(rows - 1, y + 1); ++j)
          for (int i = std::max(0, x - 1); i <= std::min(cols - 1, x + 1); ++i)
            for (int k = heads[j * cols + i]; k >= 0; k = next[k]) {
              const float dx = p.x - result[k].x, dy = p.y - result[k].y;
              if (dx * dx + dy * dy < radius * radius) return true;
            }
        return false;
      };
      if (close()) continue;
      int& head = heads[y * cols + x];
      next.push_back(head);
      head = static_cast<int>(result.size());
      result.emplace_back(p.x, p.y);
    }
    return result;
  }

 private:
  struct Peak {
    float value;
    int x, y;
  };
  cv::Mat response_;
  std::vector<Peak> maxima_;
};
}  // namespace keyframe
#endif
