#ifndef TIGER_VSLAM_STEREO_TEMPORAL_CYCLE_H_
#define TIGER_VSLAM_STEREO_TEMPORAL_CYCLE_H_

#include <unordered_map>

#include "tiger_vslam/euroc.h"

namespace keyframe {
struct TemporalCycleStatistics {
  uint64_t right_tracks_attempted = 0, right_tracks_valid = 0;
  uint64_t unassessable_checks = 0, measurement_checks = 0;
  uint64_t rejection_events = 0;
  TemporalCycleStatistics& operator+=(const TemporalCycleStatistics& other);
};
// A single image pair's independent right-temporal measurements. Filter may be
// reused after recovery or anchor alignment without recomputing optical flow.
class StereoTemporalCycle {
 public:
  StereoTemporalCycle(const cv::Mat& previous_right,
                      const cv::Mat& current_right,
                      const std::vector<Observation>& previous,
                      bool raw_mode = false, double exposure_gain = 1,
                      TemporalPyramids* pyramids = nullptr);
  void Filter(std::vector<Observation>& current);
  void FilterRecovered(std::vector<Observation>& current);
  const TemporalCycleStatistics& statistics() const { return statistics_; }

 private:
  void FilterImpl(std::vector<Observation>& current, bool recovered);
  bool raw_mode_;
  struct Track {
    cv::Point2f right;
    bool assessable = false, valid = false;
  };
  std::unordered_map<int, Track> tracks_;
  TemporalCycleStatistics statistics_;
  cv::Size image_size_;
};
}  // namespace keyframe
#endif
