#ifndef TIGER_VSLAM_EXPOSURE_TEMPORAL_FLOW_H_
#define TIGER_VSLAM_EXPOSURE_TEMPORAL_FLOW_H_
#include <opencv2/core.hpp>
#include <vector>
namespace keyframe {
struct TemporalFlowResult {
  std::vector<cv::Point2f> forward;
  std::vector<unsigned char> valid;
};
TemporalFlowResult ExposureTemporalFlow(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<cv::Point2f>& before, bool strict_reverse,
    double previous_over_current_gain = 1.0,
    double max_round_trip_pixels = .6);
TemporalFlowResult ImageTemporalFlow(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<cv::Point2f>& before, bool strict_reverse,
    const std::vector<cv::Point2f>& predictions = {}, double round_trip = .6);
bool RefinePhotometricPatch(const cv::Mat& reference, const cv::Mat& current,
                            const cv::Point2f& reference_pixel,
                            cv::Point2f& prediction, int search_radius);
}  // namespace keyframe
#endif
