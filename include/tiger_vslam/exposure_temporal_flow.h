#ifndef TIGER_VSLAM_EXPOSURE_TEMPORAL_FLOW_H_
#define TIGER_VSLAM_EXPOSURE_TEMPORAL_FLOW_H_
#include <opencv2/core.hpp>
#include <vector>
namespace keyframe {
class FeatureParallelExecutor;
// One cache per camera and tracking stream. Only immutable exposures may
// be retained. On a visual gap the reference can be an older good image.
struct TemporalPyramids {
  void Prepare(const cv::Mat& from, const cv::Mat& to);
  bool Matches(const cv::Mat& image) const {
    return !current.empty() && retained_.data == image.data &&
           retained_.size() == image.size() && retained_.step == image.step;
  }
  std::vector<cv::Mat> previous, current;

 private:
  cv::Mat source_, retained_;
};

struct TemporalFlowResult {
  std::vector<cv::Point2f> forward;
  std::vector<unsigned char> valid;
};
// Unit-gain candidate flow on the same pyramids used for mapped tracks.
TemporalFlowResult CandidateFlow(const std::vector<cv::Mat>& previous,
                                 const std::vector<cv::Mat>& current,
                                 const std::vector<cv::Point2f>& before);
TemporalFlowResult ExposureTemporalFlow(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<cv::Point2f>& before, bool strict_reverse,
    double previous_over_current_gain = 1.0,
    double max_round_trip_pixels = .6);
TemporalFlowResult ImageTemporalFlow(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<cv::Point2f>& before, bool strict_reverse,
    const std::vector<cv::Point2f>& predictions = {}, double round_trip = .6,
    TemporalPyramids* pyramids = nullptr,
    FeatureParallelExecutor* parallel = nullptr);
bool RefinePhotometricPatch(const cv::Mat& reference, const cv::Mat& current,
                            const cv::Point2f& reference_pixel,
                            cv::Point2f& prediction, int search_radius);
}  // namespace keyframe
#endif
