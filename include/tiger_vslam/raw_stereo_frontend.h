#ifndef TIGER_VSLAM_RAW_STEREO_FRONTEND_H_
#define TIGER_VSLAM_RAW_STEREO_FRONTEND_H_
#include "tiger_vslam/euroc.h"
namespace keyframe {
constexpr size_t kWeakTrackingObservations = 75;

void AppendContrastCorners(const cv::Mat& image, const StereoFrame& reserved,
                           int limit, std::vector<cv::Point2f>& corners,
                           const cv::Mat* allowed_mask = nullptr);
std::vector<cv::Point2f> DetectStereoSeedCorners(
    const cv::Mat& image, const StereoFrame& frame, int needed,
    const std::vector<MonoCandidate>& priority,
    const cv::Mat* allowed_mask = nullptr, bool fast = false,
    bool balance_candidates = false);
// Geometry authority for explicitly selected raw sensor pixels.
class RawStereoFrontend {
 public:
  RawStereoFrontend(std::shared_ptr<const StereoModelContext> context,
                    bool photometric_stereo, FeatureParallelExecutor* parallel)
      : context_(std::move(context)),
        photometric_stereo_(photometric_stereo),
        parallel_(parallel) {}
  std::vector<Observation> Track(const cv::Mat& previous,
                                 const cv::Mat& current,
                                 const std::vector<Observation>& features,
                                 double previous_over_current_gain,
                                 const std::vector<cv::Point2f>& predictions = {},
                                 TemporalPyramids* pyramids = nullptr,
                                 const cv::Mat& allowed_mask = {}) const;
  void MatchStereo(const StereoImages& images,
                   std::vector<Observation>& features,
                   bool refine = true) const;
  void MatchStereo(StereoLkPyramids& stereo_flow,
                   std::vector<Observation>& features,
                   bool refine = true) const;
  std::vector<StereoSeed> PrepareSeeds(const StereoImages& images,
                                       const StereoFrame& frame,
                                       int target) const;
  std::vector<StereoSeed> PrepareSeeds(StereoLkPyramids& stereo_flow,
      const StereoFrame& frame, int target,
      const std::vector<MonoCandidate>& priority = {}) const;

 private:
  void MatchStereoAndTriangulate(StereoLkPyramids& stereo_flow,
                                 std::vector<Observation>& features,
                                 bool refine,
                                 std::vector<Vector3>* points) const;

  std::shared_ptr<const StereoModelContext> context_;
  bool photometric_stereo_;
  FeatureParallelExecutor* parallel_;
};
}  // namespace keyframe
#endif
