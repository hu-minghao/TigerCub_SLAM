#ifndef TIGER_VSLAM_CROSS_KEYFRAME_LANDMARKS_H_
#define TIGER_VSLAM_CROSS_KEYFRAME_LANDMARKS_H_

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>

#include "tiger_vslam/euroc.h"

namespace keyframe {
class StereoFactorFactory;

inline constexpr int64_t kCrossKeyframeMaxHostAgeNs = 4000000000LL;
inline constexpr size_t kCrossKeyframeBirthLimit = 8;
inline constexpr size_t kMinTemporalRecovery = 15;
inline constexpr size_t kMaxTemporalRecovery = 80;

struct CrossKeyframeMatch {
  int host = -1;
  cv::Point2f host_pixel{}, current_pixel{};
  int support_frame = -1;
  cv::Point2f support_pixel{};
};

struct CrossKeyframeLink {
  int host = -1;
  int point = -1;
  cv::Point2f current_pixel{};
};

struct CrossKeyframeGeometry {
  Vector3 world;
  double relative_sigma;
  double parallax_radians;
};

std::optional<CrossKeyframeGeometry> TriangulateCrossKeyframe(
    const StereoFactorFactory& factory, const CameraPose& host,
    const CameraPose& current, cv::Point2f host_pixel,
    cv::Point2f current_pixel, double meters_per_unit = 0.);

bool CheckCrossKeyframeSupport(const StereoFactorFactory& factory,
                               const CameraPose& host,
                               const CameraPose& current,
                               const CameraPose& support, const Vector3& world,
                               cv::Point2f support_pixel,
                               double meters_per_unit = 0.);

struct CrossKeyframeStatistics {
  size_t candidate_hosts = 0, neighborhood_scans = 0;
  size_t attempted = 0, matched = 0, triangulated = 0, host_cursor = 0;
  size_t support_attempted = 0, support_inliers = 0;
  size_t point_scans = 0;
  bool budget_exhausted = false;
};

class CrossKeyframeTracker {
 public:
  struct Work;
  void Remember(const cv::Mat& gray, const StereoFrame& committed,
                const std::vector<cv::Point2f>& deferred = {},
                bool defer_detection = false,
                const std::vector<MonoCandidate>& candidates = {},
                const cv::Mat& mask = {});
  std::vector<CrossKeyframeMatch> Propose(
      const cv::Mat& current_gray, const StereoFrame& current,
      const std::vector<StereoFrame>& frames,
      const std::vector<Landmark>& points, const StereoFactorFactory& factory,
      const std::vector<cv::Point2f>& deferred = {},
      const std::vector<MonoCandidate>& candidates = {},
      const cv::Mat& current_mask = {});
  const CrossKeyframeStatistics& statistics() const { return statistics_; }
  std::vector<CrossKeyframeMatch> ProposeOrb(
      const cv::Mat& current_gray, const StereoFrame& current,
      const std::vector<StereoFrame>& frames,
      const std::vector<Landmark>& points, const StereoFactorFactory& factory,
      size_t limit, const std::vector<cv::Point2f>& deferred = {},
      const cv::Mat& current_mask = {});
  const CrossKeyframeStatistics& orb_statistics() const {
    return orb_statistics_;
  }
  Work CaptureWork(const StereoFrame& current,
                   const std::vector<StereoFrame>& frames,
                   const std::vector<Landmark>& points) const;
  std::vector<CrossKeyframeLink> ProposeLinks(
      const cv::Mat& current_gray, const StereoFrame& current,
      const std::vector<StereoFrame>& frames,
      const std::vector<Landmark>& points, const StereoFactorFactory& factory,
      const cv::Mat& current_mask = {});
  const CrossKeyframeStatistics& link_statistics() const {
    return link_statistics_;
  }

 private:
  struct CachedCorners {
    std::once_flag ready;
    std::vector<cv::Point2f> deferred, values;
  };
  struct CachedKeyframe {
    int id;
    cv::Mat gray;
    std::shared_ptr<CachedCorners> corners;
    std::vector<MonoCandidate> candidates;
    cv::Mat mask;
  };
  static const std::vector<cv::Point2f>& Corners(const CachedKeyframe& cached,
                                                 const StereoFrame& frame);
  const CachedKeyframe& Cached(int id) const;
  std::vector<int> RankHosts(const cv::Mat& current_gray,
                             const StereoFrame& current,
                             const std::vector<StereoFrame>& frames,
                             const std::vector<Landmark>& points,
                             CrossKeyframeStatistics& statistics) const;
  std::deque<CachedKeyframe> cache_;
  CrossKeyframeStatistics statistics_, orb_statistics_, link_statistics_;
};
struct CrossKeyframeTracker::Work {
  CrossKeyframeTracker tracker;
  std::vector<StereoFrame> frames;
  std::vector<Landmark> points;
  std::vector<int> frame_ids;
  std::vector<MonoCandidate> candidates;
};
}  // namespace keyframe
#endif  // TIGER_VSLAM_CROSS_KEYFRAME_LANDMARKS_H_
