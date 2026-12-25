#ifndef TIGER_VSLAM_VI_STEREO_TRACKS_H_
#define TIGER_VSLAM_VI_STEREO_TRACKS_H_

#include <algorithm>
#include <cmath>
#include <unordered_set>
#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/euroc.h"

namespace keyframe {
class StereoCameraRig;

inline constexpr double kNearRangeMeters = .30;

// Count only a complete metric cohort. In a close manipulation the
// gripper can supply most of the pixels even while the rest of the
// image has too few tracks to constrain the camera independently.
// Several close tracks flagged by the ray check can reduce that
// majority. In that case check the background even at a 50/50 split.
inline bool NearTracksDominate(size_t count, size_t near, size_t near_rejected = 0) {
  return count >= 24 && count < 140 && near <= count &&
         count - near < 26 &&
         (5 * near >= 3 * count || (2 * near >= count && near_rejected >= 4));
}

// A moving object can still support PnP after the VI gate rejected it.
// Ask for independent three-view matches only when both components
// of the motion disagree. The poses share a visual map, not metre units.
inline bool WeakPoseConflict(const StereoFrame& frame, const CameraPose& prediction,
                             double metres_per_unit) {
  return frame.observations.size() < 50 && metres_per_unit > 0. &&
         std::isfinite(metres_per_unit) &&
         (prediction.Center() - frame.pose.Center()).norm() * metres_per_unit > .02 &&
         Eigen::AngleAxisd(frame.pose.rotation * prediction.rotation.transpose()).angle() > .01;
}

// With limited parallax a small rotation error can move the PnP centre
// several centimetres. An optional fit with fixed gyro rotation must
// explain most of the original LK pixels and retain comparable support
// to PnP, which may include additional local-map matches.
inline bool PreferGyroTranslation(size_t flow, size_t visual, size_t inliers,
                                  double before_metres, double after_metres) {
  return inliers >= 35 && inliers <= flow &&
         5 * inliers >= 4 * std::max(flow, visual) &&
         after_metres < .015 && 3 * after_metres < 2 * before_metres;
}

enum class TemporalSearch { kSingle, kAlternate, kCombine };

// A failed pose solver can leave a large input set in the frame. Use its
// success flag to distinguish that case from a sparse, valid visual pose.
inline TemporalSearch TemporalSearchFor(bool tracked, size_t observations,
                                        bool bridge, bool asynchronous) {
  if (tracked && observations >= 18) return TemporalSearch::kSingle;
  if (asynchronous && (!tracked || bridge)) return TemporalSearch::kCombine;
  return TemporalSearch::kAlternate;
}

// Raw and contrast-normalized searches can find the same corner at
// slightly different coordinates. Match the map owner's free-pixel test
// in each shared exposure before counting independent measurements.
inline bool OverlapsTemporalMatch(const CrossKeyframeMatch& a,
                                  const CrossKeyframeMatch& b) {
  const auto same = [](cv::Point2f delta) { return delta.dot(delta) <= 9.f; };
  return same(a.current_pixel - b.current_pixel) ||
         (a.host == b.host && same(a.host_pixel - b.host_pixel)) ||
         (a.support_frame == b.support_frame &&
          same(a.support_pixel - b.support_pixel));
}

// A second, gyro-constrained hypothesis. On success re-score *all*
// measured pixels, including the close ones, at the selected pose.
bool RetryBackgroundTranslation(
    StereoFrame& frame, bool tracked, const CameraPose& prediction, double scale,
    const std::vector<Observation>& measured, const StereoFactorFactory& factory,
    const LocalMapSnapshot& snapshot);

// Keep the normal LK tolerance for map tracks and difficult retries.
enum class FlowPass { kTracking, kRecovery };

TemporalFlowResult MotionSeededFlow(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<cv::Point2f>& before,
    const std::vector<cv::Point2f>& predictions, double round_trip,
    TemporalPyramids* pyramids, FeatureParallelExecutor* parallel,
    FlowPass pass = FlowPass::kTracking);

// A short-range second pass for missed, projected map observations.
// It never replaces a measurement accepted by the original LK search.
void RetryProjectedFlow(const TemporalPyramids& pair,
                        const std::vector<cv::Point2f>& before,
                        const std::vector<cv::Point2f>& predictions,
                        const cv::Mat& allowed_mask, TemporalFlowResult& flow);

// Retry only lost, untriangulated pixels in sparsely covered cells. The
// relative pose comes from mapped points, independently of these tracks.
size_t RetryCandidateFlow(
    const StereoCameraRig& rig, const TemporalPyramids& pair,
    const CameraPose& motion, double scale, const cv::Mat& allowed_mask,
    const std::vector<Observation>& mapped,
    const std::vector<MonoCandidate>& candidates, TemporalFlowResult& flow);

// Retry missed map points in the previous camera's orientation. Return
// measurements in the unwarped target image, with no inherited disparity.
void RecoverRotatedTracks(const StereoCameraRig& rig, const StereoImages& before,
                          const StereoImages& after, const Matrix3& rotation,
                          const std::vector<Observation>& source,
                          const std::vector<cv::Point2f>& predictions,
                          std::vector<Observation>& tracked,
                          FeatureParallelExecutor* parallel);

// Candidate tracks have no depth. Their exposure vote and round-trip
// threshold are independent of the IMU-seeded map observations.
TemporalFlowResult RawCandidateFlow(const cv::Mat& previous, const cv::Mat& current,
                                    const std::vector<MonoCandidate>& candidates,
                                    TemporalPyramids& pair,
                                    FeatureParallelExecutor* parallel);

enum class ViStereoSearch { kFull, kLocal, kReuse };
// A small rigid foreground can pass PnP and still turn in a direction
// contradicted by the IMU. Test rotation independently of map scale.
inline bool WeakRotationConflict(const StereoFrame& frame,
                                 const CameraPose& prediction, size_t limit) {
  return frame.observations.size() <= limit && frame.status != "relocalized" &&
         Eigen::AngleAxisd(frame.pose.rotation * prediction.rotation.transpose())
                 .angle() > .05;
}

inline ViStereoSearch ViAnchorSearch(const Observation& before,
                                     const Observation& after) {
  if (before.point < 0 || before.point != after.point ||
      !(before.right >= 0 && before.right_y >= 0) ||
      before.right != after.right || before.right_y != after.right_y)
    return ViStereoSearch::kFull;
  if (before.pixel == after.pixel) return ViStereoSearch::kReuse;
  const auto shift = after.pixel - before.pixel;
  return shift.dot(shift) <= 1.f ? ViStereoSearch::kLocal : ViStereoSearch::kFull;
}

// A right-camera cycle failure invalidates disparity. Keep a surviving
// bidirectional left LK measurement only with independent VI support.
// The projected pixel is a gate, never a new image measurement.
template <class Project>
void RetainViLeftRays(const std::vector<Observation>& before,
                      std::vector<Observation>& tracked, Project project) {
  std::unordered_set<int> retained;
  for (const auto& o : tracked) retained.insert(o.point);
  for (auto o : before) {
    if (o.point < 0 || !retained.insert(o.point).second) continue;
    const auto prediction = project(o.point);
    if (!prediction || !(cv::norm(o.pixel - *prediction) <= 1.5)) continue;
    o.right = o.right_y = -1.f;
    o.binding.reset();
    tracked.push_back(o);
  }
}
}  // namespace keyframe
#endif
