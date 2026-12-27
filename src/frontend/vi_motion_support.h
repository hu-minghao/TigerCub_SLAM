#ifndef TIGER_VSLAM_VI_MOTION_SUPPORT_H_
#define TIGER_VSLAM_VI_MOTION_SUPPORT_H_

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/euroc.h"
#include "tiger_vslam/temporal_recovery.h"

namespace keyframe {
class StereoCameraRig;

// A shutter model corrects exposure times. Geometric screening only
// requires a calibrated working camera and a valid inertial prediction.
inline bool UseViMotionChecks(const StereoConfig& config) {
  return config.track_outliers && config.online_vislam &&
         (config.vehicle_motion || (config.image_mode == StereoImageMode::kRawModel &&
                                    config.rolling_shutter.value_or(false)));
}

// All calls here operate on measured pixels in the working camera.
// A prediction can screen a match. It never supplies a new observation.
inline int MotionCell(cv::Point2f p, cv::Size size, int side) {
  const int x = std::clamp(int(side * p.x / size.width), 0, side - 1);
  const int y = std::clamp(int(side * p.y / size.height), 0, side - 1);
  return side * y + x;
}

// A textured surface can match the camera for a few exposures and then
// accelerate. Limit new tracks per cell, leaving existing tracks intact.
// If the scene itself is sparse or concentrated, keep the original supply.
template <class T, class Pixel>
void LimitNewTracks(cv::Size size, const std::vector<Observation>& mapped,
                    const std::vector<MonoCandidate>& pending,
                    std::vector<T>& candidates, const Pixel& pixel,
                    const cv::Mat& mask = {}) {
  if (candidates.size() < 5 || size.width <= 0 || size.height <= 0) return;
  // The mask already removes unusable image regions. Keep a comparable
  // total feature budget for the remaining area, at most twice the density.
  int quota = 4;
  if (!mask.empty() && mask.size() == size && mask.type() == CV_8UC1) {
    const auto valid = cv::countNonZero(mask);
    if (valid > 0) quota = cvRound(std::min(8., 4. * mask.total() / valid));
  }
  std::array<int, 64> counts = {};
  const auto bin = [&](cv::Point2f p) { return MotionCell(p, size, 8); };
  for (const auto& o : mapped) ++counts[bin(o.pixel)];
  for (const auto& p : pending) ++counts[bin(p.pixel)];
  std::vector<bool> keep;
  keep.reserve(candidates.size());
  for (const auto& c : candidates) keep.push_back(counts[bin(pixel(c))]++ < quota);
  size_t distributed = 0;
  for (int count : counts) distributed += std::min(4, count);
  if (distributed < 48) return;
  size_t n = 0;
  for (size_t i = 0; i < candidates.size(); ++i) {
    if (!keep[i]) continue;
    if (n != i) candidates[n] = std::move(candidates[i]);
    ++n;
  }
  candidates.resize(n);
}

size_t VerifyStereoMotion(const StereoCameraRig& rig,
                          const CameraPose& previous_from_current,
                          const cv::Mat& previous, const cv::Mat& current,
                          const cv::Mat& previous_mask, size_t tracked,
                          std::vector<StereoSeed>& seeds);

inline constexpr size_t kStableStereoTracks = 30;

// Skip an optional second search only when enough measured stereo pixels
// verify the motion across the field of view. Pose fitting remains visual.
template <class Check>
bool StableStereoSupport(const std::vector<Observation>& tracked, cv::Size size,
                         const Check& inlier) {
  if (tracked.size() < kStableStereoTracks || size.width <= 0 || size.height <= 0)
    return false;
  std::bitset<16> cells;
  size_t good = 0;
  for (const auto& o : tracked) {
    if (!(o.right >= 0) || !std::isfinite(o.pixel.x) || !std::isfinite(o.pixel.y) ||
        !inlier(o))
      continue;
    cells.set(MotionCell(o.pixel, size, 4));
    ++good;
  }
  return cells.count() >= 6 && 5 * good >= 4 * tracked.size();
}

// Screen gross flow conflicts *before* a coherent moving object can win
// PnP. Never treat the IMU prediction as an observation. The retained
// pixels still go through stereo, pose estimation and the VI inlier gate.
template <class Projection>
size_t ScreenPredictedFlow(std::vector<Observation>& tracked, cv::Size size,
                           const Projection& project, bool* supported = nullptr) {
  if (supported) *supported = false;
  if (tracked.size() < 30 || size.width <= 0 || size.height <= 0) return 0;
  std::vector<bool> conflict(tracked.size());
  size_t good = 0, bad = 0;
  std::bitset<16> cells;
  for (size_t i = 0; i < tracked.size(); ++i) {
    const auto& o = tracked[i];
    const auto predicted = project(o.point);
    if (!predicted) continue;
    const auto d = o.pixel - *predicted;
    const double squared = d.dot(d);
    // A narrow inlier threshold establishes the motion. Use twice that
    // radius for rejection to tolerate uncertain depth and rolling motion.
    if (squared <= 2.5 * 2.5) {
      ++good;
      cells.set(MotionCell(o.pixel, size, 4));
    } else if (squared > 5. * 5.) {
      conflict[i] = true;
      ++bad;
    }
  }
  if (good < 24 || cells.count() < 6) return 0;
  if (supported) *supported = true;
  if (bad < 6) return 0;
  size_t n = 0;
  for (size_t i = 0; i < tracked.size(); ++i) {
    if (conflict[i]) continue;
    if (n != i) tracked[n] = std::move(tracked[i]);
    ++n;
  }
  tracked.resize(n);
  return bad;
}

// Before a candidate has depth, require only a positive-depth epipolar
// direction. The reference and measured bearings are unit vectors.
inline bool ViCandidateConsistent(const CameraPose& previous_to_current,
                                  const Vector3& before, const Vector3& after) {
  const auto& t = previous_to_current.translation;
  const Vector3 axis = previous_to_current.rotation * before;
  const Vector3 normal = t.cross(axis);
  const double n = normal.norm();
  if (n <= .04 * t.norm()) return true;
  const Vector3 tangent = t - axis.dot(t) * axis;
  return std::abs(normal.dot(after)) <= .01 * n && tangent.dot(after) >= -.01 * n;
}

inline bool ConsistentRecoveryPixel(bool independent, const Eigen::Vector2d& projected,
                                    cv::Point2f measured) {
  // The ordinary search allows substantial error in the initial pose.
  // With a covered VI increment use a looser gate than the native 2.5 px
  // post-fit check while excluding clearly incompatible foreground flow.
  const double radius = independent ? 4. : 40.;
  return (projected - Eigen::Vector2d(measured.x, measured.y)).norm() <= radius;
}

// Prefer an earlier visual pose over the adjacent image when both are
// recent. Bound the view change for the single-level patch verification.
inline std::optional<CameraPose> OlderSeedMotion(
    const StereoFrame& frame, const StereoFrame* host, int64_t image_ns,
    const CameraPose& prediction) {
  if (!host || host->timestamp != image_ns || host->observations.empty() ||
      host->status == "imu_bridge" || host->status == "imu_supported" ||
      !ValidTemporalHost(frame, host->id, image_ns) ||
      frame.timestamp - image_ns > 160000000LL)
    return {};
  const auto relative = Compose(host->pose, Inverse(prediction));
  if (!(relative.translation.norm() <= .25) ||
      !(Eigen::AngleAxisd(relative.rotation).angle() <= .16))
    return {};
  return relative;
}

}  // namespace keyframe
#endif
