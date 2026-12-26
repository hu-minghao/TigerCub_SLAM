#ifndef TIGER_VSLAM_VI_TRANSLATION_RECOVERY_H_
#define TIGER_VSLAM_VI_TRANSLATION_RECOVERY_H_

#include <algorithm>
#include <array>

#include "tiger_vslam/euroc.h"

namespace keyframe {
// Translation magnitude and landmark depth are both uncertain when a
// moving monocular rig recovers. Only the direction of the epipolar plane
// and the gyro rotation constrain this check. Near an epipole abstain.
inline bool ConsistentViRay(const CameraPose& relative, const Vector3& old_ray,
                            const Vector3& new_ray) {
  const Vector3 normal = relative.translation.cross(relative.rotation * old_ray);
  const double n = normal.norm();
  return n < .04 * relative.translation.norm() ||
         std::abs(normal.dot(new_ray)) <= .005 * n;
}

inline bool UseHistoryMotion(bool async_history, bool recovering, double angle) {
  // The live window and its IMU edge have a common linearization. A
  // delayed velocity update in another gauge must not steer optical
  // flow during a healthy turn. The history remains a recovery source.
  return recovering || (!async_history && angle > .1);
}


// Both arguments of each pair are camera-from-map poses. A joint solve
// may shift the local map, so compare the two camera displacements in
// their respective previous camera frames, in metres.
inline bool ConsistentViMotion(const CameraPose& before, const CameraPose& prediction,
                               const CameraPose& after, const CameraPose& fused,
                               double scale) {
  const auto predicted = Compose(prediction, Inverse(before));
  const auto relative = Compose(fused, Inverse(after));
  return scale * (predicted.Center() - relative.Center()).norm() < .02 &&
         Eigen::AngleAxisd(predicted.rotation * relative.rotation.transpose())
                 .angle() < .01;
}

// A two-view monocular point is triangulated with the current pose.
// It can constrain the joint fit, but reprojecting that same point does
// not independently validate the pose. Keep it out of both vote counts.
struct ViVisualSupport {
  size_t checked = 0, inliers = 0, remaining = 0;
  size_t two_view = 0, two_view_inliers = 0;
  size_t mature = 0, mature_inliers = 0;

  void Observe(bool triangulated_now, bool reliable, bool used, bool inlier) {
    if (triangulated_now) {
      ++two_view;
      two_view_inliers += inlier;
      return;
    }
    ++checked;
    inliers += inlier;
    remaining += used;
    mature += reliable;
    mature_inliers += reliable && inlier;
  }

  // The foreground may supply many new pixels but almost no independent
  // constraints on the established scene. Mark the failed fit as sparse,
  // never as an accepted observation. The IMU coverage, recent-fit and
  // blind-time tests must all pass separately.
  bool SparseConflict(int cells, double displacement, double angle, bool coasting) const {
    return checked <= 40 && remaining < 30 && inliers < 30 &&
           displacement < .08 && angle < .15 &&
           (coasting || (checked >= 6 &&
                         (2 * inliers < checked || cells <= 2 || angle < .045)));
  }

  // A declining track set may still pass PnP. Keep the last accepted
  // state if this small set fails the joint inlier test and the fitted
  // motion is near the IMU prediction. This never advances the anchor.
  bool DecliningMonoSupport(double displacement, double angle) const {
    return checked <= 65 && remaining < 45 && inliers < 50 &&
           displacement < .025 && angle < .035;
  }

  // A fresh set of corners can make a failed image look dense. During
  // an already covered outage it must not reset the last good anchor.
  bool WeakRecovery(double displacement, double angle) const {
    return inliers < 60 && displacement < .08 && angle < .08;
  }
};

// A retry is a new joint solve from the last accepted state. These
// conditions never admit the rejected pose or change the final pixel gate.
enum class ViRetry { kNone, kRefit, kReanchor };

struct ViRetryLimits {
  bool refit = false;
  bool reanchor = false;
  bool extended = false;
  bool mono_refit = false;

  // Bound the measured disagreement with IMU propagation before looking
  // at the solution. Only stereo provides independent metric depths.
  static ViRetryLimits ForMotion(bool mono, double dt, double distance, double angle,
                                 bool covered_bridge = false,
                                 bool allow_mono_refit = false) {
    if (!(dt > 0 && distance >= 0 && angle >= 0)) return {};
    const bool bridge = !mono && covered_bridge && dt <= .5 &&
                        distance < .06 && angle < .04;
    return {dt < .201 && distance < .045 && angle < .028,
            bridge || (!mono && dt < .25 && distance < .05 && angle < .035),
            bridge && dt >= .25,
            mono && allow_mono_refit && dt <= .5 && distance < .075 && angle < .055};
  }
  bool Eligible() const { return refit || reanchor || mono_refit; }
  ViRetry Decide(const ViVisualSupport& votes, int cells, bool spread,
                 double displacement, double angle, bool bridging) const {
    // A fresh fit can omit the rejected pixels. Monocular depth does
    // not independently constrain metric scale, so retain the window.
    if (mono_refit && votes.mature_inliers >= 15 && votes.remaining >= 15 &&
        3 * votes.inliers >= 2 * votes.checked && displacement < .025 &&
        angle < .03 && cells >= 2)
      return ViRetry::kRefit;
    // More mature, widely distributed points can justify a second
    // fit even if a large moving object dominated one image region.
    if (mono_refit && votes.mature_inliers >= 36 && votes.remaining >= 30 &&
        cells >= 3 && spread && 5 * votes.inliers >= 3 * votes.checked &&
        displacement < .025 && angle < .022)
      return ViRetry::kRefit;
    if (extended && !(bridging && votes.mature_inliers >= 15 &&
                      votes.remaining >= 15 && 4 * votes.inliers >= 3 * votes.checked &&
                      displacement < .02 && angle < .025 && cells >= 2))
      return ViRetry::kNone;
    const bool supported = refit && votes.remaining >= 10 && votes.mature_inliers >= 10 &&
        3 * votes.inliers >= 2 * votes.checked && displacement < .025 && angle < .022 &&
        (cells >= 2 || (spread && votes.mature_inliers >= 16));
    const bool stereo = reanchor && votes.mature_inliers >= 12 &&
        5 * votes.inliers >= 3 * votes.checked && displacement < .04 && angle < .04 &&
        (cells >= 2 || (spread && votes.mature_inliers >= 18));
    if (stereo && (!supported || bridging)) return ViRetry::kReanchor;
    return supported ? ViRetry::kRefit : ViRetry::kNone;
  }
};

// Reject spatially concentrated consensus (for example a moving object).
// Only mature landmarks that survived the joint reprojection gate count.
class ViInlierCoverage {
 public:
  ViInlierCoverage(int width, int height)
      : width_(width), height_(height), left_(width), top_(height) {}
  void Add(const cv::Point2f& p) {
    if (!(p.x >= 0. && p.y >= 0. && p.x < width_ && p.y < height_)) return;
    left_ = std::min(left_, p.x);
    right_ = std::max(right_, p.x);
    top_ = std::min(top_, p.y);
    bottom_ = std::max(bottom_, p.y);
    const int col = static_cast<int>(4. * p.x / width_);
    const int row = static_cast<int>(3. * p.y / height_);
    if (++counts_[row * 4 + col] == 3) {
      ++covered_;
      if (!column_[col]) ++columns_;
      if (!row_[row]) ++rows_;
      column_[col] = row_[row] = true;
    }
  }
  int cells() const { return covered_; }
  // A patch can be well distributed within one cell of the 4 x 3 grid.
  // Use the span only to request another fit, never to accept an update.
  bool SpansArea() const {
    return right_ - left_ >= width_ / 12. && bottom_ - top_ >= height_ * (45. / 768.);
  }
  bool SupportsUpdate(size_t inliers, size_t checked, size_t remaining,
                      double displacement, double angle, bool consistent) const {
    if (!consistent || remaining < 40 || inliers < 60 ||
        2 * inliers <= checked || covered_ < 3 || columns_ < 2 || rows_ < 2)
      return false;
    // As the old features leave the field of view, a joint map update
    // may move the previous and current poses together. The motion gate
    // still uses their relative transform (2 cm, 0.01 rad). Require a
    // supermajority to tolerate that larger shift in the map frame.
    if (3 * inliers >= 2 * checked)
      return displacement < .04 && angle < .02;
    return covered_ >= 6 && columns_ >= 3 && displacement < .02 && angle < .01;
  }
  // A disagreement in the absolute map position can rule out a visual
  // commit without disproving the last accepted IMU state. Once coasting,
  // the last accepted state remains the reference for the blind deadline.
  bool SupportsCoast(size_t inliers, size_t checked, double displacement,
                     double angle, bool consistent, bool coasting) const {
    return (consistent || coasting) && displacement < .06 && angle < .03 &&
           inliers >= 40 && 2 * inliers > checked &&
           covered_ >= 3 && columns_ >= 2 && rows_ >= 2;
  }

 private:
  int width_, height_;
  float left_, top_, right_ = 0, bottom_ = 0;
  int covered_ = 0, columns_ = 0, rows_ = 0;
  std::array<int, 12> counts_{};
  std::array<bool, 4> column_{};
  std::array<bool, 3> row_{};
};

constexpr size_t kDenseViTracks = 60;

// Even many distant monocular landmarks can give weak translation. A
// short IMU prediction corroborated by constant motion can trigger a
// joint pixel/inertial fit, without replacing a well-supported PnP pose.
inline bool DenseViTranslationConflict(const StereoFrame& frame,
                                       const CameraPose& prediction,
                                       double scale) {
  return frame.observations.size() >= kDenseViTracks &&
         scale * (frame.pose.Center() - prediction.Center()).norm() > .1 &&
         Eigen::AngleAxisd(frame.pose.rotation * prediction.rotation.transpose())
                 .angle() < .03;
}

// Sparse, distant landmarks can admit a large PnP translation with a small
// rotation error. Test a second hypothesis against the measured pixels before
// seeding stereo points. The normal VI acceptance gates still apply.
template <class Inlier>
bool RecoverViTranslation(StereoFrame& frame, const CameraPose& prediction,
                          double scale, Inlier inlier) {
  const auto count = frame.observations.size();
  if (frame.status == "relocalized" || count < 12 || count >= kDenseViTracks ||
      scale * (frame.pose.Center() - prediction.Center()).norm() <= .1 ||
      Eigen::AngleAxisd(frame.pose.rotation * prediction.rotation.transpose())
              .angle() >= .05)
    return false;
  std::vector<Observation> consistent;
  consistent.reserve(count);
  for (const auto& obs : frame.observations)
    if (inlier(prediction, obs)) consistent.push_back(obs);
  if (consistent.size() < 12 || 3 * consistent.size() < 2 * count) return false;
  frame.pose = prediction;
  frame.observations = std::move(consistent);
  return true;
}
}  // namespace keyframe
#endif
