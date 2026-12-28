#include <Eigen/Cholesky>
#include <algorithm>
#include <bitset>
#include <cmath>
#include <unordered_set>

#include "vi_place_map.h"

namespace keyframe::prior {
namespace {
double DeltaSeconds(int64_t a, int64_t b) {
  return static_cast<double>(a - b) * 1.e-9;
}

CameraPose Alignment(const Anchor& a) {
  return GravityAlignment(a.fix.map_from_camera, a.odom_from_camera);
}

// The L3 metric fit used earlier exposures. The fusion residuals see
// only the held-out pixels, which may have weak depth. Limit their update
// around the validated fit without adding overlapping BA pixels again.
bool WithinSubmapFit(const Anchor& a, const Vector3& position, double yaw) {
  if (!a.fix.submap) return true;
  const double radius = std::clamp(2. * a.fix.position_sigma, .03, .10);
  const auto& measured = a.fix.map_from_camera;
  return (position - measured.translation).norm() <= radius &&
         std::abs(Yaw(Heading(yaw) * a.odom_from_camera.rotation *
                      measured.rotation.transpose())) <= .02;
}

bool Compatible(const CameraPose& mo, const Anchor& anchor, double tolerance) {
  const CameraPose predicted = Compose(mo, anchor.odom_from_camera);
  const auto& measured = anchor.fix.map_from_camera;
  return (predicted.translation - measured.translation).norm() < tolerance &&
         std::abs(Yaw(measured.rotation * predicted.rotation.transpose())) <
             .085;
}

// One neighbouring map view can corroborate a rejected motion update only
// through the *same* landmarks measured in both images. Compare their actual
// pixels with the old prediction. A well-populated but disjoint region, a
// repeated descriptor or a reported covariance alone cannot move the fit.
bool LinkedCorrection(const CameraModel& camera, const CameraPose& mo,
                      const Anchor& previous, const Anchor& current) {
  const auto dense = [](const Fix& f) {
    return !f.MultiExposure() && f.Strong() && f.inliers >= 80 &&
           f.cells >= 8 && f.position_sigma <= .01 && f.tilt_rad < .025;
  };
  const double dt = DeltaSeconds(current.stamp, previous.stamp);
  if (dt < .15 || dt > 1.5 || !dense(previous.fix) || !dense(current.fix) ||
      !Compatible(mo, current, .20) ||
      !Compatible(Alignment(previous), current, .20))
    return false;
  const auto expected = Compose(mo, current.odom_from_camera);
  const auto& measured = current.fix.map_from_camera;
  if (Eigen::AngleAxisd(measured.rotation * expected.rotation.transpose())
              .angle() >= .035 ||
      (current.odom_from_camera.translation -
       previous.odom_from_camera.translation)
              .norm() < .08)
    return false;
  const auto prior_cm = Inverse(previous.fix.map_from_camera);
  const auto old_cm = Inverse(expected);
  const auto updated_cm = Inverse(measured);
  int better = 0, worse = 0;
  std::bitset<16> cells;
  std::unordered_set<uint32_t> common;
  for (const auto& p : current.fix.pixels) {
    const auto& earlier = previous.fix.pixels;
    const auto q =
        std::find_if(earlier.begin(), earlier.end(),
                     [&](const auto& v) { return p.landmark == v.landmark; });
    if (q == earlier.end() || p.point != q->point) continue;
    Eigen::Vector2d last, predicted, measured_pixel;
    if (!camera.project(prior_cm.Transform(p.point), last) ||
        !camera.project(old_cm.Transform(p.point), predicted) ||
        !camera.project(updated_cm.Transform(p.point), measured_pixel) ||
        (last - q->pixel).squaredNorm() > 9. ||
        (measured_pixel - p.pixel).squaredNorm() > 9. ||
        !common.insert(p.landmark).second)
      continue;
    // A distant ray nearly invariant to the proposed correction is
    // neutral. Count it for coverage but not as a vote for either pose.
    const double gain =
        (predicted - p.pixel).norm() - (measured_pixel - p.pixel).norm();
    if (gain < -1.) ++worse;
    if (gain <= 1.) continue;
    ++better;
    const int col = std::clamp(int(p.pixel.x() * 4 / camera.width()), 0, 3);
    const int row = std::clamp(int(p.pixel.y() * 4 / camera.height()), 0, 3);
    cells.set(4 * row + col);
  }
  return common.size() >= 12 && better >= 8 && better >= 3 * worse &&
         2 * better >= static_cast<int>(common.size()) && cells.count() >= 4;
}

// A fixed map-from-odometry transform is only a local approximation. When
// relative VI motion drifts, a long fit lags behind the measurements and
// eventually rejects even correct map observations. Shorten only the fit,
// never the evidence retained for the final graph or the innovation gate.
size_t FitStart(const std::vector<Anchor>& history) {
  const size_t n = history.size();
  if (n < 3) return 0;
  const auto& a = history[n - 2];
  const auto& b = history[n - 1];
  const auto reliable = [](const Fix& f) {
    return !f.MultiExposure() && f.inliers >= 40 && f.cells >= 7 &&
           f.position_sigma < .025 && f.tilt_rad < .035 && f.median_px < 1.7;
  };
  if (!reliable(a.fix) || !reliable(b.fix) || !Compatible(Alignment(a), b, .09))
    return 0;
  // A new location proposal without shared static landmarks cannot cause
  // the history to be dropped. Each fix has at most 96 distinct point IDs.
  int common = 0;
  for (const auto& p : a.fix.pixels) {
    if (std::any_of(b.fix.pixels.begin(), b.fix.pixels.end(),
                    [&](const auto& q) { return p.landmark == q.landmark; }) &&
        ++common >= 8)
      break;
  }
  if (common < 8) return 0;
  for (size_t end = n - 2; end > 0; --end) {
    const auto& old = history[end - 1];
    const auto transform = Alignment(old);
    const auto innovation = [&](const Anchor& measurement) -> Vector3 {
      return measurement.fix.map_from_camera.translation -
             transform.Transform(measurement.odom_from_camera.translation);
    };
    const Vector3 da = innovation(a), db = innovation(b);
    const double sigma = old.fix.position_sigma +
                         std::max(a.fix.position_sigma, b.fix.position_sigma);
    const double tolerance = .025 + 2. * sigma;
    if (da.norm() > tolerance && db.norm() > tolerance &&
        da.dot(db) > .5 * da.norm() * db.norm())
      return end;
  }
  return 0;
}
}  // namespace

bool Fusion::Alive(int64_t stamp, const Vector3& centre) const {
  if (!map_from_odom_ || recent_.empty()) return false;
  const auto& a = recent_.back();
  return stamp >= a.stamp && DeltaSeconds(stamp, a.stamp) <= 3. &&
         (centre - a.odom_from_camera.translation).norm() <= 10.;
}

void Fusion::ResetSegment() {
  map_from_odom_.reset();
  proposed_.reset();
  latest_.reset();
  recent_.clear();
  previous_confirmed_ += confirmed_.size();
  confirmed_.clear();
}

void Fusion::CancelPending() {
  proposed_.reset();
  if (!map_from_odom_) recent_.clear();
}

bool Fusion::ConfirmChange(const Anchor& a) {
  // An asynchronous observation can arrive while local VI is distributing
  // its own position correction. A distant, weakly constrained view must
  // not add a second large shift on its own. Sequence fixes already have
  // an independent, held-out exposure.
  if (!a.fix.MultiExposure() && a.fix.position_sigma > .025 &&
      !Compatible(*map_from_odom_, a, .08)) {
    if (!proposed_ || DeltaSeconds(a.stamp, proposed_->stamp) > 1.5 ||
        !Compatible(proposed_->transform, a, .04)) {
      proposed_ = ProposedChange{a.stamp, Alignment(a)};
      return false;
    }
    if (DeltaSeconds(a.stamp, proposed_->stamp) < .15) return false;
  }
  proposed_.reset();
  return true;
}

bool Fusion::Observe(Anchor a) {
  if (latest_ && a.stamp <= *latest_) return false;
  latest_ = a.stamp;
  if (map_from_odom_ && !Alive(a.stamp, a.odom_from_camera.translation)) {
    map_from_odom_.reset();
    proposed_.reset();
    recent_.clear();
  }
  const bool locked = map_from_odom_.has_value();
  bool linked = false;
  if (!recent_.empty()) {
    const auto& last = recent_.back();
    const double motion =
        (a.odom_from_camera.translation - last.odom_from_camera.translation)
            .norm();
    const double limit =
        .12 + .035 * motion +
        std::min(.12, 2. * (last.fix.position_sigma + a.fix.position_sigma));
    if (locked) {
      // Leave the ordinary innovation gate alone. A bounded residual can
      // separately be checked against the preceding exposure's pixels.
      if (!Compatible(*map_from_odom_, a, limit)) {
        proposed_.reset();
        linked = LinkedCorrection(camera_, *map_from_odom_, last, a);
        if (!linked) return false;
      }
      if (!ConfirmChange(a)) return false;
    } else if (DeltaSeconds(a.stamp, last.stamp) > 1.5 ||
               !Compatible(Alignment(recent_.front()), a, limit))
      recent_.clear();
  }
  recent_.push_back(std::move(a));
  if (!locked) {
    const auto& current = recent_.back();
    const auto& first = recent_.front();
    if (DeltaSeconds(current.stamp, first.stamp) < .15) return false;
    const bool baseline =
        (current.odom_from_camera.translation -
         first.odom_from_camera.translation)
                .norm() > .03 ||
        (current.odom_from_camera.rotation - first.odom_from_camera.rotation)
                .norm() > .07;
    // A weak view may propose an alignment, but another weak view may
    // not establish it, regardless of how many distant pixels agree.
    if (!current.fix.ConstrainsPosition() ||
        (!baseline && (recent_.size() < 3 || current.fix.inliers < 40 ||
                       current.fix.cells < 7))) {
      if (recent_.size() > 3) recent_.erase(recent_.begin());
      return false;
    }
  }
  while (recent_.size() > 6 ||
         DeltaSeconds(recent_.back().stamp, recent_.front().stamp) > 2.)
    recent_.erase(recent_.begin());
  const auto& current = recent_.back();
  const auto solution = Fit(linked);
  if (!Compatible(solution, current, linked ? .03 : .20) ||
      (current.fix.submap &&
       !WithinSubmapFit(
           current, solution.Transform(current.odom_from_camera.translation),
           Yaw(solution.rotation)))) {
    recent_.pop_back();
    return false;
  }
  if (linked) {
    // Refresh only the local fit. Historical graph anchors remain intact.
    recent_.erase(recent_.begin(), recent_.end() - 1);
    ++linked_corrections_;
  }
  map_from_odom_ = solution;
  if (!locked) ++epoch_;
  // Only confirmed exposures may constrain a future commit. Keep a compact
  // pose measurement, not the complete per-pixel tracking window.
  const size_t start = locked ? recent_.size() - 1 : 0;
  for (size_t i = start; i < recent_.size(); ++i) {
    const auto& r = recent_[i];
    confirmed_.push_back(r);
    std::vector<Correspondence>().swap(confirmed_.back().fix.pixels);
  }
  return true;
}

CameraPose Fusion::Fit(bool current_only) const {
  // Estimate the position of the latest odometry centre instead of the
  // translation of a potentially kilometre-distant map origin.
  const auto& last = recent_.back();
  const size_t start = current_only ? recent_.size() - 1 : FitStart(recent_);
  const Vector3 pivot = last.odom_from_camera.translation;
  Vector3 position = Vector3::Zero();
  Eigen::Vector2d heading = Eigen::Vector2d::Zero();
  double total = 0.;
  const auto weight = [&](const Anchor& a) {
    return std::exp(-DeltaSeconds(last.stamp, a.stamp) / .9) *
           std::clamp(a.fix.inliers / 80., .25, 1.) /
           (1. + 50. * a.fix.position_sigma);
  };
  for (size_t i = start; i < recent_.size(); ++i) {
    const auto& a = recent_[i];
    const auto mo = Alignment(a);
    const double w = weight(a);
    position += w * mo.Transform(pivot);
    heading += w * mo.rotation.col(0).head<2>();
    total += w;
  }
  position /= total;
  double yaw = std::atan2(heading.y(), heading.x());
  // PnP is initialization and gating only. Fit a 4-DoF correction directly
  // to the old landmarks' measured pixels and the frozen relative VI motion.
  // Cap per-image information because nearby pixels share map and pose error.
  for (int iteration = 0; iteration < 4; ++iteration) {
    Eigen::Matrix4d h = Eigen::Matrix4d::Zero();
    Eigen::Vector4d b = Eigen::Vector4d::Zero();
    const Matrix3 om = Heading(-yaw);
    for (size_t i = start; i < recent_.size(); ++i) {
      const auto& a = recent_[i];
      const auto& oc = a.odom_from_camera;
      const Matrix3 co = oc.rotation.transpose();
      const double w = weight(a) / std::max<size_t>(1, a.fix.pixels.size());
      for (const auto& m : a.fix.pixels) {
        const Vector3 d = m.point - position;
        const Vector3 p = co * (om * d + pivot - oc.translation);
        Eigen::Matrix<double, 2, 3> j;
        Eigen::Vector2d prediction;
        if (!camera_.ProjectWithJacobian(p, prediction, j)) continue;
        const Eigen::Vector2d error = prediction - m.pixel;
        if (error.squaredNorm() > 36.) continue;
        Eigen::Matrix<double, 2, 4> a2;
        a2.leftCols<3>() = -j * co * om;
        a2.col(3) = a2.leftCols<3>() * Vector3::UnitZ().cross(d);
        const double robust = w / (1. + error.squaredNorm() / 4.);
        h.noalias() += robust * a2.transpose() * a2;
        b.noalias() += robust * a2.transpose() * error;
      }
    }
    if (h.diagonal().minCoeff() < 1.e-5) break;
    const Eigen::Vector4d step = h.ldlt().solve(-b);
    if (!step.allFinite() || step.head<3>().norm() > .07 ||
        std::abs(step[3]) > .03)
      break;
    if (!WithinSubmapFit(last, position + step.head<3>(), yaw + step[3])) break;
    position += step.head<3>();
    yaw += step[3];
    if (step.norm() < 1.e-6) break;
  }
  const Matrix3 mo = Heading(yaw);
  return {mo, position - mo * pivot};
}

PriorMapPose Fusion::Estimate(int64_t stamp, const CameraPose& ob) const {
  PriorMapPose pose;
  pose.timestamp_ns = stamp;
  pose.epoch = epoch_;
  if (recent_.empty()) return pose;
  pose.last_constraint_ns = recent_.back().stamp;
  pose.inliers = recent_.back().fix.inliers;
  const double age = DeltaSeconds(stamp, pose.last_constraint_ns);
  if (!map_from_odom_) {
    if (age <= 1.5) pose.state = PriorMapPose::State::kConfirming;
  } else if (Alive(stamp, ob.translation)) {
    pose.state = stamp - pose.last_constraint_ns > coast_after_
                     ? PriorMapPose::State::kCoasting
                     : PriorMapPose::State::kTracking;
    pose.map_from_odom = *map_from_odom_;
    pose.map_from_body = Compose(*map_from_odom_, ob);
  } else
    pose.state = PriorMapPose::State::kExpired;
  return pose;
}

}  // namespace keyframe::prior
