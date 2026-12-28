#include <unordered_set>

#include "vi_place_map.h"

namespace keyframe::prior {
namespace {
// Compare two gravity-aligned origins at the current camera, so the size
// of a yaw error does not depend on distance to the survey origin.
double Separation(const CameraPose& a, const CameraPose& b) {
  return (a.translation - b.translation).squaredNorm() +
         (a.rotation - b.rotation).squaredNorm();
}
bool Near(const CameraPose& a, const CameraPose& b, double metres = .15,
          double radians = .07) {
  return (a.translation - b.translation).norm() < metres &&
         Eigen::AngleAxisd(a.rotation.transpose() * b.rotation).angle() <
             radians;
}
}  // namespace

bool IsolatedAmbiguity(PlaceIndex& index, const CameraModel& camera,
                       const Verification& center, const CameraPose& local,
                       const CameraPose& expected, const CheckView& before,
                       const CheckView& after) {
  if (!center.ambiguous || center.fix || !center.alternatives ||
      center.additional_rival || Near(before.local, after.local, .10, .14))
    return false;
  const auto& [a, b] = *center.alternatives;
  const CameraPose* selected = nullptr;
  for (const auto* side : {&before, &after}) {
    if (Near(local, side->local, .10, .14)) return false;
    const auto& rotation = side->local.rotation;
    const auto full = index.Search(camera, side->features, rotation);
    if (!full.fix || full.ambiguous || !full.fix->Strong()) return false;
    const auto& measured = full.fix->map_from_camera;
    const auto first = Compose(GravityAlignment(a, local), side->local);
    const auto second = Compose(GravityAlignment(b, local), side->local);
    const bool choose_a = Near(measured, first, .12, .05);
    if (choose_a == Near(measured, second, .12, .05)) return false;
    const auto* winner = choose_a ? &a : &b;
    if (selected && winner != selected) return false;
    selected = winner;
    // A competing view may have fallen off the shortlist. Project into
    // both places and veto even a smaller but well-constrained second fit.
    ProjectionSupport yes, no;
    const auto primary = index.Track(camera, side->features, rotation,
                                     choose_a ? first : second, &yes);
    const auto rival = index.Track(camera, side->features, rotation,
                                   choose_a ? second : first, &no);
    if (!primary.fix ||
        !Near(primary.fix->map_from_camera, measured, .12, .05) ||
        !yes.covered || !no.covered || rival.fix || no.strong ||
        yes.aligned.size() < 24 || yes.aligned.size() < 3 * no.aligned.size() ||
        !Near(measured, side->expected))
      return false;
  }
  return selected && Near(*selected, expected);
}

// A single repeating wall can supply weak inliers at both places on
// every image. Track *which* 3D IDs repeat in consecutive, independent
// full-image solutions. A matching wall without comparable visibility at
// both locations, or a second viable pose, must remain unresolved.
bool AmbiguityGuard::CheckTracks(const PlaceIndex& index,
                                 const CameraModel& camera,
                                 const Features& features, const CameraPose& oc,
                                 int64_t stamp, const Verification& hit,
                                 const ProjectionSupport& rival) {
  auto& proof = *continuity_;
  const auto& measured = *hit.fix;
  const auto& mc = measured.map_from_camera;
  if (stamp <= proof.last || stamp - proof.last > 1500000000LL ||
      hit.projected || measured.MultiExposure() || measured.inliers < 40 ||
      measured.position_sigma > .04 || measured.median_px > 1.5 ||
      !Near(Compose(proof.alignment, oc), mc, .20, .07) || !rival.covered ||
      rival.pose) {
    continuity_.reset();
    return false;
  }
  ProjectionSupport primary;
  const auto projected =
      index.Track(camera, features, oc.rotation, mc, &primary);
  if (!projected.fix || !primary.covered || primary.aligned.size() < 48 ||
      primary.aligned.size() <= rival.aligned.size()) {
    continuity_.reset();
    return false;
  }
  if (proof.count) {
    const auto shared = [](const auto& previous, const auto& current) {
      const std::unordered_set<uint32_t> ids(previous.begin(), previous.end());
      return std::count_if(current.begin(), current.end(),
                           [&](auto id) { return ids.count(id) != 0; });
    };
    const auto persistent = shared(proof.primary, primary.aligned);
    const auto competing = shared(proof.rival, rival.aligned);
    if (persistent < 16 || competing >= 8 || persistent < 4 * competing) {
      continuity_.reset();
      return false;
    }
  }
  proof.last = stamp;
  proof.alignment = GravityAlignment(mc, oc);
  proof.primary = std::move(primary.aligned);
  proof.rival = rival.aligned;
  if (++proof.count < 3) return false;
  continuity_.reset();
  return (oc.translation - competing_->oc.translation).norm() > .20;
}

void AmbiguityGuard::Check(const PlaceIndex& index, const CameraModel& camera,
                           const Features& features, uint64_t segment,
                           int64_t stamp, const CameraPose& oc,
                           Verification& result,
                           const std::optional<CameraPose>& tracking) {
  if (segment != segment_) {
    segment_ = segment;
    continuity_.reset();
    competing_.reset();
    distinguishing_.reset();
  }
  if (result.ambiguous) {
    continuity_.reset();
    if (result.alternatives) {
      const bool first_conflict = !competing_;
      competing_ =
          Conflict{oc, result.alternatives->first, result.alternatives->second};
      if (first_conflict && tracking && !result.additional_rival) {
        auto& c = *competing_;
        const bool first = Near(*tracking, c.first, .20, .07);
        if (first != Near(*tracking, c.second, .20, .07)) {
          if (!first) std::swap(c.first, c.second);
          auto& proof = continuity_.emplace();
          proof.alignment = GravityAlignment(c.first, oc);
          proof.last = stamp;
        }
      }
    }
    distinguishing_.reset();
    return;
  }
  if (!competing_ || !result.fix) {
    continuity_.reset();
    return;
  }
  const auto& conflict = *competing_;
  auto a = conflict.first;
  auto b = conflict.second;
  // The strongest candidate might correspond to either of the original
  // locations. First use relative VI motion to determine which. Transfer
  // the measured camera pose, not a stale prediction, to the other place.
  const auto predict = [&](const CameraPose& mc) {
    return Compose(GravityAlignment(mc, conflict.oc), oc);
  };
  const auto& current = result.fix->map_from_camera;
  if (Separation(predict(b), current) < Separation(predict(a), current)) {
    continuity_.reset();
    std::swap(a, b);
  }
  const auto other = Compose(GravityAlignment(b, a), current);
  result.alternative_tested = true;
  ProjectionSupport support;
  const auto rival =
      index.Track(camera, features, oc.rotation, other, &support);
  if (rival.fix) {
    // A low rank for the other floor is not evidence against it.
    continuity_.reset();
    competing_ = Conflict{oc, current, rival.fix->map_from_camera};
    distinguishing_.reset();
    result.alternative_found = true;
    result.ambiguous = true;
    result.fix.reset();
    return;
  }
  if (continuity_ &&
      CheckTracks(index, camera, features, oc, stamp, result, support)) {
    competing_.reset();
    distinguishing_.reset();
    result.covisibility_resolved = true;
    return;
  }
  // Sparse coverage often coincides with a doorway. At higher query rates
  // three misses there can happen before the first comparable reference.
  // Only restrict negative evidence in this local area, so the vehicle can
  // still relocalize in an unrelated, mapped area without a second survey.
  const bool nearby =
      std::min((a.translation - current.translation).norm(),
               (b.translation - current.translation).norm()) <= 10.;
  if (support.consistent || (nearby && !support.covered)) {
    distinguishing_.reset();
    result.alternative_inconclusive = true;
    result.awaiting_unique = true;
    result.fix.reset();
    return;
  }
  // A missed projection is weak negative evidence. Require repeated,
  // independent full-map observations with measurable motion before
  // handing an exposure back to the normal multi-frame confirmation.
  if (!result.projected && !result.fix->MultiExposure() &&
      result.fix->ConstrainsPosition()) {
    if (!distinguishing_ || stamp <= distinguishing_->last ||
        stamp - distinguishing_->last > 1500000000LL ||
        Separation(Compose(distinguishing_->mo, oc), current) > .20 * .20)
      distinguishing_ =
          Evidence{oc, GravityAlignment(current, oc), stamp, stamp, 0};
    auto& observations = *distinguishing_;
    observations.last = stamp;
    ++observations.count;
    if (observations.count >= 3 && stamp - observations.first >= 300000000 &&
        Separation(observations.oc, oc) > .20 * .20) {
      competing_.reset();
      continuity_.reset();
      distinguishing_.reset();
      return;
    }
  }
  result.awaiting_unique = true;
  result.fix.reset();
}

}  // namespace keyframe::prior
