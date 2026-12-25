#include "vislam_revisit_registration.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <unordered_set>

namespace keyframe::inertial {
namespace {
using View = RevisitRegistration::View;
using Proposal = RevisitRegistration::Proposal;
constexpr int64_t kSeparation = 8000000000LL;
constexpr int64_t kMaxAge = 2000000000LL;
constexpr size_t kHosts = 220;
constexpr size_t kPairs = 5;

View InMap(const StereoFrame& local, const Vector3& origin) {
  View v{local.id, local.timestamp, local.pose};
  v.camera_from_map.translation -= local.pose.rotation * origin;
  return v;
}
bool Separated(const View& a, const View& b, double distance, double angle) {
  const auto& x = a.camera_from_map;
  const auto& y = b.camera_from_map;
  return (x.Center() - y.Center()).norm() > distance ||
         (x.rotation - y.rotation).norm() > angle;
}
bool Independent(const View& a, const View& b) {
  return a.id != b.id && std::abs(a.stamp - b.stamp) > 180000000 &&
         Separated(a, b, .03, .03);
}
bool Agree(const Proposal& a, const Proposal& b) {
  return (a.correction - b.correction).norm() < .055 &&
         Independent(a.host, b.host) && Independent(a.target, b.target);
}
}  // namespace

bool RevisitRegistration::Ready(int64_t stamp) const {
  return !last_ || stamp - *last_ >= 3000000000LL;
}

std::optional<Vector3> RevisitRegistration::SearchSeed(const View& next) const {
  // With only two independent agreements, the offset may guide a search,
  // but cannot change the map or the propagated state. A third pair must
  // still pass the full geometric and independent-landmark checks.
  if (!Ready(next.stamp) || recent_.empty() ||
      next.stamp <= recent_.back().target.stamp)
    return {};
  for (auto i = recent_.rbegin(); i != recent_.rend(); ++i) {
    if (next.stamp - i->target.stamp > kMaxAge) break;
    if (!Independent(next, i->target)) continue;
    for (auto j = std::next(i); j != recent_.rend(); ++j) {
      if (next.stamp - j->target.stamp > kMaxAge) break;
      if (!Independent(next, j->target) || !Agree(*i, *j)) continue;
      Vector3 seed = .5 * (i->correction + j->correction);
      if (seed.norm() > .10) return seed;
    }
  }
  return {};
}

std::optional<Vector3> RevisitRegistration::RecheckSeed(int64_t since) const {
  const Proposal* best = nullptr;
  for (const auto& p : recent_) {
    if (p.target.stamp < since || p.correction.norm() < .10) continue;
    if (!best || p.landmarks.size() > best->landmarks.size()) best = &p;
  }
  if (!best) return {};
  return best->correction;
}

RevisitRegistration RevisitRegistration::WithoutProposals() const {
  auto trial = *this;
  trial.recent_.clear();
  return trial;
}

bool RevisitRegistration::Add(Proposal proposal) {
  const auto stamp = proposal.target.stamp;
  if (!Ready(stamp) || stamp - proposal.host.stamp < kSeparation ||
      proposal.landmarks.size() < 5 || !proposal.correction.allFinite() ||
      proposal.correction.norm() > kRevisitSeedM ||
      (!recent_.empty() && stamp < recent_.back().target.stamp))
    return false;
  while (!recent_.empty() && stamp - recent_.front().target.stamp > kMaxAge)
    recent_.pop_front();
  for (auto i = recent_.begin(); i != recent_.end(); ++i) {
    if (!Agree(proposal, *i)) continue;
    for (auto j = std::next(i); j != recent_.end(); ++j) {
      if (!Agree(proposal, *j) || !Agree(*i, *j)) continue;
      const Vector3 delta =
          (proposal.correction + i->correction + j->correction) / 3.;
      if (delta.norm() < .025) continue;
      // Neighbouring hosts may see the very same landmarks. Count each
      // track once even if it survived all three patch searches.
      std::unordered_set<int> unique;
      const std::array<const Proposal*, 3> group{{&proposal, &*i, &*j}};
      for (const auto* p : group)
        unique.insert(p->landmarks.begin(), p->landmarks.end());
      // A coarse match outside the normal basin may only seed the
      // bounded recheck below. Reacquire three independent pairs from
      // scratch with at least 15 distinct points before moving the map.
      const bool extended = std::any_of(group.begin(), group.end(), [](auto p) {
        return p->correction.norm() > kDirectRevisitM;
      });
      if (unique.size() < (extended ? 15u : 10u)) continue;
      if (extended && !std::all_of(group.begin(), group.end(), [](auto p) {
            return p->rechecked;
          }))
        continue;
      refit_limit_ = extended ? kRevisitSeedM : kDirectRevisitM;
      for (size_t k = 0; k < group.size(); ++k) {
        const auto& p = *group[k];
        anchors_[k] = {p.target.id,
                       p.target.camera_from_map.Center() + p.correction};
      }
      last_ = stamp;
      ++confirmations_;
      support_ = unique.size();
      recent_.clear();
      return true;
    }
  }
  // At most two target images per solve, each with up to five proposals.
  if (recent_.size() >= 64) recent_.pop_front();
  recent_.push_back(std::move(proposal));
  return false;
}

void RevisitRegistration::Refit(const std::vector<StereoFrame>& local) {
  if (!last_) return;
  Vector3 offset = Vector3::Zero();
  size_t n = 0;
  for (const auto& frame : local) {
    for (const auto& a : anchors_) {
      if (a.id != frame.id) continue;
      offset += a.center - frame.pose.Center();
      ++n;
    }
  }
  // The very same exposures can move when the window refines scale. Fit
  // an absolute translation again, never accumulate the old correction.
  if (!n) return;
  offset /= n;
  if ((offset - origin_).norm() <= refit_limit_) origin_ = offset;
}

void RevisitRegistration::Advance(double dt) {
  if (!(dt > 0.)) return;
  const Vector3 error = origin_ - applied_;
  const double distance = error.norm();
  if (distance == 0.) return;
  // This changes just the published origin. The propagated motion and
  // world velocity are always those of the same causal inertial state.
  const double limit = std::min(.08, distance / 1.2) * std::min(dt, .05);
  applied_ += error * (limit / distance);
}

void WideHistory::Remember(const ViewProjection& camera,
                           const std::vector<StereoFrame>& local,
                           const std::vector<Landmark>& points,
                           const std::vector<int>& ids) {
  // Two exposures were added since the previous solve. Keep only those
  // with a distinct viewpoint and triangulated depth at the far boundary.
  for (size_t k = 0; k < 2; ++k) {
    const auto& f = local[k];
    const auto v = InMap(f, registration.Origin());
    if (!hosts_.empty()) {
      const auto& last = hosts_.back().view;
      if (v.stamp <= last.stamp ||
          (v.stamp - last.stamp < 800000000 && !Separated(v, last, .20, .14)))
        continue;
    }
    const Vector3 center = f.pose.Center();
    std::vector<bool> eligible(points.size());
    for (const auto& o : f.observations) {
      const auto& p = points[o.point].position;
      if (o.weight >= .45 && camera.Error(f.pose.Transform(p), o.pixel) <= 1.3)
        eligible[o.point] = true;
    }
    std::vector<bool> depth(points.size());
    for (const auto& other : local) {
      if (other.id == f.id) continue;
      const Vector3 far = other.pose.Center();
      for (const auto& o : other.observations) {
        if (!eligible[o.point] || depth[o.point] || o.weight < .4) continue;
        const auto& x = points[o.point].position;
        if ((x - center)
                    .normalized()
                    .cross((x - far).normalized())
                    .squaredNorm() >= .015 * .015 &&
            camera.Error(other.pose.Transform(x), o.pixel) <= 1.6)
          depth[o.point] = true;
      }
    }
    Host host;
    host.view = v;
    for (const auto& o : f.observations) {
      if (!depth[o.point]) continue;
      depth[o.point] = false;
      host.pixels.push_back({static_cast<int>(host.points.size()), o.pixel});
      host.points.push_back(points[o.point]);
      host.points.back().position += registration.Origin();
      host.ids.push_back(ids.at(o.point));
    }
    if (host.points.size() < 12) continue;
    if (hosts_.size() == kHosts) hosts_.pop_front();
    hosts_.push_back(std::move(host));
  }
}

bool WideHistory::Search(const ViewProjection& camera, cv::Size size,
                         const StereoFrame& target, const Load& load,
                         const std::function<void()>& checkpoint,
                         RevisitRegistration& gauge, const Vector3* guide) const {
  if (!gauge.Ready(target.timestamp) || target.status == "imu_bridge" ||
      target.status == "placeholder" || target.observations.empty())
    return false;
  const View current = InMap(target, gauge.Origin());
  const auto seed =
      guide ? std::optional<Vector3>(*guide) : gauge.SearchSeed(current);
  const auto predicted =
      seed ? InMap(target, gauge.Origin() + *seed) : current;
  const auto mode = guide ? RevisitMode::kRecheck : RevisitMode::kProposal;
  std::vector<std::pair<const Host*, WideOverlap>> jobs;
  for (const auto& h : hosts_) {
    if (target.timestamp - h.view.stamp < kSeparation) break;
    auto overlap =
        PredictOverlap(camera, size, h.view.camera_from_map,
                       predicted.camera_from_map, h.pixels, h.points, 1., mode);
    if (!overlap.predictions.empty()) jobs.emplace_back(&h, std::move(overlap));
  }
  if (jobs.empty()) return false;
  std::stable_sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) {
    return a.second.score > b.second.score;
  });
  if (jobs.size() > kPairs) jobs.resize(kPairs);
  const cv::Mat image = load(current.id);
  for (const auto& [host, overlap] : jobs) {
    if (checkpoint) checkpoint();
    const auto& h = *host;
    const auto fit = MatchWideView(
        camera, overlap, load(h.view.id), image, h.view.camera_from_map,
        predicted.camera_from_map, h.points, 1., mode);
    if (fit.matches.empty()) continue;
    Vector3 delta = fit.correction;
    bool registered = fit.median_error < 1.25;
    if (seed) {
      // The patch search was centred on a hypothesis. Measure the
      // displacement against the unshifted image, and convert the fitted
      // increment back into the original translation coordinates.
      delta += *seed;
      const auto close = std::count_if(
          fit.matches.begin(), fit.matches.end(), [&](const auto& m) {
            const auto x = current.camera_from_map.Transform(
                h.points.at(m.point).position);
            return camera.Error(x, m.pixel) < 1.25;
          });
      registered = static_cast<size_t>(close) > fit.matches.size() / 2;
    }
    if (registered) {
      // A well registered patch cluster is evidence for keeping the
      // current origin. Avoid a costly search for a conflicting shift.
      if (fit.matches.size() >= 12) break;
      continue;
    }
    Proposal proposal{h.view, current, delta, {}, guide != nullptr};
    for (const auto& m : fit.matches)
      proposal.landmarks.push_back(h.ids.at(m.point));
    if (gauge.Add(std::move(proposal))) return true;
  }
  return false;
}

void WideHistory::Update(const ViewProjection& camera, cv::Size size,
                         const std::vector<StereoFrame>& local,
                         const std::vector<Landmark>& points,
                         const std::vector<int>& ids, const Load& load,
                         const std::function<void()>& checkpoint) {
  if (!camera.raw() || local.size() < 4) return;
  Remember(camera, local, points, ids);
  const size_t first = local.size() - 2;
  for (size_t i = first; i < local.size(); ++i)
    if (Search(camera, size, local[i], load, checkpoint, registration)) break;

  // A narrow overlap can disappear before the next two exposures. Search
  // up to five already observed views at the current joint linearization.
  // Add() clears the proposals on success, so a normal confirmation cannot
  // also launch a recheck. A failed trial leaves the live gauge untouched.
  if (auto guide = registration.RecheckSeed(local[first].timestamp)) {
    auto trial = registration.WithoutProposals();
    const size_t begin = local.size() - std::min<size_t>(5, local.size());
    for (size_t i = begin; i < local.size(); ++i) {
      if (Search(camera, size, local[i], load, checkpoint, trial, &*guide)) {
        registration = std::move(trial);
        break;
      }
    }
  }
  registration.Refit(local);
}
}  // namespace keyframe::inertial
