#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <map>
#include <unordered_set>

#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/landmark_quality.h"
#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/raw_stereo_frontend.h"
#include "tiger_vslam/temporal_recovery.h"

namespace keyframe {
namespace {
template <class T>
void ReserveAppend(std::vector<T>& values, size_t extra) {
  const size_t needed = values.size() + extra;
  if (needed <= values.capacity()) return;
  const size_t capacity = values.capacity();
  const size_t grown =
      capacity <= values.max_size() / 2 ? capacity * 2 : values.max_size();
  values.reserve(std::max(needed, grown));
}
void ValidateSeedGeometry(const StereoSeed& seed,
                          const StereoFactorFactory& factory,
                          double meters_per_unit) {
  const bool raw = factory.kind() == StereoFactorKind::kModelPixel;
  const auto& model = *factory.geometry()->workingModel();
  const bool mono = model.monocular();
  const double range = raw || mono ? seed.position.norm() : seed.position.z();
  if (!(range >= model.minLandmarkRange() &&
        range <= model.maxLandmarkRange(meters_per_unit)))
    throw std::invalid_argument("Stereo seed range outside limits");
  const auto& rig = factory.geometry()->workingModel()->rig();
  const auto& m = seed.measurement;
  Eigen::Vector2d left, right;
  if (!rig.ProjectLeft(seed.position, left))
    throw std::invalid_argument("Stereo seed outside working model");
  const bool stereo = !mono;
  if (stereo && !(m.right >= 0))
    throw std::invalid_argument("Stereo seed has no right measurement");
  // Mono seeds carry no right measurement; validate the left reprojection
  // only. Rectified stereo keeps the strict disparity gate; raw uses 3.5px.
  const double tolerance = stereo ? (raw ? 3.5 + 1e-6 : 1e-3) : 3.5;
  const double left_error =
      (left - Eigen::Vector2d(m.pixel.x, m.pixel.y)).norm();
  if (!std::isfinite(left_error) || left_error > tolerance)
    throw std::invalid_argument(
        "Stereo seed position disagrees with measurement");
  if (stereo) {
    if (!rig.ProjectRight(seed.position, right))
      throw std::invalid_argument("Stereo seed outside working model");
    const double right_error =
        raw ? (right - Eigen::Vector2d(m.right, m.right_y)).norm()
            : std::abs(right.x() - m.right);
    if (!std::isfinite(right_error) || right_error > tolerance ||
        !std::isfinite(m.right_y))
      throw std::invalid_argument(
          "Stereo seed position disagrees with measurement");
  }
}

// Decide on the whole batch before compacting it. Strong seeds always win,
// even when weak ones appear first in the detector's output.
std::vector<float> StereoInformation(
    const StereoFactorFactory& factory, const StereoFrame& frame,
    const std::vector<StereoSeed>& seeds, bool rescue, size_t previous_support) {
  const size_t tracked = frame.observations.size() - seeds.size();
  std::vector<float> information(seeds.size(), 0.f);
  std::vector<std::pair<double, size_t>> weak;
  size_t support = tracked;
  for (size_t i = 0; i < seeds.size(); ++i) {
    const auto quality = EvaluateLandmarkQuality(
        factory, frame.observations[tracked + i], seeds[i].position);
    if (!quality.available() || !quality.inlier) continue;
    if (!quality.weak_depth) {
      information[i] = 1.f;
      ++support;
    } else if (rescue) {
      weak.emplace_back(quality.relative_sigma, i);
    }
  }
  // Match the frontend's weak stereo gate. Also anticipate a collapse when
  // more than half the support disappears in an already sparse frame.
  const bool collapsing =
      support < kWeakTrackingObservations && 2 * support < previous_support;
  if (weak.empty() || (support >= 40 && !collapsing)) return information;
  const size_t keep =
      std::min(weak.size(), 2 * kWeakTrackingObservations - support);
  std::partial_sort(weak.begin(), weak.begin() + keep, weak.end());
  for (size_t j = 0; j < keep; ++j) {
    const auto [sigma, i] = weak[j];
    const double ratio = kWeakDepthRelativeSigma / sigma;
    information[i] = static_cast<float>(std::clamp(ratio * ratio, .1, .8));
  }
  return information;
}

bool FreePixel(const StereoFrame& frame, cv::Point2f pixel) {
  return std::none_of(frame.observations.begin(), frame.observations.end(),
                      [pixel](const Observation& observation) {
                        const auto delta = observation.pixel - pixel;
                        return delta.dot(delta) <= 9;
                      });
}
}  // namespace
void LocalMappingBackend::Record(const KeyframeProposal& proposal,
                                 KeyframeTicket ticket, KeyframeStage stage,
                                 const std::string& reason) {
  events_.push_back({ticket, proposal.frame.id, proposal.frame.timestamp,
                     proposal.source, proposal.demand.reasons, stage, reason});
}
KeyframeAdmission LocalMappingBackend::Admit(KeyframeProposal proposal,
                                             bool allow_ancestor_source) {
  CheckAvailable();
  const KeyframeTicket ticket{owner_, ++serial_};
  // Leave room for this proposal's terminal event before reserving its slot.
  events_.reserve(events_.size() + 3);
  Record(proposal, ticket, KeyframeStage::kProposed);
  bool rebased = false;
  auto error = ValidateSource(proposal.frame, proposal.source,
                              allow_ancestor_source, &rebased);
  if (!proposal.demand.requested) error = "No keyframe demand";
  const size_t recovery = proposal.temporal_matches.size();
  if (recovery || proposal.frame.status == "temporal_recovery") {
    if (!factory_->geometry() || !factory_->geometry()->workingModel()->monocular() ||
        !factory_->geometry()->workingModel()->rollingShutter() ||
        proposal.frame.status != "temporal_recovery" || !proposal.seeds.empty() ||
        recovery < kMinTemporalRecovery || recovery > kMaxTemporalRecovery ||
        proposal.frame.observations.size() + recovery > max_observations_)
      error = "Invalid temporal recovery proposal";
  }
  if (proposal.frame.observations.size() > max_observations_ ||
      proposal.seeds.size() >
          max_observations_ -
              std::min(max_observations_, proposal.frame.observations.size()))
    error = "Keyframe exceeds tracking observation budget";
  if (!error.empty()) {
    Record(proposal, ticket, KeyframeStage::kRejected, error);
    return {KeyframeStage::kRejected, {}, error};
  }
  if (pending_) {
    const auto stage = proposal.demand.urgent ? KeyframeStage::kRetryRequired
                                              : KeyframeStage::kDeferred;
    error = "Keyframe mapping slot busy";
    Record(proposal, ticket, stage, error);
    return {stage, {}, error};
  }
  Record(proposal, ticket, KeyframeStage::kAccepted);
  pending_ = Pending{ticket, std::move(proposal), rebased};
  return {KeyframeStage::kAccepted, ticket, {}};
}
void LocalMappingBackend::CancelInternal(const std::string& reason) {
  if (!pending_) return;
  Record(pending_->proposal, pending_->ticket, KeyframeStage::kCancelled,
         reason);
  pending_.reset();
}
bool LocalMappingBackend::Cancel(KeyframeTicket ticket,
                                 const std::string& reason) {
  CheckThread();
  if (writing_ || capturing_)
    throw std::logic_error("Nested local map cancellation");
  if (!Matches(ticket)) return false;
  CancelInternal(reason);
  return true;
}
void LocalMappingBackend::CancelPending(const std::string& reason) {
  CheckThread();
  if (writing_ || capturing_)
    throw std::logic_error("Nested local map cancellation");
  CancelInternal(reason);
}
std::vector<KeyframeEvent> LocalMappingBackend::TakeEvents() {
  CheckThread();
  if (writing_ || capturing_)
    throw std::logic_error("Nested local map event drain");
  auto result = std::move(events_);
  events_.clear();
  return result;
}
const std::vector<MonoCandidate>& LocalMappingBackend::TemporalCandidates(
    int keyframe) const {
  CheckAvailable();
  static const std::vector<MonoCandidate> empty;
  const auto found = mono_candidates_.find(keyframe);
  return found == mono_candidates_.end() ? empty : found->second;
}
const StereoFrame& LocalMappingBackend::Process(KeyframeTicket ticket) {
  CheckAvailable();
  if (!Matches(ticket))
    throw std::invalid_argument("Unknown or foreign keyframe ticket");
  try {
    const auto& proposal = pending_->proposal;
    bool rebased = false;
    const auto error = ValidateSource(proposal.frame, proposal.source,
                                      pending_->ancestor_source, &rebased);
    if (!error.empty()) throw std::invalid_argument(error);
    StereoFrame frame = proposal.frame;
    std::vector<StereoSeed> all_seeds = proposal.seeds;
    struct CandidateBirth {
      int host;
      size_t ordinal;
      CrossKeyframeGeometry geometry;
      int support = -1;
      size_t support_ordinal = 0;
    };
    std::vector<CandidateBirth> births;
    std::map<int, StereoFrame> hosts;
    decltype(mono_candidates_) next_candidates;
    std::unordered_set<uint64_t> promoted_tracks;
    if (factory_->geometry() &&
        factory_->geometry()->workingModel()->monocular()) {
      const auto& model = *factory_->geometry()->workingModel();
      const double scale = proposal.meters_per_unit;
      const double max_range = model.maxLandmarkRange(scale);
      auto& remaining = next_candidates[frame.id];
      // Index the measurements once. The matching host set and first
      // measurement per host are the same as in a per-candidate linear scan.
      std::unordered_map<uint64_t, std::vector<std::pair<int, cv::Point2f>>> history;
      history.reserve(proposal.candidates.size());
      for (const auto& candidate : proposal.candidates)
        history.try_emplace(candidate.track);
      for (const auto& [host_id, tracks] : mono_candidates_) {
        if (host_id < frame.id - 60) continue;
        for (const auto& earlier : tracks) {
          auto match = history.find(earlier.track);
          if (match != history.end() &&
              (match->second.empty() || match->second.back().first != host_id))
            match->second.emplace_back(host_id, earlier.pixel);
        }
      }
      // Recovery brings only measurements. Rebuild depths from two older
      // views on the owner and verify the current pixel independently.
      // All three observations are staged before any map write.
      for (const auto& match : proposal.temporal_matches) {
        if (match.host < 0 || match.host >= match.support_frame ||
            match.support_frame >= frame.id ||
            !ValidTemporalHost(frame, match.host, frames_.at(match.host).timestamp))
          throw std::invalid_argument("Invalid temporal recovery views");
        auto& a = hosts.try_emplace(match.host, frames_.at(match.host)).first->second;
        auto& b = hosts.try_emplace(match.support_frame, frames_.at(match.support_frame))
                      .first->second;
        if (a.observations.size() >= max_observations_ ||
            b.observations.size() >= max_observations_ ||
            // Only the middle image may come from a short IMU bridge.
            // Always require a measured visual host before that bridge.
            a.status == "imu_bridge" || a.status == "imu_supported" ||
            frames_.at(match.host).observations.empty() ||
            !FreePixel(a, match.host_pixel) || !FreePixel(b, match.support_pixel) ||
            !FreePixel(frame, match.current_pixel) ||
            std::any_of(all_seeds.begin(), all_seeds.end(), [&](const auto& seed) {
              return cv::norm(seed.measurement.pixel - match.current_pixel) <= 3.;
            }))
          continue;
        const auto geometry = TriangulateCrossKeyframe(
            *factory_, a.pose, b.pose, match.host_pixel, match.support_pixel, scale);
        if (!geometry ||
            !CheckCrossKeyframeSupport(*factory_, a.pose, b.pose, frame.pose,
                                       geometry->world, match.current_pixel, scale))
          continue;
        const Vector3 local = frame.pose.Transform(geometry->world);
        if (local.norm() > max_range) continue;
        const int point = static_cast<int>(points_.size() + all_seeds.size());
        births.push_back({a.id, a.observations.size(), *geometry,
                          b.id, b.observations.size()});
        a.observations.push_back({point, match.host_pixel});
        b.observations.push_back({point, match.support_pixel});
        all_seeds.push_back({{-1, match.current_pixel}, local});
      }
      if (!proposal.temporal_matches.empty() && births.size() < kMinTemporalRecovery)
        throw std::invalid_argument("Insufficient three-view support in the current map");
      for (const auto& candidate : proposal.candidates) {
        if (!proposal.temporal_matches.empty()) {
          if (std::none_of(all_seeds.begin(), all_seeds.end(), [&](const auto& seed) {
                return cv::norm(seed.measurement.pixel - candidate.pixel) <= 3.;
              }))
            remaining.push_back(candidate);
          continue;
        }
        if (promoted_tracks.count(candidate.track) ||
            !FreePixel(frame, candidate.pixel))
          continue;
        if (frame.observations.size() + all_seeds.size() >= max_observations_)
          break;
        std::optional<CrossKeyframeGeometry> best;
        int best_host = -1;
        cv::Point2f best_pixel;
        for (const auto& [host_id, host_pixel] : history.at(candidate.track)) {
          const auto found = hosts.find(host_id);
          const auto& host = found == hosts.end() ? frames_.at(host_id) : found->second;
          if (host.observations.size() >= max_observations_ ||
              !FreePixel(host, host_pixel))
            continue;
          auto geometry = TriangulateCrossKeyframe(
              *factory_, host.pose, frame.pose, host_pixel, candidate.pixel, scale);
          if (geometry) {
            const double range = frame.pose.Transform(geometry->world).norm();
            if (!(range >= model.minLandmarkRange() && range <= max_range))
              continue;
          }
          if (geometry && (!best || geometry->relative_sigma < best->relative_sigma ||
                           (geometry->relative_sigma == best->relative_sigma &&
                            host_id < best_host))) {
            best = geometry;
            best_host = host_id;
            best_pixel = host_pixel;
          }
        }
        if (!best) {
          remaining.push_back(candidate);
          continue;
        }
        if (all_seeds.size() >=
            static_cast<size_t>(std::numeric_limits<int>::max()) - points_.size())
          throw std::overflow_error("Too many map landmarks");
        auto& host = hosts.try_emplace(best_host, frames_.at(best_host)).first->second;
        births.push_back({best_host, host.observations.size(), *best});
        host.observations.push_back(
            {static_cast<int>(points_.size() + all_seeds.size()), best_pixel});
        all_seeds.push_back({{-1, candidate.pixel}, frame.pose.Transform(best->world)});
        promoted_tracks.insert(candidate.track);
      }
      // Hosts are ordered by frame ID. Propagate the original track ID
      // before assigning the supporting view its own measurement identity.
      for (auto& [id, host] : hosts) {
        for (const auto& birth : births)
          if (birth.support == id)
            host.observations[birth.support_ordinal].binding =
                hosts.at(birth.host).observations[birth.ordinal].binding;
        Stamp(host);
      }
    } else if (!proposal.candidates.empty()) {
      next_candidates.emplace(frame.id, proposal.candidates);
    }
    if (!next_candidates.empty())
      mono_candidates_.reserve(mono_candidates_.size() + next_candidates.size());
    std::vector<Landmark> promoted;
    if (all_seeds.size() >
        static_cast<size_t>(std::numeric_limits<int>::max()) - points_.size())
      throw std::overflow_error("Too many map landmarks");
    promoted.reserve(all_seeds.size());
    frame.observations.reserve(frame.observations.size() +
                               all_seeds.size());
    for (const auto& seed : all_seeds) {
      if (seed.measurement.point != -1 || seed.measurement.binding ||
          !seed.position.allFinite() || seed.position.norm() <= 0)
        throw std::invalid_argument("Invalid stereo seed");
      ValidateSeedGeometry(seed, *factory_, proposal.meters_per_unit);
      const Vector3 world = frame.pose.rotation.transpose() *
                            (seed.position - frame.pose.translation);
      if (!world.allFinite())
        throw std::invalid_argument("Invalid promoted stereo position");
      auto observation = seed.measurement;
      observation.point = static_cast<int>(points_.size() + promoted.size());
      promoted.push_back({world});
      frame.observations.push_back(std::move(observation));
    }
    const size_t birth_offset = frame.observations.size() - births.size();
    for (size_t i = 0; i < births.size(); ++i) {
      const auto& birth = births[i];
      frame.observations[birth_offset + i].binding =
          hosts.at(birth.host).observations[birth.ordinal].binding;
    }
    frame.keyframe = true;
    frame.anchor = frame.id;
    frame.from_anchor = {};
    if (frames_.empty()) frame.status = "stereo_initialized";
    Stamp(frame, proposal.exposure_seconds);
    ValidateFrame(frame, points_.size() + promoted.size());
    const size_t first_seed = frame.observations.size() - promoted.size();
    // Preserve the original initialization prior. Rescue only changes
    // subsequent mapping decisions when there is a tracked predecessor.
    const bool select = select_stereo_quality_ && !frames_.empty();
    const auto information =
        select ? StereoInformation(*factory_, frame, all_seeds, weak_depth_rescue_,
                                   frames_.back().observations.size())
               : std::vector<float>{};
    std::vector<StereoSeed> accepted;
    std::vector<cv::Point2f> deferred;
    if (select) accepted.reserve(promoted.size());
    for (size_t i = 0; i < promoted.size(); ++i) {
      auto& observation = frame.observations[first_seed + i];
      if (!factory_->Valid(frame.pose, observation, promoted[i]))
        throw std::invalid_argument("Stereo seed outside observation geometry");
      if (!select) continue;
      const auto& seed = all_seeds[i];
      if (information[i] == 0.f) {
        deferred.push_back(observation.pixel);
        continue;
      }
      promoted[i].depth_information = information[i];
      const size_t offset = accepted.size();
      observation.point = static_cast<int>(points_.size() + offset);
      if (offset != i) {
        frame.observations[first_seed + offset] = std::move(observation);
        promoted[offset] = promoted[i];
      }
      accepted.push_back(seed);
    }
    if (select) {
      promoted.resize(accepted.size());
      frame.observations.resize(first_seed + accepted.size());
    }
    constexpr size_t kMinimumKeyframeSupport = 30;
    // Leave room for the temporal maintenance pass when filtering alone
    // would discard a previously viable keyframe with established tracks.
    const bool recoverable =
        select && cross_keyframe_landmarks_ && first_seed >= 15 &&
        first_seed + all_seeds.size() >= kMinimumKeyframeSupport &&
        frame.observations.size() >=
            kMinimumKeyframeSupport - kCrossKeyframeBirthLimit;
    // Near a loss of texture, repeatedly falling back to an ordinary
    // frame would discard every new stereo seed. Keep the PnP minimum
    // on established matches, and require independent, strong depths.
    // A predicted pose or a batch of rescued weak depths cannot qualify.
    const bool replenish =
        sparse_vi_stereo_ && frame.status == "tracking" && first_seed >= 15 &&
        frame.observations.size() >= 18 &&
        frame.observations.size() < kMinimumKeyframeSupport &&
        std::count(information.begin(), information.end(), 1.f) >= 2;
    const bool recovered = !proposal.temporal_matches.empty() &&
                           births.size() >= kMinTemporalRecovery;
    if (frame.observations.size() < kMinimumKeyframeSupport && !recovered && !recoverable &&
        !replenish)
      throw InsufficientKeyframeSupport(proposal.frame.observations.size(),
                                        promoted.size());
    // All throwing preparation and allocation precedes installation. Stable IDs
    // and move-only frame storage make the reserved append itself nonthrowing.
    auto origins = LandmarkManager::PreparePromotion(
        select ? accepted : all_seeds, frame, factory_->kind());
    size_t observation_count = frame.observations.size();
    std::vector<FrozenObservationFrame> observation_records;
    for (const auto& [id, host] : hosts) {
      ValidateFrame(host, points_.size() + promoted.size());
      observation_count += host.observations.size();
      observation_records.push_back(FreezeObservations(host));
    }
    for (size_t i = 0; i < births.size(); ++i) {
      const auto& birth = births[i];
      auto& origin = origins[origins.size() - births.size() + i];
      origin.source = LandmarkSource::kMonocularTemporal;
      const auto support = birth.support < 0 ? Observation{} :
          hosts.at(birth.support).observations[birth.support_ordinal];
      origin.cross_keyframe = std::make_shared<const CrossKeyframeBirth>(
          CrossKeyframeBirth{birth.host, hosts.at(birth.host).observations[birth.ordinal],
                             birth.geometry.relative_sigma, birth.geometry.parallax_radians,
                             birth.support, support});
    }
    observation_records.push_back(FreezeObservations(frame));
    PreparedObservationWrite prepared(observations_,
                                      std::move(observation_records));
    landmarks_.ReserveAppend(promoted.size());
    ReserveAppend(points_, promoted.size());
    ReserveAppend(frames_, 1);
    ReserveAppend(keyframes_, 1);
    if (track_anchor_references_) ReserveAppend(anchor_references_, 1);
    events_.reserve(events_.size() + 1);
    KeyframeEvent terminal{ticket,
                           frame.id,
                           frame.timestamp,
                           proposal.source,
                           proposal.demand.reasons,
                           KeyframeStage::kProcessed,
                           {}};
    prepared.Commit();
    for (auto& [id, host] : hosts)
      frames_[id].observations.swap(host.observations);
    if (!next_candidates.empty()) {
      for (auto it = mono_candidates_.begin(); it != mono_candidates_.end();) {
        if (it->first < frame.id - 60) {
          it = mono_candidates_.erase(it);
        } else {
          auto& candidates = it++->second;
          candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                          [&](const MonoCandidate& candidate) {
                                            return promoted_tracks.count(candidate.track);
                                          }),
                           candidates.end());
        }
      }
      mono_candidates_.merge(next_candidates);
    }
    points_.insert(points_.end(), promoted.begin(), promoted.end());
    landmarks_.InstallAppend(std::move(origins));
    keyframes_.push_back(frame.id);
    frames_.push_back(std::move(frame));
    deferred_stereo_pixels_.swap(deferred);
    if (track_anchor_references_) anchor_references_.resize(frames_.size(), 0);
    RecordObservationUpdate(hosts.size() + 1, observation_count);
    Advance(!hosts.empty());
    if (rebased) ++old_snapshot_commits_;
    pending_.reset();
    events_.push_back(std::move(terminal));
    return frames_.back();
  } catch (const std::exception& e) {
    CancelInternal(e.what());
    throw;
  } catch (...) {
    CancelInternal("Keyframe processing failed");
    throw;
  }
}
}  // namespace keyframe
