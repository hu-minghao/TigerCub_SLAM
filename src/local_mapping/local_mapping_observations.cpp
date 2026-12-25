#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include "tiger_vslam/landmark_quality.h"
#include "tiger_vslam/local_mapping_backend.h"

namespace keyframe {

const std::vector<int>& LocalMappingBackend::ArchivedLandmarkHosts() const {
  CheckAvailable();
  return archived_landmark_hosts_;
}

const std::vector<std::vector<int>>&
LocalMappingBackend::ArchivedObservationPoints() const {
  CheckAvailable();
  return archived_observation_points_;
}

std::optional<std::vector<Observation>>
LocalMappingBackend::LoadLoopArchiveEvidence(int frame) const {
  CheckAvailable();
  if (frame < 0 ||
      static_cast<size_t>(frame) >= archived_keyframe_paths_.size() ||
      archived_keyframe_paths_[frame].empty())
    return std::nullopt;
  return ReadArchivedKeyframeObservations(archived_keyframe_paths_[frame],
                                          frame);
}
ObservationRange LocalMappingBackend::Observations(int frame) const {
  CheckAvailable();
  if (frame < 0 || static_cast<size_t>(frame) >= frames_.size())
    throw std::out_of_range("Unknown observation frame");
  return ObservationReadView(observation_root_, &observations_)
      .RawObservations(frame);
}
std::vector<int> LocalMappingBackend::Observers(int point) const {
  CheckAvailable();
  if (point < 0 || static_cast<size_t>(point) >= points_.size())
    throw std::out_of_range("Unknown observation point");
  return ObservationReadView(observation_root_, &observations_)
      .RawObservers(point);
}
std::optional<std::vector<int>> LocalMappingBackend::BoundedObservers(
    int point, size_t max_candidates) const {
  CheckAvailable();
  if (point < 0 || static_cast<size_t>(point) >= points_.size())
    throw std::out_of_range("Unknown observation point");
  return ObservationReadView(observation_root_, &observations_)
      .BoundedRawObservers(point, max_candidates);
}
void LocalMappingBackend::RetireTrackingKeyframe(int frame) {
  CheckAvailable();
  if (frame < 0 || static_cast<size_t>(frame) >= frames_.size() ||
      !frames_[frame].keyframe)
    throw std::invalid_argument("Only a formal keyframe can be retired");
  if (tracking_retired_.size() < frames_.size())
    tracking_retired_.resize(frames_.size(), 0);
  tracking_retired_[frame] = 1;
}
bool LocalMappingBackend::TrackingKeyframeRetired(int frame) const {
  CheckAvailable();
  return frame >= 0 && static_cast<size_t>(frame) < tracking_retired_.size() &&
         tracking_retired_[frame] != 0;
}
size_t LocalMappingBackend::RetiredTrackingKeyframes() const {
  CheckAvailable();
  return std::count(tracking_retired_.begin(), tracking_retired_.end(), 1);
}
void LocalMappingBackend::RetireLocalBaKeyframe(int frame) {
  CheckAvailable();
  if (frame < 0 || static_cast<size_t>(frame) >= frames_.size() ||
      !frames_[frame].keyframe)
    throw std::invalid_argument("Only a formal keyframe can be retired");
  frames_[frame].local_ba_retired = true;
}
bool LocalMappingBackend::LocalBaKeyframeRetired(int frame) const {
  CheckAvailable();
  return frame >= 0 && static_cast<size_t>(frame) < frames_.size() &&
         frames_[frame].local_ba_retired;
}
size_t LocalMappingBackend::AnchorReferences(int frame) const {
  CheckAvailable();
  if (frame < 0 || static_cast<size_t>(frame) >= anchor_references_.size())
    return 0;
  return anchor_references_[frame];
}
size_t LocalMappingBackend::KeyframeSupport(int point) const {
  const auto observers = Observers(point);
  size_t count = 0;
  for (int frame : observers)
    if (frames_[frame].keyframe) ++count;
  return count;
}
LandmarkState LocalMappingBackend::PointState(int point) const {
  CheckAvailable();
  return PointStateUnchecked(point);
}
std::vector<LandmarkDisplaySample>
LocalMappingBackend::SampleLandmarksForDisplay(size_t limit,
                                                size_t observer_budget) const {
  CheckAvailable();
  std::vector<LandmarkDisplaySample> samples;
  samples.reserve(std::min(limit, points_.size()));
  const auto append = [&](int id) {
    samples.push_back({id, points_[id].position,
                       PointStateWithObserverBudget(id, observer_budget)});
    const int host = landmarks_.origins_[id].birth_keyframe;
    if (host >= 0 && static_cast<size_t>(host) < frames_.size()) {
      auto& sample = samples.back();
      sample.host_timestamp_ns = frames_[host].timestamp;
      sample.host_position = frames_[host].pose.Transform(sample.position);
    }
  };
  std::unordered_set<int> current;
  if (!frames_.empty()) {
    for (const auto& observation : frames_.back().observations) {
      if (samples.size() == limit) break;
      const int id = observation.point;
      if (id >= 0 && static_cast<size_t>(id) < points_.size() &&
          points_[id].position.allFinite() && current.insert(id).second)
        append(id);
    }
  }
  const size_t remaining = limit - samples.size();
  if (!remaining) return samples;
  const size_t stride = points_.size() <= limit
                            ? 1
                            : (points_.size() + remaining - 1) / remaining;
  for (size_t id = 0; id < points_.size(); id += stride) {
    if (!current.count(static_cast<int>(id)) &&
        points_[id].position.allFinite())
      append(static_cast<int>(id));
  }
  return samples;
}
LandmarkState LocalMappingBackend::PointStateUnchecked(int point) const {
  return *PointStateWithObserverBudget(point, 0);
}
std::optional<LandmarkState> LocalMappingBackend::PointStateWithObserverBudget(
    int point, size_t budget) const {
  if (landmarks_.retired_.at(point)) return LandmarkState::kRetired;
  const auto observers = ObservationReadView(observation_root_, &observations_)
                             .BoundedRawObservers(
                                 point, budget ? budget : std::numeric_limits<size_t>::max());
  if (!observers) return std::nullopt;
  size_t support = 0;
  for (int frame : *observers)
    if (frames_[frame].keyframe) ++support;
  const int last = observers->empty() ? -1 : observers->back();
  return ClassifyLandmarkSupport(
      support, landmarks_.origins_[point].birth_keyframe, last,
      LandmarkWindowStart(keyframes_, landmark_window_));
}
double LocalMappingBackend::BirthRelativeSigmaUnchecked(int point) const {
  auto& cache = landmarks_.birth_relative_sigma_;
  if (cache.size() < landmarks_.origins_.size())
    cache.resize(landmarks_.origins_.size(),
                 std::numeric_limits<double>::quiet_NaN());
  auto& sigma = cache.at(point);
  if (!std::isnan(sigma)) return sigma;
  const auto& origin = landmarks_.origins_[point];
  if (origin.cross_keyframe) {
    sigma = origin.cross_keyframe->relative_sigma;
    return sigma;
  }
  if (origin.birth_keyframe >= 0) {
    const auto& xyz = origin.point_left;
    const auto quality = EvaluateLandmarkQuality(
        *factory_, origin.measurement, Vector3(xyz[0], xyz[1], xyz[2]));
    if (quality.available() && quality.inlier) {
      sigma = quality.relative_sigma;
      return sigma;
    }
  }
  sigma = std::numeric_limits<double>::infinity();
  return sigma;
}
size_t LocalMappingBackend::RetiredLandmarkCount() const {
  CheckAvailable();
  return std::count(landmarks_.retired_.begin(), landmarks_.retired_.end(), 1);
}
ObservationIndexStatistics LocalMappingBackend::ObservationStatistics() const {
  CheckAvailable();
  auto statistics = observation_statistics_;
  statistics.stored_frames = observations_.retained_frame_count();
  statistics.posting_entries = observations_.posting_entry_count();
  return statistics;
}
FrozenObservationFrame LocalMappingBackend::FreezeObservations(
    const StereoFrame& frame) const {
  return FrozenObservationFrame({token_.session, frame.id, frame.keyframe,
                                 token_.revision + 1, token_.revision + 1},
                                frame.observations);
}
bool LocalMappingBackend::ObservationsMatch(const StereoFrame& frame) const {
  const auto indexed = ObservationReadView(observation_root_, &observations_)
                           .RawObservations(frame.id);
  if (indexed.info().keyframe != frame.keyframe)
    throw std::logic_error("Legacy writer changed formal frame role");
  if (indexed.size() != frame.observations.size()) return false;
  for (size_t i = 0; i < indexed.size(); ++i) {
    const auto old = indexed.at(i);
    const auto& next = frame.observations[i];
    if (old.point != next.point || old.pixel != next.pixel ||
        old.right != next.right || old.right_y != next.right_y ||
        old.weight != next.weight || old.binding != next.binding)
      return false;
  }
  return true;
}
void LocalMappingBackend::RecordObservationUpdate(
    size_t frames, size_t observations) noexcept {
  observation_statistics_.last_updated_frames = frames;
  observation_statistics_.last_updated_observations = observations;
  observation_statistics_.total_updated_frames += frames;
}
void LocalMappingBackend::InstallObservations(
    std::vector<FrozenObservationFrame> frames, size_t count) {
  if (frames.empty()) return;
  const size_t updated = frames.size();
  std::vector<int> retire;
  if (retire_orphans_ && !frames_.empty()) {
    // Only points losing an observer in this write can become orphans.
    const ObservationReadView old(observation_root_, &observations_);
    std::vector<int> lost;
    for (const auto& replacement : frames) {
      const auto previous = old.RawObservations(replacement.info().frame_id);
      const auto& ids = replacement.point_ids();
      std::set_difference(previous.point_ids().begin(),
                          previous.point_ids().end(), ids.begin(), ids.end(),
                          std::back_inserter(lost));
    }
    if (!lost.empty()) {
      std::sort(lost.begin(), lost.end());
      // A replacement can add the point in another frame in this same write.
      std::vector<int> retained;
      for (const auto& replacement : frames) {
        const auto& ids = replacement.point_ids();
        std::set_intersection(lost.begin(), lost.end(), ids.begin(), ids.end(),
                              std::back_inserter(retained));
      }
      std::sort(retained.begin(), retained.end());
      for (auto first = lost.begin(); first != lost.end();) {
        const int point = *first;
        const auto next = std::upper_bound(first, lost.end(), point);
        if (landmarks_.origins_[point].birth_keyframe >= 0 &&
            !std::binary_search(retained.begin(), retained.end(), point) &&
            old.RawObservers(point).size() == static_cast<size_t>(next - first))
          retire.push_back(point);
        first = next;
      }
    }
  }
  PreparedObservationWrite prepared(observations_, std::move(frames));
  prepared.Commit();
  for (int point : retire) landmarks_.retired_[point] = true;
  RecordObservationUpdate(updated, count);
}
}  // namespace keyframe
