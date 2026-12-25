#include "tiger_vslam/local_mapping_backend.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "tiger_vslam/aliases.h"
#include "tiger_vslam/keyframe_observation_archive.h"
#include "tiger_vslam/stereo_graph_correction.h"
#include "tiger_vslam/stereo_model_context.h"

namespace keyframe {
namespace {
const StereoFactorFactory& RequireFactory(
    const std::shared_ptr<const StereoFactorFactory>& factory) {
  if (!factory || !factory->geometry())
    throw std::invalid_argument(
        "Local mapping requires a bound factor factory");
  return *factory;
}
bool SameToken(const LocalMapToken& a, const LocalMapToken& b) {
  return a.session == b.session && a.revision == b.revision &&
         a.geometry_generation == b.geometry_generation &&
         a.reference_frame == b.reference_frame &&
         a.reference_timestamp == b.reference_timestamp &&
         a.calibration_version == b.calibration_version &&
         a.noise_version == b.noise_version;
}
bool SameObservation(const Observation& a, const Observation& b) {
  return a.point == b.point && a.pixel == b.pixel && a.right == b.right &&
         a.right_y == b.right_y && a.weight == b.weight &&
         a.binding == b.binding;
}
std::vector<size_t> CountAnchorReferences(
    const std::vector<StereoFrame>& frames) {
  std::vector<size_t> references(frames.size());
  for (const auto& frame : frames) {
    if (frame.keyframe) continue;
    if (frame.anchor < 0 || static_cast<size_t>(frame.anchor) >= frames.size())
      throw std::logic_error("Invalid anchor while rebuilding references");
    ++references[frame.anchor];
  }
  return references;
}
}  // namespace
LocalMappingBackend::LocalMappingBackend(
    Camera camera, const StereoConfig& config, SessionId session,
    std::shared_ptr<const StereoFactorFactory> factory, bool loop_fusion)
    : camera_(camera),
      max_observations_(config.tracking_budget.max_observations),
      retire_orphans_(!loop_fusion),
      track_anchor_references_(config.keyframe_lifecycle_evaluation ||
                               config.reclaim_retired_payloads),
      reclaim_retired_payloads_(config.reclaim_retired_payloads),
      retain_reclaimed_graph_hosts_(config.reclaim_retired_payloads &&
                                    loop_fusion),
      uses_raw_images_(config.image_mode == StereoImageMode::kRawModel),
      select_stereo_quality_(config.stereo_depth_filter.value_or(
          config.online_vislam.has_value() ||
          config.cross_keyframe_landmarks.value_or(false))),
      weak_depth_rescue_(select_stereo_quality_ &&
          config.weak_depth_rescue.value_or(config.online_vislam.has_value())),
      sparse_vi_stereo_(weak_depth_rescue_ && config.online_vislam &&
                        config.multiview_odometry && !config.monocular),
      cross_keyframe_landmarks_(config.cross_keyframe_landmarks.value_or(false)),
      landmark_window_(config.ba_window),
      fixed_ba_window_(config.local_ba_budget.fixed_frames),
      factory_(std::move(factory)),
      publisher_(session, RequireFactory(factory_).geometry(),
                 factory_->noise()),
      observations_(session),
      observation_root_(ObservationArchiveBuilder(session).Freeze(0)),
      thread_(std::this_thread::get_id()),
      owner_(NewObservationSession()) {
  token_.session = session;
  token_.calibration_version =
      factory_->geometry()->left().workingCalibrationVersion();
  token_.noise_version = factory_->noise()->version();
}
void LocalMappingBackend::CheckThread() const {
  if (std::this_thread::get_id() != thread_)
    throw std::logic_error("Local map owner accessed off thread");
}
void LocalMappingBackend::CheckAvailable() const {
  CheckThread();
  if (writing_ || capturing_)
    throw std::logic_error("Nested local map owner access");
  if (failed_)
    throw std::logic_error("Local map owner fenced after failed writer");
}
LocalMapReadView LocalMappingBackend::Read() const {
  CheckAvailable();
  return {frames_, points_, keyframes_};
}
LandmarkOriginSnapshot LocalMappingBackend::LandmarkOrigins() const {
  CheckAvailable();
  return landmarks_.Snapshot();
}
LocalMapToken LocalMappingBackend::CurrentToken() const {
  CheckAvailable();
  return token_;
}
BackendResources LocalMappingBackend::Resources() const {
  CheckThread();
  const bool busy =
      optimization_ && optimization_->worker &&
      optimization_->mode == BackendOptimizationMode::kBackground &&
      !optimization_->worker->submission_available;
  return {!failed_ && !writing_ && !capturing_ && !pending_, busy,
          pending_ ? 1u : 0u, optimization_};
}
void LocalMappingBackend::UpdateOptimizationLoad(BackendLoadFeedback feedback) {
  CheckAvailable();
  if (feedback.frame < 0)
    throw std::invalid_argument("Negative backend load refresh frame");
  switch (feedback.mode) {
    case BackendOptimizationMode::kBackground:
      if (!feedback.worker)
        throw std::invalid_argument("Background backend load requires worker");
      break;
    case BackendOptimizationMode::kDisabled:
    case BackendOptimizationMode::kSynchronous:
      if (feedback.worker)
        throw std::invalid_argument("Nonbackground backend load has worker");
      break;
    default:
      throw std::invalid_argument("Invalid backend optimization mode");
  }
  optimization_ = std::move(feedback);
}
bool LocalMappingBackend::Matches(KeyframeTicket ticket) const {
  return pending_ && ticket.owner == owner_ &&
         ticket.serial == pending_->ticket.serial;
}
std::string LocalMappingBackend::ValidateSource(const StereoFrame& frame,
                                                const LocalMapToken& source,
                                                bool allow_ancestor,
                                                bool* rebased) const {
  if (rebased) *rebased = false;
  if (!SameToken(source, token_)) {
    if (!allow_ancestor) return "Stale map source token";
    if (source.session != token_.session ||
        source.calibration_version != token_.calibration_version ||
        source.noise_version != token_.noise_version)
      return "Foreign map source token";
    if (source.revision > token_.revision ||
        source.geometry_generation > token_.geometry_generation ||
        source.reference_frame > token_.reference_frame ||
        source.reference_timestamp > token_.reference_timestamp)
      return "Future map source token";
    if (source.reference_frame >= 0) {
      if (static_cast<size_t>(source.reference_frame) >= frames_.size() ||
          frames_[source.reference_frame].timestamp !=
              source.reference_timestamp)
        return "Stale map source token";
    }
    if (rebased) *rebased = true;
  }
  if (frame.id < 0 || static_cast<size_t>(frame.id) != frames_.size())
    return "Noncontiguous frame ID";
  if (frame.timestamp < 0 ||
      (!frames_.empty() && frame.timestamp <= frames_.back().timestamp))
    return "Nonincreasing frame timestamp";
  if (!frame.pose.rotation.allFinite() || !frame.pose.translation.allFinite())
    return "Invalid frame pose";
  return {};
}
void LocalMappingBackend::ValidateFrame(const StereoFrame& frame,
                                        size_t count) const {
  if (!frame.pose.rotation.allFinite() || !frame.pose.translation.allFinite())
    throw std::invalid_argument("Invalid map pose");
  for (const auto& observation : frame.observations) {
    if (observation.point >= 0) {
      if (static_cast<size_t>(observation.point) >= count ||
          (static_cast<size_t>(observation.point) <
               landmarks_.retired_.size() &&
           landmarks_.retired_[observation.point]) ||
          (local_landmark_aliases_ &&
           local_landmark_aliases_->Canonical(observation.point) !=
               observation.point))
        throw std::invalid_argument("Invalid map observation");
    }
    if (!factory_->ValidMeasurement(observation))
      throw std::invalid_argument("Invalid map observation");
    const auto& b = *observation.binding;
    if (b.frame != frame.id || b.timestamp != frame.timestamp ||
        b.session != token_.session)
      throw std::invalid_argument("Invalid map observation frame identity");
  }
}
void LocalMappingBackend::Stamp(StereoFrame& frame,
                                std::array<double, 2> exposure) {
  // Keep a frame's real exposure when a legacy plugin adds unbound matches.
  if (exposure[0] == 0 && exposure[1] == 0)
    for (const auto& observation : frame.observations)
      if (observation.binding && observation.binding->frame == frame.id) {
        exposure = observation.binding->exposure_seconds;
        break;
      }
  publisher_.Stamp(frame, exposure[0], exposure[1]);
}
void LocalMappingBackend::Advance(bool geometry) {
  ++token_.revision;
  if (geometry) ++token_.geometry_generation;
  if (!frames_.empty()) {
    token_.reference_frame = frames_.back().id;
    token_.reference_timestamp = frames_.back().timestamp;
  }
}
const StereoFrame& LocalMappingBackend::CommitOrdinary(
    StereoFrame frame, const LocalMapToken& source,
    bool allow_ancestor_source) {
  CheckAvailable();
  if (pending_)
    throw std::logic_error(
        "Pending keyframe must terminate before ordinary append");
  bool rebased = false;
  const auto error =
      ValidateSource(frame, source, allow_ancestor_source, &rebased);
  if (!error.empty()) throw std::invalid_argument(error);
  if (frame.observations.size() > max_observations_)
    throw std::invalid_argument(
        "Ordinary frame exceeds tracking observation budget");
  if (keyframes_.empty())
    throw std::invalid_argument("Ordinary frame needs a keyframe anchor");
  frame.keyframe = false;
  frame.anchor = keyframes_.back();
  frame.from_anchor = Compose(frame.pose, Inverse(frames_[frame.anchor].pose));
  Stamp(frame);
  ValidateFrame(frame, points_.size());
  const size_t observation_count = frame.observations.size();
  std::vector<FrozenObservationFrame> observation_records;
  observation_records.push_back(FreezeObservations(frame));
  PreparedObservationWrite prepared(observations_,
                                    std::move(observation_records));
  if (frames_.size() == frames_.capacity())
    frames_.reserve(std::max(frames_.size() + 1, frames_.capacity() * 2));
  if (track_anchor_references_ &&
      anchor_references_.capacity() < frames_.size() + 1)
    anchor_references_.reserve(frames_.capacity());
  prepared.Commit();
  frames_.push_back(std::move(frame));
  if (track_anchor_references_) {
    if (anchor_references_.size() < frames_.size())
      anchor_references_.resize(frames_.size(), 0);
    ++anchor_references_[frames_.back().anchor];
  }
  RecordObservationUpdate(1, observation_count);
  Advance(false);
  if (rebased) ++old_snapshot_commits_;
  return frames_.back();
}
size_t LocalMappingBackend::OldSnapshotCommits() const {
  CheckAvailable();
  return old_snapshot_commits_;
}
bool LocalMappingBackend::CommitGlobalCorrection(
    const LocalMapToken& source, std::vector<StereoFrame>& candidate_frames,
    std::vector<Landmark>& candidate_points) {
  CheckAvailable();
  if (!SameToken(source, token_) || pending_ ||
      candidate_frames.size() != frames_.size() ||
      candidate_points.size() != points_.size())
    return false;
  for (const auto& point : candidate_points)
    if (!point.position.allFinite()) return false;
  std::vector<FrozenObservationFrame> changed_observations;
  size_t observation_count = 0;
  try {
    for (size_t i = 0; i < candidate_frames.size(); ++i) {
      auto& frame = candidate_frames[i];
      const auto& live = frames_[i];
      if (frame.id != live.id || frame.timestamp != live.timestamp ||
          frame.keyframe != live.keyframe || frame.anchor != live.anchor ||
          !frame.pose.rotation.allFinite() ||
          !frame.pose.translation.allFinite())
        return false;
      // The token pins the live rows. Unchanged measurements already passed
      // validation, so only new or rewritten rows need stamping and indexing.
      if (std::equal(frame.observations.begin(), frame.observations.end(),
                     live.observations.begin(), live.observations.end(),
                     SameObservation))
        continue;
      Stamp(frame);
      ValidateFrame(frame, candidate_points.size());
      if (!ObservationsMatch(frame)) {
        changed_observations.push_back(FreezeObservations(frame));
        observation_count += frame.observations.size();
      }
    }
    InstallObservations(std::move(changed_observations), observation_count);
  } catch (const std::invalid_argument&) {
    return false;
  }
  frames_.swap(candidate_frames);
  points_.swap(candidate_points);
  Advance(true);
  return true;
}

bool LocalMappingBackend::CommitVislamGeometry(
    const LocalMapToken& source,
    const std::vector<std::pair<int, CameraPose>>& poses,
    const std::vector<VislamPointUpdate>& points) {
  CheckAvailable();
  if (pending_ || !SameToken(source, token_) || poses.empty() ||
      poses.back().first != token_.reference_frame) return false;
  int previous = -1;
  for (const auto& [id, pose] : poses) {
    if (id <= previous || !pose.rotation.allFinite() ||
        !pose.translation.allFinite() ||
        !(pose.rotation.transpose() * pose.rotation).isIdentity(1e-6) ||
        pose.rotation.determinant() <= 0) return false;
    previous = id;
  }
  for (const auto& [id, p, promotion] : points) {
    if (id < 0 || static_cast<size_t>(id) >= points_.size() || !p.allFinite())
      return false;
    if (promotion && !(*promotion > points_[id].depth_information &&
                       *promotion <= 1.f))
      return false;
  }
  // All validation precedes mutation. Ordinary frames outside the live
  // window follow their anchor. Active ones get new relative transforms.
  for (const auto& [id, pose] : poses) {
    auto& frame = frames_[id];
    frame.pose = pose;
    if (!frame.keyframe) {
      frame.from_anchor = Compose(pose, Inverse(frames_[frame.anchor].pose));
    } else {
      for (size_t j = id + 1; j < frames_.size() && !frames_[j].keyframe; ++j)
        if (frames_[j].anchor == id)
          frames_[j].pose = Compose(frames_[j].from_anchor, pose);
    }
  }
  for (const auto& [id, position, promotion] : points) {
    points_[id].position = position;
    if (promotion) points_[id].depth_information = *promotion;
  }
  Advance(true);
  return true;
}
bool LocalMappingBackend::CommitGlobalGeometry(
    const LocalMapToken& source, const StereoGraphGeometry& geometry) {
  CheckAvailable();
  if (!SameToken(source, token_) || pending_ ||
      geometry.poses.size() != frames_.size() ||
      geometry.from_anchors.size() != frames_.size() ||
      geometry.anchors.size() != frames_.size() ||
      geometry.points.size() != points_.size())
    return false;
  for (size_t i = 0; i < frames_.size(); ++i) {
    if (geometry.anchors[i] != frames_[i].anchor ||
        !geometry.poses[i].rotation.allFinite() ||
        !geometry.poses[i].translation.allFinite() ||
        !geometry.from_anchors[i].rotation.allFinite() ||
        !geometry.from_anchors[i].translation.allFinite())
      return false;
  }
  for (const auto& point : geometry.points)
    if (!point.position.allFinite()) return false;
  InstallStereoGraphGeometry(geometry, frames_, points_);
  Advance(true);
  return true;
}

void LocalMappingBackend::ApplyLegacyUpdate(
    const std::string& reason,
    const std::function<bool(LocalMapWriteView)>& update) {
  CheckAvailable();
  if (reason.empty() || !update)
    throw std::invalid_argument("Legacy writer requires a named operation");
  writing_ = true;
  const size_t frame_count = frames_.size(), point_count = points_.size(),
               keyframe_count = keyframes_.size();
  try {
    const bool changed = update({frames_, points_, keyframes_});
    if (frames_.size() != frame_count || points_.size() != point_count ||
        keyframes_.size() != keyframe_count)
      throw std::logic_error(
          "Legacy writer cannot append or remove formal map IDs");
    if (changed) {
      std::vector<FrozenObservationFrame> changed_observations;
      size_t keyframe_index = 0, observation_count = 0;
      for (auto& frame : frames_) {
        if (frame.id < 0 ||
            static_cast<size_t>(frame.id) !=
                static_cast<size_t>(&frame - frames_.data()) ||
            frame.timestamp < 0 ||
            (frame.id && frame.timestamp <= frames_[frame.id - 1].timestamp))
          throw std::logic_error("Legacy writer changed frame chronology");
        if (frame.keyframe && (keyframe_index >= keyframes_.size() ||
                               keyframes_[keyframe_index++] != frame.id))
          throw std::logic_error("Legacy writer changed keyframe IDs");
        Stamp(frame);
        ValidateFrame(frame, points_.size());
        if (!ObservationsMatch(frame)) {
          changed_observations.push_back(FreezeObservations(frame));
          observation_count += frame.observations.size();
        }
      }
      if (keyframe_index != keyframes_.size())
        throw std::logic_error("Legacy writer changed keyframe IDs");
      for (const auto& point : points_)
        if (!point.position.allFinite())
          throw std::invalid_argument("Invalid legacy map point");
      const std::string cancellation =
          "Map changed during pending keyframe: " + reason;
      InstallObservations(std::move(changed_observations), observation_count);
      if (track_anchor_references_) RebuildAnchorReferences();
      Advance(true);
      CancelInternal(cancellation);
    }
    writing_ = false;
  } catch (...) {
    failed_ = true;
    writing_ = false;
    CancelInternal("Legacy writer failed: " + reason);
    throw;
  }
}
void LocalMappingBackend::Import(std::vector<StereoFrame> frames,
                                 std::vector<Landmark> points,
                                 std::vector<int> keyframes) {
  CheckAvailable();
  if (!frames_.empty() || !points_.empty() || pending_)
    throw std::logic_error("Import requires an empty owner");
  for (const auto& point : points)
    if (!point.position.allFinite())
      throw std::invalid_argument("Invalid archive point");
  std::vector<int> actual_keyframes;
  for (size_t i = 0; i < frames.size(); ++i) {
    auto& frame = frames[i];
    if (frame.id != static_cast<int>(i) || frame.timestamp < 0 ||
        (i && frame.timestamp <= frames[i - 1].timestamp))
      throw std::invalid_argument("Invalid archive chronology");
    if (frame.keyframe) actual_keyframes.push_back(frame.id);
    if (frame.anchor < 0 ||
        static_cast<size_t>(frame.anchor) >= frames.size() ||
        !frames[frame.anchor].keyframe)
      throw std::invalid_argument("Invalid archive anchor");
    Stamp(frame);
    ValidateFrame(frame, points.size());
  }
  if (keyframes != actual_keyframes || (!frames.empty() && keyframes.empty()))
    throw std::invalid_argument("Invalid archive keyframe IDs");
  // A monocular start can move its first reference past blurred takeoff
  // images. Those slots retain the acquisition IDs and carry no poses.
  if (!keyframes.empty() && keyframes.front() != 0) {
    const int first = keyframes.front();
    if (!factory_->geometry()->workingModel()->monocular() ||
        !std::all_of(frames.begin(), frames.begin() + first, [first](const auto& f) {
          return f.status == "placeholder" && f.observations.empty() &&
                 f.anchor == first;
        }))
      throw std::invalid_argument("Invalid archive keyframe IDs");
  }
  auto origins = LandmarkManager::PrepareImport(points.size());
  std::vector<uint8_t> retired(points.size());
  auto anchor_references = track_anchor_references_
                               ? CountAnchorReferences(frames)
                               : std::vector<size_t>{};
  std::vector<FrozenObservationFrame> records;
  records.reserve(frames.size());
  size_t observation_count = 0;
  for (const auto& frame : frames) {
    records.push_back(FreezeObservations(frame));
    observation_count += frame.observations.size();
  }
  InstallObservations(std::move(records), observation_count);
  frames_ = std::move(frames);
  points_ = std::move(points);
  landmarks_.InstallImport(std::move(origins), std::move(retired));
  keyframes_ = std::move(keyframes);
  anchor_references_ = std::move(anchor_references);
  Advance(true);
}

size_t LocalMappingBackend::ReclaimRetiredKeyframePayloads(
    const std::filesystem::path& directory,
    const std::vector<int>& protected_hosts, size_t* reclaimed_bytes) {
  CheckAvailable();
  if (reclaimed_bytes) *reclaimed_bytes = 0;
  if (!reclaim_retired_payloads_ || directory.empty() || pending_) return 0;
  const size_t protected_recent =
      static_cast<size_t>(std::max(2, landmark_window_)) +
      static_cast<size_t>(std::max(0, fixed_ba_window_));
  if (keyframes_.size() <= protected_recent + 1) return 0;

  // Advance through the eligible-age prefix in bounded batches. Temporary
  // host or archive failures are reconsidered when the cursor wraps.
  const size_t candidate_count = keyframes_.size() - protected_recent - 1;
  reclaim_cursor_ %= candidate_count;
  const int id = keyframes_[1 + reclaim_cursor_++];
  const auto& frame = frames_[id];
  if (frame.observations.empty() || !TrackingKeyframeRetired(id) ||
      !LocalBaKeyframeRetired(id) || AnchorReferences(id) != 0 ||
      std::find(protected_hosts.begin(), protected_hosts.end(), id) !=
          protected_hosts.end())
    return 0;

  if (!ArchiveKeyframeObservations(directory, token_.session, frame, *factory_))
    return 0;
  const size_t observations = frame.observations.size();
  try {
    if (ReadArchivedKeyframeObservations(directory, id).size() != observations)
      return 0;
  } catch (const std::runtime_error&) {
    return 0;
  }
  FrozenObservationFrame empty(
      {token_.session, id, true, token_.revision + 1, token_.revision + 1}, {});
  std::filesystem::path archive_path;
  std::vector<int> archived_points;
  if (retain_reclaimed_graph_hosts_) {
    archive_path = directory;
    if (static_cast<size_t>(id) >= archived_keyframe_paths_.size())
      archived_keyframe_paths_.resize(id + 1);
    if (static_cast<size_t>(id) >= archived_observation_points_.size())
      archived_observation_points_.resize(id + 1);
    archived_points.reserve(frame.observations.size());
    for (const auto& observation : frame.observations)
      archived_points.push_back(observation.point);
    archived_landmark_hosts_.resize(points_.size(), -1);
  }
  InstallObservations({std::move(empty)}, 0);
  if (retain_reclaimed_graph_hosts_) {
    archived_keyframe_paths_[id].swap(archive_path);
    for (int point : archived_points) {
      auto& host = archived_landmark_hosts_[point];
      if (host < 0 || id < host) host = id;
    }
    archived_observation_points_[id].swap(archived_points);
  }
  const size_t released_bytes =
      frames_[id].observations.capacity() * sizeof(Observation);
  std::vector<Observation>().swap(frames_[id].observations);
  Advance(true);
  if (reclaimed_bytes) *reclaimed_bytes = released_bytes;
  return observations;
}

std::vector<Observation> LocalMappingBackend::ReadArchivedKeyframeObservations(
    const std::filesystem::path& directory, int frame) const {
  CheckAvailable();
  if (frame < 0 || static_cast<size_t>(frame) >= frames_.size() ||
      !frames_[frame].keyframe)
    throw std::invalid_argument("Invalid archived keyframe ID");
  auto observations = LoadKeyframeObservations(directory, token_.session, frame,
                                               frames_[frame].timestamp,
                                               max_observations_, *factory_);
  for (const auto& observation : observations)
    if (observation.point < 0 ||
        static_cast<size_t>(observation.point) >= points_.size() ||
        !factory_->ValidMeasurement(observation))
      throw std::runtime_error("Invalid archived keyframe measurement");
  return observations;
}
void LocalMappingBackend::RebuildAnchorReferences() {
  anchor_references_ = CountAnchorReferences(frames_);
}
}  // namespace keyframe
