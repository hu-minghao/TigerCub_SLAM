#ifndef TIGER_VSLAM_LOCAL_MAPPING_BACKEND_H_
#define TIGER_VSLAM_LOCAL_MAPPING_BACKEND_H_

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

#include "tiger_vslam/landmark_manager.h"
#include "tiger_vslam/local_mapping_types.h"
#include "tiger_vslam/observation_store.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace keyframe {
class InsufficientKeyframeSupport : public std::runtime_error {
 public:
  InsufficientKeyframeSupport(size_t tracked, size_t seeds)
      : std::runtime_error(
            "Too few stereo landmarks: tracked=" + std::to_string(tracked) +
            ", seeds=" + std::to_string(seeds)),
        tracked_count(tracked),
        seed_count(seeds) {}
  const size_t tracked_count;
  const size_t seed_count;
};
class BundleWorker;
class AliasRevision;
class LocalMapSnapshot;
struct SnapshotRequirements;
struct TrackingBudget;
struct BundleSubmitMetrics;
struct CrossKeyframeMatch;
struct CrossKeyframeLink;
struct LocalMultiviewStatistics;
struct StereoGraphGeometry;
class StereoMapFusion;
// Borrowed owner-thread views expire at the next write. A writer callback must
// not retain references/pointers, call back into the owner, or append
// frames/IDs.
struct LocalMapReadView {
  const std::vector<StereoFrame>& frames;
  const std::vector<Landmark>& points;
  const std::vector<int>& keyframes;
};
struct VislamPointUpdate {
  int id;
  Vector3 position;
  std::optional<float> promoted_information = std::nullopt;
};
struct LocalMapWriteView {
  std::vector<StereoFrame>& frames;
  std::vector<Landmark>& points;
  std::vector<int>& keyframes;
};
bool AcceptMapFeedback(const MapFeedbackTag& tag, const LocalMapToken& current,
                       LocalMapReadView map, std::string* reason);
struct MapFeedbackEvent {
  MapFeedbackTag tag;
  bool applied = false, geometry_changed = false;
  std::string reason;
};
enum class KeyframeStage {
  kProposed,
  kAccepted,
  kProcessed,
  kCancelled,
  kRejected,
  kDeferred,
  kRetryRequired
};
struct KeyframeTicket {
  SessionId owner = 0;
  uint64_t serial = 0;
};
struct KeyframeEvent {
  KeyframeTicket ticket;
  int frame = -1;
  int64_t timestamp = 0;
  LocalMapToken source;
  uint32_t reasons = 0;
  KeyframeStage stage = KeyframeStage::kProposed;
  std::string reason;
};
struct KeyframeAdmission {
  KeyframeStage stage = KeyframeStage::kRejected;
  std::optional<KeyframeTicket> ticket;
  std::string reason;
};
class LocalMappingBackend {
 public:
  LocalMappingBackend(Camera camera, const StereoConfig& config,
                      SessionId session,
                      std::shared_ptr<const StereoFactorFactory> factory,
                      bool loop_fusion = false);
  LocalMappingBackend(const LocalMappingBackend&) = delete;
  LocalMappingBackend& operator=(const LocalMappingBackend&) = delete;
  LocalMapReadView Read() const;
  LandmarkOriginSnapshot LandmarkOrigins() const;
  ObservationRange Observations(int frame) const;
  std::vector<int> Observers(int point) const;
  std::optional<std::vector<int>> BoundedObservers(int point,
                                                   size_t max_candidates) const;
  size_t KeyframeSupport(int point) const;
  size_t AnchorReferences(int frame) const;
  void RetireTrackingKeyframe(int frame);
  bool TrackingKeyframeRetired(int frame) const;
  size_t RetiredTrackingKeyframes() const;
  void RetireLocalBaKeyframe(int frame);
  bool LocalBaKeyframeRetired(int frame) const;
  size_t ReclaimRetiredKeyframePayloads(const std::filesystem::path& directory,
                                        const std::vector<int>& protected_hosts,
                                        size_t* reclaimed_bytes = nullptr);
  std::vector<Observation> ReadArchivedKeyframeObservations(
      const std::filesystem::path& directory, int frame) const;
  const std::vector<int>& ArchivedLandmarkHosts() const;
  const std::vector<std::vector<int>>& ArchivedObservationPoints() const;
  std::optional<std::vector<Observation>> LoadLoopArchiveEvidence(
      int frame) const;
  const StereoFactorFactory& FactorFactory() const { return *factory_; }
  bool UsesRawImages() const { return uses_raw_images_; }
  LandmarkState PointState(int point) const;
  std::vector<LandmarkDisplaySample> SampleLandmarksForDisplay(
      size_t limit = 2000, size_t observer_budget = 0) const;
  size_t RetiredLandmarkCount() const;
  std::shared_ptr<const AliasRevision> LocalLandmarkAliases() const;
  LocalMultiviewStatistics RefineLocalLandmarks(const LocalMapToken& source,
                                                size_t cursor);
  size_t CommitLocalLandmarkFusion(
      const LocalMapToken& source,
      const std::vector<std::pair<int, int>>& pairs);
  ObservationIndexStatistics ObservationStatistics() const;
  // Captures only this validated owner's values. The canonicalizer must be
  // pure; nested owner access is rejected until capture completes.
  std::shared_ptr<const LocalMapSnapshot> CaptureSnapshot(
      const SnapshotRequirements& requirements, const TrackingBudget& budget,
      const std::function<int(int)>& canonicalize = {});
  LocalMapToken CurrentToken() const;
  BackendResources Resources() const;
  void UpdateOptimizationLoad(BackendLoadFeedback feedback);
  KeyframeAdmission Admit(KeyframeProposal proposal,
                          bool allow_ancestor_source = false);
  const StereoFrame& Process(KeyframeTicket ticket);
  // Append cross-keyframe points to the latest committed keyframe and their
  // host keyframes in one observation-index transaction.
  size_t CommitCrossKeyframeLandmarks(
      const LocalMapToken& source,
      const std::vector<CrossKeyframeMatch>& matches, int keyframe = -1);
  const std::vector<cv::Point2f>& DeferredStereoPixels() const {
    CheckAvailable();
    return deferred_stereo_pixels_;
  }
  const std::vector<MonoCandidate>& TemporalCandidates(int keyframe) const;
  size_t CommitCrossKeyframeLinks(const LocalMapToken& source,
                                  const std::vector<CrossKeyframeLink>& links);
  bool Cancel(KeyframeTicket ticket, const std::string& reason);
  void CancelPending(const std::string& reason);
  std::vector<KeyframeEvent> TakeEvents();
  const StereoFrame& CommitOrdinary(StereoFrame frame,
                                    const LocalMapToken& source,
                                    bool allow_ancestor_source = false);
  // Diagnostic count of commits/admissions accepted from an ancestor snapshot.
  size_t OldSnapshotCommits() const;
  // true means an actual geometry, observation or alias change. No-op callbacks
  // return false and must not mutate the map. Exceptions fence all further
  // map access/commits; legacy
  // writes are not rolled back. Only Process/CommitOrdinary may append IDs.
  void ApplyLegacyUpdate(const std::string& reason,
                         const std::function<bool(LocalMapWriteView)>& update);
  // Installs validated candidates and the observation index as one owner
  // update. On success the candidate vectors hold the displaced map values.
  bool CommitGlobalCorrection(const LocalMapToken& source,
                              std::vector<StereoFrame>& candidate_frames,
                              std::vector<Landmark>& candidate_points);
  // Geometry-only owner transaction. Pose IDs are chronological and include
  // the current frame. Update attached ordinary frames without touching pixels.
  bool CommitVislamGeometry(
      const LocalMapToken& source,
      const std::vector<std::pair<int, CameraPose>>& poses,
      const std::vector<VislamPointUpdate>& points);
  bool CommitGlobalGeometry(const LocalMapToken& source,
                            const StereoGraphGeometry& geometry);
  bool SynchronizeLandmarkAliases(const StereoMapFusion& fusion);
  BundleSubmitMetrics ApplyBundleFeedback(BundleWorker& worker,
                                          bool finish = false);
  std::vector<MapFeedbackEvent> TakeFeedbackEvents();
  void Import(std::vector<StereoFrame> frames, std::vector<Landmark> points,
              std::vector<int> keyframes);

 private:
  struct Pending {
    KeyframeTicket ticket;
    KeyframeProposal proposal;
    bool ancestor_source = false;
  };
  FrozenObservationFrame FreezeObservations(const StereoFrame& frame) const;
  bool ObservationsMatch(const StereoFrame& frame) const;
  void InstallObservations(std::vector<FrozenObservationFrame> frames,
                           size_t observation_count);
  void RecordObservationUpdate(size_t frames, size_t observations) noexcept;
  void RebuildAnchorReferences();
  void CheckCrossKeyframeSource(const LocalMapToken& source) const;
  void CheckThread() const;
  void CheckAvailable() const;
  LandmarkState PointStateUnchecked(int point) const;
  std::optional<LandmarkState> PointStateWithObserverBudget(
      int point, size_t budget) const;
  double BirthRelativeSigmaUnchecked(int point) const;
  bool Matches(KeyframeTicket ticket) const;
  std::string ValidateSource(const StereoFrame& frame,
                             const LocalMapToken& source,
                             bool allow_ancestor = false,
                             bool* rebased = nullptr) const;
  void ValidateFrame(const StereoFrame& frame, size_t point_count) const;
  void Stamp(StereoFrame& frame, std::array<double, 2> exposure = {0, 0});
  void Advance(bool geometry);
  void Record(const KeyframeProposal& proposal, KeyframeTicket ticket,
              KeyframeStage stage, const std::string& reason = {});
  void CancelInternal(const std::string& reason);
  std::optional<MapFeedbackTag> last_feedback_;
  std::vector<MapFeedbackEvent> feedback_events_;
  Camera camera_;
  size_t max_observations_;
  bool retire_orphans_;
  bool track_anchor_references_;
  bool reclaim_retired_payloads_;
  bool retain_reclaimed_graph_hosts_;
  bool uses_raw_images_;
  bool select_stereo_quality_;
  bool weak_depth_rescue_;
  bool sparse_vi_stereo_;
  bool cross_keyframe_landmarks_;
  std::vector<cv::Point2f> deferred_stereo_pixels_;
  int last_cross_birth_frame_ = -1;
  size_t last_cross_birth_count_ = 0;
  int landmark_window_;
  int fixed_ba_window_;
  size_t reclaim_cursor_ = 0;
  std::shared_ptr<const StereoFactorFactory> factory_;
  ObservationPublisher publisher_;
  ObservationOverlay observations_;
  std::shared_ptr<const ObservationSnapshot> observation_root_;
  ObservationIndexStatistics observation_statistics_;
  const std::thread::id thread_;
  const SessionId owner_;
  LocalMapToken token_;
  bool writing_ = false, capturing_ = false, failed_ = false;
  uint64_t serial_ = 0;
  size_t old_snapshot_commits_ = 0;
  std::optional<Pending> pending_;
  std::optional<BackendLoadFeedback> optimization_;
  std::vector<KeyframeEvent> events_;
  std::vector<StereoFrame> frames_;
  std::vector<Landmark> points_;
  LandmarkManager landmarks_;
  std::shared_ptr<const AliasRevision> local_landmark_aliases_;
  std::vector<int> keyframes_;
  std::unordered_map<int, std::vector<MonoCandidate>> mono_candidates_;
  std::vector<size_t> anchor_references_;
  std::vector<uint8_t> tracking_retired_;
  std::vector<int> archived_landmark_hosts_;
  std::vector<std::filesystem::path> archived_keyframe_paths_;
  std::vector<std::vector<int>> archived_observation_points_;
};
}  // namespace keyframe
#endif
