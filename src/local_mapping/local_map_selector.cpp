#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "snapshot_keyframes.h"
#include "tiger_vslam/aliases.h"
#include "tiger_vslam/landmark_quality.h"
#include "tiger_vslam/local_map_snapshot.h"

namespace keyframe {
namespace {
void ValidateBudget(const TrackingBudget& b) {
  if (b.max_frames < 2 || b.max_points < 30 || b.max_observations < 30 ||
      b.max_local_candidates <= 0 || b.max_local_additions <= 0 ||
      b.max_recovery_entries <= 0 || b.pose_iterations <= 0 ||
      b.pose_refine_iterations <= 0 || !std::isfinite(b.soft_time_ms) ||
      b.soft_time_ms < 0)
    throw std::invalid_argument("Invalid tracking budget");
}
size_t ScanLimit(size_t cap) {
  return cap > std::numeric_limits<size_t>::max() / 4
             ? std::numeric_limits<size_t>::max()
             : cap * 4;
}
struct Selection {
  std::vector<StereoFrame> frames;
  std::vector<SnapshotPoint> points;
  SnapshotStatistics statistics;
  std::vector<size_t> observation_counts;
};
class Selector {
 public:
  Selector(LocalMapReadView map, const LocalMapToken& token,
           const TrackingBudget& budget, const StereoFactorFactory& factory,
           const std::function<int(int)>& canonicalize,
           bool trusted_owner = false,
           const std::vector<uint8_t>* retired = nullptr,
           const std::vector<uint8_t>* retired_keyframes = nullptr,
           std::function<LandmarkState(int)> point_state = {},
           std::function<double(int)> birth_quality = {})
      : map_(map),
        token_(token),
        budget_(budget),
        factory_(factory),
        canonicalize_(canonicalize),
        trusted_owner_(trusted_owner),
        retired_(retired),
        retired_keyframes_(retired_keyframes),
        point_state_(std::move(point_state)),
        birth_quality_(std::move(birth_quality)) {
    ValidateBudget(budget);
    if (!factory.geometry() || !factory.noise() || !token.session ||
        token.calibration_version !=
            factory.geometry()->left().workingCalibrationVersion() ||
        token.noise_version != factory.noise()->version())
      throw std::invalid_argument("Snapshot factory context mismatch");
    frames_.reserve(std::min(map.frames.size(), FrameCap()));
    points_.reserve(std::min(map.points.size(), PointCap()));
    frame_ids_.reserve(frames_.capacity());
    // Point IDs are dense in the owner. For much larger maps, keep the
    // scratch space bounded by the configured selection budget.
    if (map.points.size() <= ScanLimit(ScanLimit(PointCap())))
      selected_points_.resize(map.points.size());
    else
      point_ids_.reserve(points_.capacity());
  }
  Selection Build(const SnapshotRequirements& r,
                  const ObservationReadView* index = nullptr) {
    copy_history_ = !trusted_owner_ || r.copy_history_observations;
    summarize_ = r.summarize_keyframes;
    record_anchors_ = r.spatial_keyframes;
    retain_baseline_ = summarize_ && r.spatial_keyframes;
    if (token_.reference_frame >= 0) {
      const auto& reference = Frame(token_.reference_frame);
      if (reference.timestamp != token_.reference_timestamp)
        throw std::invalid_argument("Snapshot reference timestamp mismatch");
      AddFrame(token_.reference_frame, true);
      if (token_.reference_frame > 0) {
        AddFrame(token_.reference_frame - 1, true);
        std::swap(frames_[0], frames_[1]);
        if (!copy_history_)
          std::swap(observation_counts_[0], observation_counts_[1]);
      }
    } else if (!map_.frames.empty()) {
      throw std::invalid_argument("Snapshot token missing reference");
    }
    const size_t requests = std::min(r.point_ids.size(), PointCap());
    if (requests < r.point_ids.size()) stats_.truncated = true;
    for (size_t i = 0; i < requests; ++i) {
      const int id = r.point_ids[i];
      if (retired_ && id >= 0 && static_cast<size_t>(id) < retired_->size() &&
          (*retired_)[id])
        continue;
      if (!AddPoint(id)) stats_.truncated = true;
    }
    const size_t hosts = std::min(r.host_frames.size(), FrameCap());
    // Stereo patch anchors, relocalization and recovery can together request
    // more hosts than fit. Only arbitrate these automatic cache requests.
    // Leave the ordered prefix of explicit pins and uncongested runs intact.
    const size_t reserve = std::clamp<size_t>(FrameCap() / 8, 2, 8);
    const bool crowded = r.spatial_keyframes && r.cache_hosts &&
                         frames_.size() + hosts + 2 + reserve > FrameCap();
    if (!crowded) {
      if (hosts < r.host_frames.size()) stats_.truncated = true;
      for (size_t i = 0; i < hosts; ++i) AddOptionalFrame(r.host_frames[i]);
    }
    // Protect the VI pair. Feedback may already have retired either view.
    if (summarize_ || r.spatial_keyframes) {
      for (const int id : {r.baseline_frame, r.baseline_partner}) {
        if (frames_.size() >= FrameCap() || id < 0 ||
            id > token_.reference_frame ||
            static_cast<size_t>(id) >= map_.frames.size() ||
            !map_.frames[id].keyframe)
          continue;
        if (!r.spatial_keyframes || VisualHistoryFrame(map_, token_, id))
          AddOptionalFrame(id);
      }
    }
    size_t cached = 0;
    if (crowded)
      while (cached < hosts && frames_.size() + reserve < FrameCap())
        AddOptionalFrame(r.host_frames[cached++]);
    record_anchors_ = false;
    stats_.fixed_frames = frames_.size();
    if (r.spatial_keyframes && !frames_.empty() &&
        frames_.size() < FrameCap()) {
      const auto& reference = map_.frames[token_.reference_frame];
      const SnapshotKeyframeQuery query{
          map_,
          token_,
          *factory_.geometry(),
          budget_,
          frames_,
          frame_ids_,
          retired_keyframes_,
          index,
          [&](int id) { return LiveCanonical(id); },
          [&](int id) {
            return PointSelected(id) ? anchored_from_[Slot(id)] : -1;
          },
          PointCap() - points_.size(),
          r.allow_spatial_revisits && reference.status != "imu_bridge" &&
              reference.status != "imu_supported" &&
              !reference.observations.empty()};
      for (int id : RankSnapshotKeyframes(query, stats_)) AddOptionalFrame(id);
    }
    const auto ranked = frames_.size();
    // Give unused geometry slots back to the original cache before filling
    // from recent keyframes. A missing cache entry is safe to skip at lookup.
    if (crowded)
      while (cached < hosts && frames_.size() < FrameCap())
        AddOptionalFrame(r.host_frames[cached++]);
    const size_t recent =
        std::min(map_.keyframes.size(),
                 r.spatial_keyframes ? ScanLimit(FrameCap()) : FrameCap());
    // History outside the recent window is normal selection, not lost work.
    for (size_t i = 0; i < recent && frames_.size() < FrameCap(); ++i) {
      const int id = map_.keyframes[map_.keyframes.size() - 1 - i];
      if (r.spatial_keyframes && !VisualHistoryFrame(map_, token_, id))
        continue;
      AddOptionalFrame(id);
    }
    stats_.temporal_frames = frames_.size() - ranked;
    return {std::move(frames_), std::move(points_), stats_,
            std::move(observation_counts_)};
  }

 private:
  size_t FrameCap() const { return static_cast<size_t>(budget_.max_frames); }
  size_t PointCap() const { return static_cast<size_t>(budget_.max_points); }
  int LiveCanonical(int id) const {
    const auto live = [&](int p) {
      return p >= 0 && static_cast<size_t>(p) < map_.points.size() &&
             (!retired_ || !(*retired_)[p]);
    };
    if (!live(id)) return -1;
    const int canonical = PointSelected(id)
                              ? points_[Slot(id)].canonical_id
                              : (canonicalize_ ? canonicalize_(id) : id);
    return live(canonical) ? canonical : -1;
  }
  bool PointSelected(int id) const {
    return selected_points_.empty() ? point_ids_.count(id) : selected_points_[id];
  }
  void RecordPoint(int id) {
    // One-based slots allow a keyframe to update the canonical point
    // without a second pass over the (possibly elided) measurements.
    const auto slot = static_cast<unsigned>(points_.size());
    if (record_anchors_) anchored_from_.push_back(-1);
    if (selected_points_.empty())
      point_ids_.emplace(id, slot);
    else
      selected_points_[id] = slot;
  }
  size_t Slot(int id) const {
    return (selected_points_.empty() ? point_ids_.at(id)
                                     : selected_points_[id]) -
           1;
  }
  SnapshotPoint& Selected(int id) { return points_[Slot(id)]; }
  void Summarize(int frame, const Observation& o) {
    auto& p = Selected(Selected(o.point).canonical_id);
    // Temporal extremes may be co-located on a return. Preserve an actual
    // separated observation as well, comparing rays to the latest view.
    if (retain_baseline_ && p.last_keyframe >= 0 && frame != p.last_keyframe) {
      const int latest = std::max(frame, p.last_keyframe);
      const int earlier = std::min(frame, p.last_keyframe);
      const Vector3 ray = p.position - map_.frames[latest].pose.Center();
      const auto separation = [&](int other) {
        if (other < 0) return 0.;
        const Vector3 v = p.position - map_.frames[other].pose.Center();
        const double norm = v.squaredNorm();
        return norm > 0 ? ray.cross(v).squaredNorm() / norm : 0.;
      };
      const auto score = separation(earlier);
      if (score > .01 * .01 * ray.squaredNorm() &&
          score > separation(p.baseline_keyframe)) {
        p.baseline_keyframe = earlier;
        p.baseline_pixel = earlier == frame ? o.pixel : p.last_pixel;
      }
    }
    if (p.first_keyframe < 0 || frame < p.first_keyframe) {
      p.first_keyframe = frame;
      p.first_pixel = o.pixel;
    }
    if (frame > p.last_keyframe) {
      p.last_keyframe = frame;
      p.last_pixel = o.pixel;
    }
  }
  const StereoFrame& Frame(int id) const {
    if (id < 0 || static_cast<size_t>(id) >= map_.frames.size() ||
        map_.frames[id].id != id || id > token_.reference_frame)
      throw std::invalid_argument("Invalid dense owner frame ID");
    return map_.frames[id];
  }
  bool AddPoint(int id) {
    if (id < 0 || static_cast<size_t>(id) >= map_.points.size()) return false;
    if (retired_ && (*retired_)[id]) return false;
    if (PointSelected(id)) return true;
    const int canonical = canonicalize_ ? canonicalize_(id) : id;
    if (canonical < 0 || static_cast<size_t>(canonical) >= map_.points.size())
      throw std::invalid_argument("Invalid canonical source point ID");
    if (retired_ && (*retired_)[canonical]) return false;
    const auto& point = map_.points[canonical];
    const auto& position = point.position;
    if (!position.allFinite())
      throw std::invalid_argument("Invalid selected source point");
    const bool new_canonical = canonical != id && !PointSelected(canonical);
    const size_t needed = 1 + static_cast<size_t>(new_canonical);
    if (needed > PointCap() - points_.size()) return false;
    if (new_canonical) {
      points_.push_back({canonical, position, canonical, point.depth_information});
      RecordPoint(canonical);
    }
    points_.push_back({id, position, canonical, point.depth_information});
    RecordPoint(id);
    return true;
  }
  void AddOptionalFrame(int id) {
    if (retired_keyframes_ && id >= 0 &&
        static_cast<size_t>(id) < retired_keyframes_->size() &&
        (*retired_keyframes_)[id])
      return;
    if (frame_ids_.count(id)) return;
    if (frames_.size() == FrameCap() || id < 0 ||
        static_cast<size_t>(id) >= map_.frames.size() ||
        id > token_.reference_frame) {
      stats_.truncated = true;
      return;
    }
    AddFrame(id, copy_history_);
  }
  void RankHistoricalCell(const StereoFrame& source,
                          std::vector<size_t>& cell) {
    if (cell.size() < 2) return;
    struct Ranked {
      size_t index;
      std::tuple<bool, int, double> priority;
    };
    std::vector<Ranked> ranked;
    ranked.reserve(cell.size());
    for (size_t index : cell) {
      const auto& observation = source.observations[index];
      const int point = observation.point;
      bool dormant = false;
      int quality_class = 2;
      double uncertainty = 0;
      if (point >= 0 && static_cast<size_t>(point) < map_.points.size()) {
        auto state = dormant_points_.find(point);
        if (state == dormant_points_.end())
          state = dormant_points_
                      .emplace(point,
                               point_state_(point) == LandmarkState::kDormant)
                      .first;
        dormant = state->second;
        const auto local = source.pose.Transform(map_.points[point].position);
        const auto quality =
            EvaluateLandmarkQuality(factory_, observation, local);
        if (quality.available() && quality.inlier) {
          quality_class = quality.weak_depth ? 1 : 0;
          uncertainty = quality.relative_sigma;
        } else if (std::isfinite(quality.squared_error) && !quality.inlier) {
          quality_class = 3;
        }
      }
      ranked.push_back({index, {dormant, quality_class, uncertainty}});
    }
    std::stable_sort(
        ranked.begin(), ranked.end(),
        [](const auto& a, const auto& b) { return a.priority < b.priority; });
    for (size_t i = 0; i < cell.size(); ++i) cell[i] = ranked[i].index;
  }
  bool PrioritizePointSlots(const StereoFrame& source,
                            const std::array<std::vector<size_t>, 16>& cells,
                            size_t remaining) {
    struct Candidate {
      int point;
      float weight;
      double uncertainty = 0;
    };
    std::array<std::vector<Candidate>, 16> candidates;
    std::unordered_set<int> seen;
    for (size_t i = 0; i < cells.size(); ++i) {
      for (size_t index : cells[i]) {
        const auto& observation = source.observations[index];
        const int point = observation.point;
        if (point >= 0 && static_cast<size_t>(point) < map_.points.size() &&
            !(*retired_)[point] && !PointSelected(point) &&
            seen.insert(point).second)
          candidates[i].push_back({point, observation.weight});
      }
    }
    if (seen.size() <= remaining) return false;
    for (auto& cell : candidates) {
      if (cell.size() < 2) continue;
      for (auto& candidate : cell)
        candidate.uncertainty = birth_quality_(candidate.point);
      std::stable_sort(cell.begin(), cell.end(),
                       [](const auto& a, const auto& b) {
                         if (a.uncertainty != b.uncertainty)
                           return a.uncertainty < b.uncertainty;
                         return a.weight > b.weight;
                       });
    }
    // Only new point IDs compete for point slots. The later observation pass
    // retains already-selected points and preserves the frame's order.
    for (size_t round = 0, visited = 0;
         visited < seen.size() && points_.size() < PointCap(); ++round) {
      for (const auto& cell : candidates) {
        if (round >= cell.size()) continue;
        ++visited;
        AddPoint(cell[round].point);
        if (points_.size() == PointCap()) break;
      }
    }
    return true;
  }
  void AddFrame(int id, bool copy_observations) {
    if (frame_ids_.count(id)) return;
    const auto& source = Frame(id);
    ++stats_.frames_scanned;
    // Copy pose and metadata, never the source's unbounded observation vector.
    StereoFrame frame;
    frame.id = source.id;
    frame.timestamp = source.timestamp;
    frame.pose = source.pose;
    frame.keyframe = source.keyframe;
    frame.anchor = source.anchor;
    frame.from_anchor = source.from_anchor;
    frame.status = source.status;
    const size_t cap = static_cast<size_t>(budget_.max_observations);
    const size_t scanned = std::min(source.observations.size(), ScanLimit(cap));
    // Once all point slots are assigned, a host with metadata only needs the
    // number of its observations that refer to those slots. Cell order can
    // affect which observations are kept, but cannot change this count.
    const bool summarize = summarize_ && source.keyframe &&
                           source.status != "imu_bridge" && source.status != "imu_supported";
    const bool anchor = record_anchors_ && source.status != "imu_bridge" &&
                        source.status != "imu_supported" &&
                        (source.keyframe || id >= token_.reference_frame - 1);
    const bool count_only = !copy_observations && !summarize && !anchor &&
                            points_.size() == PointCap();
    size_t retained = 0;
    auto& cells = cells_;
    for (auto& cell : cells) cell.clear();
    const auto& geometry = factory_.geometry()->left();
    for (size_t i = 0; i < scanned; ++i) {
      const auto& o = source.observations[i];
      // Owner mutations validate measurements before installation. Keep cheap
      // immutable-context/scalar checks here, without repeating camera inverse
      // projection and covariance factorization over the selected history.
      const bool valid =
          trusted_owner_
              ? o.binding && o.binding->geometry == factory_.geometry() &&
                    o.binding->noise == factory_.noise() &&
                    std::isfinite(o.pixel.x) && std::isfinite(o.pixel.y) &&
                    std::isfinite(o.right) && std::isfinite(o.right_y) &&
                    std::isfinite(o.weight) && o.weight > 0
              : factory_.ValidMeasurement(o);
      if (!valid || o.binding->session != token_.session ||
          o.binding->frame != source.id ||
          o.binding->timestamp != source.timestamp)
        throw std::invalid_argument("Invalid source observation context");
      if (count_only) {
        const int point = o.point;
        retained += point >= 0 && static_cast<size_t>(point) < map_.points.size() &&
                    PointSelected(point);
        continue;
      }
      const int x = static_cast<int>(
          std::clamp(double(o.pixel.x) / geometry.width(), 0., .999999) * 4);
      const int y = static_cast<int>(
          std::clamp(double(o.pixel.y) / geometry.height(), 0., .999999) * 4);
      cells[y * 4 + x].push_back(i);
    }
    // Keep the reference pair's order for temporal tracking. Quality only
    // resolves contention in historical keyframes, within each image cell.
    if (source.keyframe && id < token_.reference_frame - 1) {
      const size_t remaining = PointCap() - points_.size();
      if (remaining && point_state_ && scanned > cap) {
        bool ranked = false;
        for (auto& cell : cells) {
          if (cell.size() < 2) continue;
          RankHistoricalCell(source, cell);
          ranked = true;
        }
        if (ranked) ++stats_.quality_ranked_frames;
      } else if (remaining && birth_quality_ && scanned > remaining &&
                 PrioritizePointSlots(source, cells, remaining)) {
        ++stats_.quality_ranked_frames;
      }
    }
    stats_.observations_scanned += scanned;
    if (copy_observations)
      frame.observations.reserve(std::min(source.observations.size(), cap));
    retained = std::min(retained, cap);
    for (size_t round = 0, visited = 0;
         !count_only && visited < scanned && retained < cap; ++round) {
      for (const auto& cell : cells) {
        if (round >= cell.size()) continue;
        ++visited;
        const auto& o = source.observations[cell[round]];
        if (!AddPoint(o.point)) continue;
        if (anchor) {
          int& from = anchored_from_[Slot(Selected(o.point).canonical_id)];
          from = std::max(from, id);
        }
        if (summarize) Summarize(id, o);
        ++retained;
        if (copy_observations) frame.observations.push_back(o);
        if (retained == cap) break;
      }
    }
    const size_t dropped = source.observations.size() - retained;
    stats_.observations_dropped += dropped;
    if (dropped) stats_.truncated = true;
    frame_ids_.insert(id);
    if (!copy_history_) observation_counts_.push_back(retained);
    frames_.push_back(std::move(frame));
  }
  LocalMapReadView map_;
  const LocalMapToken& token_;
  const TrackingBudget& budget_;
  const StereoFactorFactory& factory_;
  const std::function<int(int)>& canonicalize_;
  std::vector<StereoFrame> frames_;
  std::vector<SnapshotPoint> points_;
  std::vector<size_t> observation_counts_;
  std::array<std::vector<size_t>, 16> cells_;
  std::unordered_set<int> frame_ids_;
  std::unordered_map<int, unsigned> point_ids_;
  std::vector<unsigned> selected_points_;
  std::vector<int> anchored_from_;
  bool record_anchors_ = false;
  bool retain_baseline_ = false;
  SnapshotStatistics stats_;
  bool copy_history_ = true;
  bool summarize_ = false;
  bool trusted_owner_;
  const std::vector<uint8_t>* retired_;
  const std::vector<uint8_t>* retired_keyframes_;
  std::function<LandmarkState(int)> point_state_;
  std::function<double(int)> birth_quality_;
  std::unordered_map<int, bool> dormant_points_;
};
}  // namespace
std::shared_ptr<const LocalMapSnapshot> BuildLocalMapSnapshot(
    LocalMapReadView map, const LocalMapToken& token,
    const SnapshotRequirements& requirements, const TrackingBudget& budget,
    const StereoFactorFactory& factory,
    const std::function<int(int)>& canonicalize) {
  auto selected =
      Selector(map, token, budget, factory, canonicalize).Build(requirements);
  return LocalMapSnapshot::Create(token, std::move(selected.frames),
                                  std::move(selected.points),
                                  selected.statistics);
}
std::shared_ptr<const LocalMapSnapshot> LocalMappingBackend::CaptureSnapshot(
    const SnapshotRequirements& requirements, const TrackingBudget& budget,
    const std::function<int(int)>& canonicalize) {
  CheckAvailable();
  capturing_ = true;
  try {
    std::function<LandmarkState(int)> point_state;
    std::function<double(int)> birth_quality;
    if (retire_orphans_) {
      point_state = [this](int id) { return PointStateUnchecked(id); };
      birth_quality = [this](int id) {
        return BirthRelativeSigmaUnchecked(id);
      };
    }
    auto resolve = canonicalize;
    if (local_landmark_aliases_) {
      resolve = [&](int id) {
        const int canonical = local_landmark_aliases_->Canonical(id);
        return canonicalize ? canonicalize(canonical) : canonical;
      };
    }
    std::optional<ObservationReadView> index;
    if (requirements.spatial_keyframes)
      index.emplace(observation_root_, &observations_);
    auto selected =
        Selector({frames_, points_, keyframes_}, token_, budget, *factory_,
                 resolve, true, &landmarks_.retired_, &tracking_retired_,
                 std::move(point_state), std::move(birth_quality))
            .Build(requirements, index ? &*index : nullptr);
    auto result = std::shared_ptr<const LocalMapSnapshot>(new LocalMapSnapshot(
        token_, std::move(selected.frames), std::move(selected.points),
        selected.statistics, false, std::move(selected.observation_counts)));
    capturing_ = false;
    return result;
  } catch (...) {
    // Capture has no writes: a throwing canonicalizer must neither fence the
    // owner nor advance its token, and must release the guard for later work.
    capturing_ = false;
    throw;
  }
}
}  // namespace keyframe
