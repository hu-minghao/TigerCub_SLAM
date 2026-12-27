#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "../frontend/photometric_patch.h"
#include "../optimization/vislam_projection.h"
#include "tiger_vslam/exposure_temporal_flow.h"
#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/stereo_local_map.h"

namespace keyframe {
namespace {
size_t Remaining(int cap, size_t used) {
  return cap > 0 && used < static_cast<size_t>(cap)
             ? static_cast<size_t>(cap) - used
             : 0;
}
size_t ImageSearchBudget(const TrackingBudget& budget,
                         const TrackingWorkStatistics& work) {
  return Remaining(budget.max_local_candidates,
                   work.projection_attempts + work.map_patch_attempts +
                       work.anchor_attempts + work.mature_attempts);
}

bool Inside(const Eigen::Vector2d& p, const cv::Mat& image) {
  return p.allFinite() && p.x() >= 10 && p.y() >= 10 &&
         p.x() < image.cols - 10 && p.y() < image.rows - 10;
}

// Work directly in the working image, including rear-facing KB4 rays.
// Illumination and translation are fitted jointly on the warped patch.
bool Align(const cv::Mat& source, cv::Point2f pixel, const cv::Mat& image,
           const Eigen::Matrix2d& warp, cv::Point2f& target,
           double correlation) {
  PhotometricPatch patch, reverse;
  auto back = pixel;
  return patch.Read(source, pixel) &&
         patch.Align(image, warp, target, correlation) &&
         reverse.Read(image, target) &&
         reverse.Align(source, warp.inverse(), back, correlation) &&
         cv::norm(back - pixel) <= .35;
}
}  // namespace

std::vector<size_t> RecentMapTracker::AlignMature(
    const StereoImages& images, StereoFrame& current,
    const LocalMapSnapshot& snapshot, TrackingWorkStatistics& work) const {
  if (!factory_ || images_.empty() || images.left.empty()) return {};
  const auto& mask = images.left_mask;
  if (!mask.empty() &&
      (mask.type() != CV_8UC1 || mask.size() != images.left.size()))
    throw std::invalid_argument("Invalid anchor measurement mask");
  const inertial::ViewProjection camera(camera_,
                                        context_ ? &context_->rig() : nullptr);
  struct Track {
    size_t index;
    const cv::Mat* reference;
    cv::Point2f source, target;
    Eigen::Matrix2d warp;
    bool accepted = false;
  };
  std::vector<Track> tracks;
  const auto capacity = std::min<size_t>(48, ImageSearchBudget(budget_, work));
  tracks.reserve(std::min(current.observations.size(), capacity));
  // Rotate the starting track to avoid spending every frame's budget on
  // the same prefix. The original order and measurement identity are kept.
  for (size_t i = 0;
       i < current.observations.size() && tracks.size() < capacity; ++i) {
    const auto j = (i + current.id * capacity) % current.observations.size();
    const auto& o = current.observations[j];
    const auto* point = snapshot.FindPoint(o.point);
    if (point && point->canonical_id != point->id)
      point = snapshot.FindPoint(point->canonical_id);
    if (!point || o.right >= 0 || point->first_keyframe < 0 ||
        point->first_keyframe >= point->last_keyframe)
      continue;
    const auto* first = snapshot.FindFrame(point->first_keyframe);
    const auto* last = snapshot.FindFrame(point->last_keyframe);
    if (!first || !last || !first->keyframe || !last->keyframe) continue;
    const auto& x = point->position;
    const Vector3 first_ray = (x - first->pose.Center()).normalized();
    const Vector3 last_ray = (x - last->pose.Center()).normalized();
    if ((first_ray - last_ray).squaredNorm() < .01 * .01) continue;
    const Vector3 local = current.pose.Transform(x);
    if (camera.Error(local, o.pixel) > 4.) continue;
    // Prefer the old anchor to break the LK chain. A nearer keyframe is
    // safer when perspective change would make the local warp unreliable.
    for (auto* host : {first, last}) {
      const auto entry = images_.find(host->id);
      const auto age = current.timestamp - host->timestamp;
      if (entry == images_.end() ||
          entry->second.timestamp != host->timestamp || age < 100000000 ||
          age > 4000000000LL)
        continue;
      const auto pixel = host == first ? point->first_pixel : point->last_pixel;
      const Vector3 origin = host->pose.Transform(x);
      const double ratio = local.norm() / origin.norm();
      if (ratio < .67 || ratio > 1.5 || camera.Error(origin, pixel) > 1.5)
        continue;
      tracks.push_back({j, &entry->second.image, pixel, o.pixel,
                        camera.Warp(x, host->pose, current.pose)});
      break;
    }
  }
  const auto refine = [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      auto& t = tracks[i];
      const auto initial = t.target;
      t.accepted =
          Align(*t.reference, t.source, images.left, t.warp, t.target, .94) &&
          cv::norm(t.target - initial) < .8 &&
          (mask.empty() ||
           mask.at<uchar>(cvRound(t.target.y), cvRound(t.target.x)));
    }
  };
  if (parallel_ && tracks.size() >= 8)
    parallel_->Run(tracks.size(), refine);
  else
    refine(0, tracks.size());
  std::vector<size_t> indices;
  indices.reserve(tracks.size());
  for (const auto& t : tracks) {
    if (!t.accepted) continue;
    current.observations[t.index].pixel = t.target;
    indices.push_back(t.index);
  }
  work.anchor_attempts += tracks.size();
  work.anchor_aligned += indices.size();
  return indices;
}

int RecentMapTracker::MatchMature(const StereoImages& images,
                                  StereoFrame& current,
                                  const LocalMapSnapshot& snapshot,
                                  double meters_per_unit,
                                  const std::unordered_set<int>& excluded,
                                  TrackingWorkStatistics& work) const {
  if (!factory_ || images_.empty() || images.left.empty() ||
      !std::isfinite(meters_per_unit) || !(meters_per_unit > 0))
    return 0;
  const auto& mask = images.left_mask;
  if (!mask.empty() &&
      (mask.type() != CV_8UC1 || mask.size() != images.left.size()))
    throw std::invalid_argument("Invalid monocular projection mask");
  // Search only after an independent visual pose fit. Cheap geometry can
  // scan the bounded snapshot; expensive image comparisons share the quota
  // with history recovery and the pre-PnP patch cache.
  const size_t slots = std::min(
      {size_t{10},
       Remaining(budget_.max_observations, current.observations.size()),
       Remaining(budget_.max_local_additions,
                 work.map_patch_matches + work.added_observations)});
  const size_t attempts =
      std::min<size_t>(40, ImageSearchBudget(budget_, work));
  if (!slots || !attempts) return 0;
  const auto& context = *factory_->geometry()->workingModel();
  const auto& rig = context.rig();
  const inertial::ViewProjection camera(camera_, context_ ? &rig : nullptr);
  struct Candidate {
    const SnapshotPoint* point;
    const StereoFrame* host;
    const cv::Mat* image;
    cv::Point2f pixel;
    double score;
  };
  std::array<std::vector<Candidate>, 16> cells;
  std::array<int, 16> coverage{};
  const auto cell = [&](const cv::Point2f& p) {
    return 4 * std::clamp(int(4 * p.y / images.left.rows), 0, 3) +
           std::clamp(int(4 * p.x / images.left.cols), 0, 3);
  };
  std::unordered_set<int> present;
  present.reserve(current.observations.size());
  for (const auto& o : current.observations) {
    if (const auto* p = snapshot.FindPoint(o.point))
      present.insert(p->canonical_id);
    ++coverage[cell(o.pixel)];
  }
  for (const auto& p : snapshot.points()) {
    if (p.canonical_id != p.id || p.first_keyframe < 0 ||
        p.first_keyframe >= p.last_keyframe || present.count(p.id) ||
        excluded.count(p.id))
      continue;
    // Most historical points have already left a moving camera's field
    // of view. Cull those before the frame and image cache lookups.
    const Vector3 local = current.pose.Transform(p.position);
    const double range = meters_per_unit * local.norm();
    Eigen::Vector2d predicted, observed;
    if (!(range >= context.minLandmarkRange() && range <= 100)) continue;
    ++work.mature_projected;
    if (!rig.ProjectLeft(local, predicted) || !Inside(predicted, images.left))
      continue;
    ++work.mature_visible;
    const auto* host = snapshot.FindFrame(p.last_keyframe);
    const auto* first = snapshot.FindFrame(p.first_keyframe);
    if (!host || !first || !host->keyframe || !first->keyframe ||
        current.timestamp <= host->timestamp)
      continue;
    const auto cached = images_.find(host->id);
    if (cached == images_.end() || cached->second.timestamp != host->timestamp)
      continue;
    const Vector3 in_host = host->pose.Transform(p.position);
    const Eigen::Vector2d measured(p.last_pixel.x, p.last_pixel.y);
    if (!rig.ProjectLeft(in_host, observed) ||
        !Inside(measured, cached->second.image) ||
        (observed - measured).squaredNorm() > 4.)
      continue;
    // As in the VI window depth test, two views from a parked camera
    // provide no new depth. Compute rays in one map revision and scale.
    const Vector3 ray = (p.position - host->pose.Center()).normalized();
    const Vector3 start = (p.position - first->pose.Center()).normalized();
    const double parallax = (ray - start).norm();
    if (!(parallax >= .01) ||
        ray.dot((p.position - current.pose.Center()).normalized()) < .9)
      continue;
    const cv::Point2f pixel(predicted.x(), predicted.y());
    const double score = std::min(parallax, .12) * p.depth_information /
                         (1. + (observed - measured).squaredNorm());
    cells[cell(pixel)].push_back(
        {&p, host, &cached->second.image, pixel, score});
    ++work.mature_candidates;
  }
  // Prioritize cells with sparse temporal flow, then well-triangulated
  // points, using the ID to make ties independent of hash iteration order.
  for (auto& entries : cells)
    std::sort(entries.begin(), entries.end(),
              [](const Candidate& a, const Candidate& b) {
                return a.score == b.score ? a.point->id > b.point->id
                                          : a.score < b.score;
              });
  int added = 0;
  for (size_t i = 0; i < attempts && static_cast<size_t>(added) < slots; ++i) {
    int best = -1;
    for (int j = 0; j < 16; ++j)
      if (!cells[j].empty() && (best < 0 || coverage[j] < coverage[best]))
        best = j;
    if (best < 0) break;
    const auto candidate = cells[best].back();
    cells[best].pop_back();
    ++coverage[best];
    ++work.mature_attempts;
    auto pixel = candidate.pixel;
    const auto& point = *candidate.point;
    const auto& reference = *candidate.image;
    const auto& source = point.last_pixel;
    if (!RefinePhotometricPatch(reference, images.left, source, pixel, 3) ||
        cv::norm(pixel - candidate.pixel) > 1.5 ||
        (!mask.empty() && !mask.at<uchar>(cvRound(pixel.y), cvRound(pixel.x))))
      continue;
    const auto warp =
        camera.Warp(point.position, candidate.host->pose, current.pose);
    if (!Align(reference, source, images.left, warp, pixel, .94) ||
        cv::norm(pixel - candidate.pixel) > 1.5 ||
        (!mask.empty() && !mask.at<uchar>(cvRound(pixel.y), cvRound(pixel.x))))
      continue;
    if (std::any_of(current.observations.begin(), current.observations.end(),
                    [&](const auto& o) {
                      return std::abs(o.pixel.x - pixel.x) < 3 &&
                             std::abs(o.pixel.y - pixel.y) < 3;
                    }))
      continue;
    current.observations.push_back({point.id, pixel, -1, -1});
    if (current.timestamp - candidate.host->timestamp > 4000000000LL)
      ++work.mature_older_matches;
    ++added;
  }
  work.mature_matches += added;
  return added;
}
}  // namespace keyframe
