#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>
#include <unordered_set>

#include "../frontend/seeded_flow.h"
#include "tiger_vslam/keyframe_neighborhood.h"
#include "tiger_vslam/exposure_temporal_flow.h"
#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/stereo_local_map.h"
#include "tiger_vslam/stereo_patch_geometry.h"
namespace keyframe {
namespace {
bool Inside(const Eigen::Vector2d& p, const cv::Mat& image) {
  return p.allFinite() && p.x() >= 10 && p.y() >= 10 &&
         p.x() < image.cols - 10 && p.y() < image.rows - 10;
}
double Sample(const cv::Mat& image, const Eigen::Vector2d& p) {
  const int x = static_cast<int>(p.x()), y = static_cast<int>(p.y());
  const double a = p.x() - x, b = p.y() - y;
  return (1 - b) * ((1 - a) * image.at<unsigned char>(y, x) +
                    a * image.at<unsigned char>(y, x + 1)) +
         b * ((1 - a) * image.at<unsigned char>(y + 1, x) +
              a * image.at<unsigned char>(y + 1, x + 1));
}
bool PatchConsistent(const StereoModelContext& context,
                     const CameraPose& relative, const Vector3& host_point,
                     const cv::Point2f& host_pixel, const cv::Point2f& tracked,
                     const cv::Mat& host, const cv::Mat& current) {
  const Vector3 normal = context.legacyCompatible()
                             ? Vector3::UnitZ().eval()
                             : host_point.normalized().eval();
  const double distance = normal.dot(host_point);
  const auto warp = [&](const Eigen::Vector2d& pixel, Eigen::Vector2d& result) {
    Vector3 ray;
    return context.rig().UnprojectLeft(pixel, ray) &&
           WarpHostRay(context, relative, normal, distance, ray, result);
  };
  Eigen::Vector2d center;
  if (!warp({host_pixel.x, host_pixel.y}, center))
    return false;
  const Eigen::Vector2d shift = Eigen::Vector2d(tracked.x, tracked.y) - center;
  double source_sum = 0, target_sum = 0, source_squared = 0,
         target_squared = 0, cross = 0;
  int count = 0;
  for (int y = -3; y <= 3; ++y)
    for (int x = -3; x <= 3; ++x) {
      Eigen::Vector2d warped = center;
      if ((x || y) && !warp({host_pixel.x + x, host_pixel.y + y}, warped))
        return false;
      warped += shift;
      const Eigen::Vector2d source(host_pixel.x + x, host_pixel.y + y);
      if (!Inside(warped, current) || !Inside(source, host)) return false;
      const double a = Sample(host, source), b = Sample(current, warped);
      if (a < 5 || b < 5 || a > 250 || b > 250) continue;
      source_sum += a;
      target_sum += b;
      source_squared += a * a;
      target_squared += b * b;
      cross += a * b;
      ++count;
    }
  if (count < 25) return false;
  const double source_var = source_squared - source_sum * source_sum / count;
  const double target_var = target_squared - target_sum * target_sum / count;
  return source_var > count * 16 && target_var > count * 16 &&
         (cross - source_sum * target_sum / count) > .83 * std::sqrt(source_var * target_var);
}
}  // namespace
RecentMapTracker::RecentMapTracker(
    Camera camera, std::shared_ptr<const StereoModelContext> context,
    std::shared_ptr<const StereoFactorFactory> factory, TrackingBudget budget,
    FeatureParallelExecutor* parallel)
    : camera_(camera),
      matcher_(camera),
      context_(std::move(context)),
      factory_(std::move(factory)),
      budget_(budget),
      parallel_(parallel) {
  if (!factory_ || !factory_->geometry() || !factory_->noise() ||
      (factory_->kind() == StereoFactorKind::kModelPixel) != bool(context_) ||
      (context_ && context_ != factory_->geometry()->workingModel()))
    throw std::invalid_argument(
        "Local projection needs consistent bound geometry");
}
SnapshotRequirements RecentMapTracker::Requirements(size_t max_hosts) const {
  SnapshotRequirements requirements;
  for (auto it = images_.rbegin();
       it != images_.rend() && requirements.host_frames.size() < max_hosts;
       ++it)
    if (it->second.timestamp >= recovery_cutoff_)
      requirements.host_frames.push_back(it->first);
  return requirements;
}
int RecentMapTracker::Refine(const StereoImages& images, StereoFrame& current,
                             const LocalMapSnapshot& snapshot,
                             StereoFrontend& frontend,
                             const StereoOptimizer& optimizer,
                             const std::function<void(StereoFrame&)>& prepare,
                             TrackingWorkStatistics* statistics,
                             const std::unordered_set<int>& excluded_points,
                             PoseDiagnostics* recovery_pose) const {
  StereoLkPyramids stereo_pyramids(images);
  return Refine(stereo_pyramids, current, snapshot, frontend, optimizer,
                prepare, statistics, excluded_points, recovery_pose);
}

int RecentMapTracker::Refine(
    StereoLkPyramids& stereo_pyramids, StereoFrame& current,
    const LocalMapSnapshot& snapshot, StereoFrontend& frontend,
    const StereoOptimizer& optimizer,
    const std::function<void(StereoFrame&)>& prepare,
    TrackingWorkStatistics* statistics,
    const std::unordered_set<int>& excluded_points,
    PoseDiagnostics* recovery_pose, size_t host_limit) const {
  if (!factory_ || !prepare)
    throw std::invalid_argument(
        "Local projection requires preparation and bound factory");
  TrackingWorkStatistics work;
  const auto finish = [&](int added) {
    if (statistics) {
      statistics->projection_attempts += work.projection_attempts;
      statistics->skipped_hosts += work.skipped_hosts;
      statistics->added_observations += added;
      statistics->truncated |= work.truncated;
    }
    return added;
  };
  const size_t current_size = current.observations.size();
  const size_t remaining =
      current_size >= static_cast<size_t>(budget_.max_observations)
          ? 0
          : budget_.max_observations - current_size;
  const size_t addition_cap =
      std::min(remaining, static_cast<size_t>(budget_.max_local_additions));
  const size_t minimum_added = recovery_pose ? 5 : 10;
  if (addition_cap < minimum_added) return finish(0);
  const auto& context = *factory_->geometry()->workingModel();
  std::unordered_set<int> present, considered, added;
  for (const auto& observation : current.observations) {
    const auto* p = snapshot.FindPoint(observation.point);
    if (p) present.insert(p->canonical_id);
  }
  std::vector<const StereoFrame*> eligible;
  eligible.reserve(images_.size());
  for (const auto& entry : images_) {
    const auto* host = snapshot.FindFrame(entry.first);
    if (!host || current.timestamp - host->timestamp < (recovery_pose ? 1 : 300000000) ||
        current.timestamp - host->timestamp > 4000000000LL) {
      ++work.skipped_hosts;
      continue;
    }
    eligible.push_back(host);
  }
  std::vector<int> ranked_hosts;
  if (eligible.size() <= 1) {
    if (!eligible.empty()) ranked_hosts.push_back(eligible.front()->id);
  } else {
    const auto center = current.pose.Center();
    // Bound the scoring pass separately from the number of actual projections.
    const size_t scan_limit = std::min<size_t>(
        24000, 4 * static_cast<size_t>(budget_.max_local_candidates));
    ranked_hosts = RankKeyframeNeighborhood(
                       eligible, scan_limit, LocalBaNeighborhood::kCovisibility,
                       [&](int id) -> std::optional<NeighborhoodReference> {
                         const auto* point = snapshot.FindPoint(id);
                         if (!point || !present.count(point->canonical_id))
                           return {};
                         return NeighborhoodReference{point->canonical_id,
                                                      point->position, center};
                       },
                       false)
                       .ranked_ids;
  }
  StereoFrame merged = current;
  const auto& images = stereo_pyramids.images();
  const cv::Size window(21, 21);
  constexpr int levels = 3;
  if (host_limit && ranked_hosts.size() > host_limit) {
    work.skipped_hosts += ranked_hosts.size() - host_limit;
    ranked_hosts.resize(host_limit);
  }
  // Keep pyramids for the best-ranked hosts across recovery attempts.
  // Each entry belongs to its immutable image and expires with it.
  constexpr size_t kCachedHostPyramids = 8;
  const auto cached_end = ranked_hosts.begin() +
      std::min(ranked_hosts.size(), kCachedHostPyramids);
  for (const auto& [id, cached] : images_)
    if (!cached.pyramid.empty() &&
        std::find(ranked_hosts.begin(), cached_end, id) == cached_end)
      cached.pyramid.clear();
  std::vector<cv::Mat> scratch_host_pyramid;
  size_t candidates = 0;
  for (auto it = ranked_hosts.begin(); it != ranked_hosts.end(); ++it) {
    const int id = *it;
    const auto* host = snapshot.FindFrame(id);
    const auto& cached = images_.at(id);
    const auto& host_image = cached.image;
    const auto relative = Compose(current.pose, Inverse(host->pose));
    std::vector<cv::Point2f> before, after, right_predictions;
    std::vector<int> ids;
    std::vector<Vector3> host_points;
    for (const auto& observation : host->observations) {
      const auto* point = snapshot.FindPoint(observation.point);
      if (!point || present.count(point->canonical_id) ||
          excluded_points.count(point->canonical_id) ||
          (!recovery_pose && !considered.insert(point->canonical_id).second))
        continue;
      if (candidates >= static_cast<size_t>(budget_.max_local_candidates)) {
        work.truncated = true;
        break;
      }
      ++candidates;
      ++work.projection_attempts;
      const Vector3 local = current.pose.Transform(point->position);
      Eigen::Vector2d left, right(-1., -1.);
      if (!context.rig().ProjectLeft(local, left) || !Inside(left, images.left))
        continue;
      if (!context.monocular() &&
          (!context.rig().ProjectRight(local, right) || !Inside(right, images.right)))
        continue;
      before.push_back(observation.pixel);
      after.emplace_back(left.x(), left.y());
      right_predictions.emplace_back(right.x(), right.y());
      ids.push_back(point->canonical_id);
      host_points.push_back(host->pose.Transform(point->position));
    }
    if (!before.empty()) {
      const auto projected = after;
      stereo_pyramids.BuildLeftIfNeeded();
      const auto& current_pyramid = stereo_pyramids.left_;
      auto& host_pyramid = it < cached_end ? cached.pyramid : scratch_host_pyramid;
      if (it >= cached_end || host_pyramid.empty())
        cv::buildOpticalFlowPyramid(host_image, host_pyramid, window, levels);
      const auto valid = SeededFlow(host_pyramid, current_pyramid,
                                    before, after, parallel_);
      std::vector<size_t> reverse_indices;
      std::vector<cv::Point2f> reverse_from, reverse;
      // At recovery the seed is an inertial prediction across an outage.
      // It need not be accurate to two pixels. Still require reverse flow,
      // the perspective patch check and the independent robust pose solve.
      const double search = recovery_pose && context.monocular() ? 10. : 2.;
      for (size_t i = 0; i < ids.size(); ++i)
        if (valid[i] && cv::norm(after[i] - projected[i]) <= search) {
          reverse_indices.push_back(i);
          reverse_from.push_back(after[i]);
          reverse.push_back(before[i]);
        }
      const auto back = SeededFlow(current_pyramid, host_pyramid,
                                   reverse_from, reverse, parallel_);
      std::vector<unsigned char> flow_ok(ids.size(), 0), accepted(ids.size(), 0);
      for (size_t j = 0; j < reverse_indices.size(); ++j) {
        const size_t i = reverse_indices[j];
        flow_ok[i] = back[j] && !(cv::norm(reverse[j] - before[i]) >= .6);
      }
      const auto verify = [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
          if (!flow_ok[i]) {
            after[i] = projected[i];
            if (!RefinePhotometricPatch(host_image, images.left, before[i],
                                        after[i], recovery_pose ? 6 : 3))
              continue;
            auto backward = before[i];
            if (!RefinePhotometricPatch(images.left, host_image, after[i],
                                        backward, 2) ||
                cv::norm(backward - before[i]) >= .6)
              continue;
          }
          if (!PatchConsistent(context, relative, host_points[i], before[i],
                               after[i], host_image, images.left))
            continue;
          accepted[i] = std::none_of(
              merged.observations.begin(), merged.observations.end(),
              [&](const Observation& o) { return cv::norm(o.pixel - after[i]) < 3; });
        }
      };
      if (parallel_ && ids.size() >= 16)
        parallel_->Run(ids.size(), verify);
      else
        verify(0, ids.size());
      std::vector<Observation> observations;
      for (size_t i = 0; i < ids.size(); ++i)
        if (accepted[i])
          observations.push_back({ids[i], after[i], right_predictions[i].x,
                                  right_predictions[i].y});
      if (!context.monocular()) frontend.MatchStereo(stereo_pyramids, observations);
      for (const auto& observation : observations) {
        if (added.size() >= addition_cap) {
          work.truncated = true;
          break;
        }
        if ((!context.monocular() && !recovery_pose && observation.right < 0) ||
            !present.insert(observation.point).second)
          continue;
        merged.observations.push_back(observation);
        added.insert(observation.point);
      }
    }
    if (candidates >= static_cast<size_t>(budget_.max_local_candidates) ||
        added.size() >= addition_cap)
      break;
  }
  if (added.size() < minimum_added) return finish(0);
  prepare(merged);
  PoseDiagnostics diagnostics;
  if (!optimizer.TrackWithSnapshot(merged, snapshot, &diagnostics) ||
      (merged.pose.Center() - current.pose.Center()).norm() >= (recovery_pose ? .3 : .1) ||
      Eigen::AngleAxisd(merged.pose.rotation *
                        current.pose.rotation.transpose())
              .angle() >= (recovery_pose ? .12 : .03))
    return finish(0);
  int accepted = 0;
  for (const auto& observation : merged.observations)
    accepted += static_cast<int>(added.count(observation.point));
  if (accepted < static_cast<int>(minimum_added)) return finish(0);
  if (recovery_pose) *recovery_pose = diagnostics;
  current = std::move(merged);
  return finish(accepted);
}
}  // namespace keyframe
