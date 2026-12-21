#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/landmark_range.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <unordered_map>
#include <unordered_set>

#include "tiger_vslam/keyframe_neighborhood.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace keyframe {
namespace {
constexpr size_t kCachedKeyframes = 6;
constexpr int kCorners = 96;
constexpr size_t kAttemptLimit = 192;
constexpr size_t kPointLimit = 24;
constexpr size_t kNeighborhoodScans = 4096;
constexpr double kMinRange = kMinLandmarkRange;
constexpr double kMaxRange = kMaxLandmarkRange;
constexpr double kMinAngle = .01745329252;
constexpr double kReprojectionPixels = 2;
constexpr double kMaxRelativeSigma = .15;
// Minimum inter-keyframe baseline as a fraction of the calibrated stereo
// baseline. Slow, rotation-dominant segments accumulate less baseline than the
// stereo rig over the cached keyframe window; the relative-sigma, reprojection
// and parallax gates below still reject weak geometry.
constexpr double kMinBaselineFraction = .25;

Eigen::Vector2d PixelVector(cv::Point2f pixel) { return {pixel.x, pixel.y}; }

bool InImage(const Eigen::Vector2d& pixel, const CameraModel& model) {
  const auto& calibration = model.calibration();
  return pixel.allFinite() && pixel.x() >= 0 && pixel.y() >= 0 &&
         pixel.x() < calibration.width && pixel.y() < calibration.height;
}

bool ConsistentPixel(const Eigen::Matrix2d& whitening,
                     const Eigen::Vector2d& residual, double threshold) {
  return residual.squaredNorm() <= kReprojectionPixels * kReprojectionPixels &&
         (whitening * residual).squaredNorm() <= threshold;
}

double SupportSeparation(const CameraPose& host, const CameraPose& current,
                         const CameraPose& support) {
  const auto center = support.Center();
  return std::min((host.Center() - center).norm(),
                  (current.Center() - center).norm());
}

bool Reprojection(const StereoCameraRig& rig, const Eigen::Matrix2d& whitening,
                  const CameraPose& pose, const Vector3& world,
                  const Eigen::Vector2d& measured, double threshold,
                  Eigen::Matrix<double, 2, 3>& jacobian) {
  const Vector3 local = pose.Transform(world);
  Eigen::Vector2d projected;
  if (!rig.ProjectLeft(local, projected) || !InImage(projected, rig.left()))
    return false;
  const auto residual = projected - measured;
  if (!ConsistentPixel(whitening, residual, threshold)) return false;
  const double step = std::max(1., local.norm()) * 1e-6;
  for (int j = 0; j < 3; ++j) {
    const Vector3 offset = pose.rotation.col(j) * step;
    Eigen::Vector2d plus, minus;
    if (!rig.ProjectLeft(local + offset, plus) ||
        !rig.ProjectLeft(local - offset, minus))
      return false;
    jacobian.col(j) = whitening * (plus - minus) / (2 * step);
  }
  return jacobian.allFinite();
}

cv::Mat FeatureMask(const cv::Mat& gray, const StereoFrame& frame, int radius,
                    const cv::Mat* allowed_mask = nullptr) {
  cv::Mat mask;
  if (allowed_mask && !allowed_mask->empty() &&
      allowed_mask->size() == gray.size())
    mask = allowed_mask->clone();
  else
    mask = cv::Mat(gray.size(), CV_8U, cv::Scalar(255));
  mask.convertTo(mask, CV_8U);
  for (const auto& o : frame.observations) {
    if (std::isfinite(o.pixel.x) && std::isfinite(o.pixel.y) &&
        o.pixel.x >= 0 && o.pixel.y >= 0 && o.pixel.x < gray.cols &&
        o.pixel.y < gray.rows)
      cv::circle(mask, o.pixel, radius, cv::Scalar(0), cv::FILLED);
  }
  return mask;
}

bool CanUse(const cv::Mat& mask, cv::Point2f pixel) {
  constexpr int kBorder = 12;
  return std::isfinite(pixel.x) && std::isfinite(pixel.y) &&
         pixel.x >= kBorder && pixel.y >= kBorder &&
         pixel.x < mask.cols - kBorder && pixel.y < mask.rows - kBorder &&
         mask.at<unsigned char>(cvRound(pixel.y), cvRound(pixel.x));
}

bool ValidImage(const cv::Mat& gray) {
  return gray.type() == CV_8UC1 && gray.rows >= 32 && gray.cols >= 32;
}

int IntermediateKeyframe(const std::vector<int>& ranked,
                         const std::vector<StereoFrame>& frames,
                         const StereoFrame& host, const StereoFrame& current,
                         double min_baseline, double stereo_baseline) {
  const double span = (host.pose.Center() - current.pose.Center()).norm();
  if (!(span >= min_baseline)) return -1;
  int support = -1;
  double separation = .25 * std::min(span, stereo_baseline);
  for (int candidate : ranked) {
    if (candidate <= host.id || frames[candidate].timestamp <= host.timestamp)
      continue;
    const double distance =
        SupportSeparation(host.pose, current.pose, frames[candidate].pose);
    if (distance > separation) {
      separation = distance;
      support = candidate;
    }
  }
  return support;
}

bool NearDeferred(cv::Point2f pixel, const std::vector<cv::Point2f>& deferred) {
  return std::any_of(deferred.begin(), deferred.end(), [&](auto candidate) {
    const auto delta = candidate - pixel;
    return delta.dot(delta) <= 25;
  });
}

cv::Mat& UnmappedPixels(std::unordered_map<int, cv::Mat>& masks,
                        const cv::Mat& gray, const StereoFrame& frame,
                        const cv::Mat* allowed_mask = nullptr) {
  auto [entry, inserted] = masks.try_emplace(frame.id);
  if (inserted) entry->second = FeatureMask(gray, frame, 5, allowed_mask);
  return entry->second;
}

bool ReserveCrossPixels(std::unordered_map<int, cv::Mat>& masks, int current,
                        const CrossKeyframeMatch& match) {
  auto& host = masks.at(match.host);
  auto& latest = masks.at(current);
  auto& support = masks.at(match.support_frame);
  if (!CanUse(host, match.host_pixel) || !CanUse(latest, match.current_pixel) ||
      !CanUse(support, match.support_pixel))
    return false;
  cv::circle(host, match.host_pixel, 5, cv::Scalar(0), cv::FILLED);
  cv::circle(latest, match.current_pixel, 5, cv::Scalar(0), cv::FILLED);
  cv::circle(support, match.support_pixel, 5, cv::Scalar(0), cv::FILLED);
  return true;
}

std::vector<int> MatchOrb(const cv::Mat& first, const cv::Mat& second) {
  std::vector<int> result(first.rows, -1);
  if (first.rows < 2 || second.rows < 2) return result;
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  std::vector<std::vector<cv::DMatch>> forward, reverse;
  matcher.knnMatch(first, second, forward, 2);
  matcher.knnMatch(second, first, reverse, 2);
  const auto reliable = [](const std::vector<cv::DMatch>& pair) {
    return pair.size() == 2 && pair[0].distance <= 50 &&
           pair[0].distance < .75f * pair[1].distance;
  };
  for (const auto& pair : forward) {
    if (!reliable(pair)) continue;
    const auto& match = pair[0];
    const auto& back = reverse[match.trainIdx];
    if (reliable(back) && back[0].trainIdx == match.queryIdx)
      result[match.queryIdx] = match.trainIdx;
  }
  return result;
}
}  // namespace

std::optional<CrossKeyframeGeometry> TriangulateCrossKeyframe(
    const StereoFactorFactory& factory, const CameraPose& host,
    const CameraPose& current, cv::Point2f host_pixel,
    cv::Point2f current_pixel) {
  if (!factory.geometry() || !factory.noise()) return {};
  const auto& rig = factory.geometry()->workingModel()->rig();
  const Vector3 center0 = host.Center(), center1 = current.Center();
  const Vector3 baseline = center1 - center0;
  if (!(baseline.norm() >= kMinBaselineFraction * rig.baseline())) return {};
  const auto a = PixelVector(host_pixel), b = PixelVector(current_pixel);
  if (!InImage(a, rig.left()) || !InImage(b, rig.left())) return {};
  Vector3 f0, f1;
  if (!rig.UnprojectLeft(a, f0) || !rig.UnprojectLeft(b, f1)) return {};
  const Vector3 world0 = host.rotation.transpose() * f0;
  const Vector3 world1 = current.rotation.transpose() * f1;
  const double dot = world0.dot(world1);
  if (!(dot > 0 && dot < std::cos(kMinAngle))) return {};
  const double determinant = 1 - dot * dot;
  const double a_baseline = world0.dot(baseline);
  const double b_baseline = world1.dot(baseline);
  const double a_range = (a_baseline - dot * b_baseline) / determinant;
  const double b_range = (dot * a_baseline - b_baseline) / determinant;
  if (!(a_range >= kMinRange && a_range <= kMaxRange && b_range >= kMinRange &&
        b_range <= kMaxRange))
    return {};
  const Vector3 world =
      .5 * (center0 + a_range * world0 + center1 + b_range * world1);
  if (!world.allFinite()) return {};

  Eigen::Matrix<double, 2, 3> jacobian0, jacobian1;
  const auto whitening = factory.noise()->Whitening(false);
  const double gate = factory.noise()->ChiSquareThreshold(2);
  if (!Reprojection(rig, whitening, host, world, a, gate, jacobian0) ||
      !Reprojection(rig, whitening, current, world, b, gate, jacobian1))
    return {};
  const Matrix3 info =
      jacobian0.transpose() * jacobian0 + jacobian1.transpose() * jacobian1;
  const Eigen::LDLT<Matrix3> factor(info);
  if (factor.info() != Eigen::Success || !factor.isPositive()) return {};
  const double var0 = world0.dot(factor.solve(world0));
  const double var1 = world1.dot(factor.solve(world1));
  if (!(var0 > 0) || !(var1 > 0)) return {};
  const double sigma =
      std::max(std::sqrt(var0) / a_range, std::sqrt(var1) / b_range);
  if (!(sigma <= kMaxRelativeSigma)) return {};
  return CrossKeyframeGeometry{world, sigma, std::acos(dot)};
}

bool CheckCrossKeyframeSupport(const StereoFactorFactory& factory,
                               const CameraPose& host,
                               const CameraPose& current,
                               const CameraPose& support, const Vector3& world,
                               cv::Point2f support_pixel) {
  if (!factory.geometry() || !factory.noise()) return false;
  const auto& rig = factory.geometry()->workingModel()->rig();
  const double span = (current.Center() - host.Center()).norm();
  if (!(span >= kMinBaselineFraction * rig.baseline()) ||
      !(SupportSeparation(host, current, support) >=
        .25 * std::min(span, rig.baseline())))
    return false;
  const auto measured = PixelVector(support_pixel);
  const auto local = support.Transform(world);
  Eigen::Vector2d projected;
  Vector3 ray;
  return InImage(measured, rig.left()) && rig.UnprojectLeft(measured, ray) &&
         ray.dot(local) >= kMinRange && ray.dot(local) <= kMaxRange &&
         rig.ProjectLeft(local, projected) && InImage(projected, rig.left()) &&
         ConsistentPixel(factory.noise()->Whitening(false),
                         projected - measured,
                         factory.noise()->ChiSquareThreshold(2));
}

void CrossKeyframeTracker::Remember(const cv::Mat& gray,
                                    const StereoFrame& committed,
                                    const std::vector<cv::Point2f>& deferred,
                                    bool defer_detection,
                                    const std::vector<MonoCandidate>& candidates,
                                    const cv::Mat& mask) {
  if (!committed.keyframe || !ValidImage(gray)) return;
  if (!cache_.empty() && committed.id <= cache_.back().id) return;
  auto corners = std::make_shared<CachedCorners>();
  corners->deferred = deferred;
  cv::Mat cached_mask;
  if (!mask.empty() && mask.size() == gray.size())
    mask.convertTo(cached_mask, CV_8U);
  CachedKeyframe cached{committed.id, gray.clone(), std::move(corners),
                        candidates, std::move(cached_mask)};
  if (!defer_detection) Corners(cached, committed);
  if (cache_.size() == kCachedKeyframes) cache_.pop_front();
  cache_.push_back(std::move(cached));
}

const std::vector<cv::Point2f>& CrossKeyframeTracker::Corners(
    const CachedKeyframe& cached, const StereoFrame& frame) {
  auto& state = *cached.corners;
  std::call_once(state.ready, [&] {
    auto mask = FeatureMask(cached.gray, frame, 5,
                            cached.mask.empty() ? nullptr : &cached.mask);
    std::vector<cv::Point2f> corners;
    for (auto pixel : state.deferred) {
      if (corners.size() == kCorners) break;
      if (!CanUse(mask, pixel)) continue;
      corners.push_back(pixel);
      cv::circle(mask, pixel, 5, cv::Scalar(0), cv::FILLED);
    }
    if (corners.size() < kCorners) {
      std::vector<cv::Point2f> detected;
      cv::goodFeaturesToTrack(cached.gray, detected,
                              kCorners - int(corners.size()), .015, 7, mask);
      for (auto pixel : detected)
        if (CanUse(mask, pixel)) {
          corners.push_back(pixel);
          cv::circle(mask, pixel, 7, cv::Scalar(0), cv::FILLED);
        }
    }
    // Weak-texture frames can yield very few strong corners; lower the
    // quality threshold rather than starving the host of track candidates.
    // The geometry and support gates below still reject bad matches.
    if (corners.size() < 24 && corners.size() < kCorners) {
      std::vector<cv::Point2f> weak_corners;
      cv::goodFeaturesToTrack(cached.gray, weak_corners,
                              kCorners - int(corners.size()), .004, 7, mask);
      for (auto pixel : weak_corners)
        if (CanUse(mask, pixel)) corners.push_back(pixel);
    }
    state.values = std::move(corners);
  });
  return state.values;
}

CrossKeyframeTracker::Work CrossKeyframeTracker::CaptureWork(
    const StereoFrame& current, const std::vector<StereoFrame>& frames,
    const std::vector<Landmark>& points) const {
  Work out;
  std::unordered_map<int, int> point_slots;
  for (const auto& observation : current.observations) {
    const auto id = observation.point;
    if (id >= 0 && static_cast<size_t>(id) < points.size() &&
        point_slots.try_emplace(id, out.points.size()).second)
      out.points.push_back(points[id]);
  }
  const auto append = [&](const StereoFrame& frame) {
    out.frame_ids.push_back(frame.id);
    auto& copy = out.frames.emplace_back(frame);
    copy.id = static_cast<int>(out.frames.size() - 1);
    for (auto& observation : copy.observations) {
      const auto slot = point_slots.find(observation.point);
      observation.point = slot == point_slots.end() ? -1 : slot->second;
    }
  };
  for (const auto& cached : cache_) {
    if (cached.id == current.id) out.candidates = cached.candidates;
    if (cached.id >= current.id) break;
    append(frames.at(cached.id));
    out.tracker.cache_.push_back(cached);
    out.tracker.cache_.back().id = out.frames.back().id;
  }
  append(current);
  return out;
}

const CrossKeyframeTracker::CachedKeyframe& CrossKeyframeTracker::Cached(
    int id) const {
  return *std::find_if(cache_.begin(), cache_.end(),
                       [id](const auto& cached) { return cached.id == id; });
}

std::vector<int> CrossKeyframeTracker::RankHosts(
    const cv::Mat& current_gray, const StereoFrame& current,
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    CrossKeyframeStatistics& statistics) const {
  std::vector<const StereoFrame*> eligible;
  for (const auto& entry : cache_) {
    if (entry.id < 0 || static_cast<size_t>(entry.id) >= frames.size() ||
        entry.gray.size() != current_gray.size())
      continue;
    const auto& host = frames[entry.id];
    if (host.id != entry.id || !host.keyframe || host.id >= current.id ||
        host.timestamp >= current.timestamp ||
        current.timestamp - host.timestamp > kCrossKeyframeMaxHostAgeNs)
      continue;
    eligible.push_back(&host);
  }
  statistics.candidate_hosts = eligible.size();
  if (eligible.empty()) return {};
  std::unordered_set<int> observed;
  for (const auto& o : current.observations)
    if (o.point >= 0 && static_cast<size_t>(o.point) < points.size())
      observed.insert(o.point);
  const auto center = current.pose.Center();
  const auto ranked = RankKeyframeNeighborhood(
      eligible, kNeighborhoodScans, LocalBaNeighborhood::kCovisibility,
      [&](int id) -> std::optional<NeighborhoodReference> {
        if (!observed.count(id)) return {};
        return NeighborhoodReference{id, points[id].position, center};
      },
      false);
  statistics.neighborhood_scans = ranked.scanned_observations;
  statistics.budget_exhausted = ranked.scan_truncated;

  return ranked.ranked_ids;
}

std::vector<CrossKeyframeMatch> CrossKeyframeTracker::Propose(
    const cv::Mat& current_gray, const StereoFrame& current,
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    const StereoFactorFactory& factory,
    const std::vector<cv::Point2f>& deferred,
    const std::vector<MonoCandidate>& tracked,
    const cv::Mat& current_mask) {
  statistics_ = {};
  if (!ValidImage(current_gray) || !factory.geometry() || !factory.noise())
    return {};
  const auto ranked =
      RankHosts(current_gray, current, frames, points, statistics_);
  if (ranked.size() < 2) return {};

  const auto& rig = factory.geometry()->workingModel()->rig();
  const cv::Mat* current_allowed =
      (!current_mask.empty() && current_mask.size() == current_gray.size())
          ? &current_mask
          : nullptr;
  std::unordered_map<int, cv::Mat> masks;
  const auto& available =
      UnmappedPixels(masks, current_gray, current, current_allowed);
  std::vector<CrossKeyframeMatch> result, supplemental;
  // A persistent frontend track supplies measured pixels even when a new
  // keyframe-to-keyframe search fails. Use the same three-view geometry.
  if (!tracked.empty()) {
    std::unordered_map<uint64_t, std::vector<std::pair<int, cv::Point2f>>> history;
    for (int id : ranked) {
      const auto& cached = Cached(id);
      const auto& mask =
          UnmappedPixels(masks, cached.gray, frames[id],
                         cached.mask.empty() ? nullptr : &cached.mask);
      for (const auto& candidate : cached.candidates)
        if (CanUse(mask, candidate.pixel))
          history[candidate.track].emplace_back(id, candidate.pixel);
    }
    for (const auto& candidate : tracked) {
      if (result.size() >= kCrossKeyframeBirthLimit ||
          statistics_.attempted >= kAttemptLimit)
        break;
      const auto found = history.find(candidate.track);
      if (found == history.end() || found->second.size() < 2 ||
          !CanUse(available, candidate.pixel))
        continue;
      ++statistics_.attempted;
      ++statistics_.matched;
      std::optional<CrossKeyframeMatch> best;
      double sigma = std::numeric_limits<double>::infinity();
      for (const auto& [host, start] : found->second) {
        const auto geometry = TriangulateCrossKeyframe(
            factory, frames[host].pose, current.pose, start, candidate.pixel);
        if (!geometry || geometry->relative_sigma >= sigma) continue;
        ++statistics_.triangulated;
        for (const auto& [support, middle] : found->second) {
          if (support <= host || !CanUse(masks.at(support), middle)) continue;
          ++statistics_.support_attempted;
          if (!CheckCrossKeyframeSupport(factory, frames[host].pose, current.pose,
                                         frames[support].pose, geometry->world,
                                         middle))
            continue;
          best = CrossKeyframeMatch{host, start, candidate.pixel, support, middle};
          sigma = geometry->relative_sigma;
          break;
        }
      }
      if (!best) continue;
      if (!deferred.empty() && !NearDeferred(candidate.pixel, deferred))
        supplemental.push_back(*best);
      else if (ReserveCrossPixels(masks, current.id, *best))
        result.push_back(*best);
    }
  }
  const cv::TermCriteria criteria(
      cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 25, .01);
  const cv::Size window(21, 21);
  constexpr int levels = 3;
  std::unordered_map<int, std::vector<cv::Mat>> pyramids;
  const auto pyramid =
      [&](int id, const cv::Mat& image) -> const std::vector<cv::Mat>& {
    auto [entry, inserted] = pyramids.try_emplace(id);
    if (inserted)
      cv::buildOpticalFlowPyramid(image, entry->second, window, levels);
    return entry->second;
  };
  for (int id : ranked) {
    if (statistics_.attempted >= kAttemptLimit ||
        result.size() >= kCrossKeyframeBirthLimit) {
      statistics_.budget_exhausted = true;
      break;
    }
    const auto& host = frames[id];
    const int support_id = IntermediateKeyframe(
        ranked, frames, host, current, kMinBaselineFraction * rig.baseline(),
        rig.baseline());
    if (support_id < 0) continue;
    ++statistics_.host_cursor;
    const auto& entry = Cached(id);
    const auto& support = frames[support_id];
    const auto& support_image = Cached(support_id).gray;
    const auto& host_mask =
        UnmappedPixels(masks, entry.gray, host,
                       entry.mask.empty() ? nullptr : &entry.mask);
    const auto& support_info = Cached(support_id);
    const auto& support_mask =
        UnmappedPixels(masks, support_image, support,
                       support_info.mask.empty() ? nullptr
                                                 : &support_info.mask);
    std::vector<cv::Point2f> before;
    for (const auto pixel : Corners(entry, host)) {
      if (statistics_.attempted + before.size() >= kAttemptLimit) {
        statistics_.budget_exhausted = true;
        break;
      }
      if (CanUse(host_mask, pixel)) before.push_back(pixel);
    }
    if (before.empty()) continue;
    statistics_.attempted += before.size();
    std::vector<cv::Point2f> after, reverse;
    std::vector<unsigned char> found, returned;
    std::vector<float> error, ignored_error;
    const auto& host_pyramid = pyramid(id, entry.gray);
    const auto& current_pyramid = pyramid(current.id, current_gray);
    cv::calcOpticalFlowPyrLK(host_pyramid, current_pyramid, before, after,
                             found, error, window, levels, criteria);
    cv::calcOpticalFlowPyrLK(current_pyramid, host_pyramid, after, reverse,
                             returned, ignored_error, window, levels, criteria);
    std::vector<size_t> candidates;
    std::vector<Vector3> worlds;
    std::vector<cv::Point2f> support_before, support_after;
    for (size_t i = 0; i < after.size(); ++i) {
      if (!found[i] || !returned[i] || !(error[i] <= 25) ||
          !CanUse(available, after[i]) ||
          !(cv::norm(reverse[i] - before[i]) <= .65))
        continue;
      ++statistics_.matched;
      const auto geometry = TriangulateCrossKeyframe(
          factory, host.pose, current.pose, before[i], after[i]);
      if (!geometry) continue;
      ++statistics_.triangulated;
      Eigen::Vector2d predicted;
      if (!rig.ProjectLeft(support.pose.Transform(geometry->world), predicted))
        continue;
      const cv::Point2f guess(float(predicted.x()), float(predicted.y()));
      if (!CanUse(support_mask, guess)) continue;
      candidates.push_back(i);
      worlds.push_back(geometry->world);
      support_before.push_back(before[i]);
      support_after.push_back(guess);
    }
    if (candidates.empty()) continue;
    statistics_.support_attempted += candidates.size();
    reverse = support_before;
    const auto& support_pyramid = pyramid(support_id, support_image);
    cv::calcOpticalFlowPyrLK(host_pyramid, support_pyramid, support_before,
                             support_after, found, error, window, levels,
                             criteria, cv::OPTFLOW_USE_INITIAL_FLOW);
    cv::calcOpticalFlowPyrLK(support_pyramid, host_pyramid, support_after,
                             reverse, returned, ignored_error, window, levels,
                             criteria, cv::OPTFLOW_USE_INITIAL_FLOW);
    for (size_t j = 0; j < candidates.size(); ++j) {
      if (result.size() == kCrossKeyframeBirthLimit) {
        statistics_.budget_exhausted = true;
        break;
      }
      const size_t i = candidates[j];
      if (!found[j] || !returned[j] || !(error[j] <= 25) ||
          !(cv::norm(reverse[j] - before[i]) <= .65) ||
          !CanUse(available, after[i]) ||
          !CanUse(support_mask, support_after[j]) ||
          !CheckCrossKeyframeSupport(factory, host.pose, current.pose,
                                     support.pose, worlds[j], support_after[j]))
        continue;
      const CrossKeyframeMatch match{id, before[i], after[i], support_id,
                                     support_after[j]};
      if (!deferred.empty() && !NearDeferred(after[i], deferred))
        supplemental.push_back(match);
      else if (ReserveCrossPixels(masks, current.id, match))
        result.push_back(match);
    }
  }
  for (const auto& match : supplemental) {
    if (result.size() == kCrossKeyframeBirthLimit) break;
    if (ReserveCrossPixels(masks, current.id, match)) result.push_back(match);
  }
  statistics_.support_inliers = result.size();
  return result;
}

std::vector<CrossKeyframeMatch> CrossKeyframeTracker::ProposeOrb(
    const cv::Mat& current_gray, const StereoFrame& current,
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    const StereoFactorFactory& factory, size_t limit,
    const std::vector<cv::Point2f>& deferred,
    const cv::Mat& current_mask) {
  auto& stats = orb_statistics_;
  stats = {};
  limit = std::min(limit, kCrossKeyframeBirthLimit);
  if (!limit || !ValidImage(current_gray) || !factory.geometry() ||
      !factory.noise())
    return {};
  const auto ranked = RankHosts(current_gray, current, frames, points, stats);
  if (ranked.size() < 2) return {};
  const auto& rig = factory.geometry()->workingModel()->rig();
  const auto orb = cv::ORB::create(160);
  struct Features {
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
  };
  std::unordered_map<int, Features> extracted;
  const auto describe = [&](int id, const cv::Mat& gray,
                            const cv::Mat& mask) -> const Features& {
    auto [entry, inserted] = extracted.try_emplace(id);
    if (inserted)
      orb->detectAndCompute(gray, mask, entry->second.keypoints,
                            entry->second.descriptors);
    return entry->second;
  };
  const cv::Mat* current_allowed =
      (!current_mask.empty() && current_mask.size() == current_gray.size())
          ? &current_mask
          : nullptr;
  std::unordered_map<int, cv::Mat> masks;
  const auto& available =
      UnmappedPixels(masks, current_gray, current, current_allowed);
  std::vector<CrossKeyframeMatch> result, supplemental;
  for (int id : ranked) {
    if (result.size() >= limit || stats.host_cursor == 2) break;
    const auto& host = frames[id];
    const int support_id = IntermediateKeyframe(
        ranked, frames, host, current, kMinBaselineFraction * rig.baseline(),
        rig.baseline());
    if (support_id < 0) continue;
    ++stats.host_cursor;
    const auto& support = frames[support_id];
    const auto& host_entry = Cached(id);
    const auto& support_entry = Cached(support_id);
    const auto& host_gray = host_entry.gray;
    const auto& support_gray = support_entry.gray;
    const auto& host_mask =
        UnmappedPixels(masks, host_gray, host,
                       host_entry.mask.empty() ? nullptr : &host_entry.mask);
    const auto& host_features = describe(id, host_gray, host_mask);
    const auto& current_features =
        describe(current.id, current_gray, available);
    const auto current_matches =
        MatchOrb(host_features.descriptors, current_features.descriptors);
    std::vector<size_t> candidates;
    for (size_t i = 0; i < current_matches.size(); ++i)
      if (current_matches[i] >= 0) candidates.push_back(i);
    stats.attempted += host_features.keypoints.size();
    stats.matched += candidates.size();
    if (candidates.empty()) continue;
    const auto& support_mask =
        UnmappedPixels(masks, support_gray, support,
                       support_entry.mask.empty() ? nullptr
                                                  : &support_entry.mask);
    const auto& support_features =
        describe(support_id, support_gray, support_mask);
    const auto support_matches =
        MatchOrb(host_features.descriptors, support_features.descriptors);
    for (size_t index : candidates) {
      if (result.size() >= limit) break;
      const auto start = host_features.keypoints[index].pt;
      const auto end = current_features.keypoints[current_matches[index]].pt;
      if (!CanUse(host_mask, start) || !CanUse(available, end) ||
          support_matches[index] < 0)
        continue;
      const auto middle = support_features.keypoints[support_matches[index]].pt;
      if (!CanUse(support_mask, middle)) continue;
      const auto geometry = TriangulateCrossKeyframe(factory, host.pose,
                                                     current.pose, start, end);
      if (!geometry) continue;
      ++stats.triangulated;
      ++stats.support_attempted;
      if (!CheckCrossKeyframeSupport(factory, host.pose, current.pose,
                                     support.pose, geometry->world, middle))
        continue;
      const CrossKeyframeMatch match{id, start, end, support_id, middle};
      if (!deferred.empty() && !NearDeferred(end, deferred))
        supplemental.push_back(match);
      else if (ReserveCrossPixels(masks, current.id, match))
        result.push_back(match);
    }
  }
  for (const auto& match : supplemental) {
    if (result.size() == limit) break;
    if (ReserveCrossPixels(masks, current.id, match)) result.push_back(match);
  }
  stats.support_inliers = result.size();
  return result;
}
std::vector<CrossKeyframeLink> CrossKeyframeTracker::ProposeLinks(
    const cv::Mat& current_gray, const StereoFrame& current,
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    const StereoFactorFactory& factory, const cv::Mat& current_mask) {
  auto& stats = link_statistics_;
  stats = {};
  if (!ValidImage(current_gray) || !factory.geometry() || !factory.noise())
    return {};
  const auto ranked = RankHosts(current_gray, current, frames, points, stats);
  if (ranked.empty()) return {};
  const auto& rig = factory.geometry()->workingModel()->rig();
  const auto whitening = factory.noise()->Whitening(false);
  const double gate = factory.noise()->ChiSquareThreshold(2);
  const auto compatible = [&](const Eigen::Vector2d& error) {
    return error.norm() <= kReprojectionPixels &&
           (whitening * error).squaredNorm() <= gate;
  };

  const cv::Mat* current_allowed =
      (!current_mask.empty() && current_mask.size() == current_gray.size())
          ? &current_mask
          : nullptr;
  auto available = FeatureMask(current_gray, current, 5, current_allowed);
  cv::Mat host_bounds(current_gray.size(), CV_8UC1, cv::Scalar(255));
  std::unordered_set<int> used;
  for (const auto& observation : current.observations)
    used.insert(observation.point);

  std::vector<CrossKeyframeLink> result;
  const cv::TermCriteria criteria(
      cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 25, .01);
  for (int id : ranked) {
    if (stats.attempted >= kAttemptLimit || result.size() >= kPointLimit ||
        stats.point_scans >= kNeighborhoodScans) {
      stats.budget_exhausted = true;
      break;
    }
    ++stats.host_cursor;
    const auto& entry = Cached(id);
    const auto& host = frames[id];
    std::vector<cv::Point2f> before, after;
    std::vector<int> ids;
    std::unordered_set<int> considered;
    for (const auto& observation : host.observations) {
      if (stats.attempted + before.size() >= kAttemptLimit ||
          stats.point_scans >= kNeighborhoodScans) {
        stats.budget_exhausted = true;
        break;
      }
      ++stats.point_scans;
      const int point = observation.point;
      if (point < 0 || static_cast<size_t>(point) >= points.size() ||
          used.count(point) || !CanUse(host_bounds, observation.pixel) ||
          considered.count(point))
        continue;
      const auto& xyz = points[point].position;
      Eigen::Vector2d host_pixel, next_pixel;
      if (!rig.ProjectLeft(host.pose.Transform(xyz), host_pixel) ||
          !compatible(host_pixel - PixelVector(observation.pixel)) ||
          !rig.ProjectLeft(current.pose.Transform(xyz), next_pixel) ||
          !InImage(next_pixel, rig.left()))
        continue;
      const cv::Point2f estimate(float(next_pixel.x()), float(next_pixel.y()));
      if (!CanUse(available, estimate)) continue;
      considered.insert(point);
      before.push_back(observation.pixel);
      after.push_back(estimate);
      ids.push_back(point);
    }
    if (before.empty()) continue;
    stats.attempted += before.size();
    const auto projected = after;
    std::vector<cv::Point2f> reverse = before;
    std::vector<unsigned char> found, returned;
    std::vector<float> error, ignored_error;
    cv::calcOpticalFlowPyrLK(entry.gray, current_gray, before, after, found,
                             error, {21, 21}, 3, criteria,
                             cv::OPTFLOW_USE_INITIAL_FLOW);
    cv::calcOpticalFlowPyrLK(current_gray, entry.gray, after, reverse, returned,
                             ignored_error, {21, 21}, 3, criteria,
                             cv::OPTFLOW_USE_INITIAL_FLOW);
    for (size_t i = 0; i < after.size(); ++i) {
      if (result.size() >= kPointLimit) {
        stats.budget_exhausted = true;
        break;
      }
      if (!found[i] || !returned[i] || !(error[i] <= 25) ||
          !CanUse(available, after[i]) ||
          !(cv::norm(reverse[i] - before[i]) <= .65) ||
          !compatible(PixelVector(after[i] - projected[i])))
        continue;
      used.insert(ids[i]);
      result.push_back({id, ids[i], after[i]});
      cv::circle(available, after[i], 5, cv::Scalar(0), cv::FILLED);
      ++stats.matched;
    }
  }
  return result;
}

}  // namespace keyframe
