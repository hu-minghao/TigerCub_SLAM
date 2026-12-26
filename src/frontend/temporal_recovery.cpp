#include <Eigen/Cholesky>
#include <algorithm>
#include <bitset>
#include <cmath>
#include <iterator>
#include <opencv2/imgproc.hpp>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "tiger_vslam/frame_tracker.h"
#include "tiger_vslam/gyro_rotation.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/temporal_recovery.h"
#include "vi_motion_support.h"
#include "vi_stereo_tracks.h"

namespace keyframe {
namespace {
bool Inside(cv::Point2f p, const cv::Mat& image, const cv::Mat& mask) {
  return p.x >= 10 && p.y >= 10 && p.x < image.cols - 10 &&
         p.y < image.rows - 10 &&
         (mask.empty() || mask.at<uchar>(cvRound(p.y), cvRound(p.x)));
}

bool Occupied(const StereoFrame& frame, cv::Point2f pixel) {
  return std::any_of(
      frame.observations.begin(), frame.observations.end(),
      [&](const auto& o) { return cv::norm(pixel - o.pixel) <= 3.; });
}

// LK's translation model breaks down near the rim of a fisheye image.
// Align the second image with the first on a coarse bearing grid. Convert
// measured points back to their native pixels before any geometry tests.
cv::Point2f RotatePixel(const StereoCameraRig& rig, const Matrix3& rotation,
                        cv::Point2f pixel) {
  Vector3 ray;
  Eigen::Vector2d p;
  if (!rig.UnprojectLeft({pixel.x, pixel.y}, ray) ||
      !rig.ProjectLeft(rotation * ray, p) || !p.allFinite())
    return {-1.f, -1.f};
  return {static_cast<float>(p.x()), static_cast<float>(p.y())};
}

TemporalFlowResult AlignedFlow(const StereoCameraRig& rig, const cv::Mat& source,
                               const cv::Mat& target, const Matrix3& rotation,
                               const std::vector<cv::Point2f>& pixels,
                               const std::vector<cv::Point2f>& seeds,
                               bool align, double round_trip,
                               FeatureParallelExecutor* parallel,
                               TemporalPyramids* cache = nullptr,
                               FlowPass pass = FlowPass::kTracking) {
  if (!align)
    return MotionSeededFlow(source, target, pixels, seeds, round_trip,
                            cache, parallel, pass);

  cv::Mat_<cv::Point2f> grid(std::max(2, target.rows / 12),
                             std::max(2, target.cols / 12));
  const float sx = float(target.cols) / grid.cols,
              sy = float(target.rows) / grid.rows;
  for (int y = 0; y < grid.rows; ++y)
    for (int x = 0; x < grid.cols; ++x)
      grid(y, x) = RotatePixel(rig, rotation,
                               {(x + .5f) * sx - .5f, (y + .5f) * sy - .5f});
  cv::Mat map, aligned;
  cv::resize(grid, map, target.size(), 0, 0, cv::INTER_LINEAR);
  cv::remap(target, aligned, map, {}, cv::INTER_LINEAR);
  auto flow = MotionSeededFlow(source, aligned, pixels, seeds, round_trip,
                               cache, parallel, pass);
  for (size_t i = 0; i < flow.valid.size(); ++i) {
    if (!flow.valid[i]) continue;
    if (!Inside(flow.forward[i], aligned, {})) {
      flow.valid[i] = 0;
      continue;
    }
    flow.forward[i] = RotatePixel(rig, rotation, flow.forward[i]);
  }
  return flow;
}

TemporalFlowResult Match(const StereoCameraRig& rig, const cv::Mat& source,
                         const cv::Mat& target, const CameraPose& motion,
                         const std::vector<cv::Point2f>& pixels,
                         const std::vector<Vector3>& rays, double scale,
                         FeatureParallelExecutor* parallel, TemporalPyramids* cache,
                         FlowPass pass) {
  const bool align = Eigen::AngleAxisd(motion.rotation).angle() > .065;
  std::vector<cv::Point2f> seeds;
  seeds.reserve(pixels.size());
  // The depth guess initializes LK only. Matched pixels are checked by
  // reverse optical flow, triangulation and held-out reprojection below.
  for (const auto& ray : rays) {
    Eigen::Vector2d p;
    if (ray.squaredNorm() > .5 &&
        rig.ProjectLeft(motion.Transform(ray * (.5 / scale)), p)) {
      cv::Point2f q(p.x(), p.y());
      if (align) q = RotatePixel(rig, motion.rotation.transpose(), q);
      seeds.push_back(q);
    } else {
      seeds.emplace_back(-1.f, -1.f);
    }
  }
  return AlignedFlow(rig, source, target, motion.rotation, pixels, seeds,
                     align, .8, parallel, cache, pass);
}

// Keep a few weaker, spatially separate corners on the work surface even
// when the foreground has many stronger gradients. Only the temporary
// search budget grows. The normal map and pose budgets still apply.
std::vector<cv::Point2f> SampleCorners(const cv::Mat& source,
                                       const cv::Mat& mask, size_t capacity,
                                       bool normalized) {
  std::vector<cv::Point2f> all, pixels;
  cv::goodFeaturesToTrack(source, all, 3200, normalized ? .00055 : .0008,
                          normalized ? 5 : 7, mask, 3);
  const size_t limit = std::min<size_t>(900, 3 * capacity);
  constexpr int cell = 64;
  const int width = (source.cols + cell - 1) / cell;
  std::vector<int> counts(width * ((source.rows + cell - 1) / cell), 0);
  std::vector<bool> used(all.size());
  for (int quota : {5, 10, static_cast<int>(limit)}) {
    for (size_t i = 0; i < all.size() && pixels.size() < limit; ++i) {
      if (used[i]) continue;
      const auto p = all[i];
      int& count = counts[(int(p.y) / cell) * width + int(p.x) / cell];
      if (count >= quota) continue;
      ++count;
      used[i] = true;
      pixels.push_back(p);
    }
  }
  return pixels;
}

// Local illumination changes erase weak texture in a global corner
// ranking. Normalize both sides of LK identically. A four-gray-level
// noise floor bounds the gain on featureless surfaces.
cv::Mat NormalizeTexture(const cv::Mat& image) {
  cv::Mat src, mean, second, deviation, result;
  image.convertTo(src, CV_32F);
  cv::GaussianBlur(src, mean, {15, 15}, 3.);
  cv::GaussianBlur(src.mul(src), second, {15, 15}, 3.);
  cv::sqrt(second - mean.mul(mean) + 16., deviation);
  cv::Mat normalized = 128. + 50. * (src - mean) / deviation;
  normalized.convertTo(result, CV_8U);
  return result;
}

struct TemporalPoint {
  CrossKeyframeMatch match;
  Vector3 position;
  double relative_sigma;
};

// With few tracks and a nearly planar scene, PnP can trade rotation for
// translation. Fit only translation at the independently integrated gyro
// rotation, using a robust angular residual and a soft motion prior.
template <class Lookup>
bool FitTranslation(StereoFrame& frame, const StereoFactorFactory& costs,
                    Lookup point, double scale) {
  struct Ray {
    Matrix3 normal;
    Vector3 base;
    double range;
    double weight;
  };
  const auto& model = *costs.geometry()->workingModel();
  std::vector<Ray> rays;
  for (const auto& o : frame.observations) {
    Vector3 b;
    if (!model.rig().UnprojectLeft({o.pixel.x, o.pixel.y}, b)) continue;
    b.normalize();
    const auto x = frame.pose.Transform(point(o.point));
    const double z = x.norm();
    if (!(z > 0 && b.dot(x) > z * .94)) continue;
    rays.push_back({Matrix3::Identity() - b * b.transpose(), x, z,
                    std::max(.5, double(o.weight))});
  }
  if (rays.size() < kMinTemporalRecovery) return false;
  Vector3 delta = Vector3::Zero();
  for (const double width : {.025, .012, .008, .006, .006}) {
    Matrix3 lhs = Matrix3::Identity() * std::pow(width * scale / .025, 2);
    Vector3 rhs = Vector3::Zero();
    for (const auto& ray : rays) {
      const Vector3 r = ray.normal * (ray.base + delta);
      const double k = r.squaredNorm() / std::pow(ray.range * width, 2);
      const double w = std::pow(ray.weight / ((1 + k) * ray.range), 2);
      lhs += w * ray.normal;
      rhs -= w * (ray.normal * ray.base);
    }
    delta = lhs.ldlt().solve(rhs);
    if (!delta.allFinite()) return false;
  }
  if (delta.norm() * scale > .05) return false;
  CameraPose candidate = frame.pose;
  candidate.translation += delta;
  std::bitset<16> cells;
  std::vector<Observation> inliers;
  for (const auto& o : frame.observations) {
    if (!costs.Inlier(candidate, o, {point(o.point)}, 2.5)) continue;
    inliers.push_back(o);
    const int x = std::clamp(int(4 * o.pixel.x / model.width()), 0, 3);
    const int y = std::clamp(int(4 * o.pixel.y / model.height()), 0, 3);
    cells.set(4 * y + x);
  }
  if (inliers.size() < kMinTemporalRecovery || cells.count() < 3) return false;
  frame.observations.swap(inliers);
  frame.pose = candidate;
  return true;
}

struct Coverage {
  std::bitset<16> coarse;
  std::bitset<64> fine;
  float x0 = 1, y0 = 1, x1 = 0, y1 = 0;

  void Add(cv::Point2f p, cv::Size size) {
    const float x = p.x / size.width, y = p.y / size.height;
    coarse.set(4 * int(4 * y) + int(4 * x));
    fine.set(8 * int(8 * y) + int(8 * x));
    x0 = std::min(x0, x);
    x1 = std::max(x1, x);
    y0 = std::min(y0, y);
    y1 = std::max(y1, y);
  }

  bool Enough(size_t count, size_t total, double distance, double angle) const {
    if (count < kMinTemporalRecovery ||
        4 * count < std::min(total, 2 * kMaxTemporalRecovery))
      return false;
    // A smaller FoV patch needs higher support and a closer IMU match.
    return coarse.count() >= 3 ||
           (coarse.count() >= 2 && fine.count() >= 3 && x1 - x0 >= 56. / 960. &&
            y1 - y0 >= 40. / 768. && count >= 22 && 2 * count >= total &&
            distance < .022 && angle < .02);
  }
};
}  // namespace

size_t RetryCandidateFlow(
    const StereoCameraRig& rig, const TemporalPyramids& pair,
    const CameraPose& motion, double scale, const cv::Mat& allowed_mask,
    const std::vector<Observation>& mapped,
    const std::vector<MonoCandidate>& candidates, TemporalFlowResult& flow) {
  if (candidates.empty() || pair.previous.empty() || pair.current.empty() ||
      !(scale > 0.) || !std::isfinite(scale) || !motion.rotation.allFinite() ||
      !motion.translation.allFinite())
    return 0;
  if (flow.valid.size() != candidates.size() || flow.forward.size() != candidates.size())
    throw std::invalid_argument("Candidate recovery requires corresponding flow slots");

  constexpr int cell = 64;
  const auto size = pair.current.front().size();
  const int cols = (size.width + cell - 1) / cell;
  const int rows = (size.height + cell - 1) / cell;
  std::vector<int> occupancy(rows * cols);
  const auto bin = [&](cv::Point2f p) {
    return std::clamp(int(p.y) / cell, 0, rows - 1) * cols +
           std::clamp(int(p.x) / cell, 0, cols - 1);
  };
  for (const auto& o : mapped) ++occupancy[bin(o.pixel)];
  for (size_t i = 0; i < candidates.size(); ++i)
    if (flow.valid[i]) ++occupancy[bin(flow.forward[i])];

  // A coarse LK window can straddle the gripper and the tabletop. Use
  // the finer levels of the same pyramids. Half a metre initializes the
  // search only, never a depth or a constraint in the estimator.
  std::vector<size_t> slots;
  std::vector<cv::Point2f> pixels, seeds;
  std::vector<Vector3> directions;
  for (size_t i = 0; i < candidates.size() && slots.size() < 80; ++i) {
    if (flow.valid[i]) continue;
    const auto p = candidates[i].pixel;
    Vector3 ray;
    Eigen::Vector2d q;
    if (!rig.UnprojectLeft({p.x, p.y}, ray) ||
        !rig.ProjectLeft(motion.Transform(ray * (.5 / scale)), q) ||
        !q.allFinite())
      continue;
    const cv::Point2f seed(q.x(), q.y());
    if (!Inside(seed, pair.current.front(), allowed_mask) || occupancy[bin(seed)] >= 3)
      continue;
    slots.push_back(i);
    directions.push_back(motion.rotation * ray);
    pixels.push_back(p);
    seeds.push_back(seed);
  }
  if (slots.empty()) return 0;
  TemporalFlowResult retry;
  retry.valid.resize(slots.size());
  retry.forward.resize(slots.size());
  RetryProjectedFlow(pair, pixels, seeds, allowed_mask, retry);
  size_t added = 0;
  for (size_t j = 0; j < slots.size(); ++j) {
    if (!retry.valid[j]) continue;
    const auto p = retry.forward[j];
    Vector3 ray;
    if (!rig.UnprojectLeft({p.x, p.y}, ray) || occupancy[bin(p)] >= 3)
      continue;
    // Verify the measured ray against the epipolar plane. With pure
    // rotation the plane is undefined, so compare bearings directly.
    const Vector3 normal = motion.translation.cross(directions[j]);
    const double norm = normal.norm();
    if (norm > 1.e-9 ? std::abs(normal.dot(ray)) > .005 * norm
                     : (directions[j] - ray).norm() > .005)
      continue;
    ++occupancy[bin(p)];
    flow.forward[slots[j]] = p;
    flow.valid[slots[j]] = 1;
    ++added;
  }
  return added;
}

void RecoverRotatedTracks(const StereoCameraRig& rig, const StereoImages& before,
                          const StereoImages& after, const Matrix3& rotation,
                          const std::vector<Observation>& source,
                          const std::vector<cv::Point2f>& predictions,
                          std::vector<Observation>& tracked,
                          FeatureParallelExecutor* parallel) {
  if (source.size() != predictions.size())
    throw std::invalid_argument("Rotation recovery needs one projection per track");
  std::unordered_set<int> seen;
  for (const auto& o : tracked) seen.insert(o.point);
  std::vector<cv::Point2f> pixels, seeds;
  std::vector<size_t> slots;
  for (size_t i = 0; i < source.size() && pixels.size() < 160; ++i) {
    if (seen.count(source[i].point) ||
        !Inside(predictions[i], after.left, after.left_mask) ||
        !Inside(source[i].pixel, before.left, before.left_mask))
      continue;
    const auto seed = RotatePixel(rig, rotation.transpose(), predictions[i]);
    if (!Inside(seed, before.left, {})) continue;
    slots.push_back(i);
    pixels.push_back(source[i].pixel);
    seeds.push_back(seed);
  }
  if (pixels.size() < 8) return;
  const auto flow = AlignedFlow(rig, before.left, after.left, rotation, pixels,
                                seeds, true, .5, parallel);
  for (size_t i = 0; i < slots.size(); ++i) {
    if (!flow.valid[i]) continue;
    const auto pixel = flow.forward[i];
    const auto id = slots[i];
    if (!Inside(pixel, after.left, after.left_mask) ||
        cv::norm(pixel - predictions[id]) > 10. ||
        std::any_of(tracked.begin(), tracked.end(), [&](const auto& o) {
          return cv::norm(o.pixel - pixel) < 2.;
        }) || !seen.insert(source[id].point).second)
      continue;
    auto obs = source[id];
    obs.pixel = pixel;
    obs.right = obs.right_y = -1;
    tracked.push_back(obs);
  }
}

bool RetryBackgroundTranslation(
    StereoFrame& frame, bool tracked, const CameraPose& prediction, double scale,
    const std::vector<Observation>& measured, const StereoFactorFactory& factory,
    const LocalMapSnapshot& snapshot) {
  if (!(scale > 0.) || !std::isfinite(scale) ||
      !prediction.rotation.allFinite() || !prediction.translation.allFinite())
    return false;
  StereoFrame trial;
  trial.pose = prediction;
  for (const auto& o : measured) {
    const auto* p = snapshot.FindPoint(o.point);
    if (p && scale * prediction.Transform(p->position).norm() >= kNearRangeMeters)
      trial.observations.push_back(o);
  }
  if (trial.observations.size() < kMinTemporalRecovery ||
      !FitTranslation(trial, factory, [&](int i) { return snapshot.Point(i); }, scale))
    return false;
  // Proximity alone is not evidence of motion. Keep the full visual
  // solution whenever it still explains half of the alternative inliers.
  if (tracked) {
    size_t supported = 0;
    for (const auto& o : trial.observations)
      if (factory.Inlier(frame.pose, o, {snapshot.Point(o.point)}, 2.5)) ++supported;
    if (2 * supported >= trial.observations.size()) return false;
  }
  std::vector<Observation> accepted;
  accepted.reserve(measured.size());
  for (const auto& o : measured) {
    const auto* p = snapshot.FindPoint(o.point);
    if (p && factory.Inlier(trial.pose, o, {p->position}, 2.5))
      accepted.push_back(o);
  }
  frame.pose = trial.pose;
  frame.observations.swap(accepted);
  return true;
}

// A moving object can dominate PnP while a smaller stationary region
// still agrees with the inertial rotation. Refit the original measured
// left tracks before accepting that PnP motion. Monocular points need
// the current metres-per-map-unit conversion. In stereo, re-match the
// right image only after choosing the hypothesis and recheck its residuals.
bool FrameTracker::RetryTranslation(
    StereoFrame& frame, bool tracked, const CameraPose& prediction,
    double scale, std::vector<Observation> flow, const LocalMapSnapshot& snapshot,
    StereoLkPyramids& images, const std::function<void(StereoFrame&)>& stamp) {
  if (!(scale > 0) || !std::isfinite(scale)) return false;
  const double angle =
      Eigen::AngleAxisd(frame.pose.rotation * prediction.rotation.transpose())
          .angle();
  const double shift = scale * (frame.pose.Center() - prediction.Center()).norm();
  const bool moderate = config_.monocular && tracked && angle <= .028;
  if (moderate && (angle <= .003 || shift <= .015 ||
                   frame.observations.size() < 40 || frame.observations.size() >= 120))
    return false;
  if (!config_.monocular && tracked && angle <= .012 && shift <= .02) return false;
  StereoFrame trial = frame;
  trial.pose = prediction;
  trial.observations = std::move(flow);
  for (auto& o : trial.observations) o.right = o.right_y = -1;
  stamp(trial);
  const auto count = trial.observations.size();
  if (!FitTranslation(
          trial, *factory_, [&](int i) { return snapshot.Point(i); }, scale))
    return false;
  if (config_.monocular) {
    if (moderate &&
        !PreferGyroTranslation(count, frame.observations.size(), trial.observations.size(),
                               shift, scale * (trial.pose.Center() - prediction.Center()).norm()))
      return false;
    frame = std::move(trial);
    return true;
  }
  const auto inliers = trial.observations.size();
  if (tracked && (2 * inliers < frame.observations.size() ||
                  (angle <= .021 && 5 * inliers < 3 * count)))
    return false;
  frontend_.MatchStereo(images, trial.observations, true);
  stamp(trial);
  for (auto& o : trial.observations) {
    if (!factory_->Inlier(trial.pose, o, {snapshot.Point(o.point)}, 2.5))
      o.right = o.right_y = -1;
  }
  stamp(trial);
  if (trial.observations.size() < kMinTemporalRecovery) return false;
  frame = std::move(trial);
  return true;
}

const cv::Mat& FrameTracker::TemporalView::Image(bool normalize) {
  if (!normalize) return image;
  if (normalized.empty()) normalized = NormalizeTexture(image);
  return normalized;
}

std::vector<CrossKeyframeMatch> FrameTracker::RecoverTemporal(
    StereoFrame& frame, const StereoImages& images, const CameraPose& seed,
    double scale, double meters_per_unit, bool tracked, bool independent,
    const LocalMapSnapshot& snapshot,
    const std::function<void(StereoFrame&)>& stamp, TrackingWorkStatistics& work) {
  const auto& model = *factory_->geometry()->workingModel();
  const auto& rig = model.rig();
  const auto& budget = config_.tracking_budget;
  const size_t capacity = budget.max_observations;
  if (!(scale > 0) || !std::isfinite(scale) || !seed.rotation.allFinite() ||
      !seed.translation.allFinite() || capacity < kMinTemporalRecovery)
    return {};

  // Both triangulation views must have measured visual poses in the
  // same committed map. A bridge supplies only a search prediction.
  const auto reference = [&](const TemporalView& view) -> const StereoFrame* {
    const auto* f = snapshot.FindFrame(view.id);
    if (!f || f->timestamp != view.timestamp || f->observations.empty() ||
        f->status == "imu_bridge" || f->status == "imu_supported" ||
        !ValidTemporalHost(frame, f->id, f->timestamp) || view.image.empty() ||
        f->observations.size() + kMinTemporalRecovery > capacity)
      return nullptr;
    return f;
  };
  auto it = temporal_views_.rbegin();
  while (it != temporal_views_.rend() && !reference(*it)) ++it;
  if (it == temporal_views_.rend()) return {};
  const auto& recent = *reference(*it);
  // Do not run optical flow after the last visual host has expired.
  std::vector<std::pair<TemporalView*, const StereoFrame*>> hosts;
  for (auto older = std::next(it); older != temporal_views_.rend(); ++older) {
    const auto* past = reference(*older);
    if (past && past->timestamp < recent.timestamp)
      hosts.emplace_back(&*older, past);
  }
  if (hosts.empty()) return {};
  std::vector<CrossKeyframeMatch> best;
  CameraPose best_pose;
  const auto estimate = [&](const std::vector<TemporalPoint>& candidates) {
    if (candidates.size() < kMinTemporalRecovery) return;
    StereoFrame trial;
    trial.id = frame.id;
    trial.timestamp = frame.timestamp;
    trial.pose = seed;
    std::vector<Landmark> points;
    for (const auto& p : candidates) {
      trial.observations.push_back(
          {static_cast<int>(points.size()), p.match.current_pixel});
      points.push_back({p.position});
      if (points.size() == capacity) break;
    }
    stamp(trial);
    StereoFrame translated = trial;
    bool solved = TrackModelPixels(*factory_, trial, points,
                                   model.nominalCamera(), nullptr, budget);
    const auto distance = [&] {
      return scale * (trial.pose.Center() - seed.Center()).norm();
    };
    const auto angle = [&] {
      return Eigen::AngleAxisd(trial.pose.rotation * seed.rotation.transpose())
          .angle();
    };
    if ((!solved || angle() > .015 || distance() > .035) &&
        FitTranslation(
            translated, *factory_, [&](int i) { return points[i].position; },
            scale) &&
        (!solved || angle() > .025 ||
         3 * translated.observations.size() >= 2 * trial.observations.size())) {
      trial = std::move(translated);
      solved = true;
    }
    if (!solved || distance() > .05 || angle() > .025) return;

    // Only native inliers with independent third-view support can enter
    // the proposal. Count the budget for each host separately.
    Coverage coverage;
    std::vector<CrossKeyframeMatch> verified;
    std::unordered_map<int, size_t> per_host;
    const auto limit =
        std::min(kMaxTemporalRecovery, capacity - recent.observations.size());
    for (const auto& o : trial.observations) {
      const auto& m = candidates[o.point].match;
      const auto& point = points[o.point];
      const auto* past = snapshot.FindFrame(m.host);
      if (!past || past->observations.size() + per_host[m.host] >= capacity ||
          !factory_->Inlier(trial.pose, o, point, 2.5) ||
          trial.pose.Transform(point.position).norm() >
              model.maxLandmarkRange(meters_per_unit) ||
          !CheckCrossKeyframeSupport(*factory_, past->pose, recent.pose,
                                     trial.pose, point.position, o.pixel, meters_per_unit))
        continue;
      if (std::any_of(verified.begin(), verified.end(), [&](const auto& other) {
            return OverlapsTemporalMatch(other, m);
          }))
        continue;
      verified.push_back(m);
      ++per_host[m.host];
      coverage.Add(o.pixel, images.left.size());
      if (verified.size() == limit) break;
    }
    if (verified.size() > best.size() &&
        coverage.Enough(verified.size(), points.size(), distance(), angle())) {
      best = std::move(verified);
      best_pose = trial.pose;
    }
  };

  const bool unaligned = meters_per_unit <= 0.;
  const bool fast_mono = config_.monocular && config_.async_history &&
                         config_.mono_fast_init && config_.rolling_shutter.value_or(false);
  const auto search = [&](bool normalize) -> std::vector<TemporalPoint> {
    const auto& source = it->Image(normalize);
    cv::Mat mask = it->mask.empty()
                       ? cv::Mat(source.size(), CV_8UC1, cv::Scalar(255))
                       : it->mask.clone();
    for (const auto& o : recent.observations) cv::circle(mask, o.pixel, 4, 0, -1);
    const auto pixels = SampleCorners(source, mask, capacity, normalize);
    work.temporal_corners += pixels.size();
    if (pixels.size() < kMinTemporalRecovery) return {};
    std::vector<Vector3> rays(pixels.size());
    for (size_t i = 0; i < rays.size(); ++i)
      if (!rig.UnprojectLeft({pixels[i].x, pixels[i].y}, rays[i]))
        rays[i].setZero();
    const auto from_recent = Inverse(recent.pose);
    // The raw, motion-seeded search may stop LK earlier. Keep the full
    // precision before scale alignment and for the alternate exposure.
    const auto pass = fast_mono && !unaligned && !normalize
                          ? FlowPass::kRecovery
                          : FlowPass::kTracking;
    TemporalPyramids cache;
    const auto forward =
        Match(rig, source, normalize ? NormalizeTexture(images.left) : images.left,
              Compose(seed, from_recent), pixels, rays, scale, parallel_, &cache, pass);
    work.temporal_forward += std::count(forward.valid.begin(), forward.valid.end(), 1);
    // Try each baseline independently first. On a weak surface, different
    // baselines can each recover only a few different corners. Keep at most
    // one depth (lowest relative uncertainty) per middle-image measurement.
    std::vector<TemporalPoint> merged;
    // A full reference grid gives a less biased brightness estimate before
    // scale alignment. On sparse or metric views spend the LK search budget
    // on the tracks that reached the current image. Only those tracks can
    // enter triangulation in either case.
    const bool compact = unaligned && fast_mono;
    const bool full_search = unaligned && !compact &&
                             work.flow_reference >= kMaxTemporalRecovery;
    std::vector<size_t> visible;
    std::vector<cv::Point2f> middle;
    std::vector<Vector3> kept_rays;
    for (size_t i = 0; i < pixels.size(); ++i) {
      if (!forward.valid[i] || !Inside(forward.forward[i], images.left, images.left_mask) ||
          !Inside(pixels[i], source, mask))
        continue;
      visible.push_back(i);
      if (!full_search) {
        middle.push_back(pixels[i]);
        kept_rays.push_back(rays[i]);
      }
    }
    if (visible.empty()) return {};
    std::vector<int> slots(visible.size(), -1);
    for (const auto& [view, past] : hosts) {
      const auto backward =
          Match(rig, source, view->Image(normalize), Compose(past->pose, from_recent),
                full_search ? pixels : middle, full_search ? rays : kept_rays,
                scale, parallel_, &cache, pass);
      std::vector<TemporalPoint> candidates;
      for (size_t i = 0; i < visible.size(); ++i) {
        const size_t j = visible[i], k = full_search ? j : i;
        if (!backward.valid[k]) continue;
        const auto p = backward.forward[k], q = forward.forward[j];
        if (!Inside(p, view->image, view->mask) || Occupied(*past, p))
          continue;
        const auto g = TriangulateCrossKeyframe(*factory_, past->pose, recent.pose,
                                                p, pixels[j], meters_per_unit);
        Eigen::Vector2d projected;
        if (!g || !rig.ProjectLeft(seed.Transform(g->world), projected) ||
            !ConsistentRecoveryPixel(independent, projected, q))
          continue;
        const TemporalPoint candidate{
            {past->id, p, q, recent.id, pixels[j]}, g->world, g->relative_sigma};
        candidates.push_back(candidate);
        if (slots[i] < 0) {
          slots[i] = static_cast<int>(merged.size());
          merged.push_back(candidate);
        } else if (merged[slots[i]].relative_sigma > candidate.relative_sigma) {
          merged[slots[i]] = candidate;
        }
        if (candidates.size() == capacity) break;
      }
      estimate(candidates);
      // A verified pose can seed the next short startup interval. Keep the
      // alternate exposure and combined search available on failure.
      if (best.size() >= (compact ? 22u : 40u)) break;
    }
    work.temporal_triangulated += merged.size();
    if (best.empty()) estimate(merged);
    return merged;
  };
  const auto policy = TemporalSearchFor(tracked, frame.observations.size(),
                                        bridge_reference_.has_value(), config_.async_history);
  // Prefer local contrast until the monocular scale is known.
  auto initial = search(unaligned);
  if (best.empty() && policy != TemporalSearch::kSingle) {
    const auto alternate = search(!unaligned);
    if (best.empty() && policy == TemporalSearch::kCombine &&
        !initial.empty() && !alternate.empty() && initial.size() < capacity) {
      // Before alignment a failed pose has no inertial bridge. The
      // two searches still share a middle image and must be deduplicated.
      const size_t first_size = initial.size();
      for (const auto& candidate : alternate) {
        if (std::any_of(initial.begin(), initial.end(), [&](const auto& existing) {
              return OverlapsTemporalMatch(existing.match, candidate.match);
            }))
          continue;
        initial.push_back(candidate);
        if (initial.size() == capacity) break;
      }
      if (initial.size() > first_size) {
        estimate(initial);
        work.temporal_combined = !best.empty();
      }
    }
  }
  if (best.empty()) return {};
  auto& existing = frame.observations;
  existing.erase(
      std::remove_if(
          existing.begin(), existing.end(),
          [&](const auto& o) {
            return !factory_->Inlier(best_pose, o, {snapshot.Point(o.point)},
                                     2.5) ||
                   std::any_of(best.begin(), best.end(), [&](const auto& m) {
                     return cv::norm(m.current_pixel - o.pixel) <= 3.;
                   });
          }),
      existing.end());
  if (existing.size() + best.size() > capacity)
    existing.resize(capacity - best.size());
  frame.pose = best_pose;
  frame.status = "temporal_recovery";
  return best;
}
}  // namespace keyframe
