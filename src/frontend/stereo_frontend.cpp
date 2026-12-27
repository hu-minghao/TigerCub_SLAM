#include "vi_motion_support.h"
#include "vi_stereo_tracks.h"
#include "temporal_corners.h"

#include <algorithm>
#include <cmath>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/exposure_temporal_flow.h"
#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/raw_stereo_frontend.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/stereo_photometric.h"

namespace keyframe {
namespace {
bool Inside(const cv::Point2f& pixel, const cv::Mat& image, int margin = 10) {
  return std::isfinite(pixel.x) && std::isfinite(pixel.y) &&
         pixel.x >= margin && pixel.y >= margin &&
         pixel.x < image.cols - margin && pixel.y < image.rows - margin;
}
bool MaskAllows(const cv::Mat& mask, const cv::Point2f& pixel) {
  if (mask.empty()) return true;
  if (!std::isfinite(pixel.x) || !std::isfinite(pixel.y)) return false;
  const int x = cvRound(pixel.x), y = cvRound(pixel.y);
  return x >= 0 && y >= 0 && x < mask.cols && y < mask.rows &&
         mask.at<unsigned char>(y, x) != 0;
}
const cv::TermCriteria kCriteria(cv::TermCriteria::COUNT |
                                     cv::TermCriteria::EPS,
                                 40, .001);
}  // namespace
const cv::Size StereoLkPyramids::kWindow(21, 21);

void StereoLkPyramids::BuildLeftIfNeeded() {
  if (left_.empty())
    cv::buildOpticalFlowPyramid(images_.left, left_, kWindow, kMaxLevel);
}

void StereoLkPyramids::BuildIfNeeded() {
  BuildLeftIfNeeded();
  if (right_.empty())
    cv::buildOpticalFlowPyramid(images_.right, right_, kWindow, kMaxLevel);
}

TemporalFlowResult RawCandidateFlow(const cv::Mat& previous, const cv::Mat& current,
                                    const std::vector<MonoCandidate>& candidates,
                                    TemporalPyramids& pair,
                                    FeatureParallelExecutor* parallel) {
  if (candidates.empty()) return {};
  std::vector<cv::Point2f> before;
  before.reserve(candidates.size());
  for (const auto& c : candidates) before.push_back(c.pixel);
  return ImageTemporalFlow(previous, current, before, false, {}, .7, &pair, parallel);
}

std::vector<Observation> StereoFrontend::Track(
    const cv::Mat& previous, const cv::Mat& current,
    const std::vector<Observation>& features, double exposure_gain,
    const std::vector<cv::Point2f>& predictions,
    TemporalFlowResult* candidate_flow, TemporalPyramids* pyramids,
    const cv::Mat& allowed_mask) const {
  if (candidate_flow) *candidate_flow = {};
  if (raw_context_) {
    TemporalPyramids local;
    auto* pair = pyramids ? pyramids : &local;
    auto mapped = RawStereoFrontend(raw_context_, photometric_stereo_, parallel_)
        .Track(previous, current, features, exposure_gain, predictions, pair,
               allowed_mask);
    if (candidate_flow)
      *candidate_flow = RawCandidateFlow(previous, current, mono_candidates_,
                                         *pair, parallel_);
    return mapped;
  }
  if (features.empty()) return {};
  std::vector<cv::Point2f> before, after;
  for (const auto& feature : features) before.push_back(feature.pixel);
  TemporalPyramids local;
  auto& pair = pyramids ? *pyramids : local;
  pair.Prepare(previous, current);
  const auto& previous_pyramid = pair.previous;
  const auto& current_pyramid = pair.current;
  const bool seeded = !predictions.empty();
  if (seeded) {
    if (predictions.size() != before.size())
      throw std::invalid_argument("Expected one LK prediction per track");
    after = predictions;
    for (size_t i = 0; i < before.size(); ++i)
      if (!Inside(after[i], current)) after[i] = before[i];
  }
  const auto track = [&](const std::vector<cv::Point2f>& source,
                         std::vector<cv::Point2f>& target, int flags) {
    std::vector<cv::Point2f> reverse;
    std::vector<unsigned char> forward_status, reverse_status;
    std::vector<float> errors;
    if (flags) reverse = source;
    cv::calcOpticalFlowPyrLK(previous_pyramid, current_pyramid, source, target,
                             forward_status, errors, {21, 21}, 3, kCriteria, flags);
    cv::calcOpticalFlowPyrLK(current_pyramid, previous_pyramid, target, reverse,
                             reverse_status, errors, {21, 21}, 3, kCriteria, flags);
    std::vector<unsigned char> accepted(source.size());
    for (size_t i = 0; i < source.size(); ++i)
      accepted[i] = forward_status[i] && reverse_status[i] &&
                    Inside(target[i], current) &&
                    MaskAllows(allowed_mask, target[i]) &&
                    cv::norm(source[i] - reverse[i]) < .6;
    return accepted;
  };
  const auto candidates = [&](size_t first, size_t last) {
    std::vector<cv::Point2f> pixels;
    pixels.reserve(last - first);
    for (size_t i = first; i < last; ++i)
      pixels.push_back(mono_candidates_[i].pixel);
    return CandidateFlow(previous_pyramid, current_pyramid, pixels);
  };
  const size_t count = candidate_flow ? mono_candidates_.size() : 0;
  const int flags = seeded ? cv::OPTFLOW_USE_INITIAL_FLOW : 0;
  std::vector<unsigned char> valid;
  if (parallel_ && parallel_->threads() > 1 && before.size() + count >= 80) {
    // Distribute both cohorts across workers. Each index owns its output
    // slots, including invalid tracks, so IDs and rejection order are stable.
    const size_t jobs = parallel_->threads();
    after.resize(before.size());
    valid.resize(before.size());
    if (count) {
      candidate_flow->forward.resize(count);
      candidate_flow->valid.resize(count);
    }
    parallel_->Run(jobs, [&](size_t begin, size_t end) {
      const auto a = before.size() * begin / jobs;
      const auto b = before.size() * end / jobs;
      if (a < b) {
        std::vector<cv::Point2f> source(before.begin() + a, before.begin() + b);
        std::vector<cv::Point2f> output;
        if (seeded) output.assign(after.begin() + a, after.begin() + b);
        const auto success = track(source, output, flags);
        std::copy(output.begin(), output.end(), after.begin() + a);
        std::copy(success.begin(), success.end(), valid.begin() + a);
      }
      const auto start = count * begin / jobs;
      const auto stop = count * end / jobs;
      if (start < stop) {
        const auto flow = candidates(start, stop);
        std::copy(flow.forward.begin(), flow.forward.end(),
                  candidate_flow->forward.begin() + start);
        std::copy(flow.valid.begin(), flow.valid.end(),
                  candidate_flow->valid.begin() + start);
      }
    });
  } else {
    valid = track(before, after, flags);
    if (count) *candidate_flow = candidates(0, count);
  }
  // Retry rejected seeds using the same pyramids and the original visual test.
  if (seeded) {
    std::vector<cv::Point2f> missed, recovered;
    std::vector<size_t> indices;
    for (size_t i = 0; i < before.size(); ++i)
      if (!valid[i] && Inside(predictions[i], current)) {
        missed.push_back(before[i]);
        indices.push_back(i);
      }
    if (!missed.empty()) {
      const auto accepted = track(missed, recovered, 0);
      for (size_t j = 0; j < indices.size(); ++j)
        if (accepted[j]) {
          after[indices[j]] = recovered[j];
          valid[indices[j]] = true;
        }
    }
  }
  std::vector<Observation> result;
  for (size_t i = 0; i < features.size(); ++i)
    if (valid[i]) {
      auto feature = features[i];
      const float disparity =
          feature.right >= 0 ? feature.pixel.x - feature.right : 8.f;
      feature.pixel = after[i];
      feature.right_y = -1;
      feature.right = camera_.baseline > 0 ? after[i].x - disparity : -1.f;
      result.push_back(feature);
    }
  return result;
}
void StereoFrontend::MatchStereo(const StereoImages& images,
                                 std::vector<Observation>& features,
                                 bool refine) const {
  StereoLkPyramids stereo_flow(images);
  MatchStereo(stereo_flow, features, refine);
}

void StereoFrontend::MatchStereo(
    StereoLkPyramids& stereo_flow, std::vector<Observation>& features,
    bool refine, const std::vector<Observation>* verified) const {
  if (raw_context_) {
    RawStereoFrontend(raw_context_, photometric_stereo_, parallel_)
        .MatchStereo(stereo_flow, features, refine);
    return;
  }
  if (features.empty()) return;
  const auto& images = stereo_flow.images();
  const size_t count = features.size();
  std::vector<cv::Point2f> left(count), right(count);
  for (size_t i = 0; i < count; ++i) {
    left[i] = features[i].pixel;
    right[i] = {
        features[i].right >= 0 ? features[i].right : features[i].pixel.x - 8,
        features[i].pixel.y};
  }
  std::vector<unsigned char> accepted(count);
  stereo_flow.BuildIfNeeded();
  const auto& left_pyramid = stereo_flow.left_;
  const auto& right_pyramid = stereo_flow.right_;
  // Fresh disparities still use the full coarse-to-fine search. When a
  // stereo pair just passed that check and the anchor only moved by a
  // subpixel amount, start in its local basin in both directions.
  const auto search = [&](const std::vector<size_t>& indices, bool local) {
    if (indices.empty()) return;
    const int level = local ? 1 : StereoLkPyramids::kMaxLevel;
    std::vector<cv::Point2f> local_left, local_right;
    local_left.reserve(indices.size());
    local_right.reserve(indices.size());
    for (size_t i : indices) {
      local_left.push_back(left[i]);
      local_right.push_back(right[i]);
      if (local) local_right.back().x += left[i].x - (*verified)[i].pixel.x;
    }
    std::vector<unsigned char> local_forward(local_right.size()),
        local_backward;
    std::vector<float> local_errors(local_right.size()), local_backward_errors;
    cv::calcOpticalFlowPyrLK(
        left_pyramid, right_pyramid, local_left, local_right, local_forward,
        local_errors, StereoLkPyramids::kWindow, level,
        kCriteria, cv::OPTFLOW_USE_INITIAL_FLOW);
    std::vector<size_t> forward_indices;
    std::vector<cv::Point2f> reverse_input, local_reverse;
    for (size_t i = 0; i < local_right.size(); ++i) {
      const auto& found = local_right[i];
      const double disparity = local_left[i].x - found.x;
      if (local_forward[i] && Inside(found, images.right) &&
          MaskAllows(images.left_mask, local_left[i]) &&
          MaskAllows(images.right_mask, found) && local_errors[i] < 20 &&
          std::abs(local_left[i].y - found.y) < .8 && disparity > .8 &&
          disparity < 180) {
        forward_indices.push_back(i);
        reverse_input.push_back(found);
        if (local) local_reverse.push_back(local_left[i]);
      }
    }
    if (reverse_input.empty()) return;
    cv::calcOpticalFlowPyrLK(right_pyramid, left_pyramid, reverse_input,
                             local_reverse, local_backward,
                             local_backward_errors, StereoLkPyramids::kWindow,
                             level, kCriteria,
                             local ? cv::OPTFLOW_USE_INITIAL_FLOW : 0);
    for (size_t j = 0; j < forward_indices.size(); ++j) {
      const size_t i = forward_indices[j];
      const size_t index = indices[i];
      accepted[index] = local_backward[j] &&
                        cv::norm(local_left[i] - local_reverse[j]) < .5;
      if (accepted[index]) right[index] = local_right[i];
    }
  };
  const bool rematch = verified && verified->size() == count;
  auto match = [&](size_t begin, size_t end) {
    std::vector<size_t> full, local;
    full.reserve(end - begin);
    if (rematch) local.reserve(end - begin);
    for (size_t i = begin; i < end; ++i) {
      const auto how = rematch ? ViAnchorSearch((*verified)[i], features[i])
                               : ViStereoSearch::kFull;
      if (how == ViStereoSearch::kReuse) {
        accepted[i] = 1;
        right[i].y = features[i].right_y;
      } else if (how == ViStereoSearch::kLocal) {
        local.push_back(i);
      } else {
        full.push_back(i);
      }
    }
    search(local, true);
    // A failed local check falls back to the original global search
    // using the original seed, never the rejected candidate.
    for (size_t i : local)
      if (!accepted[i]) full.push_back(i);
    search(full, false);
  };
  if (parallel_ && count > 1)
    parallel_->Run(count, match);
  else
    match(0, count);
  for (size_t i = 0; i < features.size(); ++i) {
    const bool good = accepted[i];
    if (good && refine && photometric_stereo_)
      StereoPhotometricRefiner().Refine(images, left[i], right[i]);
    features[i].right = good ? right[i].x : -1.f;
    features[i].right_y = good ? right[i].y : -1.f;
  }
}


void StereoFrontend::TrackMonoCandidates(
    const StereoImages& previous, const StereoImages& current,
    const std::vector<Observation>& mapped, OrbAppearanceChecks* appearance,
    std::vector<cv::Point2f>* drifted, int max_hamming,
    const TemporalFlowResult* candidate_flow) {
  if (mono_candidates_.empty()) return;
  TemporalFlowResult local;
  if (!candidate_flow || candidate_flow->valid.empty()) {
    std::vector<cv::Point2f> before;
    before.reserve(mono_candidates_.size());
    for (const auto& c : mono_candidates_) before.push_back(c.pixel);
    local = raw_context_
        ? ImageTemporalFlow(previous.left, current.left, before, false, {}, .7, nullptr, parallel_)
        : ExposureTemporalFlow(previous.left, current.left, before, false, 1., .7);
    candidate_flow = &local;
  }
  const auto& flow = *candidate_flow;
  if (flow.valid.size() != mono_candidates_.size() ||
      flow.forward.size() != mono_candidates_.size())
    throw std::invalid_argument("Unexpected candidate flow size");
  std::vector<MonoCandidate> kept;
  std::vector<TemporalAppearanceObservation> matches;
  kept.reserve(mono_candidates_.size());
  if (appearance) matches.reserve(mono_candidates_.size());
  for (size_t i = 0; i < mono_candidates_.size(); ++i) {
    if (!flow.valid[i]) continue;
    const cv::Point2f p = flow.forward[i];
    if (!MaskAllows(current.left_mask, p)) continue;
    bool duplicate = false;
    for (const auto& observation : mapped)
      if (std::abs(observation.pixel.x - p.x) < 3 &&
          std::abs(observation.pixel.y - p.y) < 3) {
        duplicate = true;
        break;
      }
    if (duplicate) continue;
    MonoCandidate c = mono_candidates_[i];
    if (appearance) matches.push_back({c.track, c.pixel, p});
    c.pixel = p;
    kept.push_back(c);
  }
  if (appearance) {
    const auto checks = mono_candidate_appearance_.Check(previous.left, current.left,
                                                         matches, *appearance, max_hamming);
    size_t index = 0;
    kept.erase(std::remove_if(kept.begin(), kept.end(), [&](const auto& candidate) {
                 const bool reject = checks[index++] == OrbAppearance::kAbruptChange;
                 if (reject) {
                   ++appearance->rejected;
                   mono_candidate_appearance_.Forget(candidate.track);
                   if (drifted) drifted->push_back(candidate.pixel);
                 }
                 return reject;
               }),
               kept.end());
  }
  mono_candidates_ = std::move(kept);
}

size_t StereoFrontend::RedetectDriftedCorners(
    const cv::Mat& image, const std::vector<Observation>& mapped,
    const std::vector<cv::Point2f>& drifted, size_t candidate_limit,
    const cv::Mat& allowed_mask) {
  if (drifted.empty() || mono_candidates_.size() >= candidate_limit ||
      image.cols <= 32 || image.rows <= 32)
    return 0;
  cv::Mat mask = cv::Mat::zeros(image.size(), CV_8UC1);
  auto interior = mask(cv::Rect(16, 16, image.cols - 32, image.rows - 32));
  for (const auto& pixel : drifted)
    cv::circle(interior, pixel - cv::Point2f(16, 16), 24, 255, cv::FILLED);
  if (!allowed_mask.empty() && allowed_mask.size() == image.size())
    cv::bitwise_and(mask, allowed_mask, mask);
  for (const auto& observation : mapped)
    cv::circle(mask, observation.pixel, 9, 0, cv::FILLED);
  for (const auto& candidate : mono_candidates_)
    cv::circle(mask, candidate.pixel, 9, 0, cv::FILLED);
  const auto count = std::min({drifted.size(), candidate_limit - mono_candidates_.size(),
                               size_t{64}});
  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(image, corners, static_cast<int>(count), .01, 9, mask);
  for (const auto& corner : corners)
    mono_candidates_.push_back({next_mono_candidate_++, corner});
  return corners.size();
}

void StereoFrontend::RefillMonoCandidates(
    const cv::Mat& image, const std::vector<Observation>& mapped, int target,
    const cv::Mat& allowed_mask) {
  RefillTemporalCandidates(image, mapped, std::max(target, 400), nullptr,
                           allowed_mask);
}

namespace {
// Count accepted and pending observations before assigning new ones. A
// moving object may have more strong corners than the entire image budget.
// Give the next slot to the least represented cell, breaking ties by
// detector rank, then restore rank order for the selected measurements.
void BalanceCorners(cv::Size size, const std::vector<Observation>& mapped,
                    const std::vector<MonoCandidate>& pending,
                    std::vector<cv::Point2f>& ranked, int needed, size_t reserve = 0) {
  if (needed <= 0 || ranked.size() <= static_cast<size_t>(needed)) return;
  std::array<int, 64> counts = {};
  const auto bin = [&](cv::Point2f p) { return MotionCell(p, size, 8); };
  for (const auto& o : mapped) ++counts[bin(o.pixel)];
  for (const auto& c : pending) ++counts[bin(c.pixel)];
  std::vector<std::pair<int, size_t>> slots;
  slots.reserve(ranked.size());
  for (size_t i = 0; i < ranked.size(); ++i)
    slots.emplace_back(counts[bin(ranked[i])]++, i);
  std::nth_element(slots.begin(), slots.begin() + needed, slots.end());
  std::vector<bool> keep(ranked.size());
  for (int i = 0; i < needed; ++i) keep[slots[i].second] = true;
  size_t pos = 0;
  std::vector<cv::Point2f> backup;
  backup.reserve(reserve);
  for (size_t i = 0; i < ranked.size(); ++i) {
    if (keep[i]) ranked[pos++] = ranked[i];
    else if (backup.size() < reserve) backup.push_back(ranked[i]);
  }
  ranked.resize(pos);
  ranked.insert(ranked.end(), backup.begin(), backup.end());
}

// A lower global quality cutoff alone cannot help when the best corners
// already fill the budget on one object. Preserve the best three quarters,
// then look first in cells with no mapped or pending measurements.
std::vector<cv::Point2f> SpreadWeakCorners(
    const cv::Mat& image, const cv::Mat& mask, int needed,
    const std::vector<Observation>& mapped, const std::vector<MonoCandidate>& pending,
    const TemporalCorners* prepared, bool balance) {
  std::vector<cv::Point2f> ranked;
  // A nearly full frame might only request a few new corners. A pool
  // proportional to that shortfall can miss the entire weak surface.
  const int pool = std::max(needed, 2304);
  if (prepared)
    ranked = prepared->Select(mask, pool, .0008);
  else
    cv::goodFeaturesToTrack(image, ranked, pool, .0008, 8, mask);
  if (balance) {
    BalanceCorners(image.size(), mapped, pending, ranked, needed);
    return ranked;
  }
  if (ranked.size() <= static_cast<size_t>(needed)) return ranked;
  constexpr int cell = 64;
  const int cols = (image.cols + cell - 1) / cell;
  const int rows = (image.rows + cell - 1) / cell;
  std::vector<int> counts(cols * rows);
  const auto bin = [&](cv::Point2f p) {
    return std::clamp(int(p.y) / cell, 0, rows - 1) * cols +
           std::clamp(int(p.x) / cell, 0, cols - 1);
  };
  for (const auto& o : mapped) ++counts[bin(o.pixel)];
  for (const auto& c : pending) ++counts[bin(c.pixel)];
  const size_t first = 3 * needed / 4;
  std::vector<cv::Point2f> result(ranked.begin(), ranked.begin() + first);
  for (const auto& p : result) ++counts[bin(p)];
  std::vector<bool> used(ranked.size());
  // A single textured object can span more empty cells than the remaining
  // budget. Pick the strongest point of the farthest uncovered cell, using
  // score order to break ties. Only the low-resolution grid is searched.
  struct Choice {
    size_t rank;
    int cell;
    int distance;
  };
  std::vector<Choice> choices;
  std::vector<bool> offered(counts.size());
  for (size_t i = first; i < ranked.size(); ++i) {
    const int at = bin(ranked[i]);
    if (counts[at] || offered[at]) continue;
    offered[at] = true;
    choices.push_back({i, at, rows * rows + cols * cols});
  }
  const auto cover = [&](int at) {
    for (auto& c : choices) {
      const int dx = c.cell % cols - at % cols;
      const int dy = c.cell / cols - at / cols;
      c.distance = std::min(c.distance, dx * dx + dy * dy);
    }
  };
  for (int i = 0; i < rows * cols; ++i)
    if (counts[i]) cover(i);
  while (!choices.empty()) {
    const auto next = std::max_element(choices.begin(), choices.end(),
        [](const auto& a, const auto& b) { return a.distance < b.distance; });
    if (!next->distance) break;
    used[next->rank] = true;
    ++counts[next->cell];
    result.push_back(ranked[next->rank]);
    if (result.size() == static_cast<size_t>(needed)) return result;
    cover(next->cell);
  }
  // Restore descending score order for unfilled slots in the last pass.
  for (int quota : {2, 0}) {
    for (size_t i = first; i < ranked.size(); ++i) {
      if (used[i]) continue;
      int& count = counts[bin(ranked[i])];
      if (quota && count >= quota) continue;
      ++count;
      used[i] = true;
      result.push_back(ranked[i]);
      if (result.size() == static_cast<size_t>(needed)) return result;
    }
  }
  return result;
}
}  // namespace

void StereoFrontend::RefillTemporalCandidates(
    const cv::Mat& image, const std::vector<Observation>& mapped, int capacity,
    const TemporalCorners* prepared, const cv::Mat& allowed_mask,
    bool spread_weak_corners, bool balance_candidates) {
  if (capacity <= 0 || image.rows <= 32 || image.cols <= 32) return;
  const auto limit = static_cast<size_t>(capacity);
  if (mono_candidates_.size() >= limit) return;
  cv::Mat mask;
  if (!allowed_mask.empty() && allowed_mask.size() == image.size())
    allowed_mask.copyTo(mask);
  else
    mask = cv::Mat(image.size(), CV_8UC1, cv::Scalar(255));
  for (const auto& observation : mapped)
    cv::circle(mask, observation.pixel, 8, cv::Scalar(0), -1);
  for (const auto& candidate : mono_candidates_)
    cv::circle(mask, candidate.pixel, 8, cv::Scalar(0), -1);
  std::vector<cv::Point2f> corners;
  const int needed = static_cast<int>(limit - mono_candidates_.size());
  const auto detect = [&](double quality) {
    if (prepared)
      corners = prepared->Select(mask, needed, quality);
    else
      cv::goodFeaturesToTrack(image, corners, needed, quality, 8, mask);
  };
  if (spread_weak_corners && needed >= 24 &&
      (balance_candidates || mapped.size() < kWeakTrackingObservations)) {
    corners = SpreadWeakCorners(image, mask, needed, mapped, mono_candidates_, prepared,
                                balance_candidates);
  } else {
    detect(.01);
    if (corners.size() < static_cast<size_t>(std::min(needed / 2, 100)))
      detect(.0025);
  }
  // A full balanced pool already contains weak corners from across the
  // image. Keep the CLAHE rescue for lost tracks or a genuine shortage.
  const bool full = corners.size() == static_cast<size_t>(needed);
  const bool distributed = balance_candidates && !raw_context_ && mono_candidates_.size() >= 64;
  if (mapped.size() < kWeakTrackingObservations &&
      !(full && (distributed || (raw_context_ && raw_context_->rollingShutter())))) {
    StereoFrame reserved;
    reserved.observations = mapped;
    for (const auto& candidate : mono_candidates_)
      reserved.observations.push_back({-1, candidate.pixel});
    const auto original = corners.size();
    const auto extra_limit = std::min(needed, 64);
    AppendContrastCorners(
        image, reserved, extra_limit, corners,
        allowed_mask.empty() ? nullptr : &allowed_mask);
    const auto excess = static_cast<int>(corners.size()) - needed;
    if (excess > 0)
      corners.erase(corners.begin() + original - excess,
                    corners.begin() + original);
  }
  if (balance_candidates)
    LimitNewTracks(image.size(), mapped, mono_candidates_, corners,
                   [](cv::Point2f p) { return p; });
  for (const auto& corner : corners)
    mono_candidates_.push_back(MonoCandidate{next_mono_candidate_++, corner});
}
std::vector<StereoSeed> StereoFrontend::PrepareSeeds(const StereoImages& images,
                                                     const StereoFrame& frame,
                                                     int target) const {
  StereoLkPyramids stereo_flow(images);
  return PrepareSeeds(stereo_flow, frame, target);
}

std::vector<StereoSeed> StereoFrontend::PrepareSeeds(
    StereoLkPyramids& stereo_flow, const StereoFrame& frame, int target) const {
  if (raw_context_)
    return RawStereoFrontend(raw_context_, photometric_stereo_, parallel_)
        .PrepareSeeds(stereo_flow, frame, target, mono_candidates_);
  const int needed = target - static_cast<int>(frame.observations.size());
  if (needed <= 0) return {};
  const auto& images = stereo_flow.images();
  const cv::Mat* allowed =
      images.left_mask.empty() ? nullptr : &images.left_mask;
  auto corners =
      DetectStereoSeedCorners(images.left, frame, needed, mono_candidates_,
                              allowed);
  if (frame.id > 0 && frame.observations.size() < kWeakTrackingObservations)
    AppendContrastCorners(images.left, frame, 2 * needed, corners, allowed);
  if (corners.empty()) return {};
  cv::cornerSubPix(images.left, corners, {4, 4}, {-1, -1}, kCriteria);
  std::vector<Observation> added;
  for (const auto& corner : corners) added.push_back({-1, corner, -1});
  MatchStereo(stereo_flow, added);
  std::vector<StereoSeed> seeds;
  for (const auto& feature : added) {
    if (static_cast<int>(seeds.size()) == needed) break;
    if (feature.right < 0) continue;
    const double depth =
        camera_.fx * camera_.baseline / (feature.pixel.x - feature.right);
    if (depth < .3 || depth > 65) continue;
    const Vector3 local((feature.pixel.x - camera_.cx) * depth / camera_.fx,
                        (feature.pixel.y - camera_.cy) * depth / camera_.fy,
                        depth);
    seeds.push_back({feature, local});
  }
  if (stereo_flow.seed_reference_) {
    const auto& reference = *stereo_flow.seed_reference_;
    const StereoModelContext working(camera_, images.left.cols, images.left.rows);
    VerifyStereoMotion(working.rig(), reference.previous_from_current,
                       reference.previous, images.left, reference.mask,
                       frame.observations.size(), seeds);
  }
  return seeds;
}

std::vector<cv::Point2f> DetectStereoSeedCorners(
    const cv::Mat& image, const StereoFrame& frame, int needed,
    const std::vector<MonoCandidate>& priority,
    const cv::Mat* allowed_mask, bool fast, bool balance_candidates) {
  if (needed <= 0 || image.cols <= 30 || image.rows <= 30) return {};
  cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(0));
  mask(cv::Rect(15, 15, mask.cols - 30, mask.rows - 30)).setTo(255);
  if (allowed_mask && !allowed_mask->empty() &&
      allowed_mask->size() == image.size())
    cv::bitwise_and(mask, *allowed_mask, mask);
  for (const auto& feature : frame.observations)
    cv::circle(mask, feature.pixel, 9, 0, cv::FILLED);
  std::vector<cv::Point2f> corners;
  for (const auto& candidate : priority) {
    if (static_cast<int>(corners.size()) >= needed) break;
    if (!Inside(candidate.pixel, image, 16) ||
        !mask.at<unsigned char>(cvRound(candidate.pixel.y), cvRound(candidate.pixel.x)))
      continue;
    corners.push_back(candidate.pixel);
    cv::circle(mask, candidate.pixel, 9, 0, cv::FILLED);
  }
  // Try the usual supply as well, in case a replacement has no valid depth.
  const size_t reserve = corners.size();
  if (fast) {
    // Avoid a full-image float response and dilation for every wrist
    // keyframe. Preserve priority tracks, the mask and spatial spacing.
    std::vector<cv::KeyPoint> points;
    cv::FAST(image, points, 8, true);
    std::stable_sort(points.begin(), points.end(),
                     [](const auto& a, const auto& b) {
                       return a.response > b.response;
                     });
    const auto target = corners.size() + needed;
    const auto pool = balance_candidates ? std::max<size_t>(target, 2304) : target;
    for (const auto& point : points) {
      if (!mask.at<uchar>(cvRound(point.pt.y), cvRound(point.pt.x))) continue;
      corners.push_back(point.pt);
      if (corners.size() >= pool) break;
      cv::circle(mask, point.pt, 10, 0, cv::FILLED);
    }
    if (corners.size() >= static_cast<size_t>(needed / 2)) {
      if (balance_candidates)
        BalanceCorners(image.size(), frame.observations, {}, corners, needed, reserve);
      return corners;
    }
  }
  std::vector<cv::Point2f> fresh;
  const bool spread = fast && balance_candidates;
  cv::goodFeaturesToTrack(image, fresh, spread ? std::max(needed, 2304) : needed,
                          spread ? .0008 : .008, 10, mask, 5);
  corners.insert(corners.end(), fresh.begin(), fresh.end());
  if (spread)
    BalanceCorners(image.size(), frame.observations, {}, corners, needed, reserve);
  return corners;
}

void AppendContrastCorners(const cv::Mat& image, const StereoFrame& reserved,
                           int limit, std::vector<cv::Point2f>& corners,
                           const cv::Mat* allowed_mask) {
  cv::Mat enhanced;
  cv::createCLAHE(3., {8, 8})->apply(image, enhanced);
  StereoFrame occupied;
  occupied.observations = reserved.observations;
  for (const auto& corner : corners)
    occupied.observations.push_back({-1, corner});
  const auto extra = DetectStereoSeedCorners(enhanced, occupied, limit, {},
                                             allowed_mask);
  corners.insert(corners.end(), extra.begin(), extra.end());
}

}  // namespace keyframe
