#include "tiger_vslam/global_loop_detector.h"
#include <limits>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <unordered_set>

#include "tiger_vslam/stereo_model_context.h"

namespace keyframe {
namespace {
constexpr int kMaximumGroupOrdinalDistance = 6;
constexpr int kRequiredConsecutiveHits = 3;
constexpr int kAcceptedCooldownKeyframes = 10;
constexpr size_t kRecentOrdinalWindow = 50;
constexpr size_t kMonoRecentOrdinalWindow = 12;
constexpr size_t kStrongCovisibilityPoints = 30;

}  // namespace

GlobalLoopDetector::GlobalLoopDetector(
    const Camera& camera, const std::filesystem::path& vocabulary_path,
    FeatureParallelExecutor* parallel, int loop_features,
    std::shared_ptr<const StereoModelContext> raw)
    : camera_(camera),
      vocabulary_(vocabulary_path),
      parallel_(parallel),
      loop_features_(loop_features),
      raw_(std::move(raw)) {}

std::vector<LoopPlace> GlobalLoopDetector::QueryAndRemember(
    const StereoImages& images, const StereoFrame& frame, int ordinal,
    int query_stride, LoopQueryTiming* timing,
    const std::vector<Landmark>* map_points) {
  if (features_.find(frame.id) != features_.end()) {
    throw std::invalid_argument("A keyframe can only be remembered once");
  }

  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  const auto elapsed = [](auto from, auto to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
  };
  LoopFeatures extracted;
  if (monocular_) {
    const auto lookup = [map_points](int id) -> Vector3 {
      if (!map_points || id < 0 || static_cast<size_t>(id) >= map_points->size())
        return Vector3::Constant(std::numeric_limits<double>::quiet_NaN());
      return (*map_points)[id].position;
    };
    extracted = ExtractMonoLoopFeatures(raw_ ? &raw_->rig().left() : nullptr,
                                        images.left, frame, ordinal, lookup,
                                        loop_features_);
  } else {
    extracted = ExtractLoopFeatures(camera_, images, frame, ordinal, parallel_,
                                    loop_features_, raw_);
  }
  // Retrieval uses repeatable image features even when tracking selected
  // different landmarks on the two visits. Geometry still uses observations.
  const cv::Mat appearance = monocular_
      ? ExtractLoopDescriptors(images.left, frame, ordinal, loop_features_)
      : extracted.descriptors;
  const auto features_done = Clock::now();
  const LoopWords words = vocabulary_.Transform(appearance);
  const auto vocabulary_done = Clock::now();
  std::vector<LoopPlace> queried =
      index_.Query(words, frame.timestamp, 10, ordinal,
                   monocular_ ? kMonoRecentOrdinalWindow : kRecentOrdinalWindow);
  std::unordered_set<int> current_points;
  for (const auto& observation : extracted.observations)
    if (observation.point >= 0) current_points.insert(observation.point);
  queried.erase(std::remove_if(queried.begin(), queried.end(),
                               [&](const LoopPlace& place) {
                                 const auto found = features_.find(place.frame);
                                 if (found == features_.end()) return false;
                                 size_t shared = 0;
                                 size_t mapped = 0;
                                 for (const auto& observation :
                                      found->second.observations) {
                                   if (observation.point < 0) continue;
                                   ++mapped;
                                   shared += current_points.count(observation.point);
                                 }
                                 return shared >= kStrongCovisibilityPoints &&
                                        (!monocular_ ||
                                         shared >= .6 * std::min(mapped, current_points.size()));
                               }),
                queried.end());

  const bool consecutive = previous_query_ordinal_ >= 0 &&
                           ordinal > previous_query_ordinal_ &&
                           ordinal - previous_query_ordinal_ == query_stride;
  if (!consecutive) previous_candidates_.clear();

  std::vector<CandidateStreak> current_candidates;
  std::vector<LoopPlace> consistent;
  for (const auto& place : queried) {
    int hits = 1;
    for (const auto& previous : previous_candidates_)
      if (std::abs(place.ordinal - previous.ordinal) <=
          kMaximumGroupOrdinalDistance)
        hits = std::max(hits, previous.hits + 1);
    current_candidates.push_back({place.ordinal, hits});
    if (hits >= kRequiredConsecutiveHits) consistent.push_back(place);
  }
  previous_candidates_ = std::move(current_candidates);
  previous_query_ordinal_ = ordinal;
  index_.Insert(frame.id, ordinal, frame.timestamp, words);
  features_.emplace(frame.id, std::move(extracted));
  if (timing) {
    timing->features_ms = elapsed(started, features_done);
    timing->vocabulary_ms = elapsed(features_done, vocabulary_done);
    timing->index_ms = elapsed(vocabulary_done, Clock::now());
  }

  const bool cooling_down =
      last_accepted_ordinal_ >= 0 &&
      ordinal - last_accepted_ordinal_ < kAcceptedCooldownKeyframes;
  if (cooling_down) return {};
  return consistent;
}

const LoopFeatures& GlobalLoopDetector::Features(int frame) const {
  const auto found = features_.find(frame);
  if (found == features_.end()) {
    throw std::out_of_range("Loop features are unavailable for the frame");
  }
  return found->second;
}

void GlobalLoopDetector::Clear() {
  index_.Clear();
  features_.clear();
  previous_candidates_.clear();
  previous_query_ordinal_ = -1;
  last_accepted_ordinal_ = -1;
}

void GlobalLoopDetector::Accepted(int ordinal) {
  last_accepted_ordinal_ = ordinal;
  previous_candidates_.clear();
  previous_query_ordinal_ = ordinal;
}

}  // namespace keyframe
