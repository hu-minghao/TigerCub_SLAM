#include "tiger_vslam/landmark_manager.h"

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "tiger_vslam/observation_contract.h"

namespace keyframe {
LandmarkState ClassifyLandmarkSupport(size_t keyframes, int birth_frame,
                                      int last_frame, int window_start) {
  if (keyframes >= 2) return LandmarkState::kConfirmed;
  if (birth_frame >= 0 && birth_frame < window_start &&
      last_frame < window_start)
    return LandmarkState::kDormant;
  return LandmarkState::kCandidate;
}

const char* LandmarkStateName(LandmarkState state) {
  switch (state) {
    case LandmarkState::kCandidate:
      return "candidate";
    case LandmarkState::kConfirmed:
      return "confirmed";
    case LandmarkState::kDormant:
      return "dormant";
    case LandmarkState::kRetired:
      return "retired";
  }
  return "unknown";
}

int LandmarkWindowStart(const std::vector<int>& keyframes, int window) {
  const size_t span = static_cast<size_t>(std::max(2, window));
  return keyframes.size() >= span ? keyframes[keyframes.size() - span] : -1;
}

const char* LandmarkSourceName(LandmarkSource source) {
  switch (source) {
    case LandmarkSource::kRectifiedStereoSeed:
      return "rectified_stereo_seed";
    case LandmarkSource::kRawStereoSeed:
      return "raw_stereo_seed";
    case LandmarkSource::kCrossKeyframe:
      return "cross_keyframe";
    case LandmarkSource::kMonocularTemporal:
      return "monocular_temporal";
    case LandmarkSource::kArchiveUnknown:
      return "archive_unknown";
  }
  return "unknown";
}
LandmarkManager::Prepared LandmarkManager::PreparePromotion(
    const std::vector<StereoSeed>& seeds, const StereoFrame& bound_frame,
    StereoFactorKind kind) {
  Prepared prepared;
  prepared.reserve(seeds.size());
  const size_t offset = bound_frame.observations.size() - seeds.size();
  const auto source = kind == StereoFactorKind::kModelPixel
                          ? LandmarkSource::kRawStereoSeed
                          : LandmarkSource::kRectifiedStereoSeed;
  for (size_t i = 0; i < seeds.size(); ++i) {
    const auto& position = seeds[i].position;
    prepared.push_back({source,
                        bound_frame.id,
                        {position.x(), position.y(), position.z()},
                        bound_frame.observations[offset + i]});
  }
  return prepared;
}
LandmarkManager::Prepared LandmarkManager::PrepareImport(size_t point_count) {
  return Prepared(point_count);
}
void LandmarkManager::ReserveAppend(size_t extra) {
  if (extra > origins_.max_size() - origins_.size())
    throw std::length_error("Too many landmark origins");
  const size_t needed = origins_.size() + extra;
  if (needed > retired_.capacity()) {
    const size_t grown = retired_.capacity() <= retired_.max_size() / 2
                             ? retired_.capacity() * 2
                             : retired_.max_size();
    retired_.reserve(std::max(needed, grown));
  }
  if (needed <= origins_.capacity()) return;
  const size_t grown = origins_.capacity() <= origins_.max_size() / 2
                           ? origins_.capacity() * 2
                           : origins_.max_size();
  origins_.reserve(std::max(needed, grown));
}
void LandmarkManager::InstallAppend(Prepared prepared) noexcept {
  static_assert(std::is_nothrow_move_constructible<LandmarkOrigin>::value,
                "Reserved origins installation must not throw");
  static_assert(std::is_nothrow_destructible<LandmarkOrigin>::value,
                "Prepared origins destruction must not throw");
  assert(prepared.size() <= origins_.capacity() - origins_.size());
  for (auto& origin : prepared) {
    origins_.push_back(std::move(origin));
    retired_.push_back(false);
  }
}
void LandmarkManager::InstallImport(Prepared prepared,
                                    std::vector<uint8_t> retired) noexcept {
  origins_.swap(prepared);
  retired_.swap(retired);
}
LandmarkOriginSnapshot LandmarkManager::Snapshot() const {
  return {origins_, origins_.capacity() * sizeof(LandmarkOrigin)};
}
}  // namespace keyframe
