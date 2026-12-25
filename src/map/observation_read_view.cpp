#include <algorithm>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tiger_vslam/observation_store.h"
#include "tiger_vslam/observation_store_internal.h"

namespace keyframe {
ObservationRange::ObservationRange(
    std::shared_ptr<const ObservationSnapshot> root,
    std::shared_ptr<const FrozenObservationFrame> record)
    : root_(std::move(root)), record_(std::move(record)) {}

ObservationFrameInfo ObservationRange::info() const noexcept {
  return record_->info_;
}

size_t ObservationRange::size() const noexcept {
  return record_->observations_.size();
}

Observation ObservationRange::at(size_t ordinal) const {
  return record_->observations_.at(ordinal);
}

ObservationReadView::ObservationReadView(
    std::shared_ptr<const ObservationSnapshot> root,
    const ObservationOverlay* overlay)
    : root_(std::move(root)),
      overlay_(overlay),
      overlay_generation_(overlay == nullptr ? 0 : overlay->generation()) {
  if (root_ == nullptr) {
    throw std::invalid_argument("observation read view needs a snapshot");
  }
  if (overlay_ != nullptr && overlay_->session() != root_->session()) {
    throw std::invalid_argument("observation view and overlay sessions differ");
  }
}

void ObservationReadView::CheckGeneration() const {
  if (overlay_ != nullptr && overlay_->generation() != overlay_generation_) {
    throw std::logic_error("observation overlay changed after view creation");
  }
}

uint64_t ObservationReadView::session() const {
  CheckGeneration();
  return root_->session();
}

std::shared_ptr<const FrozenObservationFrame>
ObservationReadView::EffectiveFrame(int frame_id) const {
  const auto base = root_->frames_.find(frame_id);
  const bool has_base = base != root_->frames_.end();
  const std::shared_ptr<const FrozenObservationFrame>* change = nullptr;
  if (overlay_ != nullptr) {
    const auto overlay_frame = overlay_->impl_->frames.find(frame_id);
    if (overlay_frame != overlay_->impl_->frames.end()) {
      change = &overlay_frame->second;
    }
  }
  if (has_base && change != nullptr) {
    const ObservationFrameInfo base_info = base->second->info_;
    const ObservationFrameInfo change_info = (*change)->info_;
    if (base_info.keyframe != change_info.keyframe) {
      throw std::invalid_argument("snapshot and overlay frame roles differ");
    }
    if (change_info.last_seq > base_info.last_seq ||
        (change_info.last_seq == base_info.last_seq &&
         change_info.revision >= base_info.revision)) {
      return *change;
    }
    return base->second;
  }
  if (change != nullptr) return *change;
  if (has_base) return base->second;
  return nullptr;
}

ObservationRange ObservationReadView::RawObservations(int frame_id) const {
  CheckGeneration();
  if (frame_id < 0) {
    throw std::invalid_argument("frame ID must be nonnegative");
  }
  auto record = EffectiveFrame(frame_id);
  if (record == nullptr) {
    throw std::out_of_range("observation frame is missing");
  }
  return ObservationRange(root_, std::move(record));
}

std::vector<int> ObservationReadView::RawObservers(int point_id) const {
  return std::move(
      *BoundedRawObservers(point_id, std::numeric_limits<size_t>::max()));
}

std::optional<std::vector<int>> ObservationReadView::BoundedRawObservers(
    int point_id, size_t max_candidates) const {
  CheckGeneration();
  if (point_id < 0) {
    throw std::invalid_argument("point ID must be nonnegative");
  }
  static const std::vector<int> empty;
  const auto base = root_->postings_.find(point_id);
  const auto overlay_posting =
      overlay_ == nullptr ? std::map<int, std::vector<int>>::const_iterator{}
                          : overlay_->impl_->postings.find(point_id);
  const std::vector<int>& base_frames =
      base == root_->postings_.end() ? empty : base->second;
  const std::vector<int>& overlay_frames =
      overlay_ == nullptr || overlay_posting == overlay_->impl_->postings.end()
          ? empty
          : overlay_posting->second;
  if (base_frames.size() > max_candidates ||
      overlay_frames.size() > max_candidates - base_frames.size())
    return std::nullopt;

  // Each layer maintains an exact sorted posting list. A frame lookup
  // is only necessary when a revision in another layer can shadow it.
  // The live VI map starts with an empty archive and writes to the overlay.
  if (root_->frames_.empty()) return overlay_frames;
  if (!overlay_ || overlay_->impl_->frames.empty()) return base_frames;

  std::vector<int> candidates;
  candidates.reserve(base_frames.size() + overlay_frames.size());
  std::set_union(base_frames.begin(), base_frames.end(), overlay_frames.begin(),
                 overlay_frames.end(), std::back_inserter(candidates));

  std::vector<int> observers;
  observers.reserve(candidates.size());
  for (const int frame_id : candidates) {
    const auto record = EffectiveFrame(frame_id);
    if (record != nullptr &&
        std::binary_search(record->point_ids_.begin(), record->point_ids_.end(),
                           point_id)) {
      observers.push_back(frame_id);
    }
  }
  return observers;
}

std::optional<int> ObservationReadView::FirstRawKeyframeObserver(
    int point_id) const {
  const std::vector<int> observers = RawObservers(point_id);
  for (const int frame_id : observers) {
    const auto record = EffectiveFrame(frame_id);
    if (record->info_.keyframe) return frame_id;
  }
  return std::nullopt;
}
}  // namespace keyframe
