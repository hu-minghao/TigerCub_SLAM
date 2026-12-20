#pragma once

#include <cstdint>

namespace keyframe::inertial {
// Tracking owns this state. Read only during the mapping handoff.
struct FisheyeLoad {
  bool behind = false;
  int conditional = 0;
  bool deferred = false;

  void Observe(int64_t prediction_age_ns, int64_t image_span_ns) {
    // Subtract the natural age of the last correction at the new image.
    // A slow camera alone must never trigger load shedding.
    const auto lag = prediction_age_ns - image_span_ns;
    if (lag > 100000000) behind = true;
    if (lag < 30000000) behind = false;
  }

  bool Joint(bool due, bool required) const {
    if (required) return true;
    // Never accelerate a high-rate camera's normal joint schedule. Only
    // a deferred solve may move onto a non-due frame.
    return (due || deferred) && (!behind || conditional >= 2);
  }

  void Accepted(bool latest_only, bool skipped_due) {
    deferred = latest_only && (skipped_due || deferred);
    if (!latest_only)
      conditional = 0;
    else if (conditional < 2)
      ++conditional;
  }
};
}  // namespace keyframe::inertial
