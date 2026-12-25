#ifndef TIGER_VSLAM_LANDMARK_MANAGER_H_
#define TIGER_VSLAM_LANDMARK_MANAGER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "tiger_vslam/euroc.h"

namespace keyframe {
class LocalMappingBackend;
enum class StereoFactorKind;
enum class LandmarkState { kCandidate, kConfirmed, kDormant, kRetired };
struct LandmarkDisplaySample {
  int id;
  Vector3 position;
  std::optional<LandmarkState> state;
  // Working-camera coordinates, taken from the same map revision as XYZ.
  int64_t host_timestamp_ns = -1;
  Vector3 host_position = Vector3::Zero();
};
LandmarkState ClassifyLandmarkSupport(size_t keyframes, int birth_frame,
                                      int last_frame, int window_start);
const char* LandmarkStateName(LandmarkState state);
int LandmarkWindowStart(const std::vector<int>& keyframes, int window);

enum class LandmarkSource {
  kRectifiedStereoSeed,
  kRawStereoSeed,
  kArchiveUnknown,
  kCrossKeyframe,
  kMonocularTemporal
};
const char* LandmarkSourceName(LandmarkSource source);
struct CrossKeyframeBirth {
  int host_keyframe = -1;
  Observation host_measurement;
  double relative_sigma = 0;
  double parallax_radians = 0;
  int support_keyframe = -1;
  Observation support_measurement;
};
struct LandmarkOrigin {
  LandmarkSource source = LandmarkSource::kArchiveUnknown;
  int birth_keyframe = -1;
  std::array<double, 3> point_left{};
  Observation measurement;
  std::shared_ptr<const CrossKeyframeBirth> cross_keyframe = {};
};
struct LandmarkOriginSnapshot {
  std::vector<LandmarkOrigin> origins;
  // Manager-owned vector capacity, excluding shared binding pointees. The
  // returned copy's vector capacity is a separate temporary payload budget.
  size_t retained_capacity_bytes = 0;
};
// Immutable point-slot metadata; only the map owner can prepare and install.
class LandmarkManager {
 private:
  friend class LocalMappingBackend;
  using Prepared = std::vector<LandmarkOrigin>;
  static Prepared PreparePromotion(const std::vector<StereoSeed>& seeds,
                                   const StereoFrame& bound_frame,
                                   StereoFactorKind kind);
  static Prepared PrepareImport(size_t point_count);
  void ReserveAppend(size_t extra);
  // Preconditions: ReserveAppend succeeded and no write intervened.
  void InstallAppend(Prepared prepared) noexcept;
  void InstallImport(Prepared prepared, std::vector<uint8_t> retired) noexcept;
  LandmarkOriginSnapshot Snapshot() const;
  std::vector<LandmarkOrigin> origins_;
  std::vector<uint8_t> retired_;
  // Lazy memo for immutable birth measurements. NaN means unevaluated.
  mutable std::vector<double> birth_relative_sigma_;
};
}  // namespace keyframe
#endif
