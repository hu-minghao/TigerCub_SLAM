#ifndef TIGER_VSLAM_ONLINE_VISLAM_H_
#define TIGER_VSLAM_ONLINE_VISLAM_H_

#include "tiger_vslam/euroc.h"

namespace keyframe {
class LocalMappingBackend;
namespace inertial {
struct BatchSeed;
}  // namespace inertial
struct ImuOdometrySample {
  int64_t timestamp_ns;
  CameraPose odom_from_body;
  Vector3 velocity;
  int64_t last_update_ns;
  uint64_t segment;
};
using ImuOdometryCallback = std::function<void(const ImuOdometrySample&)>;

// Predict runs in tracking. Refine runs in the blocking mapping transaction
// after admission, with exclusive ownership of the formal map.
class OnlineVislam {
 public:
  OnlineVislam(const std::filesystem::path& dataset,
               const std::filesystem::path& output,
               std::shared_ptr<const StereoFactorFactory> factory,
               const StereoConfig& config, ImuOdometryCallback callback = {});
  ~OnlineVislam();
  const inertial::BatchSeed* FinalSeed() const;
  double Scale() const;
  CameraPose BodyFromCamera() const;
  std::optional<CameraPose> GravityFromMap() const;
  std::optional<CameraPose> Predict(const StereoFrame& reference,
                                    int64_t timestamp,
                                    const CameraPose& constant_motion);
  void Refine(LocalMappingBackend& backend);
  void ProtectObservations(std::vector<int>& hosts) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace keyframe
#endif
