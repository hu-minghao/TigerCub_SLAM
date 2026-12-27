#ifndef TIGER_VSLAM_IMU_STATIONARY_H_
#define TIGER_VSLAM_IMU_STATIONARY_H_
#include "tiger_vslam/imu.h"
namespace keyframe {
// One near-field measurement can veto a stop, but cannot establish one.
inline bool StillGround(const GroundVelocity& ground) {
  return ground.sigma > 0. && ground.sigma <= .05 &&
         ground.metres_per_second.norm() < .025;
}
struct StationaryWindow {
  int64_t begin = 0, end = 0;
  int features = 0, cells = 0;
  double median = 0, p95 = 0;
  Vector3 gyro_mean = Vector3::Zero();
  Vector3 gyro_std = Vector3::Zero(), acceleration_std = Vector3::Zero();
  // Online veto after image/IMU detection. Distant points can have
  // subpixel flow during uniform motion. The initializer has no velocity
  // estimate and deliberately uses StationaryEvidence alone.
  bool AllowsZeroVelocity(const Vector3& gyro_bias, const Vector3& previous,
                          const Vector3& predicted) const {
    constexpr double limit = .10;  // m/s, five times the ZUPT residual scale
    return (gyro_mean - gyro_bias).norm() < .012 &&
           previous.norm() < limit && predicted.norm() < limit;
  }
};
// Uses image coordinates and sensor samples only, never poses or ground truth.
std::vector<StationaryWindow> DetectStationary(
    const std::vector<StereoFrame>& frames, const ImuData& imu, cv::Size size);
bool StationaryEvidence(const std::vector<StereoFrame>& frames,
                        const std::vector<ImuSample>& samples, cv::Size size,
                        StationaryWindow& result);
void WriteStationary(const std::filesystem::path& path,
                     const std::vector<StationaryWindow>& windows);
}  // namespace keyframe
#endif
