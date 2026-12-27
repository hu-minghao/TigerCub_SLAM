#ifndef TIGER_VSLAM_IMU_H_
#define TIGER_VSLAM_IMU_H_
#include "tiger_vslam/euroc.h"
namespace keyframe {
struct ImuSample {
  int64_t timestamp = 0;
  Vector3 gyro = Vector3::Zero(), acceleration = Vector3::Zero();
  bool interpolated = false;
  // Maximum interval ending at this packet. Carries the source's clock
  // tolerance through interpolation, preintegration and IMU playback.
  int32_t max_interval_ns = 20000000;
  bool Follows(int64_t previous_ns) const {
    return timestamp > previous_ns && timestamp - previous_ns <= max_interval_ns;
  }
};
struct ImuNoise {
  double gyro = 0, acceleration = 0, gyro_walk = 0, acceleration_walk = 0;
};
class ImuData {
 public:
  explicit ImuData(const std::filesystem::path& dataset);
  std::vector<ImuSample> Between(int64_t begin, int64_t end) const;
  // Both interpolation brackets and every intervening packet must be usable.
  bool CoversInterval(int64_t begin, int64_t end) const;
  const std::vector<ImuSample>& packets() const { return samples_; }
  ImuSample At(int64_t timestamp) const { return Interpolate(timestamp); }
  // Scale the accelerometer white-noise density; gyro noise and bias walks
  // retain their datasheet calibration.
  void ScaleNoise(double factor);
  void ScaleNoise(const StereoConfig& config);
  const ImuNoise& noise() const { return noise_; }

 private:
  ImuSample Interpolate(int64_t timestamp) const;
  std::vector<ImuSample> samples_;
  ImuNoise noise_;
};
struct Preintegration {
  double dt = 0;
  Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
  Vector3 velocity = Vector3::Zero(), position = Vector3::Zero();
  Eigen::Matrix<double, 9, 6> bias_jacobian =
      Eigen::Matrix<double, 9, 6>::Zero();
  // Lower triangular inverse Cholesky, ordered theta, v, p, bg, ba.
  Eigen::Matrix<double, 15, 15> information =
      Eigen::Matrix<double, 15, 15>::Identity();
  Eigen::Matrix<double, 6, 1> bias = Eigen::Matrix<double, 6, 1>::Zero();
};
Preintegration Preintegrate(const std::vector<ImuSample>& samples,
                            const ImuNoise& noise,
                            const Eigen::Matrix<double, 6, 1>& bias =
                                Eigen::Matrix<double, 6, 1>::Zero());
Preintegration TangentPreintegrate(const std::vector<ImuSample>& samples,
                                  const ImuNoise& noise,
                                  const Eigen::Matrix<double, 6, 1>& bias =
                                      Eigen::Matrix<double, 6, 1>::Zero());
// After the fixed sensor-axis rotations, omega = M (gyro - bg).
// Rows are right rotation, velocity and position. Columns are M in row
// order. Bias and density units remain those of the input IMU stream.
using GyroResponseJacobian = Eigen::Matrix<double, 9, 9>;
Preintegration PreintegrateWithGyroResponse(
    const std::vector<ImuSample>& samples, const ImuNoise& noise,
    const Eigen::Matrix<double, 6, 1>& bias, PreintegrationMethod method,
    const Matrix3& response, GyroResponseJacobian* jacobian = nullptr);
bool OptimizeStereoInertial(const EurocReader& reader,
                            const std::filesystem::path& dataset,
                            const std::filesystem::path& output,
                            std::vector<StereoFrame>& frames,
                            std::vector<Landmark>& points,
                            const StereoConfig& config,
                            const std::function<void()>& checkpoint = {});
}  // namespace keyframe
#endif
