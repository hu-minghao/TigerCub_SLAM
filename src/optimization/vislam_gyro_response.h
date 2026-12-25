#ifndef TIGER_VSLAM_VISLAM_GYRO_RESPONSE_H_
#define TIGER_VSLAM_VISLAM_GYRO_RESPONSE_H_

#include <ceres/ceres.h>

#include <deque>

#include "tiger_vslam/inertial_batch.h"

namespace keyframe::inertial {
// A single small, dimensionless correction for an entire batch. The camera
// and accelerometer axes are fixed during this solve. No separate gyro
// rotation parameter is added alongside the nine response coefficients.
struct GyroResponseFit {
  using Coefficients = Eigen::Matrix<double, 9, 1>;
  Coefficients error = Coefficients::Zero();  // Row-major M - I.
  double sigma = 0.;
  double excitation = 0.;
  bool Active() const { return sigma > 0.; }
  Matrix3 Matrix() const;
  void Initialize(double prior, const std::vector<StereoFrame>& frames,
                  const std::vector<State>& states);
  void AddPrior(ceres::Problem& problem);
  ceres::CostFunction* Motion(const Preintegration& delta,
                              const ImuNoise& noise,
                              const GyroResponseJacobian& jacobian) const;
  void Write(const std::filesystem::path& path) const;
};

// A single small rotation is observable with less motion than a general
// response matrix. The nominal gyro and accelerometer axes from the input
// calibration are fixed. Probes use private copies of the history solve.
struct GyroRotationFit {
  Vector3 angle = Vector3::Zero();
  double excitation = 0.;
  double sigma = 0.;
  bool Active() const { return sigma > 0.; }
  void Initialize(double prior, const std::vector<StereoFrame>& frames,
                  const std::vector<State>& states);
  void AddPrior(ceres::Problem& problem);
  ceres::CostFunction* Motion(const Preintegration& delta,
                              const ImuNoise& noise,
                              const GyroResponseJacobian& jacobian) const;
};

// Only a confirmed rotation is installed. Overlapping solves test stability
// over time. They are never treated as statistically independent priors.
class GyroRotationCalibration {
 public:
  bool Due(int64_t timestamp) const;
  void Observe(int64_t timestamp, const GyroRotationFit& fit);
  bool Locked() const { return locked_; }
  // Leave one probe interval for the asynchronous confirmation to
  // arrive. Backend latency within that interval cannot select the
  // first IMU edge that uses a different sensor model.
  bool ActiveAt(int64_t timestamp, bool asynchronous) const {
    return locked_ && (!asynchronous ||
                       timestamp - estimates_.back().first >= kProbeInterval);
  }
  const Matrix3& Response() const { return response_; }
  const Vector3& Angle() const { return angle_; }

 private:
  static constexpr int64_t kProbeInterval = 999999000LL;
  bool locked_ = false;
  Matrix3 response_ = Matrix3::Identity();
  Vector3 angle_ = Vector3::Zero();
  std::deque<std::pair<int64_t, Vector3>> estimates_;
};
}  // namespace keyframe::inertial
#endif
