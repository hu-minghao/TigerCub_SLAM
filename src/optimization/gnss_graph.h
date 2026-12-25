#pragma once

#include <deque>

#include "gnss_observations.h"

namespace keyframe::gnss {

// Global keyframes are at receiver epochs. The local poses, interpolated
// between bracketing exposures, are immutable. Translation is at the IMU.
// Raw mode adds antenna velocity, four clock biases and oscillator drift.
using State = Eigen::Matrix<double, 12, 1>;
struct Node {
  GnssEpoch measurement;
  CameraPose local;
  Vector3 body_velocity = Vector3::Zero();
  // Time derivative of R_odom_body over the bracketing exposures.
  Matrix3 rotation_rate = Matrix3::Zero();
  Vector3 position = Vector3::Zero();  // Fix, in ENU. Unused as a raw factor.
  // Additional local odometry uncertainty on this edge, only after
  // independent receiver epochs agree on a motion discrepancy.
  double odom_sigma_m = 0.;
  double velocity_sigma_mps = 0.;
  State x = State::Zero();
  std::bitset<4> clock_valid;
  bool clock_reset = false;
  int64_t Time() const { return measurement.timestamp_ns; }
  Vector3 Antenna(const Vector3& arm) const { return local.Transform(arm); }
  Vector3 Velocity(const Vector3& arm) const {
    return body_velocity + rotation_rate * arm;
  }
};

struct Reference {
  Vector3 center;
  Matrix3 enu_from_ecef;
  Matrix3 base;
  Matrix3 Rotation(double yaw) const {
    return Eigen::AngleAxisd(yaw, Vector3::UnitZ()).toRotationMatrix() * base;
  }
  Vector3 Local(const Vector3& ecef) const {
    return enu_from_ecef * (ecef - center);
  }
  Vector3 Ecef(const Vector3& position) const {
    return center + enu_from_ecef.transpose() * position;
  }
};

class Graph {
 public:
  Graph(Reference reference, const GnssSettings& settings)
      : ref(std::move(reference)),
        dim_(settings.mode == GnssMode::kRaw ? 12 : 4),
        capacity_(settings.window_size),
        estimate_arm_(settings.estimate_lever_arm),
        nominal_arm_(settings.body_to_antenna_m),
        arm_sigma_(settings.lever_arm_prior_sigma_m),
        arm_(nominal_arm_) {}
  const Node& Last() const { return nodes_.back(); }
  std::vector<GnssJointEpoch> JointEpochs(bool include_priors) const;
  const Matrix3& ArmProjector() const { return arm_projector_; }
  const Vector3& Arm() const { return arm_; }
  int ArmRank() const { return arm_rank_; }
  bool Append(Node node);
  bool Initialize(std::deque<Node> nodes);
  Reference ref;

 private:
  struct Equations;
  void NodeFactors(Equations& problem, int i) const;
  void MotionFactors(Equations& problem, int i) const;
  bool Optimize();
  bool Marginalize();
  int dim_;
  size_t capacity_;
  const bool estimate_arm_;
  const Vector3 nominal_arm_;
  const double arm_sigma_;
  Vector3 arm_;
  int arm_rank_ = 0;
  Matrix3 arm_projector_ = Matrix3::Zero();
  std::deque<Node> nodes_;
  std::optional<GnssJointPrior> prior_;
};
}  // namespace keyframe::gnss
