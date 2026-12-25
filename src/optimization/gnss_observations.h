#pragma once

#include <algorithm>
#include <bitset>
#include <cmath>

#include "tiger_vslam/gnss.h"

namespace keyframe::gnss {

constexpr double light = 299792458.;
constexpr double earth_rate = 7.2921151467e-5;
constexpr double deg = 3.14159265358979323846 / 180.;

// Same process model on both sides of the receiver/VI marginalization cut.
inline double VelocitySigma(double speed) { return .25 + .05 * speed; }
inline double IncrementSigma(double dt, double distance) {
  return .03 + .06 * distance + .08 * std::sqrt(dt);
}
inline double VelocityWeight(double dt) { return .5 * std::min(dt, 1.); }

struct Solution {
  Vector3 position = Vector3::Zero(), velocity = Vector3::Zero();  // ECEF.
  Eigen::Vector4d clock = Eigen::Vector4d::Zero();
  std::bitset<4> clock_valid;
  double drift = 0.;
  double accuracy = 0.;
  bool has_velocity = false;
};

struct SignalModel {
  double range, rate;  // Predicted minus observed before receiver clocks.
  Vector3 range_dp, rate_dp, rate_dv;
};
int System(const GnssSignal& signal);
bool Valid(const GnssSignal& signal);
SignalModel Model(const GnssSignal& signal, const Vector3& position,
                  const Vector3& velocity);
bool AboveMask(const GnssSignal& signal, const Vector3& position,
               const Matrix3& enu);
// Standalone position and velocity seed. The optimizer still receives the
// satellite observations, never this solution as an additional position fix.
std::optional<Solution> InitializeRaw(
    const std::vector<GnssSignal>& observations);
}  // namespace keyframe::gnss
