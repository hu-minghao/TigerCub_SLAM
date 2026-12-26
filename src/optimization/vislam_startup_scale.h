#pragma once

#include <optional>
#include <vector>

#include "tiger_vslam/inertial_batch.h"

namespace keyframe::inertial {

struct StartupInterval {
  double dt;
  Vector3 camera_velocity;  // difference of camera centres divided by dt
  Vector3 body_velocity;    // from the inertial position equation
  Vector3 delta_velocity;   // world-frame IMU velocity change, including gravity
};

struct StartupScale {
  size_t pivot;
  double ratio;
  double agreement;
};

// Infer a single severe scale change before the first metric pose. This
// only seeds the terminal fit. It does not produce an extra residual.
std::optional<StartupScale> EstimateStartupScale(
    const std::vector<StartupInterval>& intervals, size_t last_unscaled,
    const Vector3& gravity);

void RescaleStartup(const StartupScale& fit, double scale,
                    const std::vector<StartupInterval>& intervals,
                    std::vector<StereoFrame>& views, std::vector<Landmark>& points,
                    std::vector<State>& states);
}  // namespace keyframe::inertial
