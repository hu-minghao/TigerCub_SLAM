#pragma once

#include <cmath>
#include <optional>

#include "tiger_vslam/euroc.h"

namespace keyframe::inertial {

struct GroundDisplacement {
  Eigen::Vector2d metres;
  double sigma;
};

// Cumulative optical displacement in the first IMU frame of a contiguous
// run of observations. Differencing two snapshots does not require saving
// images, or even knowing which frames the history solver will retain.
struct GroundPath {
  int64_t begin = 0, end = 0;
  Matrix3 rotation = Matrix3::Identity();
  Vector3 position = Vector3::Zero();
  Vector3 per_metre = Vector3::Zero();
  Eigen::Vector2d derivative = Eigen::Vector2d::Zero();
  double height = 0.;
  double variance = 0., distance = 0.;

  void Add(int64_t start, int64_t finish, const Matrix3& delta,
           const Vector3& velocity_at_start, double sigma,
           const Vector3& flow = Vector3::Zero(), double camera_height = 0.) {
    if (end != start || begin == end) {
      *this = GroundPath{};
      begin = start;
    }
    const double dt = (finish - start) * 1.e-9;
    // Keep the dependence on the optical height affine. The known
    // extrinsic translation and the distance due to rotation stay metric.
    height = camera_height;
    derivative = (delta.transpose() * flow).head<2>();
    position += rotation * (velocity_at_start - height * flow) * dt;
    per_metre += rotation * flow * dt;
    distance += velocity_at_start.head<2>().norm() * dt;
    variance += sigma * sigma * dt * dt;
    rotation *= delta;
    end = finish;
  }

  std::optional<GroundDisplacement> Since(const GroundPath& previous, double h = 0.) const {
    if (previous.begin != begin || previous.end >= end ||
        end - previous.end > 1000000000 || variance <= previous.variance)
      return {};
    // Optical flow scatter varies per exposure. Height and plane errors
    // are shared over the interval, so they must not average to zero.
    const Vector3 local = previous.rotation.transpose() *
        (position - previous.position + (h > 0. ? h : height) * (per_metre - previous.per_metre));
    const double sigma = std::hypot(std::sqrt(variance - previous.variance),
                                    .025 * (distance - previous.distance));
    return GroundDisplacement{local.head<2>(), sigma};
  }
};
}  // namespace keyframe::inertial
