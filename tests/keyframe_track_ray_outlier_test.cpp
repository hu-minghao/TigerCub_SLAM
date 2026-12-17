#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/gyro_rotation.h"
#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/track_ray_outlier.h"

using namespace keyframe;
namespace {
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
struct SyntheticFrame {
  StereoFrame frame;
  Observation observation;
};
SyntheticFrame MakeFrame(const StereoModelContext& context, int id,
                         int64_t timestamp, double camera_x, uint64_t track,
                         const Vector3& point, float left_dx, float right_dx) {
  StereoFrame frame;
  frame.id = id;
  frame.timestamp = timestamp;
  frame.pose.rotation = Matrix3::Identity();
  frame.pose.translation = Vector3(-camera_x, 0, 0);
  const Vector3 local = frame.pose.Transform(point);
  Eigen::Vector2d left, right;
  if (!context.rig().ProjectLeft(local, left) ||
      !context.rig().ProjectRight(local, right))
    throw std::runtime_error("synthetic point outside pinhole model");
  Observation observation;
  observation.point = static_cast<int>(track % 10);
  observation.pixel = {static_cast<float>(left.x()) + left_dx,
                       static_cast<float>(left.y())};
  observation.right = static_cast<float>(right.x()) + right_dx;
  observation.right_y = static_cast<float>(right.y());
  auto binding = std::make_shared<ObservationBinding>();
  binding->session = 1;
  binding->frame = id;
  binding->timestamp = timestamp;
  binding->group = track + 1;
  binding->track = track;
  observation.binding = std::move(binding);
  return {frame, observation};
}
std::shared_ptr<const LocalMapSnapshot> SnapshotOf(
    const std::vector<StereoFrame>& history, int revision) {
  LocalMapToken token;
  token.session = 1;
  token.revision = revision;
  token.geometry_generation = 7;
  token.calibration_version = "synthetic-calibration";
  token.noise_version = "synthetic-noise";
  token.reference_frame = history.empty() ? -1 : history.back().id;
  token.reference_timestamp = history.empty() ? 0 : history.back().timestamp;
  std::vector<StereoFrame> frames = history;
  // The pose is all the filter reads from historical frames; clearing the
  // unvalidated synthetic observations keeps snapshot construction light.
  for (auto& frame : frames) frame.observations.clear();
  return LocalMapSnapshot::Create(token, std::move(frames), {},
                                  SnapshotStatistics{});
}
void LeftRayKinkIsRejected() {
  Camera camera{500, 500, 320, 240, 0.1};
  StereoModelContext context(camera, 640, 480);
  TrackRayOutlierFilter filter;
  const int64_t dt = 33000000;
  const Vector3 point(0.3, 0.1, 2.0);
  std::vector<StereoFrame> history;
  for (int i = 0; i < 6; ++i) {
    const int64_t timestamp = dt * (i + 1);
    auto synthetic = MakeFrame(context, i, timestamp, 0.02 * i, 42, point,
                               i == 3 ? 30.f : 0.f, 0.f);
    StereoFrame frame = synthetic.frame;
    frame.observations.push_back(synthetic.observation);
    const auto stats = filter.Filter(frame, *SnapshotOf(history, i), context);
    if (i < 2) {
      Check(stats.observations_checked == 0 && stats.unassessable == 1 &&
                frame.observations.size() == 1,
            "new tracks must be unassessable and kept");
    } else if (i == 3) {
      Check(stats.observations_checked == 0 &&
                stats.observations_rejected == 1 && frame.observations.empty(),
            "a 30 px ray kink must be rejected");
    } else {
      Check(stats.observations_checked == 1 &&
                stats.observations_rejected == 0 &&
                frame.observations.size() == 1,
            "a smooth static track must pass");
    }
    history.push_back(frame);
  }
}
void RightRayKinkClearsOnlyRight() {
  Camera camera{500, 500, 320, 240, 0.1};
  StereoModelContext context(camera, 640, 480);
  TrackRayOutlierFilter filter;
  const int64_t dt = 33000000;
  const Vector3 point(0.3, 0.1, 2.0);
  std::vector<StereoFrame> history;
  for (int i = 0; i < 5; ++i) {
    const int64_t timestamp = dt * (i + 1);
    auto synthetic = MakeFrame(context, i, timestamp, 0.02 * i, 7, point, 0.f,
                               i == 3 ? 30.f : 0.f);
    StereoFrame frame = synthetic.frame;
    frame.observations.push_back(synthetic.observation);
    const auto stats = filter.Filter(frame, *SnapshotOf(history, i), context);
    if (i == 3) {
      Check(stats.right_rays_cleared == 1 && stats.observations_rejected == 0 &&
                frame.observations.size() == 1 &&
                frame.observations.front().right < 0 &&
                frame.observations.front().right_y < 0,
            "a bad right ray must clear only the right measurement");
    } else if (i > 2) {
      Check(stats.right_rays_checked == 1 && stats.right_rays_cleared == 0 &&
                frame.observations.front().right >= 0,
            "a smooth right ray must pass");
    }
    history.push_back(frame);
  }
}
void MassRejectionBypassesFrame() {
  Camera camera{500, 500, 320, 240, 0.1};
  StereoModelContext context(camera, 640, 480);
  TrackRayOutlierFilter filter;
  const int64_t dt = 33000000;
  std::vector<StereoFrame> history;
  for (int i = 0; i < 5; ++i) {
    const int64_t timestamp = dt * (i + 1);
    StereoFrame frame;
    frame.id = i;
    frame.timestamp = timestamp;
    frame.pose.rotation = Matrix3::Identity();
    frame.pose.translation = Vector3(-0.02 * i, 0, 0);
    for (int track = 0; track < 6; ++track) {
      const Vector3 point(0.2 + 0.06 * track, 0.1 - 0.03 * track, 2.0);
      auto synthetic =
          MakeFrame(context, i, timestamp, 0.02 * i,
                    static_cast<uint64_t>(100 + track), point,
                    i == 4 ? 40.f : 0.f, 0.f);
      frame.observations.push_back(synthetic.observation);
    }
    const auto stats = filter.Filter(
        frame, *SnapshotOf(history, i), context);
    if (i == 4) {
      Check(stats.frames_bypassed == 1 && stats.observations_rejected == 0 &&
                frame.observations.size() == 6,
            "mass rejection must be bypassed instead of wiping the frame");
    } else {
      Check(stats.frames_bypassed == 0 && stats.observations_rejected == 0,
            "smooth frames must not be bypassed");
    }
    history.push_back(frame);
  }
}
void SparseRejectionIsBypassed() {
  Camera camera{500, 500, 320, 240, 0.1};
  StereoModelContext context(camera, 640, 480);
  TrackRayOutlierFilter filter;
  const int64_t dt = 33000000;
  std::vector<StereoFrame> history;
  for (int i = 0; i < 6; ++i) {
    const int64_t timestamp = dt * (i + 1);
    StereoFrame frame;
    frame.id = i;
    frame.timestamp = timestamp;
    frame.pose.rotation = Matrix3::Identity();
    frame.pose.translation = Vector3(-0.02 * i, 0, 0);
    // Twenty smooth tracks; on frame 4, four of them (20% > 10%) kink.
    for (int track = 0; track < 20; ++track) {
      const Vector3 point(0.15 + 0.04 * track, -0.1 + 0.01 * (track % 7), 2.0);
      const bool kink = i >= 4 && track < 4;
      auto synthetic = MakeFrame(context, i, timestamp, 0.02 * i,
                                 static_cast<uint64_t>(200 + track), point,
                                 kink ? 40.f : 0.f, 0.f);
      frame.observations.push_back(synthetic.observation);
    }
    const auto stats =
        filter.Filter(frame, *SnapshotOf(history, i), context);
    if (i >= 4) {
      Check(stats.frames_bypassed == 1 && stats.observations_rejected == 0 &&
                frame.observations.size() == 20,
            "a frame with a non-trivial rejected fraction must be bypassed");
    } else {
      Check(stats.frames_bypassed == 0 && stats.observations_rejected == 0,
            "smooth frames must not be bypassed");
    }
    history.push_back(frame);
  }
}
void GyroRotationSynthetic() {
  const auto dir = std::filesystem::temp_directory_path() / "tiger_gyro_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "imu0");
  std::filesystem::create_directories(dir / "cam0");
  {
    std::ofstream sensor(dir / "imu0/sensor.yaml");
    sensor << "T_BS:\n  data: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]\n";
    std::ofstream cam(dir / "cam0/sensor.yaml");
    cam << "time_offset: 0.0\n";
    std::ofstream data(dir / "imu0/data.csv");
    data << "#timestamp [ns],wx,wy,wz\n";
    const double pi = std::acos(-1.0);
    for (int i = 0; i < 600; ++i) {
      const double t = i * 0.005;
      const double wz = 0.5 + 0.6 * std::sin(2 * pi * 0.5 * t);
      data << (1000000000LL + i * 5000000LL) << ",0,0," << wz << "\n";
    }
  }
  const auto gyro = LoadGyroRotation(dir, Eigen::Matrix4d::Identity());
  Check(bool(gyro), "synthetic gyro rotation must load");
  Check(gyro->samples() == 600, "gyro sample count");
  // True quarter turn around z over 0.5 s with average rate ~0.5 rad/s.
  Eigen::Matrix3d r;
  Check(gyro->rotationAt(1000000000LL + 500000000LL, r), "rotation query");
  const double angle = Eigen::AngleAxisd(r).angle();
  Check(angle > 0.1 && angle < 1.0, "integrated rotation angle range");
  Eigen::Vector3d ray;
  Check(gyro->worldRay(1000000000LL + 500000000LL, Eigen::Vector3d::UnitX(),
                       ray) &&
            std::abs(ray.norm() - 1) < 1e-9,
        "world ray is unit");
  // Visual camera-to-world rotations sampled 20 ms after the image timestamp.
  const double truth_offset = -0.02;
  std::vector<std::pair<int64_t, Eigen::Matrix3d>> visual;
  for (int i = 60; i < 600; i += 10) {
    const int64_t t = 1000000000LL + i * 5000000LL;
    Eigen::Matrix3d rv;
    Check(gyro->rotationAt(
              t + static_cast<int64_t>(std::llround(truth_offset * 1e9)), rv),
          "visual reference rotation");
    visual.emplace_back(t, rv);
  }
  const auto estimate = gyro->EstimateTimeOffset(visual);
  Check(estimate.valid && estimate.pairs >= 8,
        "time offset estimation must be assessable");
  Check(std::abs(estimate.offset_s - truth_offset) < 0.003,
        "time offset scan must recover the injected offset");
  Check(estimate.median_deg < 0.5, "time offset residual must be small");
  std::filesystem::remove_all(dir);
}
void DefaultConfigEnablesFilter() {
  const StereoConfig config;
  Check(config.track_ray_check, "track-ray filter must be on by default");
  Check(config.track_ray_use_imu,
        "IMU rotation source must be on by default");
  Check(config.track_ray_threshold_deg == 1.0 &&
            config.track_ray_window_s == 0.25,
        "default threshold and window");
}
}  // namespace
int main() {
  try {
    DefaultConfigEnablesFilter();
    LeftRayKinkIsRejected();
    RightRayKinkClearsOnlyRight();
    MassRejectionBypassesFrame();
    SparseRejectionIsBypassed();
    GyroRotationSynthetic();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
