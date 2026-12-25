#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "tiger_vslam/global_pose.h"

namespace keyframe {

// WGS84 geodetic coordinates are always [latitude_deg, longitude_deg,
// height_m].
Vector3 GnssEcef(const Vector3& geodetic);
Vector3 GnssGeodetic(const Vector3& ecef);
Matrix3 GnssEnuFromEcef(const Vector3& origin_geodetic);

struct GnssSettings {
  GnssMode mode = GnssMode::kOff;
  Vector3 body_to_antenna_m = Vector3::Zero();  // In the IMU frame.
  int64_t time_offset_ns = 0;  // t_image = t_receiver + offset.
  bool gravity_down = true;    // Tiger uses gravity [0, 0, +9.81].
  int window_size = 12;
  double min_baseline_m = 5.;
  double max_horizontal_sigma_m = 10.;
  double max_bracket_s = .25;
  double coast_after_s = 2.;
  // A single phase centre has a position in the IMU frame, no attitude.
  // body_to_antenna_m remains the surveyed prior throughout the session.
  bool estimate_lever_arm = false;
  double lever_arm_prior_sigma_m = .25;
};

struct GnssFix {
  Vector3 geodetic = Vector3::Zero();
  Vector3 sigma_enu_m = Vector3::Zero();
  int status = -1;  // Negative means no valid fix.
};

// One observation per satellite. The ephemeris provider supplies transmit-time
// ECEF position/velocity and clock corrections. Positive Doppler is
// approaching.
struct GnssSignal {
  std::string satellite;  // Gxx, Rxx, Exx, Cxx
  Vector3 position_m = Vector3::Zero(), velocity_mps = Vector3::Zero();
  double clock_s = 0., clock_drift = 0.;
  double pseudorange_m = 0., doppler_hz = 0., carrier_hz = 0.;
  double sigma_range_m = 0., sigma_rate_mps = 0.;
  double code_delay_m = 0.;  // Ionosphere + troposphere + code group delay.
  double cn0_dbhz = 0.;
};
struct GnssEpoch {
  int64_t timestamp_ns = 0;
  std::optional<GnssFix> fix;
  std::vector<GnssSignal> satellites;
};

// Receiver time and observations before gating, interpolation or fusion.
using GnssInputCallback =
    std::function<void(const GnssEpoch&, const GnssSettings&)>;

struct GnssEvent {
  int64_t timestamp_ns = 0;
  std::string status;
  int satellite_count = 0;
  double innovation_m = 0.;
  Eigen::Vector4d clock_m = Eigen::Vector4d::Zero();  // G, R, E, C.
  double drift_mps = 0.;
  GnssCalibration calibration;
  double recovery_sigma_m =
      0.;  // Extra relative odometry noise on a recovered edge.
};

// Screened measurements for the optional joint image/IMU/GNSS solve.
// Clock estimates and the global transform are initialization, not extra
// observations. Times have already been converted to the exposure clock.
// Prior on the first retained receiver state, before its own measurements.
// Columns are ENU IMU position, yaw, raw-only antenna velocity and clocks,
// and the shared 3-D arm if enabled.
struct GnssJointPrior {
  Eigen::MatrixXd information;
  Eigen::VectorXd gradient, anchor;
};

struct GnssJointEpoch {
  GnssEpoch measurement;
  Eigen::Vector4d clock_m = Eigen::Vector4d::Zero();
  double drift_mps = 0.;
  bool clock_reset = false;
  std::optional<GnssJointPrior> incoming;
};

struct GnssJointInput {
  GlobalPose seed;
  GnssSettings settings;
  Matrix3 arm_projector = Matrix3::Zero();
  std::vector<GnssJointEpoch> epochs;
};

struct GnssJointFit {
  std::string status = "no_vi_window";
  double solve_ms = 0.;
  double yaw = 0.;
  Vector3 anchor_ecef_m = Vector3::Zero();
  CameraPose enu_from_body, body_from_camera;
  Vector3 velocity = Vector3::Zero(), gyro_bias = Vector3::Zero(),
          accel_bias = Vector3::Zero(), body_to_antenna_m = Vector3::Zero();
  Eigen::Vector4d clock_m = Eigen::Vector4d::Zero();
  double drift_mps = 0.;
  int64_t camera_imu_offset_ns = 0;
  int epochs = 0, satellites = 0, pixels = 0, points = 0;
  bool yaw_active = false;
  bool incoming_prior = false;
};

// Single-owner streaming backend. Push epochs as they arrive, then advance on
// committed gravity-aligned odometry. Delayed epochs use the retained pose
// history. Neither future fixes nor a global update can modify local odometry.
class GnssNavigator {
 public:
  explicit GnssNavigator(GnssSettings settings,
                         std::function<void(const GnssEvent&)> event = {});
  ~GnssNavigator();
  bool Push(GnssEpoch epoch);
  std::optional<GlobalPose> Advance(int64_t timestamp_ns,
                                    const CameraPose& odom_from_body);
  bool Aligned() const;
  GnssCalibration Calibration() const;
  // A persistent VI window owns its own QR. Only a standalone snapshot
  // refit needs the priors for possible cuts of the receiver graph.
  GnssJointInput JointInput(const GlobalPose& seed,
                            bool include_priors = true) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace keyframe
