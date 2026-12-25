#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Vector3Stamped.h>
#include <nav_msgs/Odometry.h>
#include <ros/ros.h>
#include <sensor_msgs/NavSatFix.h>

#include <cmath>
#include <stdexcept>

#include "ros_pose.h"
#include "tiger_vslam/gnss.h"

namespace keyframe {
namespace {
using sensor_msgs::NavSatFix;

GnssSettings Settings(ros::NodeHandle& node) {
  GnssSettings s;
  s.mode = GnssMode::kFix;
  std::vector<double> arm;
  if (!node.getParam("body_to_antenna_m", arm) || arm.size() != 3)
    throw std::invalid_argument(
        "Set ~body_to_antenna_m to [x,y,z] in the IMU frame");
  s.body_to_antenna_m = {arm[0], arm[1], arm[2]};
  node.getParam("estimate_lever_arm", s.estimate_lever_arm);
  node.getParam("lever_arm_prior_sigma_m", s.lever_arm_prior_sigma_m);
  const double offset = node.param("time_offset_s", 0.);
  if (!(std::abs(offset) <= 60.))
    throw std::invalid_argument("GNSS and VIO must share a common time base");
  s.time_offset_ns = std::llround(offset * 1.e9);
  node.getParam("gravity_down", s.gravity_down);
  node.getParam("min_baseline_m", s.min_baseline_m);
  node.getParam("max_horizontal_sigma_m", s.max_horizontal_sigma_m);
  node.getParam("max_bracket_s", s.max_bracket_s);
  node.getParam("window_size", s.window_size);
  node.getParam("coast_after_s", s.coast_after_s);
  return s;
}

class LiveGnss {
 public:
  explicit LiveGnss(ros::NodeHandle& node)
      : navigator_(Settings(node), [this](const GnssEvent& e) {
          if (e.status == "aligned") ROS_INFO("GNSS alignment ready");
          if (e.status == "aligned" || e.status == "fused") {
            geometry_msgs::Vector3Stamped arm;
            arm.header.frame_id = body_;
            arm.header.stamp.fromNSec(static_cast<uint64_t>(e.timestamp_ns));
            arm.vector.x = e.calibration.body_to_antenna_m.x();
            arm.vector.y = e.calibration.body_to_antenna_m.y();
            arm.vector.z = e.calibration.body_to_antenna_m.z();
            arm_.publish(arm);
          }
          if (e.status == "innovation" || e.status == "quality")
            ROS_WARN_STREAM_THROTTLE(2.,
                                     "Rejected GNSS fix (" << e.status << ")");
        }) {
    enu_ = node.param<std::string>("enu_frame", "enu");
    fallback_ = node.param("unknown_horizontal_sigma_m", 0.);
    if (enu_.empty() || !std::isfinite(fallback_) || fallback_ < 0.)
      throw std::invalid_argument("Invalid ENU frame or fallback uncertainty");
    pose_ = node.advertise<geometry_msgs::PoseStamped>("pose", 10);
    position_ = node.advertise<NavSatFix>("body_position", 10);
    transform_ =
        node.advertise<geometry_msgs::TransformStamped>("enu_from_odom", 10);
    origin_ = node.advertise<NavSatFix>("origin", 1, true);
    arm_ = node.advertise<geometry_msgs::Vector3Stamped>("lever_arm", 1, true);
    fixes_ = node.subscribe("fix", 128, &LiveGnss::Fix, this);
    odometry_ = node.subscribe("odometry", 256, &LiveGnss::Odometry, this);
  }

 private:
  void Fix(const NavSatFix::ConstPtr& msg) {
    GnssFix fix;
    fix.geodetic = {msg->latitude, msg->longitude, msg->altitude};
    fix.status = msg->status.status;
    if (msg->position_covariance_type == NavSatFix::COVARIANCE_TYPE_UNKNOWN) {
      if (fallback_ <= 0.) {
        ROS_WARN_THROTTLE(
            5., "No ENU covariance. Set ~unknown_horizontal_sigma_m if known");
        return;
      }
      fix.sigma_enu_m = {fallback_, fallback_, 2. * fallback_};
    } else {
      for (int j = 0; j < 3; ++j)
        fix.sigma_enu_m[j] = std::sqrt(msg->position_covariance[4 * j]);
    }
    GnssEpoch epoch;
    epoch.timestamp_ns = static_cast<int64_t>(msg->header.stamp.toNSec());
    epoch.fix = fix;
    if (!navigator_.Push(std::move(epoch)))
      ROS_WARN_THROTTLE(2.,
                        "Dropped duplicate or stale GNSS fix, or queue full");
  }

  void Odometry(const nav_msgs::Odometry::ConstPtr& msg) {
    const auto& stamp = msg->header.stamp;
    const auto& parent = msg->header.frame_id;
    const auto& body = msg->child_frame_id;
    const auto& pose = msg->pose.pose;
    const auto& q = pose.orientation;
    const auto& p = pose.position;
    const Eigen::Quaterniond rotation(q.w, q.x, q.y, q.z);
    const Vector3 xyz(p.x, p.y, p.z);
    if (parent.empty() || body.empty() || parent == enu_ || parent == body ||
        body == enu_ ||
        (!parent_.empty() &&
         (parent_ != parent || body_ != body || stamp <= last_)) ||
        !xyz.allFinite() || !(std::abs(rotation.norm() - 1.) < 1.e-3)) {
      ROS_WARN_THROTTLE(
          2., "Invalid pose, changing frame or non-increasing odometry time");
      return;
    }
    parent_ = parent;
    body_ = body;
    last_ = stamp;
    const bool was_aligned = navigator_.Aligned();
    const auto g =
        navigator_.Advance(static_cast<int64_t>(stamp.toNSec()),
                           {rotation.normalized().toRotationMatrix(), xyz});
    if (!g) return;
    // A separate transform topic avoids adding a second TF parent to odom.
    transform_.publish(ToRosTransform(stamp, enu_, parent, g->enu_from_odom));
    geometry_msgs::PoseStamped global;
    global.header.frame_id = enu_;
    global.header.stamp = stamp;
    global.pose = ToRosPose(g->enu_from_body);
    pose_.publish(global);
    NavSatFix llh;
    llh.header.stamp = stamp;
    llh.header.frame_id = body;
    llh.latitude = g->body_geodetic.x();
    llh.longitude = g->body_geodetic.y();
    llh.altitude = g->body_geodetic.z();
    llh.status.status = g->coasting ? sensor_msgs::NavSatStatus::STATUS_NO_FIX
                                    : sensor_msgs::NavSatStatus::STATUS_FIX;
    // Fused output uncertainty differs from that of a single antenna fix.
    llh.position_covariance_type = NavSatFix::COVARIANCE_TYPE_UNKNOWN;
    position_.publish(llh);
    if (!was_aligned) {
      llh.header.frame_id = enu_;
      llh.latitude = g->origin_geodetic.x();
      llh.longitude = g->origin_geodetic.y();
      llh.altitude = g->origin_geodetic.z();
      origin_.publish(llh);
    }
  }

  GnssNavigator navigator_;
  ros::Subscriber fixes_, odometry_;
  ros::Publisher pose_, position_, transform_, origin_, arm_;
  std::string enu_, parent_, body_;
  double fallback_;
  ros::Time last_;
};
}  // namespace
}  // namespace keyframe

int main(int argc, char** argv) {
  ros::init(argc, argv, "tiger_gnss");
  try {
    ros::NodeHandle node("~");
    keyframe::LiveGnss receiver(node);
    ros::spin();
    return 0;
  } catch (const std::exception& e) {
    ROS_FATAL_STREAM(e.what());
    return 1;
  }
}
