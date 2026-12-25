#pragma once

#include <geometry_msgs/Pose.h>
#include <geometry_msgs/TransformStamped.h>

#include "tiger_vslam/euroc.h"

namespace keyframe {
inline geometry_msgs::Pose ToRosPose(const CameraPose& pose) {
  geometry_msgs::Pose result;
  result.position.x = pose.translation.x();
  result.position.y = pose.translation.y();
  result.position.z = pose.translation.z();
  const Eigen::Quaterniond orientation(pose.rotation);
  result.orientation.x = orientation.x();
  result.orientation.y = orientation.y();
  result.orientation.z = orientation.z();
  result.orientation.w = orientation.w();
  return result;
}

inline geometry_msgs::TransformStamped ToRosTransform(const ros::Time& stamp,
                                                      const std::string& parent,
                                                      const std::string& child,
                                                      const CameraPose& pose) {
  const auto converted = ToRosPose(pose);
  geometry_msgs::TransformStamped result;
  result.header.stamp = stamp;
  result.header.frame_id = parent;
  result.child_frame_id = child;
  result.transform.translation.x = converted.position.x;
  result.transform.translation.y = converted.position.y;
  result.transform.translation.z = converted.position.z;
  result.transform.rotation = converted.orientation;
  return result;
}
}  // namespace keyframe
