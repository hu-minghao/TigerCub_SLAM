#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/TransformStamped.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <ros/package.h>
#include <ros/ros.h>
#include <rosgraph_msgs/Clock.h>
#include <sensor_msgs/point_cloud2_iterator.h>
#include <tf2_ros/transform_broadcaster.h>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>
#include <stdexcept>
#include <thread>

#include "ros_image_visuals.h"
#include "ros_pose.h"
#include "rosbag_stereo_input.h"
#include "tiger_vslam/camera_frustum.h"
#include "tiger_vslam/run_logging.h"
#include "tiger_vslam/runtime_cancellation.h"
#include "tiger_vslam/stereo_input.h"
#include "tiger_vslam/stereo_model_context.h"

namespace keyframe {
namespace {
ros::Time Stamp(int64_t nanoseconds) {
  return ros::Time().fromNSec(static_cast<uint64_t>(nanoseconds));
}

class RosVisualizer {
 public:
  RosVisualizer(ros::NodeHandle& node, const StereoSequence& sequence,
                bool publish_clock)
      : map_pose_(
            node.advertise<geometry_msgs::PoseStamped>("map_pose", 5, true)),
        odometry_(node.advertise<nav_msgs::Odometry>("odometry", 5)),
        path_(node.advertise<nav_msgs::Path>("path", 1, true)),
        cloud_(node.advertise<sensor_msgs::PointCloud2>("landmarks", 1, true)),
        loop_edges_(
            node.advertise<visualization_msgs::Marker>("loop_edges", 1, true)),
        camera_frustum_(node.advertise<visualization_msgs::MarkerArray>(
            "camera_frustum", 1, true)) {
    if (publish_clock)
      clock_ = node.advertise<rosgraph_msgs::Clock>("/clock", 1, true);
    const auto& body_from_camera = sequence.model()->bodyFromLeft();
    camera_from_body_ = Inverse({body_from_camera.topLeftCorner<3, 3>(),
                                 body_from_camera.topRightCorner<3, 1>()});
    const auto& physical = sequence.physicalModel()->bodyFromLeft();
    body_from_physical_camera_ = {physical.topLeftCorner<3, 3>(),
                                  physical.topRightCorner<3, 1>()};
  }

  void PublishClock(int64_t timestamp) {
    if (!clock_) return;
    rosgraph_msgs::Clock message;
    message.clock = Stamp(timestamp);
    clock_.publish(message);
  }

  void PublishPose(const OnlinePoseSample& pose) {
    geometry_msgs::PoseStamped map;
    map.header.stamp = Stamp(pose.timestamp_ns);
    map.header.frame_id = "map";
    map.pose = ToRosPose(pose.map_from_body);
    map_pose_.publish(map);
    PublishCameraFrustum(map.header.stamp, pose.map_from_body);
    nav_msgs::Odometry odometry;
    odometry.header = map.header;
    odometry.header.frame_id = "odom";
    odometry.child_frame_id = "base_link";
    odometry.pose.pose = ToRosPose(pose.odom_from_body);
    odometry_.publish(odometry);
    transforms_.sendTransform(
        {ToRosTransform(map.header.stamp, "map", "odom", pose.map_from_odom),
         ToRosTransform(map.header.stamp, "odom", "base_link",
                        pose.odom_from_body)});
  }

  void RecordLoop(const LoopEvent& event) {
    if (event.accepted && event.reference >= 0 && event.current >= 0 &&
        event.reference != event.current)
      accepted_loops_.insert(std::minmax(event.reference, event.current));
  }

  void PublishMap(const std::vector<StereoFrame>& frames,
                  const std::vector<Landmark>& points) {
    if (frames.empty()) return;
    nav_msgs::Path path;
    path.header.frame_id = "map";
    path.header.stamp = Stamp(frames.back().timestamp);
    path.poses.reserve(frames.size());
    for (const auto& frame : frames) {
      geometry_msgs::PoseStamped pose;
      pose.header.frame_id = path.header.frame_id;
      pose.header.stamp = Stamp(frame.timestamp);
      pose.pose = ToRosPose(Compose(Inverse(frame.pose), camera_from_body_));
      path.poses.push_back(pose);
    }
    path_.publish(path);
    visualization_msgs::Marker loops;
    loops.header = path.header;
    loops.ns = "accepted_loops";
    loops.type = visualization_msgs::Marker::LINE_LIST;
    loops.action = visualization_msgs::Marker::ADD;
    loops.pose.orientation.w = 1;
    loops.scale.x = .025;
    loops.color.r = .94;
    loops.color.g = .50;
    loops.color.b = .82;
    loops.color.a = .9;
    for (const auto& edge : accepted_loops_) {
      if (static_cast<size_t>(edge.second) >= path.poses.size()) continue;
      loops.points.push_back(path.poses[edge.first].pose.position);
      loops.points.push_back(path.poses[edge.second].pose.position);
    }
    loop_edges_.publish(loops);

    std::vector<Vector3> sample;
    const size_t stride = std::max<size_t>(1, (points.size() + 9999) / 10000);
    for (size_t i = 0; i < points.size(); i += stride)
      if (points[i].position.allFinite()) sample.push_back(points[i].position);
    sensor_msgs::PointCloud2 cloud;
    cloud.header = path.header;
    cloud.is_dense = true;
    sensor_msgs::PointCloud2Modifier modifier(cloud);
    modifier.setPointCloud2FieldsByString(1, "xyz");
    modifier.resize(sample.size());
    if (!sample.empty()) {
      sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"),
          z(cloud, "z");
      for (const auto& point : sample) {
        *x = point.x();
        *y = point.y();
        *z = point.z();
        ++x;
        ++y;
        ++z;
      }
    }
    cloud_.publish(cloud);
    PublishCameraFrustum(path.header.stamp, Compose(Inverse(frames.back().pose),
                                                    camera_from_body_));
  }

 private:
  void PublishCameraFrustum(const ros::Time& stamp,
                            const CameraPose& map_from_body) {
    visualization_msgs::Marker shell;
    shell.header.stamp = stamp;
    shell.header.frame_id = "map";
    shell.ns = "camera_frustum";
    shell.type = visualization_msgs::Marker::LINE_LIST;
    shell.action = visualization_msgs::Marker::ADD;
    shell.pose = ToRosPose(Compose(map_from_body, body_from_physical_camera_));
    shell.scale.x = .012;
    shell.color.r = 1;
    shell.color.g = .702;
    shell.color.b = .376;
    shell.color.a = 1;

    const auto point = [](const std::array<double, 3>& coordinates) {
      constexpr double kSize = .12;
      geometry_msgs::Point p;
      p.x = kSize * coordinates[0];
      p.y = kSize * coordinates[1];
      p.z = kSize * coordinates[2];
      return p;
    };
    for (size_t i = 0; i < kCameraFrustumFront.size(); ++i) {
      shell.points.emplace_back();
      shell.points.push_back(point(kCameraFrustumFront[i]));
      shell.points.push_back(point(kCameraFrustumFront[i]));
      shell.points.push_back(
          point(kCameraFrustumFront[(i + 1) % kCameraFrustumFront.size()]));
    }
    visualization_msgs::Marker square;
    square.header = shell.header;
    square.pose = shell.pose;
    square.ns = shell.ns;
    square.id = 1;
    square.type = visualization_msgs::Marker::TRIANGLE_LIST;
    square.action = visualization_msgs::Marker::ADD;
    square.scale.x = square.scale.y = square.scale.z = 1;
    square.color.r = 1;
    square.color.g = .941;
    square.color.b = .706;
    square.color.a = 1;
    for (size_t index : {0, 1, 2, 0, 2, 3})
      square.points.push_back(point(kCameraFrustumTopLeft[index]));
    visualization_msgs::MarkerArray result;
    result.markers = {std::move(shell), std::move(square)};
    camera_frustum_.publish(result);
  }

  ros::Publisher map_pose_, odometry_, path_, cloud_, loop_edges_,
      camera_frustum_, clock_;
  std::set<std::pair<int, int>> accepted_loops_;
  tf2_ros::TransformBroadcaster transforms_;
  CameraPose camera_from_body_, body_from_physical_camera_;
};

int RunBag(ros::NodeHandle& node) {
  std::string bag, calibration, left_topic, right_topic, output, vocabulary,
      verbosity;
  node.param<std::string>("bag", bag, "");
  node.param<std::string>("calibration", calibration, "");
  node.param<std::string>("left_topic", left_topic, "/cam0/image_raw");
  node.param<std::string>("right_topic", right_topic, "/cam1/image_raw");
  node.param<std::string>("output", output, "/tmp/tiger_vslam_bag");
  node.param<std::string>("loop_vocabulary", vocabulary, "");
  node.param<std::string>("log_level", verbosity, "info");
  double playback_rate, sync_tolerance_ms, image_rate;
  bool keep_alive, publish_clock, publish_images;
  int map_stride, pose_every;
  node.param("playback_rate", playback_rate, 1.0);
  node.param("sync_tolerance_ms", sync_tolerance_ms, 0.0);
  node.param("keep_alive", keep_alive, false);
  node.param("publish_clock", publish_clock, true);
  node.param("map_stride", map_stride, 10);
  node.param("pose_every", pose_every, kDefaultPoseInterval);
  if (pose_every < 0)
    throw std::invalid_argument("pose_every must be a non-negative integer");
  node.param("publish_images", publish_images, true);
  node.param("image_rate", image_rate, 10.0);
  StereoConfig config;
  config.loop_vocabulary = vocabulary;
  if (config.loop_vocabulary.empty()) {
    const auto share = ros::package::getPath("tiger_vslam");
    if (!share.empty()) {
      for (const char* name :
           {"data/vocabulary/orb_vocab.fbow", "vocabulary/orb_vocab.fbow"}) {
        const auto candidate = std::filesystem::path(share) / name;
        if (std::filesystem::is_regular_file(candidate)) {
          config.loop_vocabulary = candidate;
          break;
        }
      }
    }
  }
  node.param("max_frames", config.max_frames, 0);
  node.param("stereo_cycle", config.stereo_temporal_cycle, true);
  node.param("profile_frontend", config.profile_frontend, false);
  config.record_online_odometry = true;
  if (bag.empty() || calibration.empty() || !std::isfinite(playback_rate) ||
      playback_rate < 0 || !std::isfinite(sync_tolerance_ms) ||
      sync_tolerance_ms < 0 || sync_tolerance_ms > 1000 || map_stride < 1 ||
      config.max_frames < 0 ||
      (publish_images &&
       (!std::isfinite(image_rate) || image_rate <= 0 || image_rate > 60)))
    throw std::invalid_argument(
        "Invalid stereo bag, playback, synchronization or image rate "
        "parameters");
  const auto sequence = OpenStereoBag(bag, left_topic, right_topic,
                                      std::llround(sync_tolerance_ms * 1e6),
                                      LoadStereoCalibration(calibration));
  const auto level = ParseLogLevel(verbosity);
  RosVisualizer visualizer(node, sequence, publish_clock);
  std::unique_ptr<RosImageVisuals> image_visuals;
  if (publish_images)
    image_visuals =
        std::make_unique<RosImageVisuals>(node, sequence, image_rate);
  PipelineHooks hooks;
  if (image_visuals) {
    hooks.frame_images = [&](const StereoImages& images,
                             const StereoFrame& frame,
                             const FrameDiagnostics& diagnostics) {
      image_visuals->OnFrame(images, frame, diagnostics);
    };
  }
  hooks.loop = [&](const LoopEvent& event) {
    visualizer.RecordLoop(event);
    if (image_visuals) image_visuals->OnLoop(event);
  };
  const auto cancel_checkpoint = [] {
    if (!ros::ok()) throw Cancelled{};
  };
  hooks.cancel_checkpoint = cancel_checkpoint;
  using Clock = std::chrono::steady_clock;
  auto frame_wall_start = Clock::now();
  int frame = 0;
  hooks.started = [&](const StereoSequence&, int) {
    frame_wall_start = Clock::now();
  };
  hooks.before_frame = [&] {
    const auto timestamp = sequence.timestamps().at(frame++);
    if (playback_rate > 0) {
      const std::chrono::duration<double> delay(
          (timestamp - sequence.timestamps().front()) * 1e-9 / playback_rate);
      const auto deadline = frame_wall_start + delay;
      while (ros::ok() && Clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    cancel_checkpoint();
    visualizer.PublishClock(timestamp);
  };
  hooks.frame_summary = [&](const StereoFrame&,
                            const FrameDiagnostics& diagnostics) {
    if (diagnostics.online_pose)
      visualizer.PublishPose(*diagnostics.online_pose);
  };
  hooks.frame_snapshot_requested = [map_stride](int id) {
    return id % map_stride == 0;
  };
  hooks.frame = [&](const StereoImages&, const auto& frames, const auto& points,
                    const auto&, const FrameDiagnostics&) {
    visualizer.PublishMap(frames, points);
  };
  hooks.finished = [&](const auto& frames, const auto& points, const auto&) {
    visualizer.PublishMap(frames, points);
  };
  RunLoggedStereo(&sequence, {}, output, config, level, pose_every,
                  std::move(hooks));
  if (keep_alive && ros::ok()) ros::spin();
  return 0;
}
}  // namespace
}  // namespace keyframe

int main(int argc, char** argv) {
  ros::init(argc, argv, "tiger_vslam");
  ros::NodeHandle node("~");
  try {
    return keyframe::RunBag(node);
  } catch (const keyframe::Cancelled&) {
    return 0;
  } catch (const std::exception& error) {
    ROS_FATAL_STREAM(error.what());
    return 1;
  }
}
