#include "tiger_vslam/online_odometry.h"

#include <iomanip>
#include <stdexcept>

#include "tiger_vslam/local_mapping_types.h"
#include "tiger_vslam/trajectory_output.h"

namespace keyframe {
namespace {
void WriteTransform(std::ostream& output, const CameraPose& transform) {
  const Eigen::Quaterniond q(transform.rotation);
  output << ',' << transform.translation.x() << ',' << transform.translation.y()
         << ',' << transform.translation.z() << ',' << q.x() << ',' << q.y()
         << ',' << q.z() << ',' << q.w();
}
}  // namespace

OnlinePoseSample MakeOnlinePoseSample(const StereoFrame& frame,
                                      const CameraPose& camera_from_odom,
                                      const Eigen::Matrix4d& body_from_camera,
                                      const LocalMapToken& token,
                                      uint64_t global_epoch) {
  const CameraPose body_from_working{body_from_camera.topLeftCorner<3, 3>(),
                                     body_from_camera.topRightCorner<3, 1>()};
  const CameraPose camera_from_body = Inverse(body_from_working);
  OnlinePoseSample sample;
  sample.frame = frame.id;
  sample.timestamp_ns = frame.timestamp;
  sample.frontend_seq = static_cast<uint64_t>(frame.id) + 1;
  sample.session = token.session;
  sample.map_revision = token.revision;
  sample.geometry_generation = token.geometry_generation;
  sample.global_epoch = global_epoch;
  sample.map_from_body = Compose(Inverse(frame.pose), camera_from_body);
  sample.odom_from_body = Compose(Inverse(camera_from_odom), camera_from_body);
  sample.map_from_odom =
      Compose(sample.map_from_body, Inverse(sample.odom_from_body));
  return sample;
}

CameraPose OnlineOdometryBridge::Pose(const CameraPose& global_pose) const {
  return Compose(global_pose, global_from_odometry_);
}

void OnlineOdometryBridge::Rebase(const CameraPose& reference_before,
                                  const CameraPose& reference_after) {
  global_from_odometry_ =
      Compose(Inverse(reference_after),
              Compose(reference_before, global_from_odometry_));
}

CameraPose OnlineOdometryBridge::Publish(const std::vector<StereoFrame>& frames,
                                         int frame,
                                         uint64_t geometry_generation) {
  const auto& current = frames.at(frame);
  if (published_ && published_->geometry_generation != geometry_generation) {
    const auto& reference = frames.at(published_->frame).pose;
    global_from_odometry_ =
        Compose(Inverse(reference), published_->camera_from_odom);
  }
  const CameraPose camera_from_odom = Pose(current.pose);
  published_ = PublishedReference{frame, geometry_generation, camera_from_odom};
  return camera_from_odom;
}

std::optional<size_t> PreviousPublishedFrameIndex(int current_frame_id) {
  if (current_frame_id <= 0) return std::nullopt;
  return static_cast<size_t>(current_frame_id - 1);
}

bool ApplyOnlineCorrectionAtBoundary(
    OnlineOdometryBridge& bridge, const std::vector<StereoFrame>& frames,
    std::optional<size_t> published_frame_index, uint64_t& global_epoch,
    const std::function<std::optional<uint64_t>()>& apply_correction) {
  if (published_frame_index && *published_frame_index >= frames.size())
    throw std::out_of_range("Online correction reference frame is unavailable");
  const std::optional<CameraPose> reference_before =
      published_frame_index
          ? std::optional<CameraPose>(frames[*published_frame_index].pose)
          : std::nullopt;
  const std::optional<uint64_t> accepted_epoch = apply_correction();
  if (!accepted_epoch) return false;
  if (published_frame_index)
    bridge.Rebase(*reference_before, frames[*published_frame_index].pose);
  global_epoch = *accepted_epoch;
  return true;
}

OnlineOdometryLog::OnlineOdometryLog(const std::filesystem::path& output,
                                     const Matrix3& rectification, bool delayed_start)
    : rectification_(rectification), delayed_start_(delayed_start) {
  std::filesystem::create_directories(output);
  csv_.open(output / "online_odometry.csv");
  tum_.open(output / "online_odometry.tum");
  state_.open(output / "online_odometry_state.csv");
  poses_.open(output / "online_poses.csv");
  if (!csv_ || !tum_ || !state_ || !poses_)
    throw std::runtime_error("Cannot write online odometry outputs");
  csv_ << "timestamp_ns,tx,ty,tz,qx,qy,qz,qw,valid,keyframe,status,"
          "observations\n"
       << std::setprecision(16);
  tum_ << std::setprecision(16);
  state_ << "frame,timestamp_ns,frontend_seq,global_epoch\n";
  poses_ << "frame,timestamp_ns,frontend_seq,session_id,map_revision,"
            "geometry_generation,global_epoch";
  for (const auto* prefix :
       {"map_from_body", "odom_from_body", "map_from_odom"})
    for (const auto* coordinate : {"tx", "ty", "tz", "qx", "qy", "qz", "qw"})
      poses_ << ',' << prefix << '_' << coordinate;
  poses_ << '\n' << std::setprecision(16);
  CheckStreams();
}

void OnlineOdometryLog::Append(const StereoFrame& first_output,
                               const CameraPose& odometry_pose,
                               const OnlinePoseSample& sample) {
  Append(first_output.id, CaptureTrajectoryPoseRow(first_output), odometry_pose,
         sample);
}

void OnlineOdometryLog::Append(int frame_id, TrajectoryPoseRow row,
                               const CameraPose& odometry_pose,
                               const OnlinePoseSample& sample) {
  if (finished_) throw std::runtime_error("Online odometry log is finished");
  if (sample.frame != frame_id || sample.timestamp_ns != row.timestamp)
    throw std::runtime_error(
        "Online pose sample does not match trajectory row");
  const bool first_metric = delayed_start_ && previous_frame_ == -1;
  if (frame_id < 0 || row.timestamp <= previous_timestamp_ ||
      (!first_metric && frame_id != previous_frame_ + 1) ||
      sample.frontend_seq != (first_metric ? uint64_t(frame_id) : previous_sequence_) + 1)
    throw std::runtime_error("Online odometry rows must be strictly ordered");
  row.pose = odometry_pose;
  WriteTrajectoryRow(csv_, tum_, row, rectification_);
  state_ << frame_id << ',' << row.timestamp << ',' << sample.frontend_seq
         << ',' << sample.global_epoch << '\n';
  poses_ << sample.frame << ',' << sample.timestamp_ns << ','
         << sample.frontend_seq << ',' << sample.session << ','
         << sample.map_revision << ',' << sample.geometry_generation << ','
         << sample.global_epoch;
  WriteTransform(poses_, sample.map_from_body);
  WriteTransform(poses_, sample.odom_from_body);
  WriteTransform(poses_, sample.map_from_odom);
  poses_ << '\n';
  csv_.flush();
  tum_.flush();
  state_.flush();
  poses_.flush();
  CheckStreams();
  previous_frame_ = frame_id;
  previous_timestamp_ = row.timestamp;
  previous_sequence_ = sample.frontend_seq;
}

void OnlineOdometryLog::Finish() {
  if (finished_) return;
  csv_.flush();
  tum_.flush();
  state_.flush();
  poses_.flush();
  CheckStreams();
  csv_.close();
  tum_.close();
  state_.close();
  poses_.close();
  CheckStreams();
  finished_ = true;
}

void OnlineOdometryLog::CheckStreams() const {
  if (!csv_ || !tum_ || !state_ || !poses_)
    throw std::runtime_error("Cannot finish online odometry outputs");
}
}  // namespace keyframe
