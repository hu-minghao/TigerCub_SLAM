#include "tiger_vslam/trajectory_output.h"

#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace keyframe {
namespace {
void WriteHeader(std::ostream& csv) {
  csv << "timestamp_ns,tx,ty,tz,qx,qy,qz,qw,valid,keyframe,status,"
         "observations\n"
      << std::setprecision(16);
}
void CheckStreams(const std::ofstream& csv, const std::ofstream& tum) {
  if (!csv || !tum)
    throw std::runtime_error("Cannot finish trajectory outputs");
}
}  // namespace

TrajectoryPoseRow CaptureTrajectoryPoseRow(const StereoFrame& frame) {
  TrajectoryPoseRow row;
  row.timestamp = frame.timestamp;
  row.pose = frame.pose;
  row.keyframe = frame.keyframe;
  row.status = frame.status;
  row.observations = frame.observations.size();
  return row;
}

std::vector<TrajectoryPoseRow> CaptureTrajectoryPoseRows(
    const std::vector<StereoFrame>& frames) {
  std::vector<TrajectoryPoseRow> rows;
  rows.reserve(frames.size());
  for (const auto& frame : frames)
    rows.push_back(CaptureTrajectoryPoseRow(frame));
  return rows;
}

void WriteTrajectoryRow(std::ostream& csv, std::ostream& tum,
                        const StereoFrame& frame,
                        const Matrix3& rectification) {
  if (frame.status == "placeholder") return;
  const Vector3 position = frame.pose.Center();
  const Eigen::Quaterniond quaternion(frame.pose.rotation.transpose() *
                                      rectification);
  csv << frame.timestamp << ',' << position.x() << ',' << position.y() << ','
      << position.z() << ',' << quaternion.x() << ',' << quaternion.y() << ','
      << quaternion.z() << ',' << quaternion.w() << ",1," << frame.keyframe
      << ',' << frame.status << ',' << frame.observations.size() << '\n';
  tum << frame.timestamp / 1000000000 << '.' << std::setw(9)
      << std::setfill('0') << frame.timestamp % 1000000000 << std::setfill(' ')
      << ' ' << position.x() << ' ' << position.y() << ' ' << position.z()
      << ' ' << quaternion.x() << ' ' << quaternion.y() << ' ' << quaternion.z()
      << ' ' << quaternion.w() << '\n';
}

void WriteTrajectoryRow(std::ostream& csv, std::ostream& tum,
                        const TrajectoryPoseRow& row,
                        const Matrix3& rectification) {
  if (row.status == "placeholder") return;
  const Vector3 position = row.pose.Center();
  const Eigen::Quaterniond quaternion(row.pose.rotation.transpose() *
                                      rectification);
  csv << row.timestamp << ',' << position.x() << ',' << position.y() << ','
      << position.z() << ',' << quaternion.x() << ',' << quaternion.y() << ','
      << quaternion.z() << ',' << quaternion.w() << ',' << row.valid << ','
      << row.keyframe << ',' << row.status << ',' << row.observations << '\n';
  if (!row.valid) return;
  tum << row.timestamp / 1000000000 << '.' << std::setw(9) << std::setfill('0')
      << row.timestamp % 1000000000 << std::setfill(' ') << ' ' << position.x()
      << ' ' << position.y() << ' ' << position.z() << ' ' << quaternion.x()
      << ' ' << quaternion.y() << ' ' << quaternion.z() << ' ' << quaternion.w()
      << '\n';
}

void WriteTrajectoryFiles(const std::filesystem::path& output,
                          const std::string& csv_name,
                          const std::string& tum_name,
                          const std::vector<StereoFrame>& frames,
                          const Matrix3& rectification) {
  std::filesystem::create_directories(output);
  std::ofstream csv(output / csv_name), tum(output / tum_name);
  if (!csv || !tum) throw std::runtime_error("Cannot write trajectory outputs");
  WriteHeader(csv);
  tum << std::setprecision(16);
  for (const auto& frame : frames)
    WriteTrajectoryRow(csv, tum, frame, rectification);
  csv.flush();
  tum.flush();
  CheckStreams(csv, tum);
}

void WriteTumFile(const std::filesystem::path& path,
                  const std::vector<TrajectoryPoseRow>& rows,
                  const Matrix3& rectification) {
  std::ofstream tum(path);
  if (!tum) throw std::runtime_error("Cannot write TUM trajectory");
  tum << std::setprecision(16);
  for (const auto& row : rows) {
    if (!row.valid) continue;
    const Vector3 position = row.pose.Center();
    const Eigen::Quaterniond quaternion(row.pose.rotation.transpose() *
                                        rectification);
    tum << row.timestamp / 1000000000 << '.' << std::setw(9)
        << std::setfill('0') << row.timestamp % 1000000000 << std::setfill(' ')
        << ' ' << position.x() << ' ' << position.y() << ' ' << position.z()
        << ' ' << quaternion.x() << ' ' << quaternion.y() << ' '
        << quaternion.z() << ' ' << quaternion.w() << '\n';
  }
  tum.flush();
  if (!tum) throw std::runtime_error("Cannot finish TUM trajectory");
}

void WriteTrajectoryFiles(const std::filesystem::path& output,
                          const std::string& csv_name,
                          const std::string& tum_name,
                          const std::vector<TrajectoryPoseRow>& rows,
                          const Matrix3& rectification) {
  std::filesystem::create_directories(output);
  std::ofstream csv(output / csv_name), tum(output / tum_name);
  if (!csv || !tum) throw std::runtime_error("Cannot write trajectory outputs");
  WriteHeader(csv);
  tum << std::setprecision(16);
  for (const auto& row : rows) WriteTrajectoryRow(csv, tum, row, rectification);
  csv.flush();
  tum.flush();
  CheckStreams(csv, tum);
}
}  // namespace keyframe
