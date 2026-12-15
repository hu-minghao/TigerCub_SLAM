#include "tiger_vslam/mono_pipeline.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace keyframe {
namespace {

struct MonoTrack {
  uint64_t id = 0;
  cv::Point2f pixel{0, 0};
  int point = -1;
};

struct MonoKeyframe {
  int frame = 0;
  int64_t timestamp = 0;
  CameraPose pose;
  std::vector<MonoTrack> obs;
};

bool Inside(const cv::Point2f& p, const cv::Mat& image, int margin = 8) {
  return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= margin &&
         p.y >= margin && p.x < image.cols - margin && p.y < image.rows - margin;
}

cv::Mat Gray(const cv::Mat& image) {
  if (image.channels() == 1) return image;
  cv::Mat gray;
  cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  return gray;
}

std::vector<MonoTrack> TrackLk(const cv::Mat& previous, const cv::Mat& current,
                               const std::vector<MonoTrack>& tracks) {
  if (tracks.empty()) return {};
  std::vector<cv::Point2f> before, after, reverse;
  before.reserve(tracks.size());
  for (const auto& t : tracks) before.push_back(t.pixel);
  std::vector<uchar> forward, backward;
  std::vector<float> errors;
  const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                                  30, 0.01);
  cv::calcOpticalFlowPyrLK(previous, current, before, after, forward, errors,
                           {21, 21}, 3, criteria);
  cv::calcOpticalFlowPyrLK(current, previous, after, reverse, backward, errors,
                           {21, 21}, 3, criteria);
  std::vector<MonoTrack> result;
  result.reserve(tracks.size());
  for (size_t i = 0; i < tracks.size(); ++i) {
    if (!forward[i] || !backward[i] || !Inside(after[i], current)) continue;
    if (cv::norm(before[i] - reverse[i]) > 0.7) continue;
    MonoTrack t = tracks[i];
    t.pixel = after[i];
    result.push_back(t);
  }
  return result;
}

void AddFeatures(const cv::Mat& image, std::vector<MonoTrack>& tracks,
                 int target, uint64_t& next_id) {
  if (static_cast<int>(tracks.size()) >= target) return;
  cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(255));
  for (const auto& t : tracks)
    cv::circle(mask, t.pixel, 8, cv::Scalar(0), -1);
  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(image, corners, target - tracks.size(), 0.01, 8, mask);
  for (const auto& corner : corners)
    tracks.push_back(MonoTrack{next_id++, corner, -1});
}

cv::Mat ProjectionMatrix(const CameraPose& pose, const cv::Mat& K) {
  cv::Mat R, t;
  cv::eigen2cv(pose.rotation, R);
  cv::eigen2cv(pose.translation, t);
  cv::Mat Rt = cv::Mat::eye(3, 4, CV_64F);
  R.copyTo(Rt(cv::Rect(0, 0, 3, 3)));
  t.copyTo(Rt(cv::Rect(3, 0, 1, 3)));
  return K * Rt;
}

bool TriangulatePoint(const CameraPose& pose_a, const CameraPose& pose_b,
                      const cv::Point2f& pa, const cv::Point2f& pb,
                      const cv::Mat& K, const Camera& camera,
                      Eigen::Vector3d& point, double& parallax_deg) {
  const double fx = camera.fx, fy = camera.fy, cx = camera.cx, cy = camera.cy;
  Eigen::Vector3d ra((pa.x - cx) / fx, (pa.y - cy) / fy, 1.0);
  Eigen::Vector3d rb((pb.x - cx) / fx, (pb.y - cy) / fy, 1.0);
  ra.normalize();
  rb.normalize();
  const Eigen::Vector3d wa = pose_a.rotation.transpose() * ra;
  const Eigen::Vector3d wb = pose_b.rotation.transpose() * rb;
  parallax_deg = std::acos(std::clamp(wa.dot(wb), -1.0, 1.0)) * 180.0 / M_PI;

  cv::Mat x0(2, 1, CV_64F), x1(2, 1, CV_64F);
  x0.at<double>(0, 0) = pa.x;
  x0.at<double>(1, 0) = pa.y;
  x1.at<double>(0, 0) = pb.x;
  x1.at<double>(1, 0) = pb.y;
  cv::Mat X4;
  cv::triangulatePoints(ProjectionMatrix(pose_a, K),
                        ProjectionMatrix(pose_b, K), x0, x1, X4);
  const double w = X4.at<double>(3, 0);
  if (std::abs(w) < 1e-12) return false;
  point = Eigen::Vector3d(X4.at<double>(0, 0) / w, X4.at<double>(1, 0) / w,
                          X4.at<double>(2, 0) / w);
  if (!point.allFinite()) return false;
  const Eigen::Vector3d ca = pose_a.Transform(point);
  const Eigen::Vector3d cb = pose_b.Transform(point);
  if (ca.z() <= 0.1 || cb.z() <= 0.1) return false;
  const Eigen::Vector2d ua(fx * ca.x() / ca.z() + cx, fy * ca.y() / ca.z() + cy);
  const Eigen::Vector2d ub(fx * cb.x() / cb.z() + cx, fy * cb.y() / cb.z() + cy);
  if ((ua - Eigen::Vector2d(pa.x, pa.y)).norm() > 3.0) return false;
  if ((ub - Eigen::Vector2d(pb.x, pb.y)).norm() > 3.0) return false;
  return true;
}

double RotationDegrees(const Eigen::Matrix3d& a, const Eigen::Matrix3d& b) {
  const double c = ((a.transpose() * b).trace() - 1.0) / 2.0;
  return std::acos(std::clamp(c, -1.0, 1.0)) * 180.0 / M_PI;
}

void OpenOutputs(const std::filesystem::path& output, std::ofstream& csv,
                 std::ofstream& tum) {
  std::filesystem::create_directories(output);
  csv.open(output / "trajectory.csv");
  tum.open(output / "trajectory.tum");
  if (!csv || !tum) throw std::runtime_error("cannot open trajectory outputs");
  csv << "timestamp_ns,tx,ty,tz,qx,qy,qz,qw,valid,keyframe,status,"
         "observations\n"
      << std::setprecision(16);
  tum << std::setprecision(16);
}

void WriteRow(std::ofstream& csv, std::ofstream& tum, int64_t ts,
              const CameraPose& pose, bool valid, bool keyframe,
              const std::string& status, size_t observations) {
  if (!valid) return;
  const Eigen::Vector3d center = pose.Center();
  const Eigen::Quaterniond q(pose.rotation.transpose());
  csv << ts << ',' << center.x() << ',' << center.y() << ',' << center.z()
      << ',' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << ','
      << (valid ? 1 : 0) << ',' << (keyframe ? 1 : 0) << ',' << status << ','
      << observations << '\n';
  tum << ts / 1000000000 << '.' << std::setw(9) << std::setfill('0')
      << ts % 1000000000 << std::setfill(' ') << ' ' << center.x() << ' '
      << center.y() << ' ' << center.z() << ' ' << q.x() << ' ' << q.y() << ' '
      << q.z() << ' ' << q.w() << '\n';
}

}  // namespace

void RunMonocular(const StereoSequence& sequence,
                  const std::filesystem::path& output,
                  const MonoConfig& config) {
  const auto& stamps = sequence.timestamps();
  if (stamps.empty()) throw std::runtime_error("empty monocular sequence");
  int limit = static_cast<int>(stamps.size());
  if (config.max_frames > 0) limit = std::min(limit, config.max_frames);

  Camera camera = sequence.camera();
  camera.baseline = 0;
  const cv::Mat K =
      (cv::Mat_<double>(3, 3) << camera.fx, 0, camera.cx, 0, camera.fy,
       camera.cy, 0, 0, 1);
  const cv::Mat first = Gray(sequence.Read(0).left);
  if (first.empty()) throw std::runtime_error("cannot read first image");
  CameraCalibration calibration;
  calibration.projection = CameraProjection::kPinhole;
  calibration.width = first.cols;
  calibration.height = first.rows;
  calibration.intrinsics = {camera.fx, camera.fy, camera.cx, camera.cy};

  StereoOptimizer optimizer(camera, {}, config.tracking_budget);

  std::ofstream csv, tum;
  OpenOutputs(output, csv, tum);

  // ---- Initialize from the first frame and a later frame with enough parallax.
  MonoInitialization init;
  int init_frame = -1;
  for (int k = 1; k < limit; ++k) {
    const cv::Mat image = Gray(sequence.Read(k).left);
    init = InitializeMonocular(first, image, calibration, config.initializer);
    if (init.success) {
      init_frame = k;
      break;
    }
  }
  if (!init.success) {
    std::ofstream(output / "run.json")
        << "{\"completed\":false,\"mode\":\"monocular\",\"reason\":"
           "\"initialization failed\"}\n";
    return;
  }
  std::cout << "[mono] initialized at frame " << init_frame
            << " model=" << init.model
            << " points=" << init.triangulated
            << " parallax=" << init.parallax_deg << "deg\n";

  std::vector<Landmark> points;
  points.reserve(init.points3d.size());
  for (const auto& p : init.points3d) points.push_back(Landmark{p});
  uint64_t next_id = points.size();

  std::vector<MonoKeyframe> keyframes;
  CameraPose pose0;
  CameraPose pose1;
  pose1.rotation = init.rotation;
  pose1.translation = init.translation;
  MonoKeyframe kf0;
  kf0.frame = 0;
  kf0.timestamp = stamps[0];
  kf0.pose = pose0;
  MonoKeyframe kf1;
  kf1.frame = init_frame;
  kf1.timestamp = stamps[init_frame];
  kf1.pose = pose1;
  for (size_t i = 0; i < points.size(); ++i) {
    kf0.obs.push_back(MonoTrack{static_cast<uint64_t>(i), init.points0[i],
                                static_cast<int>(i)});
    kf1.obs.push_back(MonoTrack{static_cast<uint64_t>(i), init.points1[i],
                                static_cast<int>(i)});
  }
  keyframes.push_back(std::move(kf0));
  keyframes.push_back(std::move(kf1));
  int last_kf = 1;

  WriteRow(csv, tum, stamps[0], pose0, true, true, "initialized", points.size());
  WriteRow(csv, tum, stamps[init_frame], pose1, true, true, "initialized",
           points.size());

  cv::Mat previous_image = Gray(sequence.Read(init_frame).left);
  std::vector<MonoTrack> previous_tracks = keyframes[1].obs;
  CameraPose previous_pose = pose1;
  size_t last_kf_mapped = points.size();

  auto reproj_support = [&](const MonoKeyframe& kf,
                            const std::vector<Landmark>& pts) {
    int count = 0;
    for (const auto& obs : kf.obs) {
      if (obs.point < 0 || obs.point >= static_cast<int>(pts.size())) continue;
      const Eigen::Vector3d local = kf.pose.Transform(pts[obs.point].position);
      if (!local.allFinite() || local.z() <= 0.1) continue;
      const double u = camera.fx * local.x() / local.z() + camera.cx;
      const double v = camera.fy * local.y() / local.z() + camera.cy;
      if (std::hypot(u - obs.pixel.x, v - obs.pixel.y) <= 5.0) ++count;
    }
    return count;
  };

  auto run_bundle = [&] {
    if (config.ba_iterations <= 0) return;
    std::vector<StereoFrame> frames;
    std::vector<int> indices;
    frames.reserve(keyframes.size());
    indices.reserve(keyframes.size());
    for (size_t i = 0; i < keyframes.size(); ++i) {
      StereoFrame frame;
      frame.id = keyframes[i].frame;
      frame.timestamp = keyframes[i].timestamp;
      frame.pose = keyframes[i].pose;
      frame.keyframe = true;
      for (const auto& obs : keyframes[i].obs) {
        if (obs.point < 0 || obs.point >= static_cast<int>(points.size()))
          continue;
        Observation o;
        o.point = obs.point;
        o.pixel = obs.pixel;
        o.right = -1;
        o.right_y = -1;
        o.weight = 1;
        frame.observations.push_back(o);
      }
      frames.push_back(std::move(frame));
      indices.push_back(static_cast<int>(i));
    }
    if (frames.size() < 2) return;
    const auto saved_keyframes = keyframes;
    const auto saved_points = points;
    const int before = reproj_support(keyframes[last_kf], points);
    try {
      optimizer.Bundle(frames, points, indices, config.ba_window,
                       config.ba_iterations);
      for (size_t i = 0; i < frames.size(); ++i)
        keyframes[i].pose = frames[i].pose;
    } catch (const std::exception& e) {
      keyframes = saved_keyframes;
      points = saved_points;
      std::cerr << "[mono] local BA rejected: " << e.what() << "\n";
      return;
    }
    const int after = reproj_support(keyframes[last_kf], points);
    if (after < before * 4 / 5 || after < 15) {
      keyframes = saved_keyframes;
      points = saved_points;
      std::cerr << "[mono] local BA rejected (support " << before << "->" << after
                << ")\n";
    }
  };

  int lost_run = 0;
  bool stopped_early = false;
  for (int f = init_frame + 1; f < limit; ++f) {
    const cv::Mat image = Gray(sequence.Read(f).left);
    if (image.empty()) continue;
    std::vector<MonoTrack> tracks =
        TrackLk(previous_image, image, previous_tracks);

    StereoFrame frame;
    frame.id = f;
    frame.timestamp = stamps[f];
    frame.pose = previous_pose;
    for (const auto& t : tracks) {
      if (t.point < 0 || t.point >= static_cast<int>(points.size())) continue;
      Observation o;
      o.point = t.point;
      o.pixel = t.pixel;
      o.right = -1;
      o.right_y = -1;
      o.weight = 1;
      frame.observations.push_back(o);
    }

    bool tracked = false;
    if (frame.observations.size() >= 15) {
      try {
        tracked = optimizer.Track(frame, points);
      } catch (const std::exception&) {
        tracked = false;
      }
    }
    CameraPose pose = tracked ? frame.pose : previous_pose;
    lost_run = tracked ? 0 : lost_run + 1;
    if (tracked) {
      std::unordered_set<int> accepted;
      for (const auto& o : frame.observations) accepted.insert(o.point);
      for (auto& t : tracks)
        if (t.point >= 0 && accepted.count(t.point) == 0) t.point = -1;
    }

    size_t mapped = 0;
    for (const auto& t : tracks)
      if (t.point >= 0) ++mapped;

    const bool keyframe =
        (f - keyframes[last_kf].frame >= config.keyframe_gap) ||
        (mapped < config.min_track_ratio * last_kf_mapped) ||
        (RotationDegrees(pose.rotation, keyframes[last_kf].pose.rotation) >
         config.keyframe_rotation_deg);

    if (keyframe && tracked) {
      AddFeatures(image, tracks, config.features, next_id);
      MonoKeyframe kf;
      kf.frame = f;
      kf.timestamp = stamps[f];
      kf.pose = pose;

      // Triangulate previously-unmapped tracks shared with the last keyframe.
      // Update `tracks` (used by the next frame) in place, then snapshot them.
      std::unordered_map<uint64_t, int> previous_index;
      for (size_t i = 0; i < keyframes[last_kf].obs.size(); ++i)
        previous_index[keyframes[last_kf].obs[i].id] = static_cast<int>(i);
      int added = 0;
      for (auto& t : tracks) {
        if (t.point >= 0) continue;
        const auto it = previous_index.find(t.id);
        if (it == previous_index.end()) continue;
        const auto& prev = keyframes[last_kf].obs[it->second];
        Eigen::Vector3d X;
        double parallax = 0;
        if (!TriangulatePoint(keyframes[last_kf].pose, kf.pose, prev.pixel,
                              t.pixel, K, camera, X, parallax))
          continue;
        if (parallax < 1.0) continue;
        const int index = static_cast<int>(points.size());
        points.push_back(Landmark{X});
        t.point = index;
        keyframes[last_kf].obs[it->second].point = index;
        ++added;
      }
      kf.obs = tracks;
      keyframes.push_back(std::move(kf));
      last_kf = static_cast<int>(keyframes.size()) - 1;
      run_bundle();
      pose = keyframes[last_kf].pose;
      last_kf_mapped = 0;
      for (const auto& t : keyframes[last_kf].obs)
        if (t.point >= 0) ++last_kf_mapped;
      WriteRow(csv, tum, stamps[f], pose, true, true, "keyframe",
               keyframes[last_kf].obs.size());
      if ((f % 50) == 0)
        std::cout << "[mono] frame " << f << " keyframes " << keyframes.size()
                  << " points " << points.size() << " added " << added << "\n";
    } else {
      WriteRow(csv, tum, stamps[f], pose, tracked,
               false, tracked ? "tracking" : "lost", tracks.size());
    }

    previous_image = image;
    previous_tracks = std::move(tracks);
    previous_pose = pose;
    if (lost_run > 20) {
      std::cerr << "[mono] lost for too long at frame " << f << ", stopping\n";
      stopped_early = true;
      break;
    }
  }

  csv.flush();
  tum.flush();
  std::ofstream(output / "run.json")
      << "{\"completed\":" << (stopped_early ? "false" : "true")
      << ",\"mode\":\"monocular\",\"frames\":" << limit
      << ",\"keyframes\":" << keyframes.size()
      << ",\"points\":" << points.size() << ",\"init_frame\":" << init_frame
      << ",\"stopped_early\":" << (stopped_early ? "true" : "false") << "}\n";
  std::cout << "[mono] done: " << keyframes.size() << " keyframes, "
            << points.size() << " points\n";
}

}  // namespace keyframe
