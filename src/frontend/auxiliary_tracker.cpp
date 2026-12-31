#include "auxiliary_tracker.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>

#include "../io/auxiliary_input.h"
#include "tiger_vslam/auxiliary_tracks.h"
#include "tiger_vslam/raw_stereo_input.h"
#include "tiger_vslam/stereo_model_context.h"

namespace keyframe {
namespace {
using Point = cv::Point2f;
constexpr int kFeatures = 150;
constexpr double kEpipolarSine = .0087265355;  // 0.5 degree
struct Feature {
  uint64_t track;
  Point pixel;
  cv::Mat reference = {};
};
struct Described {
  size_t index;
  Vector3 body_ray;
  cv::Mat descriptor;
};

bool Usable(Point p, const cv::Mat& image, const cv::Mat& mask) {
  return p.x >= 16 && p.y >= 16 && p.x < image.cols - 16 &&
         p.y < image.rows - 16 &&
         (mask.empty() || mask.at<uchar>(cvRound(p.y), cvRound(p.x)));
}

std::vector<Described> Describe(cv::ORB& orb, const cv::Mat& image,
                                const std::vector<Point>& points,
                                const CameraModel& model,
                                const Matrix3& body_from_camera) {
  std::vector<cv::KeyPoint> keys;
  for (size_t k = 0; k < points.size(); ++k)
    if (points[k].x >= 0 && points[k].y >= 0)
      keys.emplace_back(points[k], 15.f, 0.f, 0.f, 0, int(k));
  if (keys.empty()) return {};
  cv::Mat descriptors;
  orb.compute(image, keys, descriptors);
  std::vector<Described> result;
  for (size_t j = 0; j < keys.size(); ++j) {
    const auto& kp = keys[j];
    Vector3 ray;
    if (model.unproject({kp.pt.x, kp.pt.y}, ray))
      result.push_back({size_t(kp.class_id),
                        body_from_camera * ray.normalized(),
                        descriptors.row(int(j))});
  }
  return result;
}

struct Best {
  int first = 999, second = 999;
  size_t partner = 0;
  void Add(int distance, size_t candidate) {
    if (distance < first) {
      second = first;
      first = distance;
      partner = candidate;
    } else if (distance < second) {
      second = distance;
    }
  }
  bool Accept() const { return first <= 50 && first < .8 * second; }
};

// Corrected images already share cam0's reference time. A second gyro rotation
// here would double-compensate the asynchronous exposures.
std::map<size_t, size_t> Match(const std::vector<Described>& aux,
                               const std::vector<Described>& primary,
                               const Vector3& baseline) {
  std::vector<Best> a(aux.size()), b(primary.size());
  for (size_t i = 0; i < aux.size(); ++i) {
    Vector3 normal = baseline.cross(aux[i].body_ray);
    if (normal.norm() < 1.e-6) continue;
    normal.normalize();
    for (size_t j = 0; j < primary.size(); ++j) {
      if (std::abs(normal.dot(primary[j].body_ray)) > kEpipolarSine) continue;
      const int h = int(
          cv::norm(aux[i].descriptor, primary[j].descriptor, cv::NORM_HAMMING));
      a[i].Add(h, j);
      b[j].Add(h, i);
    }
  }
  std::map<size_t, size_t> matches;
  for (size_t i = 0; i < aux.size(); ++i) {
    const auto j = a[i].partner;
    if (a[i].Accept() && b[j].Accept() && b[j].partner == i)
      matches.emplace(aux[i].index, primary[j].index);
  }
  return matches;
}

struct Sensor {
  int id;
  AuxiliaryInput input;
  std::shared_ptr<const StereoModelContext> model;
  std::unique_ptr<RollingShutterModel> correction;
  int64_t last = 0;
  uint64_t next_id = 0;
  cv::Mat previous;
  std::vector<Feature> features;

  void Reset() {
    features.clear();
    previous.release();
  }

  void Track(const cv::Mat& image, const cv::Mat& mask) {
    if (!features.empty()) {
      std::vector<Point> before, after;
      for (const auto& f : features) before.push_back(f.pixel);
      auto reverse = before;
      std::vector<uchar> forward_ok, reverse_ok;
      const cv::TermCriteria criteria(
          cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, .01);
      cv::calcOpticalFlowPyrLK(previous, image, before, after, forward_ok,
                               cv::noArray(), {21, 21}, 3, criteria);
      cv::calcOpticalFlowPyrLK(image, previous, after, reverse, reverse_ok,
                               cv::noArray(), {21, 21}, 3, criteria,
                               cv::OPTFLOW_USE_INITIAL_FLOW);
      std::vector<Feature> kept;
      for (size_t i = 0; i < before.size(); ++i)
        if (forward_ok[i] && reverse_ok[i] &&
            cv::norm(before[i] - reverse[i]) < .5 &&
            Usable(after[i], image, mask))
          kept.push_back({features[i].track, after[i], features[i].reference});
      features.swap(kept);
    }
    previous = image;
    const int need = kFeatures - int(features.size());
    if (need < 10) return;
    cv::Mat allowed = mask.empty()
                          ? cv::Mat(image.size(), CV_8U, cv::Scalar(255))
                          : mask.clone();
    for (const auto& f : features) cv::circle(allowed, f.pixel, 20, 0, -1);
    std::vector<Point> added;
    cv::goodFeaturesToTrack(image, added, need, .01, 20, allowed);
    for (auto p : added)
      if (Usable(p, image, mask)) features.push_back({next_id++, p});
  }
};
}  // namespace

struct AuxiliaryTracker::Impl {
  std::vector<Sensor> sensors;
  std::shared_ptr<const StereoModelContext> reference;
  cv::Ptr<cv::ORB> orb =
      cv::ORB::create(500, 1.2f, 1, 15, 0, 2, cv::ORB::HARRIS_SCORE, 15);
  bool temporal_only;
  std::ofstream log;
};

AuxiliaryTracker::AuxiliaryTracker(
    const StereoSequence& reference, const StereoConfig& config,
    const std::filesystem::path& dataset, const std::filesystem::path& output,
    const std::shared_ptr<const GyroRotation>& gyro)
    : impl_(std::make_unique<Impl>()) {
  auto& t = *impl_;
  t.reference = reference.physicalModel();
  t.temporal_only = config.auxiliary_mode == AuxiliaryMode::kTemporal;
  for (int id : config.auxiliary_cameras) {
    auto& s = t.sensors.emplace_back();
    s.id = id;
    s.input = ReadAuxiliaryInput(dataset, id, config);
    const auto& input = s.input;
    if (std::none_of(reference.timestamps().begin(),
                     reference.timestamps().end(),
                     [&](int64_t stamp) { return input.images.count(stamp); }))
      throw std::invalid_argument("No timestamps in common with cam" +
                                  std::to_string(id));
    s.model = std::make_shared<StereoModelContext>(input.camera,
                                                   input.body_from_camera);
    if (config.rolling_shutter.value_or(false)) {
      const StereoModelContext pair(t.reference->rig().left().calibration(),
                                    input.camera, t.reference->bodyFromLeft(),
                                    input.body_from_camera);
      s.correction = std::make_unique<RollingShutterModel>(
          input.timing, pair, *reference.model(), gyro);
    }
  }
  t.log.open(output / "auxiliary_tracks.csv");
  if (!t.log) throw std::runtime_error("Cannot open auxiliary track log");
  t.log << "frame,timestamp_ns,camera,capture_ns,status,features,cam0_matches,"
           "cam1_matches,proposals\n";
}
AuxiliaryTracker::~AuxiliaryTracker() = default;

void AuxiliaryTracker::Observe(const StereoImages& images, StereoFrame& frame) {
  auto& t = *impl_;
  const auto stamp = frame.timestamp;
  auto output = std::make_shared<AuxiliaryFrame>();
  std::array<std::vector<Described>, 2> primary;
  const auto& ref = *t.reference;
  if (!t.temporal_only) {
    std::vector<Point> left, right;
    for (const auto& o : frame.observations) {
      left.push_back(o.pixel);
      right.emplace_back(o.right, o.right_y);
    }
    primary[0] = Describe(*t.orb, images.left, left, ref.rig().left(),
                          ref.bodyFromLeft().topLeftCorner<3, 3>());
    primary[1] = Describe(*t.orb, images.right, right, ref.rig().right(),
                          ref.bodyFromRight().topLeftCorner<3, 3>());
  }
  for (auto& s : t.sensors) {
    t.log << frame.id << ',' << stamp << ',' << s.id << ',';
    const auto it = s.input.images.find(stamp);
    if (it == s.input.images.end()) {
      s.Reset();
      t.log << ",missing,0,0,0,0\n";
      continue;
    }
    const auto capture = s.input.timing.right_capture_ns.at(stamp);
    t.log << capture << ',';
    if (s.correction && !s.correction->Covered(stamp)) {
      s.Reset();
      t.log << "imu_gap,0,0,0,0\n";
      continue;
    }
    if (stamp <= s.last || stamp - s.last > 150000000) s.Reset();
    s.last = stamp;
    auto image =
        ReadRawImage(it->second, {s.model->width(), s.model->height()});
    auto mask = s.input.mask;
    if (s.correction) s.correction->Correct(1, stamp, image, mask);
    s.Track(image, mask);
    std::vector<Point> positions;
    for (const auto& f : s.features) positions.push_back(f.pixel);
    const auto& body = s.input.body_from_camera;
    auto desc = Describe(*t.orb, image, positions, s.model->rig().left(),
                         body.topLeftCorner<3, 3>());
    // A sliding patch starts a new track, even if its LK cycle still closes.
    for (const auto& d : desc) {
      auto& f = s.features[d.index];
      if (f.reference.empty())
        f.reference = d.descriptor.clone();
      else if (cv::norm(f.reference, d.descriptor, cv::NORM_HAMMING) > 80) {
        f.reference = d.descriptor.clone();
        f.track = s.next_id++;
      }
    }
    const auto origin = body.topRightCorner<3, 1>();
    auto left = Match(desc, primary[0],
                      origin - ref.bodyFromLeft().topRightCorner<3, 1>());
    auto right = Match(desc, primary[1],
                       origin - ref.bodyFromRight().topRightCorner<3, 1>());
    AuxiliaryView view{s.id, capture, s.model, {}};
    size_t candidates = 0;
    for (size_t i = 0; i < s.features.size(); ++i) {
      const auto& f = s.features[i];
      AuxiliaryPixel pixel{f.track, f.pixel};
      auto a = left.find(i), b = right.find(i);
      if (a != left.end() || b != right.end()) {
        if (a == left.end() || b == right.end() || a->second == b->second) {
          const size_t j = a != left.end() ? a->second : b->second;
          pixel.primary = frame.observations.at(j).pixel;
          ++candidates;
        }
      }
      view.pixels.push_back(pixel);
    }
    t.log << "ok," << view.pixels.size() << ',' << left.size() << ','
          << right.size() << ',' << candidates << '\n';
    output->views.push_back(std::move(view));
  }
  frame.auxiliary = std::move(output);
}
}  // namespace keyframe
