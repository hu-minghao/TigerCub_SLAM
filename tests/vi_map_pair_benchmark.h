#pragma once

#include <fstream>
#include <map>
#include <unordered_set>

#include "../src/map/vi_place_map.h"
#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace keyframe::prior::benchmark {

// An independent 2D matcher sees only two pairs (Q,A) and (Q,B). Join on
// query pixels, triangulate using A and B alone and verify in Q. This tests
// the same metric solver without favouring the detector that built a .vimap.
class Pairs {
 public:
  explicit Pairs(const StereoSequence& reader,
                 const std::filesystem::path& file)
      : factory_(reader.camera(),
                 std::make_shared<StereoObservationGeometry>(
                     reader.camera(), reader.physicalModel(), reader.model(),
                     reader.leftGeometry(), reader.rightGeometry()),
                 NewObservationSession()) {
    std::ifstream stream(file);
    if (!stream) throw std::runtime_error("Missing pair predictions");
    int64_t query;
    while (stream >> query) {
      auto& frames = jobs_[query];
      if (frames.size() == 2)
        throw std::runtime_error("Too many reference pairs");
      auto& pair = frames.emplace_back();
      int count;
      if (!(stream >> pair.stamp >> count >> pair.ms) || count < 0 ||
          count > 20000 || !(pair.ms >= 0.))
        throw std::runtime_error("Invalid match header");
      for (int i = 0; i < count; ++i) {
        cv::Point2f q, r;
        if (!(stream >> q.x >> q.y >> r.x >> r.y))
          throw std::runtime_error("Truncated match row");
        pair.query.push_back(q);
        pair.reference.push_back(r);
      }
    }
    if (!stream.eof() || jobs_.empty())
      throw std::runtime_error("Invalid pair file");
  }

  Verification Verify(int64_t stamp, const CameraModel& camera,
                      const Matrix3& rotation,
                      const std::map<int64_t, CameraPose>& reference,
                      double& ms, int64_t& first) const {
    Verification out;
    const auto pair = jobs_.find(stamp);
    if (pair == jobs_.end()) return out;
    if (pair->second.size() != 2)
      throw std::runtime_error("Missing second view");
    const auto& a = pair->second.front();
    const auto& b = pair->second.back();
    if (a.stamp == b.stamp) throw std::runtime_error("Repeated survey frame");
    const auto ca = Inverse(reference.at(a.stamp)),
               cb = Inverse(reference.at(b.stamp));
    first = a.stamp;
    ms = a.ms + b.ms;
    if (a.query.empty() || b.query.empty()) return out;

    std::vector<cv::DMatch> links;
    cv::BFMatcher(cv::NORM_L2, true)
        .match(cv::Mat(a.query).reshape(1), cv::Mat(b.query).reshape(1), links);
    std::vector<Correspondence> matches;
    std::unordered_set<int> occupied;
    for (const auto& l : links) {
      if (l.distance > 1.5) continue;
      const auto q = .5f * (a.query[l.queryIdx] + b.query[l.trainIdx]);
      if (q.x < 0 || q.y < 0 || q.x >= camera.width() || q.y >= camera.height())
        continue;
      const int cell = int(q.x / 3.) + int(q.y / 3.) * camera.width();
      if (occupied.count(cell)) continue;
      auto landmark = TriangulateCrossKeyframe(
          factory_, ca, cb, a.reference[l.queryIdx], b.reference[l.trainIdx]);
      Vector3 ray;
      const Eigen::Vector2d pixel(q.x, q.y);
      if (!landmark || !camera.unproject(pixel, ray)) continue;
      occupied.insert(cell);
      matches.push_back({landmark->world, pixel, rotation * ray.normalized()});
    }
    out.matches = static_cast<int>(matches.size());
    out.fix = VerifyPose(camera, rotation, matches);
    return out;
  }

 private:
  struct Observation {
    int64_t stamp;
    double ms;
    std::vector<cv::Point2f> query, reference;
  };
  StereoFactorFactory factory_;
  std::map<int64_t, std::vector<Observation>> jobs_;
};

}  // namespace keyframe::prior::benchmark
