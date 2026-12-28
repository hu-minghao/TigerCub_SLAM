#pragma once

#include "vi_map_triangulation.h"

namespace keyframe {
struct LocalMapReadView;
}  // namespace keyframe

namespace keyframe::prior {

// Owned samples from one local BA revision, in metres, in the latest optical
// frame. No pointer into the mapping owner's observations crosses threads.
// Only past exposures are included. The current image is held out.
struct SubmapView {
  int64_t stamp;
  CameraPose current_from_view;
  std::vector<MeasuredPoint> measured;
  bool keyframe;
};
struct SubmapSnapshot {
  int64_t stamp = 0;
  std::vector<SubmapView> views;
  double capture_ms = 0.;
};
SubmapSnapshot CaptureSubmap(LocalMapReadView map, int current, double scale,
                             const std::vector<int>& recent_queries,
                             int64_t segment_start);

struct SubmapProbe {
  int64_t stamp;
  CameraPose odom_from_camera;
  Features features;
  std::vector<SubmapHit> hits;
};
class SubmapRecovery {
 public:
  void Resolve(const CameraModel& camera, const PlaceMap& map, uint64_t segment,
               int64_t stamp, const CameraPose& oc, const Features& features,
               std::vector<SubmapHit> hits, const SubmapSnapshot* snapshot,
               Verification& result);

 private:
  uint64_t segment_ = 0;
  std::vector<SubmapProbe> history_;
  TemporalMatches matches_;
};

// The internal optimisation frame has odometry axes and the origin of the
// current exposure. A translation is a camera centre, not a rotated lever arm.
namespace submap {
struct Pixel {
  int view;
  Eigen::Vector2d uv;
  int feature = -1;
};
struct Track {
  Vector3 point;
  std::vector<Pixel> pixels;
  double parallax;
  bool mature;
};
struct Pair {
  int track;
  uint32_t landmark;
  int reference;
  double quality;
  uint32_t exposures;
};
struct Appearance {
  Pixel pixel;
  SubmapHit hit;
};
struct Problem {
  std::vector<CameraPose> poses;
  std::vector<Appearance> candidates;
  std::vector<Track> tracks;
  std::vector<Pair> pairs;
};
struct Alignment {
  CameraPose pose;
  std::vector<Pair> inliers;
  double sigma = 0., tilt = 0.;
};
std::vector<Alignment> Consensus(const Problem& local, const PlaceMap& map,
                                 const CameraModel& camera);
bool Adjust(const Problem& local, const PlaceMap& map,
            const CameraModel& camera, Alignment& fit, SubmapStats& stats);
}  // namespace submap
}  // namespace keyframe::prior
