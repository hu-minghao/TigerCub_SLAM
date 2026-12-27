#ifndef TIGER_VSLAM_VISLAM_REOBSERVATION_H_
#define TIGER_VSLAM_VISLAM_REOBSERVATION_H_
#include <unordered_map>

#include "tiger_vslam/euroc.h"

namespace keyframe::inertial {
// An observation at a new exposure of a mature landmark that has left
// the inertial window. It constrains only the observing pose.
struct MapSighting {
  int id;
  Vector3 position;
  cv::Point2f pixel;
  Eigen::Matrix2d whitening = .5 * Eigen::Matrix2d::Identity();
};

// A fixed anchor and an active landmark must not compete for
// the same observation. Once processed, historical frames stay sealed.
void BindActiveSightings(const std::unordered_map<int, size_t>& slots,
                         bool fresh, std::vector<Observation>& pixels,
                         std::vector<MapSighting>& fixed);

class HistoryPatches {
 public:
  HistoryPatches(const StereoSequence& reader, const StereoConfig& config);
  ~HistoryPatches();
  void ClearHosts();
  struct Recent {
    std::vector<StereoFrame> views;
    std::vector<Landmark> points;
    std::vector<int> ids;
  };
  Recent ExtractRecent();
  void InstallRecent(Recent recent);
  // A reference-counted, read-only view into the bounded image cache.
  cv::Mat LeftImage(int frame);
  // Metric loop verification uses the same photometric, cycle, epipolar
  // and image-coverage gates as the multiview estimator.
  std::vector<Observation> LoopPixels(
      int host, int target, const CameraPose& target_from_host,
      const std::vector<Observation>& pixels,
      const std::vector<Landmark>& points_in_host);
  // Keep recent observations of validated, jointly reconstructed tracks
  // for a new image. A recovered measurement is a pixel, never a pose.
  void RememberRecent(const std::vector<StereoFrame>& views,
                      const std::vector<Landmark>& points,
                      const std::vector<int>& ids,
                      const std::vector<size_t>& support, size_t budget);
  std::vector<Observation> TrackRecent(int frame, int64_t timestamp,
                                       const CameraPose& camera_from_metric);
  void Remember(const std::vector<StereoFrame>& views,
                const std::vector<Landmark>& points,
                const std::vector<int>& ids);
  std::vector<MapSighting> Revisit(const StereoFrame& target,
                                   const std::function<void()>& checkpoint);
  void Align(std::vector<StereoFrame>& views,
             const std::vector<Landmark>& points, size_t first, bool recover,
             const std::function<void()>& checkpoint);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct ReobservationStats {
  size_t pairs = 0, verified_pairs = 0, linked = 0, aligned = 0, rejected = 0;
  size_t searches = 0, refound = 0;
  size_t revisit_support = 0;
  size_t wide_pairs = 0, wide_verified = 0, wide_confirmed = 0, wide_linked = 0;
};

// Work on a private set of selected exposures. No measurements are inserted
// in the online map or into its marginalization prior.
void LinkViews(const StereoSequence& reader, std::vector<StereoFrame>& views,
               const std::vector<Landmark>& points, double scale,
               const std::function<void()>& checkpoint,
               ReobservationStats& stats);
bool RecoverRevisits(const StereoSequence& reader,
                     std::vector<StereoFrame>& views,
                     const std::vector<Landmark>& points, double scale,
                     const std::function<void()>& checkpoint,
                     ReobservationStats& stats);
void AlignTracks(const StereoSequence& reader, std::vector<StereoFrame>& views,
                 const std::vector<Landmark>& points,
                 const std::function<void()>& checkpoint,
                 ReobservationStats& stats);
void RefindTracks(const StereoSequence& reader, std::vector<StereoFrame>& views,
                  const std::vector<Landmark>& points, double scale,
                  const std::function<void()>& checkpoint,
                  ReobservationStats& stats, bool allow_revisits = true);
}  // namespace keyframe::inertial
#endif
