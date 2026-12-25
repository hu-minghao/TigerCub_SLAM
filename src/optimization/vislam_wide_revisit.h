#ifndef TIGER_VSLAM_VISLAM_WIDE_REVISIT_H_
#define TIGER_VSLAM_VISLAM_WIDE_REVISIT_H_

#include "vislam_projection.h"

namespace keyframe::inertial {

// The extended range is for proposing a search centre only. The guided
// searches still have to establish their own geometric consensus.
inline constexpr double kDirectRevisitM = .70;
inline constexpr double kRevisitSeedM = 1.2;

// The two cameras can point in nearly opposite directions and still
// observe the same surface from similar positions at their image edges.
struct WideOverlap {
  struct Prediction {
    int point;
    cv::Point2f host, target;
    double range_m;
  };
  std::vector<Prediction> predictions;
  double score = 0.;
};

// Batch matches turn into individual observations. Online matches are
// proposals only and need consensus over separate hosts and exposures.
enum class RevisitMode { kBatch, kProposal, kRecheck };

WideOverlap PredictOverlap(const ViewProjection& camera, cv::Size size,
                           const CameraPose& host, const CameraPose& target,
                           const std::vector<Observation>& pixels,
                           const std::vector<Landmark>& points, double scale,
                           RevisitMode mode = RevisitMode::kBatch);

// A correction of the target centre in the host map, in metres. Used
// to verify associations or register the translation gauge. Never add
// the estimated shift as another pose factor on top of the pixels.
struct WideRevisit {
  struct Match {
    int point;
    cv::Point2f pixel;
    double correlation;
  };
  std::vector<Match> matches;
  Vector3 correction = Vector3::Zero();
  double median_error = 0.;
};

WideRevisit MatchWideView(const ViewProjection& camera,
                          const WideOverlap& overlap, const cv::Mat& host,
                          const cv::Mat& target, const CameraPose& from,
                          const CameraPose& to,
                          const std::vector<Landmark>& points, double scale,
                          RevisitMode mode = RevisitMode::kBatch);
}  // namespace keyframe::inertial
#endif
