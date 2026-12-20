#ifndef TIGER_VSLAM_KEYFRAME_POLICY_H_
#define TIGER_VSLAM_KEYFRAME_POLICY_H_

#include "tiger_vslam/local_mapping_types.h"
#include "tiger_vslam/stereo_keyframe.h"
#include "tiger_vslam/tracking_result.h"

namespace keyframe {
// Pure evidence evaluation. Backend admission owns all resource decisions.
class KeyframePolicy {
 public:
  KeyframePolicy(Camera camera,
                 std::shared_ptr<const StereoModelContext> context = {},
                 int feature_target = 1200, bool monocular = false,
                 bool realtime_fisheye_vi = false);
  size_t CountNear(const std::vector<Observation>& observations) const;
  size_t CountNear(const std::vector<StereoSeed>& seeds) const;
  bool NeedsNearProbe(const TrackingResult& result, const StereoFrame* last,
                      const KeyframeDemand& demand, int feature_target) const;
  void AddNearSupply(KeyframeDemand& demand,
                     const std::vector<StereoSeed>& seeds) const;
  KeyframeDemand Evaluate(const TrackingResult& result, const StereoFrame* last,
                          int gap, const std::vector<StereoSeed>& seeds,
                          bool seed_probe,
                          const BackendResources& resources) const;

 private:
  std::optional<StereoKeyframeInserter> near_counter_;
  bool raw_;
  bool monocular_ = false;
  bool realtime_fisheye_vi_;
  double near_depth_;
  int minimum_tracked_;
};
}  // namespace keyframe
#endif
