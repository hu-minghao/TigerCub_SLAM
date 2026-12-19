#ifndef TIGER_VSLAM_HISTORICAL_BUNDLE_H_
#define TIGER_VSLAM_HISTORICAL_BUNDLE_H_

#include "tiger_vslam/local_bundle_budget.h"

namespace keyframe {
class LocalMappingBackend;
struct BundleSubmitMetrics;

// The last release is the centre. Never infer ownership from chronological age.
LocalBundleSelection SelectHistoricalBundle(const LocalMappingBackend& backend,
                                            const std::vector<int>& released,
                                            const std::vector<int>& active,
                                            LocalBaBudget budget,
                                            bool loop_aliases);

// Called on the owner after session, calibration and geometry validation.
void MergeHistoricalBundle(const LocalBundleSelection& selection,
                           const WindowBundleResult& result, int reference,
                           std::vector<StereoFrame>& frames,
                           std::vector<Landmark>& points,
                           BundleSubmitMetrics& metrics);
}  // namespace keyframe
#endif
