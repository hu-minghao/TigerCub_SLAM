#ifndef TIGER_VSLAM_METRIC_VISIT_H_
#define TIGER_VSLAM_METRIC_VISIT_H_

#include <cmath>

#include "tiger_vslam/stereo_pose_graph.h"

namespace keyframe {
struct MetricVisit {
  size_t first_edge;
  int64_t host, query;
  double horizon_s;
  double redundancy = 1.;
};

inline void AddMetricVisit(std::vector<StereoPoseGraphEdge>& edges,
                           std::vector<MetricVisit>& visits, int64_t host,
                           int64_t query, double horizon_s) {
  // Each accepted visit contributes two independent geometric checks but
  // nearby visits often share both local VI histories. Approximate that
  // correlation with a Gaussian kernel in the two exposure times. For N
  // identical visits, scaling each sigma by sqrt(N) keeps total information
  // equal to one visit. Update a private trial graph only once per insertion.
  MetricVisit next{edges.size() - 2, host, query, horizon_s};
  const auto inflate = [&](const MetricVisit& visit, double factor) {
    for (size_t i : {visit.first_edge, visit.first_edge + 1}) {
      auto& edge = edges.at(i);
      edge.translation_sigma_m *= factor;
      edge.rotation_sigma_rad *= factor;
    }
  };
  for (auto& prior : visits) {
    const double dh = (host - prior.host) * 1.e-9;
    const double dq = (query - prior.query) * 1.e-9;
    const double overlap = std::exp(-.5 * (dh * dh + dq * dq) /
                                    (prior.horizon_s * horizon_s));
    inflate(prior, std::sqrt(1. + overlap / prior.redundancy));
    prior.redundancy += overlap;
    next.redundancy += overlap;
  }
  inflate(next, std::sqrt(next.redundancy));
  visits.push_back(next);
}
}  // namespace keyframe
#endif
