#ifndef TIGER_VSLAM_ASYNC_LOOP_GRAPH_H_
#define TIGER_VSLAM_ASYNC_LOOP_GRAPH_H_

#include <functional>
#include <set>
#include <vector>

#include "tiger_vslam/async_loop_types.h"
#include "tiger_vslam/local_mapping_types.h"

namespace keyframe {

bool AcceptAsyncLoopResidual(const LoopGeometryResult& geometry,
                             const CameraPose& reference,
                             const CameraPose& current);
bool AcceptAsyncMonoLoopResidual(const LoopGeometryResult& geometry,
                                 const Sim3& reference, const Sim3& current);

struct LoopEvidenceComparison {
  double translation_error_m;
  double rotation_error_rad;
  bool consistent;
};

LoopEvidenceComparison CompareLoopEvidence(const CameraPose& candidate,
                                           const CameraPose& support,
                                           const CameraPose& reference,
                                           const CameraPose& current,
                                           const CameraPose& support_reference,
                                           const CameraPose& support_current);

const StereoPoseGraphEdge* FindNearbyCommittedLoop(
    const std::vector<StereoPoseGraphEdge>& edges, int reference_node,
    int current_node);

class PreparedAsyncLoopGraph {
 public:
  bool usable() const { return usable_; }
  const AsyncLoopProposal& proposal() const { return proposal_; }

 private:
  friend class AsyncLoopGraph;
  bool usable_ = false;
  AsyncLoopProposal proposal_;
  std::vector<CameraPose> poses_;
  std::vector<StereoPoseGraphEdge> edges_;
  std::set<std::pair<int, int>> loop_pairs_;
};

class AsyncLoopGraph {
 public:
  void SetMonocular(bool monocular, int active_keyframes) {
    monocular_ = monocular;
    mono_active_keyframes_ = active_keyframes;
  }
  void Remember(const AsyncLoopTask& task);
  PreparedAsyncLoopGraph PrepareLoop(
      const LoopGeometryResult& geometry, double score,
      const std::function<void()>& checkpoint = {},
      const LocalMapToken& source = {},
      const std::vector<CameraPose>* live_poses = nullptr,
      double time_budget_ms = 0.0) const;
  bool Commit(PreparedAsyncLoopGraph& prepared,
              const AsyncLoopAck& acknowledgement) noexcept;

  const std::vector<int>& keyframe_ids() const { return keyframe_ids_; }
  const std::vector<CameraPose>& graph_poses() const { return graph_poses_; }
  const std::vector<StereoPoseGraphEdge>& edges() const { return edges_; }
  uint64_t committed_epoch() const { return committed_epoch_; }

 private:
  bool monocular_ = false;
  int mono_active_keyframes_ = 1;
  std::vector<int> keyframe_ids_;
  std::vector<CameraPose> graph_poses_;
  std::vector<StereoPoseGraphEdge> edges_;
  std::set<std::pair<int, int>> loop_pairs_;
  uint64_t committed_epoch_ = 0;
};

}  // namespace keyframe

#endif  // TIGER_VSLAM_ASYNC_LOOP_GRAPH_H_
