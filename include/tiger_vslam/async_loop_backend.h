#ifndef TIGER_VSLAM_ASYNC_LOOP_BACKEND_H_
#define TIGER_VSLAM_ASYNC_LOOP_BACKEND_H_

#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>

#include "tiger_vslam/async_loop_graph.h"
#include "tiger_vslam/async_loop_worker.h"
#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/global_loop_detector.h"

namespace keyframe {

class BackgroundBudget;
class AsyncLoopBackend {
 public:
  using EventSink = std::function<void(const LoopEvent&)>;

  AsyncLoopBackend(const Camera& camera, const StereoConfig& config,
                   const StereoSequence& sequence,
                   const std::filesystem::path& output_path,
                   EventSink event_sink, std::shared_ptr<BackgroundBudget> budget = {});

  void Process(const AsyncLoopTask& task,
               const AsyncLoopWorker::PublishProposal& publish,
               const AsyncLoopWorker::Checkpoint& checkpoint);
  uint64_t committed_epoch() const { return graph_.committed_epoch(); }
  const AsyncLoopGraph& graph() const { return graph_; }

 private:
  void RecordEvent(const LoopEvent& event) const;
  bool CheckLoopConsistency(const LoopGeometryResult& candidate,
                            int reference_node, int current_node,
                            const std::vector<CameraPose>& live_poses,
                            const AsyncLoopWorker::Checkpoint& checkpoint);

  Camera camera_;
  StereoConfig config_;
  const StereoSequence& reader_;
  std::filesystem::path output_path_;
  EventSink event_sink_;
  std::shared_ptr<BackgroundBudget> budget_;
  FeatureParallelExecutor parallel_;
  std::unique_ptr<GlobalLoopDetector> detector_;
  AsyncLoopGraph graph_;
  std::shared_ptr<const StereoMapFusion> fusion_snapshot_;
  std::ofstream loop_profile_;
  std::ofstream pose_graph_;
  std::ofstream loop_consistency_;
};

}  // namespace keyframe

#endif  // TIGER_VSLAM_ASYNC_LOOP_BACKEND_H_
