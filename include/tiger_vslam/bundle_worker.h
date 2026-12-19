#ifndef TIGER_VSLAM_BUNDLE_WORKER_H_
#define TIGER_VSLAM_BUNDLE_WORKER_H_

#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

#include "tiger_vslam/backend_load.h"
#include "tiger_vslam/background_budget.h"
#include "tiger_vslam/bundle_solver.h"
#include "tiger_vslam/euroc.h"
#include "tiger_vslam/local_bundle_budget.h"
#include "tiger_vslam/local_mapping_types.h"

namespace keyframe {

struct BundleSubmitMetrics {
  BundleTiming timing;
  bool applied_previous = false;
  bool submitted = false;
  bool geometry_changed = false;
  size_t stale_rejected = 0;
  std::string rejection_reason;
  bool busy = false;
  LocalBaStatistics selection;
  // Exact queued state after a successful enqueue, before releasing the mutex.
  std::optional<BundleLoadSnapshot> load_at_submit;
  // Union of active frame/selected point slots actually merged. Rejections
  // contribute no slots. Ordinary-frame anchor bookkeeping is separate.
  std::vector<int> merged_frame_ids, merged_point_ids;
  size_t validated_frames = 0, validated_points = 0, validated_observations = 0;
};

// Runs the local keyframe bundle adjustment on a background thread. The
// frontend submits at most one job at a time (skipping work rather than
// blocking) and applies finished results synchronously at its own frame
// boundaries, so frontend-only code never races with the maps.
class BundleWorker {
 public:
  BundleWorker(const Camera& camera, int window, int iterations,
               std::shared_ptr<const StereoFactorFactory> factory = {},
               LocalBaBudget budget = {});
  ~BundleWorker();
  BundleWorker(const BundleWorker&) = delete;
  BundleWorker& operator=(const BundleWorker&) = delete;

  // Applies finished jobs in submission order. Returns their aggregated
  // timing. Throws if an unversioned job reported an unusable solve. Tagged
  // jobs remain queued until ApplyTagged or FinishTagged validates them.
  BundleSubmitMetrics Apply(std::vector<StereoFrame>& frames,
                            std::vector<Landmark>& points);

  // Applies finished jobs first, then copies a fresh window bundle and hands
  // it to the worker. Returns submitted=false when the worker is still busy or
  // the window is too small; in that case the calling keyframe skips its BA.
  BundleSubmitMetrics Submit(std::vector<StereoFrame>& frames,
                             std::vector<Landmark>& points,
                             const std::vector<int>& keyframes);

  // Stops the worker thread and applies unversioned jobs only.
  BundleSubmitMetrics Finish(std::vector<StereoFrame>& frames,
                             std::vector<Landmark>& points);

  using FeedbackValidator =
      std::function<bool(const MapFeedbackTag&, std::string*)>;
  // Validation precedes every write and delivery of an unusable solve. Tagged
  // application explicitly rejects unversioned jobs.
  BundleSubmitMetrics ApplyTagged(std::vector<StereoFrame>& frames,
                                  std::vector<Landmark>& points,
                                  const FeedbackValidator& validator);
  // Never applies results. Refuses while solving or with any unapplied result.
  BundleSubmitMetrics SubmitTagged(const std::vector<StereoFrame>& frames,
                                   const std::vector<Landmark>& points,
                                   const std::vector<int>& keyframes,
                                   const MapFeedbackTag& tag);
  BundleSubmitMetrics SubmitHistorical(LocalBundleSelection selection,
                                      const MapFeedbackTag& tag,
                                      BackgroundBudget::Lease lease = {});
  BundleSubmitMetrics FinishTagged(std::vector<StereoFrame>& frames,
                                   std::vector<Landmark>& points,
                                   const FeedbackValidator& validator);
  // Blocking explicit drain: waits only for private solver completion. Does not
  // stop, apply, or write a result. Normal frontend paths must not call it.
  void WaitUntilIdle();
  // Advisory value only: may wait for the mutex, never for solve completion.
  // Does not reserve capacity, consume results, or touch the live map.
  BundleLoadSnapshot Load();

 private:
  struct Job {
    std::optional<BackgroundBudget::Lease> lease;
    bool historical = false;
    LocalBundleSelection selection;
    std::optional<MapFeedbackTag> tag;
    WindowBundleResult result;
    std::chrono::steady_clock::time_point enqueued_at, started_at;
  };

  BundleSubmitMetrics ApplyResult(Job& job, std::vector<StereoFrame>& frames,
                                  std::vector<Landmark>& points);
  std::unique_ptr<Job> MakeJob(const std::vector<StereoFrame>& frames,
                               const std::vector<Landmark>& points,
                               const std::vector<int>& keyframes);
  void Loop();
  BundleLoadSnapshot LoadLocked();

  BundleSubmitMetrics Drain(std::vector<StereoFrame>& frames,
                            std::vector<Landmark>& points,
                            const FeedbackValidator* validator);
  void Stop();
  LocalBaBudget budget_;
  Camera camera_;
  std::shared_ptr<const StereoFactorFactory> factory_;
  int window_ = 0;
  int iterations_ = 0;
  std::thread thread_;
  std::mutex mutex_;
  std::condition_variable ready_;
  bool stopping_ = false;
  bool solving_ = false;
  std::optional<std::chrono::steady_clock::time_point> running_enqueued_at_;
  std::optional<BundleLoadCompletion> last_completed_;
  std::queue<std::unique_ptr<Job>> pending_;
  std::queue<std::unique_ptr<Job>> solved_;
};

}  // namespace keyframe

#endif  // TIGER_VSLAM_BUNDLE_WORKER_H_
