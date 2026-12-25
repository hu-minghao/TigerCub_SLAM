#ifndef TIGER_VSLAM_FRONTEND_TELEMETRY_H_
#define TIGER_VSLAM_FRONTEND_TELEMETRY_H_

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <type_traits>
#include <utility>

#include "tiger_vslam/bundle_worker.h"
#include "tiger_vslam/euroc.h"

namespace keyframe {

enum class FrontendStage {
  kRead,
  kMapUpdate,
  kOpticalFlow,
  kStereo,
  kTemporalCycle,
  kPose,
  kRelocalization,
  kAnchor,
  kLocalMap,
  kKeyframeMapping,
  kPatchCache,
  kTriangulation,
  kLocalBa,
  kAliasSync,
  kRelocalizerIndex,
  kEnqueue,
  kHooksOutput,
  kCandidateTracking,
  kSnapshot,
  kUnattributed,
  kCount
};

class FrontendTelemetry {
 public:
  FrontendTelemetry(const std::filesystem::path& output, bool enabled);
  bool enabled() const { return enabled_; }
  void Add(FrontendStage stage, double milliseconds);
  void AddBundle(const BundleTiming& timing);
  void WriteFrame(int frame_id, double total_ms);
  // Flush before capturing the frontend total so new log I/O is measured.
  void FlushBackendLoad();
  void RecordBackendLoad(int frame, const char* sample,
                         const LocalMapToken& token,
                         const BackendResources& resources);
  void RecordLocalBundle(int frame, const char* event,
                         const BundleSubmitMetrics& metrics);
  const LocalBaRunStatistics& local_ba_statistics() const {
    return local_ba_statistics_;
  }

  template <typename Function>
  auto Measure(FrontendStage stage, Function&& function)
      -> std::invoke_result_t<Function> {
    if (!enabled_) return std::forward<Function>(function)();
    const auto started = std::chrono::steady_clock::now();
    if constexpr (std::is_void_v<std::invoke_result_t<Function>>) {
      std::forward<Function>(function)();
      Add(stage, Elapsed(started));
    } else {
      std::invoke_result_t<Function> result =
          std::forward<Function>(function)();
      Add(stage, Elapsed(started));
      return result;
    }
  }

 private:
  void RecordNeighborhood(int frame, const char* event,
                          const BundleSubmitMetrics& metrics);
  static double Elapsed(std::chrono::steady_clock::time_point started);
  std::filesystem::path output_path_;
  std::ofstream output_, local_ba_output_, backend_load_output_;
  std::ofstream neighborhood_output_;
  LocalBaRunStatistics local_ba_statistics_;
  std::array<double, static_cast<size_t>(FrontendStage::kCount)> times_{};
  BundleTiming bundle_;
  bool enabled_ = false;
};

}  // namespace keyframe

#endif  // TIGER_VSLAM_FRONTEND_TELEMETRY_H_
