#ifndef TIGER_VSLAM_RUNTIME_METRICS_H_
#define TIGER_VSLAM_RUNTIME_METRICS_H_
#include <optional>

#include "tiger_vslam/runtime_data.h"
namespace keyframe {
inline constexpr int kRuntimeRpeIntervalSeconds = 2;

// Evaluation-only object; the processing pipeline has no reference to it.
class RuntimeEvaluator {
 public:
  enum class Target { kCamera, kBody };
  explicit RuntimeEvaluator(const std::filesystem::path& dataset,
                            const std::filesystem::path& rtk = {});
  bool PositionOnly() const { return position_only_; }
  RuntimeMetrics Evaluate(const std::vector<RuntimePose>& estimates,
                          bool restrict_to_reference_segments = false,
                          bool scale_align = false,
                          Target target = Target::kCamera) const;

 private:
  struct TruthPose {
    int64_t timestamp;
    Vector3 position;
    Eigen::Quaterniond rotation;
  };
  std::optional<TruthPose> Interpolate(int64_t timestamp, Target target) const;
  void ReadPositions(const std::filesystem::path& file);
  bool position_only_ = false;
  std::vector<TruthPose> truth_;
  int64_t rpe_tolerance_ns_ = 1000000;
  std::optional<std::vector<std::pair<int64_t, int64_t>>> coverage_;
  Matrix3 body_rotation_ = Matrix3::Identity();
  Vector3 body_translation_ = Vector3::Zero();
  std::string status_;
};
}  // namespace keyframe
#endif
