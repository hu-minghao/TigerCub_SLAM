#ifndef TIGER_VSLAM_TEMPORAL_ORB_APPEARANCE_H_
#define TIGER_VSLAM_TEMPORAL_ORB_APPEARANCE_H_

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include <opencv2/features2d.hpp>

namespace keyframe {
inline constexpr int kDefaultTemporalOrbHamming = 200;
inline constexpr int kTemporalOrbDescriptorBits = 256;

struct TemporalAppearanceObservation {
  uint64_t track;
  cv::Point2f before, after;
};

struct OrbAppearanceChecks {
  size_t compared = 0, changed = 0, rejected = 0;
};

enum class OrbAppearance { kConsistent, kChanged, kAbruptChange };

class TemporalOrbAppearance {
 public:
  std::vector<OrbAppearance> Check(
      const cv::Mat& previous, const cv::Mat& current,
      const std::vector<TemporalAppearanceObservation>& observations,
      OrbAppearanceChecks& counts,
      int max_hamming = kDefaultTemporalOrbHamming);
  void Forget(uint64_t track) { anchors_.erase(track); }

 private:
  using Descriptor = std::array<unsigned char, 32>;
  cv::Ptr<cv::ORB> orb_;
  std::unordered_map<uint64_t, Descriptor> anchors_;
};
}  // namespace keyframe
#endif
