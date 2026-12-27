#ifndef TIGER_VSLAM_MONO_VI_SEED_H_
#define TIGER_VSLAM_MONO_VI_SEED_H_
#include <deque>
#include <optional>
#include "../optimization/vislam_rest_start.h"
#include "tiger_vslam/imu.h"
#include "tiger_vslam/mono_initializer.h"
#include "tiger_vslam/stereo_image_prefetch.h"

namespace keyframe {
namespace inertial {
class ViewProjection;
}

// Only a visual seed. The caller must validate it on subsequent frames
// and independently establish observable metric scale.
MonoInitialization FitShortGyroSeed(
    const std::vector<cv::Point2f>& corners, const std::vector<Observation>& live,
    const Matrix3& gyro, const inertial::ViewProjection& camera, double seconds);

// Put a verified two-view reconstruction into useful visual units while
// preserving the relative geometry. IMU alignment determines metres later.
void NormalizeVisualSeed(MonoInitialization& seed, bool wide_angle);

// Minimum triangulated support worth waiting for after a fast turn.
// Zero keeps the current verified seed.
size_t StrongerFlowSeedSupport(int64_t duration_ns, double parallax_deg,
                              size_t triangulated);

// Establish gyro bias only if the first image interval is at rest. After
// takeoff the original image can lose all overlap before scale is observable.
struct GyroSeed {
  MonoInitialization initialization;
  int anchor = 0, second = 0;
  std::optional<Vector3> gyro_bias;
  std::optional<inertial::MonoRestStart> rest{};
};
using SeedCheck =
    std::function<bool(const MonoInitialization&, const StereoImages&, int)>;
using SeedPreview = std::function<void(int, const StereoImages&)>;

// Optical and gyro hypotheses revisit the same rolling-shutter images.
// Only decoded pixels are prefetched. The consumer still chooses, verifies
// and publishes the hypotheses in sensor order.
class MonoSeedImages {
 public:
  MonoSeedImages(const StereoSequence& reader, int count, bool prefetch,
                 std::function<void()> check);
  const StereoSequence& sequence() const { return reader_; }
  StereoImages Read(int id);
  size_t hits() const { return hits_; }
  int last_requested() const { return last_requested_; }

 private:
  const StereoSequence& reader_;
  const int count_;
  std::function<void()> check_;
  size_t capacity_ = 0, ahead_ = 0, hits_ = 0;
  int next_ = 0, last_requested_ = -1;
  std::deque<StereoImages> history_;
  std::optional<StereoImagePrefetcher> input_;
};

std::optional<GyroSeed> FindGyroSeed(MonoSeedImages& images,
                                     const ImuData& imu,
                                     const StereoConfig& config, int count,
                                     const StereoFrontend& frontend,
                                     const std::function<void()>& check,
                                     const SeedCheck& verify,
                                     const SeedPreview& preview = {});
}  // namespace keyframe
#endif
