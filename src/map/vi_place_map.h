#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/prior_map.h"
#include "tiger_vslam/vi_map.h"

namespace keyframe::prior {

// An ORB signature is zero. Learned features are tied to the exact model
// file, including its detector, sampling convention and normalization.
struct Features {
  std::vector<cv::Point2f> pixels;
  cv::Mat descriptors;
  cv::Mat embedding;
};

// Each descriptor is a measured view of exactly one metric landmark.
// Repeated IDs across places are the covisibility graph. Stamps are only
// comparable within a revision and play no part in cross-session search.
struct Place {
  uint64_t revision = 0;
  int64_t stamp = 0;
  CameraPose map_from_camera;
  std::vector<uint32_t> ids;
  cv::Mat descriptors;
  cv::Mat embedding;
  // Actual measurements in the reference view. Empty on v1/v2 maps.
  cv::Size image_size;
  std::vector<cv::Point2f> pixels;
};

struct PlaceMap {
  uint64_t revision = 0, signature = 0, digest = 0;
  uint64_t retrieval_signature = 0;
  std::vector<Vector3> points;
  std::vector<Place> places;
};

constexpr size_t kMaxPlaces = 1536;
constexpr size_t kMaxRows = 480000;
constexpr int kMaxEmbeddingDim = 16384;
PlaceMap LoadMap(const std::filesystem::path& path);
void StoreMap(const std::filesystem::path& path, const PlaceMap& map,
              uint64_t expected_digest,
              const std::function<void()>& checkpoint = {});

struct MeasuredPoint {
  int id;
  cv::Point2f pixel;
  Vector3 position;
};
struct MappingView {
  int64_t stamp;
  CameraPose map_from_camera;
  Features features;
  std::vector<MeasuredPoint> measured;
};
// Identity checks during a map refresh use the same metric as association.
constexpr int kOrbHammingLimit = 74;
constexpr double kXfeatDistanceSquaredLimit = .78;
std::vector<cv::DMatch> Match(const cv::Mat& query, const cv::Mat& database);
PlaceMap Triangulate(const CameraModel& camera,
                     const std::vector<MappingView>& views, uint64_t signature,
                     uint64_t revision,
                     const std::function<void()>& checkpoint = {});

struct Correspondence {
  Vector3 point;
  Eigen::Vector2d pixel;
  Vector3 local_ray;
  uint32_t landmark = 0;
  int reference = -1;
};
// Keep several plausible historical IDs per detection. Collapsing these to
// L2's best match hides ambiguities between repeated structures.
struct SubmapHit {
  int query;
  uint32_t landmark;
  int reference;
  float quality;
};
struct SubmapStats {
  const char* status = "idle";
  bool attempted = false;
  int views = 0, tracks = 0, mature = 0, pairs = 0, inliers = 0;
  int bundle_points = 0, bundle_pixels = 0, held_out = 0;
  int expanded = 0;
  double sigma = 0., tilt = 0., ms = 0.;
};
struct Fix {
  CameraPose map_from_camera;
  int inliers = 0, cells = 0, reference = -1;
  double median_px = 0., position_sigma = 0., tilt_rad = 0.;
  std::vector<Correspondence> pixels;
  bool sequence = false;
  bool joint_recovery = false;
  bool submap = false;
  bool MultiExposure() const { return sequence || submap; }
  // A far-away facade can fix orientation yet leave metres of depth
  // ambiguity. Reserve absolute anchors for well-conditioned translation.
  bool ConstrainsPosition() const { return position_sigma <= .08; }
  bool Strong() const {
    return inliers >= 24 && cells >= 6 && position_sigma <= .06 &&
           median_px <= 1.5;
  }
};
struct Verification {
  int candidates = 0, matches = 0;
  int learned_pairs = 0;
  bool projected = false;
  int global_reference = -1;
  double global_score = 0.;
  bool ambiguous = false;
  bool additional_rival = false;
  bool covisibility_resolved = false;
  bool alternative_tested = false, alternative_found = false;
  bool awaiting_unique = false, alternative_inconclusive = false;
  std::optional<std::pair<CameraPose, CameraPose>> alternatives;
  std::optional<Fix> fix;
  SubmapStats l3;
  bool NeedsSequence() const {
    return !ambiguous && !projected && (!fix || fix->position_sigma > .06);
  }
};

struct VerificationQuality {
  int tested = 0, consistent = 0, conflicts = 0;
  void Record(const CameraPose& expected, const std::optional<Fix>& observed,
              bool ambiguous = false);
  bool accepted() const {
    return consistent >= 4 && consistent * 2 >= tested && !conflicts;
  }
};
Matrix3 Heading(double yaw);
double Yaw(const Matrix3& rotation);
CameraPose GravityAlignment(const CameraPose& target, const CameraPose& source);
int GravityHypotheses(const Correspondence& a, const Correspondence& b,
                      const Vector3& origin_a, const Vector3& origin_b,
                      CameraPose (&solutions)[2]);
std::optional<Fix> VerifyPose(const CameraModel& camera,
                              const Matrix3& local_rotation,
                              const std::vector<Correspondence>& matches);

enum class RecoveryMode { kFull, kFast };

class LighterGlue {
 public:
  explicit LighterGlue(const std::filesystem::path& path);
  ~LighterGlue();
  std::vector<cv::DMatch> Match(const CameraModel& camera,
                                const Features& query, const PlaceMap& map,
                                const Place& place,
                                RecoveryMode mode = RecoveryMode::kFull);

 private:
  struct Network;
  std::unique_ptr<Network> network_;
};

// A miss is evidence against a competing place only if it was possible to
// see the region and even partial geometric support for it is absent.
struct ProjectionSupport {
  bool covered = false, consistent = false;
  std::vector<uint32_t> aligned;
  bool pose = false, strong = false;
};

class PlaceIndex {
 public:
  // The immutable map must outlive the index.
  explicit PlaceIndex(const PlaceMap& map);
  ~PlaceIndex();
  Verification Search(const CameraModel& camera, const Features& query,
                      const Matrix3& local_rotation,
                      const std::optional<CameraPose>& predicted = {},
                      LighterGlue* recovery = nullptr,
                      std::vector<Correspondence>* evidence = nullptr,
                      RecoveryMode mode = RecoveryMode::kFull,
                      std::vector<SubmapHit>* submap = nullptr);
  Verification Track(const CameraModel& camera, const Features& query,
                     const Matrix3& local_rotation, const CameraPose& predicted,
                     ProjectionSupport* support = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Extra checks for a *candidate* archive. Never turn a multi-valued
// measurement into a constraint, a positive validation or an online fix.
struct CheckView {
  CameraPose local, expected;
  Features features;
};
bool IsolatedAmbiguity(PlaceIndex& index, const CameraModel& camera,
                       const Verification& center, const CameraPose& local,
                       const CameraPose& expected, const CheckView& before,
                       const CheckView& after);

// Retain competing places on the search worker until later views distinguish
// them. A projected hit alone must never break a tie between repeated rooms.
class AmbiguityGuard {
 public:
  bool active(uint64_t segment) const {
    return competing_.has_value() && segment == segment_;
  }
  void Check(const PlaceIndex& index, const CameraModel& camera,
             const Features& features, uint64_t segment, int64_t stamp,
             const CameraPose& oc, Verification& result,
             const std::optional<CameraPose>& tracking = {});
  bool checking_tracks(uint64_t segment) const {
    return active(segment) && continuity_.has_value();
  }

 private:
  struct Conflict {
    CameraPose oc, first, second;
  };
  struct Evidence {
    CameraPose oc, mo;
    int64_t first, last;
    int count;
  };
  uint64_t segment_ = 0;
  std::optional<Conflict> competing_;
  std::optional<Evidence> distinguishing_;
  // Only armed by a recent, independently confirmed trajectory. A
  // candidate must keep matching the same landmarks while moving.
  struct Continuity {
    CameraPose alignment;
    int64_t last = 0;
    int count = 0;
    std::vector<uint32_t> primary, rival;
  };
  std::optional<Continuity> continuity_;
  bool CheckTracks(const PlaceIndex& index, const CameraModel& camera,
                   const Features& features, const CameraPose& oc,
                   int64_t stamp, const Verification& hit,
                   const ProjectionSupport& rival);
};

// All input origins are in the same continuous VI odometry segment. The newest
// exposure validates an alignment independently of the preceding four views.
class SequenceRecovery {
 public:
  void Resolve(const CameraModel& camera, uint64_t segment, int64_t stamp,
               const CameraPose& oc, std::vector<Correspondence> points,
               Verification& result);
  std::optional<Fix> Observe(const CameraModel& camera, uint64_t segment,
                             int64_t stamp, const CameraPose& oc,
                             std::vector<Correspondence> points);

 private:
  struct Exposure {
    int64_t stamp;
    CameraPose oc;
    std::vector<Correspondence> points;
  };
  std::vector<Exposure> views_;
  uint64_t segment_ = 0;
};

struct Anchor {
  int frame;
  int64_t stamp;
  CameraPose odom_from_camera;
  Fix fix;
};

struct MotionSample {
  int64_t stamp;
  Vector3 centre;
};

struct MotionAudit {
  size_t pairs = 0;
  double odom_metres = 0., map_metres = 0., worst_block_error = 0.;
  double worst_baseline_metres = 0., worst_baseline_ratio = 0.;
  bool accepted() const;
};
MotionAudit AuditMotion(const std::vector<StereoFrame>& frames,
                        const std::vector<MotionSample>& odometry);

// A healthy low-frequency query can take a full period plus dispatch time.
// This affects the tracking label only. The drift and expiry limits stay fixed.
inline int64_t CoastAfter(int64_t period_ns) {
  return std::max<int64_t>(750000000, period_ns + period_ns / 2);
}

std::optional<ViMapSolution> Register(
    const std::vector<StereoFrame>& frames, const std::vector<Anchor>& anchors,
    const std::function<void()>& checkpoint = {}, bool* used_odom = nullptr);
std::optional<PlaceMap> Merge(const PlaceMap& base, const PlaceMap& fresh,
                              const std::function<void()>& checkpoint = {});

class Fusion {
 public:
  explicit Fusion(const CameraModel& camera, int64_t period_ns = 250000000)
      : camera_(camera), coast_after_(CoastAfter(period_ns)) {}
  // Consume asynchronous results at their original exposure, in order.
  bool Observe(Anchor observation);
  void ResetSegment();
  void CancelPending();
  PriorMapPose Estimate(int64_t stamp, const CameraPose& odom_from_body) const;
  const std::vector<Anchor>& confirmed() const { return confirmed_; }
  // Reporting spans resets. Only the current segment can constrain a commit.
  size_t total_confirmed() const {
    return previous_confirmed_ + confirmed_.size();
  }
  bool ConfirmingChange() const { return proposed_.has_value(); }
  size_t linked_corrections() const { return linked_corrections_; }

 private:
  bool Alive(int64_t stamp, const Vector3& centre) const;
  bool ConfirmChange(const Anchor& observation);
  CameraPose Fit(bool current_only) const;
  size_t linked_corrections_ = 0;
  const CameraModel& camera_;
  const int64_t coast_after_;
  std::vector<Anchor> recent_, confirmed_;
  size_t previous_confirmed_ = 0;
  std::optional<CameraPose> map_from_odom_;
  struct ProposedChange {
    int64_t stamp;
    CameraPose transform;
  };
  std::optional<ProposedChange> proposed_;
  uint64_t epoch_ = 0;
  std::optional<int64_t> latest_;
};
class FeatureExtractor {
 public:
  explicit FeatureExtractor(const std::filesystem::path& model,
                            const std::filesystem::path& retrieval_model = {});
  ~FeatureExtractor();
  uint64_t signature() const { return signature_; }
  uint64_t retrieval_signature() const { return retrieval_signature_; }
  Features Extract(const cv::Mat& gray, const cv::Mat& mask);
  Features ExtractLocal(const cv::Mat& gray, const cv::Mat& mask);
  void Embed(const cv::Mat& gray, Features& result);

 private:
  struct Network;
  struct ImageNetwork;
  std::unique_ptr<Network> network_;
  std::unique_ptr<ImageNetwork> retrieval_;
  cv::Ptr<cv::ORB> orb_;
  uint64_t signature_ = 0;
  uint64_t retrieval_signature_ = 0;
};

// A non-cryptographic fingerprint for detecting accidental changes on disk.
inline uint64_t Fingerprint(const void* input, size_t size,
                            uint64_t value = 14695981039346656037ULL) {
  const auto* bytes = static_cast<const unsigned char*>(input);
  for (size_t i = 0; i < size; ++i)
    value = (value ^ bytes[i]) * 1099511628211ULL;
  return value;
}

}  // namespace keyframe::prior
