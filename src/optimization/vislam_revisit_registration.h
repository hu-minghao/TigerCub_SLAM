#ifndef TIGER_VSLAM_VISLAM_REVISIT_REGISTRATION_H_
#define TIGER_VSLAM_VISLAM_REVISIT_REGISTRATION_H_

#include <array>
#include <deque>
#include <functional>
#include <optional>

#include "vislam_wide_revisit.h"

namespace keyframe::inertial {

// In a gravity-aligned VI map, translating all active poses and landmarks
// leaves every local pixel and preintegration residual unchanged. Estimate
// this translation in a separate frame so that fixed-map factors and the
// boundary states remain in the same coordinates throughout the solve.
class RevisitRegistration {
 public:
  struct View {
    int id;
    int64_t stamp;
    CameraPose camera_from_map;
  };
  struct Proposal {
    View host, target;
    Vector3 correction;
    std::vector<int> landmarks;
    bool rechecked = false;
  };
  bool Ready(int64_t stamp) const;
  bool Add(Proposal proposal);
  std::optional<Vector3> SearchSeed(const View& next) const;
  // A single fresh proposal can only guide a separate remeasurement.
  // That trial must confirm three independent pairs from scratch.
  std::optional<Vector3> RecheckSeed(int64_t since) const;
  RevisitRegistration WithoutProposals() const;
  void Refit(const std::vector<StereoFrame>& local);
  void Advance(double dt);
  // Publication is paced by exposures, independently of the solver.
  void InstallTarget(const RevisitRegistration& fit) {
    origin_ = fit.origin_;
    confirmations_ = fit.confirmations_;
    support_ = fit.support_;
  }
  const Vector3& Origin() const { return origin_; }
  const Vector3& Applied() const { return applied_; }
  size_t Confirmations() const { return confirmations_; }
  size_t Support() const { return support_; }

 private:
  struct Anchor {
    int id;
    Vector3 center;
  };
  std::deque<Proposal> recent_;
  std::array<Anchor, 3> anchors_{};
  std::optional<int64_t> last_;
  size_t confirmations_ = 0, support_ = 0;
  double refit_limit_ = kDirectRevisitM;
  Vector3 origin_ = Vector3::Zero(), applied_ = Vector3::Zero();
};

// Keep compact geometry at the retiring boundary. Use the existing
// bounded image cache only for the few pairs selected by overlap.
class WideHistory {
 public:
  using Load = std::function<cv::Mat(int)>;
  void Update(const ViewProjection& camera, cv::Size size,
              const std::vector<StereoFrame>& local,
              const std::vector<Landmark>& points, const std::vector<int>& ids,
              const Load& load, const std::function<void()>& checkpoint);
  RevisitRegistration registration;

 private:
  struct Host {
    RevisitRegistration::View view;
    std::vector<Observation> pixels;
    std::vector<Landmark> points;
    std::vector<int> ids;
  };
  void Remember(const ViewProjection& camera,
                const std::vector<StereoFrame>& local,
                const std::vector<Landmark>& points,
                const std::vector<int>& ids);
  bool Search(const ViewProjection& camera, cv::Size size,
              const StereoFrame& target, const Load& load,
              const std::function<void()>& checkpoint,
              RevisitRegistration& gauge,
              const Vector3* guide = nullptr) const;
  std::deque<Host> hosts_;
};
}  // namespace keyframe::inertial
#endif
