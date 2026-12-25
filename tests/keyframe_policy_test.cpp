#include "tiger_vslam/keyframe_policy.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "tiger_vslam/stereo_model_context.h"

namespace {
using namespace keyframe;
void Check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
bool Has(const KeyframeDemand& demand, KeyframeReason reason) {
  return (demand.reasons & static_cast<uint32_t>(reason)) != 0;
}
TrackingResult Healthy(int id = 2) {
  TrackingResult result;
  result.frame.id = id;
  result.frame.timestamp = 1000000000;
  result.frame.observations.resize(250);
  for (int i = 0; i < 250; ++i)
    result.frame.observations[i] = {i, {320, 240}, 302, 240};
  result.quality.final_observations = 250;
  result.quality.stereo_observations = 80;
  result.quality.occupied_cells = 4;
  result.pose_valid = true;
  result.state = TrackingState::kTracking;
  return result;
}
void InitialLostAndUrgency() {
  KeyframePolicy policy({350, 350, 320, 240, .1});
  StereoFrame last;
  last.timestamp = 1000000000;
  auto result = Healthy();
  Check(!policy.Evaluate(result, &last, 5, {}, false, {}).requested,
        "healthy boundary support must not request a keyframe");
  result.state = TrackingState::kInitializing;
  result.pose_valid = false;
  auto demand = policy.Evaluate(result, nullptr, 5, {}, false, {});
  Check(demand.requested && demand.urgent &&
            Has(demand, KeyframeReason::kInitial),
        "pending initialization must request the initial keyframe");
  for (bool valid : {false, true}) {
    result.state = TrackingState::kLost;
    result.pose_valid = valid;
    Check(!policy.Evaluate(result, nullptr, 5, {}, false, {}).requested &&
              !policy.Evaluate(result, &last, 5, {}, false, {}).requested &&
              !policy.NeedsNearProbe(result, &last, {}, 1200),
          "Lost must neither request a keyframe nor probe seeds");
  }
  result = Healthy();
  result.pose_valid = false;
  Check(!policy.Evaluate(result, &last, 5, {}, false, {}).requested,
        "ordinary invalid poses must not request keyframes");
  result = Healthy(1);
  result.frame.observations.resize(249);
  demand = policy.Evaluate(result, &last, 5, {}, false, {});
  Check(demand.requested && demand.urgent &&
            Has(demand, KeyframeReason::kLowSupport),
        "249 final observations must request urgently before two frames");
  KeyframePolicy capped({350, 350, 320, 240, .1}, {}, 200);
  result.frame.observations.resize(133);
  Check(!Has(capped.Evaluate(result, &last, 5, {}, false, {}),
             KeyframeReason::kLowSupport),
        "A capped frontend must be able to track between keyframes");
  result.frame.observations.resize(132);
  Check(Has(capped.Evaluate(result, &last, 5, {}, false, {}),
            KeyframeReason::kLowSupport),
        "A capped frontend must still request at its low-support boundary");
  result = Healthy(1);
  result.quality.final_observations = 249;
  Check(!policy.Evaluate(result, &last, 5, {}, false, {}).requested,
        "stale diagnostic count must not override actual frame support");
  result.state = TrackingState::kDegraded;
  demand = policy.Evaluate(result, &last, 5, {}, false, {});
  Check(demand.requested && demand.urgent &&
            Has(demand, KeyframeReason::kDegraded),
        "degraded tracking must request urgently");
  result = Healthy(1);
  result.relocalized = true;
  demand = policy.Evaluate(result, &last, 5, {}, false, {});
  Check(demand.requested && demand.urgent &&
            Has(demand, KeyframeReason::kRelocalized),
        "relocalization must request urgently");
}
void EvidenceBoundariesAndFrameGate() {
  KeyframePolicy policy({350, 350, 320, 240, .1});
  StereoFrame last;
  last.timestamp = 1000000000;
  auto evaluate = [&](TrackingResult result) {
    return policy.Evaluate(result, &last, 5, {}, false, {});
  };
  auto result = Healthy(4);
  Check(!evaluate(result).requested,
        "frame gap must wait for configured boundary");
  result.frame.id = 5;
  Check(Has(evaluate(result), KeyframeReason::kFrameGap),
        "configured frame gap must trigger at equality");
  result = Healthy(1);
  Check(policy.Evaluate(result, &last, 1, {}, false, {}).requested,
        "legacy configured gap of one must bypass the new-evidence gate");
  for (auto reason :
       {KeyframeReason::kMotion, KeyframeReason::kElapsed,
        KeyframeReason::kLowCoverage, KeyframeReason::kLowStereo}) {
    result = Healthy(1);
    if (reason == KeyframeReason::kMotion)
      result.frame.pose.translation.x() = .15;
    if (reason == KeyframeReason::kElapsed) result.frame.timestamp += 500000000;
    if (reason == KeyframeReason::kLowCoverage)
      result.quality.occupied_cells = 3;
    if (reason == KeyframeReason::kLowStereo)
      result.quality.stereo_observations = 79;
    Check(!evaluate(result).requested,
          "new evidence must wait at least two frames");
    result.frame.id = 2;
    const auto demand = evaluate(result);
    Check(demand.requested && !demand.urgent && Has(demand, reason),
          "new evidence must trigger after two frames");
  }
  result = Healthy();
  result.frame.pose.translation.x() = .149999;
  Check(!evaluate(result).requested, "translation below .15m must not trigger");
  result.frame.pose.translation.x() = .15;
  Check(Has(evaluate(result), KeyframeReason::kMotion),
        ".15m translation must trigger");
  result = Healthy();
  result.frame.pose.rotation =
      Eigen::AngleAxisd(.119999, Vector3::UnitY()).toRotationMatrix();
  Check(!evaluate(result).requested, "rotation below .12rad must not trigger");
  result.frame.pose.rotation =
      Eigen::AngleAxisd(.12, Vector3::UnitY()).toRotationMatrix();
  Check(Has(evaluate(result), KeyframeReason::kMotion),
        ".12rad rotation must trigger");
  result = Healthy();
  result.frame.timestamp += 499999999;
  Check(!evaluate(result).requested, "elapsed below .5s must not trigger");
  ++result.frame.timestamp;
  Check(evaluate(result).elapsed_seconds == .5 &&
            Has(evaluate(result), KeyframeReason::kElapsed),
        ".5s elapsed must trigger");
  last.timestamp = 1700000000000000000;
  result.frame.timestamp = last.timestamp + 499999999;
  Check(!evaluate(result).requested,
        "nanosecond timestamps must preserve the sub-.5s boundary at epoch "
        "scale");
  ++result.frame.timestamp;
  Check(Has(evaluate(result), KeyframeReason::kElapsed),
        "epoch scale .5s elapsed must still trigger");
}
void MatchedGlobalIdParallax() {
  KeyframePolicy policy({350, 350, 320, 240, .1});
  StereoFrame last;
  last.timestamp = 1000000000;
  last.observations = {{71, {100, 100}, -1},
                       {4, {200, 100}, -1},
                       {99, {300, 100}, -1},
                       {-1, {0, 0}, -1}};
  auto result = Healthy();
  result.frame.observations = {{99, {312, 100}, -1},
                               {71, {111, 100}, -1},
                               {1001, {600, 400}, -1},
                               {4, {212, 100}, -1},
                               {-1, {500, 400}, -1}};
  result.frame.observations.resize(250);
  auto demand = policy.Evaluate(result, &last, 5, {}, false, {});
  Check(
      demand.requested && demand.parallax == 12 &&
          Has(demand, KeyframeReason::kParallax),
      "median must match stable global IDs and exclude unmatched/negative IDs");
  result.frame.observations.resize(250);
  result.frame.observations[2].point = 2001;
  result.frame.observations[3].pixel.x = 211;
  Check(!policy.Evaluate(result, &last, 5, {}, false, {}).requested,
        "median below 12px must not request");
  result.frame.observations[3].pixel.x = 212;
  result.frame.id = 1;
  Check(!policy.Evaluate(result, &last, 5, {}, false, {}).requested,
        "parallax must obey two-frame gate");
}

void MonocularAdaptiveInterval() {
  KeyframePolicy policy({350, 350, 320, 240, 0}, {}, 250, true);
  const auto previous = Healthy(0).frame;
  const auto evaluate = [&](TrackingResult current, int gap = 5) {
    current.frame.timestamp =
        previous.timestamp + 50000000LL * current.frame.id;
    return policy.Evaluate(current, &previous, gap, {}, false, {});
  };

  auto fast = Healthy(4);
  for (auto& observation : fast.frame.observations) observation.pixel.x += 30;
  Check(Has(evaluate(fast), KeyframeReason::kParallax),
        "rapid image motion must shorten the monocular interval");
  fast.frame.id = 2;
  Check(!evaluate(fast).requested,
        "healthy rapid tracking should not admit keyframes at the hard floor");
  fast.frame.id = 1;
  Check(!evaluate(fast).requested && evaluate(fast, 1).requested,
        "adaptive motion must retain the minimum frame separation");

  auto scarce = Healthy(2);
  scarce.frame.observations.resize(110);
  Check(Has(evaluate(scarce), KeyframeReason::kLowSupport),
        "falling support must request an earlier monocular keyframe");
  scarce.frame.observations.resize(29);
  const auto urgent = evaluate(scarce);
  Check(urgent.requested && urgent.urgent && Has(urgent, KeyframeReason::kLowSupport),
        "a valid sparse cohort must trigger mapping before losing support");
  scarce.frame.observations.resize(14);
  Check(!evaluate(scarce).requested,
        "insufficient pose support must not bypass the covisibility gate");

  auto turn = Healthy(4);
  turn.frame.pose.rotation =
      Eigen::AngleAxisd(.17, Vector3::UnitY()).toRotationMatrix();
  Check(Has(evaluate(turn), KeyframeReason::kMotion),
        "a rapid turn must shorten the monocular interval");

  Check(!evaluate(Healthy(14)).requested &&
            Has(evaluate(Healthy(15)), KeyframeReason::kFrameGap),
        "slow tracking should wait for the periodic keyframe");
  auto slow = Healthy(30);
  for (auto& observation : slow.frame.observations) observation.pixel.x += 26;
  Check(!evaluate(slow, 20).requested,
        "slow motion should extend the minimum beyond the nominal gap");
  slow.frame.id = 40;
  Check(Has(evaluate(slow, 20), KeyframeReason::kParallax),
        "slow motion should still propose after the expanded minimum");
  auto slower_camera = Healthy(6);
  slower_camera.frame.timestamp = previous.timestamp + 622000000;
  Check(Has(policy.Evaluate(slower_camera, &previous, 5, {}, false, {}),
            KeyframeReason::kFrameGap),
        "a lower capture rate must not postpone mapping for fifteen frames");
  fast.frame.id = 4;
  for (auto& observation : fast.frame.observations) observation.point += 1000;
  Check(!evaluate(fast).requested,
        "unmatched observations must not count as motion evidence");
}
void NearSupplyAndResources() {
  KeyframePolicy policy({350, 350, 320, 240, .1});
  StereoFrame last;
  last.timestamp = 1000000000;
  auto result = Healthy(1);
  result.frame.observations.assign(99, {0, {320, 240}, 302, 240});
  result.frame.observations.resize(250);
  const auto evaluated = policy.Evaluate(result, &last, 5, {}, false, {});
  Check(!policy.NeedsNearProbe(result, &last, evaluated, 320) &&
            policy.NeedsNearProbe(result, &last, evaluated, 321),
        "A probe can only trigger with capacity for more than 70 new seeds");
  std::vector<StereoSeed> seeds(71);
  for (auto& seed : seeds) seed.position = Vector3(0, 0, 2);
  auto demand = policy.Evaluate(result, &last, 5, seeds, true, {});
  Check(demand.requested && !demand.urgent && demand.tracked_near == 99 &&
            demand.added_near == 71 && Has(demand, KeyframeReason::kNearSupply),
        "99/71 near supply preserves legacy insertion even at one frame");
  Check(!policy.Evaluate(result, &last, 5, seeds, false, {}).requested,
        "unprobed seed argument must not claim near evidence");
  seeds.pop_back();
  Check(!policy.Evaluate(result, &last, 5, seeds, true, {}).requested,
        "70 additions must not trigger near demand");
  result.frame.observations[99] = {0, {320, 240}, 302, 240};
  Check(!policy.NeedsNearProbe(result, &last,
                               policy.Evaluate(result, &last, 5, {}, false, {}),
                               1200),
        "100 tracked near must skip probe");
  result.frame.observations.resize(249);
  Check(!policy.NeedsNearProbe(result, &last,
                               policy.Evaluate(result, &last, 5, {}, false, {}),
                               1200),
        "existing demand must skip near probe");
  BackendResources resources;
  resources.optimization_busy = true;
  resources.pending = 10;
  demand = policy.Evaluate(result, &last, 5, {}, false, resources);
  Check(demand.requested && demand.urgent,
        "busy BA must not suppress mapping demand");
  resources.mapping_available = false;
  Check(policy.Evaluate(result, &last, 5, {}, false, resources).requested,
        "admission availability belongs to backend, not demand policy");
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<Observation> observations{{0, {320, 240}, 310, 240},
                                        {1, {320, 240}, 309, 240},
                                        {2, {320, 240}, -1},
                                        {3, {320, 240}, nan}};
  Check(policy.CountNear(observations) == 1,
        "near depth excludes equality, mono and NaN");
  seeds.resize(4);
  seeds[0].position = Vector3(0, 0, 3.5);
  seeds[1].position = Vector3(0, 0, 3.49);
  seeds[2].position = Vector3(0, 0, -1);
  seeds[3].position = Vector3(0, 0, std::numeric_limits<double>::quiet_NaN());
  Check(policy.CountNear(seeds) == 1,
        "rectified seeds use positive left depth and strict boundary");
}
void FisheyeViSpacing() {
  CameraCalibration kb{CameraProjection::kKannalaBrandt4, 640, 480,
                       {350, 350, 320, 240}, {0, 0, 0, 0}};
  Eigen::Matrix4d left = Eigen::Matrix4d::Identity(), right = left;
  right(0, 3) = .1;
  auto context = std::make_shared<StereoModelContext>(kb, kb, left, right);
  KeyframePolicy vi({}, context, 100, false, true);
  KeyframePolicy visual({}, context, 100);
  auto last = Healthy(0).frame;
  auto tracked = Healthy(1);
  tracked.frame.timestamp = last.timestamp + 50000000;
  tracked.frame.observations.resize(55);
  tracked.quality.final_observations = 55;
  tracked.quality.stereo_observations = 45;
  tracked.quality.inlier_ratio = .8;
  tracked.quality.normalized_rmse = 1.;
  tracked.quality.mahalanobis_p95 = 2.;
  tracked.state = TrackingState::kDegraded;
  tracked.work.truncated = true;
  const auto demand = [&] {
    return vi.Evaluate(tracked, &last, 5, {}, false, {});
  };
  Check(!demand().requested && !vi.NeedsNearProbe(tracked, &last, demand(), 160),
        "Adjacent budget-only degradation must not launch a seed search");
  Check(visual.Evaluate(tracked, &last, 5, {}, false, {}).urgent,
        "VI spacing must not affect visual keyframe promotion");
  KeyframePolicy pinhole({350, 350, 320, 240, .1}, {}, 250, false, true);
  Check(!pinhole.Evaluate(tracked, &last, 5, {}, false, {}).requested,
        "Pinhole VI must not map the same low-baseline pair twice");
  Check(KeyframePolicy({350, 350, 320, 240, .1}, {}, 250)
            .Evaluate(tracked, &last, 5, {}, false, {}).urgent,
        "Pure stereo must retain its support threshold");
  tracked.frame.timestamp += 50000000;
  Check(Has(demand(), KeyframeReason::kLowSupport),
        "A slower camera must still replenish moderate support");
  tracked.frame.timestamp -= 50000000;
  tracked.quality.inlier_ratio = .3;
  Check(Has(demand(), KeyframeReason::kDegraded),
        "Snapshot truncation must not hide true degradation");
  tracked.quality.inlier_ratio = .8;
  tracked.relocalized = true;
  Check(Has(demand(), KeyframeReason::kRelocalized),
        "Relocalization must bypass the spacing rule");
  tracked.relocalized = false;
  tracked.frame.observations.resize(39);
  Check(pinhole.Evaluate(tracked, &last, 5, {}, false, {}).urgent,
        "Pinhole VI delayed a genuine support shortage");
  Check(Has(demand(), KeyframeReason::kLowSupport) && demand().urgent,
        "Weak stereo must retain immediate promotion");
}

void RawNearUsesPhysicalRange() {
  CameraCalibration c{
      CameraProjection::kPinhole, 640, 480, {350, 350, 320, 240}, {}};
  Eigen::Matrix4d left = Eigen::Matrix4d::Identity(), right = left;
  right(0, 3) = .1;
  right(1, 3) = .05;
  auto context = std::make_shared<StereoModelContext>(c, c, left, right);
  KeyframePolicy policy(Camera{}, context);
  std::vector<StereoSeed> seeds(4);
  seeds[0].position = Vector3(0, 0, 3.9);
  seeds[1].position = Vector3(3, 0, 3.8);
  seeds[2].position = Vector3(0, 0, -2);
  seeds[3].position = Vector3::Zero();
  Check(policy.CountNear(seeds) == 2,
        "raw seeds use physical range, retain rear rays and reject zero "
        "positions");
  Eigen::Vector2d l, r;
  Check(context->rig().ProjectLeft(Vector3(.1, .1, 2), l) &&
            context->rig().ProjectRight(Vector3(.1, .1, 2), r),
        "raw near fixture projection");
  std::vector<Observation> observations{
      {0,
       {static_cast<float>(l.x()), static_cast<float>(l.y())},
       static_cast<float>(r.x()),
       static_cast<float>(r.y())}};
  Check(policy.CountNear(observations) == 1,
        "raw observation near-count must use actual right v and valid context");
  observations[0].right_y = -1;
  Check(policy.CountNear(observations) == 0,
        "raw near-count must reject missing right v");
}
}  // namespace
int main() {
  try {
    InitialLostAndUrgency();
    EvidenceBoundariesAndFrameGate();
    MatchedGlobalIdParallax();
    MonocularAdaptiveInterval();
    NearSupplyAndResources();
    FisheyeViSpacing();
    RawNearUsesPhysicalRange();
    KeyframePolicy mono({350, 350, 320, 240, 0}, {}, 250, true);
    auto current = Healthy(18);
    StereoFrame previous = Healthy(0).frame;
    Check(!mono.Evaluate(current, &previous, 10, {}, false, {}).requested &&
              Has(mono.Evaluate(current, &previous, 5, {}, false, {}),
                  KeyframeReason::kFrameGap),
          "monocular keyframe interval must follow the configured gap");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
