#include <atomic>
#include <climits>
#include <iostream>
#include <limits>
#include <thread>

#include "tiger_vslam/local_map_snapshot.h"

namespace {
using namespace keyframe;
void Check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
template <class F>
void Reject(F&& call) {
  bool rejected = false;
  try {
    call();
  } catch (const std::exception&) {
    rejected = true;
  }
  Check(rejected, "invalid snapshot input accepted");
}
struct Fixture {
  Camera camera{200, 200, 320, 240, .2};
  SessionId session = NewObservationSession();
  std::shared_ptr<const StereoObservationGeometry> geometry;
  std::shared_ptr<const StereoFactorFactory> factory;
  LocalMapToken token;
  std::vector<StereoFrame> frames;
  std::vector<Landmark> points;
  std::vector<int> keyframes;
  Fixture(int count = 4, int observations = 40) {
    auto model = std::make_shared<StereoModelContext>(camera, 640, 480);
    ImageGeometrySpec left;
    left.camera_id = 2;
    left.domain = MeasurementDomain::kRectifiedPixel;
    left.source_model = left.working_model =
        MakeCameraModel(model->rig().left().calibration());
    left.calibration_version = left.working_calibration_version =
        model->fingerprint();
    left.processing_version = "snapshot-test";
    auto right = left;
    right.camera_id = 3;
    right.source_camera_id = 1;
    geometry = std::make_shared<StereoObservationGeometry>(
        camera, model, model, ImageGeometry(left), ImageGeometry(right));
    factory = std::make_shared<StereoFactorFactory>(camera, geometry, session);
    token.session = session;
    token.calibration_version = geometry->left().workingCalibrationVersion();
    token.noise_version = factory->noise()->version();
    points.resize(observations + 1);
    for (size_t i = 0; i < points.size(); ++i)
      points[i].position = Vector3(i * .01, 0, 5);
    ObservationPublisher publisher(session, geometry, factory->noise());
    for (int id = 0; id < count; ++id) {
      StereoFrame frame;
      frame.id = id;
      frame.timestamp = 1000 + id;
      frame.pose.translation.x() = id;
      frame.keyframe = true;
      for (int p = 0; p < observations; ++p) {
        const float x = 80 + (p % 4) * 150, y = 60 + (p / 4 % 4) * 110;
        frame.observations.push_back({p, {x, y}, x - 8, y});
      }
      publisher.Stamp(frame);
      frames.push_back(std::move(frame));
      keyframes.push_back(id);
    }
    if (count) {
      token.reference_frame = count - 1;
      token.reference_timestamp = 999 + count;
    }
  }
  LocalMapReadView Read() const { return {frames, points, keyframes}; }
};
// Dense-slot lookup or allocation proportional to the largest ID breaks this.
void SparseOwnedValuesAndValidation() {
  Fixture f(0);
  StereoFrame frame;
  frame.id = INT_MAX - 1;
  frame.timestamp = 44;
  f.token.reference_frame = frame.id;
  f.token.reference_timestamp = 44;
  SnapshotStatistics supplied;
  supplied.frames_retained = supplied.points_retained = 999;
  auto snapshot = LocalMapSnapshot::Create(
      f.token, {frame}, {{INT_MAX, Vector3(1, 2, 3), -1}}, supplied);
  Check(snapshot->FindFrame(frame.id) && !snapshot->FindFrame(0) &&
            snapshot->Point(INT_MAX).isApprox(Vector3(1, 2, 3)) &&
            snapshot->CanonicalPoint(INT_MAX) == INT_MAX &&
            !snapshot->FindPoint(7),
        "sparse IDs changed");
  Check(snapshot->statistics().frames_retained == 1 &&
            snapshot->statistics().points_retained == 1,
        "retained counts trusted caller");
  Reject([&] { snapshot->Point(0); });
  Reject([&] { snapshot->CanonicalPoint(0); });
  Reject([&] { LocalMapSnapshot::Create(f.token, {frame, frame}, {}, {}); });
  Reject([&] {
    LocalMapSnapshot::Create(f.token, {frame}, {{4, Vector3::Zero(), 5}}, {});
  });
  Reject([&] {
    LocalMapSnapshot::Create(
        f.token, {frame}, {{4, Vector3::Zero(), -1}, {4, Vector3::Ones(), -1}},
        {});
  });
  Reject([&] {
    LocalMapSnapshot::Create(
        f.token, {frame},
        {{4, Vector3::Constant(std::numeric_limits<double>::infinity()), -1}},
        {});
  });
  Reject([&] {
    LocalMapSnapshot::Create(f.token, {frame},
                             {{4, Vector3::Zero(), 5}, {5, Vector3::Ones(), 5}},
                             {});
  });
  auto bad = f.token;
  bad.session = 0;
  Reject([&] { LocalMapSnapshot::Create(bad, {frame}, {}, {}); });
  frame.pose.translation.x() = std::numeric_limits<double>::quiet_NaN();
  Reject([&] { LocalMapSnapshot::Create(f.token, {frame}, {}, {}); });
}
// Current canonical geometry must win over an alias slot left behind by BA.
void AliasesAndOwnerIsolation() {
  Fixture f;
  f.points[0].position = Vector3(9, 8, 7);
  f.points[40].position = Vector3(-5, -4, -3);
  auto canonical = [](int id) { return id == 40 ? 0 : id; };
  f.frames.back().observations.front().point = 40;
  auto snapshot =
      BuildLocalMapSnapshot(f.Read(), f.token, {}, {}, *f.factory, canonical);
  Check(snapshot->CanonicalPoint(40) == 0 &&
            snapshot->Point(40).isApprox(Vector3(9, 8, 7)) &&
            snapshot->Point(0).isApprox(Vector3(9, 8, 7)),
        "alias captured stale raw position");
  LocalMappingBackend owner(f.camera, StereoConfig{}, f.session, f.factory);
  owner.Import(f.frames, f.points, f.keyframes);
  auto old = BuildLocalMapSnapshot(owner.Read(), owner.CurrentToken(), {}, {},
                                   *f.factory, canonical);
  owner.ApplyLegacyUpdate("geometry", [](LocalMapWriteView map) {
    map.points[0].position.x() = 77;
    return true;
  });
  auto fresh = BuildLocalMapSnapshot(owner.Read(), owner.CurrentToken(), {}, {},
                                     *f.factory, canonical);
  Check(old->token().revision + 1 == fresh->token().revision &&
            old->token().geometry_generation + 1 ==
                fresh->token().geometry_generation &&
            fresh->Point(40).x() == 77,
        "geometry token did not advance");
  owner.ApplyLegacyUpdate("global geometry swap", [](LocalMapWriteView map) {
    std::vector<Landmark> replacement(map.points.size());
    for (auto& point : replacement) point.position = Vector3(100, 2, 5);
    map.points.swap(replacement);
    return true;
  });
  Check(
      fresh->Point(40).x() == 77 && owner.Read().points[0].position.x() == 100,
      "published snapshot changed after owner geometry swap");
  std::atomic<bool> readable{false};
  std::thread reader([&] {
    readable = old->Point(40).isApprox(Vector3(9, 8, 7)) &&
               old->FindFrame(3)->pose.translation.x() == 3;
  });
  reader.join();
  f.points.clear();
  f.frames.clear();
  f.keyframes.clear();
  Check(readable && snapshot->Point(40).x() == 9 && snapshot->FindFrame(3),
        "owned snapshot changed after owner write/swap");
}
// Chronological poses cannot depend on insertion order or optional host order.
void PreviousPosesAndBootstrap() {
  Fixture empty(0);
  Check(BuildLocalMapSnapshot(empty.Read(), empty.token, {}, {}, *empty.factory)
            ->frames()
            .empty(),
        "empty bootstrap rejected");
  Fixture f;
  TrackingBudget budget;
  budget.max_frames = 2;
  auto snapshot = BuildLocalMapSnapshot(f.Read(), f.token, {{0, 1}, {}}, budget,
                                        *f.factory);
  Check(snapshot->frames().size() == 2 && snapshot->frames()[0].id == 2 &&
            snapshot->frames()[1].id == 3 &&
            snapshot->FindFrame(2)->pose.translation.x() == 2,
        "previous two chronological poses displaced");
  auto a = f.frames[2], b = f.frames[3];
  a.observations.clear();
  b.observations.clear();
  auto reordered = LocalMapSnapshot::Create(f.token, {b, a}, {}, {});
  Check(reordered->FindFrame(2)->pose.translation.x() == 2 &&
            reordered->FindFrame(3)->pose.translation.x() == 3,
        "selected frame lookup assumes vector order");
  std::swap(f.frames[0], f.frames[3]);
  Reject([&] { BuildLocalMapSnapshot(f.Read(), f.token, {}, {}, *f.factory); });
  Fixture priority(4, 80);
  priority.frames[2].observations.resize(30);
  auto& current = priority.frames[3].observations;
  current.erase(current.begin(), current.begin() + 40);
  current.resize(30);
  budget.max_points = 30;
  budget.max_observations = 30;
  auto selected = BuildLocalMapSnapshot(priority.Read(), priority.token, {},
                                        budget, *priority.factory);
  Check(selected->FindFrame(2) &&
            selected->FindFrame(2)->observations.empty() &&
            selected->FindFrame(3)->observations.size() == 30 &&
            selected->FindPoint(40) && !selected->FindPoint(0),
        "prior frame displaced reference observation points");
}
// Excluding history outside the recent window is selection, not lost work.
void HealthyHistoryWindow() {
  Fixture f(8, 40);
  TrackingBudget budget;
  budget.max_frames = 3;
  auto snapshot =
      BuildLocalMapSnapshot(f.Read(), f.token, {}, budget, *f.factory);
  Check(snapshot->frames().size() == 3 && snapshot->FindFrame(7) &&
            snapshot->FindFrame(6) && snapshot->FindFrame(5) &&
            !snapshot->FindFrame(0) &&
            snapshot->statistics().observations_dropped == 0 &&
            !snapshot->statistics().truncated,
        "normal recent history window misclassified as truncation");
}
void ProtectedBaselineAndSupport() {
  Fixture f(15, 40);
  f.frames[14].keyframe = f.frames[13].keyframe = false;
  f.keyframes.resize(13);
  TrackingBudget budget;
  budget.max_frames = 5;
  SnapshotRequirements requests;
  requests.host_frames = {12, 11};
  auto ordinary = BuildLocalMapSnapshot(f.Read(), f.token, requests, budget, *f.factory);
  Check(ordinary->FindFrame(10) && !ordinary->FindFrame(2),
        "legacy snapshot must keep the chronological tail");
  requests.summarize_keyframes = true;
  requests.baseline_frame = 2;
  requests.baseline_partner = 12;
  auto selected = BuildLocalMapSnapshot(f.Read(), f.token, requests, budget, *f.factory);
  Check(selected->frames().size() == 5 && selected->frames()[0].id == 13 &&
            selected->frames()[1].id == 14 && selected->FindFrame(12) &&
            selected->FindFrame(11) && selected->FindFrame(2) &&
            !selected->FindFrame(10) && !selected->statistics().truncated,
        "loss of baseline in a long run of recent keyframes");
  const auto* p = selected->FindPoint(0);
  Check(p && p->first_keyframe == 2 && p->last_keyframe == 12 &&
            p->first_pixel == f.frames[2].observations[0].pixel &&
            p->last_pixel == f.frames[12].observations[0].pixel,
        "temporal order or ordinary frames corrupted keyframe evidence");
  auto aliased = BuildLocalMapSnapshot(f.Read(), f.token, requests, budget, *f.factory,
                                        [](int id) { return id == 0 ? 40 : id; });
  Check(aliased->FindPoint(40)->first_keyframe == 2 &&
            aliased->FindPoint(40)->last_keyframe == 12 &&
            aliased->FindPoint(0)->first_keyframe == -1,
        "evidence must belong to the canonical landmark");
  f.frames[2].status = "imu_bridge";
  f.frames[11].status = "imu_supported";
  auto predicted = BuildLocalMapSnapshot(f.Read(), f.token, requests, budget, *f.factory);
  Check(predicted->FindPoint(0)->first_keyframe == 12 &&
            predicted->FindPoint(0)->last_keyframe == 12,
        "prediction-only or sparse IMU frames were counted as keyframe evidence");
  requests.baseline_frame = 1000;
  requests.baseline_partner = 14;
  auto stale = BuildLocalMapSnapshot(f.Read(), f.token, requests, budget, *f.factory);
  Check(stale->FindFrame(10) && !stale->statistics().truncated,
        "stale or ordinary baseline must not degrade a fresh snapshot");
  requests.baseline_frame = 2;
  budget.max_frames = 2;
  requests.host_frames.clear();
  auto tiny = BuildLocalMapSnapshot(f.Read(), f.token, requests, budget, *f.factory);
  Check(tiny->frames().size() == 2 && !tiny->statistics().truncated &&
            tiny->FindPoint(0)->first_keyframe == -1,
        "an optional baseline exceeded the mandatory pair budget");
}
// Unlimited archive scans, duplicate requests, or alias half-pairs break caps.
void BoundedSelectionAndGrid() {
  Fixture f(6, 4000);
  TrackingBudget budget;
  budget.max_frames = 3;
  budget.max_points = 30;
  budget.max_observations = 30;
  SnapshotRequirements requirements;
  requirements.host_frames.assign(20000, -1);
  requirements.host_frames.push_back(0);
  requirements.point_ids.assign(20000, -1);
  size_t canonical_calls = 0;
  auto snapshot = BuildLocalMapSnapshot(f.Read(), f.token, requirements, budget,
                                        *f.factory, [&](int p) {
                                          ++canonical_calls;
                                          return p;
                                        });
  const auto& stats = snapshot->statistics();
  Check(!snapshot->FindFrame(0),
        "missing host requests scanned beyond bounded prefix");
  Check(stats.frames_retained <= 3 && stats.points_retained == 30 &&
            stats.observations_scanned <= 360 &&
            stats.observations_dropped > 0 && stats.truncated &&
            canonical_calls <= 390,
        "selection exceeded bounded scan/copy work");
  for (const auto& frame : snapshot->frames())
    Check(frame.observations.size() <= 30, "per-host observation cap exceeded");
  requirements.host_frames.assign(20000, 5);
  requirements.host_frames.push_back(0);
  auto duplicate_requests = BuildLocalMapSnapshot(
      f.Read(), f.token, requirements, budget, *f.factory);
  Check(!duplicate_requests->FindFrame(0) &&
            duplicate_requests->statistics().truncated,
        "duplicate host requests scanned beyond bounded prefix");
  Check(snapshot->FindFrame(5)->observations[0].pixel.x == 80 &&
            snapshot->FindFrame(5)->observations[1].pixel.x == 230 &&
            snapshot->FindFrame(5)->observations[4].pixel.y == 170,
        "4x4 round robin lost deterministic grid balance");
  Fixture pairs(1, 31);
  auto pair_snapshot = BuildLocalMapSnapshot(
      pairs.Read(), pairs.token, {}, budget, *pairs.factory,
      [](int id) { return id == 29 ? 30 : id; });
  Check(!pair_snapshot->FindPoint(29) &&
            pair_snapshot->statistics().points_retained <= 30,
        "alias pair admitted partially at point cap");
  TrackingBudget huge;
  huge.max_frames = huge.max_points = huge.max_observations = INT_MAX;
  Fixture small(1, 1);
  Check(
      BuildLocalMapSnapshot(small.Read(), small.token, {}, huge, *small.factory)
              ->statistics()
              .observations_scanned == 1,
      "huge config reserved/scanned unbounded storage");
  Fixture requests(4, 0);
  requests.points.resize(8);
  SnapshotRequirements prefix;
  prefix.point_ids.assign(20000, -1);
  prefix.point_ids.push_back(7);
  auto bounded = BuildLocalMapSnapshot(requests.Read(), requests.token, prefix,
                                       budget, *requests.factory);
  Check(!bounded->FindPoint(7) && bounded->statistics().truncated,
        "missing point requests scanned beyond bounded prefix");
  auto requested = BuildLocalMapSnapshot(requests.Read(), requests.token,
                                         {{0}, {7}}, budget, *requests.factory);
  Check(requested->FindFrame(0) && requested->FindPoint(7),
        "optional host/point requirements were ignored");
}
void InvalidBudgetsAndContext() {
  Fixture f;
  for (int variant = 0; variant < 12; ++variant) {
    TrackingBudget b;
    if (variant == 0) b.max_frames = 1;
    if (variant == 1) b.max_points = 29;
    if (variant == 2) b.max_observations = 29;
    if (variant == 3) b.max_local_candidates = 0;
    if (variant == 4) b.max_local_additions = 0;
    if (variant == 5) b.max_recovery_entries = 0;
    if (variant == 6) b.pose_iterations = 0;
    if (variant == 7) b.pose_refine_iterations = 0;
    if (variant == 8) b.soft_time_ms = -1;
    if (variant == 9) b.soft_time_ms = std::numeric_limits<double>::quiet_NaN();
    if (variant == 10) b.soft_time_ms = std::numeric_limits<double>::infinity();
    if (variant == 11) b.max_points = -1;
    Reject(
        [&] { BuildLocalMapSnapshot(f.Read(), f.token, {}, b, *f.factory); });
  }
  for (int variant = 0; variant < 3; ++variant) {
    auto token = f.token;
    if (variant == 0) token.calibration_version += "foreign";
    if (variant == 1) token.noise_version += "foreign";
    if (variant == 2) ++token.reference_timestamp;
    Reject([&] { BuildLocalMapSnapshot(f.Read(), token, {}, {}, *f.factory); });
  }
  auto token = f.token;
  ++token.session;
  Reject([&] { BuildLocalMapSnapshot(f.Read(), token, {}, {}, *f.factory); });
  Reject([&] {
    BuildLocalMapSnapshot(f.Read(), f.token, {}, {}, *f.factory,
                          [](int) { return INT_MAX; });
  });
  auto frame = f.frames.back();
  frame.observations.resize(1);
  frame.observations[0].binding.reset();
  Reject([&] {
    LocalMapSnapshot::Create(f.token, {frame}, {{0, Vector3::Zero(), 0}}, {});
  });
}
}  // namespace
int main() {
  try {
    SparseOwnedValuesAndValidation();
    AliasesAndOwnerIsolation();
    PreviousPosesAndBootstrap();
    HealthyHistoryWindow();
    ProtectedBaselineAndSupport();
    BoundedSelectionAndGrid();
    InvalidBudgetsAndContext();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
