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
// The last hundred views share the same centre. The VI pair and the
// relocalizer also happen to be inside that cluster.
void StationarySpatialBaseline() {
  Fixture f(150);
  for (auto& frame : f.frames) frame.pose = CameraPose{};
  f.frames[0].pose.translation.x() = -.6;
  f.frames[1].pose.translation.x() = .5;
  f.frames[2].pose.translation.x() = -.599;
  f.frames[3].pose.translation.x() = 2;
  f.frames[3].status = "imu_bridge";
  f.frames[4].pose.translation.x() = -2;
  f.frames[4].status = "imu_supported";
  f.frames[5].pose.rotation =
      Eigen::AngleAxisd(.3, Vector3::UnitY()).toRotationMatrix();
  TrackingBudget budget;
  budget.max_frames = 6;
  SnapshotRequirements r;
  r.host_frames = {147};
  r.summarize_keyframes = true;
  r.spatial_keyframes = true;
  r.baseline_frame = 146;
  r.baseline_partner = 147;
  auto map = BuildLocalMapSnapshot(f.Read(), f.token, r, budget, *f.factory);
  Check(map->frames().size() == 6 && map->frames()[0].id == 148 &&
            map->frames()[1].id == 149 && map->FindFrame(147) &&
            map->FindFrame(146) && map->FindFrame(1) &&
            (map->FindFrame(0) || map->FindFrame(2)),
        "repeated parked views displaced both sides of the baseline");
  Check(map->statistics().fixed_frames == 4 &&
            map->statistics().baseline_frames == 2 &&
            map->statistics().outside_recent == 2,
        "a protected host or a pure rotation claimed a baseline slot");
  r.spatial_keyframes = false;
  auto legacy = BuildLocalMapSnapshot(f.Read(), f.token, r, budget, *f.factory);
  Check(legacy->FindFrame(145) && legacy->FindFrame(144) &&
            !legacy->statistics().candidate_frames,
        "spatial opt-out changed baseline protection or scanned old images");

  // Even the expanded recency scan now sees only bridge frames beyond
  // the fixed prefix. Both recovered old views are outside that scan.
  for (int id = 2; id < 146; ++id) f.frames[id].status = "imu_bridge";
  r.spatial_keyframes = true;
  auto sparse = BuildLocalMapSnapshot(f.Read(), f.token, r, budget, *f.factory);
  Check(sparse->FindFrame(0) && sparse->FindFrame(1) &&
            sparse->statistics().outside_recent == 2,
        "a sparse chronological scan hid recovered baseline views");
}

void CrowdedTrackingCaches() {
  Fixture f(120);
  for (auto& frame : f.frames) frame.pose = {};
  f.frames[0].pose.translation.x() = -.6;
  f.frames[1].pose.translation.x() = .6;
  TrackingBudget budget;
  budget.max_frames = 32;
  SnapshotRequirements r;
  r.baseline_frame = 11;
  r.baseline_partner = 15;
  r.spatial_keyframes = true;
  r.cache_hosts = true;
  for (int i = 117; i >= 75; --i) r.host_frames.push_back(i);
  auto view = BuildLocalMapSnapshot(f.Read(), f.token, r, budget, *f.factory);
  Check(view->frames().size() == 32 && view->FindFrame(118) &&
            view->FindFrame(119) && view->FindFrame(117) &&
            view->FindFrame(11) && view->FindFrame(15) &&
            view->FindFrame(0) && view->FindFrame(1) &&
            view->statistics().baseline_frames == 2 &&
            !view->statistics().truncated,
        "tracker caches consumed the protected pair and baseline quota");
  r.cache_hosts = false;
  auto pinned = BuildLocalMapSnapshot(f.Read(), f.token, r, budget, *f.factory);
  Check(pinned->FindFrame(88) && !pinned->FindFrame(11) &&
            pinned->statistics().truncated,
        "optional cache policy displaced an explicit host request");
  r.cache_hosts = true;
  r.spatial_keyframes = false;
  auto original = BuildLocalMapSnapshot(f.Read(), f.token, r, budget, *f.factory);
  Check(original->FindFrame(88) && !original->FindFrame(11) &&
            original->statistics().truncated,
        "cache arbitration changed the opt-out path");
}

void HistoricalCovisibility() {
  Fixture f(120, 48);
  for (auto& frame : f.frames) {
    frame.pose = CameraPose{};
    auto& obs = frame.observations;
    if (frame.id == 7 || frame.id >= 118)
      obs.resize(24);
    else if (frame.id == 8)
      obs.resize(10);
    else
      obs.erase(obs.begin(), obs.begin() + 24);
  }
  // A repeated measurement or several aliases of one landmark must never
  // outvote distinct shared landmarks.
  for (auto& o : f.frames[117].observations) o.point = 0;
  TrackingBudget budget;
  budget.max_frames = 3;
  SnapshotRequirements r;
  r.summarize_keyframes = true;
  r.spatial_keyframes = true;
  const auto canonical = [](int p) { return p >= 24 ? 0 : p; };
  auto map = BuildLocalMapSnapshot(f.Read(), f.token, r, budget, *f.factory,
                                   canonical);
  Check(map->FindFrame(7) && !map->FindFrame(117),
        "historical covisibility lost to recency or duplicate aliases");
  Check(map->statistics().covisible_frames == 1 &&
            !map->statistics().baseline_frames,
        "rotation about a fixed camera centre cannot provide depth");
}

void LongStopAndSparseObserver() {
  Fixture f(653, 24);
  for (auto& frame : f.frames) {
    frame.pose = {};
    if (frame.id != 512 && frame.id < 651) frame.observations.resize(12);
  }
  // More than 256 observations per common track. A capped posting must not
  // discard a short sideways excursion among hundreds of stationary poses.
  f.frames[317].pose.translation.x() = .6;
  LocalMappingBackend owner(f.camera, StereoConfig{}, f.session, f.factory);
  owner.Import(f.frames, f.points, f.keyframes);
  SnapshotRequirements r;
  r.spatial_keyframes = true;
  TrackingBudget budget;
  budget.max_frames = 6;
  auto view = owner.CaptureSnapshot(r, budget);
  Check(view->FindFrame(317) && view->FindFrame(512) &&
            view->statistics().baseline_frames == 1 &&
            view->statistics().candidate_frames <= 192 &&
            view->statistics().candidate_observations <= 192 * 64,
        "bounded nominations lost the baseline or sparse observer");
  owner.RetireTrackingKeyframe(317);
  auto retired = owner.CaptureSnapshot(r, budget);
  Check(!retired->FindFrame(317) && !retired->statistics().baseline_frames &&
            retired->FindFrame(512),
        "a retired baseline was cached across owner revisions");
}

void ReturnToSameCenter() {
  Fixture f(45, 24);
  for (auto& frame : f.frames) frame.pose = {};
  f.frames[8].pose.translation.x() = .6;
  f.frames[2].pose.translation.x() = .2;
  TrackingBudget budget;
  budget.max_frames = 6;
  SnapshotRequirements r;
  r.host_frames = {0};
  r.summarize_keyframes = r.spatial_keyframes = true;
  auto selected =
      BuildLocalMapSnapshot(f.Read(), f.token, r, budget, *f.factory);
  const auto* p = selected->FindPoint(0);
  Check(p && p->first_keyframe == 0 && p->last_keyframe == 44 &&
            p->baseline_keyframe == 8 &&
            p->baseline_pixel == f.frames[8].observations[0].pixel,
        "returning to the origin erased the intermediate baseline");
}

void SpatialRevisitAndCompactRetry() {
  Fixture f(14, 48);
  for (auto& frame : f.frames) {
    frame.pose = CameraPose{};
    auto& obs = frame.observations;
    if (frame.id >= 12) {
      obs.erase(obs.begin(), obs.begin() + 24);
    } else if (frame.id < 2) {
      frame.pose.translation.x() = frame.id ? .25 : -.25;
      obs.resize(24);
      for (auto& o : obs) {
        const auto x = frame.pose.Transform(f.points[o.point].position);
        o.pixel = {float(320 + 200 * x.x() / x.z()), 240};
        o.right = o.pixel.x - 8;
        o.right_y = o.pixel.y;
      }
    } else {
      // Same camera centre but no reliable reprojection support.
      obs.resize(24);
    }
  }
  SnapshotRequirements r;
  r.spatial_keyframes = r.summarize_keyframes = true;
  r.point_ids = {0, 1, 2, 3, 4, 5, 6};
  TrackingBudget budget;
  budget.max_frames = 4;
  LocalMappingBackend owner(f.camera, StereoConfig{}, f.session, f.factory);
  owner.Import(f.frames, f.points, f.keyframes);
  auto local = owner.CaptureSnapshot(r, budget);
  Check(local->FindFrame(11) && local->FindFrame(10) &&
            local->statistics().temporal_frames == 2,
        "point-only requests fabricated covisibility or bypassed no-revisits");
  r.allow_spatial_revisits = true;
  r.copy_history_observations = false;
  auto tight = budget;
  tight.max_points = 30;
  auto limited = owner.CaptureSnapshot(r, tight);
  Check(!limited->statistics().spatial_frames &&
            limited->statistics().points_retained <= 30 &&
            limited->FindFrame(13)->observations.size() == 24,
        "revisit reserved slots despite no space for its landmarks");
  auto compact = owner.CaptureSnapshot(r, budget);
  Check(compact->statistics().spatial_frames == 2 &&
            compact->statistics().outside_recent == 2 &&
            std::abs(compact->statistics().oldest_outside_s - 13e-9) < 1e-14 &&
            compact->FindFrame(0) && compact->FindFrame(1) &&
            compact->FindFrame(1)->observations.empty() &&
            compact->FrameObservationCount(1) == 24 &&
            compact->FindPoint(0)->first_keyframe == 0 &&
            compact->FindPoint(0)->last_keyframe == 1,
        "overlapping historical pair failed to supply compact evidence");
  r.copy_history_observations = true;
  auto retry = owner.CaptureSnapshot(r, budget);
  Check(retry->token().revision == compact->token().revision &&
            retry->frames().size() == compact->frames().size() &&
            retry->FindFrame(1) &&
            retry->FindFrame(1)->observations.size() == 24,
        "full retry lost a selected host");
  for (size_t i = 0; i < retry->frames().size(); ++i)
    Check(retry->frames()[i].id == compact->frames()[i].id,
          "selection depends on whether historical pixels are copied");
  owner.RetireTrackingKeyframe(1);
  auto next = owner.CaptureSnapshot(r, budget);
  Check(!next->FindFrame(1) && !next->statistics().spatial_frames &&
            next->FindFrame(11) && next->FindFrame(10),
        "retired or isolated revisit entered a new snapshot");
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
    StationarySpatialBaseline();
    CrowdedTrackingCaches();
    HistoricalCovisibility();
    LongStopAndSparseObserver();
    ReturnToSameCenter();
    SpatialRevisitAndCompactRetry();
    BoundedSelectionAndGrid();
    InvalidBudgetsAndContext();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
