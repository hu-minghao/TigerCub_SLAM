#include <algorithm>
#include <atomic>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <thread>

#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/local_mapping_backend.h"
using namespace keyframe;
namespace {
void Check(bool b, const char* m) {
  if (!b) throw std::runtime_error(m);
}
class CountingCamera final : public CameraModel {
 public:
  explicit CountingCamera(std::shared_ptr<const CameraModel> inner)
      : inner_(std::move(inner)) {}
  int width() const override { return inner_->width(); }
  int height() const override { return inner_->height(); }
  double theta_max() const override { return inner_->theta_max(); }
  bool project(const Eigen::Vector3d& p, Eigen::Vector2d& q) const override {
    return inner_->project(p, q);
  }
  bool unproject(const Eigen::Vector2d& p, Eigen::Vector3d& q) const override {
    ++calls;
    return !fail && inner_->unproject(p, q);
  }
  bool ProjectWithJacobian(const Eigen::Vector3d& p, Eigen::Vector2d& q,
                           Eigen::Matrix<double, 2, 3>& j) const override {
    return inner_->ProjectWithJacobian(p, q, j);
  }
  CameraCalibration calibration() const override {
    return reported_calibration.value_or(inner_->calibration());
  }
  mutable std::atomic<size_t> calls{0};
  bool fail = false;
  std::optional<CameraCalibration> reported_calibration;

 private:
  std::shared_ptr<const CameraModel> inner_;
};
struct Fixture {
  Camera camera{200, 200, 320, 240, .2};
  StereoConfig config;
  std::shared_ptr<CountingCamera> counter;
  SessionId session = NewObservationSession();
  std::shared_ptr<const StereoObservationGeometry> geometry;
  std::shared_ptr<const StereoFactorFactory> factory;
  std::vector<StereoFrame> frames;
  std::vector<Landmark> points;
  std::vector<int> keyframes{0, 1, 2};
  Fixture(int history = 0) {
    auto plain = std::make_shared<StereoModelContext>(camera, 640, 480);
    counter = std::make_shared<CountingCamera>(
        MakeCameraModel(plain->rig().left().calibration()));
    auto model = std::make_shared<StereoModelContext>(
        counter, counter, plain->bodyFromLeft(), plain->bodyFromRight());
    Check(model->fingerprint() == plain->fingerprint() &&
              model->canonicalRecord() == plain->canonicalRecord(),
          "decorator changed calibration identity");
    ImageGeometrySpec l;
    l.camera_id = 0;
    l.source_camera_id = 0;
    l.domain = MeasurementDomain::kRawSensorPixel;
    l.source_model = l.working_model =
        MakeCameraModel(model->rig().left().calibration());
    l.calibration_version = l.working_calibration_version =
        model->fingerprint();
    l.processing_version = "feedback-test";
    auto r = l;
    r.camera_id = 1;
    r.source_camera_id = 1;
    geometry = std::make_shared<StereoObservationGeometry>(
        camera, model, model, ImageGeometry(l), ImageGeometry(r));
    factory = std::make_shared<StereoFactorFactory>(camera, geometry, session);
    ObservationPublisher pub(session, geometry);
    for (int j = 0; j < 40; ++j)
      points.push_back(
          {Vector3((j % 8 - 4) * .12, (j / 8 - 2) * .13, 3 + .03 * j)});
    frames.resize(3);
    for (int i = 0; i < 3; ++i) {
      auto& f = frames[i];
      f.id = i;
      f.timestamp = 100 + i;
      f.keyframe = true;
      f.anchor = i;
      f.pose.translation.x() = .03 * i;
      for (int j = 0; j < 40; ++j) {
        auto v = f.pose.Transform(points[j].position);
        float x = camera.fx * v.x() / v.z() + camera.cx;
        float y = camera.fy * v.y() / v.z() + camera.cy;
        f.observations.push_back(
            {j, {x, y}, float(x - camera.fx * camera.baseline / v.z()), y});
      }
      pub.Stamp(f);
    }
    frames[2].pose.translation.x() += .02;
    for (int i = 0; i < history; ++i) {
      auto f = frames[0];
      f.id = static_cast<int>(frames.size());
      f.timestamp = 100 + f.id;
      f.keyframe = false;
      f.anchor = 0;
      for (auto& o : f.observations) o.binding.reset();
      pub.Stamp(f);
      frames.push_back(std::move(f));
    }
  }
};
std::shared_ptr<const LocalMapSnapshot> Capture(
    LocalMappingBackend& owner, const StereoFactorFactory&,
    const SnapshotRequirements& r, const TrackingBudget& b,
    const std::function<int(int)>& canonical, int) {
  return owner.CaptureSnapshot(r, b, canonical);
}
template <class F>
void Reject(F&& call) {
  bool rejected = false;
  try {
    call();
  } catch (const std::exception&) {
    rejected = true;
  }
  Check(rejected, "invalid capture accepted");
}
void SameToken(const LocalMapToken& a, const LocalMapToken& b) {
  Check(a.session == b.session && a.revision == b.revision &&
            a.geometry_generation == b.geometry_generation &&
            a.reference_frame == b.reference_frame &&
            a.reference_timestamp == b.reference_timestamp &&
            a.calibration_version == b.calibration_version &&
            a.noise_version == b.noise_version,
        "capture changed token");
}
void RelocalizationKeepsTheBoundedRequestPrefix() {
  Relocalizer relocalizer;
  const cv::Mat descriptors = cv::Mat::zeros(4, 32, CV_8U);
  relocalizer.ImportEntry(0, {}, descriptors, {10, 20, 30, 40});
  relocalizer.ImportEntry(1, {}, descriptors, {30, 40, 50, 60});
  relocalizer.ImportEntry(2, {}, descriptors, {60, 70, 80, 90});
  const auto full = relocalizer.Requirements(3, 4);
  const auto bounded = relocalizer.Requirements(3, 4, 5);
  Check(bounded.host_frames == full.host_frames &&
            bounded.point_ids.size() == 6 &&
            std::equal(bounded.point_ids.begin(), bounded.point_ids.end(),
                       full.point_ids.begin()),
        "bounded relocalization lost a host or altered the point prefix");
}
void ParityAndNoRedundantUnprojection() {
  Fixture f(12);
  f.points.push_back({Vector3(9, 8, 7)});
  f.frames.back().observations[0].point = 40;
  LocalMappingBackend owner(f.camera, f.config, f.session, f.factory, true);
  owner.Import(f.frames, f.points, f.keyframes);
  TrackingBudget budget;
  budget.max_frames = 4;
  budget.max_points = 35;
  budget.max_observations = 30;
  SnapshotRequirements requirements{{0}, {40}};
  const std::function<int(int)> canonical = [](int id) {
    return id == 40 ? 0 : id;
  };
  const auto before = owner.CurrentToken();
  f.counter->calls = 0;
  auto expected = BuildLocalMapSnapshot(owner.Read(), before, requirements,
                                        budget, *f.factory, canonical);
  const auto generic_calls = f.counter->calls.load();
  Check(generic_calls == 320, "generic capture lost full camera validation");
  f.counter->calls = 0;
  auto actual = Capture(owner, *f.factory, requirements, budget, canonical, 0);
  const auto owner_calls = f.counter->calls.load();
  requirements.copy_history_observations = false;
  const auto compact = owner.CaptureSnapshot(requirements, budget, canonical);
  SameToken(compact->token(), expected->token());
  Check(compact->frames().size() == expected->frames().size(),
        "compact snapshot changed the selected host set");
  std::cout << "snapshot unproject generic=" << generic_calls
            << " owner=" << owner_calls << '\n';
  SameToken(actual->token(), expected->token());
  SameToken(owner.CurrentToken(), before);
  Check(actual->frames().size() == 4, "wrong selected frame count");
  const std::vector<int> order{13, 14, 0, 2};
  for (size_t i = 0; i < order.size(); ++i) {
    const auto& a = actual->frames()[i];
    const auto& e = expected->frames()[i];
    Check(
        a.id == order[i] && a.id == e.id && a.timestamp == e.timestamp &&
            a.keyframe == e.keyframe && a.anchor == e.anchor &&
            a.status == e.status &&
            a.pose.rotation.isApprox(e.pose.rotation, 0) &&
            a.pose.translation.isApprox(e.pose.translation, 0) &&
            a.from_anchor.rotation.isApprox(e.from_anchor.rotation, 0) &&
            a.from_anchor.translation.isApprox(e.from_anchor.translation, 0) &&
            a.observations.size() == e.observations.size(),
        "selected frame parity");
    const auto& reduced = compact->frames()[i];
    Check(reduced.id == a.id && reduced.pose.rotation == a.pose.rotation &&
              reduced.pose.translation == a.pose.translation &&
              compact->FrameObservationCount(a.id) == a.observations.size() &&
              reduced.observations.size() == (i < 2 ? a.observations.size() : 0),
          "compact snapshot changed the host pose or selected count");
    for (size_t j = 0; j < a.observations.size(); ++j) {
      const auto& x = a.observations[j];
      const auto& y = e.observations[j];
      Check(x.point == y.point && x.pixel == y.pixel && x.right == y.right &&
                x.right_y == y.right_y && x.weight == y.weight &&
                x.binding == y.binding,
            "observation membership/order/value parity");
      if (i < 2)
        Check(reduced.observations[j].point == x.point &&
                  reduced.observations[j].pixel == x.pixel &&
                  reduced.observations[j].binding == x.binding,
              "compact snapshot changed a temporal measurement");
    }
  }
  for (int id = 0; id <= 40; ++id) {
    const auto* a = actual->FindPoint(id);
    const auto* e = expected->FindPoint(id);
    const auto* reduced = compact->FindPoint(id);
    Check(bool(a) == bool(e), "point membership parity");
    Check(bool(a) == bool(reduced), "compact snapshot changed point membership");
    if (a)
      Check(a->canonical_id == e->canonical_id &&
                a->position.isApprox(e->position, 0) &&
                a->canonical_id == reduced->canonical_id &&
                a->position == reduced->position,
            "point value parity");
  }
  const auto& a = actual->statistics();
  const auto& e = expected->statistics();
  Check(a.frames_scanned == e.frames_scanned &&
            a.observations_scanned == e.observations_scanned &&
            a.frames_retained == e.frames_retained &&
            a.points_retained == e.points_retained &&
            a.observations_retained == e.observations_retained &&
            a.observations_dropped == e.observations_dropped &&
            a.truncated == e.truncated,
        "selection statistics parity");
  Check(compact->statistics().observations_retained == a.observations_retained &&
            compact->statistics().observations_dropped == a.observations_dropped &&
            compact->statistics().truncated == a.truncated,
        "compact snapshot changed tracking budgets");
  Check(actual->CanonicalPoint(40) == 0 &&
            actual->Point(40).isApprox(f.points[0].position, 0),
        "canonical alias position");
  owner.ApplyLegacyUpdate("replace storage", [](LocalMapWriteView map) {
    std::vector<Landmark> replacement(map.points.size(), {Vector3(99, 2, 5)});
    map.points.swap(replacement);
    return true;
  });
  Check(actual->Point(40).isApprox(f.points[0].position, 0),
        "snapshot lifetime");
  Check(owner_calls == 0,
        "owner capture redundantly unprojects validated history");
}
void SetQualityFixtureGeometry(Fixture& f) {
  // Point 39 competes with weaker points in a crowded cell. Point 38 is
  // alone in another cell and must retain spatial coverage.
  for (size_t id = 0; id < f.points.size(); ++id) {
    const double z = id == 39 ? 3. : 40.;
    const double x = id == 38 ? 510. : 250. + id * .1, y = 190.;
    f.points[id].position = Vector3((x - f.camera.cx) * z / f.camera.fx,
                                    (y - f.camera.cy) * z / f.camera.fy, z);
    for (auto& frame : f.frames) {
      frame.pose = {};
      auto& o = frame.observations[id];
      o.pixel = {static_cast<float>(x), static_cast<float>(y)};
      o.right = x - f.camera.fx * f.camera.baseline / z;
      o.right_y = id == 1 ? y + 12. : y;
      o.binding.reset();
    }
  }
}
void HistoricalQualityUnderBudget() {
  Fixture f;
  SetQualityFixtureGeometry(f);
  LocalMappingBackend owner(f.camera, f.config, f.session, f.factory);
  owner.Import(f.frames, f.points, f.keyframes);
  TrackingBudget budget;
  budget.max_frames = 3;
  budget.max_points = 60;
  budget.max_observations = 30;
  const auto snapshot = owner.CaptureSnapshot({{0}, {}}, budget);
  const auto& historical = snapshot->FindFrame(0)->observations;
  const auto& latest = snapshot->FindFrame(2)->observations;
  Check(historical.size() == 30 && latest.size() == 30 &&
            historical.front().point == 39 && historical[1].point == 38 &&
            latest.front().point == 0 && latest[1].point == 38 &&
            latest.back().point == 28 && snapshot->FindPoint(39) &&
            std::none_of(historical.begin(), historical.end(),
                         [](const auto& o) { return o.point == 1; }) &&
            owner.Observations(0).size() == 40,
        "quality must promote stronger stereo only in budgeted history");
  budget.max_observations = 40;
  const auto unbounded = owner.CaptureSnapshot({{0}, {}}, budget);
  Check(unbounded->FindFrame(0)->observations.front().point == 0 &&
            unbounded->FindFrame(0)->observations.back().point == 39,
        "uncompetitive history must preserve observation order");
}
void HistoricalQualityUnderPointCap() {
  Fixture f;
  SetQualityFixtureGeometry(f);
  LocalMappingBackend owner(f.camera, f.config, f.session, f.factory);
  KeyframeProposal birth;
  birth.source = owner.CurrentToken();
  birth.frame.id = 0;
  birth.frame.timestamp = 100;
  birth.demand.requested = true;
  for (size_t id = 0; id < f.points.size(); ++id) {
    auto measurement = f.frames[0].observations[id];
    measurement.point = -1;
    // Use synthetic inlier birth measurements for all seeds.
    measurement.right_y = measurement.pixel.y;
    birth.seeds.push_back({measurement, f.points[id].position});
  }
  owner.Process(*owner.Admit(std::move(birth)).ticket);
  for (int id = 1; id <= 2; ++id) {
    auto frame = f.frames[id];
    frame.observations.resize(28);
    owner.CommitOrdinary(std::move(frame), owner.CurrentToken());
  }
  TrackingBudget budget;
  budget.max_frames = 3;
  budget.max_points = 30;
  budget.max_observations = 50;
  const auto selected = owner.CaptureSnapshot({{0}, {}}, budget);
  const auto* historical = selected->FindFrame(0);
  Check(historical && historical->observations.size() == 30 &&
            selected->FindFrame(2)->observations.size() == 28 &&
            selected->statistics().quality_ranked_frames == 1 &&
            selected->FindPoint(39) && selected->FindPoint(38) &&
            !selected->FindPoint(28),
        "point slot contention must select stronger geometry with coverage");
  budget.max_points = 40;
  const auto full = owner.CaptureSnapshot({{0}, {}}, budget);
  Check(full->statistics().quality_ranked_frames == 0 &&
            full->FindFrame(0)->observations.size() == 40 &&
            full->FindFrame(0)->observations.front().point == 0,
        "point budget without contention must preserve history");
}
void CallbackAndThreadGuards() {
  Fixture f;
  LocalMappingBackend owner(f.camera, f.config, f.session, f.factory);
  owner.Import(f.frames, f.points, f.keyframes);
  const auto before = owner.CurrentToken();
  bool invoked = false;
  auto snapshot = Capture(
      owner, *f.factory, {}, {},
      [&](int id) {
        invoked = true;
        Reject([&] {
          owner.ApplyLegacyUpdate("reentrant", [](LocalMapWriteView map) {
            map.points[0].position.x() = 123;
            return true;
          });
        });
        Reject([&] { Capture(owner, *f.factory, {}, {}, {}, 0); });
        Reject([&] { owner.CancelPending("reentrant cancel"); });
        Reject([&] { owner.Cancel({}, "reentrant cancel"); });
        Reject([&] { owner.TakeEvents(); });
        Reject([&] { owner.TakeFeedbackEvents(); });
        Reject([&] { owner.Read(); });
        Reject([&] { owner.CurrentToken(); });
        Check(!owner.Resources().mapping_available,
              "capture reports writable owner");
        return id;
      },
      0);
  Check(invoked && snapshot->Point(0).isApprox(f.points[0].position, 0),
        "callback mutated captured map");
  SameToken(before, owner.CurrentToken());
  Reject([&] {
    Capture(
        owner, *f.factory, {}, {},
        [](int) -> int { throw std::runtime_error("canonicalizer failed"); },
        0);
  });
  SameToken(before, owner.CurrentToken());
  Check(Capture(owner, *f.factory, {}, {}, {}, 0)->FindFrame(2),
        "read guard not reset");
  std::atomic<bool> rejected{false};
  std::thread other([&] {
    try {
      Capture(owner, *f.factory, {}, {}, {}, 0);
    } catch (const std::logic_error&) {
      rejected = true;
    }
  });
  other.join();
  Check(rejected, "off-thread owner capture accepted");
  owner.ApplyLegacyUpdate("ordinary valid writer", [](LocalMapWriteView map) {
    map.points[0].position.x() += .01;
    return true;
  });
  Check(owner.CurrentToken().revision == before.revision + 1,
        "exception fenced or advanced owner");
  Reject([&] {
    owner.ApplyLegacyUpdate("failed writer", [](LocalMapWriteView) -> bool {
      throw std::runtime_error("failure");
    });
  });
  Reject([&] { Capture(owner, *f.factory, {}, {}, {}, 0); });
}
void OutlivesOwner() {
  Fixture f;
  std::shared_ptr<const LocalMapSnapshot> snapshot;
  {
    LocalMappingBackend owner(f.camera, f.config, f.session, f.factory);
    owner.Import(f.frames, f.points, f.keyframes);
    snapshot = Capture(owner, *f.factory, {}, {}, {}, 0);
  }
  std::atomic<bool> valid{false};
  std::thread reader([&] {
    valid = snapshot->FindFrame(2)->observations.front().binding->session ==
                f.session &&
            snapshot->Point(0).isApprox(f.points[0].position, 0);
  });
  reader.join();
  Check(valid, "published snapshot did not outlive owner across threads");
}
void PublicValidationAndOwnerAdmission() {
  Fixture f;
  for (int bad = 0; bad < 4; ++bad) {
    auto frames = f.frames;
    auto& observation = frames.back().observations.front();
    if (bad == 0) observation.weight = 0;
    if (bad == 1) observation.pixel.x = std::numeric_limits<float>::quiet_NaN();
    if (bad == 2) observation.right_y = -1;
    if (bad == 3) {
      auto binding = *observation.binding;
      ++binding.timestamp;
      observation.binding = std::make_shared<const ObservationBinding>(binding);
    }
    LocalMappingBackend owner(f.camera, f.config, f.session, f.factory);
    Reject([&] { owner.Import(frames, f.points, f.keyframes); });
    auto token = owner.CurrentToken();
    token.reference_frame = 2;
    token.reference_timestamp = 102;
    Reject([&] {
      BuildLocalMapSnapshot({frames, f.points, f.keyframes}, token, {}, {},
                            *f.factory);
    });
    std::vector<SnapshotPoint> points;
    for (int i = 0; i < 40; ++i) points.push_back({i, f.points[i].position, i});
    Reject([&] { LocalMapSnapshot::Create(token, frames, points, {}); });
  }
  LocalMappingBackend owner(f.camera, f.config, f.session, f.factory);
  auto frames = f.frames;
  frames[0].pose.translation.x() = std::numeric_limits<double>::infinity();
  Reject([&] { owner.Import(frames, f.points, f.keyframes); });
  auto points = f.points;
  points[0].position.z() = std::numeric_limits<double>::quiet_NaN();
  Reject([&] { owner.Import(f.frames, points, f.keyframes); });
  owner.Import(f.frames, f.points, f.keyframes);
  const auto before = owner.CurrentToken();
  for (int bad = 0; bad < 4; ++bad) {
    auto frame = f.frames.back();
    frame.id = 3;
    frame.timestamp = 103;
    if (bad == 0)
      frame.pose.translation.x() = std::numeric_limits<double>::infinity();
    if (bad == 1) frame.observations[0].weight = 0;
    if (bad == 2) frame.observations[0].right_y = -1;
    if (bad == 3) {
      auto binding = *frame.observations[0].binding;
      binding.session = NewObservationSession();
      frame.observations[0].binding =
          std::make_shared<const ObservationBinding>(binding);
    }
    Reject([&] { owner.CommitOrdinary(frame, before); });
    SameToken(before, owner.CurrentToken());
  }
  Reject(
      [&] { Capture(owner, *f.factory, {}, {}, [](int) { return 999; }, 0); });
  Check(Capture(owner, *f.factory, {}, {}, {}, 0)->FindFrame(2),
        "invalid alias left capture guard set");
}
}  // namespace
int main() {
  try {
    RelocalizationKeepsTheBoundedRequestPrefix();
    ParityAndNoRedundantUnprojection();
    HistoricalQualityUnderBudget();
    HistoricalQualityUnderPointCap();
    CallbackAndThreadGuards();
    OutlivesOwner();
    PublicValidationAndOwnerAdmission();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
