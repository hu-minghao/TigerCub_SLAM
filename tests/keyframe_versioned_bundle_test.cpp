#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

#include "tiger_vslam/bundle_worker.h"
#include "tiger_vslam/frontend_telemetry.h"
#include "tiger_vslam/historical_bundle.h"
#include "tiger_vslam/keyframe_event_stream.h"
#include "tiger_vslam/local_mapping_backend.h"
using namespace keyframe;
namespace {
void Check(bool b, const char* m) {
  if (!b) throw std::runtime_error(m);
}
struct Fixture {
  Camera camera{200, 200, 320, 240, .2};
  StereoConfig config;
  SessionId session = NewObservationSession();
  std::shared_ptr<const StereoObservationGeometry> geometry;
  std::shared_ptr<const StereoFactorFactory> factory;
  std::vector<StereoFrame> frames;
  std::vector<Landmark> points;
  std::vector<int> keyframes{0, 1, 2};
  Fixture() {
    auto model = std::make_shared<StereoModelContext>(camera, 640, 480);
    ImageGeometrySpec l;
    l.camera_id = 2;
    l.source_camera_id = 0;
    l.domain = MeasurementDomain::kRectifiedPixel;
    l.source_model = l.working_model =
        MakeCameraModel(model->rig().left().calibration());
    l.calibration_version = l.working_calibration_version =
        model->fingerprint();
    l.processing_version = "feedback-test";
    auto r = l;
    r.camera_id = 3;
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
  }
  MapFeedbackTag Tag(LocalMappingBackend& b) {
    auto t = b.CurrentToken();
    return {t, t.reference_frame, t.reference_timestamp};
  }
};
void Validation() {
  Fixture f;
  LocalMappingBackend b(f.camera, f.config, f.session, f.factory);
  b.Import(f.frames, f.points, f.keyframes);
  auto tag = f.Tag(b);
  std::string reason;
  auto accept = [&](MapFeedbackTag t) {
    return AcceptMapFeedback(t, b.CurrentToken(), b.Read(), &reason);
  };
  Check(accept(tag), "valid feedback rejected");
  for (int i = 0; i < 9; ++i) {
    auto bad = tag;
    if (i == 0) ++bad.source.session;
    if (i == 1) ++bad.source.geometry_generation;
    if (i == 2) ++bad.source.revision;
    if (i == 3) bad.source.calibration_version = "foreign";
    if (i == 4) bad.source.noise_version = "foreign";
    if (i == 5) ++bad.reference_timestamp;
    if (i == 6) bad.reference_frame = 42;
    if (i == 7) --bad.source.reference_frame;
    if (i == 8) --bad.source.reference_timestamp;
    Check(!accept(bad) && !reason.empty(), "invalid feedback accepted");
  }
  StereoFrame append = f.frames.back();
  append.id = 3;
  append.timestamp = 103;
  b.CommitOrdinary(append, b.CurrentToken());
  Check(accept(tag), "append invalidated geometry feedback");
}
void HistoricalValidation() {
  Fixture f;
  LocalMappingBackend b(f.camera, f.config, f.session, f.factory);
  f.frames[0].observations.resize(20);
  b.Import(f.frames, f.points, f.keyframes);
  const auto input = SelectHistoricalBundle(b, {1, 2}, {0}, {}, false);
  Check(input.usable, "missing history validation fixture");
  for (int scenario = 0; scenario < 4; ++scenario) {
    auto candidate = input;
    auto solved = SolveWindowBundle(*f.factory, candidate.data, 4, {});
    Check(solved.usable && solved.timing.solver_started, "invalid fixture solve");
    if (scenario == 0) solved.timing.solver_started = false;
    if (scenario == 1) candidate.data.poses.back().translation.x() += .5;
    if (scenario == 2) solved.keep_mask.back().clear();
    if (scenario == 3) candidate.data.positions.back().x() = NAN;
    BundleSubmitMetrics metrics;
    MergeHistoricalBundle(candidate, solved, 2, f.frames, f.points, metrics);
    Check(metrics.stale_rejected == 1 && !metrics.geometry_changed &&
              metrics.merged_frame_ids.empty() && metrics.merged_point_ids.empty() &&
              f.frames[2].pose.translation == b.Read().frames[2].pose.translation &&
              f.points[30].position == b.Read().points[30].position,
          "invalid historical geometry partially applied");
  }
}
void HistoricalGuard() {
  for (int scenario = 0; scenario < 4; ++scenario) {
    Fixture f;
    f.frames[0].observations.resize(20);
    f.points[30].position.z() += .04;
    LocalMappingBackend b(f.camera, f.config, f.session, f.factory);
    b.Import(f.frames, f.points, f.keyframes);
    const auto select = [&](std::vector<int> active, bool aliases = false) {
      return SelectHistoricalBundle(b, {0, 1, 2}, active, {}, aliases);
    };
    Check(!select({0, 2}).usable, "active centre allowed");
    auto s = select({0});
    Check(s.usable && s.frame_ids == std::vector<int>({1, 2}) &&
              s.data.fixed_count == 1 && s.active_begin == 1,
          "protected old keyframe leaked into history");
    Check(s.data.fixed_points.at(0) && !s.data.fixed_points.at(30),
          "shared and private landmark ownership");
    const auto aliases = select({0}, true);
    Check(std::count(aliases.data.fixed_points.begin(),
                     aliases.data.fixed_points.end(), 1) == 40,
          "alias protection");
    BundleWorker worker(f.camera, 2, 8, f.factory);
    const auto tag = f.Tag(b);
    BackgroundBudget budget;
    Check(worker.SubmitHistorical(std::move(s), tag, budget.TryReserve()).submitted,
          "historical job not submitted");
    worker.WaitUntilIdle();
    Check(static_cast<bool>(budget.TryReserve()),
          "BA retained reservation while waiting for map feedback");
    if (scenario == 1) b.RetireLocalBaKeyframe(2);
    if (scenario == 2) {
      StereoFrame append = f.frames.back();
      append.id = 3;
      append.timestamp = 103;
      b.CommitOrdinary(append, b.CurrentToken());
      Check(!select({0, 3}).usable, "active ordinary anchor not protected");
    }
    if (scenario == 3) {
      b.ApplyLegacyUpdate("loop correction", [](LocalMapWriteView map) {
        map.points[0].position.x() += .1;
        return true;
      });
    }
    auto feedback = b.ApplyBundleFeedback(worker, true);
    const auto map = b.Read();
    Check(map.frames[0].pose.translation == f.frames[0].pose.translation &&
              map.frames[1].pose.translation == f.frames[1].pose.translation &&
              map.frames[2].observations.size() == 40 &&
              map.frames[2].observations[0].binding ==
                  f.frames[2].observations[0].binding,
          "historical result changed boundary or pixel identity");
    if (!scenario) {
      Check(feedback.applied_previous && feedback.geometry_changed &&
                feedback.merged_frame_ids == std::vector<int>{2} &&
                feedback.merged_point_ids.size() == 20 &&
                map.points[0].position == f.points[0].position &&
                map.points[30].position != f.points[30].position &&
                std::abs(map.frames[2].pose.translation.x() - .06) < .001,
            "historical solve failed to refine private geometry");
    } else {
      Check(feedback.stale_rejected && !feedback.applied_previous &&
                feedback.merged_frame_ids.empty() &&
                feedback.merged_point_ids.empty() &&
                map.frames[2].pose.translation == f.frames[2].pose.translation &&
                map.points[30].position == f.points[30].position,
            "historical conflict caused partial write");
    }
  }
}
void WorkerGuard() {
  Fixture f;
  for (const char* change : {"geometry", "global loop", "alias"}) {
    LocalMappingBackend b(f.camera, f.config, f.session, f.factory);
    b.Import(f.frames, f.points, f.keyframes);
    BundleWorker w(f.camera, 2, 5, f.factory);
    auto tag = f.Tag(b);
    Check(w.SubmitTagged(b.Read().frames, b.Read().points, b.Read().keyframes,
                         tag)
              .submitted,
          "tagged submit");
    Check(!w.SubmitTagged(b.Read().frames, b.Read().points, b.Read().keyframes,
                          tag)
               .submitted,
          "in-flight job allowed another submission");
    w.WaitUntilIdle();
    const auto before = b.CurrentToken();
    Check(!w.SubmitTagged(b.Read().frames, b.Read().points, b.Read().keyframes,
                          tag)
               .submitted,
          "completed unapplied overwritten");
    Check(b.CurrentToken().revision == before.revision, "submit hidden apply");
    bool bypass = false;
    b.ApplyLegacyUpdate("bypass test", [&](LocalMapWriteView m) {
      bypass = w.Apply(m.frames, m.points).applied_previous;
      return false;
    });
    Check(!bypass, "legacy Apply bypassed tag");
    b.ApplyLegacyUpdate("finish bypass test", [&](LocalMapWriteView m) {
      Check(!w.Finish(m.frames, m.points).applied_previous,
            "legacy Finish bypassed tagged validation");
      return false;
    });
    b.ApplyLegacyUpdate(change, [&](LocalMapWriteView m) {
      m.points[0].position.x() += .1;
      return true;
    });
    const auto position = b.Read().points[0].position;
    auto rejected = b.ApplyBundleFeedback(w, true);
    Check(rejected.stale_rejected == 1 && !rejected.applied_previous &&
              !rejected.geometry_changed &&
              b.Read().points[0].position == position,
          "stale wrote geometry");
    Check(!b.TakeFeedbackEvents().empty(), "stale feedback event absent");
  }
  Fixture a;
  LocalMappingBackend b(a.camera, a.config, a.session, a.factory);
  b.Import(a.frames, a.points, a.keyframes);
  const auto tag = a.Tag(b);
  BundleWorker w(a.camera, 2, 5, a.factory);
  Check(
      w.SubmitTagged(b.Read().frames, b.Read().points, b.Read().keyframes, tag)
          .submitted,
      "valid submit");
  StereoFrame append = a.frames.back();
  append.id = 3;
  append.timestamp = 103;
  b.CommitOrdinary(append, b.CurrentToken());
  const auto before = b.CurrentToken();
  auto applied = b.ApplyBundleFeedback(w, true);
  Check(applied.applied_previous && applied.geometry_changed &&
            b.CurrentToken().revision == before.revision + 1 &&
            b.CurrentToken().geometry_generation ==
                before.geometry_generation + 1,
        "append feedback not applied/versioned");
  // Consumed no-op feedback must also participate in duplicate ordering.
  auto repeat = a.Tag(b);
  for (int i = 0; i < 2; ++i) {
    BundleWorker n(a.camera, 2, 0, a.factory);
    Check(n.SubmitTagged(b.Read().frames, b.Read().points, b.Read().keyframes,
                         repeat)
              .submitted,
          "noop submit");
    auto result = b.ApplyBundleFeedback(n, true);
    Check(i == 0 ? result.applied_previous && !result.geometry_changed
                 : result.stale_rejected == 1,
          "duplicate/noop guard");
  }
  auto old = repeat;
  --old.source.revision;
  BundleWorker old_worker(a.camera, 2, 0, a.factory);
  old_worker.SubmitTagged(b.Read().frames, b.Read().points, b.Read().keyframes,
                          old);
  Check(b.ApplyBundleFeedback(old_worker, true).stale_rejected == 1,
        "out of order feedback accepted");
  // Stale validation precedes an unusable solver exception.
  auto foreign = std::make_shared<StereoFactorFactory>(a.camera, a.geometry,
                                                       NewObservationSession());
  BundleWorker invalid(a.camera, 2, 2, foreign);
  invalid.SubmitTagged(b.Read().frames, b.Read().points, b.Read().keyframes,
                       tag);
  Check(b.ApplyBundleFeedback(invalid, true).stale_rejected == 1,
        "stale unusable solve escaped");
  BundleWorker legacy(a.camera, 2, 0, a.factory);
  legacy.Submit(a.frames, a.points, a.keyframes);
  legacy.WaitUntilIdle();
  Check(legacy.ApplyTagged(
                  a.frames, a.points,
                  [](const MapFeedbackTag&, std::string*) { return true; })
                .stale_rejected == 1,
        "tagged apply accepted unversioned job");
}
void InvalidSolvedFeedback() {
  Fixture f;
  for (int i = 0; i < 6; ++i) {
    LocalMappingBackend b(f.camera, f.config, f.session, f.factory);
    b.Import(f.frames, f.points, f.keyframes);
    auto tag = f.Tag(b);
    if (i == 0) ++tag.source.session;
    if (i == 1) ++tag.source.revision;
    if (i == 2) tag.source.calibration_version = "foreign";
    if (i == 3) tag.source.noise_version = "foreign";
    if (i == 4) {
      --tag.reference_timestamp;
      --tag.source.reference_timestamp;
    }
    if (i == 5) {
      ++tag.reference_frame;
      ++tag.source.reference_frame;
    }
    const auto before = b.CurrentToken();
    const auto pose = b.Read().frames[2].pose;
    BundleWorker w(f.camera, 2, 3, f.factory);
    Check(w.SubmitTagged(b.Read().frames, b.Read().points, b.Read().keyframes,
                         tag)
              .submitted,
          "invalid tag should be delivered from a real completed job");
    auto rejected = b.ApplyBundleFeedback(w, true);
    Check(rejected.stale_rejected == 1 && !rejected.applied_previous &&
              b.CurrentToken().revision == before.revision &&
              b.CurrentToken().geometry_generation ==
                  before.geometry_generation &&
              b.Read().frames[2].pose.translation == pose.translation &&
              b.Read().points[0].position == f.points[0].position,
          "future/foreign/frame-time feedback wrote owner geometry");
    auto events = b.TakeFeedbackEvents();
    Check(events.size() == 1 &&
              events[0].tag.source.session == tag.source.session,
          "rejected feedback lost source context");
  }
}
void EventsAndOptionalSkip() {
  Fixture f;
  LocalMappingBackend b(f.camera, f.config, f.session, f.factory);
  b.Import(f.frames, f.points, f.keyframes);
  KeyframeProposal proposal;
  proposal.source = b.CurrentToken();
  proposal.frame = f.frames.back();
  proposal.frame.id = 3;
  proposal.frame.timestamp = 103;
  proposal.demand.requested = true;
  b.Process(*b.Admit(proposal).ticket);
  const auto dir = std::filesystem::temp_directory_path() /
                   ("keyframe-feedback-" + std::to_string(f.session));
  std::filesystem::create_directories(dir);
  KeyframeEventStream events(b, dir, {});
  FrontendTelemetry telemetry(dir, false);
  BundleWorker worker(f.camera, 2, 3, f.factory);
  const auto tag = f.Tag(b);
  auto map = b.Read();
  auto submitted =
      worker.SubmitTagged(map.frames, map.points, map.keyframes, tag);
  telemetry.RecordLocalBundle(3, "submit", submitted);
  Check(submitted.submitted, "metrics fixture submit");
  telemetry.RecordLocalBundle(
      3, "submit",
      worker.SubmitTagged(map.frames, map.points, map.keyframes, tag));
  worker.WaitUntilIdle();
  b.ApplyLegacyUpdate("alias geometry", [](LocalMapWriteView m) {
    m.points[0].position.x() += .1;
    return true;
  });
  telemetry.RecordLocalBundle(3, "finish", b.ApplyBundleFeedback(worker, true));
  events.Flush();
  const auto& counts = telemetry.local_ba_statistics();
  Check(counts.submitted == 1 && counts.busy == 1 &&
            counts.stale_rejected == 1 && counts.applied == 0,
        "feedback metrics conflate busy/stale/processed");
  const auto read = [](const std::filesystem::path& p) {
    std::ifstream input(p);
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  const auto kf = read(dir / "keyframe_events.csv");
  const auto ba = read(dir / "map_feedback_events.csv");
  const auto metrics = read(dir / "local_ba_feedback.csv");
  Check(kf.find(",processed,") != std::string::npos &&
            kf.find(",cancelled,") == std::string::npos &&
            ba.find("stale_rejected") != std::string::npos &&
            ba.find("stale geometry generation") != std::string::npos &&
            metrics.find("busy,stale_rejected,skipped") != std::string::npos,
        "separate lifecycle/feedback CSV evidence missing");
  auto small = f.frames;
  for (auto& frame : small) frame.observations.resize(20);
  BundleWorker optional(f.camera, 2, 3, f.factory);
  auto skipped = optional.SubmitTagged(small, f.points, f.keyframes, tag);
  Check(!skipped.submitted && skipped.selection.skipped &&
            !skipped.rejection_reason.empty(),
        "unusable optional window was not skipped");
  optional.WaitUntilIdle();
  auto result = optional.FinishTagged(
      small, f.points,
      [](const MapFeedbackTag&, std::string*) { return true; });
  Check(!result.applied_previous && !result.geometry_changed &&
            small[2].observations.size() == 20,
        "skipped optional BA wrote the map");
}
}  // namespace
int main() {
  try {
    Validation();
    HistoricalValidation();
    HistoricalGuard();
    WorkerGuard();
    InvalidSolvedFeedback();
    EventsAndOptionalSkip();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
