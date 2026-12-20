#include <atomic>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

#include "tiger_vslam/euroc_pipeline_updates.h"
#include "tiger_vslam/keyframe_event_stream.h"
#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/stereo_triangulation.h"

namespace {
using namespace keyframe;
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
template <class F>
void Reject(F&& call) {
  bool rejected = false;
  try {
    call();
  } catch (const std::exception&) {
    rejected = true;
  }
  Check(rejected, "invalid owner operation accepted");
}
struct Fixture {
  Camera camera{200, 200, 320, 240, .2};
  StereoConfig config;
  SessionId session = NewObservationSession();
  std::shared_ptr<const StereoObservationGeometry> geometry;
  std::shared_ptr<const StereoFactorFactory> factory;
  explicit Fixture(bool raw = false) {
    auto model = std::make_shared<StereoModelContext>(camera, 640, 480);
    ImageGeometrySpec left;
    left.camera_id = raw ? 0 : 2;
    left.source_camera_id = 0;
    left.domain = raw ? MeasurementDomain::kRawSensorPixel
                      : MeasurementDomain::kRectifiedPixel;
    left.source_model = left.working_model =
        MakeCameraModel(model->rig().left().calibration());
    left.calibration_version = left.working_calibration_version =
        model->fingerprint();
    left.processing_version = "owner-test";
    auto right = left;
    right.camera_id = raw ? 1 : 3;
    right.source_camera_id = 1;
    geometry = std::make_shared<StereoObservationGeometry>(
        camera, model, model, ImageGeometry(left), ImageGeometry(right));
    factory = std::make_shared<StereoFactorFactory>(camera, geometry, session);
  }
  KeyframeProposal Proposal(LocalMappingBackend& backend, int seeds = 30) {
    KeyframeProposal p;
    p.source = backend.CurrentToken();
    p.frame.id = p.source.reference_frame + 1;
    p.frame.timestamp = p.source.reference_timestamp + 1000000;
    p.frame.pose.translation = Vector3(1, 0, 0);
    p.demand.requested = true;
    p.demand.reasons = static_cast<uint32_t>(KeyframeReason::kInitial);
    p.exposure_seconds = {.01, .02};
    for (int i = 0; i < seeds; ++i) {
      StereoSeed s;
      s.position = Vector3((i % 6 - 3) * .1, (i / 6 - 2) * .1, 5);
      s.measurement = {
          -1,
          {float(320 + 40 * s.position.x()), float(240 + 40 * s.position.y())},
          float(312 + 40 * s.position.x()),
          float(240 + 40 * s.position.y())};
      p.seeds.push_back(s);
    }
    return p;
  }
};

void CorrectionRejectsInvalidCandidateWithoutFencingOwner() {
  Fixture f;
  LocalMappingBackend owner(f.camera, f.config, f.session, f.factory);
  StereoFrame frame;
  frame.keyframe = true;
  frame.timestamp = 100;
  frame.observations.push_back({0, {320, 240}, 312, 240});
  owner.Import({frame}, {{Vector3(1, 2, 3)}}, {0});
  const auto source = owner.CurrentToken();
  const auto binding = owner.Read().frames.front().observations.front().binding;
  auto candidate = owner.Read().frames;
  auto points = owner.Read().points;
  candidate.front().pose.translation.x() = 2;
  candidate.front().timestamp++;
  Check(!owner.CommitGlobalCorrection(source, candidate, points),
        "correction must reject a changed acquisition timestamp");
  Check(owner.CurrentToken().revision == source.revision &&
            owner.Read().frames.front().timestamp == 100 &&
            owner.Read().frames.front().pose.translation.isZero(),
        "a rejected correction must leave the owner readable and unchanged");
  candidate.front().timestamp = 100;
  candidate.front().observations.front().point = 1;
  Check(!owner.CommitGlobalCorrection(source, candidate, points) &&
            owner.CurrentToken().revision == source.revision,
        "correction must validate modified observations before publication");
  candidate.front().observations.front().point = 0;
  Check(owner.CommitGlobalCorrection(source, candidate, points) &&
            owner.CurrentToken().geometry_generation ==
                source.geometry_generation + 1 &&
            owner.Read().frames.front().pose.translation.x() == 2 &&
            owner.Read().frames.front().observations.front().binding == binding,
        "the next valid correction must still be able to commit");
  Check(!owner.CommitGlobalCorrection(source, candidate, points),
        "a correction from the old owner version must be rejected");
}
// Allocating at Admit, copying a proposal by reference, or committing twice
// must fail.
void AdmissionAndAtomicPromotion() {
  Fixture f;
  LocalMappingBackend backend(f.camera, f.config, f.session, f.factory);
  auto p = f.Proposal(backend);
  const auto accepted = backend.Admit(p);
  Check(accepted.stage == KeyframeStage::kAccepted && accepted.ticket &&
            backend.Read().frames.empty() && backend.Read().points.empty(),
        "accept must reserve only a ticket");
  p.seeds.front().position.x() = 999;
  auto events = backend.TakeEvents();
  Check(events.size() == 2 && events[0].stage == KeyframeStage::kProposed &&
            events[1].stage == KeyframeStage::kAccepted &&
            backend.TakeEvents().empty(),
        "proposed/accepted events must drain exactly once");
  const auto& frame = backend.Process(*accepted.ticket);
  Check(frame.keyframe && frame.anchor == 0 &&
            frame.status == "stereo_initialized" &&
            backend.Read().points.size() == 30 &&
            backend.Read().keyframes.size() == 1,
        "processing must install a complete initial keyframe");
  Check(
      backend.Read().points.front().position.isApprox(Vector3(-1.3, -.2, 5)) &&
          frame.observations.front().point == 0 &&
          frame.observations.back().point == 29,
      "seed positions must be converted once and allocated in order");
  for (const auto& o : frame.observations)
    Check(o.binding && o.binding->frame == 0 &&
              o.binding->session == f.session &&
              o.binding->exposure_seconds[0] == .01 &&
              o.binding->exposure_seconds[1] == .02,
          "promoted seeds lost production exposures or binding identity");
  Check(backend.CurrentToken().revision == 1 &&
            backend.CurrentToken().geometry_generation == 0,
        "closed append must increment revision only");
  Reject([&] { backend.Process(*accepted.ticket); });
  Check(!backend.Cancel(*accepted.ticket, "duplicate"),
        "processed ticket cancelled twice");
  events = backend.TakeEvents();
  Check(events.size() == 1 && events[0].stage == KeyframeStage::kProcessed,
        "processed ticket must have one terminal event");
  StereoFrame ordinary;
  ordinary.id = 1;
  ordinary.timestamp = 2000000;
  ordinary.pose.translation = Vector3(2, 0, 0);
  ordinary.observations = frame.observations;
  backend.CommitOrdinary(ordinary, backend.CurrentToken());
  Check(
      backend.Read().frames.back().anchor == 0 &&
          backend.Read().frames.back().from_anchor.translation.isApprox(
              Vector3(1, 0, 0)) &&
          backend.CurrentToken().revision == 2 &&
          backend.CurrentToken().geometry_generation == 0,
      "ordinary append must retain contiguous chronology and anchor relation");
  const auto token = backend.CurrentToken();
  const auto original = backend.Read().points[0].position;
  CameraPose anchor, current;
  anchor.translation = Vector3(.5, 0, 0);
  current.translation = Vector3(1.25, 0, 0);
  const std::vector<std::pair<int, CameraPose>> poses{{0, anchor}, {1, current}};
  const Vector3 adjusted = original + Vector3(.5, 0, 0);
  Check(!backend.CommitVislamGeometry(token, poses, {{0, adjusted}, {30, adjusted}}) &&
            backend.Read().points[0].position == original &&
            backend.Read().frames[1].pose.translation == ordinary.pose.translation,
        "Invalid VISLAM write partially changed map geometry");
  Check(!backend.CommitVislamGeometry(token, poses, {{0, adjusted, 1.5f}}) &&
            backend.Read().points[0].position == original,
        "Invalid depth promotion partially installed geometry");
  Check(backend.CommitVislamGeometry(token, poses, {{0, adjusted}}) &&
            backend.Read().points[0].position == adjusted &&
            backend.Read().frames[1].from_anchor.translation == Vector3(.75, 0, 0) &&
            backend.CurrentToken().geometry_generation == 1 &&
            !backend.CommitVislamGeometry(token, poses, {}),
        "VISLAM geometry write must update relative poses and invalidate old tokens");
}
// Partial seeds and too-small initialization must leave both formal vectors
// empty.
void InvalidProcessAndCancellation() {
  Fixture f;
  for (int variant = 0; variant < 4; ++variant) {
    LocalMappingBackend backend(f.camera, f.config, f.session, f.factory);
    auto p = f.Proposal(backend, variant == 0 ? 29 : 30);
    if (variant == 1)
      p.seeds.back().position.z() = std::numeric_limits<double>::quiet_NaN();
    if (variant == 2) p.seeds.back().measurement.point = 17;
    if (variant == 3) p.seeds.back().position.x() += 5;
    const auto ticket = *backend.Admit(p).ticket;
    Reject([&] { backend.Process(ticket); });
    Check(backend.Read().frames.empty() && backend.Read().points.empty() &&
              backend.CurrentToken().revision == 0 &&
              backend.Resources().pending == 0,
          "invalid process leaked partial map state");
    auto events = backend.TakeEvents();
    Check(
        events.size() == 3 && events.back().stage == KeyframeStage::kCancelled,
        "failed accepted proposal must terminate cancelled");
  }
  LocalMappingBackend backend(f.camera, f.config, f.session, f.factory);
  auto first = *backend.Admit(f.Proposal(backend)).ticket;
  Check(backend.Cancel(first, "stop,\"now\"\nnext") &&
            !backend.Cancel(first, "again"),
        "cancel must terminate exactly once");
  Check(backend.Read().points.empty() && backend.Read().frames.empty(),
        "cancel allocated map IDs");
  Check(backend.TakeEvents().back().reason == "stop,\"now\"\nnext",
        "cancel reason changed");
}
// A finite xyz discrepancy below the raw gate must still fail the rectified
// contract. Equality is accepted; rectified right v is a retained measurement.
void SeedConsistencyBoundaries() {
  for (bool raw : {false, true}) {
    Fixture f(raw);
    const double threshold = raw ? 3.5 + 1e-6 : 1e-3;
    for (double error : {threshold - 1e-7, threshold, threshold + 1e-7, .4}) {
      LocalMappingBackend backend(f.camera, f.config, f.session, f.factory);
      auto proposal = f.Proposal(backend);
      auto& seed = proposal.seeds.front();
      seed.position = Vector3(error / 40, 0, 5);
      seed.measurement = {-1, {320, 240}, 312, raw ? 240.f : 247.f};
      const auto ticket = *backend.Admit(proposal).ticket;
      bool processed = true;
      try {
        backend.Process(ticket);
      } catch (const std::invalid_argument&) {
        processed = false;
      }
      Check(processed == (error <= threshold),
            "seed xyz consistency used the wrong model-specific threshold");
      Check(processed ? backend.Read().points.size() == 30
                      : (backend.Read().points.empty() &&
                         backend.Read().frames.empty()),
            "near-threshold seed rejection changed formal map IDs");
    }
    // The raw gate must independently inspect the measured right v.
    if (raw) {
      LocalMappingBackend backend(f.camera, f.config, f.session, f.factory);
      auto proposal = f.Proposal(backend);
      proposal.seeds.front().measurement.right_y += 3.51f;
      const auto ticket = *backend.Admit(proposal).ticket;
      Reject([&] { backend.Process(ticket); });
      Check(backend.Read().points.empty(),
            "raw right-v inconsistency allocated points");
    }
  }
}
// A context-session collision cannot turn another instance's ticket into
// authority.
void BusyForeignAndStale() {
  Fixture f;
  LocalMappingBackend a(f.camera, f.config, f.session, f.factory);
  LocalMappingBackend b(f.camera, f.config, f.session, f.factory);
  const auto ta = *a.Admit(f.Proposal(a)).ticket;
  const auto tb = *b.Admit(f.Proposal(b)).ticket;
  Check(ta.owner != tb.owner, "backend owners reused context session");
  Reject([&] { b.Process(ta); });
  Check(!b.Cancel(ta, "foreign") && b.Resources().pending == 1,
        "foreign cancellation changed pending");
  auto p = f.Proposal(a);
  Check(a.Admit(p).stage == KeyframeStage::kDeferred,
        "ordinary busy must defer");
  p.demand.urgent = true;
  Check(a.Admit(p).stage == KeyframeStage::kRetryRequired,
        "urgent busy must request retry");
  a.CancelPending("boundary");
  for (int variant = 0; variant < 7; ++variant) {
    p = f.Proposal(a);
    if (variant == 0) ++p.source.revision;
    if (variant == 1) ++p.source.geometry_generation;
    if (variant == 2) ++p.source.session;
    if (variant == 3) p.source.noise_version += "foreign";
    if (variant == 4) p.source.calibration_version += "foreign";
    if (variant == 5) ++p.frame.id;
    if (variant == 6) p.frame.timestamp = -1;
    Check(
        a.Admit(p).stage == KeyframeStage::kRejected && !a.Resources().pending,
        "stale source/context/frame-time was accepted");
  }
  a.Process(*a.Admit(f.Proposal(a)).ticket);
  p = f.Proposal(a);
  p.frame.timestamp = a.Read().frames.back().timestamp;
  Check(a.Admit(p).stage == KeyframeStage::kRejected,
        "nonincreasing time accepted");
  Reject([&] { a.CommitOrdinary(p.frame, p.source); });
}
// An ancestor snapshot may commit only when the caller explicitly opts in;
// foreign/future sources, missing points and duplicate frames stay rejected.
void OldSnapshotCommitContract() {
  Fixture f;
  LocalMappingBackend backend(f.camera, f.config, f.session, f.factory);
  backend.Process(*backend.Admit(f.Proposal(backend)).ticket);
  const auto old_source = backend.CurrentToken();
  backend.Process(*backend.Admit(f.Proposal(backend)).ticket);
  const auto map = backend.Read();
  StereoFrame ordinary;
  ordinary.id = static_cast<int>(map.frames.size());
  ordinary.timestamp = map.frames.back().timestamp + 1000000;
  ordinary.pose = map.frames.back().pose;
  ordinary.observations = map.frames.back().observations;
  Reject([&] { backend.CommitOrdinary(ordinary, old_source); });
  Check(backend.OldSnapshotCommits() == 0,
        "default commit accepted an ancestor source");
  backend.CommitOrdinary(ordinary, old_source, true);
  Check(backend.OldSnapshotCommits() == 1 && backend.Read().frames.size() == 3,
        "explicit ancestor commit was not recorded");
  auto foreign = old_source;
  ++foreign.session;
  StereoFrame next = ordinary;
  next.id = static_cast<int>(backend.Read().frames.size());
  next.timestamp = backend.Read().frames.back().timestamp + 1000000;
  Reject([&] { backend.CommitOrdinary(next, foreign, true); });
  auto future = old_source;
  future.revision = backend.CurrentToken().revision + 1;
  Reject([&] { backend.CommitOrdinary(next, future, true); });
  StereoFrame missing = next;
  missing.observations.front().point =
      static_cast<int>(backend.Read().points.size());
  Reject([&] { backend.CommitOrdinary(missing, old_source, true); });
  StereoFrame duplicate = ordinary;
  Reject([&] { backend.CommitOrdinary(duplicate, old_source, true); });

  LocalMappingBackend key_owner(f.camera, f.config, f.session, f.factory);
  key_owner.Process(*key_owner.Admit(f.Proposal(key_owner)).ticket);
  const auto key_source = key_owner.CurrentToken();
  key_owner.Process(*key_owner.Admit(f.Proposal(key_owner)).ticket);
  auto proposal = f.Proposal(key_owner);
  proposal.source = key_source;
  const auto admission = key_owner.Admit(proposal, true);
  Check(admission.stage == KeyframeStage::kAccepted && admission.ticket,
        "ancestor keyframe proposal was rejected");
  key_owner.Process(*admission.ticket);
  Check(key_owner.OldSnapshotCommits() == 1,
        "ancestor keyframe commit was not recorded");
}
// Owner-thread, nonnested and failure fencing prevent plugin aliases becoming
// writers.
void LegacyOwnerAndImport() {
  Fixture f;
  LocalMappingBackend backend(f.camera, f.config, f.session, f.factory);
  backend.Process(*backend.Admit(f.Proposal(backend)).ticket);
  backend.ApplyLegacyUpdate("no-op", [](LocalMapWriteView) { return false; });
  Check(backend.CurrentToken().revision == 1,
        "no-op adapter advanced revision");
  backend.ApplyLegacyUpdate("BA", [](LocalMapWriteView map) {
    map.points[0].position.x() += 1;
    return true;
  });
  Check(backend.CurrentToken().revision == 2 &&
            backend.CurrentToken().geometry_generation == 1,
        "geometry adapter must invalidate generation");
  std::atomic<bool> rejected{false};
  std::thread other([&] {
    try {
      backend.ApplyLegacyUpdate("off-thread",
                                [](LocalMapWriteView) { return false; });
    } catch (const std::exception&) {
      rejected = true;
    }
  });
  other.join();
  Check(rejected, "off-thread writer accepted");
  backend.ApplyLegacyUpdate("outer", [&](LocalMapWriteView) {
    Reject([&] { backend.Read(); });
    Reject([&] { backend.CurrentToken(); });
    Reject([&] { backend.CommitOrdinary({}, {}); });
    Reject([&] {
      backend.ApplyLegacyUpdate("nested",
                                [](LocalMapWriteView) { return false; });
    });
    return false;
  });
  auto view = backend.Read();
  std::vector<StereoFrame> frames = view.frames;
  std::vector<Landmark> points = view.points;
  for (auto& frame : frames)
    for (auto& o : frame.observations) o.binding.reset();
  LocalMappingBackend imported(f.camera, f.config, f.session, f.factory);
  imported.Import(frames, points, {0});
  Check(imported.Read().frames[0].observations[0].binding &&
            imported.CurrentToken().geometry_generation == 1,
        "archive import must bind and publish owned geometry");
  frames[0].id = 5;
  LocalMappingBackend invalid(f.camera, f.config, f.session, f.factory);
  Reject([&] { invalid.Import(frames, points, {0}); });
  Check(invalid.Read().frames.empty(), "invalid import committed state");
  auto pending = *backend.Admit(f.Proposal(backend)).ticket;
  Reject([&] {
    backend.ApplyLegacyUpdate("failed plugin",
                              [](LocalMapWriteView map) -> bool {
                                map.points[0].position.x() += 1;
                                throw std::runtime_error("plugin failure");
                              });
  });
  Check(!backend.Resources().mapping_available &&
            backend.Resources().pending == 0,
        "failed writer must fence owner and cancel accepted work");
  Check(backend.TakeEvents().back().stage == KeyframeStage::kCancelled,
        "failed writer did not terminate accepted ticket");
  Reject([&] { backend.Process(pending); });
  Reject([&] {
    backend.ApplyLegacyUpdate("after failure",
                              [](LocalMapWriteView) { return false; });
  });
}
// No-op triangulation/alias synchronization must not invalidate future BA tags.
void ActualLegacyChangeDetection() {
  const Camera camera{400, 400, 160, 120, .11};
  std::vector<Landmark> points{{Vector3(0, 0, 4.3)}};
  std::vector<StereoFrame> frames(5);
  std::vector<int> keyframes;
  for (int id = 0; id < 5; ++id) {
    frames[id].pose.translation.x() = -.04 * id;
    const float u = static_cast<float>(160 - 4 * id);
    frames[id].observations.push_back({0, {u, 120}, u - 11, 120});
  }
  Check(Retriangulate(camera, frames, points, 0) &&
            (points[0].position - Vector3(0, 0, 4)).norm() < 1e-4,
        "triangulation must report an actual coordinate update");
  Check(!Retriangulate(camera, {}, points, 0),
        "empty triangulation must be a no-op");
  frames.resize(2);
  points = {{Vector3(0, 0, 4)}, {Vector3(.1, 0, 4)}};
  frames[0].observations = {{0, {100, 100}, 90, 100}};
  frames[1].observations = {{1, {100, 100}, 90, 100}};
  StereoMapFusion fusion;
  Check(fusion.Apply(frames, points, 1, {{0, {100, 100}, 90, 100}}).merged == 1,
        "alias change fixture failed to merge disjoint observations");
  LocalMapWriteView map{frames, points, keyframes};
  Check(!SynchronizePointAliases(map, fusion),
        "already synchronized aliases must be no-op");
  points[0].position.x() = 1;
  Check(SynchronizePointAliases(map, fusion) && points[1].position.x() == 1 &&
            !SynchronizePointAliases(map, fusion),
        "alias coordinate update must be reported exactly once");
  Fixture f;
  LocalMappingBackend backend(f.camera, f.config, f.session, f.factory);
  backend.Process(*backend.Admit(f.Proposal(backend)).ticket);
  Reject([&] {
    backend.ApplyLegacyUpdate("illegal append", [](LocalMapWriteView writable) {
      writable.points.push_back({Vector3::Zero()});
      return false;
    });
  });
  Check(!backend.Resources().mapping_available,
        "legacy formal ID append bypassed owner fence");
}

void ObservationAdmissionBudget() {
  Fixture f;
  f.config.tracking_budget.max_observations = 30;
  LocalMappingBackend backend(f.camera, f.config, f.session, f.factory);
  Check(backend.Admit(f.Proposal(backend, 31)).stage ==
                KeyframeStage::kRejected &&
            backend.Read().points.empty(),
        "oversized proposal admitted");
  backend.Process(*backend.Admit(f.Proposal(backend, 30)).ticket);
  auto ordinary = backend.Read().frames.back();
  ordinary.id = 1;
  ordinary.timestamp += 1000000;
  ordinary.observations.push_back(ordinary.observations.front());
  Reject([&] { backend.CommitOrdinary(ordinary, backend.CurrentToken()); });
  Check(backend.Read().frames.size() == 1,
        "oversized ordinary frame committed");
  auto archive_frames = backend.Read().frames;
  archive_frames.back().observations.push_back(
      archive_frames.back().observations.front());
  LocalMappingBackend imported(f.camera, f.config, f.session, f.factory);
  imported.Import(archive_frames, backend.Read().points,
                  backend.Read().keyframes);
  Check(imported.Read().frames.back().observations.size() == 31,
        "legacy archive was subjected to ordinary admission cap");
}
// A fenced feedback drain must not swallow a lifecycle cancellation already
// taken by the real stream, including its noexcept destruction path.
void FailedOwnerEventStream(const std::filesystem::path& output,
                            bool explicit_flush) {
  Fixture f;
  LocalMappingBackend backend(f.camera, f.config, f.session, f.factory);
  std::filesystem::create_directories(output);
  const auto count_rows = [&](const std::string& stage) {
    std::ifstream input(output / "keyframe_events.csv");
    const std::string csv{std::istreambuf_iterator<char>(input), {}};
    const std::string field = ',' + stage + ',';
    size_t count = 0, offset = 0;
    while ((offset = csv.find(field, offset)) != std::string::npos) {
      ++count;
      offset += field.size();
    }
    return count;
  };
  int proposed = 0, accepted = 0, cancelled = 0, processed = 0;
  {
    KeyframeEventStream stream(backend, output, [&](const KeyframeEvent& e) {
      proposed += e.stage == KeyframeStage::kProposed;
      accepted += e.stage == KeyframeStage::kAccepted;
      processed += e.stage == KeyframeStage::kProcessed;
      if (e.stage == KeyframeStage::kCancelled) {
        ++cancelled;
        Check(count_rows("cancelled") == 1,
              "cancellation consumer ran before lifecycle CSV persistence");
      }
    });
    Check(backend.Admit(f.Proposal(backend)).ticket.has_value(),
          "failed-owner stream fixture was not accepted");
    stream.Flush();
    bool writer_failed = false;
    try {
      backend.ApplyLegacyUpdate(
          "stream failure", [&](LocalMapWriteView) -> bool {
            Reject([&] { backend.TakeFeedbackEvents(); });
            throw std::runtime_error("stream writer failure");
          });
    } catch (const std::runtime_error& e) {
      writer_failed = std::string(e.what()) == "stream writer failure";
    }
    Check(writer_failed, "legacy writer failure was not propagated");
    Reject([&] { backend.Read(); });
    Reject([&] { backend.CurrentToken(); });
    std::atomic<bool> off_thread_rejected{false};
    std::thread other([&] {
      try {
        backend.TakeFeedbackEvents();
      } catch (const std::logic_error&) {
        off_thread_rejected = true;
      }
    });
    other.join();
    Check(off_thread_rejected, "off-thread diagnostic feedback drain accepted");
    if (explicit_flush) {
      stream.Flush();
      stream.Flush();
      Check(cancelled == 1, "explicit flush lost/duplicated cancellation");
    }
  }
  Check(proposed == 1 && accepted == 1 && cancelled == 1 && processed == 0,
        "failed-owner stream lost/duplicated terminal consumer delivery");
  Check(count_rows("proposed") == 1 && count_rows("accepted") == 1 &&
            count_rows("cancelled") == 1 && count_rows("processed") == 0,
        "failed-owner stream lost/duplicated terminal CSV record");
  Check(backend.TakeEvents().empty() && backend.TakeFeedbackEvents().empty(),
        "failed-owner stream left diagnostic records undrained");
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc == 3) {
      FailedOwnerEventStream(argv[1], std::string(argv[2]) == "flush");
      return 0;
    }
    ObservationAdmissionBudget();
    AdmissionAndAtomicPromotion();
    InvalidProcessAndCancellation();
    SeedConsistencyBoundaries();
    BusyForeignAndStale();
    OldSnapshotCommitContract();
    LegacyOwnerAndImport();
    ActualLegacyChangeDetection();
    CorrectionRejectsInvalidCandidateWithoutFencingOwner();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
