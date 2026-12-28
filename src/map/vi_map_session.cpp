#include "vi_map_session.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <thread>

#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/stereo_model_context.h"
#include "vi_map_submap.h"
#include "vi_place_map.h"

namespace keyframe::prior {
namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
double Milliseconds(Clock::time_point from) {
  return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}

void Pose(std::ostream& out, const CameraPose& pose) {
  const auto& p = pose.translation;
  const Eigen::Quaterniond q(pose.rotation);
  out << ',' << p.x() << ',' << p.y() << ',' << p.z() << ',' << q.x() << ','
      << q.y() << ',' << q.z() << ',' << q.w();
}

void Close(std::ofstream& stream) {
  if (!stream.is_open()) return;
  stream.close();
  if (!stream) throw std::runtime_error("Cannot finish VI map log");
}

struct Query {
  int frame;
  int64_t stamp;
  uint64_t segment;
  CameraPose odom_from_camera;
  std::optional<CameraPose> predicted;
  cv::Mat gray, mask;
  bool try_projection = false, tracking = false;
  std::shared_ptr<const SubmapSnapshot> snapshot = {};
  double capture_ms = 0.;
};
struct Result {
  Query query;
  Verification verification;
  double extract_ms = 0., search_ms = 0.;
};

constexpr auto kMaxAge = 1250000000LL;

PlaceMap OpenPrior(const StereoConfig& config,
                   const FeatureExtractor& detector) {
  if (!fs::exists(config.vi_map)) {
    if (config.vi_map_readonly)
      throw std::runtime_error("Missing readonly VI map");
    return {};
  }
  PlaceMap map = LoadMap(config.vi_map);
  if (map.signature != detector.signature() ||
      map.retrieval_signature != detector.retrieval_signature())
    throw std::invalid_argument(
        "VI map descriptor mismatch. Use the same feature model as the "
        "original mapping run");
  return map;
}
}  // namespace

ImuProjection::ImuProjection(int64_t period_ns)
    : coast_after_(CoastAfter(period_ns)) {}

void ImuProjection::Install(PriorMapPose pose, int64_t offset_ns,
                            int64_t installed_ns, uint64_t segment) {
  pose.landmarks.reset();
  if (pose.last_constraint_ns) pose.last_constraint_ns += offset_ns;
  std::lock_guard<std::mutex> lock(mutex_);
  if (!history_.empty()) {
    const auto& previous = history_.back();
    const auto& last = previous.pose;
    // The IMU clock determines coasting from the original anchor. A change
    // of tracking status alone must not move its distance cutoff.
    if (previous.segment == segment && pose.epoch == last.epoch &&
        pose.last_constraint_ns == last.last_constraint_ns &&
        (pose.state == last.state || (pose.valid() && last.valid())))
      return;
  }
  if (history_.size() == 8) history_.pop_front();
  history_.push_back({std::move(pose), installed_ns, segment});
}

PriorMapPose ImuProjection::Project(const ImuOdometrySample& sample) {
  PriorMapPose result;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    // Delivery may lag behind a VI restart. An old and a new origin can
    // overlap in sensor time, including the very first packet after reset.
    for (auto i = history_.rbegin(); i != history_.rend(); ++i) {
      if (i->segment != sample.segment) continue;
      if (sample.published_steady_ns &&
          i->installed > sample.published_steady_ns)
        continue;
      if (i->pose.last_constraint_ns > sample.timestamp_ns) continue;
      result = i->pose;
      break;
    }
  }
  result.timestamp_ns = sample.timestamp_ns;
  if (result.valid()) {
    const auto age = sample.timestamp_ns - result.last_constraint_ns;
    const auto mb = Compose(result.map_from_odom, sample.odom_from_body);
    if (age > 3000000000LL ||
        (mb.translation - result.map_from_body.translation).norm() > 10.) {
      result.state = PriorMapPose::State::kExpired;
    } else {
      if (age > coast_after_ || sample.InertialOnly())
        result.state = PriorMapPose::State::kCoasting;
      result.map_from_body = mb;
    }
  }
  return result;
}

void CheckPath(const StereoConfig& config, const fs::path& output) {
  if (config.vi_map.empty()) return;
  const auto& path = config.vi_map;
  const auto target = fs::weakly_canonical(fs::absolute(path));
  const auto out = fs::weakly_canonical(fs::absolute(output));
  if (target == out ||
      (target.parent_path() == out && target.extension() != ".vimap" &&
       target.extension() != ".bin"))
    throw std::invalid_argument(
        "VI map inside the run directory must use .vimap or .bin");
  if (!config.vi_map_xfeat.empty() &&
      fs::weakly_canonical(fs::absolute(config.vi_map_xfeat)) == target)
    throw std::invalid_argument("VI map cannot overwrite the XFeat model");
  if (!config.vi_map_retrieval.empty() &&
      fs::weakly_canonical(fs::absolute(config.vi_map_retrieval)) == target)
    throw std::invalid_argument("VI map cannot overwrite the retrieval model");
  if (!config.vi_map_lighterglue.empty() &&
      fs::weakly_canonical(fs::absolute(config.vi_map_lighterglue)) == target)
    throw std::invalid_argument(
        "VI map cannot overwrite the LighterGlue model");
  const auto status = fs::symlink_status(path);
  if (fs::exists(status) && !fs::is_regular_file(status))
    throw std::invalid_argument(
        "VI map path must be a regular file, not a directory or symlink");
  if (!fs::exists(status) && config.vi_map_readonly)
    throw std::invalid_argument("VI map does not exist: " + path.string());
  if (!fs::exists(status) &&
      fs::exists(fs::symlink_status(path.string() + ".prev")))
    throw std::invalid_argument("Missing VI map with existing .prev backup: " +
                                path.string());
}

void CheckInputs(const StereoConfig& config, const fs::path& output) {
  if (config.vi_map.empty()) return;
  CheckPath(config, output);
  const FeatureExtractor detector(config.vi_map_xfeat, config.vi_map_retrieval);
  if (!config.vi_map_lighterglue.empty()) {
    LighterGlue matcher(config.vi_map_lighterglue);
  }
  OpenPrior(config, detector);
}

struct Session::Impl {
  const StereoSequence& reader;
  const StereoConfig& config;
  fs::path output;
  const CameraModel& camera;
  const int64_t period;
  const Clock::time_point started = Clock::now();
  double initialization_ms = 0., index_ms = 0., index_ready_ms = 0.;
  FeatureExtractor detector;
  std::unique_ptr<LighterGlue> matcher;
  SequenceRecovery sequence_recovery;
  SubmapRecovery submap_recovery;
  std::vector<int> recent_queries;
  size_t l3_snapshots = 0, l3_attempts = 0, l3_fixes = 0, l3_accepted = 0;
  AmbiguityGuard ambiguity;
  PlaceMap base;
  std::unique_ptr<PlaceIndex> index;
  std::shared_ptr<const std::vector<Vector3>> display;
  Fusion fusion;
  const bool synchronous;
  std::ofstream poses, queries, imu;
  ImuProjection projection;
  std::optional<int64_t> last_submitted;
  std::vector<int64_t> submitted_stamps;
  std::optional<int64_t> independent_fix;
  size_t projected = 0, learned_pairs = 0, sequence_fixes = 0, joint_fixes = 0;
  size_t weak_deferred = 0, ambiguous = 0, alternative_tests = 0;
  size_t alternative_hits = 0, awaiting_unique = 0, inconclusive = 0;
  size_t covisibility_resolved = 0;
  std::vector<TrajectoryPoseRow> body_trajectory;
  int64_t now = 0;
  uint64_t segment = 0;
  size_t segment_count = 0;
  int64_t segment_start = std::numeric_limits<int64_t>::min();
  bool query_failed = false;
  std::vector<MotionSample> motion;
  int64_t first_vi_stamp = 0;
  int first_lock_frame = -1;
  double first_lock_delay = -1.;
  uint64_t lock_count = 0;
  const char* online_state = "searching";
  size_t submitted = 0, processed = 0, verified = 0, stale = 0, valid = 0,
         total = 0;
  std::mutex mutex;
  std::condition_variable ready;
  std::optional<Query> pending;
  std::deque<Result> completed;
  std::exception_ptr failure;
  bool stopping = false;
  std::thread worker;

  Impl(const StereoSequence& sequence, const StereoConfig& cfg,
       const fs::path& out, bool offline)
      : reader(sequence),
        config(cfg),
        output(out),
        camera(reader.model()->rig().left()),
        period(std::llround(1.e9 / cfg.ViMapQueryHz())),
        detector(cfg.vi_map_xfeat, cfg.vi_map_retrieval),
        base(OpenPrior(cfg, detector)),
        fusion(camera, period),
        synchronous(offline),
        projection(period) {
    if (!cfg.vi_map_lighterglue.empty())
      matcher = std::make_unique<LighterGlue>(cfg.vi_map_lighterglue);
    if (!base.revision) {
      initialization_ms = Milliseconds(started);
      return;
    }
    if (synchronous) BuildIndex();
    auto cloud = std::make_shared<std::vector<Vector3>>();
    const auto stride = (base.points.size() + 7999) / 8000;
    for (size_t i = 0; i < base.points.size(); i += stride)
      cloud->push_back(base.points[i]);
    display = std::move(cloud);
    poses.open(output / "vi_map_poses.csv");
    queries.open(output / "vi_map_queries.csv");
    poses << "frame,timestamp_ns,revision,epoch,state,valid,last_constraint_ns,"
             "inliers,"
             "tx,ty,tz,qx,qy,qz,qw,map_from_odom_tx,map_from_odom_ty,map_from_"
             "odom_tz,"
             "map_from_odom_qx,map_from_odom_qy,map_from_odom_qz,map_from_odom_"
             "qw\n"
          << std::setprecision(16);
    queries
        << "frame,timestamp_ns,candidates,matches,ambiguous,verified,accepted,"
           "stale,"
           "age_ms,extract_ms,search_ms,inliers,median_px,tilt_rad,reference,"
           "global_reference,global_score,projected,learned_pairs,position_"
           "sigma_m,cells,"
           "sequence,joint_recovery,odom_from_camera_tx,odom_from_camera_ty,"
           "odom_from_camera_tz,odom_from_camera_qx,odom_from_camera_qy,"
           "odom_from_camera_qz,odom_from_camera_qw,weak_deferred,"
           "map_from_camera_tx,map_from_camera_ty,map_from_camera_tz,"
           "map_from_camera_qx,map_from_camera_qy,map_from_camera_qz,map_from_"
           "camera_qw,alternative_tested,alternative_found,awaiting_unique,"
           "alternative_inconclusive,covisibility_resolved,linked_correction,"
           "l3,l3_status,l3_views,l3_tracks,l3_mature,l3_pairs,l3_inliers,"
           "l3_ba_points,l3_ba_pixels,l3_holdout,l3_ms,l3_capture_ms,"
           "l3_extra_points,l3_sigma_m,l3_tilt_rad\n"
        << std::setprecision(16);
    if (!poses || !queries) throw std::runtime_error("Cannot open VI map logs");
    initialization_ms = Milliseconds(started);
    std::clog << "VI map loaded, revision " << base.revision << ", "
              << base.places.size() << " places, " << base.points.size()
              << " points in " << initialization_ms << " ms" << std::endl;
    if (!synchronous) {
      // FLANN samples the thread-local OpenCV RNG. Preserve lookup behavior
      // without consuming the VI frontend's random sequence.
      worker = std::thread([this, rng = cv::theRNG()] {
        cv::theRNG() = rng;
        Run();
      });
    }
  }

  ~Impl() { Stop(false); }

  void Stop(bool drain) {
    if (!worker.joinable()) return;
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (!drain) pending.reset();
      stopping = true;
    }
    ready.notify_one();
    worker.join();
  }

  Result Process(Query q) {
    const auto start = Clock::now();
    auto f = detector.ExtractLocal(q.gray, q.mask);
    double extract = Milliseconds(start);
    Verification v;
    std::vector<Correspondence> evidence;
    std::vector<SubmapHit> links;
    const bool use_submap = q.snapshot && !ambiguity.active(q.segment);
    if (q.try_projection && q.predicted && !ambiguity.active(q.segment))
      v = index->Track(camera, f, q.odom_from_camera.rotation, *q.predicted);
    if (!v.fix) {
      const auto before = Clock::now();
      detector.Embed(q.gray, f);
      extract += Milliseconds(before);
      v = index->Search(
          camera, f, q.odom_from_camera.rotation,
          ambiguity.checking_tracks(q.segment) ? std::nullopt : q.predicted,
          matcher.get(), &evidence,
          config.vi_map_fast_match ? RecoveryMode::kFast : RecoveryMode::kFull,
          use_submap ? &links : nullptr);
    }
    sequence_recovery.Resolve(camera, q.segment, q.stamp, q.odom_from_camera,
                              std::move(evidence), v);
    if (config.ViMapSubmaps())
      submap_recovery.Resolve(camera, base, q.segment, q.stamp,
                              q.odom_from_camera, f, std::move(links),
                              use_submap ? q.snapshot.get() : nullptr, v);
    if (v.l3.attempted && v.ambiguous) sequence_recovery = {};
    q.snapshot.reset();
    ambiguity.Check(*index, camera, f, q.segment, q.stamp, q.odom_from_camera,
                    v, q.tracking ? q.predicted : std::nullopt);
    q.gray.release();
    q.mask.release();
    return {std::move(q), std::move(v), extract, Milliseconds(start) - extract};
  }

  // In online mode the worker owns the index until Drain joins it.
  // Advance and the IMU subscriber depend only on the validated archive.
  // The newest exposure may already be waiting when construction finishes.
  void BuildIndex() {
    const auto start = Clock::now();
    index = std::make_unique<PlaceIndex>(base);
    index_ms = Milliseconds(start);
    index_ready_ms = Milliseconds(started);
  }

  void Run() {
    try {
      BuildIndex();
      for (;;) {
        std::optional<Query> q;
        {
          std::unique_lock<std::mutex> lock(mutex);
          ready.wait(lock, [&] { return stopping || pending.has_value(); });
          if (!pending) return;
          q.swap(pending);
        }
        auto result = Process(std::move(*q));
        std::lock_guard<std::mutex> lock(mutex);
        if (completed.size() == 2) completed.pop_front();
        completed.push_back(std::move(result));
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex);
      failure = std::current_exception();
    }
  }

  void Consume(const Result& result) {
    const auto& q = result.query;
    const auto& v = result.verification;
    const auto& hit = v.fix;
    const auto age = now - q.stamp;
    const bool late = segment != q.segment || age > kMaxAge || age < 0;
    ++processed;
    stale += late;
    verified += hit.has_value();
    ambiguous += v.ambiguous;
    alternative_tests += v.alternative_tested;
    alternative_hits += v.alternative_found;
    awaiting_unique += v.awaiting_unique;
    inconclusive += v.alternative_inconclusive;
    covisibility_resolved += v.covisibility_resolved;
    if (!late && (v.ambiguous || v.awaiting_unique)) fusion.CancelPending();
    const auto previous_corrections = fusion.linked_corrections();
    const bool accepted =
        hit && !late &&
        fusion.Observe({q.frame, q.stamp, q.odom_from_camera, *hit});
    const bool deferred =
        hit && !late && !accepted && fusion.ConfirmingChange();
    weak_deferred += deferred;
    projected += v.projected;
    learned_pairs += v.learned_pairs;
    sequence_fixes += hit && hit->sequence;
    l3_attempts += v.l3.attempted;
    l3_fixes += hit && hit->submap;
    l3_accepted += accepted && hit->submap;
    joint_fixes += hit && hit->joint_recovery;
    if (!late && !v.projected) {
      if (accepted && !hit->MultiExposure())
        independent_fix = q.stamp;
      else
        independent_fix.reset();
    }
    queries << q.frame << ',' << q.stamp << ',' << v.candidates << ','
            << v.matches << ',' << v.ambiguous << ',' << bool(hit) << ','
            << accepted << ',' << late << ',' << age * 1e-6 << ','
            << result.extract_ms << ',' << result.search_ms << ','
            << (hit ? hit->inliers : 0) << ',' << (hit ? hit->median_px : 0.)
            << ',' << (hit ? hit->tilt_rad : 0.) << ','
            << (hit ? hit->reference : -1) << ',' << v.global_reference << ','
            << v.global_score << ',' << v.projected << ',' << v.learned_pairs
            << ',' << (hit ? hit->position_sigma : 0.) << ','
            << (hit ? hit->cells : 0) << ',' << bool(hit && hit->sequence)
            << ',' << bool(hit && hit->joint_recovery);
    Pose(queries, q.odom_from_camera);
    queries << ',' << deferred;
    if (hit)
      Pose(queries, hit->map_from_camera);
    else
      queries << ",,,,,,,";
    queries << ',' << v.alternative_tested << ',' << v.alternative_found << ','
            << v.awaiting_unique << ',' << v.alternative_inconclusive << ','
            << v.covisibility_resolved << ','
            << (fusion.linked_corrections() != previous_corrections) << ','
            << bool(hit && hit->submap) << ',' << v.l3.status << ','
            << v.l3.views << ',' << v.l3.tracks << ',' << v.l3.mature << ','
            << v.l3.pairs << ',' << v.l3.inliers << ',' << v.l3.bundle_points
            << ',' << v.l3.bundle_pixels << ',' << v.l3.held_out << ','
            << v.l3.ms << ',' << q.capture_ms << ',' << v.l3.expanded << ','
            << v.l3.sigma << ',' << v.l3.tilt << '\n';
  }

  void Collect() {
    std::deque<Result> results;
    std::exception_ptr error;
    {
      std::lock_guard<std::mutex> lock(mutex);
      error.swap(failure);
      results.swap(completed);
    }
    if (error) {
      try {
        std::rethrow_exception(error);
      } catch (const std::exception& e) {
        Disable(e);
        return;
      }
    }
    for (const auto& result : results) Consume(result);
  }

  void Disable(const std::exception& e) {
    query_failed = true;
    fusion.ResetSegment();
    std::clog << "VI map queries disabled, continuing local odometry: "
              << e.what() << '\n';
  }

  void Advance(const StereoImages& image, bool tracked, const CameraPose& bc,
               int64_t offset_ns, uint64_t odometry_segment,
               OnlinePoseSample& sample,
               std::shared_ptr<const SubmapSnapshot> snapshot) {
    // Hard VI resets can occur even when within-run loop closure is off.
    // A new trajectory must establish its own map transform. Do not apply
    // it retroactively to frames from an earlier, disconnected origin.
    if (!segment_count || odometry_segment != segment) {
      if (segment_count)
        segment_start = sample.timestamp_ns;
      else
        first_vi_stamp = sample.timestamp_ns;
      ++segment_count;
      segment = odometry_segment;
      fusion.ResetSegment();
      motion.clear();
      submitted_stamps.clear();
      recent_queries.clear();
      independent_fix.reset();
      last_submitted.reset();
    }
    now = sample.timestamp_ns;
    const auto& ob = sample.odom_from_body;
    if (tracked && (motion.empty() || now - motion.back().stamp >= 300000000))
      motion.push_back({now, ob.Transform(bc.translation)});
    if (!base.revision) return;
    Collect();
    if (!query_failed && tracked &&
        (!last_submitted || now - *last_submitted >= period)) {
      last_submitted = now;
      ++submitted;
      submitted_stamps.push_back(now);
      Query q{sample.frame, now,        segment,        Compose(ob, bc),
              {},           image.left, image.left_mask};
      if (config.ViMapSubmaps()) {
        if (snapshot && snapshot->stamp == now) {
          ++l3_snapshots;
          q.capture_ms = snapshot->capture_ms;
          q.snapshot = std::move(snapshot);
        }
        if (recent_queries.size() == 8)
          recent_queries.erase(recent_queries.begin());
        recent_queries.push_back(sample.frame);
      }
      const auto previous = fusion.Estimate(now, ob);
      if (previous.valid()) q.predicted = Compose(previous.map_from_body, bc);
      q.tracking = previous.state == PriorMapPose::State::kTracking &&
                   previous.inliers >= 24 && fusion.confirmed().size() >= 3;
      // A guided match never renews its own global search deadline. A miss,
      // contradiction, reset or stale prediction reopens all-map search.
      q.try_projection =
          !config.vi_map_full_search && independent_fix &&
          previous.state == PriorMapPose::State::kTracking &&
          now - *independent_fix < std::min<int64_t>(2500000000LL, 6 * period);
      if (synchronous) {
        try {
          Consume(Process(std::move(q)));
        } catch (const std::exception& e) {
          Disable(e);
        }
      } else {
        // Latest-only queue. Publishing VI and IMU samples never waits for
        // feature extraction, search or an older job to finish.
        {
          std::lock_guard<std::mutex> lock(mutex);
          pending = std::move(q);
        }
        ready.notify_one();
      }
    }
    auto state = std::make_shared<PriorMapPose>(fusion.Estimate(now, ob));
    state->revision = base.revision;
    state->landmarks = display;
    sample.prior_map = state;
    projection.Install(*state, offset_ns,
                       std::chrono::duration_cast<std::chrono::nanoseconds>(
                           Clock::now().time_since_epoch())
                           .count(),
                       segment);
    ++total;
    online_state = state->name();
    if (state->valid()) {
      lock_count = state->epoch;
      if (first_lock_frame < 0) {
        first_lock_frame = sample.frame;
        first_lock_delay = 1.e-9 * (now - first_vi_stamp);
      }
    }
    valid += state->valid();
    poses << sample.frame << ',' << now << ',' << base.revision << ','
          << state->epoch << ',' << state->name() << ',' << state->valid()
          << ',' << state->last_constraint_ns << ',' << state->inliers;
    if (state->valid()) {
      Pose(poses, state->map_from_body);
      Pose(poses, state->map_from_odom);
    } else
      poses << ",,,,,,,,,,,,,,";
    poses << '\n';
  }

  void Finish(const std::vector<StereoFrame>& frames,
              const std::vector<Landmark>& points, bool gravity,
              const PipelineHooks& hooks);
};

namespace {
std::vector<const StereoFrame*> SelectViews(
    const std::vector<StereoFrame>& frames, int64_t segment_start) {
  constexpr size_t kBudget = 384;
  std::vector<const StereoFrame*> chosen;
  for (const auto& f : frames) {
    if (f.timestamp < segment_start) continue;
    if (!f.keyframe || f.status != "tracking" || f.observations.size() < 15)
      continue;
    if (!chosen.empty()) {
      const auto& prev = *chosen.back();
      if (f.timestamp - prev.timestamp < 240000000 ||
          ((prev.pose.Center() - f.pose.Center()).norm() < .10 &&
           (prev.pose.rotation - f.pose.rotation).norm() < .22))
        continue;
    }
    chosen.push_back(&f);
  }
  if (chosen.size() <= kBudget) return chosen;
  std::vector<const StereoFrame*> sampled;
  for (size_t i = 0; i < kBudget; ++i)
    sampled.push_back(chosen[i * (chosen.size() - 1) / (kBudget - 1)]);
  return sampled;
}

// Never select a place used to build the new descriptor index. For the
// cross-session test also withhold every exposure submitted to the online
// worker (including rejected/late results), and sample the overlap only.
std::vector<const StereoFrame*> ValidationViews(
    const std::vector<StereoFrame>& frames, int64_t segment_start,
    const std::vector<int64_t>& submitted, const ViMapSolution* registration) {
  std::vector<const StereoFrame*> eligible;
  for (const auto& f : frames) {
    if (f.timestamp < segment_start || f.keyframe || f.status != "tracking" ||
        f.observations.size() < 15)
      continue;
    if (registration &&
        std::binary_search(submitted.begin(), submitted.end(), f.timestamp))
      continue;
    eligible.push_back(&f);
  }
  if (registration) {
    std::vector<const StereoFrame*> overlap;
    auto begin = eligible.begin();
    for (const auto& knot : registration->knots) {
      const auto next = std::lower_bound(
          begin, eligible.end(), knot.timestamp,
          [](const auto* f, int64_t stamp) { return f->timestamp < stamp; });
      auto best = next;
      if (next != begin &&
          (next == eligible.end() || knot.timestamp - (*(next - 1))->timestamp <
                                         (*next)->timestamp - knot.timestamp))
        --best;
      if (best == eligible.end() ||
          std::abs((*best)->timestamp - knot.timestamp) > 350000000LL)
        continue;
      overlap.push_back(*best);
      begin = best + 1;
    }
    eligible = std::move(overlap);
  }
  const size_t n = std::min<size_t>(registration ? 12 : 16, eligible.size());
  std::vector<const StereoFrame*> sample;
  for (size_t i = 0; i < n; ++i)
    sample.push_back(eligible[(2 * i + 1) * eligible.size() / (2 * n)]);
  return sample;
}

// Select both witnesses before matching, by exposure time alone. Do not
// search successive images until one happens to agree with the candidate.
const StereoFrame* CheckNeighbor(const std::vector<StereoFrame>& frames,
                                 int64_t segment_start, int64_t center,
                                 int direction,
                                 const std::vector<int64_t>& reserved) {
  const StereoFrame* best = nullptr;
  int64_t error = std::numeric_limits<int64_t>::max();
  for (const auto& f : frames) {
    const auto dt = direction * (f.timestamp - center);
    if (dt < 200000000 || dt > 700000000 || f.timestamp < segment_start ||
        f.keyframe || f.status != "tracking" || f.observations.size() < 15 ||
        std::binary_search(reserved.begin(), reserved.end(), f.timestamp))
      continue;
    const auto delta = std::abs(dt - 400000000);
    if (delta < error) {
      best = &f;
      error = delta;
    }
  }
  return best;
}

void WriteFinal(const fs::path& file,
                const std::vector<TrajectoryPoseRow>& trajectory,
                const ViMapSolution& registration, int64_t segment_start) {
  std::ofstream out(file);
  if (!out) throw std::runtime_error("Cannot open VI map trajectory");
  out << "frame,timestamp_ns,tx,ty,tz,qx,qy,qz,qw\n" << std::setprecision(16);
  for (size_t i = 0; i < trajectory.size(); ++i) {
    const auto& row = trajectory[i];
    if (row.timestamp < segment_start || row.status == "placeholder" ||
        !row.valid)
      continue;
    out << i << ',' << row.timestamp;
    Pose(out, registration.Apply(row.timestamp, Inverse(row.pose)));
    out << '\n';
  }
  Close(out);
}
}  // namespace

void Session::Impl::Finish(const std::vector<StereoFrame>& frames,
                           const std::vector<Landmark>& points, bool gravity,
                           const PipelineHooks& hooks) {
  const auto start = Clock::now();
  const auto& checkpoint = hooks.cancel_checkpoint;
  const auto check = [&] {
    if (checkpoint) checkpoint();
  };
  check();
  const auto& anchors = fusion.confirmed();
  const auto audit = AuditMotion(frames, motion);
  bool used_odom = false;
  bool detached = false;
  const char* submap = "none";
  VerificationQuality prior_quality, quality;
  int multi = 0, isolated = 0;
  std::vector<int64_t> reserved;
  std::ofstream checks;
  const auto status = [&](const char* action, const char* reason,
                          const PlaceMap& map, size_t constraints = 0) {
    Close(checks);
    std::ofstream report(output / "vi_map_status.json");
    if (!report) throw std::runtime_error("Cannot write VI map status");
    report << "{\n  \"action\":\"" << action << "\", \"reason\":\"" << reason
           << "\",\n  \"features\":\""
           << (detector.signature() ? "xfeat" : "orb") << "\", \"retrieval\":\""
           << (detector.retrieval_signature() ? "onnx" : "local")
           << "\", \"local_model_id\":\"" << detector.signature()
           << "\", \"retrieval_model_id\":\"" << detector.retrieval_signature()
           << "\", \"revision\":" << map.revision
           << ", \"loaded_revision\":" << base.revision << ", \"fast_match\":"
           << (config.vi_map_fast_match ? "true" : "false")
           << ", \"query_hz\":" << config.ViMapQueryHz()
           << ", \"segments\":" << segment_count
           << ", \"active_segment\":" << segment << ",\n  \"online_state\":\""
           << (!base.revision ? "mapping"
               : query_failed ? "disabled"
                              : online_state)
           << "\", \"first_lock_frame\":" << first_lock_frame
           << ", \"first_lock_after_vi_s\":" << first_lock_delay
           << ", \"lock_count\":" << lock_count
           << ",\n  \"motion_pairs\":" << audit.pairs
           << ", \"odom_path_m\":" << audit.odom_metres
           << ", \"survey_path_m\":" << audit.map_metres
           << ", \"max_block_motion_error\":" << audit.worst_block_error
           << ", \"max_baseline_error_m\":" << audit.worst_baseline_metres
           << ", \"max_baseline_ratio\":" << audit.worst_baseline_ratio
           << ", \"metric_motion_ok\":" << (audit.accepted() ? "true" : "false")
           << ",\n  \"places\":" << map.places.size()
           << ", \"points\":" << map.points.size() << ", \"session_submap\":\""
           << submap << "\""
           << ",\n  \"submitted\":" << submitted
           << ", \"processed\":" << processed
           << ", \"dropped\":" << submitted - processed
           << ", \"stale\":" << stale << ", \"projected\":" << projected
           << ", \"learned_pairs\":" << learned_pairs
           << ", \"joint_fixes\":" << joint_fixes
           << ", \"weak_deferred\":" << weak_deferred
           << ", \"ambiguous\":" << ambiguous
           << ", \"alternative_tests\":" << alternative_tests
           << ", \"alternative_hits\":" << alternative_hits
           << ", \"awaiting_unique\":" << awaiting_unique
           << ", \"alternative_inconclusive\":" << inconclusive
           << ", \"covisibility_resolved\":" << covisibility_resolved
           << ", \"linked_corrections\":" << fusion.linked_corrections()
           << ", \"sequence_fixes\":" << sequence_fixes
           << ",\n  \"l3_enabled\":"
           << (config.ViMapSubmaps() && base.revision ? "true" : "false")
           << ", \"l3_snapshots\":" << l3_snapshots
           << ", \"l3_attempts\":" << l3_attempts
           << ", \"l3_fixes\":" << l3_fixes
           << ", \"l3_accepted\":" << l3_accepted
           << ",\n  \"verified\":" << verified
           << ", \"confirmed\":" << fusion.total_confirmed()
           << ", \"active_confirmed\":" << anchors.size()
           << ", \"graph_constraints\":" << constraints
           << ", \"graph_motion\":\""
           << (!constraints ? "none"
               : used_odom  ? "vi_odometry"
                            : "final_map")
           << "\""
           << ",\n  \"prior_holdout_tested\":" << prior_quality.tested
           << ", \"prior_holdout_consistent\":" << prior_quality.consistent
           << ", \"prior_holdout_conflicts\":" << prior_quality.conflicts
           << ",\n  \"holdout_tested\":" << quality.tested
           << ", \"holdout_consistent\":" << quality.consistent
           << ", \"holdout_conflicts\":" << quality.conflicts
           << ", \"holdout_ambiguous\":" << multi
           << ", \"holdout_isolated\":" << isolated
           << ",\n  \"valid_poses\":" << valid << ", \"published\":" << total
           << ", \"initialization_ms\":" << initialization_ms
           << ", \"index_ms\":" << index_ms
           << ", \"index_ready_ms\":" << index_ready_ms << ", \"index_async\":"
           << (base.revision && !synchronous ? "true" : "false")
           << ", \"finalization_ms\":" << Milliseconds(start) << "\n}\n";
    Close(report);
    std::clog << "VI map " << action << " (" << reason << "), revision "
              << map.revision << ", " << map.places.size() << " places, "
              << map.points.size() << " points, " << fusion.total_confirmed()
              << " confirmed queries" << std::endl;
  };
  if (query_failed) return status("unchanged", "query_failed", base);
  if (!gravity) return status("unchanged", "no_gravity", base);
  if (!audit.accepted())
    return status(config.vi_map_readonly ? "readonly" : "unchanged",
                  audit.pairs < 2 ? "insufficient_vi_motion"
                                  : "inconsistent_metric_motion",
                  base);
  ViMapSolution registration;
  const auto& stamps = reader.timestamps();
  const auto evaluate = [&](PlaceIndex& database, VerificationQuality& scores,
                            bool previous) {
    if (!checks.is_open()) {
      checks.open(output / "vi_map_checks.csv");
      if (!checks)
        throw std::runtime_error("Cannot open VI map validation log");
      checks << "map,timestamp_ns,verified,consistent,conflict,reference,"
                "inliers,translation_m,angle_rad,ambiguous,isolated,"
                "before_ns,after_ns\n";
    }
    const auto selected =
        ValidationViews(frames, segment_start, submitted_stamps,
                        previous ? &registration : nullptr);
    for (const auto* f : selected) reserved.push_back(f->timestamp);
    const auto read = [&](const StereoFrame& f) {
      check();
      const auto it =
          std::lower_bound(stamps.begin(), stamps.end(), f.timestamp);
      if (it == stamps.end() || *it != f.timestamp)
        throw std::runtime_error("VI map check missing its exposure");
      const auto images = reader.Read(static_cast<int>(it - stamps.begin()));
      const auto local = Inverse(f.pose);
      return CheckView{local, registration.Apply(f.timestamp, local),
                       detector.Extract(images.left, images.left_mask)};
    };
    for (const auto* f : selected) {
      const auto view = read(*f);
      const auto& expected = view.expected;
      // Do not use the expected pose to select the images or correspondences.
      const auto observed =
          database.Search(camera, view.features, view.local.rotation, {},
                          previous ? matcher.get() : nullptr);
      const auto& hit = observed.fix;
      const auto before = scores;
      bool abstain = false;
      int64_t left = 0, right = 0;
      // Only one isolated tie can abstain in a registered extension. The
      // immutable prior, first survey and independent submaps stay strict.
      if (!previous && observed.ambiguous) ++multi;
      if (!previous && observed.ambiguous && multi == 1 &&
          prior_quality.accepted() && observed.alternatives &&
          !observed.additional_rival) {
        reserved.insert(reserved.end(), submitted_stamps.begin(),
                        submitted_stamps.end());
        std::sort(reserved.begin(), reserved.end());
        const auto* a =
            CheckNeighbor(frames, segment_start, f->timestamp, -1, reserved);
        const auto* b =
            CheckNeighbor(frames, segment_start, f->timestamp, 1, reserved);
        if (a && b) {
          left = a->timestamp;
          right = b->timestamp;
          const auto earlier = read(*a);
          const auto later = read(*b);
          abstain = IsolatedAmbiguity(database, camera, observed, view.local,
                                      expected, earlier, later);
          isolated += abstain;
        }
      }
      scores.Record(expected, hit, observed.ambiguous && !abstain);
      checks << (previous ? "prior" : "candidate") << ',' << f->timestamp << ','
             << bool(hit) << ',' << scores.consistent - before.consistent << ','
             << scores.conflicts - before.conflicts;
      if (hit) {
        const auto& solved = hit->map_from_camera;
        checks << ',' << hit->reference << ',' << hit->inliers << ','
               << (solved.translation - expected.translation).norm() << ','
               << Eigen::AngleAxisd(solved.rotation.transpose() *
                                    expected.rotation)
                      .angle();
      } else
        checks << ",,,,";
      checks << ',' << observed.ambiguous << ',' << abstain << ',' << left
             << ',' << right << '\n';
    }
  };
  if (index) {
    auto graph = Register(frames, anchors, checkpoint, &used_odom);
    if (!graph) {
      if (config.vi_map_readonly)
        return status("readonly", "no_consistent_registration", base);
      // The vehicle may have been moved to a completely different site.
      // Keep a separate first revision in its own metric gauge. Never apply
      // a tentative transform to its points, or replace a previous side file.
      detached = true;
    } else {
      registration = std::move(*graph);
      // A coherent but misplaced new submap could pass its own holdout.
      // Check unused frames against the immutable prior before any merging.
      evaluate(*index, prior_quality, true);
      if (!prior_quality.accepted())
        return status(config.vi_map_readonly ? "readonly" : "unchanged",
                      "prior_holdout_failed", base, registration.knots.size());
      WriteFinal(output / "vi_map_final.csv", body_trajectory, registration,
                 segment_start);
      if (config.vi_map_readonly)
        return status("readonly", "localized", base, registration.knots.size());
    }
    index.reset();
  }

  const auto chosen = SelectViews(frames, segment_start);
  std::vector<MappingView> views;
  for (const auto* f : chosen) {
    check();
    if (hooks.stage && views.size() % 12 == 0)
      hooks.stage("vi_map", static_cast<int>(views.size()), chosen.size());
    const auto it =
        std::lower_bound(stamps.begin(), stamps.end(), f->timestamp);
    if (it == stamps.end() || *it != f->timestamp)
      throw std::runtime_error("VI map keyframe missing its exposure");
    const auto images = reader.Read(static_cast<int>(it - stamps.begin()));
    const auto mc = registration.Apply(f->timestamp, Inverse(f->pose));
    MappingView view{
        f->timestamp, mc, detector.Extract(images.left, images.left_mask), {}};
    const auto mu = Compose(mc, f->pose);
    for (const auto& o : f->observations) {
      if (o.point < 0 || static_cast<size_t>(o.point) >= points.size())
        continue;
      view.measured.push_back(
          {o.point, o.pixel, mu.Transform(points[o.point].position)});
    }
    views.push_back(std::move(view));
  }
  if (hooks.stage) hooks.stage("vi_map", chosen.size(), chosen.size());
  auto fresh = Triangulate(camera, views, detector.signature(),
                           detached ? 1 : base.revision + 1, checkpoint);
  fresh.retrieval_signature = detector.retrieval_signature();
  views.clear();
  if (fresh.points.size() < 80 || fresh.places.size() < 4)
    return status("unchanged", "insufficient_geometry", base,
                  registration.knots.size());
  if (base.revision && !detached) {
    auto merged = Merge(base, fresh, checkpoint);
    if (!merged)
      return status("unchanged", "insufficient_overlap_or_capacity", base,
                    registration.knots.size());
    fresh = std::move(*merged);
  }
  {
    PlaceIndex candidate(fresh);
    evaluate(candidate, quality, false);
  }
  Close(checks);
  if (!quality.accepted())
    return status("unchanged", "holdout_failed", base,
                  registration.knots.size());
  check();
  if (detached) {
    const auto file = output / "vi_map_unaligned.vimap";
    if (fs::exists(fs::symlink_status(file)) ||
        fs::exists(fs::symlink_status(file.string() + ".prev"))) {
      submap = "already_exists";
    } else {
      StoreMap(file, fresh, 0, checkpoint);
      submap = "vi_map_unaligned.vimap";
    }
    return status("unchanged", "no_consistent_registration", base);
  }
  StoreMap(config.vi_map, fresh, base.digest, checkpoint);
  status(base.revision ? "updated" : "created", "ok", fresh,
         registration.knots.size());
}

Session::Session(const StereoSequence& reader, const StereoConfig& config,
                 const fs::path& output, bool sync)
    : impl_(std::make_unique<Impl>(reader, config, output, sync)) {}
Session::~Session() = default;

std::shared_ptr<const SubmapSnapshot> Session::CaptureLocal(
    const LocalMappingBackend& backend, int frame, int64_t stamp, double scale,
    uint64_t segment) const {
  // The main thread has handed the frame to the mapping owner and is
  // waiting for this commit. None of these counters is owned by the query
  // worker. Do not copy the whole map or make a blocking owner request.
  const auto& s = *impl_;
  if (!s.base.revision || !s.config.ViMapSubmaps() || s.query_failed ||
      (s.segment == segment && s.last_submitted &&
       stamp - *s.last_submitted < s.period))
    return {};
  const auto start = Clock::now();
  auto window = std::make_shared<SubmapSnapshot>();
  if (s.segment_count && s.segment == segment)
    *window = CaptureSubmap(backend.Read(), frame, scale, s.recent_queries,
                            s.segment_start);
  else
    window->stamp = stamp;
  window->capture_ms = Milliseconds(start);
  return window;
}

void Session::Advance(const StereoImages& images, bool tracked,
                      const CameraPose& bc, int64_t offset_ns,
                      uint64_t odometry_segment, OnlinePoseSample& sample,
                      std::shared_ptr<const SubmapSnapshot> snapshot) {
  impl_->Advance(images, tracked, bc, offset_ns, odometry_segment, sample,
                 std::move(snapshot));
}

ImuOdometryCallback Session::Subscriber(const PipelineHooks& hooks) {
  if (!impl_->base.revision) return hooks.imu_odometry;
  auto& log = impl_->imu;
  log.open(impl_->output / "vi_map_imu.csv");
  log << "timestamp_ns,segment,epoch,state,valid,last_constraint_ns,tx,ty,tz,"
         "qx,qy,qz,qw\n"
      << std::setprecision(16);
  if (!log) throw std::runtime_error("Cannot open prior IMU log");
  // Runs on ImuPlayback's delivery thread (or the explicit offline replay).
  // Neither a disk write nor a slow subscriber can stall IMU integration.
  return [this, local = hooks.imu_odometry,
          global = hooks.prior_imu_odometry](const ImuOdometrySample& sample) {
    if (local) local(sample);
    const auto pose = impl_->projection.Project(sample);
    if (global) global(pose);
    auto& out = impl_->imu;
    out << sample.timestamp_ns << ',' << sample.segment << ',' << pose.epoch
        << ',' << pose.name() << ',' << pose.valid() << ','
        << pose.last_constraint_ns;
    if (pose.valid())
      Pose(out, pose.map_from_body);
    else
      out << ",,,,,,,";
    out << '\n';
  };
}
void Session::Drain() {
  impl_->Stop(true);
  impl_->Collect();
  Close(impl_->poses);
  Close(impl_->queries);
  Close(impl_->imu);
}

void Session::SetBodyTrajectory(std::vector<TrajectoryPoseRow> rows) {
  if (impl_->base.revision) impl_->body_trajectory = std::move(rows);
}

void Session::Finish(const std::vector<StereoFrame>& frames,
                     const std::vector<Landmark>& points, bool gravity,
                     const PipelineHooks& hooks) {
  impl_->Finish(frames, points, gravity, hooks);
}

}  // namespace keyframe::prior
