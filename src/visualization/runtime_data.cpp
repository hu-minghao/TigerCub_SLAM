#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "tiger_vslam/runtime_metrics.h"
#include "tiger_vslam/stereo_model_context.h"

namespace keyframe {
RuntimeMotion SummarizeMotion(const std::vector<RuntimePose>& trajectory) {
  RuntimeMotion result;
  if (trajectory.empty()) return result;
  const auto& current = trajectory.back();
  const Matrix3 rotation = current.pose.rotation.transpose();
  const double degrees = 180 / std::acos(-1.0);
  const double horizontal = std::hypot(rotation(0, 0), rotation(1, 0));
  const double roll =
      horizontal > 1e-8 ? std::atan2(rotation(2, 1), rotation(2, 2)) : 0;
  const double yaw = horizontal > 1e-8
                         ? std::atan2(rotation(1, 0), rotation(0, 0))
                         : std::atan2(-rotation(0, 1), rotation(1, 1));
  result.position = current.pose.Center();
  result.rpy_degrees =
      Vector3(roll, std::atan2(-rotation(2, 0), horizontal), yaw) * degrees;
  result.pose_valid = true;
  const int64_t boundary = current.timestamp - 2000000000;
  if (boundary < trajectory.front().timestamp) return result;
  const auto end = std::lower_bound(
      trajectory.begin(), trajectory.end(), boundary,
      [](const RuntimePose& p, int64_t t) { return p.timestamp < t; });
  Vector3 start = end->pose.Center();
  Eigen::Quaterniond start_rotation(end->pose.rotation.transpose());
  if (end->timestamp != boundary) {
    const auto previous = end - 1;
    const double fraction = double(boundary - previous->timestamp) /
                            (end->timestamp - previous->timestamp);
    start =
        previous->pose.Center() + fraction * (start - previous->pose.Center());
    start_rotation = Eigen::Quaterniond(previous->pose.rotation.transpose())
                         .slerp(fraction, start_rotation);
  }
  Vector3 previous = start;
  for (auto it = end; it != trajectory.end(); ++it) {
    const Vector3 position = it->pose.Center();
    result.path_m += (position - previous).norm();
    previous = position;
  }
  result.displacement_m = (result.position - start).norm();
  result.rotation_degrees = Eigen::AngleAxisd(start_rotation.conjugate() *
                                              Eigen::Quaterniond(rotation))
                                .angle() *
                            degrees;
  result.interval_valid = true;
  result.speed_mps = result.path_m / 2.0;
  return result;
}

// Optional receiver telemetry is strictly a display input. Match the original
// receiver clock exactly, with one row of lookahead and no interpolation.
struct RuntimeRecorder::ReceiverLog {
  std::ifstream stream;
  int64_t timestamp_ns = -1;
  RuntimeReceiverQuality quality;

  explicit ReceiverLog(const std::filesystem::path& path) : stream(path) {
    std::string line;
    if (std::getline(stream, line) && !line.empty() && line.back() == '\r')
      line.pop_back();
    if (line != "timestamp_ns,satellite_count,position_accuracy_m,navigation_status,position_mode")
      stream.close();
  }

  std::optional<RuntimeReceiverQuality> At(int64_t stamp) {
    while (timestamp_ns < stamp) {
      std::string line;
      if (!std::getline(stream, line)) return {};
      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream row(line);
      int64_t t;
      RuntimeReceiverQuality q;
      if (!(row >> t >> q.satellites >> q.position_accuracy_m >>
            q.navigation_status >> q.position_mode) ||
          t <= timestamp_ns || q.satellites < 0 || !std::isfinite(q.position_accuracy_m))
        continue;
      timestamp_ns = t;
      quality = q;
    }
    if (timestamp_ns == stamp) return quality;
    return {};
  }
};

void RuntimeRecorder::OpenReceiverLog(const std::filesystem::path& path) {
  receiver_log_ = std::make_unique<ReceiverLog>(path);
}

RuntimeRecorder::RuntimeRecorder(const std::filesystem::path& dataset,
                                 bool scale_align, const std::filesystem::path& rtk)
    : evaluator_(std::make_unique<RuntimeEvaluator>(dataset, rtk)),
      scale_align_(scale_align) {}
RuntimeRecorder::~RuntimeRecorder() = default;
void RuntimeRecorder::Start(const EurocReader& reader, int count) {
  reader_ = &reader;
  total_ = count;
  input_total_ = static_cast<int>(reader.timestamps().size());
  first_ = reader.timestamps().front();
  rectification_ = reader.rectification();
  image_mode_ = reader.imageMode();
  const auto pose = [](const Eigen::Matrix4d& t) {
    return CameraPose{t.topLeftCorner<3, 3>(), t.topRightCorner<3, 1>()};
  };
  const auto& physical = *reader.physicalModel();
  body_from_cam0_ = pose(physical.bodyFromLeft());
  cam0_from_cam1_.reset();
  if (!reader.monocular())
    cam0_from_cam1_ = Compose(Inverse(*body_from_cam0_), pose(physical.bodyFromRight()));
}
namespace {
std::vector<RuntimePose> DisplayTrajectory(
    const std::vector<StereoFrame>& frames, const Matrix3& rectification) {
  std::vector<RuntimePose> trajectory;
  trajectory.reserve(frames.size());
  for (const auto& frame : frames) {
    if (frame.status == "placeholder") continue;
    auto pose = frame.pose;
    // Runtime evaluator and export both use physical cam0 orientation.
    pose.rotation =
        (frame.pose.rotation.transpose() * rectification).transpose();
    pose.translation = -pose.rotation * frame.pose.Center();
    trajectory.push_back({frame.timestamp, pose, frame.keyframe, frame.id});
  }
  return trajectory;
}

TrajectoryErrorSummary ErrorSummary(const RuntimeMetrics& metrics) {
  TrajectoryErrorSummary result;
  if (metrics.ate_valid) result.ate_cm = metrics.ate_cm;
  if (metrics.pairs > 0) {
    result.translation_cm = metrics.translation_cm;
    result.rotation_deg = metrics.rotation_deg;
  }
  return result;
}

std::vector<RuntimeLandmark> DisplayLandmarks(
    const std::vector<Landmark>& points,
    const std::vector<LandmarkDisplaySample>& display,
    const std::vector<Observation>& observations) {
  std::unordered_map<int, bool> current;
  for (const auto& observation : observations)
    current[observation.point] |= observation.right >= 0;
  const auto role = [&](int id) {
    const auto found = current.find(id);
    if (found == current.end()) return LandmarkObservationRole::kMapOnly;
    return found->second ? LandmarkObservationRole::kCurrentStereo
                         : LandmarkObservationRole::kCurrentMono;
  };
  std::vector<RuntimeLandmark> result;
  if (!display.empty()) {
    result.reserve(display.size());
    for (const auto& sample : display)
      result.push_back({sample.position, sample.state, role(sample.id)});
  } else {
    const size_t stride = std::max<size_t>(1, (points.size() + 1999) / 2000);
    for (size_t id = 0; id < points.size(); id += stride)
      if (points[id].position.allFinite())
        result.push_back({points[id].position, std::nullopt, role(id)});
  }
  return result;
}
}  // namespace

RuntimeBaseline CaptureRuntimeBaseline(const std::vector<StereoFrame>& frames,
                                       const Matrix3& rectification,
                                       const FinalMapTransform& transform) {
  return {DisplayTrajectory(frames, rectification), transform};
}

void RuntimeRecorder::RecordFinalLoopComparison(
    FinalLoopStatus status, const std::vector<StereoFrame>& before,
    const std::vector<StereoFrame>& after) {
  final_loop_comparison_ = {status, {}, {}};
  before_final_loop_.clear();
  if (status != FinalLoopStatus::kCommitted) return;
  before_final_loop_ = DisplayTrajectory(before, rectification_);
  final_loop_comparison_.before =
      ErrorSummary(evaluator_->Evaluate(before_final_loop_, true, scale_align_));
  final_loop_comparison_.after = ErrorSummary(
      evaluator_->Evaluate(DisplayTrajectory(after, rectification_), true,
                                  scale_align_));
}

void RuntimeRecorder::RecordOdometry(
    int64_t stamp, const CameraPose& odom_from_body, int frame,
    const std::optional<GlobalPose>& global,
    const std::optional<CameraPose>& body_from_cam0,
    double map_meters_per_unit, const std::shared_ptr<const ViMapUpdate>& vi_map,
    const std::shared_ptr<const PriorMapPose>& prior) {
  if (!online_.empty() && stamp <= online_.back().timestamp) return;
  // RuntimePose is sensor-from-world. The first publication is immutable,
  // including when later loop closures revise the live map.
  online_.push_back({stamp, Inverse(odom_from_body)});
  if (prior && prior->valid() && prior->timestamp_ns == stamp && (global || vi_map)) {
    // Use a single common exposure. Following the latest registration on
    // every paint would move the old cloud and hide online corrections.
    if (!scene_from_prior_) {
      const auto scene_from_body = global ? global->enu_from_body : vi_map->Global(odom_from_body);
      scene_from_prior_ = Compose(scene_from_body, Inverse(prior->map_from_body));
    }
    prior_track_.push_back({frame, prior->epoch,
                            scene_from_prior_->Transform(prior->map_from_body.translation),
                            prior->coasting()});
  }
  if (vi_map && !global) {
    vi_map_.Append(frame, stamp, odom_from_body, *vi_map);
    vi_global_.push_back({stamp, Inverse(vi_map->Global(odom_from_body)), false, frame});
    vi_rigs_.push_back(body_from_cam0.value_or(body_from_cam0_.value_or(CameraPose{})));
    if (evaluator_->PositionOnly()) vi_sensor_times_.push_back(stamp + vi_map->camera_offset_ns);
    vi_metres_per_unit_ = map_meters_per_unit;
  }
  if (global && global->timestamp_ns == stamp) {
    global_.push_back({stamp, Inverse(global->enu_from_body)});
    auto rig = body_from_cam0.value_or(body_from_cam0_.value_or(CameraPose{}));
    rig.rotation = (rig.rotation * rectification_.transpose()).eval();
    global_cameras_.push_back(
        {Compose(global->enu_from_body, rig), map_meters_per_unit});
    global_track_.push_back({frame, global->enu_from_body.translation,
                             global->coasting, global->enu_from_odom});
  }
}

void RuntimeRecorder::RecordGnssInput(GnssEpoch epoch, const GnssSettings& settings) {
  const auto stamp = epoch.timestamp_ns + settings.time_offset_ns;
  if (gnss_input_ && stamp <= gnss_input_->image_timestamp_ns) return;
  bool valid = false;
  if (epoch.fix) {
    const auto& lla = epoch.fix->geodetic;
    // Show the receiver solution even if its uncertainty or innovation
    // disqualifies it for fusion. Do not synthesize a fix from raw signals.
    valid = epoch.fix->status >= 0 && lla.allFinite() &&
            std::abs(lla.x()) <= 90. && std::abs(lla.y()) <= 180. &&
            std::abs(lla.z()) <= 30000.;
    if (valid) {
      const bool start = !gnss_input_ || !gnss_input_->has_position ||
          (stamp - gnss_input_->image_timestamp_ns) * 1.e-9 > settings.coast_after_s;
      pending_gnss_ecef_.push_back({stamp, GnssEcef(lla), start});
    }
  }
  const auto quality = epoch.fix && receiver_log_
                           ? receiver_log_->At(epoch.timestamp_ns) : std::nullopt;
  gnss_input_ = std::make_shared<const RuntimeGnssInput>(
      RuntimeGnssInput{std::move(epoch), stamp, settings.coast_after_s, valid, quality});
}

void RuntimeRecorder::ApplyViMap(RuntimeSnapshot& s,
                                 const std::vector<LandmarkDisplaySample>& display) {
  const auto& poses = vi_map_.Poses();
  if (poses.empty() || s.trajectory.empty() || poses.back().timestamp != s.timestamp) return;
  const double scale = s.final ? 1. : vi_metres_per_unit_;
  const auto camera = [&](int64_t stamp) -> std::optional<CameraPose> {
    const auto it = std::lower_bound(poses.begin(), poses.end(), stamp,
        [](const ViMapTrack::Pose& p, int64_t t) { return p.timestamp < t; });
    if (it == poses.end() || it->timestamp != stamp) return {};
    return Compose(it->world_from_body, vi_rigs_[it - poses.begin()]);
  };
  // Images before gravity initialization can still host landmarks. Use
  // the first common camera to place these in the new metric gauge.
  std::optional<CameraPose> world_from_local;
  for (const auto& p : s.trajectory) {
    auto global = camera(p.timestamp);
    if (!global) continue;
    auto from_local = p.pose;
    from_local.translation *= scale;
    world_from_local = Compose(*global, from_local);
    break;
  }
  if (!world_from_local) return;
  for (auto& p : s.trajectory) {
    if (const auto global = camera(p.timestamp)) {
      p.pose = Inverse(*global);
    } else {
      p.pose.translation *= scale;
      p.pose = Compose(p.pose, Inverse(*world_from_local));
    }
  }
  for (size_t i = 0; i < s.map.size(); ++i) {
    if (i < display.size()) {
      const auto& point = display[i];
      if (const auto host = camera(point.host_timestamp_ns)) {
        // Host rays use the working camera. Apply scale to the point,
        // never to the physical camera-to-IMU lever arm.
        s.map[i].position = host->Transform(rectification_.transpose() *
                                           (scale * point.host_position));
        continue;
      }
    }
    s.map[i].position = world_from_local->Transform(scale * s.map[i].position);
  }
  s.live_vi_map = true;
  s.relative_scale = false;
  s.map_meters_per_unit = 1.;
}

RuntimeMetrics RuntimeRecorder::EvaluateRtk(const std::vector<RuntimePose>& poses,
                                            bool camera, bool terminal) const {
  // Match the same published images as the offline scorer. Initial visual
  // poses have neither a sensor-clock timestamp nor metric body geometry.
  std::vector<RuntimePose> bodies;
  bodies.reserve(vi_global_.size());
  size_t i = 0;
  for (const auto& p : poses) {
    while (i < vi_global_.size() && vi_global_[i].timestamp < p.timestamp) ++i;
    if (i == vi_global_.size()) break;
    if (vi_global_[i].timestamp != p.timestamp) continue;
    auto& body = bodies.emplace_back(p);
    body.timestamp = vi_sensor_times_[i];
    if (camera) body.pose = Compose(terminal ? vi_rigs_.back() : vi_rigs_[i], p.pose);
  }
  return evaluator_->Evaluate(bodies, true, false, RuntimeEvaluator::Target::kBody);
}

void RuntimeRecorder::Geometry(
    RuntimeSnapshot& s, const std::vector<StereoFrame>& frames,
    const std::vector<Landmark>& points, const std::vector<int>& keyframes,
    const std::vector<LandmarkDisplaySample>& display, bool refresh_metrics) {
  s.total = total_;
  s.input_total = input_total_;
  s.relative_scale = scale_align_ && vi_global_.empty();
  s.keyframes = static_cast<int>(keyframes.size());
  s.landmarks = static_cast<int>(points.size());
  s.trajectory = DisplayTrajectory(frames, rectification_);
  s.scene_from_prior = scene_from_prior_;
  s.prior_track = prior_track_;
  s.map = DisplayLandmarks(points, display, frames.back().observations);
  if (!s.global_pose && (!s.final || s.live_vi_map) && !vi_global_.empty()) {
    ApplyViMap(s, display);
    if (last_ && s.online_pose && last_->online_pose &&
        s.online_pose->global_epoch != last_->online_pose->global_epoch)
      refresh_metrics = true;
  }
  if (s.global_pose && !global_.empty() && !display.empty()) {
    // The host and point are sampled together. A new ENU correction can
    // move the current camera without rotating an entire historical cloud
    // about it. Re-evaluate local coordinates after every real BA update.
    const auto camera = [&](int64_t stamp) -> const GlobalCamera* {
      const auto i = std::lower_bound(
          global_.begin(), global_.end(), stamp,
          [](const RuntimePose& p, int64_t t) { return p.timestamp < t; });
      return i != global_.end() && i->timestamp == stamp
                 ? &global_cameras_[i - global_.begin()]
                 : nullptr;
    };
    // Some landmarks predate receiver alignment or were loaded from an
    // archive. Reference those to the first common exposure in this sample.
    const auto first =
        std::find_if(frames.begin(), frames.end(), [&](const auto& f) {
          return f.status != "placeholder" && camera(f.timestamp);
        });
    const auto* fallback =
        first == frames.end() ? nullptr : camera(first->timestamp);
    for (size_t i = 0; i < display.size(); ++i) {
      const auto& sample = display[i];
      const auto* host = camera(sample.host_timestamp_ns);
      const auto* anchor = host ? host : fallback;
      if (!anchor) continue;
      const Vector3 pc =
          host ? sample.host_position : first->pose.Transform(sample.position);
      const double scale = s.final ? 1. : anchor->meters_per_unit;
      s.map[i].enu = anchor->enu_from_working.Transform(scale * pc);
    }
  }
  if (refresh_metrics || !last_) {
    s.metrics = evaluator_->PositionOnly()
        ? EvaluateRtk(s.trajectory, true, s.final && !s.live_vi_map)
        : evaluator_->Evaluate(s.trajectory, true, s.relative_scale);
    if (s.metrics.ate_valid) {
      const PlotSample sample{s.seconds, s.metrics.ate_cm};
      if (s.final && !ate_history_.empty())
        ate_history_.back() = sample;
      else
        ate_history_.push_back(sample);
    }
    s.metrics.ate = ate_history_;
  } else {
    s.metrics = last_->metrics;
  }
  // Both online streams are metric, independent of the monocular visual
  // map's Sim3 and of any terminal replacement. Preserve their own coverage.
  const auto evaluate = [&](const auto& poses, auto& history, const auto& previous)
      -> std::shared_ptr<const RuntimeMetrics> {
    if (poses.empty()) return {};
    if (!refresh_metrics && previous) return previous;
    auto metrics = std::make_shared<RuntimeMetrics>(evaluator_->PositionOnly()
        ? EvaluateRtk(poses, false)
        : evaluator_->Evaluate(poses, true, false, RuntimeEvaluator::Target::kBody));
    if (metrics->ate_valid && (history.empty() || s.seconds > history.back().seconds))
      history.push_back({s.seconds, metrics->ate_cm});
    metrics->ate = history;
    return metrics;
  };
  s.online_metrics = evaluate(online_, online_ate_history_,
                              last_ ? last_->online_metrics : nullptr);
  s.vi_global_metrics = evaluate(vi_global_, vi_global_ate_,
                                 last_ ? last_->vi_global_metrics : nullptr);
  s.global_metrics = evaluate(global_, global_ate_history_,
                              last_ ? last_->global_metrics : nullptr);
  s.motion = SummarizeMotion(global_.empty() ? s.trajectory : global_);
  s.associations = BuildRuntimeAssociations(frames, keyframes);
  s.tracked = static_cast<int>(std::count_if(
      s.features.begin(), s.features.end(), [](const RuntimeFeature& f) {
        return f.state == FeatureState::kTracked;
      }));
}
std::shared_ptr<RuntimeSnapshot> RuntimeRecorder::Frame(DisplayFrame packet) {
  if (!packet.frame) throw std::invalid_argument("Missing display frame");
  const auto& frame = *packet.frame;
  if (packet.previous && packet.previous->id + 1 == frame.id &&
      (!last_ || last_->frame < packet.previous->id))
    history_.Update(*packet.previous, {});
  std::vector<StereoFrame> frames;
  if (packet.map) frames = packet.map->frames;
  if (!frames.empty() && frames.back().id == frame.id)
    frames.back() = frame;
  else
    frames.push_back(frame);
  const bool refresh_metrics = !last_ || packet.map != evaluated_map_;
  auto snapshot = packet.map
      ? BuildFrame(packet.images, frames, {}, packet.map->keyframe_slots,
                   packet.diagnostics, packet.map->landmarks, refresh_metrics)
      : BuildFrame(packet.images, frames, {}, {}, packet.diagnostics, {},
                   refresh_metrics);
  if (refresh_metrics && packet.map)
    snapshot->display_sample_ms = packet.map->capture_ms;
  evaluated_map_ = std::move(packet.map);
  snapshot->keyframes = static_cast<int>(packet.keyframe_count);
  snapshot->landmarks = static_cast<int>(packet.landmark_count);
  if (packet.body_from_cam0) {
    snapshot->body_from_cam0 = *packet.body_from_cam0;
    snapshot->rig_calibrated = true;
  }
  if (!snapshot->live_vi_map) snapshot->map_meters_per_unit = packet.map_meters_per_unit;
  return snapshot;
}
std::shared_ptr<RuntimeSnapshot> RuntimeRecorder::Frame(
    const StereoImages& images, const std::vector<StereoFrame>& frames,
    const std::vector<Landmark>& points, const std::vector<int>& keyframes,
    const FrameDiagnostics& diagnostics,
    const std::vector<LandmarkDisplaySample>& display) {
  return BuildFrame(images, frames, points, keyframes, diagnostics, display, true);
}

std::shared_ptr<RuntimeSnapshot> RuntimeRecorder::BuildFrame(
    const StereoImages& images, const std::vector<StereoFrame>& frames,
    const std::vector<Landmark>& points, const std::vector<int>& keyframes,
    const FrameDiagnostics& diagnostics,
    const std::vector<LandmarkDisplaySample>& display, bool refresh_metrics) {
  auto s = std::make_shared<RuntimeSnapshot>();
  const auto& frame = frames.back();
  s->frame = frame.id;
  s->timestamp = frame.timestamp;
  s->seconds = (frame.timestamp - first_) * 1e-9;
  s->phase = "tracking";
  s->tracking_status = frame.status;
  s->observations = static_cast<int>(frame.observations.size());
  s->new_points = diagnostics.new_points;
  s->correction = diagnostics.correction;
  s->backend = diagnostics.backend;
  s->online_pose = diagnostics.online_pose;
  if (body_from_cam0_) {
    s->body_from_cam0 = *body_from_cam0_;
    s->rig_calibrated = true;
    s->cam0_from_cam1 = cam0_from_cam1_;
  }
  s->global_pose = diagnostics.global_pose;
  s->gnss_input = gnss_input_;
  if (s->global_pose) {
    s->global_track = std::make_shared<const std::vector<RuntimeGlobalPoint>>(global_track_);
    if (!pending_gnss_ecef_.empty()) {
      const auto& origin = s->global_pose->origin_geodetic;
      const auto center = GnssEcef(origin);
      const auto rotation = GnssEnuFromEcef(origin);
      auto track = std::make_shared<std::vector<RuntimeGnssPoint>>();
      track->reserve((gnss_track_ ? gnss_track_->size() : 0) + pending_gnss_ecef_.size());
      if (gnss_track_) track->assign(gnss_track_->begin(), gnss_track_->end());
      for (const auto& fix : pending_gnss_ecef_)
        track->push_back({fix.timestamp_ns, rotation * (fix.position - center),
                          fix.segment_start});
      pending_gnss_ecef_.clear();
      gnss_track_ = std::move(track);
    }
    s->gnss_track = gnss_track_;
  }
  s->pose = diagnostics.pose;
  s->tracking_state = diagnostics.tracking_state;
  s->tracking_quality = diagnostics.tracking_quality;
  s->relocalized = diagnostics.relocalized;
  s->tracking_reason = diagnostics.tracking_reason;
  s->frame_ms = diagnostics.milliseconds;
  compute_ms_ += s->frame_ms;
  s->compute_fps = compute_ms_ > 0 ? (frame_times_.size() + 1) * 1000 / compute_ms_ : 0;
  s->image_mode = image_mode_;
  s->images = {images.left.clone(), images.right.clone(),
               images.left_exposure_seconds, images.right_exposure_seconds};
  s->loop_edges = loop_edges_;
  s->latest_loop = latest_loop_;
  s->accepted_loops = accepted_loops_;
  s->loop_history = loop_history_;
  s->loop_match = loop_match_;
  s->features = history_.Update(frame, diagnostics);
  for (const auto& f : s->features)
    if (f.stereo) ++s->stereo_matches;
  frame_times_.push_back({s->seconds, s->frame_ms});
  if (s->pose.inputs)
    inlier_rates_.push_back(
        {s->seconds, 100.0 * s->pose.refined_inliers / s->pose.inputs});
  s->frame_times = frame_times_;
  s->inlier_rates = inlier_rates_;
  Geometry(*s, frames, points, keyframes, display, refresh_metrics);
  last_ = s;
  return s;
}
std::shared_ptr<RuntimeSnapshot> RuntimeRecorder::Loop(const LoopEvent& event) {
  latest_loop_ = event;
  loop_history_.push_back(event);
  constexpr size_t kMaxLoopHistory = 200;
  if (loop_history_.size() > kMaxLoopHistory)
    loop_history_.erase(
        loop_history_.begin(),
        loop_history_.begin() + (loop_history_.size() - kMaxLoopHistory));
  if (!event.match_pixels.empty() && event.reference >= 0 &&
      event.current >= 0 && reader_ &&
      event.reference < static_cast<int>(reader_->timestamps().size()) &&
      event.current < static_cast<int>(reader_->timestamps().size())) {
    StereoImages reference = reader_->Read(event.reference);
    StereoImages current = reader_->Read(event.current);
    if (!reference.left.empty() && !current.left.empty()) {
      loop_match_.reference = event.reference;
      loop_match_.current = event.current;
      loop_match_.reference_image = reference.left.clone();
      loop_match_.current_image = current.left.clone();
      loop_match_.matches = event.match_pixels;
      loop_match_.valid = true;
    }
  }
  if (event.accepted && event.reference >= 0 && event.current >= 0) {
    const auto same_pair = [&event](const std::pair<int, int>& edge) {
      return (edge.first == event.reference && edge.second == event.current) ||
             (edge.first == event.current && edge.second == event.reference);
    };
    if (std::none_of(loop_edges_.begin(), loop_edges_.end(), same_pair)) {
      loop_edges_.emplace_back(event.reference, event.current);
      ++accepted_loops_;
    }
  }
  auto snapshot = last_ ? std::make_shared<RuntimeSnapshot>(*last_)
                        : std::make_shared<RuntimeSnapshot>();
  snapshot->loop_edges = loop_edges_;
  snapshot->latest_loop = latest_loop_;
  snapshot->accepted_loops = accepted_loops_;
  snapshot->loop_history = loop_history_;
  snapshot->loop_match = loop_match_;
  last_ = snapshot;
  return snapshot;
}
std::shared_ptr<RuntimeSnapshot> RuntimeRecorder::Finish(
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    const std::vector<int>& keyframes,
    const std::vector<LandmarkDisplaySample>& display, RuntimeBaseline baseline) {
  auto s = last_ ? std::make_shared<RuntimeSnapshot>(*last_)
                 : std::make_shared<RuntimeSnapshot>();
  s->final_loop_comparison = final_loop_comparison_;
  if (s->final_loop_comparison.status == FinalLoopStatus::kPending)
    s->final_loop_comparison.status = FinalLoopStatus::kUnavailable;
  s->phase = "completed";
  // The finished VI map is exported in metres, even for a monocular rig.
  s->map_meters_per_unit = 1.;
  s->final = true;
  if (frames.empty()) return s;
  s->frame = frames.back().id;
  s->timestamp = frames.back().timestamp;
  s->seconds = (s->timestamp - first_) * 1e-9;
  const bool was_live = s->live_vi_map;
  s->live_vi_map = was_live && baseline.transform.keep_live_vi;
  s->final_map_transform = was_live ? FinalMapTransform{} : baseline.transform;
  if (was_live) {
    // Both the last graph snapshot and the batch map already use metres
    // and gravity axes. Never align away a physical correction on finish.
    if (!s->live_vi_map) s->before_refinement = s->trajectory;
  } else if (!baseline.trajectory.empty())
    s->before_refinement = std::move(baseline.trajectory);
  else if (!before_final_loop_.empty())
    s->before_refinement = std::move(before_final_loop_);
  else
    s->before_refinement = s->trajectory;
  // Same gauge and length units as FinishOwnedMap. Never estimate a second
  // alignment from optimized poses: it would hide part of a real correction.
  const auto map_from_gravity = Inverse(s->final_map_transform.gravity_from_map);
  for (auto& before : s->before_refinement) {
    before.pose = Compose(before.pose, map_from_gravity);
    before.pose.translation *= s->final_map_transform.scale;
  }
  FrameDiagnostics final_diagnostics;
  final_diagnostics.accepted = frames.back().observations;
  s->features = history_.Update(frames.back(), final_diagnostics);
  s->observations = static_cast<int>(frames.back().observations.size());
  s->stereo_matches = 0;
  for (const auto& f : s->features)
    if (f.stereo) ++s->stereo_matches;
  Geometry(*s, frames, points, keyframes, display);
  return s;
}
}  // namespace keyframe
