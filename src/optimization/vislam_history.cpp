#include "vislam_history.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "tiger_vslam/image_geometry.h"
#include "tiger_vslam/imu_stationary.h"
#include "tiger_vslam/online_worker.h"
#include "vislam_ground.h"
#include "vislam_history_tracking.h"
#include "vislam_motion_scale.h"
#include "vislam_projection.h"
#include "vislam_reobservation.h"
#include "vislam_revisit_registration.h"

namespace keyframe::inertial {
namespace {
constexpr int64_t kMaxSpacing = 599999000;
constexpr double kRotationStep = .08;
constexpr double kScaleAgreement = .035;
constexpr double kSignificantLogScale = .07;
using Positions = std::unordered_map<int, Vector3>;

CameraPose Body(const State& s) { return {s.Rotation(), s.Position()}; }

// Only an accepted graph can supply the independent wide-angle search.
// Move its scratch buffers once the solver has finished using them.
struct RevisitBatch {
  std::vector<StereoFrame> views;
  std::vector<Landmark> points;
  std::vector<int> ids;
  std::chrono::steady_clock::time_point queued;
};

struct Exposure {
  StereoFrame frame;
  State local;
  State metric;
  std::optional<CameraPose> published;
  Vector3 origin = Vector3::Zero();
  std::vector<Landmark> camera_points;
  std::optional<double> road_height;
  std::optional<double> motion_height;
  std::optional<double> entry_speed;
  // Extra observations use the original landmark ids. Keep them distinct
  // from the matched depths supplied by the local BA.
  std::vector<Observation> recovered;
  bool stationary = false;
  bool aligned = false;
  HistoryEdge edge;
};

Vector3 BodyDisplacement(const State& previous, const State& current,
                         double scale, const Vector3& lever) {
  // Only the camera baseline inherits monocular scale. The IMU-to-camera
  // translation is calibrated in metres and rotates with the body.
  const Vector3 arm = (current.Rotation() - previous.Rotation()) * lever;
  return scale * (current.Position() - previous.Position() + arm) - arm;
}

// Transfer only the newly observed motion. A map refit can change its
// scale. Preserve the camera/IMU lever arm in metres at both ends.
State Transport(const Exposure& previous, const State& local, double scale,
                const CameraPose& bc) {
  const Matrix3 r =
      previous.metric.Rotation() * previous.local.Rotation().transpose();
  const Vector3 delta =
      BodyDisplacement(previous.local, local, scale, bc.translation);
  State result;
  result.SetPose(r * local.Rotation(), previous.metric.Position() + r * delta);
  result.Velocity() = scale * r * local.Velocity();
  result.BiasValues() = previous.metric.BiasValues();
  return result;
}

double PositionSigma(double dt) { return .0005 + .08 * dt + .04 * dt * dt; }

// Compare matched depths in the same exposure, independent of the two
// world origins. Reject a mixture of badly conditioned and mature depths.
std::optional<double> MatchedScale(const ViewProjection& camera,
                                   const Exposure& last,
                                   const StereoFrame& view,
                                   const std::vector<Landmark>& points,
                                   const std::unordered_map<int, size_t>& slots,
                                   const std::vector<size_t>& support) {
  std::vector<double> ratios;
  for (size_t j = 0; j < last.frame.observations.size(); ++j) {
    const auto& o = last.frame.observations[j];
    const auto i = slots.at(o.point);
    if (support[i] < 3 || o.weight < .4) continue;
    const double z = camera.Depth(view.pose.Transform(points[i].position));
    const double original = camera.Depth(last.camera_points[j].position);
    if (z > .3 && original > .3) ratios.push_back(z / original);
  }
  const size_t n = ratios.size();
  if (n <= 20) return std::nullopt;
  std::sort(ratios.begin(), ratios.end());
  const double scale = ratios[n / 2];
  if (scale <= .7 || scale >= 1.3 || ratios[3 * n / 4] - ratios[n / 4] >= .08)
    return std::nullopt;
  return scale;
}

bool Select(const Exposure& last, const StereoFrame& frame,
            const State& previous, const State& current,
            const HistorySchedule& schedule, bool adaptive, bool monocular,
            double scale, const Vector3& lever) {
  const auto dt = frame.timestamp - last.frame.timestamp;
  // Camera timestamps can be rounded by a fraction of a microsecond.
  if (dt < schedule.min_spacing_ns - 1000) {
    if (!adaptive ||
        !HistorySchedule::EarlyView(last.frame, frame, previous, current, monocular))
      return false;
  }
  return HistorySchedule::Baseline(previous, current, dt, scale, lever);
}
}  // namespace

bool HistorySchedule::EarlyView(const StereoFrame& host, const StereoFrame& next,
                                const State& previous, const State& current,
                                bool monocular) {
  if (next.timestamp - host.timestamp < (monocular ? 149999000 : 99999000))
    return false;
  // New points can conceal a loss of temporal support. In monocular
  // mode a short translation also reduces the depth baseline, so spend
  // a slot early only for a turn of at least two normal rotation steps.
  if (monocular && Eigen::AngleAxisd(current.Rotation() *
                                     previous.Rotation().transpose()).angle() <
                        2. * kRotationStep)
    return false;
  return LosingTracks(host, next, monocular ? 60 : 24);
}

bool HistorySchedule::LosingTracks(const StereoFrame& host,
                                   const StereoFrame& current, size_t minimum) {
  std::unordered_set<int> previous;
  previous.reserve(host.observations.size());
  for (const auto& o : host.observations) previous.insert(o.point);
  size_t common = 0;
  for (const auto& o : current.observations)
    if (previous.erase(o.point) && ++common >= minimum) return false;
  return common < minimum;
}

bool HistorySchedule::Baseline(const State& previous, const State& current,
                               int64_t dt, double scale, const Vector3& lever) {
  return dt >= kMaxSpacing ||
         BodyDisplacement(previous, current, scale, lever).norm() >= .12 ||
         Eigen::AngleAxisd(current.Rotation() * previous.Rotation().transpose())
                 .angle() >= kRotationStep;
}

std::optional<ScaleFeedback::Correction> ScaleFeedback::Advance(
    const std::optional<Correction>& proposal, int64_t now,
    const HistorySchedule& schedule, bool shifted,
    std::optional<std::pair<int64_t, double>> depth) {
  // Keep at least half a selection interval between the depth sample and
  // a bootstrap refit. Waiting a whole view can seed another keyframe at
  // the old scale. With a fixed boundary, wait for a full solve interval
  // so a newer depth vote can veto the change.
  if (pending_ && (!pending_->Current(now, -1) ||
                   (depth && depth->first > pending_->timestamp &&
                    std::abs(depth->second - pending_->ratio) >= kScaleAgreement)))
    pending_.reset();
  // A displacement estimate has already passed a multi-baseline check.
  // Reserve one selection interval for delivery, even if it overtakes a
  // pending depth estimate. A newer inconsistent depth can still veto it.
  if (proposal && proposal->Current(now, -1) &&
      (!pending_ || (proposal->from_motion && !pending_->from_motion)))
    pending_ = proposal;
  if (!pending_) return {};
  const auto spacing = schedule.min_spacing_ns;
  const auto period = pending_->from_motion ? spacing
                      : shifted ? 2 * spacing : spacing / 2;
  if (now - pending_->timestamp < period - 1000) return {};
  auto ready = pending_;
  pending_ = proposal && proposal->timestamp > ready->timestamp
                 ? proposal : std::nullopt;
  return ready;
}

std::optional<double> StableDepthRatio(std::array<double, 3> ratios, size_t views,
                                       size_t supported, bool async_rs) {
  if (views < 12 || supported < 40) return {};
  for (double v : ratios)
    if (!(v > .7 && v < 1.3)) return {};
  std::sort(ratios.begin(), ratios.end());
  const double spread = ratios.back() - ratios.front();
  if (spread >= kScaleAgreement) return {};
  // A turn can take almost the entire startup scene out of view before
  // the next fit. Require four times the usual support and half the
  // spread before acting on a significant change one solve earlier.
  if (views < 14 && (!async_rs || supported < 160 || spread >= kScaleAgreement / 2 ||
                     std::abs(std::log(ratios[1])) < kSignificantLogScale))
    return {};
  return ratios[1];
}

bool SignificantDepthChange(double ratio, bool refitted, double accel_step) {
  // The matched-depth votes already tolerate a 3.5% spread. After a
  // successful refit, leave that margin for noise unless the accelerometer
  // discrepancy also exceeds two prior sigmas. Small scale updates still
  // enter the per-exposure transfer. Reciprocal votes get the same test.
  const double margin = refitted && accel_step < 2. * kMonoAccelSigma
                            ? kScaleAgreement : 0.;
  return std::abs(std::log(ratio)) >= kSignificantLogScale + margin;
}

bool RejectAccelSeed(const Bias& bias) {
  return bias.tail<3>().norm() > 4. * kMonoAccelSigma;
}

HistorySchedule HistorySchedule::ForStartup(bool monocular, const Bias& bias, bool vehicle) {
  // A rejected monocular bias seed leaves tilt and depth coupled. Keep
  // more excitation and let all but one boundary state move. Choose once
  // per continuous segment so an update cannot change the retained prior.
  HistorySchedule schedule;
  if (monocular && RejectAccelSeed(bias)) schedule = {64, 1, 300000000, true};
  if (vehicle) {
    // Three fixed car poses span several metres and can freeze a poor
    // speed through a long straight. With forward monocular flow keep
    // more temporal overlap before the nearby road leaves the image.
    schedule.fixed = 1;
    if (monocular) schedule.min_spacing_ns = 150000000;
  }
  return schedule;
}

double CorrectOdometryPosition(const Vector3& prediction, double dt,
                               State& output, bool vehicle) {
  const Vector3 error = output.Position() - prediction;
  const double norm = error.norm();
  if (dt <= 0. || !std::isfinite(norm))
    throw std::invalid_argument("Invalid odometry correction");
  // Only constrain a change of origin due to a new visual posterior.
  // Repeated corrections converge to the metric map. Do not release an
  // accumulated correction in one step when vision returns after a gap.
  // At road speeds the graph can revise several metres of travel. Allow
  // up to 6% of the current displacement as a continuous correction, with
  // a separate cap for a missing exposure and a small floor at rest.
  const double limit = vehicle
      ? std::min(.125, dt) * std::clamp(.06 * output.Velocity().norm(), .1, 1.)
      : 2. * PositionSigma(std::min(.05, dt));
  if (norm > limit) {
    Eigen::Map<Vector3> position(output.pose.data() + 3);
    position = prediction + (limit / norm) * error;
  }
  return std::min(norm, limit);
}

double CorrectVehicleAttitude(const Matrix3& prediction, double dt,
                              const std::pair<double, double>& bias_variance,
                              double gyro_density, State& output) {
  // Predict up to this very exposure, then release only the correction
  // from the long graph. On straight roads its tilt can change considerably
  // as a turn enters or leaves the graph. Choose the time constant where
  // integrated gyro variance (density^2 t + bias variance t^2) reaches
  // the tilt uncertainty of the measured accelerometer bias.
  const double tilt_var = bias_variance.second / VislamWindow::Gravity().squaredNorm();
  const double rate = gyro_density * gyro_density;
  const double tau = std::clamp(2. * tilt_var /
      (rate + std::hypot(rate, 2. * std::sqrt(bias_variance.first * tilt_var))), .1, 6.);
  const Matrix3 graph = output.Rotation();
  const Eigen::AngleAxisd error(graph * prediction.transpose());
  const double step = -std::expm1(-dt / tau) * error.angle();
  const Matrix3 corrected = Eigen::AngleAxisd(step, error.axis()) * prediction;
  output.SetPose(corrected, output.Position());
  output.Velocity() = (corrected * graph.transpose() * output.Velocity()).eval();
  return step;
}

bool GroundStopAnchor::Update(const StereoFrame& frame, bool stationary, State& output) {
  if (!stationary || frame.status != "tracking" || !frame.ground_velocity ||
      !StillGround(*frame.ground_velocity)) {
    position_.reset();
    return false;
  }
  // Match the interval limit in StationaryEvidence. Reacquire the
  // position after a gap even if the first new exposure looks stationary.
  if (!position_ || frame.timestamp <= timestamp_ || frame.timestamp - timestamp_ > 100000000)
    position_ = output.Position();
  timestamp_ = frame.timestamp;
  Eigen::Map<Vector3>(output.pose.data() + 3) = *position_;
  output.Velocity().setZero();
  return true;
}

struct MetricHistory::Impl {
  const StereoSequence& reader;
  const ImuData& imu;
  const StereoConfig& config;
  HistoryPatches patches;
  WideHistory wide;
  HistorySchedule schedule;
  std::optional<MovingBiasSeed> moving_bias;
  RoadCalibration road_calibration, motion_calibration;
  std::optional<double> pending_height;
  RoadScaleCheck road_check;
  GyroRotationCalibration gyro_calibration;
  std::deque<Exposure> history;
  Positions known, tracking;
  TrackingPairs pairs;
  std::optional<CameraPose> camera_from_metric;
  CameraPose published_from_metric;
  using Revision = std::vector<std::pair<int64_t, CameraPose>>;
  std::vector<MetricRefit> refits;
  std::optional<State> current;
  std::optional<State> joint;
  int64_t joint_time = 0;
  std::optional<int64_t> last_output;
  GroundStopAnchor ground_stop;
  // One translation between the first accepted asynchronous graph and
  // the live odometry frame. Revisit offsets evolve independently.
  Vector3 startup_origin = Vector3::Zero();
  size_t pending = 0, updates = 0;
  double depth_scale = 1.;
  std::deque<std::pair<int64_t, double>> ratios;
  MotionScaleCheck displacement;
  std::optional<double> motion_scale;
  std::optional<ScaleCorrection> correction;
  ScaleFeedback feedback;
  bool shifted = false;
  std::ofstream log;
  std::ofstream ground;
  HistoryFit fit;
  size_t recovered = 0;
  double shift = 0., turn = 0.;

  Impl(const StereoSequence& reader, const ImuData& imu,
       const StereoConfig& config, const std::filesystem::path& output)
      : reader(reader),
        imu(imu),
        config(config),
        patches(reader, config) {
    if (output.empty()) return;
    if (config.vehicle_ground) {
      ground.open(output / "vehicle_ground.csv");
      if (!ground) throw std::runtime_error("Cannot write vehicle ground diagnostics");
      ground << "frame,timestamp_ns,speed_mps,support,height_m,scatter_m,depth_scale,"
                "history_height_m,history_points,motion_height_m,calibration_m\n";
    }
    log.open(output / "metric_history.csv");
    if (!log)
      throw std::runtime_error("Cannot write metric history diagnostics");
    log << "frame,timestamp_ns,status,states,first_frame,pixels,supported,"
           "delta_m,"
           "angle_rad,depth_scale,updates,ms,bgx,bgy,bgz,bax,bay,baz,"
           "innovation_m,correction_m,refound,capacity,boundary,recovered,weak_"
           "start,"
           "gyro_excitation_rad_s,gyro_trial,gyro_locked,gyro_rx,gyro_ry,gyro_"
           "rz,revisits,revisit_support,origin_x,origin_y,origin_z,origin_"
           "pending_m,motion_scale,scale_proposal,scale_source,depth_age_s,"
           "joint_age_s,worker_dropped,solve_frame,worker_ms,tracking_mode,"
           "tracking_inliers,tracking_points,trial_rx,trial_ry,trial_rz,proposal_frame,pair_inliers,gyro_applied,"
           "attitude_innovation_rad,attitude_correction_rad";
    if (!config.auxiliary_cameras.empty())
      log << ",auxiliary_pixels,shared_pixels,shared_points";
    WriteCameraRotations(log, config);
    log << '\n'
        << std::setprecision(16);
  }

  void Reset() {
    // The active graph is about to retire as a whole. Keep the physical
    // measurements from completed, observable intervals, never the
    // tentative scale votes, navigation states or motion across the cut.
    for (const auto& old : history)
      if (old.motion_height) motion_calibration.Retire(old.frame.timestamp, *old.motion_height);
    history.clear();
    wide = {};
    gyro_calibration = {};
    patches.ClearHosts();
    known.clear();
    tracking.clear();
    pairs.clear();
    camera_from_metric.reset();
    published_from_metric = {};
    refits.clear();
    current.reset();
    joint.reset();
    // The calibrated sensor is the same after a packet gap. Keep its
    // independent seed and inflate its variance to the new boundary.
    road_check.Clear();
    pending_height.reset();
    last_output.reset();
    ground_stop = {};
    startup_origin.setZero();
    pending = updates = 0;
    depth_scale = 1.;
    ratios.clear();
    displacement = {};
    motion_scale.reset();
    correction.reset();
    feedback = {};
    shifted = false;
  }

  Revision RevisedBodies() const {
    Revision bodies;
    bodies.reserve(history.size());
    for (const auto& e : history)
      bodies.emplace_back(e.frame.timestamp, Body(e.metric));
    return bodies;
  }

  void Refresh(const Revision& bodies) {
    // Match the two bounded histories by time. Either side may have
    // compacted a different stationary knot while the worker was busy.
    refits.clear();
    auto old = history.begin();
    for (const auto& [time, body] : bodies) {
      while (old != history.end() && old->frame.timestamp < time) ++old;
      if (old == history.end()) break;
      if (old->frame.timestamp != time || !old->published) continue;
      // Bootstrap can fix its origin several seconds before the first
      // published body. Choose the common translation once, at the first
      // exposure present in both streams. Leave gravity, yaw, velocity
      // and all relative displacements at their optimized values.
      if (!joint && refits.empty())
        startup_origin = old->published->translation - body.translation - old->origin;
      CameraPose revised = body;
      revised.translation += startup_origin + old->origin;
      refits.push_back({time, Compose(revised, Inverse(*old->published))});
    }
  }

  void Rebase(const Sim3& change, const Vector3& arm) {
    // The correction can arrive between two selected exposures. Rescale
    // the actual camera centres and cached depths in their own timestamps.
    for (auto& e : history) {
      auto& s = e.local;
      const Vector3 camera = s.Position() + s.Rotation() * arm;
      const Matrix3 r = change.rotation * s.Rotation();
      s.SetPose(r, change * camera - r * arm);
      s.Velocity() = (change.scale * change.rotation * s.Velocity()).eval();
      for (auto& p : e.camera_points) p.position *= change.scale;
      // Before the first usable joint fit the two trajectories are the
      // same. Scaling only one would invalidate every reprojection seed.
      if (config.vehicle_motion && !joint) e.metric = s;
    }
    if (!history.empty()) displacement.Refit(history.back().frame.timestamp);
    if (config.vehicle_motion && !joint)
      depth_scale = 1.;
    else
      depth_scale /= change.scale;
    road_check.Rebase(change.scale);
    ratios.clear();
    correction.reset();
    feedback = {};
  }

  const Matrix3& GyroResponseAt(int64_t timestamp) const {
    static const Matrix3 nominal = Matrix3::Identity();
    return gyro_calibration.ActiveAt(timestamp, config.async_history)
               ? gyro_calibration.Response() : nominal;
  }

  State Predict(const StereoFrame& frame, const State& local,
                const Calibration& calibration,
                HistoryTracking* report = nullptr) const {
    if (history.empty() || !joint) return local;
    const auto& bc = calibration.body_from_camera;
    const auto transfer = Transport(history.back(), local, depth_scale, bc);
    if (report) report->mode = "transport";
    if (frame.timestamp - joint_time > 1500000000LL) return transfer;
    const auto integrate =
        *config.online_vislam == PreintegrationMethod::kTangent
            ? TangentPreintegrate
            : Preintegrate;
    const auto offset = calibration.offset_ns;
    const auto samples =
        imu.Between(joint_time + offset, frame.timestamp + offset);
    const auto delta =
        gyro_calibration.ActiveAt(frame.timestamp, config.async_history)
            ? PreintegrateWithGyroResponse(
                  samples, imu.noise(), joint->BiasValues(),
                  *config.online_vislam, gyro_calibration.Response())
            : integrate(samples, imu.noise(), joint->BiasValues());
    const auto prior = Propagate(*joint, delta, VislamWindow::Gravity(config.gravity_magnitude));
    return TrackMetric(ViewProjection(reader), prior, delta, bc, tracking,
                       frame, transfer, report, &pairs,
                       config.rolling_shutter.value_or(false) ? .5 : 1.5);
  }

  std::optional<double> RoadHeight(double* sigma = nullptr) const {
    // A changing acceleration or a turn can calibrate the physical
    // length independently of the drifting short-window scale. Prefer
    // these retired intervals once enough are available.
    if (const auto h = motion_calibration.Height(
            sigma, std::max(1., config.mono_scale_window_s))) return h;
    return road_calibration.Height(sigma);
  }

  void Append(const StereoFrame& frame, const State& local, const State& metric,
              const CameraPose& bc, const Lookup& lookup, bool stationary,
              std::optional<double> entry_speed) {
    auto& sample = history.emplace_back();
    sample.frame = frame;
    sample.local = local;
    sample.metric = metric;
    sample.stationary = stationary;
    if (!stationary) sample.entry_speed = entry_speed;
    const auto camera = Inverse(Compose(Body(local), bc));
    sample.camera_points.reserve(frame.observations.size());
    for (auto& o : sample.frame.observations) {
      o.binding.reset();
      auto point = lookup(o.point);
      point.position = camera.Transform(point.position);
      sample.camera_points.push_back(point);
    }
    if (config.vehicle_ground && !stationary) {
      sample.motion_height = std::exchange(pending_height, std::nullopt);
      const auto road = MeasureRoad(local, bc.rotation, sample.camera_points);
      if (road) {
        sample.road_height = road->height;
        road_check.Observe(frame.timestamp, road->height);
      }
      if (ground.is_open())
        ground << frame.id << ',' << frame.timestamp << ',' << local.Velocity().norm() << ','
               << (road ? road->support.size() : 0) << ',' << (road ? road->height : 0.) << ','
               << (road ? road->scatter : 0.) << ',' << depth_scale << ','
               << fit.road_height << ',' << fit.road_points << ','
               << sample.motion_height.value_or(0.) << ',' << RoadHeight().value_or(0.) << '\n';
    }
    Compact();
  }

  void Compact() {
    ++pending;
    const auto& metric = history.back().metric;
    // Compaction joins the two IMU intervals from their original packets.
    // Keep a few separated older views through a long stop.
    if (history.size() > schedule.capacity) {
      const size_t boundary = schedule.fixed;
      const auto first = history.front().metric.Position();
      const bool stopped =
          (metric.Position() - history[boundary].metric.Position()).norm() <
          .15;
      if (stopped && (metric.Position() - first).norm() > .3) {
        // Spread retained IMU intervals across the stop. Removing the
        // first stationary sample every time would leave one growing edge.
        size_t drop = boundary;
        int64_t shortest = std::numeric_limits<int64_t>::max();
        for (size_t j = boundary; j + 8 < history.size(); ++j) {
          if ((metric.Position() - history[j].metric.Position()).norm() >= .15)
            continue;
          const int64_t span =
              history[j + 1].frame.timestamp - history[j - 1].frame.timestamp;
          if (span < shortest) {
            shortest = span;
            drop = j;
          }
        }
        history.erase(history.begin() + drop);
      } else {
        const auto& old = history.front();
        if (old.road_height) road_calibration.Retire(old.frame.timestamp, *old.road_height);
        if (old.motion_height) motion_calibration.Retire(old.frame.timestamp, *old.motion_height);
        history.pop_front();
      }
      shifted = true;
    }
  }

  size_t Revisit(const Calibration& calibration, const Check& check) {
    if (!shifted || config.online_calibration || !config.vi_revisits) return 0;
    auto& added = history.back();
    added.frame.pose =
        Inverse(Compose(Body(added.metric), calibration.body_from_camera));
    added.edge.sightings = patches.Revisit(added.frame, check);
    return added.edge.sightings.size();
  }

  struct Timing {
    using Clock = std::chrono::steady_clock;
    Clock::time_point last = Clock::now();
    double revisit = 0., align = 0., fit = 0., archive = 0.;
    double Lap() {
      const auto now = Clock::now();
      const double ms = std::chrono::duration<double, std::milli>(now - last).count();
      last = now;
      return ms;
    }
  };

  bool Solve(Calibration calibration, const Check& check, Timing& timing,
             RevisitBatch* batch = nullptr) {
    pending = 0;
    calibration.scale = 1.;
    const auto& bc = calibration.body_from_camera;
    std::vector<StereoFrame> views;
    std::vector<Landmark> points;
    std::vector<int> ids;
    std::unordered_map<int, size_t> slots;
    std::vector<StationaryWindow> stationary;
    std::vector<HistoryEdge*> intervals;
    Solution seed;
    seed.gravity = VislamWindow::Gravity(config.gravity_magnitude);
    size_t first = history.size();
    for (auto& e : history) {
      intervals.push_back(&e.edge);
      if (!e.aligned) first = std::min(first, views.size());
      auto& view = views.emplace_back(e.frame);
      view.pose = Inverse(Compose(Body(e.metric), bc));
      auto& state = seed.states.emplace_back(e.metric);
      if (!updates && RejectAccelSeed(state.BiasValues()))
        state.BiasValues().tail<3>().setZero();
      if (e.stationary) {
        auto& interval = stationary.emplace_back();
        interval.begin = interval.end = view.timestamp;
      }
      for (size_t j = 0; j < view.observations.size(); ++j) {
        auto& o = view.observations[j];
        auto [it, inserted] = slots.try_emplace(o.point, points.size());
        if (inserted) {
          ids.push_back(o.point);
          auto& x = points.emplace_back(e.camera_points[j]);
          const auto p = known.find(o.point);
          x.position =
              p != known.end()
                  ? p->second
                  : Inverse(view.pose).Transform(depth_scale * x.position);
        }
        o.point = it->second;
      }
    }
    // Retire recovered tracks when their last original local observation
    // leaves the window. A chain of re-detections is not a new landmark.
    for (size_t i = 0; i < first; ++i) {
      for (auto o : history[i].recovered) {
        auto it = slots.find(o.point);
        if (it == slots.end()) continue;
        o.point = it->second;
        views[i].observations.push_back(o);
      }
    }
    // One physical point has one owner in the graph. Reattach new
    // observations to a live XYZ and retire stale fixed sightings,
    // including monocular landmarks triangulated across several poses.
    for (size_t i = 0; i < views.size(); ++i)
      BindActiveSightings(slots, i >= first, views[i].observations,
                          history[i].edge.sightings);
    patches.Align(views, points, first, !config.online_calibration && config.vi_revisits, check);
    // Realign only the original pixel slots. Never modify map associations
    // or let extra matches participate in the depth feedback as local depths.
    for (size_t i = first; i < views.size(); ++i) {
      auto& e = history[i];
      e.aligned = true;
      auto& obs = views[i].observations;
      const auto input = e.frame.observations.size();
      for (size_t j = 0; j < input; ++j) {
        auto updated = obs[j];
        updated.point = ids[updated.point];
        e.frame.observations[j] = updated;
      }
      // LK and patch alignment may move a new pixel onto a different
      // tracked landmark, or an already accepted fixed-map measurement.
      size_t end = input;
      for (size_t j = input; j < obs.size(); ++j) {
        const auto& o = obs[j];
        if (std::any_of(e.edge.sightings.begin(), e.edge.sightings.end(),
                        [&](const auto& hit) {
                          return hit.id == ids[o.point] ||
                                 cv::norm(hit.pixel - o.pixel) < 2.5;
                        }) ||
            std::any_of(obs.begin(), obs.begin() + end, [&](const auto& hit) {
              return hit.point == o.point || cv::norm(hit.pixel - o.pixel) < 2.;
            }))
          continue;
        obs[end++] = o;
      }
      obs.resize(end);
    }
    std::ostringstream trace;
    HistoryFitOptions options{schedule.Noise(config),
                              shifted ? schedule.fixed : 0, updates == 0,
                              updates % 2 == 0};
    options.moving_bias = moving_bias;
    options.entry_speed = history.front().entry_speed;
    options.gyro_response = GyroResponseAt(views.back().timestamp);
    if (config.vehicle_ground) options.road_height = RoadHeight(&options.road_sigma);
    // A rotation probe runs a separate graph. In steady state alternate
    // it with the inlier pass, so one exposure never pays for three solves.
    if ((!config.async_history || !options.fixed || !options.polish) &&
        gyro_calibration.Due(views.back().timestamp))
      options.gyro_rotation_sigma = config.multiview_gyro_rotation_sigma_rad;
    timing.align = timing.Lap();
    fit = FitHistory(reader, config, imu, calibration, stationary, views,
                     points, seed, intervals, options, check, trace);
    timing.fit = timing.Lap();
    if (!fit.usable) return false;
    const auto& state = seed.states.back();
    auto& latest = history.back();
    shift = (state.Position() - latest.metric.Position()).norm();
    turn = Eigen::AngleAxisd(state.Rotation() *
                             latest.metric.Rotation().transpose())
               .angle();
    double shift_limit = updates ? .5 : 2.;
    if (config.vehicle_motion) {
      double travel = 0.;
      for (size_t i = 1; i < history.size(); ++i)
        travel += (history[i].metric.Position() - history[i - 1].metric.Position()).norm();
      shift_limit += std::min(4., .05 * travel);
    }
    if (!Eigen::Map<const Eigen::Matrix<double, 15, 1>>(state.pose.data())
             .allFinite() ||
        state.BiasValues().tail<3>().norm() >= 1. || turn > .2 ||
        shift > shift_limit)
      return false;
    std::vector<size_t> support(points.size());
    known.clear();
    tracking.clear();
    pairs.clear();
    for (size_t i = 0; i < views.size(); ++i) {
      auto& e = history[i];
      e.metric = seed.states[i];
      // Keep only inliers of an accepted solve. Bindings belong to this
      // solve's private session and must never cross the session boundary.
      std::unordered_set<int> original;
      if (i >= first) {
        for (const auto& o : e.frame.observations) original.insert(o.point);
      }
      for (const auto& o : views[i].observations) {
        if (i >= first && !original.count(ids[o.point])) {
          auto& hit = e.recovered.emplace_back(o);
          hit.point = ids[o.point];
          hit.binding.reset();
          ++recovered;
        }
        known[ids[o.point]] = points[o.point].position;
        if (o.weight >= .35) ++support[o.point];
      }
    }
    // A landmark can disappear in the last optimized image while still
    // being tracked in a later one. Reuse validated landmarks by identity
    // across the same four hosts used for patch recovery.
    const size_t hosts = config.async_history ? 4 : 1;
    for (size_t i = views.size() - std::min(hosts, views.size()); i < views.size(); ++i)
      for (const auto& o : views[i].observations)
        if (support[o.point] >= 3)
          tracking[ids[o.point]] = points[o.point].position;
    if (config.async_history)
      pairs = RecentPairs(ViewProjection(reader), views, points, ids, support);
    if (!config.online_calibration)
      patches.RememberRecent(views, points, ids, support,
                             config.tracking_budget.max_local_candidates);
    const bool archive =
        history.size() == schedule.capacity && !config.online_calibration &&
        config.vi_revisits;
    if (archive) {
      patches.Remember(views, points, ids);
      const ViewProjection camera(reader);
      if (camera.raw() && !batch) {
        const auto& geometry = reader.leftGeometry();
        wide.Update(
            camera, {geometry.width(), geometry.height()}, views, points, ids,
            [&](int id) { return patches.LeftImage(id); }, check);
      }
    }
    if (config.monocular) {
      const auto propose = [&](double ratio, bool from_motion) {
        correction = ScaleCorrection{ratio, from_motion, latest.frame.id,
                                     latest.frame.timestamp, latest.local, state};
      };
      if (const auto ratio =
              MatchedScale(ViewProjection(reader), latest, views.back(), points,
                           slots, support)) {
        depth_scale += .75 * (*ratio - depth_scale);
        // An isolated large depth correction can be caused by one
        // blurred frame. Require multiple overlapping, converged solves.
        const auto stamp = latest.frame.timestamp;
        ratios.emplace_back(stamp, *ratio);
        while (ratios.size() > 3 || stamp - ratios.front().first > 3500000000LL)
          ratios.pop_front();
        if (ratios.size() == 3 && shift < .12 && turn < .04) {
          if (const auto stable = StableDepthRatio(
                  {ratios[0].second, ratios[1].second, ratios[2].second},
                  history.size(), fit.supported,
                  config.async_history && config.rolling_shutter.value_or(false)))
            propose(*stable, false);
        }
      }
      if (!config.online_calibration) {
        std::vector<ScaleView> observations;
        observations.reserve(history.size());
        for (const auto& e : history)
          observations.push_back({e.frame.timestamp, e.local, e.metric});
        std::optional<MotionScaleCheck::DepthEstimate> depth;
        if (!ratios.empty())
          depth = MotionScaleCheck::DepthEstimate{ratios.back().first,
                                                   depth_scale};
        motion_scale = displacement.Observe(observations, bc.translation,
                                             fit.supported, shift, turn, depth);
        if (!correction && motion_scale)
          propose(*motion_scale, true);
      }
    }
    gyro_calibration.Observe(latest.frame.timestamp, fit.gyro_rotation);
    joint = state;
    joint_time = latest.frame.timestamp;
    ++updates;
    if (archive && batch) {
      for (auto& view : views)
        for (auto& o : view.observations) o.binding.reset();
      *batch = {std::move(views), std::move(points), std::move(ids), {}};
    }
    timing.archive = timing.Lap();
    return true;
  }
};

// All re-observation caches, retired geometry and Ceres parameter blocks are
// private to one solver thread. Only selected raw exposures cross the queue.
// The foreground repropagates an accepted solution to the current exposure,
// where it still has to agree with the current pixels.
struct MetricHistory::Async {
  using Clock = std::chrono::steady_clock;
  struct Request {
    Exposure view;
    Calibration calibration;
    HistorySchedule schedule;
    std::optional<MovingBiasSeed> moving_bias;
    bool solve;
    uint64_t revision;
    Sim3 gauge;
    Clock::time_point queued;
  };
  struct Snapshot {
    Exposure anchor;
    Impl::Revision bodies;
    Positions tracking;
    TrackingPairs pairs;
    HistoryPatches::Recent recent;
    RevisitBatch revisit;
    GyroRotationCalibration gyro;
    std::optional<ScaleCorrection> correction;
    std::optional<double> motion_scale;
    std::deque<std::pair<int64_t, double>> ratios;
    HistoryFit fit;
    size_t updates, recovered, refound;
    uint64_t revision;
    double depth_scale, shift, turn, ms;
  };
  // The foreground submits only installed solutions. A rejected revision
  // or a reset cannot seed this queue. The search owns its own bounded
  // decoded cache and proposals, and returns an absolute origin target.
  struct RevisitWorker {
    const StereoSequence& reader;
    HistoryPatches images;
    WideHistory history;
    uint64_t segment = 0;
    std::ofstream log;
    OnlineWorker<RevisitBatch, RevisitRegistration> worker;

    RevisitWorker(const StereoSequence& sequence, const StereoConfig& config,
                  const std::filesystem::path& output)
        : reader(sequence), images(sequence, config),
          log(output / "metric_revisits.csv"),
          worker(2, [this](RevisitBatch job, uint64_t generation) {
            if (segment != generation) {
              history = {};
              segment = generation;
            }
            const auto start = Clock::now();
            const auto& geometry = reader.leftGeometry();
            const auto& registration = history.registration;
            const auto before = registration.Confirmations();
            history.Update(ViewProjection(reader),
                           {geometry.width(), geometry.height()}, job.views,
                           job.points, job.ids,
                           [&](int id) { return images.LeftImage(id); }, {});
            const auto& last = job.views.back();
            using Ms = std::chrono::duration<double, std::milli>;
            log << last.id << ',' << last.timestamp << ',' << segment << ','
                << (registration.Confirmations() > before ? "confirmed" : "searched")
                << ',' << Ms(start - job.queued).count() << ','
                << Ms(Clock::now() - start).count() << ',' << worker.Dropped()
                << '\n';
            return registration.WithoutProposals();
          }) {
      if (!log) throw std::runtime_error("Cannot write wide revisit diagnostics");
      log << "frame,timestamp_ns,segment,status,queue_ms,search_ms,dropped\n";
    }
  };
  std::unique_ptr<RevisitWorker> revisits;
  Impl solver;
  std::ofstream log;
  std::atomic<int64_t> latest_request{0};
  uint64_t segment = 0;
  uint64_t revision = 0, solver_revision = 0;
  Sim3 gauge, solver_gauge;
  bool submitted = false;
  OnlineWorker<Request, Snapshot> worker;

  Async(const StereoSequence& reader, const ImuData& imu,
        const StereoConfig& config, const std::filesystem::path& output)
      : solver(reader, imu, config, {}),
        log(output / "metric_solver.csv"),
        worker(8, [this](Request request, uint64_t generation) {
          return Process(std::move(request), generation);
        }) {
    if (ViewProjection(reader).raw() && !config.online_calibration && config.vi_revisits)
      revisits = std::make_unique<RevisitWorker>(reader, config, output);
    if (!log) throw std::runtime_error("Cannot write history solver diagnostics");
    log << "frame,timestamp_ns,segment,states,pixels,status,queue_ms,solve_ms,"
           "ceres_ms,linear_ms,steps,revisit_ms,align_ms,fit_ms,archive_ms,"
           "road_points,road_height_m,shift_m,turn_rad,entry_speed_mps\n";
  }

  void Reset() {
    worker.Invalidate();
    if (revisits) revisits->worker.Invalidate();
    submitted = false;
    revision = 0;
    gauge = {};
    latest_request = 0;
  }

  void Submit(Impl& h, const Calibration& calibration, bool solve) {
    auto& last = h.history.back();
    Exposure view;
    view.frame = last.frame;
    view.local = last.local;
    view.stationary = last.stationary;
    view.road_height = last.road_height;
    view.motion_height = last.motion_height;
    view.entry_speed = last.entry_speed;
    view.camera_points = std::move(last.camera_points);
    if (solve) latest_request = last.frame.timestamp;
    worker.Submit({std::move(view), calibration, h.schedule, h.moving_bias, solve,
                   revision, gauge, Clock::now()});
    if (solve) {
      submitted = true;
      h.pending = 0;
    }
  }

  std::optional<Snapshot> Process(Request job, uint64_t generation) {
    auto& h = solver;
    const auto start = Clock::now();
    if (generation != segment) {
      segment = generation;
      solver_revision = 0;
      solver_gauge = {};
      h.Reset();
    }
    h.schedule = job.schedule;
    h.moving_bias = job.moving_bias;
    const auto stamp = job.view.frame.timestamp;
    if (job.revision != solver_revision) {
      // The visual map was rescaled at an exposure boundary. Depth votes
      // from the two local linearizations cannot confirm one another.
      h.Rebase(Sim3::Compose(job.gauge, solver_gauge.inverse()),
               job.calibration.body_from_camera.translation);
      solver_gauge = job.gauge;
      solver_revision = job.revision;
    }
    job.view.metric = h.Predict(job.view.frame, job.view.local, job.calibration);
    h.history.push_back(std::move(job.view));
    h.Compact();
    Impl::Timing timing;
    const size_t refound = h.Revisit(job.calibration, {});
    timing.revisit = timing.Lap();
    // A queued observation must still enter the history. If the solver
    // fell behind, postpone only the nonlinear solve to the latest due view.
    const auto work = HistorySchedule::Next(job.solve, h.joint.has_value(),
                                            h.pending, stamp, latest_request.load());
    if (work == HistorySchedule::Work::kRetain) return {};
    h.correction.reset();
    h.motion_scale.reset();
    h.recovered = 0;
    const bool overdue = work == HistorySchedule::Work::kCoalesce;
    h.fit = {};
    h.shift = h.turn = 0.;
    RevisitBatch revisit;
    const bool ok = !overdue && h.Solve(job.calibration, {}, timing,
                                        revisits ? &revisit : nullptr);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    log << h.history.back().frame.id << ',' << stamp << ',' << segment << ','
        << h.history.size() << ',' << (overdue ? 0 : h.fit.pixels) << ','
        << (overdue ? "coalesced" : ok ? "optimized" : "rejected") << ','
        << std::chrono::duration<double, std::milli>(start - job.queued).count()
        << ',' << ms << ',' << h.fit.ceres_ms << ',' << h.fit.linear_ms << ','
        << h.fit.steps << ',' << timing.revisit << ',' << timing.align << ','
        << timing.fit << ',' << timing.archive << ',' << h.fit.road_points << ','
        << h.fit.road_height << ',' << h.shift << ',' << h.turn << ',';
    if (h.history.front().entry_speed) log << *h.history.front().entry_speed;
    log << '\n';
    if (!ok) return {};
    Exposure anchor;
    anchor.frame.id = h.history.back().frame.id;
    anchor.frame.timestamp = stamp;
    anchor.local = h.history.back().local;
    anchor.metric = *h.joint;
    return Snapshot{std::move(anchor), h.RevisedBodies(), h.tracking, h.pairs,
                    h.patches.ExtractRecent(),
                    std::move(revisit), h.gyro_calibration,
                    h.correction, h.motion_scale, h.ratios, h.fit, h.updates,
                    h.recovered, refound, solver_revision, h.depth_scale, h.shift,
                    h.turn, ms};
  }

  bool Install(Impl& h, int64_t stamp, const Calibration& calibration,
               size_t& refound, int& solved, double& ms) {
    if (revisits) {
      if (auto target = revisits->worker.Take())
        h.wide.registration.InstallTarget(*target);
    }
    auto result = worker.Take();
    if (!result) return false;
    auto& fit = *result;
    const auto time = fit.anchor.frame.timestamp;
    if (h.history.empty() || time >= stamp || stamp - time > 1500000000LL ||
        (h.joint && time <= h.joint_time) ||
        fit.revision != revision)
      return false;
    h.Refresh(fit.bodies);
    h.tracking = std::move(fit.tracking);
    h.pairs = std::move(fit.pairs);
    h.patches.InstallRecent(std::move(fit.recent));
    if (!fit.revisit.views.empty()) {
      fit.revisit.queued = Clock::now();
      revisits->worker.Submit(std::move(fit.revisit));
    }
    h.gyro_calibration = std::move(fit.gyro);
    h.correction = fit.correction;
    h.motion_scale = fit.motion_scale;
    h.ratios = std::move(fit.ratios);
    h.depth_scale = fit.depth_scale;
    h.fit = fit.fit;
    h.updates = fit.updates;
    h.recovered = fit.recovered;
    h.shift = fit.shift;
    h.turn = fit.turn;
    h.joint = fit.anchor.metric;
    h.joint_time = time;
    // A later exposure can have been selected while the graph was solving.
    // Keep that baseline, expressed in the new metric frame.
    auto& last = h.history.back();
    last.metric = Transport(fit.anchor, last.local, h.depth_scale,
                            calibration.body_from_camera);
    if (last.frame.timestamp > time)
      last.metric = h.Predict(last.frame, last.local, calibration);
    refound = fit.refound;
    solved = fit.anchor.frame.id;
    ms = fit.ms;
    return true;
  }
};

MetricHistory::MetricHistory(const StereoSequence& reader, const ImuData& imu,
                             const StereoConfig& config,
                             const std::filesystem::path& output)
    : impl_(std::make_unique<Impl>(reader, imu, config, output)) {
  if (config.async_history)
    async_ = std::make_unique<Async>(reader, imu, config, output);
}
MetricHistory::~MetricHistory() = default;
void MetricHistory::SetMovingBias(const MovingBiasSeed& seed) {
  impl_->moving_bias = seed;
}
void MetricHistory::Reset() {
  if (async_) async_->Reset();
  impl_->Reset();
}
void MetricHistory::Stop() {
  if (!async_) return;
  async_->worker.Stop();
  if (async_->revisits) async_->revisits->worker.Stop();
}
const State* MetricHistory::Anchor() const {
  return impl_->current ? &*impl_->current : nullptr;
}
const Matrix3& MetricHistory::GyroResponse() const {
  return impl_->GyroResponseAt(impl_->last_output.value_or(0));
}
std::optional<int64_t> MetricHistory::LastOutput() const {
  return impl_->last_output;
}
bool MetricHistory::RecentJointFit(int64_t camera_ns) const {
  const auto& h = *impl_;
  return h.joint && camera_ns >= h.joint_time &&
         camera_ns - h.joint_time <= 1500000000;
}
bool MetricHistory::CoversClock(int64_t camera_ns, int64_t offset_ns) const {
  const auto& h = *impl_;
  if (h.history.empty()) return true;
  auto first = h.history.front().frame.timestamp;
  if (RecentJointFit(camera_ns)) first = std::min(first, h.joint_time);
  return h.imu.CoversInterval(first + offset_ns, camera_ns + offset_ns);
}
std::vector<Observation> MetricHistory::TrackRecent(
    int id, int64_t timestamp, const CameraPose& camera_from_metric) {
  if (!RecentJointFit(timestamp)) return {};
  // Prediction is in the published frame, recent landmarks are local.
  CameraPose local = camera_from_metric;
  if (impl_->config.vehicle_motion && impl_->config.monocular)
    local = Compose(local, impl_->published_from_metric);
  else
    local.translation += local.rotation *
        (impl_->startup_origin + impl_->wide.registration.Applied());
  return impl_->patches.TrackRecent(id, timestamp, local);
}
std::optional<Vector3> MetricHistory::CameraPoint(int id) const {
  const auto& h = *impl_;
  const auto point = h.tracking.find(id);
  if (!h.camera_from_metric || point == h.tracking.end()) return {};
  return h.camera_from_metric->Transform(point->second);
}
double MetricHistory::DepthScale() const { return impl_->depth_scale; }
std::optional<double> MetricHistory::RecentDepthScale(int64_t time) const {
  const auto& h = *impl_;
  if (h.ratios.empty() || time < h.ratios.back().first ||
      time - h.ratios.back().first >= VehicleGapScale::kLookbackNs)
    return {};
  return h.depth_scale;
}
void MetricHistory::ObserveMotionScale(int64_t begin, int64_t end, double scale) {
  // Associate the independent measurement with the next selected image.
  // It stays out of the active likelihood until the whole interval retires.
  impl_->pending_height = impl_->road_check.MotionHeight(begin, end, scale);
}
std::optional<double> MetricHistory::RoadScale(int64_t time) const {
  const auto& h = *impl_;
  const auto& estimates = h.ratios;
  std::optional<double> depth;
  if (estimates.size() == 3 && estimates.back().first <= time &&
      time - estimates.back().first < 750000000)
    depth = StableDepthRatio({estimates[0].second, estimates[1].second,
                              estimates[2].second}, h.history.size(), h.tracking.size(), false);
  return h.road_check.Ratio(time, h.RoadHeight(), depth);
}
const std::vector<MetricRefit>& MetricHistory::Refits() const { return impl_->refits; }

std::optional<MetricHistory::ScaleCorrection> MetricHistory::ConfirmedScale()
    const {
  return impl_->correction;
}

void MetricHistory::LocalRefit(const Sim3& camera_update, const Vector3& camera_arm) {
  impl_->Rebase(camera_update, camera_arm);
  if (async_) {
    async_->gauge = Sim3::Compose(camera_update, async_->gauge);
    ++async_->revision;
  }
}

void MetricHistory::Observe(const StereoFrame& frame, const State& state,
                            const Calibration& calibration,
                            const Lookup& lookup, bool stationary,
                            bool bootstrap, const Check& check,
                            const CameraPose* predicted_body,
                            std::optional<double> entry_speed) {
  auto& h = *impl_;
  const auto start = std::chrono::steady_clock::now();
  if (!h.history.empty() &&
      (frame.timestamp <= h.history.back().frame.timestamp ||
       h.history.front().frame.timestamp + calibration.offset_ns <
           h.imu.packets().front().timestamp))
    Reset();
  const bool adaptive_stereo =
      !h.config.monocular && ViewProjection(h.reader).raw();
  if (h.history.empty()) {
    h.schedule = HistorySchedule::ForStartup(h.config.monocular, state.BiasValues(),
                                             h.config.vehicle_motion);
    // Leave additional slots for short intervals through a low-overlap
    // section. Stationary compaction still protects the older baseline.
    if (adaptive_stereo) h.schedule.capacity = 72;
  }
  h.correction.reset();
  h.motion_scale.reset();
  h.fit = {};
  h.recovered = 0;
  h.shift = h.turn = 0.;
  size_t refound = 0;
  int solved = -1;
  double worker_ms = 0.;
  const bool installed = async_ && async_->Install(
      h, frame.timestamp, calibration, refound, solved, worker_ms);
  HistoryTracking tracking;
  h.current = h.Predict(frame, state, calibration, &tracking);
  const char* status = installed ? "optimized" : "conditional";
  const bool starting = !h.updates && !(async_ && async_->submitted);
  // A stereo disparity fixes metric depth even at rest. Seed the first
  // graph at 10 Hz instead of waiting several seconds for parallax.
  const bool early_stereo =
      !h.config.monocular && starting && !h.history.empty() &&
      frame.timestamp - h.history.back().frame.timestamp >= 99999000;
  if (h.history.empty() || early_stereo ||
      (!bootstrap && starting && h.pending >= 7) ||
      // Both endpoints must come from one gauge. In async mode a late
      // joint estimate can change the latest metric pose between images.
      // Rebase() already transports retained local states on scale changes.
      Select(h.history.back(), frame,
             async_ ? h.history.back().local : h.history.back().metric,
             async_ ? state : *h.current, h.schedule,
             adaptive_stereo || (async_ && h.config.monocular && h.shifted),
             h.config.monocular,
             async_ ? h.depth_scale : 1., calibration.body_from_camera.translation)) {
    h.Append(frame, state, *h.current, calibration.body_from_camera, lookup,
             stationary, entry_speed);
    if (!installed) status = "selected";
    const size_t minimum = h.config.monocular ? 8 : 6;
    const bool solve = !bootstrap && h.history.size() >= minimum && h.pending >= 2;
    if (async_) {
      async_->Submit(h, calibration, solve);
    } else {
      refound = h.Revisit(calibration, check);
      if (solve) {
        Impl::Timing timing;
        status = h.Solve(calibration, check, timing) ? "optimized" : "rejected";
        h.current = h.history.back().metric;
        solved = frame.id;
      }
    }
  }
  if (bootstrap) return;
  if (async_ && h.config.monocular) {
    std::optional<std::pair<int64_t, double>> depth;
    if (installed && !h.ratios.empty()) depth = h.ratios.back();
    h.correction = h.feedback.Advance(h.correction, frame.timestamp,
                                      h.schedule, h.shifted, depth);
  }
  // Tracking points live in the metric graph. Project before applying
  // registration or smoothing, which only affect the published origin.
  h.camera_from_metric.reset();
  if (frame.keyframe && RecentJointFit(frame.timestamp))
    h.camera_from_metric = Inverse(Compose(Body(*h.current), calibration.body_from_camera));
  // The raw pose and all landmarks were already installed in history.
  // Both the image sink and the IMU propagator consume this same anchor.
  const auto raw_body = Body(*h.current);
  auto& registration = h.wide.registration;
  if (h.last_output && registration.Confirmations()) {
    registration.Advance((frame.timestamp - *h.last_output) * 1.e-9);
  }
  Eigen::Map<Vector3>(h.current->pose.data() + 3) +=
      h.startup_origin + registration.Applied();
  double innovation = 0., correction = 0.;
  double angle = 0., applied_angle = 0.;
  if (predicted_body && h.last_output && frame.timestamp > *h.last_output) {
    const double dt = (frame.timestamp - *h.last_output) * 1.e-9;
    innovation = (h.current->Position() - predicted_body->translation).norm();
    correction = CorrectOdometryPosition(
        predicted_body->translation, dt, *h.current, h.config.vehicle_motion);
    if (h.config.vehicle_motion && h.config.monocular && h.moving_bias) {
      const auto& noise = h.imu.noise();
      angle = Eigen::AngleAxisd(raw_body.rotation * predicted_body->rotation.transpose()).angle();
      applied_angle = CorrectVehicleAttitude(predicted_body->rotation, dt,
          h.moving_bias->Variance(frame.timestamp, noise), noise.gyro, *h.current);
    }
  }
  // The conditional estimate between joint solves can still move at
  // rest. Apply the short window's verified zero velocity here, before
  // updating the transform used to project landmarks on the next frame.
  if (h.config.vehicle_ground && h.config.mono_stationary_start &&
      h.ground_stop.Update(frame, stationary, *h.current) && predicted_body)
    correction = (h.current->Position() - predicted_body->translation).norm();
  // Recent landmark matching needs the inverse change of coordinates,
  // including rotation about the moving IMU centre.
  if (h.config.vehicle_motion && h.config.monocular)
    h.published_from_metric = Compose(Body(*h.current), Inverse(raw_body));
  h.last_output = frame.timestamp;
  auto& last = h.history.back();
  if (last.frame.timestamp == frame.timestamp) {
    last.published = Body(*h.current);
    last.origin = registration.Applied();
    if (!async_ && h.joint && h.joint_time == frame.timestamp)
      h.Refresh(h.RevisedBodies());
  }
  h.log << frame.id << ',' << frame.timestamp << ',' << status << ','
        << h.history.size() << ',' << h.history.front().frame.id << ','
        << h.fit.pixels << ',' << h.fit.supported << ',' << h.shift << ','
        << h.turn << ',' << h.depth_scale << ',' << h.updates << ','
        << std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start)
               .count();
  for (int i = 0; i < 6; ++i) h.log << ',' << h.current->BiasValues()[i];
  h.log << ',' << innovation << ',' << correction << ',' << refound << ','
        << h.schedule.capacity << ',' << h.schedule.fixed << ',' << h.recovered
        << ',' << h.schedule.weak_start << ',' << h.fit.gyro_rotation.excitation
        << ',' << h.fit.gyro_rotation.Active() << ','
        << h.gyro_calibration.Locked();
  for (int k = 0; k < 3; ++k) h.log << ',' << h.gyro_calibration.Angle()[k];
  h.log << ',' << registration.Confirmations() << ',' << registration.Support();
  for (int i = 0; i < 3; ++i) h.log << ',' << h.startup_origin[i] + registration.Origin()[i];
  h.log << ',' << (registration.Origin() - registration.Applied()).norm() << ',';
  if (h.motion_scale) h.log << *h.motion_scale;
  h.log << ',';
  if (h.correction)
    h.log << h.correction->ratio << ','
          << (h.correction->from_motion ? "motion" : "depth");
  else
    h.log << ',';
  h.log << ',';
  if (!h.ratios.empty())
    h.log << (frame.timestamp - h.ratios.back().first) * 1.e-9;
  h.log << ',';
  if (h.joint) h.log << (frame.timestamp - h.joint_time) * 1.e-9;
  h.log << ',' << (async_ ? async_->worker.Dropped() : 0) << ',' << solved
        << ',' << worker_ms << ',' << tracking.mode << ',' << tracking.inliers
        << ',' << h.tracking.size();
  for (int i = 0; i < 3; ++i) h.log << ',' << h.fit.gyro_rotation.angle[i];
  h.log << ',' << (h.correction ? h.correction->frame : -1)
        << ',' << tracking.pair_inliers << ','
        << h.gyro_calibration.ActiveAt(frame.timestamp, h.config.async_history)
        << ',' << angle << ',' << applied_angle;
  if (!h.config.auxiliary_cameras.empty())
    h.log << ',' << h.fit.auxiliary_pixels << ',' << h.fit.shared_pixels << ',' << h.fit.shared_points;
  WriteCameraRotations(h.log, h.config, &h.fit.camera_rotations);
  h.log << '\n';
}
}  // namespace keyframe::inertial
