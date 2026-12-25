#include "tiger_vslam/metric_loop.h"

#include "metric_loop_origin.h"
#include "metric_visit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <initializer_list>

#include "../optimization/vislam_projection.h"
#include "../optimization/vislam_reobservation.h"
#include "tiger_vslam/loop_features.h"
#include "tiger_vslam/loop_place_index.h"
#include "tiger_vslam/online_worker.h"
#include "tiger_vslam/stereo_pipeline_config.h"
#include "tiger_vslam/stereo_pose_graph.h"

namespace keyframe {
namespace {
using Clock = std::chrono::steady_clock;
double Elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
double Angle(const Matrix3& rotation) {
  return Eigen::AngleAxisd(rotation).angle();
}

struct View {
  int id;
  int64_t timestamp;
  CameraPose original, world_from_body, body_from_camera;
  std::vector<MetricRefit> refits;
  std::vector<Observation> pixels;
  std::vector<Landmark> points;
  double depth = 0.;
  Clock::time_point queued;
  CameraPose Camera() const { return Compose(world_from_body, body_from_camera); }
};

struct Proposal {
  CameraPose global_from_local, alternative;
  LoopEvent event;
  Clock::time_point queued;
  bool refit = false;
};

struct Evidence {
  StereoPoseGraphEdge edge;
  CameraPose correction;
  LoopEvent event;
};

bool Distinct(const View& a, const View& b) {
  if (std::abs(a.timestamp - b.timestamp) < 150000000) return false;
  const auto t = Compose(Inverse(a.world_from_body), b.world_from_body);
  return t.translation.norm() > .035 || Angle(t.rotation) > .025;
}

// Absolute transforms, all expressed in the same *uncorrected* metric
// odometry frame. A yaw update must not be tested at the distant origin.
bool Agree(const CameraPose& a, const CameraPose& b, const Vector3& pivot) {
  return (a.Transform(pivot) - b.Transform(pivot)).norm() < .045 &&
         Angle(a.rotation * b.rotation.transpose()) < .012;
}

class Graph {
 public:
  Graph(const StereoSequence& reader, const StereoConfig& config,
        const std::filesystem::path& output)
      : config_(config), camera_(reader), patches_(reader, config),
        vocabulary_(config.loop_vocabulary), log_(output / "metric_loops.csv") {
    if (!log_) throw std::runtime_error("Cannot write metric loop diagnostics");
    log_ << "frame,timestamp_ns,segment,model,nodes,candidates,verified,"
            "reference,status,matches,inliers,median_px,shift_m,turn_rad,"
            "tilt_rad,edges,queue_ms,work_ms,graph_ms,initial_cost,final_cost,"
            "refitted,alternative_solved,alternative_tilt_rad\n"
         << std::setprecision(10);
  }

  std::optional<Proposal> Process(View view, uint64_t segment) {
    const auto start = Clock::now();
    const double wait = Elapsed(view.queued);
    ++stats.processed;
    if (segment_ != segment) {
      segment_ = segment;
      index_.Clear();
      views_.clear();
      edges_.clear();
      visits_.clear();
      poses_.clear();
      alternatives_.clear();
      active_since_.reset();
      recent_.clear();
      last_.reset();
      revision_target_.reset();
      global_from_local_ = alternative_ = {};
    }
    const auto id = view.id;
    const auto stamp = view.timestamp;
    if (!views_.empty() && stamp <= views_.back().timestamp) return {};
    const auto model = ResolveLoopModel(config_);
    const auto budget = config_.async_loop_max_queue_wait_ms.value_or(0.);
    const int current = int(views_.size());
    if (budget > 0. && wait > budget) return {};
    // The first online estimate of the closing view precedes the next
    // joint VI solution. Once the latter covers it, solve again with the
    // revised odometry edges. A new visit during that time subsumes this
    // update. Never insert a second copy of a verified loop measurement.
    const bool covered = revision_target_ && !view.refits.empty() &&
        view.refits.front().timestamp <= *last_ &&
        view.refits.back().timestamp >= *last_ + 249999000;
    const auto refreshed = Refresh(std::move(view.refits));
    alternative_solved_ = false;
    const auto words = Words(view, current);
    const auto candidates = Candidates(view, words);
    index_.Insert(id, current, stamp, words);
    if (current) {
      const auto motion = Compose(Inverse(views_.back().world_from_body),
                                  view.world_from_body);
      const double dt = 1.e-9 * (stamp - views_.back().timestamp);
      const auto sigma = MetricOdometryNoise(dt, motion);
      edges_.push_back({current - 1, current, motion, sigma.first, sigma.second});
    }
    poses_.push_back(Inverse(Compose(global_from_local_, view.world_from_body)));
    if (config_.compare_loop_models)
      alternatives_.push_back(Inverse(Compose(alternative_, view.world_from_body)));
    views_.push_back(std::move(view));
    std::optional<Proposal> result;
    LoopEvent event;
    size_t verified = 0;
    double graph_ms = 0.;
    const char* status = candidates.empty() ? "no_candidate" : "unverified";
    while (!recent_.empty() &&
           stamp - views_[recent_.front().edge.to].timestamp > 2200000000LL)
      recent_.pop_front();
    if (last_ && stamp - *last_ < 1200000000LL) {
      status = "cooldown";
    } else {
      for (const auto& place : candidates) {
        auto hit = Verify(place, current);
        if (!hit) continue;
        ++stats.verified;
        ++verified;
        event = hit->event;
        status = "pending";
        const auto support = std::find_if(recent_.rbegin(), recent_.rend(),
            [&](const Evidence& e) {
              return Distinct(views_[e.edge.from], views_[hit->edge.from]) &&
                     Distinct(views_[e.edge.to], views_[current]) &&
                     Agree(e.correction, hit->correction,
                           views_[current].world_from_body.translation);
            });
        if (support != recent_.rend()) {
          const auto begin = Clock::now();
          result = Optimize(event, {support->edge, hit->edge});
          graph_ms = Elapsed(begin);
          status = result ? "accepted" : "graph_rejected";
          if (result) {
            last_ = stamp;
            revision_target_ = id;
            recent_.clear();
            ++stats.accepted;
          }
          break;
        }
        recent_.push_back(std::move(*hit));
        if (verified == 2) break;
      }
    }
    if (!result && covered && refreshed) {
      const auto begin = Clock::now();
      event = {};
      event.current = id;
      event.reference = *revision_target_;
      event.constraint.current_timestamp = stamp;
      result = Optimize(event, {});
      graph_ms += Elapsed(begin);
      status = result ? "refit" : "refit_rejected";
      revision_target_.reset();
    }
    log_ << id << ',' << stamp << ',' << segment << ',' << LoopModelName(model)
         << ',' << views_.size() << ',' << candidates.size() << ',' << verified
         << ',' << event.reference << ',' << status << ',' << event.matches
         << ',' << event.inliers << ',' << event.constraint.median_reprojection_px
         << ',' << event.correction_m << ',' << event.correction_rad << ','
         << std::acos(std::clamp(global_from_local_.rotation(2, 2), -1., 1.))
         << ',' << edges_.size() << ',' << wait << ',' << Elapsed(start)
         << ',' << graph_ms << ',' << event.initial_cost << ','
         << event.final_cost << ',' << refreshed << ',' << alternative_solved_
         << ',' << std::acos(std::clamp(alternative_.rotation(2, 2), -1., 1.)) << '\n';
    return result;
  }

  MetricLoopStats stats;

 private:
  size_t Refresh(std::vector<MetricRefit> refits) {
    if (refits.empty()) return 0;
    active_since_ = refits.front().timestamp;
    auto it = std::lower_bound(views_.begin(), views_.end(), *active_since_,
        [](const View& v, int64_t t) { return v.timestamp < t; });
    const auto start = it - views_.begin();
    size_t changed = 0;
    for (; it != views_.end() && it->timestamp <= refits.back().timestamp; ++it) {
      const auto revised = RefitMetricNode(refits, it->timestamp, it->original);
      if (!revised) continue;
      // Keep the solved global correction (yaw only in the gravity graph).
      const auto new_from_old = Compose(Inverse(*revised), it->world_from_body);
      const auto i = it - views_.begin();
      poses_[i] = Compose(new_from_old, poses_[i]);
      if (!alternatives_.empty()) alternatives_[i] = Compose(new_from_old, alternatives_[i]);
      it->world_from_body = *revised;
      ++changed;
    }
    if (!changed) return 0;
    // Replace the odometry edges, never add the next BA iterate as a
    // second measurement. The image-derived loop edges stay immutable.
    for (auto e = edges_.rbegin(); e != edges_.rend(); ++e) {
      if (e->loop) continue;
      if (e->to < start) break;
      e->measurement = Compose(Inverse(views_[e->from].world_from_body),
                               views_[e->to].world_from_body);
      const double dt = 1.e-9 * (views_[e->to].timestamp - views_[e->from].timestamp);
      const auto sigma = MetricOdometryNoise(dt, e->measurement);
      e->translation_sigma_m = sigma.first;
      e->rotation_sigma_rad = sigma.second;
    }
    for (auto& e : recent_)
      e.correction = Compose(views_[e.edge.from].world_from_body,
          Compose(e.edge.measurement, Inverse(views_[e.edge.to].world_from_body)));
    return changed;
  }

  LoopWords Words(const View& view, int ordinal) {
    StereoFrame frame;
    frame.id = view.id;
    frame.timestamp = view.timestamp;
    const auto descriptors = ExtractLoopDescriptors(
        patches_.LeftImage(view.id), frame, ordinal, config_.loop_features);
    return vocabulary_.Transform(descriptors);
  }

  std::vector<LoopPlace> Candidates(const View& target, const LoopWords& words) const {
    // Appearance retrieval is shared with visual SLAM. Odometry ranks
    // overlapping views and seeds the search, never supplies a loop residual.
    const auto query = index_.Query(words, target.timestamp, 24);
    std::vector<std::pair<double, LoopPlace>> ranked;
    for (const auto& p : query) {
      const auto& host = views_.at(p.ordinal);
      // Avoid reusing a pair already explained by the active VI graph.
      if (active_since_ && host.timestamp >= *active_since_) continue;
      const auto delta = Compose(Inverse(host.Camera()), target.Camera());
      const double angle = Angle(delta.rotation);
      const double base = delta.translation.norm() / std::max(.5, host.depth);
      if (angle > .55 || base > .55) continue;
      ranked.emplace_back(angle + 1.5 * base - .2 * p.score, p);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
      if (a.first != b.first) return a.first < b.first;
      return a.second.ordinal < b.second.ordinal;
    });
    std::vector<LoopPlace> result;
    for (const auto& item : ranked) {
      const auto& place = item.second;
      if (std::any_of(result.begin(), result.end(), [&](const auto& selected) {
            return std::abs(place.timestamp - selected.timestamp) < 650000000;
          })) continue;
      result.push_back(place);
      if (result.size() == 4) break;
    }
    return result;
  }

  std::optional<Evidence> Verify(const LoopPlace& place, int current) {
    const auto& host = views_[place.ordinal];
    const auto& target = views_[current];
    const auto predicted = Compose(Inverse(target.Camera()), host.Camera());
    const auto pixels = patches_.LoopPixels(host.id, target.id, predicted,
                                            host.pixels, host.points);
    auto forward = FitMetricLoop(camera_, predicted, host.points, pixels);
    if (!forward) return {};
    auto relative = forward->target_from_host;
    const auto back = patches_.LoopPixels(target.id, host.id, Inverse(relative),
                                         target.pixels, target.points);
    auto reverse = FitMetricLoop(camera_, Inverse(relative), target.points, back);
    double position_sigma = forward->translation_sigma_m;
    double angle_sigma = forward->rotation_sigma_rad;
    if (reverse) {
      const auto cycle = Compose(relative, reverse->target_from_host);
      if (cycle.translation.norm() > .05 || Angle(cycle.rotation) > .012)
        return {};
      // The two directions share pixels and map geometry. Keep the less
      // certain estimate and use the cycle disagreement as a depth check.
      position_sigma = std::hypot(std::max(position_sigma, reverse->translation_sigma_m),
                                  .5 * cycle.translation.norm());
      angle_sigma = std::hypot(std::max(angle_sigma, reverse->rotation_sigma_rad),
                               .5 * Angle(cycle.rotation));
      const auto other = Inverse(reverse->target_from_host);
      relative.translation = .5 * (relative.translation + other.translation);
      relative.rotation = Eigen::Quaterniond(relative.rotation)
                              .slerp(.5, Eigen::Quaterniond(other.rotation))
                              .toRotationMatrix();
    } else if (forward->inliers < 24 || forward->median_px > .6) {
      return {};
    }
    // C_target <- C_host is measured in the actual camera. Account for
    // both IMU lever arms before converting it to B_host <- B_target.
    const auto measured = Compose(host.body_from_camera,
                       Compose(Inverse(relative), Inverse(target.body_from_camera)));
    const auto desired = Compose(host.world_from_body, measured);
    const auto correction = Compose(desired, Inverse(target.world_from_body));
    const double shift = (desired.translation - target.world_from_body.translation).norm();
    const double turn = Angle(correction.rotation);
    if (shift > .65 || turn > .12 || correction.rotation(2, 2) < std::cos(.02))
      return {};
    Evidence hit;
    hit.correction = correction;
    auto& event = hit.event;
    event.reference = host.id;
    event.current = target.id;
    event.stage = "metric_loop";
    event.matches = int(pixels.size());
    event.inliers = forward->inliers;
    event.score = place.score;
    event.correction_m = shift;
    event.correction_rad = turn;
    auto& constraint = event.constraint;
    constraint.reference = host.id;
    constraint.current = target.id;
    constraint.reference_timestamp = host.timestamp;
    constraint.current_timestamp = target.timestamp;
    constraint.current_from_reference = relative;
    constraint.median_reprojection_px = forward->median_px;
    constraint.matches = event.matches;
    constraint.inliers = event.inliers;
    // Two pairs confirm one visit. They share local map points and VI
    // states, so split the visit's information between the two factors.
    // Single-camera depth has no independent simultaneous disparity.
    const double coverage =
        std::clamp(std::sqrt(40. / forward->inliers), .7, 1.5);
    const double uncertainty = std::sqrt(2.) * (reverse ? 1. : 1.6);
    // Pose covariance assumes fixed XYZ. Include an independent floor
    // for the local map and the common pixel-alignment uncertainty.
    const double map_sigma = (config_.monocular ? .027 : .018) * coverage;
    hit.edge = {place.ordinal, current, measured,
                uncertainty * std::hypot(map_sigma, position_sigma),
                uncertainty * std::hypot(.003 * coverage, angle_sigma), true};
    for (size_t k = 0; k < 6; ++k) {
      const double sigma = k < 3 ? hit.edge.translation_sigma_m
                                 : hit.edge.rotation_sigma_rad;
      constraint.information_diagonal[k] = 1. / (sigma * sigma);
    }
    for (const auto& o : pixels) {
      if (camera_.Error(relative.Transform(host.points[o.point].position),
                        o.pixel) > 1.8) continue;
      const auto& p = host.pixels[o.point].pixel;
      event.match_pixels.push_back({p.x, p.y, o.pixel.x, o.pixel.y});
    }
    return hit;
  }

  std::optional<Proposal> Optimize(
      LoopEvent& event, std::initializer_list<StereoPoseGraphEdge> additions) {
    auto trial = edges_;
    trial.insert(trial.end(), additions);
    const bool refit = additions.size() == 0;
    auto visits = visits_;
    if (!refit) {
      const auto& first = *additions.begin();
      const auto& second = trial.back();
      auto midpoint = [&](int a, int b) {
        const auto t = views_.at(a).timestamp;
        return t + (views_.at(b).timestamp - t) / 2;
      };
      const auto stamp = views_.back().timestamp;
      // Until a history revision is available, use the same 2.2 second
      // extent as the temporal verification queue.
      const double span = active_since_
                              ? std::max(2.2, (stamp - *active_since_) * 1.e-9)
                              : 2.2;
      AddMetricVisit(trial, visits, midpoint(first.from, second.from),
                     midpoint(first.to, second.to), span);
    }
    const auto result = OptimizeMetricPoseGraph(
        poses_, trial, ResolveLoopModel(config_), 12, {}, config_.async_pgo_time_ms);
    event.initial_cost = result.initial_cost;
    event.final_cost = result.final_cost;
    event.iterations = result.iterations;
    event.iteration_limit = 12;
    if (!result.usable || result.budget_exhausted ||
        result.final_cost > result.initial_cost) return {};
    for (const auto& edge : additions) {
      const auto fitted = Compose(result.poses[edge.from], Inverse(result.poses[edge.to]));
      const auto error = Compose(Inverse(edge.measurement), fitted);
      if (error.translation.norm() > 5. * edge.translation_sigma_m ||
          Angle(error.rotation) > 5. * edge.rotation_sigma_rad) return {};
    }
    const auto& last = views_.back();
    const auto global = Compose(Inverse(result.poses.back()), Inverse(last.world_from_body));
    const auto& pivot = last.world_from_body.translation;
    const double shift = (global.Transform(pivot) - global_from_local_.Transform(pivot)).norm();
    const double turn = Angle(global.rotation * global_from_local_.rotation.transpose());
    if (shift > .45 || turn > .1) return {};
    if (refit) {
      event.correction_m = shift;
      event.correction_rad = turn;
    }
    if (config_.compare_loop_models) {
      const auto model = ResolveLoopModel(config_) == LoopModel::kGravity4DoF
                             ? LoopModel::kSE3 : LoopModel::kGravity4DoF;
      // Identical association, odometry edges and accepted loop set. This
      // diagnostic graph cannot veto the primary solver or change tracking.
      auto other = OptimizeMetricPoseGraph(alternatives_, trial, model, 12);
      if (other.usable && other.final_cost <= other.initial_cost) {
        alternative_ = Compose(Inverse(other.poses.back()), Inverse(last.world_from_body));
        alternatives_ = std::move(other.poses);
        alternative_solved_ = true;
      }
    }
    poses_ = result.poses;
    global_from_local_ = global;
    edges_.swap(trial);
    visits_.swap(visits);
    if (!refit) {
      event.accepted = event.constraint.accepted = true;
      event.reason = event.constraint.reason = "metric_loop_verified";
    }
    event.enqueue_to_ready_ms = Elapsed(last.queued);
    return Proposal{global, alternative_, event, last.queued, refit};
  }

  const StereoConfig& config_;
  inertial::ViewProjection camera_;
  inertial::HistoryPatches patches_;
  LoopVocabulary vocabulary_;
  LoopPlaceIndex index_;
  std::ofstream log_;
  std::vector<View> views_;
  std::vector<StereoPoseGraphEdge> edges_;
  std::vector<MetricVisit> visits_;
  std::vector<CameraPose> poses_, alternatives_;
  std::deque<Evidence> recent_;
  std::optional<int64_t> last_, active_since_;
  std::optional<int> revision_target_;
  CameraPose global_from_local_, alternative_;
  bool alternative_solved_ = false;
  uint64_t segment_ = 0;
};
}  // namespace

struct MetricLoopSession::Impl {
  const StereoConfig& config;
  inertial::ViewProjection camera;
  Graph graph;
  MetricLoopStats stats;
  std::optional<LoopEvent> event;
  MetricLoopOrigin primary, alternative;
  std::optional<int64_t> previous, selected;
  int ordinal = 0;
  std::ofstream log;
  OnlineWorker<View, Proposal> worker;

  Impl(const StereoSequence& reader, const StereoConfig& settings,
       const std::filesystem::path& output)
      : config(settings), camera(reader), graph(reader, settings, output),
        log(output / "metric_loop_updates.csv"),
        worker(4, [this](View view, uint64_t segment) {
          return graph.Process(std::move(view), segment);
        }) {
    if (!log) throw std::runtime_error("Cannot write metric loop updates");
    log << "frame,timestamp_ns,epoch,source,reference,latency_ms,shift_m,turn_rad,"
           "tx,ty,tz,qx,qy,qz,qw,kind\n" << std::setprecision(16);
  }
};

MetricLoopSession::MetricLoopSession(const StereoSequence& reader,
    const StereoConfig& config, const std::filesystem::path& output)
    : impl_(std::make_unique<Impl>(reader, config, output)) {}
MetricLoopSession::~MetricLoopSession() = default;

void MetricLoopSession::Reset(bool retain_origin) {
  auto& v = *impl_;
  v.worker.Invalidate();
  v.previous.reset();
  v.selected.reset();
  v.event.reset();
  v.ordinal = 0;
  v.primary.Reset(retain_origin);
  v.alternative.Reset(retain_origin);
}

void MetricLoopSession::Stop() {
  auto& v = *impl_;
  v.worker.Stop();
  v.stats.processed = v.graph.stats.processed;
  v.stats.verified = v.graph.stats.verified;
  v.stats.accepted = v.graph.stats.accepted;
  v.stats.dropped = v.stats.submitted - v.stats.processed;
}

void MetricLoopSession::Observe(const StereoFrame& frame, const CameraPose& pose,
                                const CameraPose& bc, const PointLookup& lookup,
                                const std::vector<MetricRefit>* refits) {
  auto& v = *impl_;
  if (v.previous && frame.timestamp <= *v.previous) Reset();
  if (auto answer = v.worker.Take()) {
    auto& e = answer->event;
    const auto stamp = e.constraint.current_timestamp;
    if (frame.timestamp > stamp && frame.timestamp - stamp <= 1500000000LL) {
      v.primary.SetTarget(answer->global_from_local);
      v.alternative.SetTarget(answer->alternative);
      e.online_effect_frame = frame.id;
      e.enqueue_to_apply_ms = Elapsed(answer->queued);
      e.proposal_to_apply_ms = e.enqueue_to_apply_ms - e.enqueue_to_ready_ms;
      ++v.stats.epoch;
      if (!answer->refit) ++v.stats.published;
      const Eigen::Quaterniond q(v.primary.Target().rotation);
      const auto& t = v.primary.Target().translation;
      v.log << frame.id << ',' << frame.timestamp << ',' << v.stats.epoch << ','
            << e.current << ',' << e.reference << ',' << e.enqueue_to_apply_ms
            << ',' << e.correction_m << ',' << e.correction_rad << ','
            << t.x() << ',' << t.y() << ',' << t.z() << ',' << q.x() << ','
            << q.y() << ',' << q.z() << ',' << q.w() << ','
            << (answer->refit ? "refit" : "loop") << '\n';
      if (!answer->refit) v.event = std::move(e);
    }
  }
  if (v.previous && v.stats.epoch) {
    const double dt = (frame.timestamp - *v.previous) * 1.e-9;
    v.primary.Advance(pose.translation, dt);
    if (v.config.compare_loop_models) v.alternative.Advance(pose.translation, dt);
  }
  v.previous = frame.timestamp;
  if (!frame.keyframe || v.ordinal++ % v.config.async_loop_keyframe_stride.value_or(1) ||
      (v.selected && frame.timestamp - *v.selected < 249999000)) return;
  View view;
  view.id = frame.id;
  view.timestamp = frame.timestamp;
  view.queued = Clock::now();
  view.original = view.world_from_body = pose;
  view.body_from_camera = bc;
  std::vector<double> depths;
  for (const auto& o : frame.observations) {
    const Vector3 point = lookup(o.point).Select(v.camera, o);
    const double z = v.camera.Depth(point);
    Vector3 ray;
    if (!point.allFinite() || z < .25 || z > 60. || o.weight < .4 ||
        v.camera.Error(point, o.pixel) > 2. || !v.camera.Bearing(o.pixel, ray))
      continue;
    const double ray_depth = v.camera.Depth(ray);
    if (!(ray_depth > 1.e-8)) continue;
    view.pixels.push_back({int(view.points.size()), o.pixel});
    view.points.push_back({ray * (z / ray_depth)});
    depths.push_back(z);
  }
  if (depths.size() < 20) return;
  const auto middle = depths.begin() + depths.size() / 2;
  std::nth_element(depths.begin(), middle, depths.end());
  view.depth = *middle;
  if (refits) view.refits = *refits;
  v.worker.Submit(std::move(view));
  ++v.stats.submitted;
  v.selected = frame.timestamp;
}

const CameraPose& MetricLoopSession::Correction() const {
  return impl_->primary.Applied();
}
const CameraPose& MetricLoopSession::Alternative() const {
  return impl_->alternative.Applied();
}
const MetricLoopStats& MetricLoopSession::Statistics() const { return impl_->stats; }
std::optional<LoopEvent> MetricLoopSession::TakeEvent() {
  return std::exchange(impl_->event, std::nullopt);
}
}  // namespace keyframe
