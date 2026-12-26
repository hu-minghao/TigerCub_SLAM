#include "vislam_startup_recovery.h"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

#include "tiger_vslam/depth_loss.h"
#include "tiger_vslam/stereo_model_context.h"
#include "vislam_factors.h"
#include "vislam_landmark_precision.h"

namespace keyframe::inertial {
CameraPose CameraFromState(const State& s, const Calibration& cal) {
  const Matrix3 r =
      cal.body_from_camera.rotation.transpose() * s.Rotation().transpose();
  const Vector3 c =
      s.Position() + s.Rotation() * cal.body_from_camera.translation;
  return {r, -(r * c) / cal.scale};
}

namespace {
using Frames = std::vector<StereoFrame>;
using Points = std::vector<Landmark>;
constexpr size_t kMinSupport = 30;

// Work backwards from an already solved exposure. Each edge is integrated
// forwards, from this state to the preceding element in the vector.
struct Sample {
  StereoFrame view;
  State state;
  Preintegration to_next;
  bool fixed = false;
};

bool Covered(const ImuData& imu, int64_t begin, int64_t end) {
  const auto& packets = imu.packets();
  if (begin >= end || end - begin > 100000000 || packets.empty() ||
      begin < packets.front().timestamp || end > packets.back().timestamp)
    return false;
  auto it = std::upper_bound(
      packets.begin(), packets.end(), begin,
      [](int64_t t, const ImuSample& p) { return t < p.timestamp; });
  for (; it != packets.end() && (it - 1)->timestamp < end; ++it)
    if (it->timestamp - (it - 1)->timestamp > 20000000) return false;
  return true;
}

double RotationError(const CameraPose& a, const CameraPose& b) {
  return Eigen::AngleAxisd(a.rotation * b.rotation.transpose()).angle();
}

class Recovery {
 public:
  Recovery(const StartupInputs& in, const Frames& frames, const Points& points,
           Solution& solution, std::ostream& log, std::ostream& diagnostics)
      : in_(in),
        frames_(frames),
        points_(points),
        solution_(solution),
        log_(log),
        diagnostics_(diagnostics),
        frontend_(in.reader.camera(), false, nullptr, in.reader.model()) {}

  // Stops at the first unsupported exposure. No image is fabricated and no
  // disconnected estimate can be attached to the earlier side of a gap.
  void Extend(size_t anchor, size_t bound, bool close_at_bound) {
    if (anchor <= bound) return;
    if (!PrepareReference(anchor)) {
      Rejected("anchor", reference_);
      return;
    }
    const auto& cal = in_.calibration;
    std::vector<Sample> chain;
    chain.push_back({reference_, solution_.states[anchor], {}, true});
    StereoImages last = reference_image_;
    while (static_cast<size_t>(chain.back().view.id) > bound) {
      if (in_.checkpoint) in_.checkpoint();
      const auto& later = chain.back();
      const auto i = static_cast<size_t>(later.view.id - 1);
      const auto& f = frames_[i];
      if (!Covered(in_.imu, f.timestamp + cal.offset_ns,
                   later.view.timestamp + cal.offset_ns)) {
        Rejected("IMU coverage", f);
        break;
      }
      auto edge = in_.integrate(f.timestamp, later.view.timestamp,
                                later.state.BiasValues());
      if (close_at_bound && i == bound) {
        chain.push_back({f, solution_.states[i], std::move(edge), true});
        break;
      }
      auto earlier = in_.reader.Read(static_cast<int>(i));
      if (f.status == "mono_verified") {
        auto existing = f;
        Stamp(existing, earlier);
        if (!Filter(existing)) {
          Rejected("existing pixels", existing);
          break;
        }
        chain.push_back(
            {std::move(existing), solution_.states[i], std::move(edge)});
      } else if (f.status == "placeholder") {
        State prior = PropagateBackward(later.state, edge, solution_.gravity);
        const auto predicted = CameraFromState(prior, cal);
        StereoFrame trial = f;
        bool ok = Track(later.view, last, earlier, predicted, trial);
        // Consecutive LK loses a few tracks at every step. Try the real
        // anchor pixels again when support dwindles, without recycling
        // projected pixels as measurements.
        if (later.view.id != reference_.id &&
            (!ok ||
             2 * trial.observations.size() < reference_.observations.size())) {
          StereoFrame direct = f;
          if (Track(reference_, reference_image_, earlier, predicted, direct) &&
              (!ok || direct.observations.size() > trial.observations.size())) {
            trial = std::move(direct);
            ok = true;
          }
        }
        if (!ok) {
          Rejected(rejection_, trial);
          break;
        }
        const Matrix3 r = trial.pose.rotation.transpose() *
                          cal.body_from_camera.rotation.transpose();
        prior.SetPose(r, cal.scale * trial.pose.Center() -
                             r * cal.body_from_camera.translation);
        trial.status = "mono_backfilled";
        chain.push_back({std::move(trial), prior, std::move(edge)});
      } else {
        break;
      }
      last = std::move(earlier);
      if (i == bound) break;
      // Bound the sparse problem and reset the propagation with the joint
      // estimate. Keep short two-sided initialization intervals together.
      if (chain.size() >= 17 && (!close_at_bound || i - bound > 1)) {
        if (!Commit(chain)) return;
        auto next = std::move(chain.back());
        next.fixed = true;
        chain.clear();
        chain.push_back(std::move(next));
      }
    }
    if (chain.size() > 1 && !(chain.size() == 2 && chain.back().fixed))
      Commit(chain);
  }

 private:
  void Rejected(const char* reason, const StereoFrame& view) {
    diagnostics_ << "Monocular startup VI stopped at " << view.id << " ("
              << reason << ", observations=" << view.observations.size()
              << ")" << std::endl;
  }

  void Stamp(StereoFrame& view, const StereoImages& image) const {
    for (auto& obs : view.observations) {
      obs.binding.reset();
      obs.right = obs.right_y = -1;
    }
    in_.publisher.Stamp(view, image.left_exposure_seconds);
  }

  bool Filter(StereoFrame& view) const {
    const auto& model = *in_.reader.model();
    auto& obs = view.observations;
    std::bitset<16> cells;
    obs.erase(std::remove_if(obs.begin(), obs.end(),
                             [&](const auto& o) {
                               if (!in_.factory.Inlier(
                                       view.pose, o, points_.at(o.point), 2.5))
                                 return true;
                               const int x = std::clamp(
                                   int(4 * o.pixel.x / model.width()), 0, 3);
                               const int y = std::clamp(
                                   int(4 * o.pixel.y / model.height()), 0, 3);
                               cells.set(4 * y + x);
                               return false;
                             }),
              obs.end());
    return obs.size() >= kMinSupport && cells.count() >= 3;
  }

  bool PrepareReference(size_t anchor) {
    reference_ = frames_.at(anchor);
    reference_image_ = in_.reader.Read(reference_.id);
    Stamp(reference_, reference_image_);
    return Filter(reference_);
  }

  bool Track(const StereoFrame& ref, const StereoImages& last,
             const StereoImages& image, const CameraPose& predicted,
             StereoFrame& trial) {
    trial.pose = predicted;
    std::vector<cv::Point2f> seeds;
    const auto& rig = in_.reader.model()->rig();
    for (const auto& o : ref.observations) {
      Eigen::Vector2d p;
      if (rig.ProjectLeft(predicted.Transform(points_.at(o.point).position),
                          p) &&
          p.allFinite())
        seeds.emplace_back(p.x(), p.y());
      else
        seeds.emplace_back(-1.f, -1.f);
    }
    trial.observations =
        frontend_.Track(last.left, image.left, ref.observations, 1., seeds,
                        nullptr, nullptr, image.left_mask);
    const size_t count = trial.observations.size();
    rejection_ = "flow";
    if (count < kMinSupport) return false;
    Stamp(trial, image);
    rejection_ = "PnP";
    if (!TrackModelPixels(in_.factory, trial, points_, in_.reader.camera(),
                          nullptr, in_.config.tracking_budget))
      return false;
    rejection_ = "inliers";
    if (!Filter(trial) || 2 * trial.observations.size() < count)
      return false;
    rejection_ = "IMU innovation";
    return RotationError(trial.pose, predicted) < .03 &&
           in_.calibration.scale *
                   (trial.pose.Center() - predicted.Center()).norm() <
               .05;
  }

  // Dropping a bad early exposure changes the optimization. Restore the
  // original measurements and re-solve just the connected suffix once.
  bool Commit(std::vector<Sample>& chain) {
    auto trial = chain;
    size_t failed = 0;
    if (Solve(trial, failed)) {
      chain = std::move(trial);
      return true;
    }
    Rejected("joint VI", chain.at(failed).view);
    if (failed > 1) {
      chain.resize(failed);
      Solve(chain, failed);
    }
    return false;
  }

  bool Solve(std::vector<Sample>& chain, size_t& failed) {
    if (in_.checkpoint) in_.checkpoint();
    WindowGeometry visual;
    visual.body_from_camera = in_.calibration.body_from_camera;
    visual.scale = in_.calibration.scale;
    visual.factory = &in_.factory;
    // Condition on the final map and one or two solved endpoints. Every
    // intermediate exposure has its own pose, velocity and both IMU biases.
    Vector3 gravity = solution_.gravity;
    ceres::Problem problem;
    size_t pixels = 0;
    for (size_t i = 0; i < chain.size(); ++i) {
      auto& sample = chain[i];
      auto* p = sample.state.pose.data();
      problem.AddParameterBlock(p, 6);
      problem.AddParameterBlock(p + 6, 9);
      if (i) {
        double* next = chain[i - 1].state.pose.data();
        problem.AddResidualBlock(MotionCost(sample.to_next, in_.noise), nullptr,
                                 p, p + 6, next, next + 6, gravity.data());
      }
      if (sample.fixed) {
        problem.SetParameterBlockConstant(p);
        problem.SetParameterBlockConstant(p + 6);
        continue;
      }
      for (auto o : sample.view.observations) {
        const auto& x = points_.at(o.point);
        o.weight /= in_.config.visual_sigma;
        problem.AddResidualBlock(
            ArchivedPixelCost(visual, o, x.position * visual.scale,
                              Eigen::Matrix2d::Identity()),
            DepthWeightedHuber(2., x.depth_information), p);
        ++pixels;
      }
    }
    problem.SetParameterBlockConstant(gravity.data());
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    options.num_threads = 1;
    options.max_num_iterations = 8;
    ceres::Solver::Summary result;
    ceres::Solve(options, &problem, &result);
    if (!result.IsSolutionUsable() || !std::isfinite(result.final_cost) ||
        result.final_cost > result.initial_cost)
      return false;
    // Stage all states until the complete window passes the native pixel
    // test. Rejecting a window leaves the previous terminal result intact.
    for (size_t i = 0; i < chain.size(); ++i) {
      auto& item = chain[i];
      if (item.fixed) continue;
      failed = i;
      const auto updated = CameraFromState(item.state, in_.calibration);
      const auto n = item.view.observations.size();
      if (!updated.translation.allFinite() || !updated.rotation.allFinite() ||
          RotationError(updated, item.view.pose) > .025 ||
          visual.scale * (updated.Center() - item.view.pose.Center()).norm() >
              .04)
        return false;
      item.view.pose = updated;
      if (!Filter(item.view) || 10 * item.view.observations.size() < 7 * n)
        return false;
    }
    for (auto& item : chain) {
      if (item.fixed) continue;
      const auto& view = item.view;
      log_ << view.id << ',' << view.timestamp << ',' << view.status << ','
           << chain.front().view.id << ',' << view.observations.size() << ','
           << chain.size() - 1 << ',' << pixels << ',' << result.initial_cost
           << ',' << result.final_cost << '\n';
      solution_.states.at(view.id) = item.state;
      solution_.startup_frames.push_back(view);
    }
    return true;
  }

  const StartupInputs& in_;
  const Frames& frames_;
  const Points& points_;
  Solution& solution_;
  std::ostream& log_;
  std::ostream& diagnostics_;
  StereoFrontend frontend_;
  StereoFrame reference_;
  StereoImages reference_image_;
  const char* rejection_ = "no match";
};
}  // namespace

size_t RecoverMonocularStartup(const StartupInputs& input,
                               const std::filesystem::path& output,
                               const Frames& frames, const Points& points,
                               size_t first, Solution& solution) {
  if (first >= frames.size() || frames[first].status != "mono_initialized" ||
      !input.calibration.mono_alignment_ns || !(input.calibration.scale > 0.) ||
      !std::all_of(frames.begin(), frames.begin() + first,
                   [](const auto& f) { return f.status == "placeholder"; }))
    return first;
  size_t second = first + 1;
  while (second < frames.size() && frames[second].status != "mono_initialized")
    ++second;
  if (second == frames.size()) return first;
  std::ofstream log(output / "startup_recovery.csv");
  if (!log)
    throw std::runtime_error("Cannot write startup recovery diagnostics");
  log << "frame,timestamp_ns,status,anchor,observations,imu_edges,pixels,"
         "initial_cost,final_cost\n"
      << std::setprecision(16);
  std::ofstream diagnostics(output / "startup_recovery.log");
  Recovery recovery(input, frames, points, solution, log, diagnostics);
  if (second > first + 1) recovery.Extend(second, first, true);
  if (first) recovery.Extend(first, 0, false);
  log.close();
  if (!log)
    throw std::runtime_error("Failed writing startup recovery diagnostics");
  size_t earliest = first, added = 0;
  for (const auto& f : solution.startup_frames) {
    earliest = std::min(earliest, static_cast<size_t>(f.id));
    added += f.status == "mono_backfilled";
  }
  diagnostics << "Monocular startup VI added=" << added
            << " refined=" << solution.startup_frames.size() - added
            << " first=" << earliest << std::endl;
  diagnostics.close();
  if (!diagnostics) throw std::runtime_error("Cannot write startup recovery log");
  return earliest;
}
}  // namespace keyframe::inertial
