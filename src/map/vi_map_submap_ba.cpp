#include <ceres/ceres.h>

#include <Eigen/Cholesky>
#include <algorithm>
#include <bitset>
#include <cmath>
#include <set>
#include <unordered_map>
#include <unordered_set>

#include "vi_map_submap.h"

namespace keyframe::prior::submap {
namespace {
using Vec4 = Eigen::Vector4d;
using Mat23 = Eigen::Matrix<double, 2, 3>;
template <int M, int N>
using Jacobian = Eigen::Map<Eigen::Matrix<double, M, N, Eigen::RowMajor>>;

// For each matched point create one temporary local XYZ block. The old
// landmark is fixed. Its finite uncertainty is applied once, even if the
// point was retrieved in several images. No triangulation residual is
// added: those pixels already occur in the reprojection factors.
class MapPoint final : public ceres::SizedCostFunction<3, 4, 3> {
 public:
  MapPoint(const Vector3& target, const Vector3& origin, double focal)
      : target_(target) {
    const Vector3 ray = target - origin;
    const double range = std::max(.2, ray.norm());
    const double radial = 1. / (.015 + .010 * range);
    const double lateral = 1. / (.004 + .75 * range / focal);
    sqrt_ = lateral * Matrix3::Identity() +
            (radial - lateral) / (range * range) * ray * ray.transpose();
  }
  bool Evaluate(double const* const* x, double* residual,
                double** jac) const override {
    const Matrix3 r = Heading(x[0][3]);
    const Vector3 p = r * Eigen::Map<const Vector3>(x[1]);
    Eigen::Map<Vector3> e(residual);
    e = sqrt_ * (p + Eigen::Map<const Vector3>(x[0]) - target_);
    if (jac && jac[0]) {
      Jacobian<3, 4> j(jac[0]);
      j.leftCols<3>() = sqrt_;
      j.col(3) = sqrt_ * Vector3::UnitZ().cross(p);
    }
    if (jac && jac[1]) {
      Jacobian<3, 3> j(jac[1]);
      j = sqrt_ * r;
    }
    return true;
  }

  Matrix3 Information() const { return sqrt_.transpose() * sqrt_; }

 private:
  Vector3 target_;
  Matrix3 sqrt_;
};

// Each live exposure has a small position/yaw correction relative to
// the current VI pose. Roll and pitch retain the local gravity direction.
class RelativeMotion final : public ceres::SizedCostFunction<4, 4> {
 public:
  explicit RelativeMotion(double baseline) {
    const double w = 1. / (.008 + .004 * std::min(8., baseline));
    weights_ << w, w, w, 1. / .003;
  }
  bool Evaluate(double const* const* x, double* residual,
                double** jac) const override {
    Eigen::Map<Vec4> e(residual);
    e = weights_.cwiseProduct(Eigen::Map<const Vec4>(x[0]));
    if (jac && jac[0]) {
      Jacobian<4, 4> j(jac[0]);
      j = weights_.asDiagonal();
    }
    return true;
  }

 private:
  Vec4 weights_;
};

class ImagePoint final : public ceres::SizedCostFunction<2, 4, 3> {
 public:
  ImagePoint(const CameraModel& camera, const CameraPose& lv,
             const Eigen::Vector2d& uv)
      : camera_(camera), lv_(lv), uv_(uv) {}
  bool Evaluate(double const* const* x, double* residual,
                double** jac) const override {
    const Matrix3 r = lv_.rotation.transpose() * Heading(-x[0][3]);
    const Vector3 p = Eigen::Map<const Vector3>(x[1]) - lv_.translation -
                      Eigen::Map<const Vector3>(x[0]);
    Eigen::Vector2d prediction;
    Mat23 j;
    if (!camera_.ProjectWithJacobian(r * p, prediction, j)) return false;
    Eigen::Map<Eigen::Vector2d> e(residual);
    e = prediction - uv_;
    if (jac && jac[0]) {
      Jacobian<2, 4> a(jac[0]);
      a.leftCols<3>() = -j * r;
      a.col(3) = a.leftCols<3>() * Vector3::UnitZ().cross(p);
    }
    if (jac && jac[1]) {
      Jacobian<2, 3> a(jac[1]);
      a = j * r;
    }
    return true;
  }

 private:
  const CameraModel& camera_;
  const CameraPose& lv_;
  Eigen::Vector2d uv_;
};
// Use the 3D consensus to recover training pixels which do not yet carry
// reliable *local* depth. Each existing historical point is represented by
// one shared XYZ block. Never use these auxiliary points to pass the 3D
// consensus count, and never match the held-out image here.
void Expand(Problem& local, const PlaceMap& map, const CameraModel& camera,
            Alignment& fit) {
  std::set<std::pair<int, int>> used;
  std::unordered_set<uint32_t> fixed;
  for (const auto& pair : fit.inliers) {
    fixed.insert(pair.landmark);
    for (const auto& p : local.tracks[pair.track].pixels)
      if (p.feature >= 0) used.emplace(p.view, p.feature);
  }
  struct Candidate {
    const Appearance* source;
    double confidence;
  };
  std::vector<Candidate> proposals;
  const auto lm = Inverse(fit.pose);
  for (const auto& c : local.candidates) {
    if (fixed.count(c.hit.landmark) ||
        used.count({c.pixel.view, c.pixel.feature}))
      continue;
    const auto& v = local.poses[c.pixel.view];
    const auto p = lm.Transform(map.points[c.hit.landmark]);
    Eigen::Vector2d uv;
    if (!camera.project(v.rotation.transpose() * (p - v.translation), uv))
      continue;
    const auto err = (uv - c.pixel.uv).squaredNorm();
    if (err > 6. * 6.) continue;
    proposals.push_back({&c, c.hit.quality / (1. + err / 9.)});
  }
  std::stable_sort(
      proposals.begin(), proposals.end(),
      [](const auto& a, const auto& b) { return a.confidence > b.confidence; });
  std::unordered_map<uint32_t, int> added;
  for (const auto& proposal : proposals) {
    const auto& entry = *proposal.source;
    const auto id = entry.hit.landmark;
    const auto& px = entry.pixel;
    if (used.count({px.view, px.feature})) continue;
    auto index = added.find(id);
    if (index == added.end()) {
      if (added.size() >= 200) continue;
      const int i = int(local.tracks.size());
      index = added.emplace(id, i).first;
      local.tracks.push_back({lm.Transform(map.points[id]), {}, 0., false});
      fit.inliers.push_back(
          {i, id, entry.hit.reference, proposal.confidence, 0});
    }
    auto& pixels = local.tracks[index->second].pixels;
    if (std::any_of(pixels.begin(), pixels.end(), [&](const auto& existing) {
          return existing.view == px.view;
        }))
      continue;
    pixels.push_back(px);
    used.emplace(px.view, px.feature);
  }
}

// Free all three small rotation increments for this diagnostic only. Use
// unmodified reference positions and live poses. A good residual after
// moving temporary points is insufficient evidence of a correct alignment.
bool Verify(const Problem& local, const PlaceMap& map,
            const CameraModel& camera, Alignment& fit, SubmapStats& stats) {
  using Normal = Eigen::Matrix<double, 6, 6>;
  using Vec6 = Eigen::Matrix<double, 6, 1>;
  Normal h = Normal::Zero();
  Vec6 b = Vec6::Zero();
  struct Contribution {
    Normal h;
    Vec6 b;
  };
  std::vector<Contribution> contributions;
  contributions.reserve(fit.inliers.size());
  const auto lm = Inverse(fit.pose);
  std::vector<double> errors;
  std::bitset<16> cells;
  std::bitset<32> frames;
  int tracks = 0, auxiliary = 0, anchors = 0;
  for (const auto& pair : fit.inliers) {
    const auto& track = local.tracks[pair.track];
    const auto& target = map.points[pair.landmark];
    const Vector3 p = lm.Transform(target);
    Normal point_h = Normal::Zero();
    Vec6 point_b = Vec6::Zero();
    int count = 0;
    for (const auto& obs : track.pixels) {
      const auto& view = local.poses[obs.view];
      Eigen::Vector2d predicted;
      Mat23 pixel;
      if (!camera.ProjectWithJacobian(
              view.rotation.transpose() * (p - view.translation), predicted,
              pixel))
        continue;
      const Eigen::Vector2d e = predicted - obs.uv;
      if (e.squaredNorm() > 3.5 * 3.5) continue;
      const double w =
          1. / (std::max(1., e.norm() / 1.5) * track.pixels.size());
      Eigen::Matrix<double, 2, 6> j;
      j.leftCols<3>() = -pixel * view.rotation.transpose() * lm.rotation;
      for (int i = 0; i < 3; ++i)
        j.col(3 + i) = j.leftCols<3>() *
                       Vector3::Unit(i).cross(target - fit.pose.translation);
      point_h.noalias() += w * j.transpose() * j;
      point_b.noalias() += w * j.transpose() * e;
      const int x = std::clamp(int(obs.uv.x() * 4 / camera.width()), 0, 3);
      const int y = std::clamp(int(obs.uv.y() * 4 / camera.height()), 0, 3);
      cells.set(x + 4 * y);
      frames.set(obs.view);
      errors.push_back(e.norm());
      ++count;
    }
    if (count > 0) {
      // All live measurements of this ID share the same uncertainty in
      // map XYZ. Its Jacobian is the negative of the translation block.
      // Marginalise one XYZ perturbation per landmark, including the same
      // finite prior as the bundle. Repeated views must not make a distant
      // facade appear as reliable as a close, well-triangulated anchor.
      const MapPoint prior(
          target, map.places[pair.reference].map_from_camera.translation,
          camera.calibration().intrinsics.at(0));
      const Matrix3 xyz = point_h.topLeftCorner<3, 3>() + prior.Information();
      const Eigen::LDLT<Matrix3> ldlt(xyz);
      if (!ldlt.isPositive()) return false;
      const Eigen::Matrix<double, 6, 3> gain =
          ldlt.solve(point_h.topRows<3>()).transpose();
      contributions.push_back({point_h - gain * point_h.topRows<3>(),
                               point_b - gain * point_b.head<3>()});
      h += contributions.back().h;
      b += contributions.back().b;
    }
    if (pair.exposures) {
      ++anchors;
      if (count >= 2) ++tracks;
    } else if (count > 0)
      ++auxiliary;
  }
  stats.bundle_points = tracks;
  stats.bundle_pixels = int(errors.size());
  stats.expanded = auxiliary;
  stats.status = "reprojection";
  if (tracks < 12 || 2 * tracks < anchors || cells.count() < 5 ||
      frames.count() < 3 || errors.size() < 32)
    return false;
  auto mid = errors.begin() + errors.size() / 2;
  std::nth_element(errors.begin(), mid, errors.end());
  if (*mid > 1.9) return false;
  const Eigen::LDLT<Normal> factor(h);
  if (!factor.isPositive() || factor.vectorD().minCoeff() < 1.e-6) return false;
  const Vec6 step = factor.solve(-b);
  const Normal cov = factor.solve(Normal::Identity());
  fit.sigma = std::sqrt(cov.topLeftCorner<3, 3>().trace());
  fit.tilt = step.segment<2>(3).norm();
  stats.sigma = fit.sigma;
  stats.tilt = fit.tilt;
  stats.status = "uncertain";
  if (!(fit.sigma <= .08)) return false;
  stats.status = "gravity";
  if (!step.allFinite() || fit.tilt >= .03 || step.head<3>().norm() >= .10 ||
      std::abs(step[5]) >= .04)
    return false;

  // A single near, possibly incorrect depth can hide the degeneracy of
  // an entire distant facade. Remove all views of one ID together. Each
  // check reuses a 6x6 normal matrix, never another nonlinear solve.
  stats.status = "fragile";
  for (const auto& c : contributions) {
    const Eigen::LDLT<Normal> reduced(h - c.h);
    if (!reduced.isPositive() || reduced.vectorD().minCoeff() < 1.e-6)
      return false;
    const Vec6 other = reduced.solve(c.b - b);
    const Normal inverse = reduced.solve(Normal::Identity());
    const double sigma = std::sqrt(inverse.topLeftCorner<3, 3>().trace());
    if (!(sigma <= .08) || !other.allFinite() ||
        (step - other).head<3>().norm() >= .10 ||
        (step - other).tail<3>().norm() >= .04)
      return false;
  }
  stats.status = "stable";
  return true;
}
bool Solve(const Problem& local, const PlaceMap& map, const CameraModel& camera,
           Alignment& fit) {
  const auto focal = camera.calibration().intrinsics.at(0);
  Vec4 alignment;
  alignment << fit.pose.translation, Yaw(fit.pose.rotation);
  std::vector<Vec4> motion(local.poses.size(), Vec4::Zero());
  std::vector<Vector3> points(fit.inliers.size());
  ceres::Problem problem;
  for (size_t i = 0; i < motion.size(); ++i)
    problem.AddResidualBlock(
        new RelativeMotion(local.poses[i].translation.norm()), nullptr,
        motion[i].data());
  auto* huber = new ceres::HuberLoss(1.5);
  for (size_t i = 0; i < fit.inliers.size(); ++i) {
    const auto& pair = fit.inliers[i];
    const auto& track = local.tracks[pair.track];
    points[i] = track.point;
    problem.AddResidualBlock(
        new MapPoint(map.points[pair.landmark],
                     map.places[pair.reference].map_from_camera.translation,
                     focal),
        new ceres::HuberLoss(2.5), alignment.data(), points[i].data());
    for (const auto& obs : track.pixels)
      problem.AddResidualBlock(
          new ImagePoint(camera, local.poses[obs.view], obs.uv), huber,
          motion[obs.view].data(), points[i].data());
  }
  ceres::Solver::Options opts;
  opts.max_num_iterations = 6;
  opts.num_threads = 1;
  opts.linear_solver_type = ceres::DENSE_SCHUR;
  opts.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(opts, &problem, &summary);
  if (!summary.IsSolutionUsable() ||
      summary.final_cost > summary.initial_cost + 1.e-7 ||
      !alignment.allFinite() ||
      (alignment.head<3>() - fit.pose.translation).norm() > .35 ||
      std::abs(alignment[3] - Yaw(fit.pose.rotation)) > .09)
    return false;
  for (const auto& delta : motion)
    if (!delta.allFinite() || delta.head<3>().norm() > .08 ||
        std::abs(delta[3]) > .02)
      return false;
  fit.pose = {Heading(alignment[3]), alignment.head<3>()};
  return true;
}
}  // namespace

bool Adjust(const Problem& local, const PlaceMap& map,
            const CameraModel& camera, Alignment& fit, SubmapStats& stats) {
  if (fit.inliers.size() < 12) return false;
  if (fit.inliers.size() > 120) fit.inliers.resize(120);
  if (!Solve(local, map, camera, fit)) return false;
  auto primary_stats = stats;
  const bool primary = Verify(local, map, camera, fit, primary_stats);
  // Appearance-only pixels may rescue missing local depth but may also
  // include a repeated pattern. Keep the independently verified metric
  // solution if adding them degrades the fit. Neither pass sees the probe.
  Problem extra = local;
  Alignment updated = fit;
  Expand(extra, map, camera, updated);
  if (updated.inliers.size() > fit.inliers.size() &&
      Solve(extra, map, camera, updated)) {
    auto refined_stats = stats;
    const bool refined = Verify(extra, map, camera, updated, refined_stats);
    if (refined && (!primary || updated.sigma <= fit.sigma)) {
      if (primary && ((fit.pose.translation - updated.pose.translation).norm() >
                          std::max(.05, 2. * (fit.sigma + updated.sigma)) ||
                      std::abs(Yaw(fit.pose.rotation *
                                   updated.pose.rotation.transpose())) > .03)) {
        stats = refined_stats;
        stats.status = "inconsistent";
        return false;
      }
      fit.pose = updated.pose;
      fit.sigma = updated.sigma;
      fit.tilt = updated.tilt;
      stats = refined_stats;
      return true;
    }
    if (!primary) {
      stats = refined_stats;
      return false;
    }
  }
  stats = primary_stats;
  return primary;
}
}  // namespace keyframe::prior::submap
