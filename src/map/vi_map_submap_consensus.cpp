#include <Eigen/Cholesky>
#include <algorithm>
#include <bitset>
#include <cmath>
#include <random>
#include <unordered_set>

#include "vi_map_submap.h"

namespace keyframe::prior::submap {
namespace {
// Scale and gravity are observable in a healthy VI session. Reject a scale
// discrepancy instead of letting an unconstrained similarity absorb it.
struct Link {
  Pair pair;
  Vector3 point, target;
  Matrix3 information;
  double weight, radius2;
};
struct Seed {
  CameraPose pose;
  double score = 0.;
};
bool Near(const CameraPose& a, const CameraPose& b) {
  return (a.translation - b.translation).squaredNorm() < .25 * .25 &&
         std::abs(Yaw(a.rotation * b.rotation.transpose())) < .07;
}

std::vector<Link> Links(const Problem& problem, const PlaceMap& map,
                        const CameraModel& camera) {
  auto pairs = problem.pairs;
  std::stable_sort(
      pairs.begin(), pairs.end(),
      [](const Pair& a, const Pair& b) { return a.quality > b.quality; });
  const auto f = camera.calibration().intrinsics.at(0);
  std::vector<Link> links;
  for (const auto& pair : pairs) {
    const auto& track = problem.tracks[pair.track];
    const auto& p = track.point;
    const Vector3 ray =
        p - problem.poses[track.pixels.front().view].translation;
    const double range = ray.norm();
    if (!(range > .15 && range < 90.)) continue;
    // Depth is much less certain along the ray than across it. These are
    // consensus gates, not additional observations in the bundle adjustment.
    const double lateral = .045 + 3. * range / f;
    const double axial =
        lateral +
        std::min(1.5, 1.3 * range / (f * std::max(.014, track.parallax)));
    const double w = 1. / (lateral * lateral);
    const Matrix3 info = w * Matrix3::Identity() +
                         ((1. / (axial * axial) - w) / ray.squaredNorm()) *
                             ray * ray.transpose();
    links.push_back({pair, p, map.points[pair.landmark], info,
                     .25 + std::min(1., pair.quality), axial * axial});
    if (links.size() == 512) break;
  }
  return links;
}

// The metric residual is expressed in the local frame, in which each
// track's anisotropic information matrix is constant.
double Cost(const Link& link, const CameraPose& lm, Vector3& error) {
  const Vector3 point = lm.Transform(link.target);
  error = point - link.point;
  if (error.squaredNorm() > link.radius2) return 2.;
  return error.dot(link.information * error);
}

std::vector<Seed> Hypotheses(const std::vector<Link>& links) {
  std::vector<Seed> seeds;
  if (links.size() < 12) return seeds;
  std::mt19937 rng(2147);
  for (int trial = 0; trial < 640; ++trial) {
    const size_t n = trial < 96    ? std::min<size_t>(48, links.size())
                     : trial < 240 ? std::min<size_t>(128, links.size())
                                   : links.size();
    std::uniform_int_distribution<size_t> pick(0, n - 1);
    const auto& a = links[pick(rng)];
    const auto& b = links[pick(rng)];
    if (a.pair.track == b.pair.track || a.pair.landmark == b.pair.landmark)
      continue;
    const Vector3 d = a.point - b.point;
    const Vector3 e = a.target - b.target;
    const double length = d.head<2>().norm();
    if (length < .35 ||
        std::abs(length - e.head<2>().norm()) > .12 + .20 * length ||
        std::abs(d.z() - e.z()) > .15 + .14 * length)
      continue;
    const auto r = Heading(std::atan2(d.x() * e.y() - d.y() * e.x(),
                                      d.x() * e.x() + d.y() * e.y()));
    const CameraPose ml{r,
                        .5 * (a.target + b.target - r * (a.point + b.point))};
    const auto lm = Inverse(ml);
    double score = 0.;
    int count = 0;
    for (const auto& link : links) {
      Vector3 delta;
      const double cost = Cost(link, lm, delta);
      if (cost < 1.) {
        score += link.weight * (1. - cost);
        ++count;
      }
    }
    if (count < 10) continue;
    auto old = std::find_if(seeds.begin(), seeds.end(),
                            [&](const auto& s) { return Near(s.pose, ml); });
    if (old != seeds.end()) {
      if (old->score < score) *old = {ml, score};
    } else
      seeds.push_back({ml, score});
  }
  std::sort(seeds.begin(), seeds.end(),
            [](const Seed& a, const Seed& b) { return a.score > b.score; });
  if (seeds.size() > 12) seeds.resize(12);
  return seeds;
}

bool Refine(const std::vector<Link>& links, Alignment& alignment) {
  auto& ml = alignment.pose;
  for (int iteration = 0; iteration < 6; ++iteration) {
    const auto lm = Inverse(ml);
    Eigen::Matrix4d h = Eigen::Matrix4d::Zero();
    Eigen::Vector4d b = Eigen::Vector4d::Zero();
    std::unordered_set<int> local, refs;
    std::unordered_set<uint32_t> targets;
    uint32_t exposures = 0;
    auto& inliers = alignment.inliers;
    inliers.clear();
    for (const auto& link : links) {
      const auto& pair = link.pair;
      if (local.count(pair.track) || targets.count(pair.landmark)) continue;
      Vector3 error;
      const double cost = Cost(link, lm, error);
      if (!(cost < 1.)) continue;
      local.insert(pair.track);
      targets.insert(pair.landmark);
      refs.insert(pair.reference);
      exposures |= pair.exposures;
      inliers.push_back(pair);
      Eigen::Matrix<double, 3, 4> j;
      j.leftCols<3>() = -lm.rotation;
      j.col(3) = -Vector3::UnitZ().cross(link.point + error);
      const double w = link.weight / (1. + 4. * cost);
      h.noalias() += w * j.transpose() * link.information * j;
      b.noalias() += w * j.transpose() * link.information * error;
    }
    if (inliers.size() < 12 || refs.size() < 2 ||
        std::bitset<32>(exposures).count() < 3)
      return false;
    if (iteration == 5) return true;
    const Eigen::LDLT<Eigen::Matrix4d> factor(h);
    if (!factor.isPositive() || factor.vectorD().minCoeff() < 1.e-6)
      return false;
    const Eigen::Vector4d step = factor.solve(-b);
    if (!step.allFinite() || step.head<3>().norm() > .8 ||
        std::abs(step[3]) > .2)
      return false;
    ml.translation += step.head<3>();
    ml.rotation = Heading(step[3]) * ml.rotation;
  }
  return false;
}
}  // namespace

std::vector<Alignment> Consensus(const Problem& local, const PlaceMap& map,
                                 const CameraModel& camera) {
  const auto links = Links(local, map, camera);
  std::vector<Alignment> result;
  for (const auto& seed : Hypotheses(links)) {
    Alignment fit;
    fit.pose = seed.pose;
    if (!Refine(links, fit)) continue;
    auto same = std::find_if(
        result.begin(), result.end(),
        [&](const auto& other) { return Near(fit.pose, other.pose); });
    if (same == result.end())
      result.push_back(std::move(fit));
    else if (same->inliers.size() < fit.inliers.size())
      *same = std::move(fit);
  }
  std::stable_sort(result.begin(), result.end(),
                   [](const auto& a, const auto& b) {
                     return a.inliers.size() > b.inliers.size();
                   });
  if (result.size() > 3) result.resize(3);
  return result;
}
}  // namespace keyframe::prior::submap
