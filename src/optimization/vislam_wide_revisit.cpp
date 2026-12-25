#include "vislam_wide_revisit.h"

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <unordered_set>

namespace keyframe::inertial {
namespace {
using Pixel = cv::Point2f;
using Vec2 = Eigen::Vector2d;
constexpr int kRadius = 7;
struct SearchPolicy {
  size_t support, cells;
  double min_ratio, max_ratio, min_cos, max_offset, max_radius, ncc,
      inlier_ratio;
};

const SearchPolicy& Policy(RevisitMode mode) {
  static constexpr SearchPolicy batch{10,  3,   .65, 1.5, .935,
                                      .55, 60., .83, .55};
  // A single opposite-heading pair often sees only a narrow strip. Its
  // inliers must be corroborated in at least two more image pairs.
  static constexpr SearchPolicy proposal{5,   2,    .55, 1. / .55, .68,
                                         kRevisitSeedM, 120., .78, .49};
  // With a displacement hypothesis we can predict more oblique rays
  // while searching a much smaller area. Keep the same texture, inlier
  // and spatial support tests as the initial search.
  static constexpr SearchPolicy recheck{5,   2,   .55, 1. / .55, .55,
                                        .22, 55., .78, .49};
  if (mode == RevisitMode::kRecheck) return recheck;
  return mode == RevisitMode::kBatch ? batch : proposal;
}

bool Inside(Pixel p, cv::Size size, int margin) {
  return p.x >= margin && p.y >= margin && p.x < size.width - margin &&
         p.y < size.height - margin;
}

// Resample the host patch on the destination pixel grid before the
// translation search. Ordinary LK cannot absorb a large local rotation
// or the change in KB4 magnification between two edges of the image.
bool Search(const cv::Mat& host, const cv::Mat& target,
            const WideOverlap::Prediction& seed, const Eigen::Matrix2d& warp,
            double focal, const SearchPolicy& policy,
            WideRevisit::Match& result) {
  const double det = warp.determinant();
  if (!(det > .4 && det < 2.5) || !Inside(seed.target, target.size(), 1) ||
      !(seed.range_m >= .5) || !std::isfinite(seed.range_m))
    return false;
  const Eigen::Matrix2d inverse = warp.inverse();
  if (!(inverse.squaredNorm() <= 5.5)) return false;
  // All four corners, including a margin for bilinear interpolation,
  // must be in the source image. Padding creates spurious NCC edges.
  const Vec2 extent = kRadius * inverse.cwiseAbs().rowwise().sum();
  if (!(seed.host.x >= extent.x() && seed.host.y >= extent.y() &&
        seed.host.x + extent.x() < host.cols - 1 &&
        seed.host.y + extent.y() < host.rows - 1))
    return false;
  const Vec2 d =
      Vec2(seed.host.x, seed.host.y) - inverse * Vec2(kRadius, kRadius);
  const cv::Matx23d map(inverse(0, 0), inverse(0, 1), d.x(), inverse(1, 0),
                        inverse(1, 1), d.y());
  constexpr int width = 2 * kRadius + 1;
  cv::Mat patch;
  cv::warpAffine(host, patch, map, {width, width},
                 cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
  cv::Scalar mean, stddev;
  cv::meanStdDev(patch, mean, stddev);
  if (stddev[0] < 5.) return false;

  const int radius = int(std::clamp(focal * policy.max_offset / seed.range_m,
                                    14., policy.max_radius)) +
                     kRadius;
  const cv::Rect search(int(seed.target.x) - radius,
                        int(seed.target.y) - radius, 2 * radius + 1,
                        2 * radius + 1);
  const auto roi = search & cv::Rect({}, target.size());
  if (roi.width < width + 2 || roi.height < width + 2) return false;
  cv::Mat scores;
  cv::matchTemplate(target(roi), patch, scores, cv::TM_CCOEFF_NORMED);
  double best, second;
  cv::Point peak;
  cv::minMaxLoc(scores, nullptr, &best, nullptr, &peak);
  if (best < policy.ncc || peak.x == 0 || peak.x + 1 >= scores.cols ||
      peak.y == 0 || peak.y + 1 >= scores.rows)
    return false;

  // A local quadratic peak gives a subpixel seed. Reject ambiguous
  // repetitions such as adjacent identical lamps, even at high NCC.
  auto refine = [&](cv::Point axis) {
    const double a = scores.at<float>(peak - axis),
                 b = scores.at<float>(peak + axis);
    const double h = 2. * best - a - b;
    return h > 1.e-5 ? float(.5 * (b - a) / h) : 0.f;
  };
  const Pixel q(peak.x + roi.x + kRadius + refine({1, 0}),
                peak.y + roi.y + kRadius + refine({0, 1}));
  cv::circle(scores, peak, 5, cv::Scalar(0), -1);
  cv::minMaxLoc(scores, nullptr, &second);
  if (best - second < .015) return false;
  result = {seed.point, q, best};
  return true;
}

struct Vote {
  WideRevisit::Match match;
  Vector3 offset, ray;
  Matrix3 h;
  Vector3 b;
  double weight, initial_error;
};

// Keep the VI attitude fixed for the geometric test. For world ray u,
// point X and predicted centre C, cross(u, X-C-d) should vanish. This
// gives a linear fit of d, weighted by inverse squared range. Independent
// directions are necessary to resolve translation along the viewing ray.
WideRevisit Consensus(const std::vector<Vote>& votes, cv::Size size,
                      const SearchPolicy& policy) {
  if (votes.size() < policy.support) return {};
  auto error = [](const Vote& vote, const Vector3& shift) {
    const Vector3 p = vote.offset - shift;
    if (p.dot(vote.ray) <= 0.) return 1.e12;
    return vote.ray.cross(p).squaredNorm() * vote.weight;
  };
  const double max_shift = std::max(kDirectRevisitM, policy.max_offset);
  Vector3 shift = Vector3::Zero();
  double best = 0.;
  cv::RNG random(119);
  for (int trial = 0; trial < 96; ++trial) {
    const auto& a = votes[random.uniform(0, int(votes.size()))];
    const auto& b = votes[random.uniform(0, int(votes.size()))];
    if (std::abs(a.ray.dot(b.ray)) > .99) continue;
    const Vector3 candidate = (a.h + b.h).ldlt().solve(a.b + b.b);
    if (!candidate.allFinite() || candidate.norm() > max_shift) continue;
    double score = 0.;
    for (const auto& v : votes)
      score += std::max(0., 1. - error(v, candidate) / (2.5 * 2.5));
    if (score > best) {
      best = score;
      shift = candidate;
    }
  }
  if (best == 0.) return {};
  for (double gate : {3., 2.5, 2.}) {
    Matrix3 h = Matrix3::Zero();
    Vector3 b = Vector3::Zero();
    for (const auto& v : votes) {
      if (error(v, shift) > gate * gate) continue;
      h += v.h;
      b += v.b;
    }
    if (!(h.determinant() > 1.e-4 * std::pow(h.trace(), 3))) return {};
    shift = h.ldlt().solve(b);
    if (!shift.allFinite() || shift.norm() > max_shift) return {};
  }

  WideRevisit result;
  std::unordered_set<int> cells;
  std::vector<double> errors;
  for (const auto& v : votes) {
    if (error(v, shift) > 4.) continue;
    const auto p = v.match.pixel;
    if (std::any_of(result.matches.begin(), result.matches.end(),
                    [&](const auto& m) { return cv::norm(m.pixel - p) < 2.; }))
      continue;
    result.matches.push_back(v.match);
    cells.insert(int(6 * p.x / size.width) + 6 * int(6 * p.y / size.height));
    errors.push_back(v.initial_error);
  }
  if (cells.size() < policy.cells || errors.size() < policy.support ||
      errors.size() < policy.inlier_ratio * votes.size())
    return {};
  auto mid = errors.begin() + errors.size() / 2;
  std::nth_element(errors.begin(), mid, errors.end());
  result.correction = shift;
  result.median_error = *mid;
  return result;
}
}  // namespace

WideOverlap PredictOverlap(const ViewProjection& camera, cv::Size size,
                           const CameraPose& host, const CameraPose& target,
                           const std::vector<Observation>& pixels,
                           const std::vector<Landmark>& points, double scale,
                           RevisitMode mode) {
  const auto& policy = Policy(mode);
  if (!camera.raw() || pixels.size() < policy.support || !(scale > 0.) ||
      !std::isfinite(scale) || size.width <= 36 || size.height <= 36)
    return {};
  const Vector3 a = host.Center(), b = target.Center();
  const double distance = scale * (a - b).norm();
  if (distance > 2.4) return {};
  const Matrix3 relative = target.rotation * host.rotation.transpose();
  const double angle =
      std::acos(std::clamp(.5 * (relative.trace() - 1.), -1., 1.));
  if (angle < .65 || angle > 2.8) return {};
  WideOverlap overlap;
  for (const auto& o : pixels) {
    if (o.weight < .45 || !Inside(o.pixel, size, 18)) continue;
    const auto& x = points.at(o.point).position;
    const Vector3 u = x - a, v = x - b;
    const double ru = u.norm(), rv = v.norm();
    if (rv * scale < .5 || rv < policy.min_ratio * ru ||
        rv > policy.max_ratio * ru || u.dot(v) < policy.min_cos * ru * rv)
      continue;
    Pixel q;
    if (!camera.Left(target.rotation * v, q) || !Inside(q, size, 12)) continue;
    overlap.predictions.push_back({o.point, o.pixel, q, rv * scale});
  }
  if (overlap.predictions.size() < policy.support) return {};
  overlap.score = overlap.predictions.size() / (.5 + distance + .18 * angle);
  return overlap;
}

WideRevisit MatchWideView(const ViewProjection& camera,
                          const WideOverlap& overlap, const cv::Mat& host,
                          const cv::Mat& target, const CameraPose& from,
                          const CameraPose& to,
                          const std::vector<Landmark>& points, double scale,
                          RevisitMode mode) {
  const auto& policy = Policy(mode);
  if (host.empty() || target.empty() || !camera.raw() ||
      host.type() != target.type() ||
      (host.type() != CV_8U && host.type() != CV_32F) || !(scale > 0.) ||
      !std::isfinite(scale))
    return {};
  std::vector<Vote> votes;
  const double focal = std::min(camera.nominal().fx, camera.nominal().fy);
  if (!(focal > 0.) || !std::isfinite(focal)) return {};
  // Bound template searches in a single live update. Take a deterministic
  // subsample across the entire set of predicted correspondences.
  const size_t n = overlap.predictions.size();
  const size_t budget =
      mode == RevisitMode::kBatch ? n : std::min<size_t>(48, n);
  for (size_t i = 0; i < budget; ++i) {
    const auto& seed = overlap.predictions[i * n / budget];
    const auto& x = points.at(seed.point).position;
    const auto warp = camera.Warp(x, from, to);
    WideRevisit::Match match{};
    Vector3 ray;
    if (!Search(host, target, seed, warp, focal, policy, match) ||
        !camera.Bearing(match.pixel, ray))
      continue;
    const Vector3 u = to.rotation.transpose() * ray;
    const Vector3 offset = scale * (x - to.Center());
    const double weight = std::pow(focal / seed.range_m, 2);
    const Matrix3 h = weight * (Matrix3::Identity() - u * u.transpose());
    votes.push_back({match, offset, u, h, h * offset, weight,
                     cv::norm(match.pixel - seed.target)});
  }
  return Consensus(votes, target.size(), policy);
}
}  // namespace keyframe::inertial
