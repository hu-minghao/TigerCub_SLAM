#include <Eigen/Cholesky>
#include <bitset>
#include <map>
#include <random>
#include <unordered_set>

#include "vi_place_map.h"

namespace keyframe::prior {
namespace {

constexpr size_t kTraining = 4;
constexpr size_t kSeedPoints = 96;
using Normal = Eigen::Matrix<double, 6, 6>;

// Origin relative to the last camera centre in the *odometry* frame. The
// unknown translation is the map position of that centre. This keeps the
// rotational Jacobian independent of how far the vehicle has travelled.
struct Ray {
  const Correspondence* m;
  Vector3 origin;
  Matrix3 co;
  size_t view;
  bool seed;
};

std::optional<CameraPose> Seed(const std::vector<Ray>& rays, double focal) {
  std::vector<const Ray*> sample;
  for (const auto& ray : rays)
    if (ray.seed) sample.push_back(&ray);
  if (sample.size() < 60) return {};
  const double angle = std::clamp(5. / focal, .005, .03);
  std::mt19937 rng(127);
  std::uniform_int_distribution<size_t> pick(0, sample.size() - 1);
  double best = 0.;
  std::optional<CameraPose> result;
  for (int trial = 0; trial < 640; ++trial) {
    const auto& a = *sample[pick(rng)];
    const auto& b = *sample[pick(rng)];
    if (a.view == b.view || a.m->landmark == b.m->landmark) continue;
    CameraPose hypotheses[2];
    const int n = GravityHypotheses(*a.m, *b.m, a.origin, b.origin, hypotheses);
    for (int i = 0; i < n; ++i) {
      const auto& pose = hypotheses[i];
      double score = 0.;
      std::array<int, kTraining> support{};
      for (const auto* x : sample) {
        const auto& m = *x->m;
        const Vector3 delta =
            pose.rotation.transpose() * (m.point - pose.translation) -
            x->origin;
        const double z = m.local_ray.dot(delta);
        if (z < .12) continue;
        const double error = delta.squaredNorm() - z * z;
        const double bound = angle * angle * z * z;
        if (error > bound) continue;
        ++support[x->view];
        score += 1. - error / bound;
      }
      if (score > best &&
          *std::min_element(support.begin(), support.end()) >= 4) {
        best = score;
        result = pose;
      }
    }
    if (trial >= 80 && best > .60 * sample.size()) break;
  }
  return result;
}

bool Refine(const CameraModel& camera, const std::vector<Ray>& train,
            CameraPose& pose, double& sigma) {
  // Fit the two tilt angles independently to verify the observed vertical.
  // They never become state variables of the map-to-odometry transform.
  for (int i = 0; i < 10; ++i) {
    const double gate = i < 2 ? 7. : i < 4 ? 5. : 3.;
    Normal h = Normal::Zero();
    Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();
    int count = 0;
    for (const auto& ray : train) {
      const Matrix3 cm = ray.co * pose.rotation.transpose();
      const Vector3 d = ray.m->point - pose.translation;
      Eigen::Vector2d projected;
      Eigen::Matrix<double, 2, 3> jac;
      if (!camera.ProjectWithJacobian(cm * d - ray.co * ray.origin, projected,
                                      jac))
        continue;
      const Eigen::Vector2d error = projected - ray.m->pixel;
      if (error.squaredNorm() > gate * gate) continue;
      const double w = 1. / std::max(1., error.norm() / 1.5);
      Eigen::Matrix<double, 2, 6> j;
      j.leftCols<3>() = -jac * cm;
      for (int axis = 0; axis < 3; ++axis)
        j.col(3 + axis) = j.leftCols<3>() * Vector3::Unit(axis).cross(d);
      h.noalias() += w * j.transpose() * j;
      b.noalias() += w * j.transpose() * error;
      ++count;
    }
    if (count < 60) return false;
    Eigen::LDLT<Normal> factor(h);
    if (!factor.isPositive() || factor.vectorD().minCoeff() < 1.e-6)
      return false;
    const Eigen::Matrix<double, 6, 1> step = factor.solve(-b);
    const Vector3 omega = step.tail<3>();
    if (!step.allFinite() || step.head<3>().norm() > 2. || omega.norm() > .15)
      return false;
    pose.translation += step.head<3>();
    if (omega.norm() > 1.e-12)
      pose.rotation =
          Eigen::AngleAxisd(omega.norm(), omega.normalized()) * pose.rotation;
    if (i >= 5 && (step.norm() < 1.e-6 || i == 9)) {
      const Normal covariance = factor.solve(Normal::Identity());
      sigma = std::sqrt(covariance.topLeftCorner<3, 3>().trace());
      return sigma < .12;
    }
  }
  return false;
}

struct Distribution {
  std::unordered_set<uint32_t> ids;
  std::bitset<16> cells;
  std::bitset<4> columns;
  std::vector<double> errors, ranges;
  Eigen::Vector2d sum = Eigen::Vector2d::Zero();
  Eigen::Matrix2d second = Eigen::Matrix2d::Zero();
  std::map<int, int> votes;
  int leading = 0;

  bool Spread() const {
    if (errors.empty()) return false;
    const double n = static_cast<double>(errors.size());
    const Eigen::Matrix2d cov = second / n - sum * sum.transpose() / (n * n);
    // det/trace is a conservative lower bound on the smaller eigenvalue.
    return cov.trace() > .01 && cov.determinant() > .025 * .025 * cov.trace();
  }

  bool Add(const CameraModel& camera, const CameraPose& pose, const Ray& ray) {
    const auto& m = *ray.m;
    const Vector3 p =
        pose.rotation.transpose() * (m.point - pose.translation) - ray.origin;
    Eigen::Vector2d uv;
    if (!camera.project(ray.co * p, uv)) return false;
    const double error = (uv - m.pixel).norm();
    if (error > 3.) return false;
    const int col = std::clamp(int(m.pixel.x() * 4 / camera.width()), 0, 3);
    const int row = std::clamp(int(m.pixel.y() * 4 / camera.height()), 0, 3);
    columns.set(col);
    cells.set(4 * row + col);
    const Eigen::Vector2d v(m.pixel.x() / camera.width(),
                            m.pixel.y() / camera.height());
    sum += v;
    second.noalias() += v * v.transpose();
    errors.push_back(error);
    if (ids.insert(m.landmark).second) ranges.push_back(p.norm());
    if (++votes[m.reference] > votes[leading]) leading = m.reference;
    return true;
  }
};

double Median(std::vector<double>& x) {
  auto p = x.begin() + x.size() / 2;
  std::nth_element(x.begin(), p, x.end());
  return *p;
}

}  // namespace

std::optional<Fix> SequenceRecovery::Observe(
    const CameraModel& camera, uint64_t segment, int64_t stamp,
    const CameraPose& oc, std::vector<Correspondence> points) {
  if (segment != segment_ ||
      (!views_.empty() && (stamp <= views_.back().stamp ||
                           stamp - views_.back().stamp > 1500000000LL)))
    views_.clear();
  segment_ = segment;
  if (!views_.empty() && stamp - views_.back().stamp < 200000000LL) return {};
  if (points.size() < 24) {
    views_.clear();
    return {};
  }
  if (views_.size() > kTraining) views_.erase(views_.begin());
  views_.push_back({stamp, oc, std::move(points)});
  if (views_.size() <= kTraining) return {};

  double baseline = 0.;
  std::vector<Ray> rays;
  for (size_t i = 0; i < kTraining; ++i) {
    const auto& v = views_[i];
    const Vector3 origin = v.oc.translation - oc.translation;
    baseline = std::max(baseline, origin.norm());
    for (size_t j = 0; j < v.points.size(); ++j)
      rays.push_back({&v.points[j], origin, v.oc.rotation.transpose(), i,
                      j < kSeedPoints});
  }
  if (baseline < .35) return {};
  const double focal = camera.calibration().intrinsics.at(0);
  auto solution = Seed(rays, focal);
  Fix fix;
  if (!solution || !Refine(camera, rays, *solution, fix.position_sigma))
    return {};
  fix.tilt_rad = std::acos(std::clamp(solution->rotation(2, 2), -1., 1.));
  if (fix.tilt_rad > .035) return {};
  Distribution train;
  std::array<int, kTraining> views{};
  for (const auto& ray : rays)
    if (train.Add(camera, *solution, ray)) ++views[ray.view];
  if (train.ids.size() < 60 ||
      *std::min_element(views.begin(), views.end()) < 16 ||
      train.columns.count() < 3 || train.cells.count() < 5 ||
      Median(train.errors) > 1.9)
    return {};
  // Distant, repeated facades can support a very precise yaw and a completely
  // different translation. Bound the metric footprint of a pixel and require
  // a real translational baseline relative to the observed scene depth.
  const double range = Median(train.ranges);
  if (range > .085 * focal || baseline < .02 * range) return {};

  // Do not use the last exposure for sampling, seeding or refinement. Only
  // its real pixels are eligible to enter the temporal fusion window once.
  Distribution test;
  size_t rank = 0, top = 0;
  for (const auto& m : views_.back().points) {
    const bool seed = rank++ < kSeedPoints;
    if (!test.Add(
            camera, *solution,
            {&m, Vector3::Zero(), oc.rotation.transpose(), kTraining, seed}))
      continue;
    top += seed;
    if (fix.pixels.size() < 96) fix.pixels.push_back(m);
  }
  // A band of features may fall entirely inside a single grid row. Require
  // continuous 2D spread, extra support and stronger conditioning in this case.
  const bool spread = test.cells.count() >= 4 && test.ids.size() >= 30 &&
                      train.ids.size() >= 90 && fix.ConstrainsPosition() &&
                      test.Spread();
  if (test.ids.size() < 20 || 5 * top < std::min(kSeedPoints, rank) ||
      test.columns.count() < 3 || (test.cells.count() < 5 && !spread))
    return {};
  fix.median_px = Median(test.errors);
  if (fix.median_px > 1.9) return {};
  fix.map_from_camera = {solution->rotation * oc.rotation,
                         solution->translation};
  fix.cells = static_cast<int>(test.cells.count());
  fix.reference = test.leading;
  fix.inliers = static_cast<int>(test.ids.size());
  fix.sequence = true;
  return fix;
}
}  // namespace keyframe::prior
