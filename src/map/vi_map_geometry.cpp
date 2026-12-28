#include <Eigen/Cholesky>
#include <algorithm>
#include <bitset>
#include <cmath>
#include <random>
#include <unordered_map>

#include "vi_place_map.h"

namespace keyframe::prior {

Matrix3 Heading(double yaw) {
  return Eigen::AngleAxisd(yaw, Vector3::UnitZ()).toRotationMatrix();
}

double Yaw(const Matrix3& rotation) {
  return std::atan2(rotation(1, 0) - rotation(0, 1),
                    rotation(0, 0) + rotation(1, 1));
}

CameraPose GravityAlignment(const CameraPose& target,
                            const CameraPose& source) {
  const Matrix3 r = Heading(Yaw(target.rotation * source.rotation.transpose()));
  return {r, target.translation - r * source.translation};
}

namespace {
constexpr int kMinimum = 14;
using Normal = Eigen::Matrix<double, 6, 6>;

Matrix3 Cross(const Vector3& p) {
  Matrix3 m;
  m << 0., -p.z(), p.y(), p.z(), 0., -p.x(), -p.y(), p.x(), 0.;
  return m;
}
}  // namespace

// Two bearings with known vertical, including origins separated by VI motion.
// (a x b)' [Rz(-yaw) (Pa - Pb) - (Ca - Cb)] = 0. Both yaw roots
// require positive range. No division by the optical-axis component.
int GravityHypotheses(const Correspondence& a, const Correspondence& b,
                      const Vector3& origin_a, const Vector3& origin_b,
                      CameraPose (&solutions)[2]) {
  const auto& u = a.local_ray;
  const auto& v = b.local_ray;
  const Vector3 n = u.cross(v), d = a.point - b.point;
  const Vector3 baseline = origin_a - origin_b;
  const double det = n.squaredNorm();
  if (det < .003 || d.squaredNorm() < .0025) return 0;
  const double x = n.x() * d.x() + n.y() * d.y();
  const double y = n.x() * d.y() - n.y() * d.x();
  const double amplitude = std::hypot(x, y);
  if (amplitude < 1e-6) return 0;
  const double offset = (n.dot(baseline) - n.z() * d.z()) / amplitude;
  if (std::abs(offset) > 1.) return 0;
  int count = 0;
  const double phi = std::atan2(y, x), delta = std::acos(offset);
  for (const double angle : {phi + delta, phi - delta}) {
    const Matrix3 r = Heading(angle);
    const Vector3 diff = r.transpose() * d - baseline;
    const double depth = (u.dot(diff) - u.dot(v) * v.dot(diff)) / det;
    const double other = u.dot(v) * depth - v.dot(diff);
    if (depth > .12 && other > .12 && depth < 150. && other < 150.)
      solutions[count++] = {r, a.point - r * (origin_a + depth * u)};
  }
  return count;
}

namespace {
std::optional<CameraPose> Consensus(
    const CameraModel& camera, const Matrix3& local,
    const std::vector<Correspondence>& matches) {
  const auto calibration = camera.calibration();
  const double threshold =
      std::clamp(4. / calibration.intrinsics.at(0), .004, .028);
  double best_score = 0.;
  std::optional<CameraPose> best;
  const auto evaluate = [&](const Matrix3& yaw, const Vector3& center) {
    int inliers = 0;
    double score = 0.;
    for (const auto& m : matches) {
      const Vector3 delta = m.point - center;
      const double depth = (yaw * m.local_ray).dot(delta);
      if (depth <= .12) continue;
      const double err = delta.squaredNorm() - depth * depth;
      const double bound = threshold * threshold * depth * depth;
      if (err < bound) {
        ++inliers;
        score += 1. - err / bound;
      }
    }
    if (inliers >= kMinimum && score > best_score) {
      best_score = score;
      best = CameraPose{yaw * local, center};
    }
  };
  std::mt19937 rng(712);
  std::uniform_int_distribution<size_t> sample(0, matches.size() - 1);
  for (int trial = 0; trial < 160; ++trial) {
    const auto i = sample(rng), j = sample(rng);
    if (i != j) {
      CameraPose solutions[2];
      const int n = GravityHypotheses(matches[i], matches[j], Vector3::Zero(),
                                      Vector3::Zero(), solutions);
      for (int k = 0; k < n; ++k)
        evaluate(solutions[k].rotation, solutions[k].translation);
    }
    if (trial >= 24 && best_score > .65 * matches.size()) break;
  }
  return best;
}
}  // namespace

std::optional<Fix> VerifyPose(const CameraModel& camera,
                              const Matrix3& local_rotation,
                              const std::vector<Correspondence>& matches) {
  if (matches.size() < kMinimum) return {};
  auto pose = Consensus(camera, local_rotation, matches);
  if (!pose) return {};

  // Independently refine all six camera DOF. Merely projecting a solution
  // onto yaw before checking its tilt would hide gravity inconsistencies.
  Normal h;
  for (int iter = 0; iter < 7; ++iter) {
    h.setZero();
    Eigen::Matrix<double, 6, 1> gradient = Eigen::Matrix<double, 6, 1>::Zero();
    const Matrix3 r = pose->rotation.transpose();
    const double gate = iter < 2 ? 6. : 3.;
    int count = 0;
    for (const auto& m : matches) {
      const Vector3 d = m.point - pose->translation;
      Eigen::Matrix<double, 2, 3> j;
      Eigen::Vector2d predicted;
      if (!camera.ProjectWithJacobian(r * d, predicted, j)) continue;
      const Eigen::Vector2d e = predicted - m.pixel;
      if (e.squaredNorm() > gate * gate) continue;
      Eigen::Matrix<double, 2, 6> a;
      a.leftCols<3>() = -j * r;
      a.rightCols<3>() = j * r * Cross(d);
      const double w = 1. / std::max(1., e.norm() / 1.5);
      h.noalias() += w * a.transpose() * a;
      gradient.noalias() += w * a.transpose() * e;
      ++count;
    }
    if (count < kMinimum) return {};
    const Eigen::LDLT<Normal> factor(h);
    if (!factor.isPositive() || factor.vectorD().minCoeff() < 1.e-6) return {};
    const Eigen::Matrix<double, 6, 1> step = factor.solve(-gradient);
    if (!step.allFinite() || step.norm() > 1.) return {};
    pose->translation += step.head<3>();
    const Vector3 omega = step.tail<3>();
    if (omega.norm() > 1.e-12)
      pose->rotation =
          Eigen::AngleAxisd(omega.norm(), omega.normalized()) * pose->rotation;
    if (iter > 2 && step.norm() < 1.e-7) break;
  }

  const Matrix3 correction = pose->rotation * local_rotation.transpose();
  Fix fix;
  fix.map_from_camera = *pose;
  fix.tilt_rad = std::acos(std::clamp(correction(2, 2), -1., 1.));
  if (fix.tilt_rad > .07) return {};
  const Normal covariance = h.ldlt().solve(Normal::Identity());
  fix.position_sigma = std::sqrt(covariance.topLeftCorner<3, 3>().trace());
  if (!(fix.position_sigma < .16)) return {};
  std::vector<double> errors;
  std::bitset<16> cells;
  // Only reference views that supplied inliers are evidence of diversity.
  // The nearest view or the retrieval winner may have supplied none.
  std::unordered_map<int, int> votes;
  int leading = 0;
  const auto cm = Inverse(*pose);
  for (const auto& m : matches) {
    Eigen::Vector2d projected;
    if (!camera.project(cm.Transform(m.point), projected)) continue;
    const auto error = (m.pixel - projected).norm();
    if (error > 3.) continue;
    const int col = std::clamp(int(m.pixel.x() * 4 / camera.width()), 0, 3);
    const int row = std::clamp(int(m.pixel.y() * 4 / camera.height()), 0, 3);
    cells.set(row * 4 + col);
    if (m.reference >= 0 && ++votes[m.reference] > leading) {
      leading = votes[m.reference];
      fix.reference = m.reference;
    }
    errors.push_back(error);
    if (fix.pixels.size() < 96) fix.pixels.push_back(m);
  }
  fix.inliers = static_cast<int>(errors.size());
  fix.cells = static_cast<int>(cells.count());
  if (fix.inliers < kMinimum || 4 * errors.size() < matches.size() ||
      fix.cells < 5)
    return {};
  auto median = errors.begin() + errors.size() / 2;
  std::nth_element(errors.begin(), median, errors.end());
  fix.median_px = *median;
  if (fix.median_px > 1.8) return {};
  return fix;
}
}  // namespace keyframe::prior
