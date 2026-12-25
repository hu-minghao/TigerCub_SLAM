#include "vislam_right_yaw.h"

#include <Eigen/Cholesky>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

#include "tiger_vslam/rectified_projection_internal.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace keyframe::inertial {
namespace {
double CorrectRay(double x, double angle) {
  const double tangent = std::tan(angle);
  return (x - tangent) / (1. + x * tangent);
}

class RightYawPixel final : public ceres::SizedCostFunction<3, 6, 3, 1> {
 public:
  RightYawPixel(const WindowGeometry& geometry, const Observation& obs)
      : pixel_(PixelCost(geometry, obs)) {
    const auto& factory = *geometry.factory;
    if (obs.right < 0. || !factory.geometry() ||
        factory.kind() != StereoFactorKind::kRectifiedStereo ||
        pixel_->num_residuals() != 3)
      throw std::invalid_argument(
          "Right yaw requires a rectified stereo observation");
    const auto& camera = factory.geometry()->camera();
    x_ = (obs.right - camera.cx) / camera.fx;
    weight_ = camera.fx * obs.weight / factory.noise()->config().right.sigma_u;
  }

  bool Evaluate(double const* const* p, double* r, double** j) const override {
    if (!pixel_->Evaluate(p, r, j)) return false;
    // Only the measured right U changes. Its whitening is independent of
    // the two left rows, and its derivative wrt pose and point is zero.
    const double u = CorrectRay(x_, p[2][0]);
    r[2] += weight_ * (x_ - u);
    if (j && j[2]) {
      j[2][0] = j[2][1] = 0.;
      j[2][2] = weight_ * (1. + u * u);
    }
    return std::isfinite(r[2]);
  }

 private:
  std::unique_ptr<ceres::CostFunction> pixel_;
  double x_, weight_;
};

struct Prior final : ceres::SizedCostFunction<1, 1> {
  explicit Prior(double sigma) : weight(1. / sigma) {}
  bool Evaluate(double const* const* p, double* r, double** j) const override {
    r[0] = weight * p[0][0];
    if (j && j[0]) j[0][0] = weight;
    return true;
  }
  double weight;
};

struct Track {
  Matrix3 xyz = Matrix3::Zero();
  Eigen::Matrix<double, 3, 2> cross = Eigen::Matrix<double, 3, 2>::Zero();
  Eigen::Matrix2d shared = Eigen::Matrix2d::Zero();
  Vector3 first_ray = Vector3::Zero();
  size_t views = 0, right = 0;
  bool parallax = false;
};
}  // namespace

double RectifiedRightU(const Camera& camera, double right, double angle) {
  if (angle == 0.) return right;
  return camera.cx +
         camera.fx * CorrectRay((right - camera.cx) / camera.fx, angle);
}

ceres::CostFunction* RightYawPixelCost(const WindowGeometry& geometry,
                                       const Observation& observation) {
  return new RightYawPixel(geometry, observation);
}

void RightYawFit::Initialize(double prior, const Camera& camera,
                             const ObservationNoise& noise, double pixel_sigma,
                             const std::vector<StereoFrame>& frames,
                             const std::vector<Landmark>& points) {
  *this = {};
  if (prior <= 0. || camera.baseline <= 0. || frames.size() < 12) return;

  // Conditional excitation test at the latest geometry. Remove each XYZ
  // block and then a shared log-scale column. The prior must not create
  // evidence for a calibration change at rest or at just one depth.
  std::vector<Track> blocks(points.size());
  for (const auto& frame : frames) {
    for (const auto& o : frame.observations) {
      const auto& point = points.at(o.point);
      const Vector3 p = frame.pose.Transform(point.position);
      if (!(p.z() > .05) || o.weight < .4) continue;
      auto& track = blocks[o.point];
      const Vector3 ray = (point.position - frame.pose.Center()).normalized();
      if (!track.views++) track.first_ray = ray;
      track.parallax |= track.first_ray.cross(ray).squaredNorm() > .0004;
      const double weight = o.weight / pixel_sigma;
      Matrix3 j;
      double residual[3];
      RectifiedPixel(camera, p, o.pixel, weight, o.right, residual, &j);
      j = (j * frame.pose.rotation).eval();
      const auto left = (noise.Whitening(false) * j.topRows<2>()).eval();
      track.xyz.noalias() += left.transpose() * left;
      if (o.right < 0.) continue;
      ++track.right;
      const double sigma = noise.config().right.sigma_u;
      const double x = (o.right - camera.cx) / camera.fx;
      const Eigen::Vector2d shared =
          (weight * camera.fx / sigma) *
          Eigen::Vector2d(1. + x * x, camera.baseline / p.z());
      const Vector3 right = j.row(2).transpose() / sigma;
      track.xyz.noalias() += right * right.transpose();
      track.cross.noalias() += right * shared.transpose();
      track.shared.noalias() += shared * shared.transpose();
    }
  }

  Eigen::Matrix2d reduced = Eigen::Matrix2d::Zero();
  for (const auto& track : blocks) {
    if (track.views < 3 || track.right < 2 || !track.parallax) continue;
    const Eigen::LDLT<Matrix3> factor(track.xyz);
    if (factor.info() != Eigen::Success || !factor.isPositive()) continue;
    reduced +=
        track.shared - track.cross.transpose() * factor.solve(track.cross);
    ++tracks;
  }
  if (reduced(1, 1) <= 0.) return;
  information = std::max(
      0., reduced(0, 0) - reduced(0, 1) * reduced(0, 1) / reduced(1, 1));
  // A gate, not a posterior covariance. The actual solve also moves poses.
  if (tracks >= 40 && std::isfinite(information) &&
      information * prior * prior >= 1.)
    sigma = prior;
}

void RightYawFit::AddPrior(ceres::Problem& problem) {
  if (!Active()) return;
  problem.AddResidualBlock(new Prior(sigma), nullptr, &angle);
  problem.SetParameterLowerBound(&angle, 0, -3. * sigma);
  problem.SetParameterUpperBound(&angle, 0, 3. * sigma);
}

void RightYawFit::Write(const std::filesystem::path& path) const {
  std::ofstream log(path);
  log << "active,tracks,conditional_information,sigma_rad,angle_rad,at_bound\n"
      << std::setprecision(16) << Active() << ',' << tracks << ','
      << information << ',' << sigma << ',' << angle << ','
      << (Active() && std::abs(angle) >= 2.999 * sigma) << '\n';
  log.close();
  if (!log) throw std::runtime_error("Cannot write right yaw diagnostics");
}
}  // namespace keyframe::inertial
