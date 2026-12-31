#include "vislam_factors.h"

#include <ceres/covariance.h>
#include <Eigen/Cholesky>

#include <array>
#include <cstdint>
#include <cmath>
#include <stdexcept>

#include "tiger_vslam/model_projection_internal.h"
#include "tiger_vslam/rectified_projection_internal.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/stereo_model_context.h"

namespace keyframe::inertial {
uint64_t MeasurementKey(const Observation& obs) {
  // A landmark can be re-associated by map fusion. The original group
  // identifies a pixel measurement independently of the current point id.
  return obs.binding ? obs.binding->group : static_cast<uint64_t>(obs.point);
}
namespace {
using RowMatrix =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
Matrix3 Hat(const Vector3& a) {
  Matrix3 h;
  h << 0, -a.z(), a.y(), a.z(), 0, -a.x(), -a.y(), a.x(), 0;
  return h;
}
Matrix3 Right(const Vector3& a) {
  const double t = a.norm();
  const Matrix3 h = Hat(a);
  if (t < 1e-5) return Matrix3::Identity() - .5 * h + h * h / 6;
  return Matrix3::Identity() - ((1 - std::cos(t)) / (t * t)) * h +
         ((t - std::sin(t)) / (t * t * t)) * h * h;
}
Matrix3 Rotation(const double* x) {
  const Eigen::Map<const Vector3> a(x);
  const double t = a.norm();
  if (t < 1e-12) return Matrix3::Identity();
  return Eigen::AngleAxisd(t, a / t).toRotationMatrix();
}

// The Schur ordering interleaves observations of several poses. Keep a
// small per-thread cache since Ceres can evaluate the same pose concurrently.
struct PixelRotation {
  std::array<double, 3> angle{};
  Matrix3 body_from_world = Matrix3::Identity();
  Matrix3 right = Matrix3::Identity();
};
const PixelRotation& PixelRotationFor(const double* pose) {
  // A prime number of slots avoids aliasing the common parameter strides.
  // Addresses only choose a slot. Ceres reuses buffers, so always check values.
  // Retain the complete 56-72 pose VI history on the projection thread.
  thread_local std::array<PixelRotation, 127> cache;
  auto& entry = cache[(reinterpret_cast<std::uintptr_t>(pose) / sizeof(double)) %
                      cache.size()];
  const std::array<double, 3> angle{pose[0], pose[1], pose[2]};
  if (angle != entry.angle) {
    entry.angle = angle;
    entry.body_from_world = Rotation(pose).transpose();
    entry.right = Right(Eigen::Map<const Vector3>(pose));
  }
  return entry;
}

// Use the factory's actual whitened raw/rectified camera model at each
// nonlinear iteration. The state and point are in metric gravity coordinates.
class Pixel final : public ceres::CostFunction {
 public:
  // A single physical sensor reuses the 2-D raw projection and the same
  // analytic body-pose Jacobian as a primary monocular observation.
  Pixel(const std::shared_ptr<const StereoModelContext>& camera, cv::Point2f pixel,
        double sigma, bool rotate = false)
      : model_(camera), pixel_(pixel), weight_(1. / sigma), scale_(1.) {
    if (!camera || !camera->monocular() || !std::isfinite(sigma) || sigma <= 0.)
      throw std::invalid_argument("Invalid auxiliary pixel model");
    const auto& ext = camera->bodyFromLeft();
    camera_from_body_ = Inverse({ext.topLeftCorner<3, 3>(), ext.topRightCorner<3, 1>()});
    set_num_residuals(2);
    *mutable_parameter_block_sizes() = {6, 3};
    if (rotate) mutable_parameter_block_sizes()->push_back(3);
  }
  Pixel(const WindowGeometry& geometry, const Observation& obs, const RigState* rig,
        bool rotate = false)
      : camera_from_body_(Inverse(geometry.body_from_camera)),
        scale_(geometry.scale) {
    const auto& factory = *geometry.factory;
    // The VI transform already gives a camera-frame point. Avoid a second
    // pose block and its identity rotation. Keep the complete factory cost
    // for correlated or non-unit measurement noise.
    const bool raw = factory.kind() == StereoFactorKind::kModelPixel;
    if (rotate) {
      if (rig || !raw || !factory.geometry() || obs.right < 0. ||
          !factory.ValidMeasurement(obs))
        throw std::invalid_argument("Expected raw stereo pixels for camera rotation");
      model_ = factory.geometry()->workingModel();
      noise_ = factory.noise();
      pixel_ = obs.pixel;
      weight_ = obs.weight;
      right_ = obs.right;
      right_y_ = obs.right_y;
      set_num_residuals(4);
      *mutable_parameter_block_sizes() = {6, 3, 3};
      return;
    }
    if (factory.geometry() && factory.noise()->Whitening(false).isIdentity(0.) &&
        (obs.right < 0 || (raw ? factory.noise()->Whitening(true).isIdentity(0.)
                              : factory.noise()->config().right.sigma_u == 1.))) {
      if (!factory.ValidMeasurement(obs))
        throw std::invalid_argument("Invalid VI observation");
      if (raw)
        model_ = factory.geometry()->workingModel();
      else
        camera_ = factory.geometry()->camera();
      pixel_ = obs.pixel;
      weight_ = obs.weight;
      right_ = obs.right;
      right_y_ = obs.right_y;
      set_num_residuals(obs.right < 0 ? 2 : (raw ? 4 : 3));
    } else {
      projection_ = factory.MakeCost(obs);
      set_num_residuals(projection_->num_residuals());
    }
    *mutable_parameter_block_sizes() = {6, 3};
    if (rig) {
      *mutable_parameter_block_sizes() = {6, 3, 3, 3};
      nominal_ = rig->nominal;
    }
  }
  bool Evaluate(double const* const* p, double* residual,
                double** jac) const override {
    const auto& rotation = PixelRotationFor(p[0]);
    const auto& body_from_world = rotation.body_from_world;
    const Vector3 b = body_from_world * (Eigen::Map<const Vector3>(p[1]) -
                                         Eigen::Map<const Vector3>(p[0] + 3));
    Matrix3 camera_rotation = camera_from_body_.rotation;
    Vector3 pc;
    Vector3 arm;
    Matrix3 correction;
    if (nominal_) {
      correction = Rotation(p[2]);
      camera_rotation = nominal_->rotation.transpose() * correction.transpose();
      arm = b - nominal_->translation - Eigen::Map<const Vector3>(p[3]);
      pc = camera_rotation * arm / scale_;
    } else {
      pc = camera_from_body_.Transform(b) / scale_;
    }
    double data[12];
    if (parameter_block_sizes().size() == 3) {
      if (!ProjectRotated(pc, p[2], residual, jac ? data : nullptr,
                          jac ? jac[2] : nullptr))
        return false;
    } else if (model_) {
      if (right_ < 0) {
        if (!Project<2, true>(pc, residual, jac ? data : nullptr)) return false;
      } else if (!Project<4, true>(pc, residual, jac ? data : nullptr)) {
        return false;
      }
    } else if (!projection_) {
      if (right_ < 0) {
        if (!Project<2>(pc, residual, jac ? data : nullptr)) return false;
      } else if (!Project<3>(pc, residual, jac ? data : nullptr)) {
        return false;
      }
    } else {
      const double identity[6]{};
      const double* params[] = {identity, pc.data()};
      double* inner[] = {nullptr, data};
      if (!projection_->Evaluate(params, residual, jac ? inner : nullptr))
        return false;
    }
    if (!jac) return true;
    const int n = num_residuals();
    if (n == 2 && !nominal_) {
      // A left pixel with a fixed rig is the common case for both VI
      // windows. Point and body translation have opposite Jacobians.
      using PointRows = Eigen::Matrix<double, 2, 3, Eigen::RowMajor>;
      using PoseRows = Eigen::Matrix<double, 2, 6, Eigen::RowMajor>;
      const Eigen::Matrix<double, 2, 3> d =
          Eigen::Map<const PointRows>(data) * camera_rotation / scale_;
      const Eigen::Matrix<double, 2, 3> world = d * body_from_world;
      if (jac[0]) {
        Eigen::Map<PoseRows> pose(jac[0]);
        pose.leftCols<3>() = d * Hat(b) * rotation.right;
        pose.rightCols<3>() = -world;
      }
      if (jac[1]) {
        Eigen::Map<PointRows> point(jac[1]);
        point = world;
      }
      return true;
    }
    const Eigen::Matrix<double, Eigen::Dynamic, 3, 0, 4, 3> d =
        Eigen::Map<const RowMatrix>(data, n, 3) * camera_rotation /
        scale_;
    if (jac[0]) {
      Eigen::Map<RowMatrix> j(jac[0], n, parameter_block_sizes()[0]);
      j.leftCols<3>() = d * Hat(b) * rotation.right;
      j.middleCols<3>(3) = -d * body_from_world;
    }
    if (jac[1]) Eigen::Map<RowMatrix>(jac[1], n, 3) = d * body_from_world;
    if (nominal_) {
      if (jac[2])
        Eigen::Map<RowMatrix>(jac[2], n, 3) =
            d * Hat(arm) * correction * Right(Eigen::Map<const Vector3>(p[2]));
      if (jac[3]) Eigen::Map<RowMatrix>(jac[3], n, 3) = -d;
    }
    return true;
  }

 private:
  // R_BCi = R_BCi_nominal * Exp(angle), with the optical centre fixed
  // in B. Rotate the complete nominal camera point, including its translation.
  bool ProjectRotated(const Vector3& pc, const double* angle, double* residual,
                      double* data, double* angle_jac) const {
    using J = Eigen::Matrix<double, 2, 3, Eigen::RowMajor>;
    const auto& rig = model_->rig();
    const bool stereo = right_ >= 0.;
    Eigen::Matrix<double, 2, 3> projection;
    Eigen::Vector2d pixel;
    Vector3 nominal = pc;
    Eigen::Matrix2d weight = weight_ * Eigen::Matrix2d::Identity();
    if (stereo) {
      if (!(data ? rig.left().ProjectWithJacobian(pc, pixel, projection)
                 : rig.left().project(pc, pixel)))
        return false;
      weight = weight_ * noise_->Whitening(false);
      Eigen::Map<Eigen::Vector2d> left(residual);
      left = weight * (pixel - Eigen::Vector2d(pixel_.x, pixel_.y));
      if (data) Eigen::Map<J>(data, 2, 3) = weight * projection;
      if (angle_jac) Eigen::Map<J>(angle_jac, 2, 3).setZero();
      nominal = rig.rotation() * pc + rig.translation();
      weight = weight_ * noise_->Whitening(true);
    }
    const auto& camera = stereo ? rig.right() : rig.left();
    const Matrix3 corrected = Rotation(angle).transpose();
    const Vector3 q = corrected * nominal;
    if (!(data ? camera.ProjectWithJacobian(q, pixel, projection)
               : camera.project(q, pixel)))
      return false;
    const int offset = stereo ? 2 : 0;
    const Eigen::Vector2d measured = stereo ? Eigen::Vector2d(right_, right_y_)
                                           : Eigen::Vector2d(pixel_.x, pixel_.y);
    Eigen::Map<Eigen::Vector2d> r(residual + offset);
    r = weight * (pixel - measured);
    if (!Eigen::Map<Eigen::VectorXd>(residual, num_residuals()).allFinite())
      return false;
    if (!data) return true;
    const J d = weight * projection;
    Eigen::Map<J> dx(data + 3 * offset);
    dx = d * corrected;
    if (stereo) dx = (dx * rig.rotation()).eval();
    if (angle_jac) {
      Eigen::Map<J> da(angle_jac + 3 * offset);
      da = d * Hat(q) * Right(Eigen::Map<const Vector3>(angle));
      if (!da.allFinite()) return false;
    }
    return Eigen::Map<RowMatrix>(data, num_residuals(), 3).allFinite();
  }

  template <int N, bool Raw = false>
  bool Project(const Vector3& point, double* residual, double* data) const {
    Eigen::Matrix<double, N, 3> j;
    if constexpr (Raw) {
      if (!ModelPixel(model_->rig(), point, pixel_, weight_, right_, right_y_,
                      residual, data ? &j : nullptr))
        return false;
    } else {
      RectifiedPixel(camera_, point, pixel_, weight_, right_, residual,
                     data ? &j : nullptr);
    }
    if (!Eigen::Map<Eigen::Matrix<double, N, 1>>(residual).allFinite())
      return false;
    if (data) {
      if (!j.allFinite()) return false;
      Eigen::Map<RowMatrix>(data, N, 3) = j;
    }
    return true;
  }

  std::unique_ptr<ceres::CostFunction> projection_;
  std::shared_ptr<const StereoModelContext> model_;
  std::shared_ptr<const ObservationNoise> noise_;
  Camera camera_;
  cv::Point2f pixel_;
  double weight_ = 1., right_ = -1., right_y_ = -1.;
  CameraPose camera_from_body_;
  std::optional<CameraPose> nominal_;
  double scale_;
};

// A full matrix for the diagnostic factor, or one upper-triangular row
// block for the solver. Both use the same SO(3) tangent at each origin.
class PriorChunk final : public ceres::CostFunction {
 public:
  PriorChunk(const WindowPrior& prior, size_t first, int rows)
      : prior_(prior), first_(first) {
    set_num_residuals(rows);
    for (size_t i = first; i < prior.ids.size(); ++i) {
      mutable_parameter_block_sizes()->push_back(6);
      if (i >= prior.pose_only) mutable_parameter_block_sizes()->push_back(9);
    }
    if (prior.rig)
      for (int n : {3, 3, 1}) mutable_parameter_block_sizes()->push_back(n);
    if (prior.gnss)
      for (int n : {3, 1, 3}) mutable_parameter_block_sizes()->push_back(n);
    for (size_t i = 0; i < prior.clocks.size(); ++i)
      mutable_parameter_block_sizes()->push_back(5);
  }
  bool Evaluate(double const* const* p, double* residual,
                double** jac) const override {
    const int row = prior_.Column(first_);
    const int rows = num_residuals();
    Eigen::Map<Eigen::VectorXd> r(residual, rows);
    r = prior_.offset.segment(row, rows);
    size_t k = 0;
    for (size_t i = first_; i < prior_.ids.size(); ++i) {
      const int cols = prior_.Dimension(i);
      const auto& origin = prior_.reference[i];
      Eigen::Matrix<double, 15, 1> local;
      const Eigen::AngleAxisd a(origin.Rotation().transpose() * Rotation(p[k]));
      local.head<3>() = a.angle() * a.axis();
      local.segment<3>(3) =
          Eigen::Map<const Vector3>(p[k] + 3) - origin.Position();
      if (cols == 15)
        local.tail<9>() =
            Eigen::Map<const Eigen::Matrix<double, 9, 1>>(p[k + 1]) -
            Eigen::Map<const Eigen::Matrix<double, 9, 1>>(origin.pose.data() +
                                                          6);
      const auto block = prior_.root.block(row, prior_.Column(i), rows, cols);
      r.noalias() += block * local.head(cols);
      if (jac && jac[k]) {
        Eigen::Map<RowMatrix> j(jac[k], rows, 6);
        j = block.leftCols<6>();
        j.leftCols<3>() = block.leftCols<3>() * RightInverse(local.head<3>()) *
                          Right(Eigen::Map<const Vector3>(p[k]));
      }
      ++k;
      if (cols == 15) {
        if (jac && jac[k])
          Eigen::Map<RowMatrix>(jac[k], rows, 9) = block.rightCols<9>();
        ++k;
      }
    }
    if (prior_.rig) {
      int col = 0;
      for (int n : {3, 3, 1}) {
        const auto block = prior_.root.block(
            row, prior_.Column(prior_.ids.size()) + col, rows, n);
        r.noalias() += block * (Eigen::Map<const Eigen::VectorXd>(p[k], n) -
                                prior_.rig->segment(col, n));
        if (jac && jac[k]) Eigen::Map<RowMatrix>(jac[k], rows, n) = block;
        col += n;
        ++k;
      }
    }
    if (prior_.gnss) {
      int col = 0;
      for (int n : {3, 1, 3}) {
        const int begin =
            prior_.Column(prior_.ids.size()) + (prior_.rig ? 7 : 0);
        const auto block = prior_.root.block(row, begin + col, rows, n);
        r.noalias() += block * (Eigen::Map<const Eigen::VectorXd>(p[k], n) -
                                prior_.gnss->segment(col, n));
        if (jac && jac[k]) Eigen::Map<RowMatrix>(jac[k], rows, n) = block;
        col += n;
        ++k;
      }
    }
    int clock_col = prior_.root.cols() - 5 * int(prior_.clocks.size());
    for (const auto& clock : prior_.clocks) {
      const auto block = prior_.root.block(row, clock_col, rows, 5);
      r.noalias() +=
          block * (Eigen::Map<const ReceiverClock>(p[k]) - clock.second);
      if (jac && jac[k]) Eigen::Map<RowMatrix>(jac[k], rows, 5) = block;
      clock_col += 5;
      ++k;
    }
    return r.allFinite();
  }

 private:
  const WindowPrior& prior_;
  size_t first_;
};
}  // namespace
Eigen::Matrix<double, 6, 12> RelativeJacobian(const State& i, const State& j) {
  // The optimizer adds [angle-axis, p_W]. Convert each block to a body
  // right increment, then apply [-Ad(T_ji), I] in [translation, rotation].
  const Matrix3 rjw = j.Rotation().transpose();
  const Matrix3 ji = rjw * i.Rotation() * Right(Eigen::Map<const Vector3>(i.pose.data()));
  Eigen::Matrix<double, 6, 12> d = Eigen::Matrix<double, 6, 12>::Zero();
  d.block<3, 3>(0, 0) = Hat(rjw * (j.Position() - i.Position())) * ji;
  d.block<3, 3>(0, 3) = -rjw;
  d.block<3, 3>(0, 9) = rjw;
  d.block<3, 3>(3, 0) = -ji;
  d.block<3, 3>(3, 6) = Right(Eigen::Map<const Vector3>(j.pose.data()));
  return d;
}

std::optional<RelativeCovariance> RelativeMarginal(
    ceres::Problem& problem, State& i, State& j) {
  auto* a = i.pose.data();
  auto* b = j.pose.data();
  if (a == b || problem.IsParameterBlockConstant(a) ||
      problem.IsParameterBlockConstant(b))
    return std::nullopt;
  // Request only the two poses, but factor the complete whitened problem.
  // Sparse QR fails on rank deficiency. Do not regularize it into certainty.
  ceres::Covariance::Options options;
  options.algorithm_type = ceres::SPARSE_QR;
  options.num_threads = 1;
  ceres::Covariance covariance(options);
  const std::vector<const double*> poses{a, b};
  Eigen::Matrix<double, 12, 12, Eigen::RowMajor> joint;
  if (!covariance.Compute(poses, &problem) ||
      !covariance.GetCovarianceMatrix(poses, joint.data()) || !joint.allFinite())
    return std::nullopt;
  const auto d = RelativeJacobian(i, j);
  const RelativeCovariance p = d * joint * d.transpose();
  const RelativeCovariance symmetric = .5 * (p + p.transpose());
  if (!symmetric.allFinite() || symmetric.llt().info() != Eigen::Success)
    return std::nullopt;
  return symmetric;
}

CameraPose RigState::Pose() const {
  return {Rotation(x.data()) * nominal.rotation,
          nominal.translation + x.segment<3>(3)};
}

Matrix3 RightInverse(const Vector3& a) {
  const double t = a.norm();
  const Matrix3 h = Hat(a);
  const double c =
      t < 1e-5 ? 1. / 12 : (1 - .5 * t / std::tan(.5 * t)) / (t * t);
  return Matrix3::Identity() + .5 * h + c * h * h;
}
ceres::CostFunction* PixelCost(const WindowGeometry& geometry,
                               const Observation& obs, const RigState* rig) {
  return new Pixel(geometry, obs, rig);
}
ceres::CostFunction* AuxiliaryPixelCost(
    const std::shared_ptr<const StereoModelContext>& camera,
    cv::Point2f pixel, double sigma) {
  return new Pixel(camera, pixel, sigma);
}
ceres::CostFunction* RotatingStereoCost(const WindowGeometry& geometry,
                                        const Observation& obs) {
  return new Pixel(geometry, obs, nullptr, true);
}
ceres::CostFunction* RotatingAuxiliaryCost(
    const std::shared_ptr<const StereoModelContext>& camera,
    cv::Point2f pixel, double sigma) {
  return new Pixel(camera, pixel, sigma, true);
}
ceres::CostFunction* PriorCost(const WindowPrior& prior) {
  return new PriorChunk(prior, 0, prior.root.rows());
}
std::vector<ceres::ResidualBlockId> AddPriorCosts(
    ceres::Problem& problem, const WindowPrior& prior,
    const std::vector<double*>& params, double* rig, GnssState* gnss) {
  std::vector<ceres::ResidualBlockId> blocks;
  const int states = static_cast<int>(prior.ids.size());
  blocks.reserve(states);
  const int shared = prior.SharedColumns();
  for (int first = 0; first < states + int(shared != 0); ++first) {
    std::vector<double*> subset;
    for (int i = first; i < states; ++i) {
      subset.push_back(params[i]);
      if (i >= static_cast<int>(prior.pose_only))
        subset.push_back(params[i] + 6);
    }
    if (prior.rig) {
      if (!rig) throw std::logic_error("Missing shared calibration in VI prior");
      subset.insert(subset.end(), {rig, rig + 3, rig + 6});
    }
    if (prior.gnss) {
      if (!gnss) throw std::logic_error("Missing GNSS alignment in VI prior");
      auto* x = gnss->x.data();
      subset.insert(subset.end(), {x, x + 3, x + 4});
      for (const auto& clock : prior.clocks)
        subset.push_back(gnss->clocks.at(clock.first).x.data());
    }
    const int rows = first < states ? prior.Dimension(first) : shared;
    blocks.push_back(problem.AddResidualBlock(
        new PriorChunk(prior, first, rows), nullptr, subset));
  }
  return blocks;
}
}  // namespace keyframe::inertial
