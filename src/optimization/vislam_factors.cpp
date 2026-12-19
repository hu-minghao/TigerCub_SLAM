#include "vislam_factors.h"

#include "tiger_vslam/stereo_factor_factory.h"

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

// Use the factory's actual whitened raw/rectified camera model at each
// nonlinear iteration. The state and point are in metric gravity coordinates.
class Pixel final : public ceres::CostFunction {
 public:
  Pixel(const WindowGeometry& geometry, const Observation& obs, const RigState* rig)
      : projection_(geometry.factory->MakeCost(obs)),
        camera_from_body_(Inverse(geometry.body_from_camera)),
        scale_(geometry.scale) {
    set_num_residuals(projection_->num_residuals());
    *mutable_parameter_block_sizes() = {6, 3};
    if (rig) {
      *mutable_parameter_block_sizes() = {6, 3, 3, 3};
      nominal_ = rig->nominal;
    }
  }
  bool Evaluate(double const* const* p, double* residual,
                double** jac) const override {
    const Matrix3 body_from_world = Rotation(p[0]).transpose();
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
    const double identity[6]{};
    const double* params[] = {identity, pc.data()};
    double data[12];
    double* inner[] = {nullptr, data};
    if (!projection_->Evaluate(params, residual, jac ? inner : nullptr))
      return false;
    if (!jac) return true;
    const int n = num_residuals();
    const Eigen::Matrix<double, Eigen::Dynamic, 3, 0, 4, 3> d =
        Eigen::Map<const RowMatrix>(data, n, 3) * camera_rotation /
        scale_;
    if (jac[0]) {
      Eigen::Map<RowMatrix> j(jac[0], n, parameter_block_sizes()[0]);
      j.leftCols<3>() = d * Hat(b) * Right(Eigen::Map<const Vector3>(p[0]));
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
  std::unique_ptr<ceres::CostFunction> projection_;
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
    return r.allFinite();
  }

 private:
  const WindowPrior& prior_;
  size_t first_;
};
}  // namespace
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
ceres::CostFunction* PriorCost(const WindowPrior& prior) {
  return new PriorChunk(prior, 0, prior.root.rows());
}
std::vector<ceres::ResidualBlockId> AddPriorCosts(
    ceres::Problem& problem, const WindowPrior& prior,
    const std::vector<double*>& params, double* rig) {
  std::vector<ceres::ResidualBlockId> blocks;
  const int states = static_cast<int>(prior.ids.size());
  blocks.reserve(states);
  for (int first = 0; first < states + int(prior.rig.has_value()); ++first) {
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
    const int rows = first < states ? prior.Dimension(first) : 7;
    blocks.push_back(problem.AddResidualBlock(
        new PriorChunk(prior, first, rows), nullptr, subset));
  }
  return blocks;
}
}  // namespace keyframe::inertial
