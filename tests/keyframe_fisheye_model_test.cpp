#include <ceres/jet.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "tiger_vslam/fisheye/camera_model.h"
using keyframe::fisheye::KannalaBrandt4;
void Check(bool b, const char* message = "fisheye model regression") {
  if (!b) throw std::runtime_error(message);
}

void ProjectionPreservesDirectionAcrossScales() {
  const KannalaBrandt4 camera({400, 420, 320, 240, 0, 0, 0, 0, 640, 480});
  const double quarter_pi = std::acos(-1.0) / 4;
  struct Fixture {
    Eigen::Vector3d point;
    Eigen::Vector2d pixel;
    Eigen::Matrix<double, 2, 3> jacobian;
  };
  // For zero distortion, u = cx + fx*atan2(r,z)*x/r. The derivatives below
  // are evaluated by hand at unit transverse range (or on the positive axis).
  const Fixture fixtures[] = {
      {{1, 0, 1},
       {320 + 400 * quarter_pi, 240},
       (Eigen::Matrix<double, 2, 3>() << 200, 0, -200, 0, 420 * quarter_pi, 0)
           .finished()},
      {{1, 0, -1},
       {320 + 1200 * quarter_pi, 240},
       (Eigen::Matrix<double, 2, 3>() << -200, 0, -200, 0, 1260 * quarter_pi, 0)
           .finished()},
      {{0, 1, 1},
       {320, 240 + 420 * quarter_pi},
       (Eigen::Matrix<double, 2, 3>() << 400 * quarter_pi, 0, 0, 0, 210, -210)
           .finished()},
      {{0, 0, 2},
       {320, 240},
       (Eigen::Matrix<double, 2, 3>() << 200, 0, 0, 0, 210, 0).finished()}};
  using Jet = ceres::Jet<double, 3>;
  for (const auto& fixture : fixtures) {
    for (double scale : {1.0, 1e200, 1e-200}) {
      const Eigen::Vector3d point = scale * fixture.point;
      Eigen::Vector2d pixel;
      Check(camera.project(point, pixel), "Scaled KB4 public projection fails");
      Check((pixel - fixture.pixel).norm() < 1e-10,
            "Scaled KB4 public projection changes the pixel");
      Eigen::Vector3d ray;
      Check(camera.unproject(pixel, ray) &&
                (ray - fixture.point.normalized()).norm() < 1e-10,
            "Scaled KB4 projection does not recover the original direction");
      double projected[2];
      Check(camera.Project(point.data(), projected),
            "Scaled KB4 double template projection fails");
      Check((Eigen::Map<const Eigen::Vector2d>(projected) - fixture.pixel)
                    .norm() < 1e-10,
            "Scaled KB4 double template projection changes the pixel");
      Eigen::Matrix<double, 2, 3> jacobian;
      Check(camera.ProjectWithJacobian(point, pixel, jacobian),
            "Scaled KB4 public Jacobian fails");
      Check((pixel - fixture.pixel).norm() < 1e-10 &&
                (scale * jacobian - fixture.jacobian).cwiseAbs().maxCoeff() <
                    1e-8,
            "Scaled KB4 public Jacobian has incorrect inverse-scale units");
      Jet input[3], output[2];
      for (int axis = 0; axis < 3; ++axis) input[axis] = Jet(point[axis], axis);
      Check(camera.Project(input, output), "Scaled KB4 Jet projection fails");
      for (int row = 0; row < 2; ++row) {
        Check(std::isfinite(output[row].a) && output[row].v.allFinite(),
              "Scaled KB4 Jet projection is nonfinite");
        Check(
            std::abs(output[row].a - fixture.pixel[row]) < 1e-10 &&
                (scale * output[row].v.transpose() - fixture.jacobian.row(row))
                        .cwiseAbs()
                        .maxCoeff() < 1e-8,
            "Scaled KB4 Jet projection loses its pixel or derivatives");
      }
    }
  }
}

void DistortedJacobianMatchesJet() {
  using Jet = ceres::Jet<double, 3>;
  const KannalaBrandt4 camera(
      {197., 199., 252., 258., .005, -.0017, .0006, -.00002, 512, 512});
  // Exercise the optical axis, a change in dominant component, and rays
  // beyond 90 degrees. Test the native pixel and the scaled derivative.
  for (double depth : {1., .25, 0., -.15}) {
    for (double x : {0., 1e-10, .19, .25, 1.}) {
      for (double scale : {1., 1e-120, 1e120}) {
        const Eigen::Vector3d p = scale * Eigen::Vector3d(x, -.7 * x, depth);
        Eigen::Vector2d reference, uv;
        Eigen::Matrix<double, 2, 3> jacobian;
        Jet in[3] = {Jet(p.x(), 0), Jet(p.y(), 1), Jet(p.z(), 2)}, out[2];
        const bool valid = camera.project(p, reference);
        Check(camera.ProjectWithJacobian(p, uv, jacobian) == valid &&
                  camera.Project(in, out) == valid,
              "KB4 Jacobian changed the valid projection domain");
        if (!valid) continue;
        Check(uv == reference, "KB4 linearization changed the residual pixel");
        for (int i = 0; i < 2; ++i)
          Check((scale * jacobian.row(i).transpose()).isApprox(
                    scale * out[i].v, 2e-12),
                "KB4 analytic derivative differs from Jet");
      }
    }
  }
}

int main() {
  ProjectionPreservesDirectionAcrossScales();
  DistortedJacobianMatchesJet();
  KannalaBrandt4::Params p{400, 420, 320, 240, .02, -.001, .0001, 0, 640, 480};
  KannalaBrandt4 c(p);
  for (const Eigen::Vector3d point :
       {Eigen::Vector3d(.8, -.3, 2), Eigen::Vector3d(1, .2, -.3)}) {
    Eigen::Vector2d uv;
    Eigen::Vector3d ray;
    Check(c.project(point, uv) && c.unproject(uv, ray));
    Check((ray - point.normalized()).norm() < 1e-10);
    Eigen::Matrix<double, 2, 3> jacobian;
    Check(c.ProjectWithJacobian(point, uv, jacobian));
    for (int axis = 0; axis < 3; ++axis) {
      Eigen::Vector3d plus = point, minus = point;
      plus[axis] += 1e-6;
      minus[axis] -= 1e-6;
      Eigen::Vector2d upper, lower;
      Check(c.project(plus, upper) && c.project(minus, lower));
      Check(((upper - lower) / 2e-6 - jacobian.col(axis)).norm() < 1e-4);
    }
  }
  using J = ceres::Jet<double, 3>;
  J x[3] = {J(0, 0), J(0, 1), J(2, 2)}, uv[2];
  Check(c.Project(x, uv));
  for (int i = 0; i < 3; ++i) {
    Eigen::Vector3d a(0, 0, 2), b = a;
    a[i] += 1e-6;
    b[i] -= 1e-6;
    Eigen::Vector2d pa, pb;
    Check(c.project(a, pa) && c.project(b, pb));
    for (int j = 0; j < 2; ++j)
      Check(std::isfinite(uv[j].v[i]) &&
            std::abs(uv[j].v[i] - (pa[j] - pb[j]) / 2e-6) < 1e-5);
  }
  Eigen::Vector2d uv2;
  Eigen::Vector3d ray;
  Check(!c.project(Eigen::Vector3d::Zero(), uv2));
  Check(!c.project(Eigen::Vector3d(0, 0, -1), uv2));
  Check(!c.project(
      Eigen::Vector3d(std::numeric_limits<double>::infinity(), 0, 1), uv2));
  p.k1 = -1;
  p.k2 = p.k3 = p.k4 = 0;
  KannalaBrandt4 bounded(p);
  Check(!bounded.project(Eigen::Vector3d(1, 0, 0), uv2));
  Check(!bounded.unproject(Eigen::Vector2d(10000, 240), ray));
  p.k1 = -2.0 / 3.0;
  p.k2 = 0.2;
  KannalaBrandt4 tangent(p);
  Check(std::abs(tangent.theta_max() - 1.0) < 1e-7);
  for (const auto* model : {&c, &bounded, &tangent}) {
    for (double fraction : {1e-7, .2, .6, .9, .99, .999}) {
      const double theta = fraction * model->theta_max();
      const Eigen::Vector3d expected(.6 * std::sin(theta), .8 * std::sin(theta),
                                     std::cos(theta));
      Check(model->project(expected, uv2) && model->unproject(uv2, ray) &&
                (expected - ray).norm() < 1e-9,
            "Off-axis KB4 inversion left the monotonic branch");
    }
  }
  Check(
      !tangent.project(Eigen::Vector3d(std::sin(1.1), 0, std::cos(1.1)), uv2));
  p.fx = std::numeric_limits<double>::infinity();
  bool threw = false;
  try {
    KannalaBrandt4 invalid(p);
  } catch (const std::exception&) {
    threw = true;
  }
  Check(threw);
}
