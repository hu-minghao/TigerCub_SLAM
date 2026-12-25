#pragma once
#include_next <ceres/ceres.h>

#include <stdexcept>
// Ceres 2.2 no longer exports LocalParameterization. Keep the upstream
// Plus and ComputeJacobian implementations intact on the Ceres path.
// These VINS problems only call Plus and PlusJacobian.
#if CERES_VERSION_MAJOR > 2 || \
    (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 2)
namespace ceres {
class LocalParameterization : public Manifold {
 public:
  virtual bool ComputeJacobian(const double*, double*) const = 0;
  virtual int GlobalSize() const = 0;
  virtual int LocalSize() const = 0;
  int AmbientSize() const override { return GlobalSize(); }
  int TangentSize() const override { return LocalSize(); }
  bool PlusJacobian(const double* x, double* j) const override {
    return ComputeJacobian(x, j);
  }
  bool Minus(const double*, const double*, double*) const override {
    throw std::logic_error("unexpected Minus");
  }
  bool MinusJacobian(const double*, double*) const override {
    throw std::logic_error("unexpected MinusJacobian");
  }
};
class QuaternionParameterization final : public LocalParameterization {
 public:
  int GlobalSize() const override { return 4; }
  int LocalSize() const override { return 3; }
  bool Plus(const double* x, const double* d, double* r) const override {
    return m_.Plus(x, d, r);
  }
  bool ComputeJacobian(const double* x, double* j) const override {
    return m_.PlusJacobian(x, j);
  }

 private:
  QuaternionManifold m_;
};
}  // namespace ceres
#endif
