#pragma once

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/core.hpp>

namespace keyframe {
// A single host patch limits accumulated drift from chained LK. Warp a
// small fronto-parallel surface in the host, then solve for translation,
// gain and offset. A poor photometric fit never creates a new observation.
class PhotometricPatch {
  using Vec2 = Eigen::Vector2d;
  using Mat2 = Eigen::Matrix2d;
  using Pixel = cv::Point2f;

 public:
  bool Read(const cv::Mat& a, Pixel x) {
    if (!(x.x >= kRadius + 1 && x.y >= kRadius + 1 &&
          x.x < a.cols - kRadius - 1 && x.y < a.rows - kRadius - 1))
      return false;
    double s = 0, ss = 0, w = 0;
    size_t k = 0;
    for (int i = -kRadius; i <= kRadius; i++)
      for (int j = -kRadius; j <= kRadius; j++) {
        auto& p = values_[k++];
        p.delta = Vec2(j, i);
        p.value = Interpolate(a, Vec2(x.x + j, x.y + i));
        p.weight = std::exp(-.9 * p.delta.squaredNorm() / (kRadius * kRadius));
        s += p.weight * p.value;
        ss += p.weight * p.value * p.value;
        w += p.weight;
      }
    if (ss - s * s / w < 25. * w) return false;
    for (auto& p : values_) p.value -= s / w;
    return true;
  }

  bool Align(const cv::Mat& image, const Mat2& warp, Pixel& x,
             double min_cc = .9) const {
    if (!std::isfinite(x.x) || !std::isfinite(x.y) || !warp.allFinite() ||
        warp.determinant() < .25 || warp.determinant() > 4.)
      return false;
    double gain = 1., offset = 0., cc = 0.;
    const Vec2 initial(x.x, x.y);
    Vec2 pos = initial;
    for (int it = 0; it <= 6; it++) {
      Eigen::Matrix4d h = Eigen::Matrix4d::Zero();
      Eigen::Vector4d g = Eigen::Vector4d::Zero();
      double sy = 0, sxx = 0, syy = 0, sxy = 0, ws = 0;
      for (const auto& p : values_) {
        const Vec2 q = warp * p.delta + pos;
        if (q.x() < 2 || q.x() >= image.cols - 3 || q.y() < 2 ||
            q.y() >= image.rows - 3)
          return false;
        const double value = Interpolate(image, q);
        const double d = value - gain * p.value - offset;
        sy += p.weight * value;
        sxx += p.weight * p.value * p.value;
        syy += p.weight * value * value;
        sxy += p.weight * value * p.value;
        ws += p.weight;
        const double w =
            it ? p.weight * 12. / std::max(12., std::abs(d)) : p.weight;
        Eigen::Vector4d j;
        for (int k = 0; k < 2; ++k) {
          const Vec2 axis = Vec2::Unit(k);
          j[k] = .5 *
                 (Interpolate(image, q + axis) - Interpolate(image, q - axis));
        }
        j[2] = -p.value;
        j[3] = -1.;
        g.noalias() += w * d * j;
        h.selfadjointView<Eigen::Lower>().rankUpdate(j, w);
      }
      const double yy = syy - sy * sy / ws;
      if (yy < 2. * ws) return false;
      cc = sxy / std::sqrt(sxx * yy);
      if (it == 6) break;
      if (!it) {
        offset = sy / ws;
        continue;
      }
      h(0, 0) += 4.;
      h(1, 1) += 4.;
      h(2, 2) += 200.;
      g[2] += 200. * (gain - 1.);
      const Eigen::Vector4d delta = h.ldlt().solve(-g);
      if (!delta.allFinite()) return false;
      pos += delta.head<2>();
      if ((pos - initial).squaredNorm() > 9.) return false;
      gain += delta[2];
      offset += delta[3];
      if (it >= 2 && delta.head<2>().norm() < .002) break;
    }
    if (cc < min_cc || gain < .25 || gain > 3.) return false;
    x = Pixel(pos.x(), pos.y());
    return true;
  }

 private:
  static double Interpolate(const cv::Mat& a, const Vec2& p) {
    const int i = static_cast<int>(p.x()), j = static_cast<int>(p.y());
    const auto* row = a.ptr<uchar>(j) + i;
    const double s = p.x() - i, t = p.y() - j;
    const double u = row[0] + (row[1] - row[0]) * s;
    row += a.step;
    return u + t * (row[0] + (row[1] - row[0]) * s - u);
  }
  static constexpr int kRadius = 5;
  struct Sample {
    Vec2 delta;
    double value, weight;
  };
  std::array<Sample, (2 * kRadius + 1) * (2 * kRadius + 1)> values_;
};

}  // namespace keyframe
