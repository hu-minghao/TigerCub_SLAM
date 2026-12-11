#include "tiger_vslam/sim3.h"

#include <algorithm>
#include <cstdint>
#include <random>

namespace keyframe {

Sim3 Sim3::inverse() const {
  Sim3 out;
  out.scale = 1.0 / scale;
  out.rotation = rotation.transpose();
  out.translation = -(out.scale * (out.rotation * translation));
  return out;
}

Sim3 Sim3::Compose(const Sim3& a, const Sim3& b) {
  Sim3 out;
  out.scale = a.scale * b.scale;
  out.rotation = a.rotation * b.rotation;
  out.translation = a.scale * (a.rotation * b.translation) + a.translation;
  return out;
}

std::optional<Sim3> UmeyamaSim3(const std::vector<Eigen::Vector3d>& src,
                                const std::vector<Eigen::Vector3d>& dst) {
  const size_t n = std::min(src.size(), dst.size());
  if (n < 3) return std::nullopt;
  Eigen::Vector3d mean_src = Eigen::Vector3d::Zero();
  Eigen::Vector3d mean_dst = Eigen::Vector3d::Zero();
  for (size_t i = 0; i < n; ++i) {
    if (!src[i].allFinite() || !dst[i].allFinite()) return std::nullopt;
    mean_src += src[i];
    mean_dst += dst[i];
  }
  mean_src /= static_cast<double>(n);
  mean_dst /= static_cast<double>(n);
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
  double variance = 0;
  for (size_t i = 0; i < n; ++i) {
    const Eigen::Vector3d a = src[i] - mean_src;
    const Eigen::Vector3d b = dst[i] - mean_dst;
    covariance += b * a.transpose();
    variance += a.squaredNorm();
  }
  covariance /= static_cast<double>(n);
  variance /= static_cast<double>(n);
  if (!(variance > 1e-12)) return std::nullopt;
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(
      covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d correction = Eigen::Matrix3d::Identity();
  if (svd.matrixU().determinant() * svd.matrixV().determinant() < 0)
    correction(2, 2) = -1;
  const Eigen::Matrix3d rotation =
      svd.matrixU() * correction * svd.matrixV().transpose();
  double trace = 0;
  const Eigen::Vector3d singular = svd.singularValues();
  for (int i = 0; i < 3; ++i) trace += singular[i] * correction(i, i);
  const double scale = trace / variance;
  if (!(scale > 0) || !std::isfinite(scale)) return std::nullopt;
  Sim3 result;
  result.scale = scale;
  result.rotation = rotation;
  result.translation = mean_dst - scale * (rotation * mean_src);
  if (!result.translation.allFinite()) return std::nullopt;
  return result;
}

std::optional<Sim3> RansacSim3(const std::vector<Eigen::Vector3d>& src,
                               const std::vector<Eigen::Vector3d>& dst,
                               double inlier_threshold, int iterations,
                               std::vector<unsigned char>* inliers,
                               const std::function<bool(const Sim3&, size_t)>&
                                   verify) {
  const size_t n = std::min(src.size(), dst.size());
  if (n < 3) return std::nullopt;
  std::mt19937 rng(12345);
  std::uniform_int_distribution<size_t> pick(0, n - 1);
  std::optional<Sim3> best;
  std::vector<unsigned char> best_mask(n, 0);
  size_t best_count = 0;
  const auto score = [&](const Sim3& model, std::vector<unsigned char>& mask) {
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
      mask[i] = (model * src[i] - dst[i]).norm() <= inlier_threshold &&
                (!verify || verify(model, i));
      count += mask[i];
    }
    return count;
  };
  for (int iter = 0; iter < std::max(iterations, 1); ++iter) {
    size_t a = pick(rng), b = pick(rng), c = pick(rng);
    if (a == b || b == c || a == c) continue;
    std::vector<Eigen::Vector3d> s{src[a], src[b], src[c]};
    std::vector<Eigen::Vector3d> d{dst[a], dst[b], dst[c]};
    const auto candidate = UmeyamaSim3(s, d);
    if (!candidate) continue;
    std::vector<unsigned char> mask(n, 0);
    const size_t count = score(*candidate, mask);
    if (count > best_count) {
      best_count = count;
      best_mask = std::move(mask);
      best = candidate;
    }
  }
  if (!best || best_count < 3) return std::nullopt;
  std::vector<Eigen::Vector3d> in_src, in_dst;
  in_src.reserve(best_count);
  in_dst.reserve(best_count);
  for (size_t i = 0; i < n; ++i)
    if (best_mask[i]) {
      in_src.push_back(src[i]);
      in_dst.push_back(dst[i]);
    }
  const auto refined = UmeyamaSim3(in_src, in_dst);
  if (refined) {
    std::vector<unsigned char> refined_mask(n);
    if (score(*refined, refined_mask) >= best_count) {
      best = refined;
      best_mask = std::move(refined_mask);
    }
  }
  if (inliers) *inliers = std::move(best_mask);
  return best;
}

}  // namespace keyframe
