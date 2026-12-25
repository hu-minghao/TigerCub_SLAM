#include "mono_vi_seed.h"
#include "../optimization/vislam_projection.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <deque>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <unordered_set>

namespace keyframe {
namespace {
struct View {
  int index;
  std::vector<cv::KeyPoint> corners;
  cv::Mat descriptors;
};

// This is an optional hypothesis. A missing packet should only invalidate
// the affected interval. Cancellation and solver errors must still propagate.
std::vector<ImuSample> SeedInterval(const ImuData& imu, int64_t a, int64_t b) {
  std::vector<ImuSample> samples;
  try {
    samples = imu.Between(a, b);
  } catch (const std::runtime_error&) {
    return {};
  }
  for (size_t k = 1; k < samples.size(); ++k)
    if (samples[k].timestamp - samples[k - 1].timestamp > 20000000) return {};
  return samples;
}

std::optional<Vector3> StationaryBias(const ImuData& imu, int64_t first,
                                      int64_t end) {
  const auto& packets = imu.packets();
  const int64_t start = std::max(first, packets.front().timestamp);
  if (end - start < 750000000 || end > packets.back().timestamp) return {};
  const auto samples = SeedInterval(imu, start, end);
  if (samples.size() < 15) return {};
  Vector3 gyro = Vector3::Zero(), acc = Vector3::Zero();
  for (const auto& p : samples) {
    gyro += p.gyro;
    acc += p.acceleration;
  }
  gyro /= samples.size();
  acc /= samples.size();
  double var_g = 0, var_a = 0;
  for (const auto& p : samples) {
    var_g += (p.gyro - gyro).squaredNorm();
    var_a += (p.acceleration - acc).squaredNorm();
  }
  if (gyro.norm() > .3 || std::abs(acc.norm() - 9.81) > .5 ||
      std::sqrt(var_g / samples.size()) > .035 ||
      std::sqrt(var_a / samples.size()) > .35)
    return {};
  return gyro;
}

struct Pair {
  cv::Point2f source, target;
  Vector3 x, y, normal;
};

// Known rotation leaves translation direction (two degrees of freedom).
// Two epipolar plane normals determine it. Resolve the sign by requiring
// positive range in both cameras and reject narrow, nearly parallel rays.
MonoInitialization Triangulate(const View& a, const View& b, const Matrix3& R,
                               const inertial::ViewProjection& camera) {
  MonoInitialization result;
  if (a.descriptors.empty() || b.descriptors.empty()) return result;
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  std::vector<std::vector<cv::DMatch>> knn;
  matcher.knnMatch(a.descriptors, b.descriptors, knn, 2);
  std::vector<Pair> pairs;
  std::unordered_set<int> used;
  for (const auto& m : knn) {
    if (m.size() < 2 || m[0].distance >= .8 * m[1].distance ||
        m[0].distance >= 64 || !used.insert(m[0].trainIdx).second)
      continue;
    auto s = a.corners[m[0].queryIdx].pt, t = b.corners[m[0].trainIdx].pt;
    Vector3 ray, y;
    if (!camera.Bearing(s, ray) || !camera.Bearing(t, y)) continue;
    const Vector3 x = R * ray, normal = x.cross(y);
    ++result.matches;
    if (normal.norm() < .02 || x.dot(y) < .83) continue;
    pairs.push_back({s, t, x, y, normal});
  }
  constexpr int kMinSupport = 85;
  if (pairs.size() < kMinSupport) return result;
  const double tolerance = 2.5 / std::min(camera.nominal().fx, camera.nominal().fy);
  Vector3 t = Vector3::Zero();
  cv::RNG rng(73);
  for (int n = 0; n < 128; ++n) {
    const auto& u = pairs[rng.uniform(0, static_cast<int>(pairs.size()))];
    const auto& v = pairs[rng.uniform(0, static_cast<int>(pairs.size()))];
    const Vector3 h = u.normal.cross(v.normal).normalized();
    if (h.squaredNorm() < .9) continue;
    int score = 0;
    for (const auto& p : pairs) score += std::abs(p.normal.dot(h)) < tolerance;
    if (score > result.inliers) {
      t = h;
      result.inliers = score;
    }
  }
  if (result.inliers < kMinSupport) return result;
  for (int i = 0; i < 4; i++) {
    Matrix3 H = Matrix3::Zero();
    for (const auto& p : pairs)
      if (std::abs(p.normal.dot(t)) < tolerance)
        H.noalias() += p.normal * p.normal.transpose();
    Eigen::SelfAdjointEigenSolver<Matrix3> fit(H);
    if (fit.info() != Eigen::Success ||
        fit.eigenvalues()[1] <= 4 * fit.eigenvalues()[0])
      return result;
    t = fit.eigenvectors().col(0);
  }

  for (int sign : {1, -1}) {
    MonoInitialization seed;
    seed.rotation = R;
    seed.translation = sign * t;
    std::vector<double> angles;
    for (const auto& p : pairs) {
      if (std::abs(p.normal.dot(t)) > tolerance) continue;
      const double c = p.x.dot(p.y);
      const double d0 =
          (c * p.y.dot(seed.translation) - p.x.dot(seed.translation)) /
          (1 - c * c);
      const double d1 = c * d0 + p.y.dot(seed.translation);
      if (d0 < .1 || d1 < .1 || d0 > 60 || d1 > 60) continue;
      const Vector3 X =
          R.transpose() * .5 * (d0 * p.x + d1 * p.y - seed.translation);
      const Vector3 Y = R * X + seed.translation;
      if (camera.Error(X, p.source) > 2.5 || camera.Error(Y, p.target) > 2.5)
        continue;
      seed.points3d.push_back(X);
      seed.points0.push_back(p.source);
      seed.points1.push_back(p.target);
      angles.push_back(std::acos(c) * 180. / CV_PI);
    }
    if (angles.size() < kMinSupport || angles.size() < .65 * result.inliers)
      continue;
    auto mid = angles.begin() + angles.size() / 2;
    std::nth_element(angles.begin(), mid, angles.end());
    if (*mid < 1.8) continue;
    seed.model = "gyro";
    seed.parallax_deg = *mid;
    seed.triangulated = angles.size();
    seed.inliers = result.inliers;
    seed.matches = result.matches;
    seed.success = true;
    return seed;
  }
  return result;
}
}  // namespace

void NormalizeVisualSeed(MonoInitialization& seed, bool wide_angle) {
  if (seed.points3d.empty())
    throw std::invalid_argument("Empty monocular seed");
  std::vector<double> values;
  values.reserve(seed.points3d.size());
  const auto median = [&](bool range) {
    values.clear();
    for (const auto& p : seed.points3d) {
      const double d = range ? p.norm() : p.z();
      if (!std::isfinite(d)) throw std::invalid_argument("Invalid seed point");
      values.push_back(d);
    }
    auto mid = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), mid, values.end());
    return *mid;
  };
  // Keep the mapper's usual median Z of ten visual units for forward
  // views. Valid KB4 rays may have zero or negative Z. Bound the median
  // range to twenty units even if most seed points are on the periphery.
  double depth = median(false);
  if (wide_angle) depth = std::max(depth, .5 * median(true));
  if (depth <= 1.e-8) throw std::invalid_argument("Invalid seed depth");
  const double factor = 10. / depth;
  seed.translation *= factor;
  for (auto& point : seed.points3d) point *= factor;
}

std::optional<GyroSeed> FindGyroSeed(const StereoSequence& reader,
                                     const ImuData& imu,
                                     const StereoConfig& config, int count,
                                     const StereoFrontend& frontend,
                                     const std::function<void()>& check,
                                     const SeedCheck& verify) {
  if (!config.online_vislam || !config.monocular || count < 3) return {};
  const auto& ts = reader.timestamps();
  const int64_t offset = std::llround(config.camera_imu_offset_s * 1.e9);
  auto finish =
      std::lower_bound(ts.begin(), ts.begin() + count, ts.front() + 999000000);
  if (finish == ts.begin() + count) return {};
  const auto bias = StationaryBias(imu, ts.front() + offset, *finish + offset);
  if (!bias) return {};

  const auto first = reader.Read(0);
  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(first.left, corners, 400, .01, 12);
  if (corners.size() < 60) return {};
  std::vector<Observation> initial;
  for (auto p : corners)
    initial.push_back({static_cast<int>(initial.size()), p});
  const int last = finish - ts.begin();
  const auto tracked =
      frontend.Track(first.left, reader.Read(last).left, initial);
  if (tracked.size() < .7 * initial.size()) return {};
  std::vector<double> flow;
  for (const auto& o : tracked)
    flow.push_back(cv::norm(o.pixel - corners[o.point]));
  auto mid = flow.begin() + flow.size() / 2;
  std::nth_element(flow.begin(), mid, flow.end());
  if (*mid > 1.5) return {};

  // Trigger on loss of overlap. If the original view still has good support,
  // the existing high-parallax initializer remains available.
  int start = last;
  for (; start < count && ts[start] - *finish <= 6000000000LL; ++start) {
    if (check) check();
    auto image = reader.Read(start);
    if (frontend.Track(first.left, image.left, initial).size() <
        .35 * initial.size())
      break;
  }
  if (start >= count || ts[start] - *finish > 6000000000LL) return {};
  const auto Rbc = (reader.body_from_camera().topLeftCorner<3, 3>() *
                    reader.rectification().transpose())
                       .eval();
  Eigen::Matrix<double, 6, 1> linearization =
      Eigen::Matrix<double, 6, 1>::Zero();
  linearization.head<3>() = *bias;
  const auto integrate = *config.online_vislam == PreintegrationMethod::kTangent
                             ? TangentPreintegrate
                             : Preintegrate;
  cv::Ptr<cv::ORB> orb = cv::ORB::create(2400);
  std::deque<View> anchors;
  for (int i = start; i < count && ts[i] - ts[start] < 4000000000LL; ++i) {
    if (check) check();
    if (ts[i] + offset > imu.packets().back().timestamp) break;
    auto image = reader.Read(i);
    View current{i, {}, {}};
    orb->detectAndCompute(image.left, cv::noArray(), current.corners,
                          current.descriptors);
    while (!anchors.empty() && ts[i] - ts[anchors.front().index] > 1500000000)
      anchors.pop_front();
    for (const auto& anchor : anchors) {
      const auto j = anchor.index;
      if (ts[i] - ts[j] < 249000000) continue;
      const auto samples = SeedInterval(imu, ts[j] + offset, ts[i] + offset);
      if (samples.empty()) continue;
      const auto d = integrate(samples, imu.noise(), linearization);
      const Matrix3 R =
          Rbc.transpose() * d.rotation.toRotationMatrix().transpose() * Rbc;
      auto seed = Triangulate(anchor, current, R, inertial::ViewProjection(reader));
      if (seed.success && verify(seed, image, i))
        return GyroSeed{std::move(seed), j, i, *bias};
    }
    if (anchors.empty() || ts[i] - ts[anchors.back().index] >= 399000000)
      anchors.push_back(std::move(current));
  }
  return {};
}
}  // namespace keyframe
