#include "mono_vi_seed.h"
#include "../optimization/vislam_bootstrap.h"
#include "../optimization/vislam_projection.h"
#include "tiger_vslam/stereo_model_context.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <deque>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <unordered_set>

namespace keyframe {
MonoSeedImages::MonoSeedImages(const StereoSequence& reader, int count,
                               bool prefetch, std::function<void()> check)
    : reader_(reader), count_(count), check_(std::move(check)) {
  if (!prefetch) return;
  // One byte each for the corrected image and validity mask. Share the
  // ordinary input budget between the history and the producer queue.
  const size_t slots = StereoImagePrefetcher::kByteBudget / 2 /
                       reader.model()->width() / reader.model()->height();
  ahead_ = std::min<size_t>(3, slots / 4);
  capacity_ = std::min<size_t>(17, slots - ahead_);
}

StereoImages MonoSeedImages::Read(int id) {
  last_requested_ = std::max(last_requested_, id);
  if (!ahead_) return reader_.Read(id);
  if (!input_) {
    next_ = id;
    input_.emplace(id, count_, ahead_, [this](int index) {
      return reader_.Read(index);
    });
  }
  const int first = next_ - static_cast<int>(history_.size());
  if (id >= first && id < next_) {
    ++hits_;
    return history_[id - first];
  }
  // Random-access fallbacks must not consume skipped frames or surface
  // a prefetched error for a measurement they never requested.
  if (id != next_) return reader_.Read(id);
  auto image = input_->Next(id, check_).images;
  ++next_;
  if (history_.size() == capacity_) history_.pop_front();
  history_.push_back(image);
  return image;
}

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
    if (!samples[k].Follows(samples[k - 1].timestamp)) return {};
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

// Minimize the squared epipolar plane errors near the preintegrated gyro
// attitude. The smallest eigenvector is the translation direction. Eliminate
// its tangent increment before solving for the three rotation increments.
// Do not apply this local correction to the IMU stream or the calibration.
std::optional<Matrix3> RefineRelativeRotation(std::vector<Pair>& pairs,
                                               double seconds) {
  const double prior = .003 / (.002 + .004 * seconds);
  Matrix3 rotation = Matrix3::Identity();
  Vector3 delta = Vector3::Zero(), t = Vector3::Zero();
  for (int k = 0; k < 5; ++k) {
    const double width = k < 2 ? .006 : .0025;
    const auto weight = [&](double e) {
      const double normalized = e / width;
      return 1. / (1. + normalized * normalized);
    };
    Matrix3 planes = Matrix3::Zero();
    for (const auto& p : pairs) {
      const Vector3 n = (rotation * p.x).cross(p.y);
      planes.noalias() += weight(n.dot(t)) * n * n.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Matrix3> eig(planes);
    if (eig.info() != Eigen::Success) return {};
    t = eig.eigenvectors().col(0);
    Matrix3 H = prior * prior * Matrix3::Identity();
    Matrix3 C = Matrix3::Zero();
    Matrix3 L = .01 * t * t.transpose() + .00001 * Matrix3::Identity();
    Vector3 g = prior * prior * delta, b = Vector3::Zero();
    for (const auto& p : pairs) {
      const Vector3 x = rotation * p.x;
      const Vector3 n = x.cross(p.y);
      const double e = n.dot(t);
      const Vector3 j = p.y * x.dot(t) - t * x.dot(p.y);
      const double w = weight(e);
      H.noalias() += w * j * j.transpose();
      C.noalias() += w * j * n.transpose();
      L.noalias() += w * n * n.transpose();
      g += w * e * j;
      b += w * e * n;
    }
    const Matrix3 S = L.ldlt().solve(C.transpose()).transpose();
    const Vector3 step = (H - S * C.transpose()).ldlt().solve(S * b - g);
    if (!step.allFinite() || (delta + step).norm() > .012) return {};
    if (step.norm() < 1.e-6) break;
    delta += step;
    rotation = Eigen::AngleAxisd(step.norm(), step.normalized()) * rotation;
  }
  for (auto& p : pairs) {
    p.x = (rotation * p.x).eval();
    p.normal = p.x.cross(p.y);
  }
  pairs.erase(std::remove_if(pairs.begin(), pairs.end(), [&](const Pair& p) {
                return p.normal.norm() < .004 || std::abs(p.normal.dot(t)) > .004;
              }), pairs.end());
  return rotation;
}

// Known rotation leaves translation direction (two degrees of freedom).
// Two epipolar plane normals determine it. Resolve the sign by requiring
// positive range in both cameras and reject narrow, nearly parallel rays.
MonoInitialization FitTranslation(const std::vector<Pair>& pairs, int matches,
                                  const Matrix3& R, const inertial::ViewProjection& camera,
                                  double min_parallax_deg, double max_depth = 60.) {
  MonoInitialization result;
  result.matches = matches;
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
      if (d0 < .1 || d1 < .1 || d0 > max_depth || d1 > max_depth) continue;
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
    if (*mid < min_parallax_deg) continue;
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
  return FitTranslation(pairs, result.matches, R, camera, 1.8);
}

std::vector<Pair> BearingPairs(const std::vector<cv::Point2f>& corners,
                             const std::vector<Observation>& live,
                             const inertial::ViewProjection& camera,
                             const Matrix3& rotation, bool reverse,
                             double minimum_sine = .015) {
  std::vector<Pair> pairs;
  pairs.reserve(live.size());
  for (const auto& obs : live) {
    const auto origin = corners.at(obs.point);
    const auto p = reverse ? obs.pixel : origin;
    const auto q = reverse ? origin : obs.pixel;
    Vector3 x, y;
    if (!camera.Bearing(p, x) || !camera.Bearing(q, y)) continue;
    x = (rotation * x).eval();
    const Vector3 normal = x.cross(y);
    if (normal.norm() < minimum_sine || x.dot(y) < .83) continue;
    pairs.push_back({p, q, x, y, normal});
  }
  return pairs;
}

// The first image can leave the field of view before there is observable
// translation. Refresh the reference on loss of overlap or after a short
// interval. The gyro seeds only rotation, the images must provide depth,
// the sign of translation and sustained tracking on independent later frames.
// Keep the detected coordinates indexed by the original point ID while
// tracking either forward from the anchor or back from the second view.
struct SeedTracks {
  std::vector<cv::Point2f> corners;
  std::vector<Observation> live;

  void Detect(const StereoImages& image) {
    cv::goodFeaturesToTrack(image.left, corners, 700, .0035, 8, image.left_mask);
    live.clear();
    for (const auto& p : corners)
      live.push_back({static_cast<int>(live.size()), p});
  }

  void Follow(const StereoFrontend& frontend, const inertial::ViewProjection& camera,
              const StereoImages& from, const StereoImages& to,
              const std::optional<Matrix3>& rotation) {
    std::vector<cv::Point2f> predictions;
    if (rotation) {
      predictions.reserve(live.size());
      for (const auto& obs : live) {
        Vector3 ray;
        cv::Point2f pixel;
        if (camera.Bearing(obs.pixel, ray) && camera.Left(*rotation * ray, pixel))
          predictions.push_back(pixel);
        else
          predictions.emplace_back(-1.f, -1.f);
      }
    }
    live = frontend.Track(from.left, to.left, live, 1., predictions, nullptr,
                          nullptr, to.left_mask);
  }
};

// Fit rotational flow plus a nuisance radial expansion for startup calibration.
// A local median of raw flow would confound forward translation with yaw.
std::optional<Vector3> ImageRotation(const SeedTracks& tracks, const Camera& cam,
                                     const Matrix3* distant_bc = nullptr) {
  if (tracks.live.size() < 60) return {};
  Eigen::Vector4d motion = Eigen::Vector4d::Zero();
  for (int pass = 0; pass < 4; ++pass) {
    Eigen::Matrix4d H = Eigen::Matrix4d::Zero();
    Eigen::Vector4d rhs = Eigen::Vector4d::Zero();
    size_t support = 0;
    for (const auto& o : tracks.live) {
      const auto p = tracks.corners.at(o.point), q = o.pixel;
      const double x = (.5 * (p.x + q.x) - cam.cx) / cam.fx;
      const double y = (.5 * (p.y + q.y) - cam.cy) / cam.fy;
      // At departure, nearby ground features have large, depth-dependent
      // translational flow. Only use rays near or above the horizon for tilt.
      if (distant_bc && distant_bc->row(2).dot(Vector3(x, y, 1.)) < -.08) continue;
      ++support;
      const Eigen::Vector2d flow((q.x - p.x) / cam.fx, (q.y - p.y) / cam.fy);
      Eigen::Matrix<double, 2, 4> J;
      J << x * y, -1. - x * x, y, x, 1. + y * y, -x * y, -x, y;
      const double w = pass ? 1. / (1. + (J * motion - flow).squaredNorm() / 1.e-6) : 1.;
      H.noalias() += w * J.transpose() * J;
      rhs.noalias() += w * J.transpose() * flow;
    }
    if (support < 60) return {};
    const auto solve = H.ldlt();
    if (!solve.isPositive() || solve.vectorD().minCoeff() < .01) return {};
    motion = solve.solve(rhs);
  }
  return motion.head<3>();
}

struct Departure {
  inertial::MonoRestStart rest;
  int first = 0, ready = 0;
};

std::optional<Departure> CheckDeparture(
    MonoSeedImages& images, const ImuData& imu, const StereoConfig& config,
    int count, int64_t offset, const StereoFrontend& frontend,
    const std::function<void()>& check) {
  const auto& reader = images.sequence();
  const auto& ts = reader.timestamps();
  const inertial::ViewProjection camera(reader);
  if (camera.raw()) return {};
  auto rest = inertial::StationaryPrefix(imu, ts.front(), ts[count - 1], offset,
                                         config.gravity_magnitude);
  if (!rest) return {};
  const auto at = [&](int64_t t) {
    return int(std::lower_bound(ts.begin(), ts.begin() + count, t - offset) - ts.begin());
  };
  const int first = at(rest->begin_ns), stopped = at(rest->end_ns - 80000000) - 1;
  if (stopped <= first || ts[stopped] - ts[first] < 140000000) return {};
  // IMU measurements alone cannot distinguish rest from uniform travel.
  SeedTracks tracks;
  const auto base = images.Read(first);
  tracks.Detect(base);
  tracks.Follow(frontend, camera, base, images.Read(stopped), {});
  size_t quiet = 0;
  for (const auto& o : tracks.live)
    if (cv::norm(o.pixel - tracks.corners[o.point]) < 1.5) ++quiet;
  if (quiet < 60 || quiet * 4 < 3 * tracks.corners.size()) return {};

  int ready = at(rest->end_ns);
  const bool estimate_tilt = config.vehicle_ground && config.EstimateRotation();
  if (config.estimate_time_offset || estimate_tilt) {
    const int begin = at(rest->end_ns - 180000000);
    const int end = at(rest->end_ns + 2000000000LL);
    if (end >= count) return {};
    const Matrix3 bc = reader.body_from_camera().topLeftCorner<3, 3>() *
                       reader.rectification().transpose();
    std::vector<inertial::ImageRate> rates, distant;
    auto previous = images.Read(begin);
    for (int i = begin + 1; i <= end; ++i) {
      if (check) check();
      auto current = images.Read(i);
      tracks.Detect(previous);
      tracks.Follow(frontend, camera, previous, current, {});
      const double dt = (ts[i] - ts[i - 1]) * 1e-9;
      if (config.estimate_time_offset) {
        auto angle = ImageRotation(tracks, camera.nominal());
        if (!angle) break;
        rates.push_back({ts[i - 1], ts[i], bc * *angle / dt});
      }
      if (estimate_tilt) {
        if (auto angle = ImageRotation(tracks, camera.nominal(), &bc))
          distant.push_back({ts[i - 1], ts[i], bc * *angle / dt});
      }
      previous = std::move(current);
    }
    if (auto clock = inertial::StartupClock(imu, rates, offset)) {
      rest->offset_ns = *clock;
      rest->clock_observed = true;
    }
    if (estimate_tilt)
      rest->mounting_tilt = inertial::StartupTilt(imu, distant, rest->offset_ns, rest->gyro);
    // Do not initialize before the final IMU sample used by the search.
    ready = at(ts[end] + offset + 80000000);
  }
  if (ready >= count) return {};
  const int anchor = std::max(at(rest->end_ns + 80000000), at(ts[ready] + offset - 700000000));
  return Departure{*rest, anchor, ready};
}

std::optional<GyroSeed> FindFlowSeed(
    MonoSeedImages& images, const ImuData& imu, int count, int64_t offset,
    const StereoFrontend& frontend, const std::function<void()>& check,
    const SeedCheck& verify, const SeedPreview& preview, bool short_start,
    const Departure* departure = nullptr) {
  const auto& reader = images.sequence();
  const auto& ts = reader.timestamps();
  const inertial::ViewProjection camera(reader);
  if (!camera.raw() && !departure) return {};
  inertial::Bias bias = inertial::Bias::Zero();
  if (departure) bias.head<3>() = departure->rest.gyro;
  Matrix3 body_from_camera = reader.body_from_camera().topLeftCorner<3, 3>() *
                             reader.rectification().transpose();
  if (departure) body_from_camera = departure->rest.CorrectRotation(body_from_camera);
  const auto rotation = [&](int from, int to) -> std::optional<Matrix3> {
    const auto samples = SeedInterval(imu, ts[from] + offset, ts[to] + offset);
    if (samples.empty()) return {};
    const auto edge = TangentPreintegrate(samples, imu.noise(), bias);
    return body_from_camera.transpose() * edge.rotation.toRotationMatrix().transpose() *
           body_from_camera;
  };
  // A long track through a wrist turn can leave a small cluster of
  // survivors. Reuse the verified endpoint to try a closer anchor, with
  // fresh endpoints and the same parallax and forward validation gates.
  // This search never extends the original verification horizon.
  constexpr size_t kStrongSeed = 120;
  const auto closer_anchor = [&](const StereoImages& image, int end,
                                 int first) -> std::optional<GyroSeed> {
    SeedTracks reverse;
    reverse.Detect(image);
    auto after = image;
    for (int j = end - 1; j > first && ts[end] - ts[j] <= 300000000; --j) {
      if (check) check();
      const auto step = rotation(j, j + 1);
      if (!step) break;
      auto before = images.Read(j);
      reverse.Follow(frontend, camera, after, before, step->transpose().eval());
      after = std::move(before);
      if (reverse.live.size() < kStrongSeed) break;
      if (ts[end] - ts[j] < 90000000) continue;
      const auto R = rotation(j, end);
      if (!R) continue;
      const auto pairs = BearingPairs(reverse.corners, reverse.live, camera, *R, true);
      if (pairs.size() * 2 < reverse.live.size()) continue;
      auto seed = FitTranslation(pairs, static_cast<int>(reverse.live.size()),
                                 *R, camera, 1.35);
      seed.model = "gyro_flow";
      if (seed.success && seed.points3d.size() >= kStrongSeed &&
          seed.points3d.size() * 3 >= reverse.live.size() && verify(seed, image, end))
        return GyroSeed{std::move(seed), j, end, std::nullopt};
    }
    return {};
  };
  SeedTracks tracks;
  const auto& live = tracks.live;
  StereoImages previous;
  std::optional<GyroSeed> fallback;
  size_t preferred_points = 0;
  int anchor = -1;
  const int first = departure ? departure->first : 0;
  for (int i = first; i < std::min(count, first + 145) && ts[i] - ts[first] <= 7500000000LL; ++i) {
    if (check) check();
    if (fallback && ts[i] - ts[fallback->second] > 1000000000) break;
    if (ts[i] + offset < imu.packets().front().timestamp) continue;
    if (ts[i] + offset > imu.packets().back().timestamp) break;
    auto image = images.Read(i);
    if (preview) preview(i, image);
    if (anchor >= 0) {
      tracks.Follow(frontend, camera, previous, image, rotation(i - 1, i));
      const auto age = ts[i] - ts[anchor];
      if (departure && i >= departure->ready && live.size() >= 85 && age >= 250000000) {
        if (const auto R = rotation(anchor, i)) {
          const auto pairs = BearingPairs(tracks.corners, live, camera, *R, false, .009);
          auto seed = FitTranslation(pairs, static_cast<int>(live.size()), *R, camera, 1., 130.);
          seed.model = "gyro_rest";
          if (seed.success && seed.points3d.size() * 5 >= live.size() && verify(seed, image, i))
            return GyroSeed{std::move(seed), anchor, i, departure->rest.gyro, departure->rest};
        }
      } else if (!departure && live.size() >= 85 && age >= 90000000 && age <= 800000000) {
        if (const auto R = rotation(anchor, i)) {
          const auto pairs = BearingPairs(tracks.corners, live, camera, *R, false);
          // When most rays barely move after gyro compensation, a
          // foreground patch can supply almost all the parallax. Keep
          // the first verified pair but briefly seek a wider baseline.
          const bool broad = 2 * pairs.size() >= live.size();
          if (broad || !fallback) {
            auto seed = FitTranslation(pairs, static_cast<int>(live.size()),
                                       *R, camera, 1.35);
            seed.model = "gyro_flow";
            if (seed.success && seed.points3d.size() >= preferred_points &&
                seed.points3d.size() * 3 >= live.size() &&
                verify(seed, image, i)) {
              if (broad && age >= 250000000 && seed.points3d.size() < kStrongSeed) {
                if (auto alternative = closer_anchor(image, i, anchor))
                  return alternative;
              }
              // A large angular baseline can leave only one small patch
              // visible in both images. Start fresh at its verified end.
              // Keep the old pair if the same one-second search budget
              // does not produce substantially more independent tracks.
              if (broad && !fallback) {
                preferred_points = StrongerFlowSeedSupport(
                    age, seed.parallax_deg, seed.points3d.size());
                if (preferred_points) {
                  fallback = GyroSeed{std::move(seed), anchor, i, std::nullopt};
                  tracks.Detect(image);
                  anchor = i;
                  previous = std::move(image);
                  continue;
                }
              }
              GyroSeed proposal{std::move(seed), anchor, i, std::nullopt};
              if (broad) return proposal;
              fallback = std::move(proposal);
            }
          }
          // Keep the normal wide-baseline seed when available. A large
          // fraction of moving rays can still fall just below its angle
          // threshold. Try the high-support hypothesis only at startup.
          if (short_start && !fallback && ts[i] - ts.front() <= 2000000000) {
            auto seed = FitShortGyroSeed(tracks.corners, live, *R, camera, age * 1.e-9);
            if (seed.success && verify(seed, image, i))
              return GyroSeed{std::move(seed), anchor, i, std::nullopt};
          }
        }
      }
    }
    if (anchor < 0 || live.size() < 125 ||
        ts[i] - ts[anchor] >= (departure ? 1500000000 : 700000000)) {
      tracks.Detect(image);
      anchor = i;
    }
    previous = std::move(image);
  }
  return fallback;
}
}  // namespace

MonoInitialization FitShortGyroSeed(
    const std::vector<cv::Point2f>& corners, const std::vector<Observation>& live,
    const Matrix3& gyro, const inertial::ViewProjection& camera, double seconds) {
  if (live.size() < 220 || !(seconds >= .265 && seconds <= .8)) return {};
  const size_t required = std::max<size_t>(185, (live.size() + 2) / 3);
  auto pairs = BearingPairs(corners, live, camera, gyro, false, .001);
  if (pairs.size() < required) return {};
  auto fit = [&](const std::vector<Pair>& rays, const Matrix3& rotation) {
    if (rays.size() < required) return MonoInitialization{};
    // Depth here is relative to a unit baseline. A small translation
    // increases depth in those units without changing physical range.
    auto seed = FitTranslation(rays, live.size(), rotation, camera, .4, 220.);
    if (!seed.success || seed.points3d.size() < required) return MonoInitialization{};
    return seed;
  };
  std::vector<Pair> moving;
  for (const auto& p : pairs)
    if (p.normal.norm() >= .004) moving.push_back(p);
  auto seed = fit(moving, gyro);
  if (seed.success) {
    seed.model = "gyro_short";
    return seed;
  }
  if (const auto correction = RefineRelativeRotation(pairs, seconds)) {
    seed = fit(pairs, *correction * gyro);
    if (seed.success) seed.model = "gyro_short_refined";
  }
  return seed;
}

size_t StrongerFlowSeedSupport(int64_t duration_ns, double parallax_deg,
                              size_t triangulated) {
  // Leave room for two 90 ms baselines. Well populated or short pairs
  // need no extra search. Repeat the usual five-frame check on any substitute.
  if (duration_ns < 180000000 || !(parallax_deg >= 6.) || triangulated >= 180)
    return 0;
  return std::max<size_t>(120, 3 * triangulated / 2);
}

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

std::optional<GyroSeed> FindGyroSeed(MonoSeedImages& images,
                                     const ImuData& imu,
                                     const StereoConfig& config, int count,
                                     const StereoFrontend& frontend,
                                     const std::function<void()>& check,
                                     const SeedCheck& verify,
                                     const SeedPreview& preview) {
  if (!config.online_vislam || !config.monocular || count < 3) return {};
  const auto& reader = images.sequence();
  const auto& ts = reader.timestamps();
  const int64_t offset = std::llround(config.camera_imu_offset_s * 1.e9);
  if (config.mono_stationary_start) {
    if (auto departure = CheckDeparture(images, imu, config, count, offset, frontend, check)) {
      auto seed = FindFlowSeed(images, imu, count, departure->rest.offset_ns, frontend,
                               check, verify, preview, false, &*departure);
      if (seed) return seed;
    }
  }
  if (config.rolling_shutter.value_or(false) && config.async_history &&
      config.multiview_odometry && config.mono_fast_init && !imu.packets().empty()) {
    auto seed = FindFlowSeed(images, imu, count, offset, frontend, check, verify,
                             preview, inertial::ShortMonoEnabled(config));
    if (seed) return seed;
  }
  auto finish =
      std::lower_bound(ts.begin(), ts.begin() + count, ts.front() + 999000000);
  if (finish == ts.begin() + count) return {};
  const auto bias = StationaryBias(imu, ts.front() + offset, *finish + offset);
  if (!bias) return {};

  const auto first = images.Read(0);
  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(first.left, corners, 400, .01, 12, first.left_mask);
  if (corners.size() < 60) return {};
  std::vector<Observation> initial;
  for (auto p : corners)
    initial.push_back({static_cast<int>(initial.size()), p});
  const int last = finish - ts.begin();
  const auto last_image = images.Read(last);
  const auto tracked = frontend.Track(first.left, last_image.left, initial, 1.,
                                      {}, nullptr, nullptr, last_image.left_mask);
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
    auto image = images.Read(start);
    if (frontend.Track(first.left, image.left, initial, 1., {}, nullptr,
                       nullptr, image.left_mask).size() < .35 * initial.size())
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
    auto image = images.Read(i);
    if (preview) preview(i, image);
    View current{i, {}, {}};
    orb->detectAndCompute(image.left, image.left_mask, current.corners,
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
