#include <Eigen/Geometry>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "../src/optimization/vislam_landmark_precision.h"
#include "../src/optimization/vislam_projection.h"
#include "../src/optimization/vislam_reobservation.h"
#include "../src/optimization/vislam_revisit_registration.h"
#include "../src/optimization/vislam_wide_revisit.h"
#include "../src/pipeline/mono_vi_seed.h"

namespace {
using namespace keyframe;
using inertial::ViewProjection;
using Pixel = cv::Point2f;
using Vec2 = Eigen::Vector2d;

void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void GyroSeedSupport() {
  Check(StrongerFlowSeedSupport(200000000, 8., 130) == 195 &&
            StrongerFlowSeedSupport(180000000, 6., 70) == 120,
        "A replacement after a fast turn needs substantially more support");
  Check(!StrongerFlowSeedSupport(179999999, 8., 130) &&
            !StrongerFlowSeedSupport(200000000, 5., 130) &&
            !StrongerFlowSeedSupport(200000000, 8., 180),
        "A short, low-parallax or well populated seed should start immediately");
}

void ShortGyroSeed(const ViewProjection& camera) {
  const Matrix3 rotation = Eigen::AngleAxisd(.18, Vector3::UnitX()).toRotationMatrix();
  const Vector3 translation(.024, -.006, .004);
  std::vector<Pixel> corners;
  std::vector<Observation> tracked, stationary;
  for (int y = -9; y <= 9; ++y) {
    for (int x = -11; x <= 11; ++x) {
      const double z = 1.2 + .17 * ((x * x + 7 * y * y) % 13);
      const Vector3 ray(x * .09, y * .09, 1.);
      Pixel a, b, c;
      Check(camera.Left(ray, a) && camera.Left(rotation * ray, b) &&
                camera.Left(rotation * (z * ray) + translation, c),
            "Invalid gyro motion fixture");
      const int id = corners.size();
      corners.push_back(a);
      stationary.push_back({id, b});
      tracked.push_back({id, c});
    }
  }
  Check(!FitShortGyroSeed(corners, stationary, rotation, camera, .5).success,
        "A pure rotation has no observable translation");
  Check(!FitShortGyroSeed(corners, tracked, rotation, camera, .18).success,
        "Do not infer a weak baseline over a short interval");
  auto seed = FitShortGyroSeed(corners, tracked, rotation, camera, .5);
  Check(seed.success && seed.model == "gyro_short" && seed.points3d.size() > 350 &&
            seed.translation.dot(translation.normalized()) > .999,
        "Short well-supported gyro seed did not preserve translation");
  const Matrix3 biased = Eigen::AngleAxisd(.007, Vector3::UnitZ()) * rotation;
  Check(!FitShortGyroSeed(corners, stationary, biased, camera, .5).success,
        "A small gyro error alone must not create depth");
  seed = FitShortGyroSeed(corners, tracked, biased, camera, .5);
  Check(seed.success && seed.model == "gyro_short_refined" &&
            Eigen::AngleAxisd(seed.rotation * rotation.transpose()).angle() < .002 &&
            seed.translation.dot(translation.normalized()) > .99,
        "Failed to refine the relative rotation in a narrow baseline");
  tracked.resize(200);
  Check(!FitShortGyroSeed(corners, tracked, rotation, camera, .5).success,
        "Narrow baseline requires enough independent tracks");
}

void SeedNormalization() {
  MonoInitialization seed;
  seed.translation = Vector3(1., 0., 0.);
  seed.points3d = {{1., 0., 4.}, {2., .5, 5.}, {-1., 0., 8.}};
  auto wide = seed;
  NormalizeVisualSeed(seed, false);
  NormalizeVisualSeed(wide, true);
  Check(seed.translation.x() == 2. && seed.translation == wide.translation &&
            seed.points3d == wide.points3d,
        "Forward KB4 views changed the mapper's visual units");

  for (double z : {0., -1., 1.e-10}) {
    seed.translation = Vector3(.7, -.5, 0.);
    seed.points3d = {{3., 0., z}, {4., 0., z}, {0., -5., z}};
    const auto original = seed;
    NormalizeVisualSeed(seed, true);
    const double factor = seed.translation.x() / original.translation.x();
    Check(factor > 0. && seed.translation.isApprox(factor * original.translation) &&
              std::abs(seed.points3d[1].norm() - 20.) < 1.e-10,
          "Peripheral seed changed sign or produced an unbounded map");
    for (size_t i = 0; i < seed.points3d.size(); ++i)
      Check(seed.points3d[i].isApprox(factor * original.points3d[i]),
            "Seed translation and landmarks used different scales");
  }
}

void DifferentialWarp(const ViewProjection& model, const StereoCameraRig& rig,
                      const Vector3& point, bool right) {
  const CameraPose host{};
  const CameraPose target{
      Eigen::AngleAxisd(.07, Vector3::UnitY()).toRotationMatrix(),
      Vector3(-.2, .09, .05)};
  const double scale = 1.34;
  Vec2 pixel;
  Check(rig.ProjectLeft(point, pixel), "Invalid projection fixture");
  // Differentiate independently at constant *range*, including z <= 0.
  auto transfer = [&](Vec2 uv) {
    Vector3 bearing;
    Check(rig.UnprojectLeft(uv, bearing), "Invalid perturbed ray");
    const Vector3 x = target.Transform(bearing * point.norm());
    Vec2 q;
    Check(right ? rig.ProjectRight(scale * x, q) : rig.ProjectLeft(x, q),
          "Invalid transferred ray");
    return q;
  };
  Eigen::Matrix2d numerical;
  for (int i = 0; i < 2; ++i) {
    const Vec2 step = 1.e-4 * Vec2::Unit(i);
    numerical.col(i) =
        (transfer(pixel + step) - transfer(pixel - step)) / 2.e-4;
  }
  Check((numerical - model.Warp(point, host, target, right, scale)).norm() <
            1.e-7,
        "Raw differential warp must use the destination camera and metric "
        "baseline");
}

void RightDifferential(const ViewProjection& camera, const Vector3& p) {
  Eigen::Matrix<double, 2, 3> j, finite;
  Vec2 pixel, plus, minus;
  Check(camera.RightJacobian(p, pixel, j), "Right differential unavailable");
  Pixel actual;
  Check(camera.Right(p, actual) &&
            (pixel - Vec2(actual.x, actual.y)).norm() < 5.e-5,
        "Right differential and physical projection disagree");
  for (int i = 0; i < 3; ++i) {
    Eigen::Matrix<double, 2, 3> ignored;
    const Vector3 step = 1.e-5 * Vector3::Unit(i);
    Check(camera.RightJacobian(p + step, plus, ignored) &&
              camera.RightJacobian(p - step, minus, ignored),
          "Invalid perturbed right projection");
    finite.col(i) = (plus - minus) / 2.e-5;
  }
  Check((finite - j).norm() < 1.e-6, "Right-camera chain rule mismatch");
}

void ArchivedLandmarks(const ViewProjection& camera) {
  using namespace keyframe::inertial;
  const ObservationNoise noise(
      {{.9, 1.1, .18}, {1.2, .95, -.12}},
      camera.raw() ? "raw_sensor_pixel" : "rectified_pixel");
  const Vector3 x(.17, .26, 4.);
  LandmarkPrecision mono, stereo, weak;
  CameraPose host, other;
  other.translation.x() = -.15;
  for (int i = 0; i < 6; ++i) {
    const auto& pose = i % 2 ? other : host;
    Pixel a, b;
    Check(
        camera.Left(pose.Transform(x), a) && camera.Right(pose.Transform(x), b),
        "Invalid archived landmark fixture");
    Observation o{0, a};
    mono.Observe(camera, noise, pose, x, o);
    if (i == 0) Check(!mono.Freeze(.5), "A single left ray supplied depth");
    o.right = b.x;
    o.right_y = b.y;
    stereo.Observe(camera, noise, pose, x, o);
    o.weight = .5f;
    weak.Observe(camera, noise, pose, x, o);
  }
  const auto depth = stereo.Freeze(.5);
  const auto left = mono.Freeze(.5);
  const auto low = weak.Freeze(.5);
  Check(depth && left && low && depth->stereo && !left->stereo,
        "Only repeated stereo depth supports the smaller error floor");
  Check(low->covariance.isApprox(4. * depth->covariance, 1.e-9) &&
            stereo.Freeze(1.)->covariance.isApprox(low->covariance, 1.e-9),
        "Archived patch information or pixel sigma applied twice");
  const auto w = depth->Whitening(camera, noise, host, x);
  other.translation.x() = -2.;
  const auto far = depth->Whitening(camera, noise, other, x);
  const auto monocular = left->Whitening(camera, noise, other, x);
  const auto uncertain = low->Whitening(camera, noise, host, x);
  Check(w && far && monocular && uncertain &&
            w->squaredNorm() > far->squaredNorm() &&
            w->squaredNorm() > uncertain->squaredNorm(),
        "Archived information must reflect depth uncertainty in this view");
  Eigen::Vector2d uv;
  Eigen::Matrix<double, 2, 3> j;
  Check(camera.LeftJacobian(other.Transform(x), uv, j), "Missing left projection");
  j = (noise.Whitening(false) * j * other.rotation).eval();
  Eigen::Matrix2d cov = j * left->covariance * j.transpose();
  cov.diagonal().array() += 4.;
  Check(((*monocular) * cov * monocular->transpose()).isIdentity(1.e-9) &&
            std::abs((*monocular)(0, 0) - (*monocular)(1, 1)) > 1.e-4,
        "Preserve both directions of the archived landmark covariance");
  ArchivedPrecision invalid{Matrix3::Constant(NAN), false};
  Check(!invalid.Whitening(camera, noise, host, x), "Nonfinite archive whitening");
  Check(!mono.Freeze(0.) &&
            !stereo.Freeze(std::numeric_limits<double>::infinity()),
        "Invalid pixel uncertainty");
}

void SharedStereoTracks() {
  using namespace keyframe::inertial;
  const std::unordered_map<int, size_t> slots{{17, 3}, {42, 1}, {23, 2}};
  std::vector<Observation> pixels{{1, Pixel(31, 39)}};
  const Vector3 x(.17, .26, 4.);
  std::vector<MapSighting> fixed{{42, x, {12, 16}},
                                 {23, x, {32, 38}},
                                 {19, x, {63, 40}},
                                 {17, x, {15, 60}}};
  BindActiveSightings(slots, true, pixels, fixed);
  Check(fixed.size() == 1 && fixed[0].id == 19 && pixels.size() == 2 &&
            pixels.back().point == 3 && pixels.back().pixel == Pixel(15, 60) &&
            !pixels.back().binding && pixels.back().right < 0.,
        "A re-found pixel must belong to exactly one landmark");
  BindActiveSightings({{19, 0}}, false, pixels, fixed);
  Check(fixed.empty() && pixels.size() == 2,
        "Re-entry created a pixel on an already solved exposure");
}

void Bearings(const ViewProjection& model, const StereoCameraRig& rig) {
  for (const Vector3& x :
       {Vector3(.4, -.8, 3.), Vector3(2., .3, 0.), Vector3(2., .6, -.4)}) {
    Pixel a, b;
    Vector3 ray;
    Check(model.Left(x, a) && model.Bearing(a, ray) &&
              (ray - x.normalized()).norm() < 1.e-6 &&
              model.Depth(x) == x.norm(),
          "Raw bearing must not be clipped at z=0");
    Check(model.Right(1.3 * x, b) && std::abs(a.y - b.y) > .7 &&
              model.StereoMatch(a, b, .01),
          "KB4 triangulation rejected a non-horizontal pair");
    Observation o{0, a, b.x, b.y};
    Check(model.Visible(x, o, 1.3, .01), "Metric KB4 reprojection mismatch");
    o.right_y += 8.f;
    Check(!model.Visible(x, o, 1.3, 1.) &&
              !model.StereoMatch(a, {o.right, o.right_y}, .01),
          "Bad right row accepted");
    o.right = o.right_y = -1.f;
    Check(model.Visible(x, o, 1.3, .01), "Missing monocular reprojection");
    o.pixel.x = std::numeric_limits<float>::quiet_NaN();
    Check(!model.Visible(x, o, 1.3, .1), "Non-finite pixel accepted");
    RightDifferential(model, x);
    DifferentialWarp(model, rig, x, false);
    DifferentialWarp(model, rig, x, true);
  }
}

void WideAngles(const ViewProjection& model, const StereoCameraRig& rig) {
  // Independently ray-cast a textured sphere around the first camera.
  // The two views have a 100 degree rotation, non-unit visual scale and
  // an intentional displacement of the predicted second centre.
  const cv::Size size(640, 480);
  const double range = 4.8, scale = .75;
  const Vector3 actual(.18, .04, -.15);
  const Vector3 correction(-.06, .13, .15);
  const Matrix3 r =
      Eigen::AngleAxisd(1.745, Vector3::UnitY()).toRotationMatrix();
  const CameraPose host, target{r, -r * (actual - correction / scale)};
  cv::Mat source(size, CV_8U);
  cv::RNG rng(12);
  rng.fill(source, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(source, source, {5, 5}, .9);
  cv::Mat_<cv::Vec2f> map(size, cv::Vec2f(-1, -1));
  for (int y = 0; y < size.height; ++y)
    for (int x = 0; x < size.width; ++x) {
      Vector3 ray;
      if (!rig.UnprojectLeft({double(x), double(y)}, ray)) continue;
      const Vector3 v = r.transpose() * ray;
      const double h = actual.dot(v);
      const double lambda =
          std::sqrt(h * h + range * range - actual.squaredNorm()) - h;
      Vec2 uv;
      if (rig.ProjectLeft(actual + lambda * v, uv))
        map(y, x) = cv::Vec2f(float(uv.x()), float(uv.y()));
    }
  cv::Mat image;
  cv::remap(source, image, map, {}, cv::INTER_LINEAR);
  std::vector<Landmark> points;
  std::vector<Observation> observations;
  for (int i = -3; i <= 3; ++i)
    for (int j = 0; j < 8; ++j) {
      const double a = -1.65 + j * .23;
      const Vector3 p =
          range * Vector3(std::sin(a), i * .19, std::cos(a)).normalized();
      Pixel pixel;
      Check(model.Left(p, pixel), "Invalid host projection");
      observations.push_back({int(points.size()), pixel});
      points.push_back({p});
    }
  Check(PredictOverlap(model, size, host, host, observations, points, scale)
                .score == 0.,
        "Small rotations must stay in the optical-flow path");
  const auto overlap =
      PredictOverlap(model, size, host, target, observations, points, scale);
  Check(overlap.predictions.size() >= 40, "Wide KB4 overlap missed");
  const auto fit =
      MatchWideView(model, overlap, source, image, host, target, points, scale);
  Check(fit.matches.size() >= 25 && fit.median_error > 3. &&
            (fit.correction - correction).norm() < .02,
        "Wide revisit fit has wrong sign, scale or pixel map");
  const auto proposal =
      MatchWideView(model, overlap, source, image, host, target, points, scale,
                    inertial::RevisitMode::kProposal);
  Check(proposal.matches.size() >= 15 && proposal.matches.size() <= 48 &&
            (proposal.correction - correction).norm() < .025,
        "Live KB4 search exceeded its budget or lost metric geometry");
  const Vector3 guide = .8 * correction;
  const CameraPose guided{r, target.translation - r * guide / scale};
  const auto recheck = inertial::RevisitMode::kRecheck;
  const auto predicted = PredictOverlap(model, size, host, guided, observations,
                                        points, scale, recheck);
  const auto checked = MatchWideView(model, predicted, source, image, host,
                                     guided, points, scale, recheck);
  Check(checked.matches.size() >= 15 && checked.matches.size() <= 48 &&
            (guide + checked.correction - correction).norm() < .025,
        "Guided search must remeasure the translation around its own centre");
  double error = 0.;
  for (const auto& m : fit.matches)
    error += model.Error(r * (points.at(m.point).position - actual), m.pixel);
  Check(error / fit.matches.size() < .6, "Wide revisit pixel error");
  auto invalid = overlap;
  for (auto& item : invalid.predictions) item.host = {1.f, 1.f};
  Check(
      MatchWideView(model, invalid, source, image, host, target, points, scale)
          .matches.empty(),
      "A padded patch may not vote for a translation");
  const cv::Mat tiny(10, 10, CV_8U, cv::Scalar(127));
  Check(MatchWideView(model, overlap, source, tiny, host, target, points, scale)
            .matches.empty(),
        "An undersized target must be rejected");
  const auto uniform = cv::Mat::zeros(size, CV_8U);
  Check(MatchWideView(model, overlap, source, uniform, host, target, points,
                      scale)
            .matches.empty(),
        "A blank target cannot close a loop");
  rng.fill(image, cv::RNG::UNIFORM, 0, 255);
  Check(
      MatchWideView(model, overlap, source, image, host, target, points, scale)
          .matches.empty(),
      "Unrelated texture was accepted as a revisit");
  auto repeated = overlap;
  for (auto& match : repeated.predictions) match = overlap.predictions.front();
  cv::remap(source, image, map, {}, cv::INTER_LINEAR);
  Check(
      MatchWideView(model, repeated, source, image, host, target, points, scale)
          .matches.empty(),
      "Repeated rays cannot determine translation");
}

void Registration() {
  using Gauge = inertial::RevisitRegistration;
  using Proposal = Gauge::Proposal;
  const Vector3 shift(.31, -.024, .006);
  std::vector<StereoFrame> local;
  std::vector<Proposal> proposals;
  const Matrix3 r = Eigen::AngleAxisd(1.7, Vector3::UnitX()).toRotationMatrix();
  for (int i = 0; i < 3; ++i) {
    const int64_t t = i * 250000000LL;
    const Vector3 baseline = Vector3(.15 * i, .1 * i, 0.);
    auto& f = local.emplace_back();
    f.id = 41 + i;
    f.timestamp = t + 10000000000LL;
    f.pose = {r, -r * baseline};
    Proposal p{{10 - i, 1000000000LL - t, {Matrix3::Identity(), baseline}},
               {f.id, f.timestamp, f.pose},
               shift,
               {}};
    for (int j = 0; j < 5; ++j) p.landmarks.push_back(5 * i + j);
    proposals.push_back(p);
  }
  auto accept = [](std::vector<Proposal> v) {
    Gauge a;
    Check(!a.Add(v[0]) && !a.Add(v[1]),
          "A single pair or two views changed the gauge");
    return a.Add(v[2]);
  };
  auto v = proposals;
  v[2].target = v[1].target;
  Check(!accept(v), "Repeated target counted twice");
  v = proposals;
  v[2].host = v[0].host;
  Check(!accept(v), "Repeated host counted twice");
  v = proposals;
  for (auto& p : v) p.landmarks = v[0].landmarks;
  Check(!accept(v), "Repeated landmarks inflated registration support");
  v = proposals;
  v[2].correction = -shift;
  Check(!accept(v), "Inconsistent correction accepted");
  v = proposals;
  v[2].target.stamp += 3000000000LL;
  Check(!accept(v), "Stale correspondence used");
  v = proposals;
  for (auto& p : v) p.target.camera_from_map = local[0].pose;
  Check(!accept(v), "Stationary duplicates accepted");
  v = proposals;
  v[1].correction.x() = std::numeric_limits<double>::quiet_NaN();
  Check(!accept(v), "Non-finite correction accepted");

  v = proposals;
  for (auto& p : v) p.correction = Vector3(.92, .04, .01);
  Check(!accept(v), "Large unguided proposals changed the odometry frame");
  Gauge coarse;
  Check(!coarse.Add(v[0]) && coarse.RecheckSeed(v[0].target.stamp),
        "A large drift could not seed a verification search");
  for (auto& p : v) p.rechecked = true;
  Gauge drift;
  Check(!drift.Add(v[0]) && !drift.Add(v[1]) && drift.Add(v[2]),
        "Independent remeasurements failed to recover a large drift");
  drift.Refit(local);
  Check((drift.Origin() - v[0].correction).norm() < 1.e-10 &&
            drift.Applied().isZero(),
        "Large verified correction was lost or jumped into the publication");
  v[0].landmarks[0] = v[1].landmarks[0];
  Check(!accept(v), "Insufficient distinct landmarks for a large displacement");
  v = proposals;
  for (auto& p : v) {
    p.rechecked = true;
    p.correction.x() = 1.6;
  }
  Check(!accept(v), "Out-of-range correction accepted after a recheck");

  Gauge guiding;
  auto next = proposals.back().target;
  Check(!guiding.Add(proposals[0]) && !guiding.SearchSeed(next),
        "A single pair cannot predict an independent displacement");
  const auto since = proposals.front().target.stamp;
  const auto guide = guiding.RecheckSeed(since);
  Check(guide && (*guide - shift).norm() < 1.e-12 &&
            !guiding.RecheckSeed(since + 1),
        "Only a fresh proposal may guide an independent recheck");
  auto retry = guiding.WithoutProposals();
  Check(!retry.RecheckSeed(since) && !retry.Add(proposals[1]) &&
            !retry.Add(proposals[2]),
        "The original search must not vote in the guided recheck");
  retry.Refit(local);
  retry.Advance(.05);
  Check(retry.Origin().isZero() && retry.Applied().isZero() &&
            guiding.RecheckSeed(since) && guiding.Confirmations() == 0,
        "A failed recheck leaked to live registration");
  Check(!guiding.Add(proposals[1]) && guiding.SearchSeed(next) &&
            (*guiding.SearchSeed(next) - shift).norm() < 1.e-12,
        "Two compatible pairs should guide a new patch search");
  guiding.Refit(local);
  guiding.Advance(.05);
  Check(!guiding.SearchSeed(proposals[1].target) && guiding.Origin().isZero() &&
            guiding.Applied().isZero() && guiding.Confirmations() == 0,
        "An unverified proposal moved the inertial frame");
  next.stamp += 3000000000LL;
  Check(!guiding.SearchSeed(next), "A stale seed changed the search centre");
  Gauge g;
  Check(!g.Add(proposals[0]) && !g.Add(proposals[1]) && g.Add(proposals[2]) &&
            !g.Ready(local.back().timestamp + 1000000000LL) &&
            g.Support() == 15 && g.Confirmations() == 1,
        "Independent reverse traversal missed");
  g.Refit(local);
  Check((g.Origin() - shift).norm() < 1.e-12 && g.Applied().isZero(),
        "Unexpected registration sign or output jump");
  const auto retry_confirmed = g.WithoutProposals();
  Check(!g.RecheckSeed(since) &&
            retry_confirmed.Confirmations() == g.Confirmations() &&
            retry_confirmed.Origin().isApprox(g.Origin()) &&
            !retry_confirmed.Ready(local.back().timestamp + 1000000000LL),
        "A retry discarded a committed origin or bypassed its cooldown");
  g.Advance(2.);
  Check(g.Applied().norm() <= .00400001 && g.Applied().dot(shift) > 0.,
        "Correction jumped over a gap");
  for (auto& f : local) f.pose.translation -= r * (.75 * shift);
  g.Refit(local);
  g.Refit(local);
  g.Refit({});
  Check((g.Origin() - .25 * shift).norm() < 1.e-12,
        "Window refit double counted a translation");
  for (int i = 0; i < 500; ++i) g.Advance(.05);
  Check((g.Applied() - g.Origin()).norm() < 1.e-8,
        "The registered origin did not converge");
  g = {};
  Check(g.Origin().isZero() && g.Applied().isZero() && g.Confirmations() == 0 &&
            !g.Add(proposals[2]),
        "Registration survived a segment reset");
}

void Temporal(const ViewProjection& model) {
  Matrix3 r = Eigen::AngleAxisd(.2, Vector3(.3, -.5, 1.).normalized())
                  .toRotationMatrix();
  for (bool pure : {false, true}) {
    std::vector<Pixel> from, to;
    for (int i = 0; i < 44; ++i) {
      const double theta = -.95 + .068 * i;
      const Vector3 x =
          (1.3 + .15 * (i % 6)) *
          Vector3(std::sin(theta), .25 * ((i % 5) - 2), std::cos(theta));
      Vector3 y = r * x;
      if (!pure) y += Vector3(.07, .37, -.11);
      Pixel a, b;
      Check(model.Left(x, a) && model.Left(y, b), "Invalid temporal pair");
      if (i % 9 == 2) b.x += 75;
      from.push_back(a);
      to.push_back(b);
    }
    const auto result = model.TemporalInliers(from, to, r);
    int good = 0, bad = 0;
    for (size_t i = 0; i < result.size(); ++i) {
      if (result[i]) ++(i % 9 == 2 ? bad : good);
    }
    Check(good == 39 && bad == 0,
          "Calibrated angular outlier rejection failed");
  }
}
}  // namespace

int main() {
  using namespace keyframe;
  const CameraCalibration left{CameraProjection::kKannalaBrandt4,
                               640,
                               480,
                               {142., 145., 320., 240.},
                               {.005, -.001, 0., 0.}};
  const CameraCalibration right{CameraProjection::kKannalaBrandt4,
                                640,
                                480,
                                {143., 150., 319., 225.},
                                {.002, 0., 0., 0.}};
  const Matrix3 rotation =
      Eigen::AngleAxisd(.04, Vector3::UnitX()).toRotationMatrix();
  const StereoCameraRig rig(MakeCameraModel(left), MakeCameraModel(right),
                            rotation, Vector3(-.12, -.03, .01));
  const ViewProjection model({142., 145., 320., 240., rig.baseline()}, &rig);
  const ViewProjection rectified({458., 461., 360., 241., .11}, nullptr);
  RightDifferential(rectified, {.5, -.2, 2.});
  ArchivedLandmarks(rectified);
  ArchivedLandmarks(model);
  GyroSeedSupport();
  ShortGyroSeed(model);
  SeedNormalization();
  SharedStereoTracks();
  Bearings(model, rig);
  Temporal(model);
  Registration();
  WideAngles(model, rig);
}
