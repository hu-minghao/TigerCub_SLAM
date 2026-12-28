#include <cmath>
#include <iostream>
#include <stdexcept>

#include "../src/map/vi_map_submap.h"
#include "tiger_vslam/local_mapping_backend.h"

using namespace keyframe;
using namespace keyframe::prior;

namespace {
void Check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

struct Trial {
  bool fisheye = false, repeat = false, stationary = false, drift = false;
  bool wrong_holdout = false, collapsed = false, conflict = false;
  bool reset = false, projected = false, strong = false, no_ba = false;
  bool weak_motion = false, no_history = false, duplicate = false;
};

struct Scene {
  static constexpr int kCount = 64;
  static constexpr int kLast = 5;
  const std::shared_ptr<const CameraModel> camera;
  std::vector<StereoFrame> frames;
  std::vector<Landmark> points;
  std::vector<int> keyframes;
  std::vector<CameraPose> oc;
  std::vector<Features> features;
  std::vector<std::vector<SubmapHit>> hits;
  PlaceMap map;
  CameraPose mo{Heading(1.27), Vector3(80., -29., 3.)};
  // Deliberately use a non-gravity visual map, non-metric coordinates,
  // a distant odometry origin and an IMU camera with a nontrivial tilt.
  CameraPose ao{Eigen::AngleAxisd(.55, Vector3::UnitY()).toRotationMatrix(),
                Vector3(-4., 1., 2.)};
  double scale = 2.3;

  explicit Scene(const Trial& test)
      : camera(MakeCameraModel(
            {test.fisheye ? CameraProjection::kKannalaBrandt4
                          : CameraProjection::kPinhole,
             512,
             512,
             {295., 295., 256., 256.},
             test.fisheye ? std::vector<double>{.02, .003, -.001, .0001}
                          : std::vector<double>{}})) {
    cv::RNG random(9924);
    const Vector3 pivot(101., -49., 8.);
    const Matrix3 tilt =
        Eigen::AngleAxisd(-.83, Vector3::UnitX()).toRotationMatrix();
    cv::Mat descriptors(kCount, 32, CV_8U);
    random.fill(descriptors, cv::RNG::UNIFORM, 0, 256);
    std::vector<Vector3> world;
    map.revision = 1;
    for (int id = 0; id < kCount; ++id) {
      const Vector3 point = pivot + tilt * Vector3(random.uniform(-1.6, 1.6),
                                                   random.uniform(-1.5, 1.5),
                                                   random.uniform(3.4, 5.9));
      world.push_back(point);
      points.push_back({ao.Transform(point) / scale, 1.f});
      const Vector3 perturb(random.uniform(-.004, .004),
                            random.uniform(-.004, .004),
                            random.uniform(-.004, .004));
      map.points.push_back(mo.Transform(point) + perturb);
    }
    if (test.repeat)
      for (int i = 0; i < kCount; ++i)
        map.points.push_back(map.points[i] + Vector3(0., 0., 4.));
    for (int f = 0; f <= kLast; ++f) {
      const double step =
          test.stationary ? 0. : (test.weak_motion ? .001 : .16);
      oc.push_back(
          {Heading(.01 * f) * tilt, pivot + Vector3(step * (f - 2), .0, .0)});
      StereoFrame frame;
      frame.id = f;
      frame.timestamp = (1000LL + 350LL * f) * 1000000LL;
      frame.keyframe = true;
      auto av = Compose(ao, oc.back());
      av.translation /= scale;
      frame.pose = Inverse(av);
      Features query;
      query.descriptors = descriptors.clone();
      std::vector<SubmapHit> pairs;
      for (int i = 0; i < kCount; ++i) {
        Eigen::Vector2d uv;
        Check(camera->project(Inverse(oc.back()).Transform(world[i]), uv),
              "projection");
        uv.x() += random.uniform(-.12, .12);
        uv.y() += random.uniform(-.12, .12);
        cv::Point2f p(uv.x(), uv.y());
        frame.observations.push_back({i, p});
        if (test.wrong_holdout && f == kLast) p.x += 15.f;
        query.pixels.push_back(p);
        // Only 12 correct links per exposure, no single view can pass
        // the existing 14-point test or L2's 20-point held-out check.
        const int index = (i * 13 + f * 17) % kCount;
        if (index < 12 && (!test.collapsed || i < 7)) {
          pairs.push_back({i, uint32_t(i), f % 3, .9f});
          if (test.repeat)
            pairs.push_back({i, uint32_t(i + kCount), 3 + f % 3, .9f});
        }
        if (index >= 30 && index < 50)
          pairs.push_back(
              {i, uint32_t((i + 11 + f) % kCount), (f + 1) % 3, .5f});
      }
      if (test.duplicate) {
        pairs.clear();
        for (int r = 0; r < 32; ++r)
          pairs.push_back({r % 5, uint32_t(r % 5), r % 3, .95f});
      }
      if (test.no_ba) frame.observations.clear();
      keyframes.push_back(f);
      frames.push_back(frame);
      features.push_back(std::move(query));
      hits.push_back(std::move(pairs));
    }
    for (int v = 0; v < (test.repeat ? 6 : 3); ++v) {
      Place p;
      p.revision = 1;
      p.stamp = frames[v % 3].timestamp + (v >= 3 ? 7000000000LL : 0);
      p.map_from_camera = Compose(mo, oc[2]);
      p.map_from_camera.translation +=
          mo.rotation * Vector3((v % 3 - 1) * .35, 0., 0.);
      if (v >= 3) p.map_from_camera.translation.z() += 4.;
      p.descriptors = descriptors.clone();
      p.image_size = {512, 512};
      for (int i = 0; i < kCount; ++i) {
        const int id = i + (v >= 3 ? kCount : 0);
        p.ids.push_back(id);
        Eigen::Vector2d uv;
        Check(camera->project(
                  Inverse(p.map_from_camera).Transform(map.points[id]), uv),
              "reference projection");
        p.pixels.emplace_back(uv.x(), uv.y());
      }
      map.places.push_back(std::move(p));
    }
  }

  Verification Run(const Trial& mode) {
    SubmapRecovery recovery;
    Verification result;
    bool rival = false;
    std::vector<int> history;
    for (int i = 0; i <= kLast; ++i) {
      auto snapshot =
          CaptureSubmap({frames, points, keyframes}, i,
                        mode.drift ? scale * 1.5 : scale, history, 0);
      history.push_back(i);
      result = {};
      if (i == kLast) {
        if (mode.conflict) result.ambiguous = true;
        if (mode.projected) result.projected = true;
        if (mode.strong) {
          result.fix = Fix{};
          result.fix->inliers = 43;
        }
      }
      recovery.Resolve(*camera, map, mode.reset && i == kLast ? 2 : 1,
                       frames[i].timestamp, oc[i], features[i], hits[i],
                       mode.no_history ? nullptr : &snapshot, result);
      if (i < 3) Check(!result.fix, "not enough training exposures");
      if (mode.repeat) {
        Check(!result.fix, "repeated floor fix");
        rival |= result.ambiguous && result.alternatives.has_value();
      }
    }
    if (mode.repeat) Check(rival, "lost repeated-floor rival");
    return result;
  }
};

void Success(Trial t) {
  Scene scene(t);
  const auto original = scene.map.points;
  auto v = scene.Run(t);
  Check(v.fix && v.fix->submap && !v.ambiguous,
        "weak sequence did not recover");
  Check(v.l3.attempted && v.l3.pairs >= 15 && v.l3.inliers >= 15,
        "insufficient 3D consensus");
  Check(t.no_ba ? !v.l3.mature : v.l3.mature >= 12, "local BA provenance");
  Check(v.l3.bundle_points >= 12 && v.l3.bundle_pixels >= 36,
        "missing cross-map adjustment");
  Check(v.fix->pixels.size() == 12 && v.fix->inliers == 12,
        "only use current pixels once");
  const auto measured =
      GravityAlignment(v.fix->map_from_camera, scene.oc.back());
  const auto expected = Compose(scene.mo, scene.oc.back());
  Check(
      (v.fix->map_from_camera.translation - expected.translation).norm() < .025,
      "inaccurate submap translation");
  Check((measured.rotation - scene.mo.rotation).norm() < .005 &&
            (measured.rotation.col(2) - Vector3::UnitZ()).norm() < 1.e-10,
        "wrong heading");
  Check(scene.map.points == original, "registration changed prior");
  std::vector<Anchor> constraints;
  for (int i = 0; i <= Scene::kLast; ++i) {
    auto fix = *v.fix;
    fix.map_from_camera = Compose(scene.mo, scene.oc[i]);
    scene.frames[i].pose = Inverse(scene.oc[i]);
    constraints.push_back({i, scene.frames[i].timestamp, scene.oc[i], fix});
  }
  Check(!Register(scene.frames, constraints),
        "overlapping L3 windows authorized a write");
}

void IncompleteTracks() {
  Trial t;
  Scene scene(t);
  // These landmarks have good cross-map descriptors but occur on only
  // one or two training exposures locally. They cannot seed registration.
  for (int f = 0; f < Scene::kLast; ++f) {
    scene.frames[f].observations.resize(38);
    cv::Mat changing =
        scene.features[f].descriptors.rowRange(38, Scene::kCount);
    cv::RNG(172 + f).fill(changing, cv::RNG::UNIFORM, 0, 256);
  }
  auto v = scene.Run(t);
  Check(v.fix && v.fix->submap && v.l3.expanded >= 12,
        "discarded independent map pixels after getting the 3D fit");
  Check(v.l3.bundle_points + v.l3.expanded <= Scene::kCount,
        "counted a 3D point twice");
}

void WeakCandidates() {
  Trial t;
  t.repeat = true;
  Scene scene(t);
  auto q = scene.features[0];
  cv::Mat noise = q.descriptors.rowRange(10, q.descriptors.rows);
  cv::RNG(7).fill(noise, cv::RNG::UNIFORM, 0, 256);
  PlaceIndex index(scene.map);
  std::vector<SubmapHit> alternatives;
  std::vector<Correspondence> single;
  auto v = index.Search(*scene.camera, q, scene.oc.front().rotation, {},
                        nullptr, &single, RecoveryMode::kFull, &alternatives);
  Check(!v.fix && !v.ambiguous && single.size() == 10, "weak L1 evidence");
  Check(alternatives.size() == 20, "rival floor lost or duplicate IDs");
  for (auto& hit : alternatives)
    Check(hit.landmark % Scene::kCount == unsigned(hit.query),
          "misassociated feature");
}

void SparseEvidence() {
  Trial t;
  Scene scene(t);
  auto q = scene.features[0];
  q.pixels.resize(10);
  q.descriptors = q.descriptors.rowRange(0, 10).clone();
  PlaceIndex index(scene.map);
  std::vector<SubmapHit> raw;
  std::vector<Correspondence> l2;
  auto v = index.Search(*scene.camera, q, scene.oc.front().rotation, {},
                        nullptr, &l2, RecoveryMode::kFull, &raw);
  Check(!v.fix && l2.empty(), "sparse L3 changed L1 or L2");
  Check(raw.size() == 10, "lost a sparse holdout before L3");
}

void LocalIdentities() {
  Trial t;
  Scene scene(t);
  // The local tracker recovered the landmark ID through intervening
  // frames, but appearance changes break the sparse temporal matcher.
  cv::RNG random(443);
  for (auto& f : scene.features)
    random.fill(f.descriptors, cv::RNG::UNIFORM, 0, 256);
  auto v = scene.Run(t);
  Check(v.fix && v.fix->submap && v.l3.mature >= 24,
        "lost persistent local IDs across a change of appearance");
  for (auto& frame : scene.frames) frame.observations.clear();
  Check(!scene.Run(t).fix, "used historical votes to invent local tracks");
}

void DirectPredecessors() {
  Trial t;
  Scene scene(t);
  PlaceIndex index(scene.map);
  SubmapRecovery recovery;
  std::vector<int> recent;
  for (int i = 0; i < 4; ++i) {
    auto window = CaptureSubmap({scene.frames, scene.points, scene.keyframes},
                                i, scene.scale, recent, 0);
    recent.push_back(i);
    auto raw = scene.hits[i];
    Verification v;
    if (i < 3) {
      std::vector<Correspondence> sequence;
      v = index.Search(*scene.camera, scene.features[i], scene.oc[i].rotation,
                       {}, nullptr, &sequence, RecoveryMode::kFull, &raw);
      Check(v.fix && !v.NeedsSequence() && sequence.empty(), "L1 prerequisite");
      Check(raw.size() >= 32, "missing full-search history");
    }
    recovery.Resolve(*scene.camera, scene.map, 1, scene.frames[i].timestamp,
                     scene.oc[i], scene.features[i], raw, &window, v);
    // Three full searches might all prefer a single reference. Use a
    // separate check for multiple references in the consensus tests.
    if (i < 3)
      Check(v.fix && !v.fix->MultiExposure() && !v.l3.attempted,
            "unnecessary registration");
    else
      Check(v.l3.attempted && v.l3.tracks >= 32,
            "lost the first weak exposure after full searches");
  }
}

void ReferenceUncertainty() {
  // The same live pixels support less precise translation when the
  // reference landmark was mapped from far away. A solver that treats
  // the archive as exact reports the same covariance for both.
  Trial t;
  Scene scene(t);
  auto first = scene.Run(t);
  Check(first.fix.has_value(), "missing near reference pose");
  for (auto& place : scene.map.places) {
    place.map_from_camera.translation -=
        place.map_from_camera.rotation.col(2) * 13.;
    for (size_t j = 0; j < place.ids.size(); ++j) {
      Eigen::Vector2d p;
      Check(
          scene.camera->project(Inverse(place.map_from_camera)
                                    .Transform(scene.map.points[place.ids[j]]),
                                p),
          "distant reference");
      place.pixels[j] = {float(p.x()), float(p.y())};
    }
  }
  auto far = scene.Run(t);
  Check(far.l3.sigma > 1.5 * first.fix->position_sigma,
        "ignoring shared historical point uncertainty");
}

void SingleSidedRetrieval() {
  Trial t;
  t.repeat = true;
  Scene scene(t);
  // The retrieval budget now returns one floor only. This omission
  // should not override two independently converged submap hypotheses.
  for (int i = 3; i <= Scene::kLast; ++i) {
    auto& h = scene.hits[i];
    h.erase(std::remove_if(
                h.begin(), h.end(),
                [](const auto& m) { return m.landmark >= Scene::kCount; }),
            h.end());
  }
  scene.Run(t);
}

void SnapshotAndCache() {
  Scene scene({});
  std::vector<int> scheduled{0, 1, 3, 4, 5};
  const auto window =
      CaptureSubmap({scene.frames, scene.points, scene.keyframes}, 5,
                    scene.scale, scheduled, scene.frames[2].timestamp);
  Check(window.views.size() == 3, "segment fence or keyframe supplement");
  for (const auto& view : window.views)
    Check(view.stamp < window.stamp && view.stamp >= scene.frames[2].timestamp,
          "snapshot leaked the probe or a pre-reset frame");
  const auto point = window.views.front().measured.front();
  scene.points[point.id].position.setZero();
  Check(point.position == window.views.front().measured.front().position,
        "snapshot followed a newer BA revision");
  Check(!CaptureSubmap({scene.frames, scene.points, scene.keyframes}, 5, 0.,
                       scheduled, 0)
             .stamp,
        "nonmetric snapshot");

  TemporalMatches matches;
  std::vector<MappingView> views;
  for (int i = 0; i < 5; ++i)
    views.push_back(
        {scene.frames[i].timestamp, scene.oc[i], scene.features[i], {}});
  const auto valid = TriangulatedTracks(*scene.camera, views, matches);
  Check(valid.size() >= 48 && matches.size() == 8,
        "missing cross-baseline matches");
  const auto first = views.front().stamp;
  views.erase(views.begin());
  for (auto& v : views) v.map_from_camera = scene.oc[2];
  Check(TriangulatedTracks(*scene.camera, views, matches).empty(),
        "old 3D geometry survived a degenerate BA revision");
  for (const auto& pair : matches)
    Check(pair.first.second != first && pair.first.first != first,
          "retained an expired descriptor pair");
}

void DominantLandmark() {
  Scene scene({});
  PlaceMap map;
  map.places.resize(2);
  submap::Problem local;
  submap::Alignment fit;
  for (int i = 0; i < 5; ++i)
    local.poses.push_back(
        {Matrix3::Identity(), Vector3(.35 * (i - 2), 0., 0.)});
  const auto add = [&](const Vector3& xyz) {
    const int id = int(local.tracks.size());
    map.points.push_back(xyz);
    submap::Track track{xyz, {}, .03, true};
    for (int i = 0; i < 5; ++i) {
      Eigen::Vector2d pixel;
      Check(scene.camera->project(xyz - local.poses[i].translation, pixel),
            "invisible test anchor");
      track.pixels.push_back({i, pixel});
    }
    local.tracks.push_back(std::move(track));
    fit.inliers.push_back({id, uint32_t(id), id % 2, 1., 31u});
  };
  for (int i = 0; i < 36; ++i)
    add(Vector3(6. * (i % 6 - 2.5), 4. * (i / 6 - 2.5), 32.));
  add(Vector3(0., 0., 2.4));
  fit.pose = {Matrix3::Identity(), Vector3::Zero()};
  SubmapStats stats;
  auto single = fit;
  Check(!submap::Adjust(local, map, *scene.camera, single, stats),
        "one nearby landmark made a distant facade look certain");
  if (std::string(stats.status) != "fragile")
    throw std::runtime_error(std::string("incorrect degeneracy check: ") +
                             stats.status + " sigma " +
                             std::to_string(stats.sigma));
  add(Vector3(-.45, .5, 2.6));
  add(Vector3(.55, -.45, 2.8));
  stats = {};
  Check(submap::Adjust(local, map, *scene.camera, fit, stats),
        "rejected independent near features");
}

void FusionBound() {
  Scene scene({});
  Fusion fusion(*scene.camera);
  // Eight held-out observations at long range share a small horizontal
  // bias. They verify two accurate 3D fits, but re-solving with only
  // those pixels should not displace the accepted camera by 6 cm.
  for (int i = 0; i < 2; ++i) {
    const CameraPose oc{Matrix3::Identity(), Vector3(i * .5, 0., 0.)};
    Fix fix;
    fix.submap = true;
    fix.inliers = 8;
    fix.cells = 6;
    fix.map_from_camera = oc;
    fix.position_sigma = .01;
    for (int j = 0; j < 8; ++j) {
      const Vector3 p{(j % 4 - 1.5) * 3., (j / 4 - .5) * 7., 21. + j % 3};
      const Vector3 shifted = p - oc.translation - Vector3(.065, 0., 0.);
      Eigen::Vector2d px;
      Check(scene.camera->project(shifted, px), "shifted projection");
      fix.pixels.push_back({p, px, shifted.normalized(), uint32_t(j), 0});
    }
    const int64_t stamp = scene.frames[i].timestamp;
    const auto ok = fusion.Observe({i, stamp, oc, fix});
    Check(ok == (i == 1), "cold L3 confirmation");
    const auto pose = fusion.Estimate(stamp, oc);
    if (ok)
      Check(pose.valid() &&
                (pose.map_from_body.translation - oc.translation).norm() < .05,
            "held-out pixels overrode the metric alignment");
  }
}

void Rejections() {
  for (auto option :
       {&Trial::stationary, &Trial::weak_motion, &Trial::drift,
        &Trial::wrong_holdout, &Trial::collapsed, &Trial::conflict,
        &Trial::reset, &Trial::projected, &Trial::duplicate, &Trial::no_history,
        &Trial::repeat, &Trial::strong}) {
    Trial t;
    t.*option = true;
    auto v = Scene(t).Run(t);
    if (t.strong) {
      Check(v.fix && v.fix->inliers == 43 && !v.l3.attempted, "changed L1");
      continue;
    }
    Check(!v.fix, "unsafe alignment accepted");
  }
}
}  // namespace

int main() try {
  Success({});
  Trial fish;
  fish.fisheye = true;
  Success(fish);
  fish.no_ba = true;
  Success(fish);
  Rejections();
  WeakCandidates();
  IncompleteTracks();
  SparseEvidence();
  LocalIdentities();
  ReferenceUncertainty();
  DirectPredecessors();
  SingleSidedRetrieval();
  FusionBound();
  DominantLandmark();
  SnapshotAndCache();
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
