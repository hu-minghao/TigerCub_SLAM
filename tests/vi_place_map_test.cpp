#include "../src/map/vi_place_map.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "../src/map/vi_map_session.h"

namespace fs = std::filesystem;
using namespace keyframe;
using namespace keyframe::prior;

namespace {
void Check(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}

template <class F>
void Reject(F action, const char* reason) {
  try {
    action();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(reason);
}

void TestFeatures(const fs::path& model, const fs::path& retrieval = {}) {
  FeatureExtractor extractor(model, retrieval);
  cv::Mat image(304, 421, CV_8U);
  cv::RNG(39).fill(image, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(image, image, {3, 3}, .7);
  cv::Mat mask(image.size(), CV_8U, cv::Scalar(255));
  mask.colRange(0, 140).setTo(0);
  const auto a = extractor.Extract(image, mask);
  const auto b = extractor.Extract(image, mask);
  Check(a.pixels.size() >= 30 && a.pixels.size() <= 900, "feature budget");
  Check(a.pixels.size() == static_cast<size_t>(a.descriptors.rows),
        "descriptor alignment");
  Check(a.descriptors.cols == (model.empty() ? 32 : 64), "descriptor size");
  Check((extractor.signature() == 0) == model.empty(), "descriptor family");
  Check((extractor.retrieval_signature() == 0) == retrieval.empty(),
        "retrieval signature");
  if (!retrieval.empty())
    Check(a.embedding.rows == 1 &&
              std::abs(cv::norm(a.embedding) - 1.) < .001 &&
              cv::norm(a.embedding, b.embedding) < .0001,
          "global descriptor normalization");
  Check(a.pixels == b.pixels && cv::norm(a.descriptors, b.descriptors) == 0.,
        "nonrepeatable feature extractor");
  for (const auto& pixel : a.pixels)
    Check(pixel.x >= 139.5 && pixel.x < image.cols && pixel.y >= 0 &&
              pixel.y < image.rows,
          "feature outside mask or extent");
  mask.setTo(0);
  Check(extractor.Extract(image, mask).pixels.empty(), "masked features");
  Check(
      extractor.Extract(cv::Mat::zeros(image.size(), CV_8U), {}).pixels.empty(),
      "uniform frame produced features");
}

PlaceMap Scene(bool learned = false, int count = 120) {
  PlaceMap map;
  map.revision = 1;
  map.signature = learned ? 934 : 0;
  cv::RNG rng(730);
  for (int i = 0; i < count; ++i)
    map.points.emplace_back(rng.uniform(-1.8, 1.8), rng.uniform(-1.4, 1.4),
                            rng.uniform(3., 6.));
  cv::Mat desc(count, learned ? 64 : 32, learned ? CV_32F : CV_8U);
  if (learned) {
    rng.fill(desc, cv::RNG::NORMAL, 0, 1);
    for (int i = 0; i < desc.rows; ++i) cv::normalize(desc.row(i), desc.row(i));
  } else {
    rng.fill(desc, cv::RNG::UNIFORM, 0, 256);
  }
  for (int f = 0; f < 4; ++f) {
    Place place;
    place.revision = map.revision;
    place.stamp = 1000000000 + 100000000 * f;
    place.map_from_camera.translation.x() = f * .13;
    place.descriptors = desc.clone();
    for (int i = 0; i < desc.rows; ++i) place.ids.push_back(i);
    map.places.push_back(std::move(place));
  }
  return map;
}

void TestArchive(const fs::path& dir, bool learned) {
  const fs::path file = dir / (learned ? "learned.vimap" : "binary.vimap");
  const fs::path prev = file.string() + ".prev";
  fs::remove(file);
  fs::remove(prev);
  auto map = Scene(learned);
  StoreMap(file, map, 0);
  const auto first = LoadMap(file);
  Check(first.revision == 1 && first.digest &&
            first.signature == map.signature && first.places.size() == 4 &&
            first.points == map.points &&
            first.places[1].ids == map.places[1].ids &&
            cv::norm(first.places[0].descriptors, map.places[0].descriptors) ==
                0.,
        "archive roundtrip");
  Reject([&] { StoreMap(file, map, 0); }, "clobber existing map on create");
  map.revision++;
  map.places[1].ids[2] = 999;
  Reject([&] { StoreMap(file, map, first.digest); },
         "invalid landmark index accepted");
  Check(LoadMap(file).digest == first.digest && !fs::exists(prev),
        "invalid save clobbered map");
  map.places[1].ids[2] = 2;
  auto revised = map.places.front();
  revised.revision = map.revision;
  map.places.push_back(revised);
  Reject(
      [&] {
        StoreMap(file, map, first.digest,
                 [] { throw std::runtime_error("cancel"); });
      },
      "commit ignored cancellation after readback");
  Check(LoadMap(file).digest == first.digest && !fs::exists(prev),
        "cancel replaced original");
  StoreMap(file, map, first.digest);
  Check(LoadMap(prev).digest == first.digest && LoadMap(file).revision == 2,
        "no valid rollback copy");
  Reject([&] { StoreMap(file, map, first.digest); },
         "concurrent update not detected");
  Check(LoadMap(prev).digest == first.digest, "stale writer replaced backup");
  auto next = map;
  next.revision = 3;
  const auto digest = LoadMap(file).digest;
  next.points.front().x() += 1.;
  Reject([&] { StoreMap(file, next, digest); },
         "moved a point of the first survey");
  next.points = map.points;
  const auto foreign = dir / (learned ? "other-learned.vimap" : "other.vimap");
  fs::remove(foreign);
  auto other = Scene(learned);
  other.places[0].stamp += 1;
  StoreMap(foreign, other, 0);
  fs::copy_file(foreign, prev, fs::copy_options::overwrite_existing);
  Reject([&] { StoreMap(file, next, digest); },
         "replaced unrelated .prev archive");
  Check(LoadMap(file).digest == digest &&
            LoadMap(prev).digest == LoadMap(foreign).digest,
        "backup conflict changed files");
  fs::remove(file);
  Reject([&] { StoreMap(file, first, 0); },
         "silently recreated a map with a stray backup");
  fs::rename(prev, file);
  const auto corrupt = dir / "corrupt.vimap";
  fs::copy_file(file, corrupt, fs::copy_options::overwrite_existing);
  std::fstream out(corrupt, std::ios::binary | std::ios::in | std::ios::out);
  out.seekp(26);
  out.put('\x7f');
  out.close();
  Reject([&] { LoadMap(corrupt); }, "corrupt map accepted");
  fs::resize_file(corrupt, 12);
  Reject([&] { LoadMap(corrupt); }, "truncated map accepted");
}

std::shared_ptr<const CameraModel> CameraForTest(bool fisheye) {
  return MakeCameraModel(
      {fisheye ? CameraProjection::kKannalaBrandt4 : CameraProjection::kPinhole,
       512,
       512,
       {260., 260., 256., 256.},
       fisheye ? std::vector<double>{.003, .0007, -.002, .0002}
               : std::vector<double>{}});
}
Features Observe(const PlaceMap& map, const CameraModel& camera,
                 const CameraPose& mc) {
  Features f;
  f.descriptors = map.places[0].descriptors.clone();
  const auto cm = Inverse(mc);
  for (const auto& p : map.points) {
    Eigen::Vector2d uv;
    Check(camera.project(cm.Transform(p), uv), "projection");
    f.pixels.emplace_back(uv.x(), uv.y());
  }
  return f;
}

void TestTriangulation(bool learned) {
  const auto camera = CameraForTest(learned);
  const auto scene = Scene(learned);
  std::vector<MappingView> views;
  for (const auto& v : scene.places) {
    auto f = Observe(scene, *camera, v.map_from_camera);
    for (int i = 0; i < 12; ++i) f.pixels[i].y += views.size() * 17.;
    views.push_back({v.stamp, v.map_from_camera, std::move(f), {}});
  }
  auto built = Triangulate(*camera, views, scene.signature, 1);
  Check(built.places.size() == 4 && built.points.size() == 108,
        "multiview triangulation accepted moving features or lost static ones");
  for (const auto& place : built.places)
    Check(place.pixels.size() == place.ids.size() &&
              place.image_size == cv::Size(512, 512),
          "missing measured reference coordinates");
  for (const auto& p : built.points) {
    double error = 999.;
    for (const auto& gt : scene.points)
      error = std::min(error, (gt - p).norm());
    Check(error < .001, "wrong triangulation");
  }
  for (auto& view : views) view.map_from_camera = {};
  Check(Triangulate(*camera, views, scene.signature, 1).points.empty(),
        "zero baseline depth");
}

void TestGlobalRetrieval(const fs::path& dir) {
  auto map = Scene(true);
  const auto cam = CameraForTest(true);
  map.retrieval_signature = 31;
  for (size_t i = 0; i < map.places.size(); ++i) {
    auto& p = map.places[i];
    p.pixels = Observe(map, *cam, p.map_from_camera).pixels;
    p.image_size = {cam->width(), cam->height()};
    p.embedding = cv::Mat::zeros(1, 64, CV_32F);
    p.embedding.at<float>(0, i) = 1.;
  }
  auto path = dir / "global.vimap";
  fs::remove(path);
  StoreMap(path, map, 0);
  const auto db = LoadMap(path);
  Check(db.places[0].pixels == map.places[0].pixels &&
            db.places[1].image_size == map.places[1].image_size,
        "archived observations shifted");
  auto invalid = map;
  invalid.places[1].pixels.pop_back();
  Reject([&] { StoreMap(dir / "invalid.vimap", invalid, 0); },
         "mismatched pixels and descriptors");
  Check(db.retrieval_signature == 31 &&
            cv::norm(db.places[2].embedding, map.places[2].embedding) == 0.,
        "global archive roundtrip");
  CameraPose vantage;
  vantage.translation.z() =
      1.25;  // Populate more than the four central grid cells.
  auto query = Observe(map, *cam, vantage);
  PlaceIndex track(db);
  CameraPose predicted = vantage;
  predicted.translation.x() += .05;
  const auto guided = track.Track(*cam, query, Matrix3::Identity(), predicted);
  Check(guided.fix && guided.fix->inliers > 100 &&
            (guided.fix->map_from_camera.translation - vantage.translation)
                    .norm() < .001 &&
            guided.global_reference == -1,
        "local projection cannot bypass image retrieval");
  auto sparse = db;
  // The geometrically closest view and its first neighbor have no common
  // features. Only view 2 actually contributes pixels for this exposure.
  for (int i : {0, 1, 3})
    sparse.places[i].descriptors = cv::Mat(-db.places[i].descriptors);
  PlaceIndex sparse_index(sparse);
  const auto supported =
      sparse_index.Track(*cam, query, Matrix3::Identity(), predicted);
  Check(supported.fix && supported.fix->reference == 2,
        "projected reference has no supporting measurements");
  query.embedding = sparse.places.front().embedding;
  const auto cold = sparse_index.Search(*cam, query, Matrix3::Identity());
  Check(cold.fix && cold.fix->reference == 2,
        "retrieval rank counted as observing reference");
  predicted.translation.x() += 10.;
  Check(!track.Track(*cam, query, Matrix3::Identity(), predicted).fix,
        "prior alone resurrected tracking");
  auto wrong = query;
  std::reverse(wrong.pixels.begin(), wrong.pixels.end());
  Check(!track.Track(*cam, wrong, Matrix3::Identity(), vantage).fix,
        "projection accepted pixels which disagree with descriptors");
  query.embedding = map.places[2].embedding;
  PlaceIndex index(db);
  const auto v = index.Search(*cam, query, Matrix3::Identity());
  Check(v.global_reference == 2 && v.global_score > .99,
        "missing image retrieval");
  Check(v.matches >= 110, "missing map associations after retrieval");
  Check(v.fix && v.fix->map_from_camera.translation.isApprox(
                     vantage.translation, 1.e-5),
        "missing geometric verification after retrieval");
  // Look-alike images with poor geometry must not evict the local shortlist.
  auto decoys = db;
  decoys.places.clear();
  for (int i = 0; i < 10; ++i) {
    auto place = db.places[0];
    place.embedding = cv::Mat(1, 64, CV_32F, cv::Scalar(0));
    place.embedding.at<float>(0, 2) = .09f * i;
    place.embedding.at<float>(0, 1) = std::sqrt(1. - .09 * .09 * i * i);
    if (i != 5) {
      place.descriptors = cv::Mat(120, 64, CV_32F, cv::Scalar(0));
      for (auto& id : place.ids) {
        id = decoys.points.size();
        decoys.points.emplace_back(0., 0., 1.);
      }
    }
    decoys.places.push_back(std::move(place));
  }
  const auto rescued =
      PlaceIndex(decoys).Search(*cam, query, Matrix3::Identity());
  Check(rescued.fix && rescued.fix->reference == 5,
        "global shortlist crowded out local evidence");
  query.descriptors.setTo(0.);
  const auto fake = index.Search(*cam, query, Matrix3::Identity());
  Check(!fake.fix && fake.global_reference == 2,
        "global similarity alone generated a pose");
  query.embedding = cv::Mat::ones(1, 32, CV_32F);
  Reject([&] { index.Search(*cam, query, Matrix3::Identity()); },
         "mixed embedding dimensions");
  auto update = map;
  update.revision = 2;
  update.retrieval_signature = 32;
  Check(!Merge(map, update), "mixed embedding models");
}

void TestLighterGlue(const fs::path& model) {
  LighterGlue matcher(model);
  auto scene = Scene(true);
  const auto camera = CameraForTest(true);
  auto& place = scene.places[0];
  auto query = Observe(scene, *camera, place.map_from_camera);
  // Row numbers differ between query and reference and some points have
  // no match. An ONNX output row must be mapped back to the correct landmark.
  place.image_size = {512, 512};
  place.pixels = query.pixels;
  std::reverse(place.pixels.begin(), place.pixels.end());
  std::reverse(place.ids.begin(), place.ids.end());
  cv::Mat reversed;
  cv::flip(place.descriptors, reversed, 0);
  place.descriptors = reversed;
  query.pixels.resize(70);
  query.descriptors = query.descriptors.rowRange(0, 70);
  const auto matches = matcher.Match(*camera, query, scene, place);
  int correct = 0;
  for (const auto& m : matches)
    if (place.ids.at(m.trainIdx) == uint32_t(m.queryIdx)) ++correct;
  Check(correct >= 40 && correct * 10 >= int(matches.size()) * 9,
        "learned correspondence row mapping");
  // Keep support outside the detector's first 384 rows. The model sees
  // compact input rows, but geometry must get original query indices.
  Features padded;
  cv::RNG rng(29);
  constexpr int padding = 384;
  padded.descriptors.create(padding, 64, CV_32F);
  rng.fill(padded.descriptors, cv::RNG::UNIFORM, -1.f, 1.f);
  for (int i = 0; i < padding; ++i) {
    cv::normalize(padded.descriptors.row(i), padded.descriptors.row(i));
    padded.pixels.emplace_back(rng.uniform(1.f, 510.f),
                               rng.uniform(1.f, 510.f));
  }
  const auto absent =
      PlaceIndex(scene).Search(*camera, padded, Matrix3::Identity(), {},
                               &matcher, nullptr, RecoveryMode::kFast);
  Check(!absent.fix && absent.learned_pairs == 3, "fast recovery budget");
  // Use a full set of known correspondences to isolate row mapping from
  // the network's willingness to accept simulated outliers.
  auto dense = Scene(true, padding);
  auto& reference = dense.places.front();
  const auto visible = Observe(dense, *camera, reference.map_from_camera);
  reference.pixels = visible.pixels;
  reference.image_size = {512, 512};
  padded.pixels.insert(padded.pixels.end(), visible.pixels.begin(),
                       visible.pixels.end());
  padded.descriptors.push_back(visible.descriptors);
  const auto fast =
      matcher.Match(*camera, padded, dense, reference, RecoveryMode::kFast);
  int mapped = 0;
  for (const auto& m : fast)
    if (m.queryIdx >= padding &&
        reference.ids.at(m.trainIdx) == uint32_t(m.queryIdx - padding))
      ++mapped;
  Check(mapped >= 350 && mapped == int(fast.size()),
        "fast recovery dropped weak detector rows or changed their indices");
  place.pixels.clear();
  place.image_size = {};
  Check(matcher.Match(*camera, query, scene, place).size() >= 40,
        "missing legacy map recovery");

  // A query looking between two reference directions can see only part of
  // each view. Neither alone supplies 14 points. Do not spend an extra model
  // invocation, and do not count a repeated query pixel or landmark twice.
  auto split = Scene(true);
  // Spread the small set across the image rather than only the central
  // four cells, which would correctly fail the distribution test.
  for (auto& point : split.points) point.head<2>() *= 1.8;
  const CameraPose truth;
  const auto all = Observe(split, *camera, truth);
  Features combined;
  split.points.resize(40);
  for (int i = 0; i < 4; ++i) {
    auto& view = split.places[i];
    const int start = 20 * (i % 2);
    view.ids.assign(20, 0);
    std::iota(view.ids.begin(), view.ids.end(), start);
    view.descriptors = all.descriptors.rowRange(start, start + 20).clone();
    if (i >= 2) continue;
    for (int j = start; j < start + 13; ++j) {
      combined.pixels.push_back(all.pixels[j]);
      combined.descriptors.push_back(all.descriptors.row(j));
    }
  }
  const auto search = [&] {
    return PlaceIndex(split).Search(*camera, combined, Matrix3::Identity(), {},
                                    &matcher);
  };
  const auto recovered = search();
  Check(recovered.learned_pairs == 2 && recovered.fix &&
            recovered.fix->joint_recovery && recovered.fix->inliers >= 14 &&
            recovered.fix->map_from_camera.translation.norm() < 1.e-4,
        "complementary learned matches did not recover the camera pose");
  std::swap(split.places[1], split.places[2]);
  Check(!search().fix, "duplicate matches counted as complementary support");
  std::swap(split.places[1], split.places[2]);
  // The same pixel geometry at a larger distance still matches visually,
  // but the translation standard deviation scales with the scene.
  const double scale = .12 / recovered.fix->position_sigma;
  for (auto& p : split.points) p *= scale;
  for (auto& view : split.places) view.map_from_camera.translation *= scale;
  Check(!search().fix, "weak far-field pairs authorized a joint rescue");
}

void TestSearch(bool learned) {
  auto scene = Scene(learned);
  const auto camera = CameraForTest(learned);
  CameraPose truth;
  truth.translation = {.22, -.24, .04};
  truth.rotation = Eigen::AngleAxisd(.52, Vector3::UnitZ()) *
                   Eigen::AngleAxisd(.09, Vector3::UnitY());
  const Matrix3 local =
      Eigen::AngleAxisd(-1.36, Vector3::UnitZ()) * truth.rotation;
  auto query = Observe(scene, *camera, truth);
  for (int i = 0; i < 40; ++i) query.pixels[i].x += 120;
  const auto original = scene.places;
  // The actual scene is at the beginning of a long database, far from the
  // most recent 20 places. Query timestamps are not inputs to Search.
  cv::RNG random(79);
  for (int i = 0; i < 32; ++i) {
    auto other = original[i % 4];
    other.stamp += (i + 1) * 1000000000LL;
    other.descriptors = other.descriptors.clone();
    random.fill(other.descriptors, cv::RNG::UNIFORM, 0, learned ? 1 : 256);
    if (learned)
      for (int j = 0; j < other.descriptors.rows; ++j)
        cv::normalize(other.descriptors.row(j), other.descriptors.row(j));
    scene.places.push_back(std::move(other));
  }
  PlaceIndex index(scene);
  const auto hit = index.Search(*camera, query, local);
  Check(hit.fix && hit.fix->inliers >= 75 &&
            (hit.fix->map_from_camera.translation - truth.translation).norm() <
                .001 &&
            (hit.fix->map_from_camera.rotation - truth.rotation).norm() < .001,
        "cross-session retrieval or robust bearing pose");
  Check(!index.Search(*camera, {}, local).fix, "empty query");
  Check(!index
             .Search(*camera, query,
                     Eigen::AngleAxisd(.29, Vector3::UnitX()) * local)
             .fix,
        "accepted wrong gravity");
  auto twins = Scene(learned);
  for (const auto& p : scene.points)
    twins.points.push_back(p + Vector3(12, 0, 0));
  for (auto other : original) {
    other.stamp += 3000000000LL;
    other.map_from_camera.translation.x() += 12;
    for (auto& id : other.ids) id += scene.points.size();
    twins.places.push_back(std::move(other));
  }
  const auto ambiguous = PlaceIndex(twins).Search(*camera, query, local);
  Check(!ambiguous.fix && ambiguous.ambiguous, "ambiguous duplicate locations");
  // A smaller, independently well-constrained region can still explain the
  // exposure. More observations of the first room do not determine the floor.
  for (size_t i = 4; i < twins.places.size(); ++i) {
    auto& place = twins.places[i];
    place.descriptors = place.descriptors.rowRange(40, 80);
    place.ids =
        std::vector<uint32_t>(place.ids.begin() + 40, place.ids.begin() + 80);
  }
  const auto fewer = PlaceIndex(twins).Search(*camera, query, local);
  Check(!fewer.fix && fewer.ambiguous, "ignored a strong smaller alternative");
  Check(fewer.alternatives.has_value(), "lost competing gravity poses");
  AmbiguityGuard guard;
  const PlaceIndex repeated(twins);
  const CameraPose oc{local, Heading(-1.36) * truth.translation};
  auto conflict = fewer;
  guard.Check(repeated, *camera, query, 1, 1000000000, oc, conflict);
  Check(guard.active(1) && !guard.active(2), "ambiguity crossed segments");
  // A later shortlist missed the other room. Independently project into it
  // using the two competing transforms from the previous observation.
  auto misleading = hit;
  guard.Check(repeated, *camera, query, 1, 1300000000, oc, misleading);
  Check(misleading.alternative_tested && misleading.alternative_found &&
            misleading.ambiguous && !misleading.fix,
        "ranking resolved an indistinguishable room");
  // Even strong, stationary images cannot erase that evidence.
  for (int i = 0; i < 4; ++i) {
    auto unavailable = hit;
    guard.Check(index, *camera, query, 1, 1500000000 + i * 150000000LL, oc,
                unavailable);
    Check(!unavailable.fix && unavailable.awaiting_unique,
          "static confirmation defeated competing room");
  }
  auto changed = truth;
  changed.translation.x() += .3;
  const auto fresh = Observe(scene, *camera, changed);
  auto clear = index.Search(*camera, fresh, local);
  guard.Check(index, *camera, fresh, 1, 2200000000LL,
              {local, Heading(-1.36) * changed.translation}, clear);
  Check(!clear.fix && guard.active(1),
        "missing coverage counted against a rival");
  auto distinctive = twins;
  for (size_t i = 4; i < distinctive.places.size(); ++i) {
    // Here the other room has real, visible geometry at the predicted
    // location, but different appearance, including after translation.
    auto& v = distinctive.places[i];
    v.descriptors = scene.places[i].descriptors;
    v.ids.clear();
    for (size_t id = 0; id < scene.points.size(); ++id)
      v.ids.push_back(id + scene.points.size());
  }
  PlaceIndex covered(distinctive);
  // An ambiguous candidate-map exposure may only abstain when two
  // independent views on opposite sides verify the same motion. Neither
  // the expected pose nor a gap in coverage can decide between replicas.
  auto earlier = truth;
  earlier.translation.x() -= .23;
  const auto witness = [&](const CameraPose& pose) {
    return CheckView{{local, Heading(-1.36) * pose.translation},
                     pose,
                     Observe(scene, *camera, pose)};
  };
  const auto left = witness(earlier), right = witness(changed);
  auto review = [&](PlaceIndex& map, const CheckView& a, const CheckView& b,
                    const CameraPose& expected) {
    return IsolatedAmbiguity(map, *camera, fewer, oc, expected, a, b);
  };
  Check(review(covered, left, right, truth), "bracketed ambiguity");
  auto many = fewer;
  many.additional_rival = true;
  Check(!IsolatedAmbiguity(covered, *camera, many, oc, truth, left, right),
        "third rival ignored in review");
  Check(!review(covered, left, left, truth), "same view used twice");
  Check(!review(covered, witness(truth), right, truth), "no baseline");
  auto blank = right;
  blank.features = {};
  Check(!review(covered, left, blank, truth), "one-sided verification");
  auto wrong = truth;
  wrong.translation.x() += 12;
  Check(!review(covered, left, right, wrong), "wrong central pose");
  auto inconsistent = right;
  inconsistent.expected.translation.x() += 12;
  Check(!review(covered, left, inconsistent, truth), "wrong side pose");
  Check(!review(index, left, right, truth), "missing competitor coverage");
  PlaceIndex duplicate(twins);
  Check(!review(duplicate, left, right, truth), "ambiguous surroundings");
  // Two corridors have the same repeated windows. The second place
  // matches ten points per view, but not the same ten across views.
  auto corridor = distinctive;
  for (size_t k = 4; k < corridor.places.size(); ++k) {
    auto& descriptors = corridor.places[k].descriptors;
    descriptors = descriptors.clone();
    scene.places[0].descriptors.rowRange(0, 30).copyTo(
        descriptors.rowRange(0, 30));
  }
  PlaceIndex corridor_index(corridor);
  enum class Scenario {
    kTracking,
    kCold,
    kRepetitive,
    kStill,
    kGap,
    kSwitch,
    kUncovered,
    kThirdPlace,
    kAmbiguous,
    kReset
  };
  const auto recover = [&](Scenario test) {
    AmbiguityGuard history;
    auto start = test == Scenario::kThirdPlace ? many : fewer;
    history.Check(corridor_index, *camera, query, 4, 1000000000, oc, start,
                  test != Scenario::kCold ? std::optional<CameraPose>(truth)
                                          : std::nullopt);
    Check(history.checking_tracks(4) ==
              (test != Scenario::kCold && test != Scenario::kThirdPlace),
          "incorrectly armed continuity check");
    Check(start.ambiguous && !start.fix,
          "history admitted a multi-valued pose");
    for (int k = 0; k < 3; ++k) {
      auto pose = truth;
      if (test != Scenario::kStill) pose.translation.x() += .13 * (k + 1);
      auto f = Observe(scene, *camera, pose);
      for (int j = 0; j < 30; ++j)
        if (j / 10 != (test == Scenario::kRepetitive ? 0 : k))
          f.pixels[j].x += 130;
      auto measured = corridor_index.Search(*camera, f, local);
      Check(measured.fix && measured.fix->Strong(),
            "fixture lost a unique side");
      if (test == Scenario::kSwitch && k == 1)
        measured.fix->map_from_camera.translation.x() += 12;
      const CameraPose here{local, Heading(-1.36) * pose.translation};
      const auto& visible = test == Scenario::kUncovered   ? index
                            : test == Scenario::kAmbiguous ? duplicate
                                                           : corridor_index;
      const bool reset = test == Scenario::kReset && k == 1;
      history.Check(visible, *camera, f, reset ? 5 : 4,
                    1300000000LL + k * 300000000LL +
                        (test == Scenario::kGap && k > 0 ? 1800000000LL : 0),
                    here, measured);
      if (reset) {
        Check(!history.active(5) && !measured.alternative_tested,
              "old track crossed reset");
        return measured.covisibility_resolved;
      }
      Check(measured.alternative_tested, "rival not tested");
      if (k < 2) Check(!measured.fix, "released before three subsequent views");
      if (k == 2)
        return measured.fix && measured.covisibility_resolved &&
               !history.active(4);
    }
    return false;
  };
  Check(recover(Scenario::kTracking), "lost tracked corridor");
  Check(!recover(Scenario::kCold), "used continuity at cold start");
  Check(!recover(Scenario::kRepetitive), "ignored rival's repeated IDs");
  Check(!recover(Scenario::kStill), "stationary observations broke a tie");
  Check(!recover(Scenario::kGap), "long observation gap broke a tie");
  Check(!recover(Scenario::kSwitch), "recovery switched locations");
  Check(!recover(Scenario::kUncovered), "missing coverage broke a tie");
  Check(!recover(Scenario::kThirdPlace), "third place ignored");
  Check(!recover(Scenario::kAmbiguous), "rival also explained observations");
  Check(!recover(Scenario::kReset), "old track used after segment reset");
  for (int i = 0; i < 4; ++i) {
    auto view = hit;
    guard.Check(covered, *camera, query, 1, 2500000000LL + i * 200000000LL, oc,
                view);
    Check(!view.fix && view.awaiting_unique, "stationary query broke a tie");
  }
  clear = index.Search(*camera, fresh, local);
  guard.Check(covered, *camera, fresh, 1, 3500000000LL,
              {local, Heading(-1.36) * changed.translation}, clear);
  Check(clear.fix && !guard.active(1), "new distinctive view did not recover");
  guard.Check(repeated, *camera, query, 1, 3600000000LL, oc, conflict);
  auto next = hit;
  guard.Check(index, *camera, query, 2, 3700000000LL, oc, next);
  Check(next.fix && !next.alternative_tested && !guard.active(1),
        "new odometer inherited previous hypotheses");
}

void TestSequence(bool fisheye) {
  const auto camera = CameraForTest(fisheye);
  const CameraPose mo{Heading(1.72), Vector3(-2., .5, .16)};
  const Matrix3 forward =
      Eigen::AngleAxisd(1.47, Vector3::UnitX()).toRotationMatrix();
  std::vector<Vector3> points;
  cv::RNG rng(438);
  for (int i = 0; i < 150; ++i) {
    const double z = rng.uniform(4., 10.);
    points.push_back(
        mo.Transform(forward * Vector3(z * rng.uniform(-.72, .72),
                                       z * rng.uniform(-.57, .57), z)));
  }
  const auto observe = [&](SequenceRecovery& seq, int frame, bool wrong = false,
                           bool still = false, uint64_t segment = 1,
                           int band = 0, Verification* result = nullptr) {
    const CameraPose oc{forward, Vector3(still ? 0. : .18 * frame, 0., 0.)};
    const auto cm = Inverse(Compose(mo, oc));
    std::vector<Correspondence> pixels;
    for (size_t i = 0; i < points.size(); ++i) {
      Eigen::Vector2d pixel;
      Vector3 landmark = points[i];
      if (band) {
        Vector3 delta = cm.Transform(landmark);
        delta.y() =
            delta.z() * (.21 + (band == 1 ? .17 : .008) * std::sin(1.57 * i));
        landmark = Inverse(cm).Transform(delta);
      }
      if (!camera->project(cm.Transform(landmark), pixel)) continue;
      pixel.x() += rng.gaussian(.3);
      pixel.y() += rng.gaussian(.3);
      if (wrong || (i + frame) % 3 == 1) pixel.x() += 100;
      Vector3 ray;
      if (!camera->unproject(pixel, ray)) continue;
      pixels.push_back({landmark, pixel, oc.rotation * ray.normalized(),
                        static_cast<uint32_t>(i), int(i % 4)});
    }
    if (result) {
      seq.Resolve(*camera, segment, 500000000LL * frame, oc, std::move(pixels),
                  *result);
      return result->fix;
    }
    return seq.Observe(*camera, segment, 500000000LL * frame, oc,
                       std::move(pixels));
  };
  SequenceRecovery good, bad, stationary, reset;
  for (int i = 0; i < 4; ++i) {
    Check(!observe(good, i), "sequence accepted before held-out exposure");
    observe(bad, i);
    observe(stationary, i, false, true);
    observe(reset, i);
  }
  const auto hit = observe(good, 4);
  Check(
      hit && hit->sequence && hit->inliers > 40 &&
          (hit->map_from_camera.translation - mo.Transform(Vector3(.72, 0, 0)))
                  .norm() < .025,
      "sequence failed to recover relative motion");
  Check(!observe(bad, 4, true), "training poses hid contradictory new image");
  Check(!observe(stationary, 4, false, true),
        "stationary samples manufactured a baseline");
  Check(!observe(reset, 4, false, false, 2),
        "sequence bridged an odometry reset");
  Check(!observe(good, 14), "sequence bridged a long gap");

  // A weak single-frame estimate cannot discard the multi-exposure evidence.
  SequenceRecovery trained;
  for (int i = 0; i < 4; ++i) {
    Verification weak;
    weak.fix.emplace();
    weak.fix->position_sigma = .11;
    observe(trained, i, false, false, 1, 0, &weak);
  }
  auto narrow = trained, line = trained, inconsistent = trained;
  Verification direct;
  direct.fix = hit;
  direct.fix->sequence = false;
  direct.fix->position_sigma = .11;
  auto conflict = direct;
  conflict.fix->map_from_camera.translation.x() += 2.;
  const auto consensus = observe(trained, 4, false, false, 1, 0, &direct);
  Check(consensus && consensus->sequence && !direct.ambiguous,
        "weak single-view fit interrupted sequence recovery");
  Check(!observe(inconsistent, 4, false, false, 1, 0, &conflict) &&
            conflict.ambiguous,
        "contradictory single-view and held-out estimates accepted");
  const auto strip = observe(narrow, 4, false, false, 1, 1);
  Check(strip && strip->cells == 4,
        "grid alignment hid a wide, well-conditioned support");
  Check(!observe(line, 4, false, false, 1, 2),
        "collinear test pixels accepted");
}

void TestFusion() {
  const auto camera = CameraForTest(true);
  const auto map = Scene(true);
  PlaceIndex index(map);
  Fusion fusion(*camera);
  const CameraPose mo{Heading(1.47), Vector3(3., -4., .5)};
  const auto hit = [&](int frame, double offset = 0.) {
    CameraPose mc{Matrix3::Identity(), Vector3(frame * .021, .02, .13)};
    const auto oc = Compose(Inverse(mo), mc);
    const auto query = Observe(map, *camera, mc);
    auto result = index.Search(*camera, query, oc.rotation);
    Check(result.fix.has_value(), "fixture could not localize");
    result.fix->map_from_camera.translation.x() += offset;
    return Anchor{frame, frame * 100000000LL, oc, *result.fix};
  };
  const auto first = hit(1), second = hit(4);
  Check(!fusion.Observe(first) && !fusion.Observe(first),
        "single exposure locked twice");
  Check(!fusion.Estimate(first.stamp, first.odom_from_camera).valid(),
        "one-frame lock");
  Check(fusion.Observe(second), "consistent pair did not lock");
  const CameraPose now{Heading(-.8), second.odom_from_camera.translation +
                                         Vector3(.12, .07, 0.)};
  auto pose = fusion.Estimate(second.stamp + 200000000, now);
  Check(pose.valid() &&
            (pose.map_from_body.translation - mo.Transform(now.translation))
                    .norm() < .001 &&
            (pose.map_from_body.rotation - mo.rotation * now.rotation).norm() <
                .001,
        "latency compensation used current odom in an old camera constraint");
  Check(!fusion.Observe(hit(7, 5.)), "implausible position innovation");
  Check(fusion.Estimate(1500000000, now).coasting(),
        "unobserved pose labeled measured");
  Check(!fusion.Estimate(5000000000, now).valid(), "unbounded propagation");
  Check(!fusion.Observe(hit(51)),
        "after expiry a new single measurement relocked");
  Check(fusion.Observe(hit(54)), "missing reacquisition after expiry");
  Check(fusion.confirmed().size() == 4, "outlier inserted into commit set");
  fusion.ResetSegment();
  Check(!fusion.Estimate(5500000000, now).valid(),
        "stale transform across VI restart");
  Check(fusion.confirmed().empty(), "registration spanned a VI reset");
  Check(fusion.total_confirmed() == 4,
        "reset erased earlier map confirmations");
  Check(!fusion.Observe(first) && fusion.Observe(second) &&
            fusion.confirmed().size() == 2 && fusion.total_confirmed() == 6,
        "new VI segment mixed active and cumulative map confirmations");
  // A displaced start must remain local until a new independent consensus.
  Fusion interrupted(*camera);
  Check(!interrupted.Observe(first), "initial conflict setup");
  interrupted.CancelPending();
  Check(!interrupted.Observe(second) && interrupted.Observe(hit(7)),
        "joined confirmations across a conflict");
  Fusion slow(*camera, 1000000000);
  Check(!slow.Observe(first) && slow.Observe(hit(12)), "1 Hz cold start");
  Check(slow.Estimate(2350000000, now).state == PriorMapPose::State::kTracking,
        "healthy 1 Hz localization labeled stale");
  Check(slow.Estimate(2900000000, now).coasting(),
        "missed low rate measurement");
  Check(!slow.Estimate(5000000000, now).valid(), "low rate extended expiry");
  Check(!slow.Observe(hit(52, 5.)) && !slow.Estimate(5300000000, now).valid(),
        "localized on an isolated alias after a gap");
  Check(!slow.Observe(hit(62)) && slow.Observe(hit(72)) &&
            slow.Estimate(7250000000, now).epoch == 2,
        "recovery on entering known space");
}

void TestWeakCorrection() {
  const auto camera = CameraForTest(true);
  const auto map = Scene(true);
  PlaceIndex index(map);
  const auto observe = [&](int frame, double offset, double sigma) {
    const CameraPose oc{Matrix3::Identity(), Vector3(.04 * frame, 0., 0.)};
    auto mc = oc;
    mc.translation.y() += offset;
    const auto view = Observe(map, *camera, mc);
    auto hit = index.Search(*camera, view, oc.rotation);
    Check(hit.fix.has_value(), "weak-correction fixture");
    hit.fix->position_sigma = sigma;
    return Anchor{frame, frame * 100000000LL, oc, *hit.fix};
  };
  Fusion track(*camera);
  const auto lock = [&] {
    Check(!track.Observe(observe(1, 0., .008)) &&
              track.Observe(observe(4, 0., .008)),
          "weak-correction initial lock");
  };
  Check(!track.Observe(observe(1, 0., .12)) &&
            !track.Observe(observe(4, 0., .11)),
        "two poorly conditioned positions established an absolute lock");
  Check(track.Observe(observe(7, 0., .04)),
        "well-conditioned observation did not resolve a weak start");
  track.ResetSegment();
  lock();
  Check(track.Observe(observe(7, .06, .035)),
        "small compatible correction was needlessly deferred");
  track.ResetSegment();
  lock();
  const auto weak = observe(8, .10, .05);
  Check(!track.Observe(weak), "weak displacement moved a locked transform");
  const auto kept = track.Estimate(weak.stamp, weak.odom_from_camera);
  Check(kept.valid() && kept.last_constraint_ns == 400000000 &&
            std::abs(kept.map_from_body.translation.y()) < 1.e-4 &&
            track.confirmed().size() == 2,
        "unconfirmed observation renewed the prior");
  Check(!track.Observe(observe(9, .10, .05)) &&
            track.Observe(observe(11, .10, .05)),
        "coherent weak observations did not confirm");
  Check(track.confirmed().size() == 3, "pending evidence became a graph edge");
  track.ResetSegment();
  lock();
  Check(!track.Observe(weak) && track.Observe(observe(12, 0., .008)),
        "strong geometry did not clear an unconfirmed correction");
  Check(!track.Observe(observe(15, .10, .05)),
        "discarded correction survived a contradicting observation");
  track.ResetSegment();
  lock();
  Check(!track.Observe(observe(18, .10, .05)),
        "pending correction spanned an odometry reset");
}

void TestChangingAlignment() {
  // Controlled local scale drift. A stale rigid average used to reject the
  // next high-quality observation even though adjacent views agreed.
  const auto camera = CameraForTest(true);
  const auto map = Scene(true);
  const CameraPose mo{Heading(.43), Vector3(8., -2., .7)};
  PlaceIndex index(map);
  Fusion fusion(*camera);
  for (int i = 0; i <= 14; ++i) {
    const CameraPose mc{Matrix3::Identity(), Vector3(.15 * i - .8, .02, 1.20)};
    const CameraPose oc = Compose(
        Inverse(mo), {mc.rotation, mc.translation - Vector3(.05 * i, 0., 0.)});
    const auto result =
        index.Search(*camera, Observe(map, *camera, mc), oc.rotation);
    Check(result.fix && result.fix->inliers > 60, "invalid drift fixture");
    const int64_t stamp = (i + 1) * 250000000LL;
    const bool accepted = fusion.Observe({i, stamp, oc, *result.fix});
    if (!i) continue;
    Check(accepted, "stale motion rejected a persistent measured map track");
    const auto state = fusion.Estimate(stamp, oc);
    Check(state.valid() && state.epoch == 1 &&
              (state.map_from_body.translation - mc.translation).norm() < .065,
          "stale rigid alignment lagged recent high-quality observations");
  }
  Check(fusion.confirmed().size() == 15,
        "adaptive fit lost historical graph support");
}

void TestSharedPointCorrection() {
  const auto camera = CameraForTest(true);
  auto map = Scene(true);
  // Use near, well-spread landmarks so the synthetic motion has tight
  // independent depth support.
  for (auto& point : map.points) {
    point.head<2>() *= 1.85;
    point *= .72;
  }
  PlaceIndex index(map);
  const auto anchor = [&](int n, double correction) {
    CameraPose oc{Heading(.02 * n), Vector3(.18 * n - .3, 0., .1)};
    auto mc = oc;
    mc.translation.y() += correction;
    const auto view = Observe(map, *camera, mc);
    const auto hit = index.Search(*camera, view, oc.rotation);
    Check(hit.fix && hit.fix->Strong(), "strong repeated point fixture");
    return Anchor{n, n * 1000000000LL, oc, *hit.fix};
  };
  Fusion track(*camera, 1000000000);
  const auto lock = [&] {
    track.ResetSegment();
    Check(!track.Observe(anchor(1, 0.)) && track.Observe(anchor(2, 0.)),
          "repeated point lock");
  };
  lock();
  const auto displaced = anchor(3, .18);
  Check(track.Observe(displaced),
        "lost dense measured map after odometer drift");
  const auto resumed =
      track.Estimate(displaced.stamp, displaced.odom_from_camera);
  Check(resumed.valid() && resumed.epoch == 1 &&
            (resumed.map_from_body.translation -
             displaced.fix.map_from_camera.translation)
                    .norm() < .005 &&
            track.confirmed().size() == 3 && track.linked_corrections() == 1,
        "shared landmarks retained stale local fit");
  Check(track.Observe(anchor(4, .36)), "linked correction was not sustained");
  lock();
  auto unknown = displaced;
  for (auto& p : unknown.fix.pixels) p.landmark += 1000;
  Check(!track.Observe(unknown), "disjoint labels changed motion gate");
  lock();
  auto shifted = anchor(3, 0.);
  shifted.fix.map_from_camera.translation.y() += .18;
  Check(!track.Observe(shifted),
        "unsupported pose contradicted measured pixels");
  lock();
  auto sparse = displaced;
  sparse.fix.pixels.resize(8);
  Check(!track.Observe(sparse), "weak common support changed motion gate");
  lock();
  auto duplicate = sparse;
  const auto copied = duplicate.fix.pixels;
  for (int i = 0; i < 10; ++i)
    duplicate.fix.pixels.insert(duplicate.fix.pixels.end(), copied.begin(),
                                copied.end());
  Check(!track.Observe(duplicate), "duplicate IDs boosted pixel support");
  lock();
  auto old = displaced;
  old.stamp += 900000000LL;
  Check(!track.Observe(old), "widely separated exposures bypassed the gate");
  lock();
  auto stationary = anchor(2, .18);
  stationary.stamp = displaced.stamp;
  Check(!track.Observe(stationary), "static measurement changed motion gate");
  lock();
  auto distant = displaced;
  distant.fix.position_sigma = .08;
  Check(!track.Observe(distant), "weak translation changed motion gate");
  lock();
  Check(!track.Observe(anchor(3, .35)) && track.confirmed().size() == 2,
        "large position jump passed linked gate");
}

void TestRegistration() {
  std::vector<StereoFrame> frames;
  std::vector<Anchor> observations;
  const CameraPose mu{Heading(-.79), Vector3(2., -1., .12)};
  for (int i = 0; i < 12; ++i) {
    StereoFrame f;
    f.timestamp = i * 300000000LL;
    f.id = i;
    const CameraPose uc{Heading(i * .13), Vector3(i * .22, .1 * i, 0.)};
    f.pose = Inverse(uc);
    frames.push_back(f);
    Fix fix;
    fix.map_from_camera = Compose(mu, uc);
    fix.reference = i / 3;
    fix.inliers = 60;
    fix.position_sigma = .01;
    // The local VI odometer has a different gauge from the final BA.
    observations.push_back({i, f.timestamp, {}, fix});
  }
  observations[4].fix.map_from_camera.translation.z() += 3.;
  const auto graph = Register(frames, observations);
  Check(graph && graph->knots.size() == 11 &&
            (graph->Apply(0, {}).translation - mu.translation).norm() < 1e-6,
        "final graph gauge or outlier handling");
  auto distant = observations;
  for (auto& a : distant) a.fix.position_sigma = .12;
  Check(!Register(frames, distant),
        "weak positions alone authorized a final graph");
  auto correlated = observations;
  for (auto& a : correlated) a.fix.sequence = true;
  Check(!Register(frames, correlated),
        "overlapping recovery windows authorized a map change");
  for (size_t i = 6; i < observations.size(); ++i)
    observations[i].fix.map_from_camera.translation.x() += 6.;
  Check(!Register(frames, observations), "conflicting sessions overwrite");
  observations.resize(2);
  Check(!Register(frames, observations), "too few independent constraints");
}

void TestMotionChoice() {
  // A slight scale error can pass the broad metric safety veto and the
  // registration consensus. Select the relative motion source using the
  // unfitted map observations before building the graph.
  std::vector<StereoFrame> frames;
  std::vector<Anchor> observations;
  const CameraPose mo{Heading(.42), Vector3(3., -1., .12)};
  for (int i = 0; i < 20; ++i) {
    StereoFrame frame;
    frame.id = i;
    frame.timestamp = i * 500000000LL;
    CameraPose truth{Heading(.13 * i), Vector3(.5 * i, .3 * std::sin(i), 0.)};
    auto short_path = truth;
    short_path.translation *= .97;
    frame.pose = Inverse(short_path);
    frames.push_back(frame);
    Fix fix;
    fix.reference = i / 3;
    fix.map_from_camera = Compose(mo, truth);
    fix.position_sigma = .01;
    fix.inliers = 60;
    observations.push_back({i, frame.timestamp, truth, fix});
  }
  bool odom = false;
  const auto aligned = Register(frames, observations, {}, &odom);
  Check(aligned && odom,
        "chose a biased final trajectory despite better supported VI motion");
  for (size_t i = 0; i < frames.size(); ++i) {
    const auto& a = observations[i];
    const auto solved = aligned->Apply(a.stamp, Inverse(frames[i].pose));
    Check((solved.translation - a.fix.map_from_camera.translation).norm() < .01,
          "motion selection lost registration");
    observations[i].odom_from_camera.translation *= .97;
    frames[i].pose = Inverse(Compose(Inverse(mo), a.fix.map_from_camera));
  }
  Check(Register(frames, observations, {}, &odom) && !odom,
        "a poor VI estimate displaced accurate visual motion");
}

void TestReturningTrajectory() {
  // An unadjusted local map can drift even when the metric VI motion stays
  // consistent with every revisit. The gauges are deliberately different.
  std::vector<StereoFrame> frames;
  std::vector<Anchor> observations;
  const CameraPose om{Heading(-.9), Vector3(6., -1., .12)};
  for (int i = 0; i <= 90; ++i) {
    const double a = 6.283185307179586 * i / 90.;
    CameraPose mc{Heading(a),
                  Vector3(10. * std::sin(a), 10. * std::cos(a), 0.)};
    auto local = mc;
    local.translation.x() += 1.35 * i / 90.;
    local.rotation = Heading(.02 * i / 90.) * mc.rotation;
    StereoFrame f;
    f.id = i;
    f.timestamp = 300000000LL * i;
    f.pose = Inverse(local);
    frames.push_back(f);
    Fix fix;
    fix.map_from_camera = mc;
    fix.reference = i / 3;
    fix.inliers = 60;
    fix.position_sigma = .01;
    observations.push_back({i, f.timestamp, Compose(om, mc), fix});
  }
  const auto graph = Register(frames, observations);
  Check(graph && graph->knots.size() == frames.size(),
        "failed to register VI return trip");
  for (const auto& f : frames) {
    const auto solved = graph->Apply(f.timestamp, Inverse(f.pose));
    const auto& expected = observations[f.id].fix.map_from_camera;
    Check((solved.translation - expected.translation).norm() < 1e-5 &&
              (solved.rotation - expected.rotation).norm() < 1e-5,
          "wrong online-to-final correction");
  }
  for (size_t i = 45; i < frames.size(); ++i)
    frames[i].pose.translation.z() = 3.;
  Check(!Register(frames, observations),
        "VI transfer hid a disconnected local submap");
  for (auto& f : frames) {
    f.pose.translation.z() = 0.;
    f.pose.translation *= 1.2;
  }
  Check(!Register(frames, observations), "VI transfer hid a scale error");
}

void TestUnobservedMotion() {
  std::vector<StereoFrame> frames;
  std::vector<MotionSample> odom;
  for (int i = 0; i < 181; ++i) {
    StereoFrame f;
    f.timestamp = i * 310000000LL;
    f.pose = Inverse(CameraPose{Heading(.7), Vector3(i * .25, 5., 0.)});
    frames.push_back(f);
    odom.push_back({f.timestamp, Vector3(-1., i * .25, -3.)});
  }
  const auto aligned = AuditMotion(frames, odom);
  Check(aligned.accepted() && std::abs(aligned.odom_metres - 45.) < 1e-6,
        "different global gauges changed motion check");
  // A 10% stretch followed by a 10% compression hides in the total path
  // and passes the coarse five-metre test. A local baseline still diverges.
  auto stretched = frames;
  auto sloped = frames;
  for (size_t i = 0; i < frames.size(); ++i) {
    const double d = .25 * i;
    auto pose = Inverse(frames[i].pose);
    pose.translation.x() = d + .1 * std::min(d, 45. - d);
    stretched[i].pose = Inverse(pose);
    // Even perfect length agreement cannot conceal a spurious slope in
    // the common gravity frame. A constant translation and yaw can differ.
    pose.translation.x() = d * std::cos(.11);
    pose.translation.z() = d * std::sin(.11);
    sloped[i].pose = Inverse(pose);
  }
  Check(!AuditMotion(stretched, odom).accepted(),
        "opposing scale drifts passed survey validation");
  Check(!AuditMotion(sloped, odom).accepted(),
        "height drift passed survey validation");
  // The final 40 metres agree perfectly, including all localization anchors.
  // A faulty early scale must still not pollute the previously unmapped area.
  for (int i = 0; i < 20; ++i) {
    auto pose = Inverse(frames[i].pose);
    pose.translation.x() -= (20 - i) * .11;
    frames[i].pose = Inverse(pose);
  }
  Check(!AuditMotion(frames, odom).accepted(),
        "bad pre-lock scale passed survey validation");
  Check(!AuditMotion(frames, {}).accepted(),
        "map published without VI trajectory");
}

void TestMerge(bool learned) {
  const auto old = Scene(learned);
  auto fresh = Scene(learned);
  for (auto& v : fresh.places) {
    v.revision = 2;
    v.stamp += 4000000000LL;
  }
  fresh.revision = 2;
  const auto merged = Merge(old, fresh);
  Check(merged && merged->revision == 2 &&
            merged->points.size() == old.points.size() &&
            merged->places.size() == 2 * old.places.size(),
        "duplicated verified landmarks");
  auto more = fresh;
  more.revision = 3;
  for (auto& v : more.places) v.revision = 3;
  const auto updated = Merge(*merged, more);
  Check(updated && updated->places.size() == merged->places.size() &&
            updated->places.back().revision == 3,
        "repeat visits grow without bound");
  // Once point identities are confirmed in other exposures, a sparse
  // view with fewer than 18 features must not accumulate forever.
  auto sparse = fresh;
  auto& tail = sparse.places.back();
  tail.ids.resize(8);
  tail.descriptors = tail.descriptors.rowRange(0, 8).clone();
  auto prior = Merge(old, sparse);
  Check(prior.has_value(), "could not seed sparse revisit");
  sparse.revision = 3;
  for (auto& view : sparse.places) {
    view.revision = 3;
    view.stamp += 4000000000LL;
  }
  auto repeated = Merge(*prior, sparse);
  Check(repeated && repeated->places.size() == prior->places.size() &&
            repeated->points.size() == prior->points.size(),
        "repeat sparse survey accumulated duplicate views");
  auto other_light = sparse;
  auto& appearance = other_light.places.back().descriptors;
  appearance = tail.descriptors.clone();
  if (learned)
    appearance *= -1;
  else
    cv::bitwise_not(appearance, appearance);
  auto changed = Merge(*prior, other_light);
  Check(changed && changed->places.size() == prior->places.size() + 1,
        "new appearance erased a sparse reference");
  sparse.places.back().map_from_camera.rotation = Heading(.18);
  auto turned = Merge(*prior, sparse);
  Check(turned && turned->places.size() == prior->places.size() + 1,
        "different angle erased a sparse reference");

  auto partial = more;
  partial.places.pop_back();
  const auto coverage = Merge(*merged, partial);
  Check(coverage && coverage->places.size() == merged->places.size(),
        "one exposure displaced multiple older viewpoints");
  for (auto& p : fresh.points) p.x() += 10.;
  for (auto& v : fresh.places) v.map_from_camera.translation.x() += 10.;
  Check(!Merge(old, fresh),
        "disconnected geometry allowed to modify the prior");
}

void TestPacketClock() {
  ImuProjection clock;
  ImuOdometrySample sample{};
  sample.timestamp_ns = 1200000000;
  sample.segment = 1;
  sample.last_update_ns = sample.timestamp_ns;
  sample.odom_from_body.translation.x() = 1.;
  sample.published_steady_ns = 34;
  Check(!clock.Project(sample).valid(), "published before registration");
  // An invalid pose can still change state, e.g. the first unconfirmed
  // exposure or return to search. Expose that state on both clocks.
  ImuProjection pending;
  PriorMapPose proposal;
  pending.Install(proposal, 0, 25, sample.segment);
  proposal.state = PriorMapPose::State::kConfirming;
  proposal.last_constraint_ns = sample.timestamp_ns - 10000000;
  pending.Install(proposal, 0, 29, sample.segment);
  Check(pending.Project(sample).state == PriorMapPose::State::kConfirming &&
            !pending.Project(sample).valid(),
        "missing unconfirmed IMU status");
  PriorMapPose p;
  p.state = PriorMapPose::State::kTracking;
  p.last_constraint_ns = 1180000000;
  p.timestamp_ns = 1190000000;
  p.map_from_odom = {Heading(.5), Vector3(1., 2., 3.)};
  p.map_from_body = p.map_from_odom;
  clock.Install(p, 30000000, 35, sample.segment);
  Check(!clock.Project(sample).valid(), "used future inertial correction");
  sample.timestamp_ns = 1215000000;
  Check(!clock.Project(sample).valid(),
        "replayed late correction to prior publication");
  sample.published_steady_ns = 36;
  const auto corrected = clock.Project(sample);
  Check(corrected.valid() && corrected.last_constraint_ns == 1210000000 &&
            corrected.map_from_body.translation.isApprox(
                p.map_from_odom.Transform(sample.odom_from_body.translation)),
        "packet projection or offset");
  ImuProjection sparse(1000000000);
  sparse.Install(p, 30000000, 35, sample.segment);
  // Changing the status of the same constraint must not move its origin
  // and grant a fresh ten metres of IMU-only propagation.
  auto coast = p;
  coast.state = PriorMapPose::State::kCoasting;
  coast.map_from_body.translation = coast.map_from_odom.Transform({6., 0., 0.});
  sparse.Install(coast, 30000000, 36, sample.segment);
  auto far = sample;
  far.odom_from_body.translation.x() = 11.;
  Check(!sparse.Project(far).valid(), "coasting extended old distance limit");
  auto later = sample;
  later.timestamp_ns += 1150000000;
  later.last_update_ns = later.timestamp_ns;
  Check(sparse.Project(later).state == PriorMapPose::State::kTracking,
        "camera and IMU disagree on low rate tracking");
  // On a segment boundary the same sensor stamp can refer to different
  // coordinate origins. Timestamps alone cannot identify the transform.
  auto boundary = sample;
  boundary.segment++;
  boundary.timestamp_ns = corrected.last_constraint_ns;
  Check(!clock.Project(boundary).valid(), "matched old segment by timestamp");
  sample.segment++;
  sample.timestamp_ns += 5000000;
  Check(!clock.Project(sample).valid(),
        "stale correction after IMU segment change");
  p.last_constraint_ns += 300000000;
  clock.Install(p, 0, 37, sample.segment);
  sample.published_steady_ns = 40;
  sample.timestamp_ns = p.last_constraint_ns;
  Check(clock.Project(sample).valid(), "new segment cannot relocalize");
  auto delayed = sample;
  delayed.segment--;
  Check(
      clock.Project(delayed).last_constraint_ns == corrected.last_constraint_ns,
      "new segment correction leaked to delayed old packet");
  sample.timestamp_ns += 4000000000;
  Check(!clock.Project(sample).valid(), "too old for map odometry");
}

void TestCommitQuality() {
  VerificationQuality check;
  Fix fix;
  for (int i = 0; i < 3; ++i) check.Record({}, fix);
  Check(!check.accepted(), "not enough held-out frames");
  check.Record({}, fix);
  check.Record({}, {});
  Check(check.accepted(), "occluded validation frame precludes good update");
  auto repeated = check;
  repeated.Record({}, {}, true);
  Check(!repeated.accepted(), "ambiguous exposure allowed a map update");
  fix.map_from_camera.translation.x() = 2.;
  check.Record({}, fix);
  Check(!check.accepted(), "ambiguous map can teleport held-out pose");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    Check(argc >= 2, "expected scratch directory");
    const fs::path scratch(argv[1]);
    fs::create_directories(scratch);
    cv::setNumThreads(1);
    TestFeatures({});
    if (argc > 2) TestFeatures(argv[2]);
    if (argc > 3) TestFeatures(argv[2], argv[3]);
    if (argc > 4) TestLighterGlue(argv[4]);
    Reject([&] { LighterGlue bad(scratch / "unknown.onnx"); },
           "matcher fallback");
    Reject([&] { FeatureExtractor bad(scratch / "unknown.onnx"); },
           "model fallback");
    TestArchive(scratch, true);
    TestArchive(scratch, false);
    TestGlobalRetrieval(scratch);
    TestTriangulation(false);
    TestTriangulation(true);
    TestSearch(false);
    TestSearch(true);
    TestSequence(false);
    TestSequence(true);
    TestFusion();
    TestUnobservedMotion();
    TestWeakCorrection();
    TestChangingAlignment();
    TestSharedPointCorrection();
    TestRegistration();
    TestMotionChoice();
    TestReturningTrajectory();
    TestMerge(false);
    TestMerge(true);
    TestPacketClock();
    TestCommitQuality();
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
  return 0;
}
