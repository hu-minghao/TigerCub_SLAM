#include "vi_map_triangulation.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace keyframe::prior {
namespace {

// Use the same detector, descriptor metric and reciprocal acceptance test
// when forming tracks in the reference map and when querying it.
template <typename T>
std::vector<cv::DMatch> Mutual(const cv::Mat& distances, double limit,
                               double ratio) {
  std::vector<int> reverse(distances.cols, -1);
  std::vector<T> best(distances.cols, std::numeric_limits<T>::max());
  std::vector<cv::DMatch> matches;
  for (int i = 0; i < distances.rows; ++i) {
    const T* row = distances.ptr<T>(i);
    T first = std::numeric_limits<T>::max(), second = first;
    int jbest = -1;
    for (int j = 0; j < distances.cols; ++j) {
      if (row[j] < best[j]) {
        reverse[j] = i;
        best[j] = row[j];
      }
      if (row[j] < first) {
        second = first;
        first = row[j];
        jbest = j;
      } else if (row[j] < second)
        second = row[j];
    }
    if (first < limit && first < ratio * second)
      matches.emplace_back(i, jbest, static_cast<float>(first));
  }
  matches.erase(std::remove_if(matches.begin(), matches.end(),
                               [&](const auto& m) {
                                 return reverse[m.trainIdx] != m.queryIdx;
                               }),
                matches.end());
  return matches;
}

struct Sight {
  int view, row;
  Vector3 ray;
  const MeasuredPoint* seed = nullptr;
};

using Track = std::vector<Sight>;

const MeasuredPoint* Nearest(const MappingView& view, const cv::Point2f& p) {
  const MeasuredPoint* selected = nullptr;
  float nearest = 1.5f * 1.5f;
  for (const auto& measurement : view.measured) {
    const auto d = p - measurement.pixel;
    const auto error = d.dot(d);
    if (error < nearest) {
      nearest = error;
      selected = &measurement;
    }
  }
  return selected;
}

bool Epipolar(const Sight& a, const Sight& b,
              const std::vector<MappingView>& views) {
  const auto& x = views[a.view].map_from_camera.translation;
  const auto& y = views[b.view].map_from_camera.translation;
  const Vector3 baseline = y - x;
  const double length = baseline.norm();
  if (length < .015) return a.ray.dot(b.ray) > .998;
  const Vector3 normal = baseline.cross(a.ray);
  return std::abs(normal.dot(b.ray)) < .015 * normal.norm();
}

std::vector<Track> Link(const CameraModel& camera,
                        const std::vector<MappingView>& views,
                        const std::function<void()>& checkpoint,
                        TemporalMatches* cache = nullptr) {
  std::unordered_map<int, int> by_id;
  std::vector<std::vector<int>> labels;
  std::vector<Track> tracks;
  for (int i = 0; i < static_cast<int>(views.size()); ++i) {
    if (checkpoint) checkpoint();
    const auto& view = views[i];
    const auto& f = view.features;
    labels.emplace_back(f.pixels.size(), -1);
    std::vector<Sight> sights;
    std::vector<int> parent(f.pixels.size(), -1);
    std::vector<float> cost(f.pixels.size(), 1e6f);
    for (int j = 0; j < f.descriptors.rows; ++j) {
      const auto p = f.pixels[j];
      Vector3 ray;
      if (!camera.unproject({p.x, p.y}, ray)) ray.setZero();
      sights.push_back({i, j, view.map_from_camera.rotation * ray.normalized(),
                        Nearest(view, p)});
    }
    // Intervening frames in the live tracker can bridge an appearance
    // change. Require two distinct detections near the same measured ID.
    // Fit() checks both against this revision's 3D coordinate.
    if (cache) {
      for (const auto& s : sights) {
        if (!s.seed) continue;
        const auto it = by_id.find(s.seed->id);
        if (it == by_id.end()) continue;
        const auto& previous = tracks[it->second].back();
        if (!previous.seed || previous.seed->id != s.seed->id ||
            !Epipolar(previous, s, views))
          continue;
        parent[s.row] = it->second;
        cost[s.row] = -1.f;
      }
    }
    // Multiple temporal baselines bridge occlusions and avoid relying on
    // the immediately preceding (possibly stationary) keyframe.
    for (const int gap : {1, 2, 4}) {
      const int k = i - gap;
      if (k < 0) break;
      std::vector<cv::DMatch> direct;
      const auto* matches = &direct;
      if (cache) {
        auto [entry, inserted] =
            cache->try_emplace(std::make_pair(view.stamp, views[k].stamp));
        if (inserted)
          entry->second = Match(f.descriptors, views[k].features.descriptors);
        matches = &entry->second;
      } else {
        direct = Match(f.descriptors, views[k].features.descriptors);
      }
      for (const auto& m : *matches) {
        const int j = m.queryIdx, index = labels[k][m.trainIdx];
        if (index < 0 || m.distance >= cost[j]) continue;
        const auto& track = tracks[index];
        if (!Epipolar(track.back(), sights[j], views)) continue;
        parent[j] = index;
        cost[j] = m.distance;
      }
    }
    std::vector<int> order;
    for (int j = 0; j < static_cast<int>(sights.size()); ++j)
      if (sights[j].ray.squaredNorm() > .99) order.push_back(j);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return cost[a] < cost[b]; });
    for (const int j : order) {
      int id = parent[j];
      // Even when two different reference views propose the same track,
      // each physical exposure may contribute only one pixel to it.
      if (id < 0 || tracks[id].back().view == i) {
        id = static_cast<int>(tracks.size());
        tracks.emplace_back();
      }
      tracks[id].push_back(sights[j]);
      if (cache && sights[j].seed) by_id[sights[j].seed->id] = id;
      labels.back()[j] = id;
    }
  }
  return tracks;
}

std::optional<Vector3> Fit(const CameraModel& camera,
                           const std::vector<MappingView>& views, Track& track,
                           int& local_id) {
  if (track.size() < 2) return {};
  // A single nearby LK pixel is not evidence of identity. Use local BA
  // coordinates only after two independent detections agree on its ID.
  std::unordered_map<int, int> votes;
  const MeasuredPoint* seed = nullptr;
  int count = 1;
  for (const auto& s : track)
    if (s.seed && ++votes[s.seed->id] > count) {
      seed = s.seed;
      count = votes[s.seed->id];
    }
  if (!seed && track.size() < 3) return {};
  Vector3 p;
  for (int pass = 0; pass < 3; ++pass) {
    if (seed)
      p = seed->position;
    else {
      Matrix3 h = Matrix3::Zero();
      Vector3 b = Vector3::Zero();
      double parallax = 0.;
      for (const auto& s : track) {
        const Matrix3 q = Matrix3::Identity() - s.ray * s.ray.transpose();
        h += q;
        b += q * views[s.view].map_from_camera.translation;
        parallax =
            std::max(parallax, (s.ray - track.front().ray).squaredNorm());
      }
      if (parallax < .025 * .025) return {};
      p = h.ldlt().solve(b);
    }
    Track consistent;
    int retained_seeds = 0;
    for (const auto& s : track) {
      const auto& v = views[s.view];
      const Vector3 delta = p - v.map_from_camera.translation;
      Eigen::Vector2d uv;
      const auto pixel = v.features.pixels[s.row];
      if (delta.dot(s.ray) > .12 && delta.squaredNorm() < 150. * 150. &&
          camera.project(v.map_from_camera.rotation.transpose() * delta, uv) &&
          (uv - Eigen::Vector2d(pixel.x, pixel.y)).squaredNorm() < 2.4 * 2.4) {
        consistent.push_back(s);
        if (seed && s.seed && seed->id == s.seed->id) ++retained_seeds;
      }
    }
    if (seed && retained_seeds < 2) {
      seed = nullptr;
      if (track.size() < 3) return {};
      continue;
    }
    if (consistent.size() < (seed ? 2u : 3u)) return {};
    if (consistent.size() == track.size() || seed) {
      track = std::move(consistent);
      local_id = seed ? seed->id : -1;
      return p;
    }
    track = std::move(consistent);
  }
  return {};
}
}  // namespace

std::vector<cv::DMatch> Match(const cv::Mat& query, const cv::Mat& database) {
  if (query.rows < 2 || database.rows < 2) return {};
  cv::Mat distances;
  if (query.type() == CV_8U) {
    cv::batchDistance(query, database, distances, CV_32S, cv::noArray(),
                      cv::NORM_HAMMING);
    return Mutual<int>(distances, kOrbHammingLimit, .85);
  }
  cv::batchDistance(query, database, distances, CV_32F, cv::noArray(),
                    cv::NORM_L2SQR);
  return Mutual<float>(distances, kXfeatDistanceSquaredLimit, .93 * .93);
}

std::vector<FeatureTrack> TriangulatedTracks(
    const CameraModel& camera, const std::vector<MappingView>& views,
    TemporalMatches& cache) {
  const auto active = [&](int64_t t) {
    return std::any_of(views.begin(), views.end(),
                       [&](const auto& view) { return view.stamp == t; });
  };
  for (auto i = cache.begin(); i != cache.end();) {
    if (active(i->first.first) && active(i->first.second))
      ++i;
    else
      i = cache.erase(i);
  }
  auto tracks = Link(camera, views, {}, &cache);
  std::vector<FeatureTrack> fitted;
  for (auto& track : tracks) {
    FeatureTrack t;
    const auto p = Fit(camera, views, track, t.local_id);
    if (!p) continue;
    t.point = *p;
    t.rows.reserve(track.size());
    for (const auto& s : track) t.rows.emplace_back(s.view, s.row);
    fitted.push_back(std::move(t));
  }
  return fitted;
}

PlaceMap Triangulate(const CameraModel& camera,
                     const std::vector<MappingView>& views, uint64_t signature,
                     uint64_t revision,
                     const std::function<void()>& checkpoint) {
  auto tracks = Link(camera, views, checkpoint);
  PlaceMap result;
  result.signature = signature;
  result.revision = revision;
  result.places.resize(views.size());
  for (size_t i = 0; i < views.size(); ++i) {
    auto& out = result.places[i];
    out.revision = revision;
    out.stamp = views[i].stamp;
    out.map_from_camera = views[i].map_from_camera;
    out.image_size = {camera.width(), camera.height()};
    out.embedding = views[i].features.embedding;
  }
  for (auto& track : tracks) {
    int local_id;
    const auto p = Fit(camera, views, track, local_id);
    if (!p) continue;
    for (const auto& s : track) {
      auto& out = result.places[s.view];
      out.ids.push_back(static_cast<uint32_t>(result.points.size()));
      out.pixels.push_back(views[s.view].features.pixels[s.row]);
      out.descriptors.push_back(views[s.view].features.descriptors.row(s.row));
    }
    result.points.push_back(*p);
  }
  auto& places = result.places;
  places.erase(std::remove_if(places.begin(), places.end(),
                              [](const auto& v) { return v.ids.empty(); }),
               places.end());
  return result;
}
}  // namespace keyframe::prior
