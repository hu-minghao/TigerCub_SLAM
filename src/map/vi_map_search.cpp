#include <algorithm>
#include <bitset>
#include <numeric>
#include <opencv2/flann.hpp>
#include <unordered_map>
#include <unordered_set>

#include "vi_place_map.h"

namespace keyframe::prior {
namespace {
struct Proposal {
  int query;
  uint32_t id;
  float distance;
  int reference = -1;
};

bool Disagree(const Fix& a, const Fix& b) {
  return (a.map_from_camera.translation - b.map_from_camera.translation)
                 .norm() > .45 ||
         Eigen::AngleAxisd(a.map_from_camera.rotation.transpose() *
                           b.map_from_camera.rotation)
                 .angle() > .18;
}
}  // namespace

void SequenceRecovery::Resolve(const CameraModel& camera, uint64_t segment,
                               int64_t stamp, const CameraPose& oc,
                               std::vector<Correspondence> points,
                               Verification& result) {
  // A distant single-frame fit is often good in orientation but weak in
  // translation. Keep collecting independent evidence when that happens.
  if (!result.NeedsSequence()) {
    views_.clear();
    return;
  }
  auto joint = Observe(camera, segment, stamp, oc, std::move(points));
  if (!joint) return;
  if (result.fix && Disagree(*result.fix, *joint)) {
    result.fix.reset();
    result.ambiguous = true;
    return;
  }
  // These estimates have overlapping visual support. Never fuse them as
  // independent measurements or promote a joint result to a graph anchor.
  if (!result.fix || joint->position_sigma < result.fix->position_sigma)
    result.fix = std::move(joint);
}

struct PlaceIndex::Impl {
  const PlaceMap& map;
  // OpenCV 4.2's FLANN index borrows the training storage.
  cv::Mat database;
  cv::flann::Index index;
  std::vector<int> owners;
  std::vector<std::vector<int>> covisible;
  std::vector<double> support;

  explicit Impl(const PlaceMap& db) : map(db) {
    std::vector<cv::Mat> rows;
    std::vector<std::vector<int>> visibility(db.points.size());
    for (int i = 0; i < static_cast<int>(db.places.size()); ++i) {
      const auto& v = db.places[i];
      rows.push_back(v.descriptors);
      owners.insert(owners.end(), v.ids.size(), i);
      for (const auto id : v.ids) visibility.at(id).push_back(i);
    }
    // Same-landmark votes can come from a long stationary sequence. Estimate
    // the spread of the actual viewing rays before trusting their depth.
    support.resize(map.points.size());
    for (size_t p = 0; p < visibility.size(); ++p) {
      const auto& views = visibility[p];
      if (views.size() < 2) continue;
      Vector3 mean = Vector3::Zero();
      double distance = 0.;
      for (int i : views) {
        const Vector3 ray =
            map.points[p] - map.places[i].map_from_camera.translation;
        distance += ray.norm();
        mean += ray.normalized();
      }
      mean /= views.size();
      const double spread = std::sqrt(std::max(0., 1. - mean.squaredNorm()));
      if (spread < .012 || distance < .1) continue;
      support[p] = std::sqrt(std::min(1., spread / .04) *
                             std::min(1., views.size() / 5.)) *
                   std::pow(std::min(1., 40. * views.size() / distance), .7);
    }
    // Build once per load. Neither locations nor timestamps limit the cold
    // search. Common background points alone are poor clustering evidence.
    covisible.resize(db.places.size());
    for (int i = 0; i < static_cast<int>(db.places.size()); ++i) {
      std::unordered_map<int, int> counts;
      for (const auto id : db.places[i].ids) {
        if (visibility[id].size() > 64) continue;
        for (const int j : visibility[id])
          if (i != j) ++counts[j];
      }
      auto& neighbors = covisible[i];
      for (auto [j, n] : counts)
        if (n >= 8) neighbors.push_back(j);
      std::sort(neighbors.begin(), neighbors.end(), [&](int a, int b) {
        return counts[a] == counts[b] ? a < b : counts[a] > counts[b];
      });
    }
    cv::vconcat(rows, database);
    if (map.signature)
      index.build(database, cv::flann::KDTreeIndexParams(3));
    else
      index.build(database, cv::flann::LshIndexParams(10, 16, 1),
                  cvflann::FLANN_DIST_HAMMING);
  }

  std::vector<int> Shortlist(const cv::Mat& query,
                             const std::optional<CameraPose>& predicted) {
    const int n = static_cast<int>(map.places.size());
    std::vector<int> rank(n);
    std::iota(rank.begin(), rank.end(), 0);
    if (n <= 10) return rank;
    const int k = 4;
    cv::Mat neighbors, distances;
    index.knnSearch(query.rowRange(0, std::min(query.rows, 320)), neighbors,
                    distances, k, cv::flann::SearchParams(48));
    std::vector<double> votes(n);
    for (int i = 0; i < neighbors.rows; ++i) {
      std::array<int, k> used{};
      int count = 0;
      for (int j = 0; j < k; ++j) {
        const int idx = neighbors.at<int>(i, j);
        if (idx < 0) continue;
        const int owner = owners.at(idx);
        const double d = map.signature ? distances.at<float>(i, j) / .85
                                       : distances.at<int>(i, j) / 82.;
        if (d > 1. || std::find(used.begin(), used.begin() + count, owner) !=
                          used.begin() + count)
          continue;
        used[count++] = owner;
        votes[owner] += .1 + (1. - d) * (1. - d);
      }
    }
    for (int i = 0; i < n; ++i)
      votes[i] /= std::sqrt(50. + map.places[i].ids.size());
    std::partial_sort(
        rank.begin(), rank.begin() + 10, rank.end(), [&](int a, int b) {
          return votes[a] == votes[b] ? a < b : votes[a] > votes[b];
        });
    rank.resize(10);
    if (votes[rank.front()] == 0.) rank.clear();
    // During tracking a prediction can add a local candidate. It can never
    // replace the independent visual search or pass geometry on its own.
    if (predicted) {
      int nearest = -1;
      double score = 4.;
      for (int i = 0; i < n; ++i) {
        const auto& pose = map.places[i].map_from_camera;
        const double d =
            (pose.translation - predicted->translation).squaredNorm() +
            (pose.rotation - predicted->rotation).squaredNorm();
        if (d < score) {
          nearest = i;
          score = d;
        }
      }
      if (nearest >= 0) rank.insert(rank.begin(), nearest);
    }
    return rank;
  }

  std::vector<int> Retrieve(const Features& query, Verification& result) const {
    if (!map.retrieval_signature) return {};
    const auto& d = query.embedding;
    if (d.rows != 1 || d.type() != CV_32F ||
        d.cols != map.places.front().embedding.cols ||
        !(std::abs(cv::norm(d) - 1.) <= .002))
      throw std::invalid_argument("Incompatible VI map image descriptor");
    std::vector<std::pair<double, int>> global;
    global.reserve(map.places.size());
    for (int i = 0; i < static_cast<int>(map.places.size()); ++i)
      global.emplace_back(-d.dot(map.places[i].embedding), i);
    const auto n = std::min<size_t>(28, global.size());
    std::partial_sort(global.begin(), global.begin() + n, global.end());
    result.global_reference = global.front().second;
    result.global_score = -global.front().first;
    std::vector<int> rank;
    for (size_t i = 0; i < n; ++i) rank.push_back(global[i].second);
    return rank;
  }

  std::vector<Correspondence> Correspondences(
      const CameraModel& camera, const Features& query, const Matrix3& local,
      std::vector<Proposal> proposals) const {
    std::sort(
        proposals.begin(), proposals.end(),
        [](const auto& a, const auto& b) { return a.distance < b.distance; });
    std::unordered_set<uint32_t> used;
    std::vector<bool> seen(query.pixels.size());
    std::vector<Correspondence> matches;
    for (const auto& p : proposals) {
      if (seen.at(p.query) || used.count(p.id)) continue;
      const auto px = query.pixels[p.query];
      const Eigen::Vector2d pixel(px.x, px.y);
      Vector3 ray;
      if (!camera.unproject(pixel, ray)) continue;
      seen[p.query] = true;
      used.insert(p.id);
      matches.push_back({map.points[p.id], pixel, local * ray.normalized(),
                         p.id, p.reference});
    }
    return matches;
  }

  Verification Track(const CameraModel& camera, const Features& query,
                     const Matrix3& local, const CameraPose& predicted,
                     ProjectionSupport* coverage) const {
    if (coverage) *coverage = {};
    Verification out;
    if (query.descriptors.rows < 24) return out;
    std::vector<std::pair<double, int>> near;
    for (int i = 0; i < static_cast<int>(map.places.size()); ++i) {
      const auto& pose = map.places[i].map_from_camera;
      const double score =
          (pose.translation - predicted.translation).squaredNorm() +
          (pose.rotation - predicted.rotation).squaredNorm();
      if (score < 4.) near.emplace_back(score, i);
    }
    if (near.empty()) return out;
    const size_t n = std::min<size_t>(4, near.size());
    std::partial_sort(near.begin(), near.begin() + n, near.end());
    const auto cm = Inverse(predicted);
    std::vector<Proposal> proposals;
    std::unordered_set<uint32_t> visible;
    std::bitset<16> cells;
    // The prediction selects potentially visible points only. Search the
    // entire observed image for a mutual match so a biased prediction cannot
    // manufacture low residuals by choosing its nearest measured pixel.
    for (size_t i = 0; i < n; ++i) {
      const auto& view = map.places[near[i].second];
      cv::Mat rows;
      std::vector<uint32_t> ids;
      for (size_t j = 0; j < view.ids.size(); ++j) {
        Eigen::Vector2d uv;
        if (!camera.project(cm.Transform(map.points[view.ids[j]]), uv) ||
            uv.x() < -8 || uv.y() < -8 || uv.x() >= camera.width() + 8 ||
            uv.y() >= camera.height() + 8)
          continue;
        if (coverage && near[i].first <= 1. && uv.x() >= 0 && uv.y() >= 0 &&
            uv.x() < camera.width() && uv.y() < camera.height()) {
          visible.insert(view.ids[j]);
          cells.set(static_cast<int>(4 * uv.x() / camera.width()) +
                    4 * static_cast<int>(4 * uv.y() / camera.height()));
        }
        rows.push_back(view.descriptors.row(j));
        ids.push_back(view.ids[j]);
      }
      if (ids.size() < 14) continue;
      ++out.candidates;
      for (const auto& m : Match(query.descriptors, rows))
        proposals.push_back(
            {m.queryIdx, ids[m.trainIdx], m.distance, near[i].second});
    }
    auto matches = Correspondences(camera, query, local, std::move(proposals));
    out.matches = static_cast<int>(matches.size());
    auto fix = VerifyPose(camera, local, matches);
    if (coverage) {
      coverage->covered =
          out.candidates >= 2 && visible.size() >= 48 && cells.count() >= 5;
      // Partial support for a rival need not pass the much stricter
      // requirements for a positive pose update.
      for (const auto& match : matches) {
        Eigen::Vector2d px;
        if (camera.project(cm.Transform(match.point), px) &&
            (px - match.pixel).squaredNorm() <= 16.)
          coverage->aligned.push_back(match.landmark);
      }
      const bool agrees =
          (fix &&
           (fix->map_from_camera.translation - predicted.translation).norm() <=
               .25 &&
           Eigen::AngleAxisd(fix->map_from_camera.rotation *
                             predicted.rotation.transpose())
                   .angle() <= .12);
      coverage->pose = agrees;
      coverage->consistent = coverage->aligned.size() >= 8 || agrees;
      coverage->strong = agrees && fix->Strong();
    }
    if (!fix || !fix->Strong() || 5 * fix->inliers < 2 * out.matches ||
        (fix->map_from_camera.translation - predicted.translation).norm() >
            .12 ||
        Eigen::AngleAxisd(fix->map_from_camera.rotation *
                          predicted.rotation.transpose())
                .angle() > .05)
      return out;
    out.fix = std::move(fix);
    out.projected = true;
    return out;
  }

  Verification Search(const CameraModel& camera, const Features& query,
                      const Matrix3& local,
                      const std::optional<CameraPose>& predicted,
                      LighterGlue* recovery,
                      std::vector<Correspondence>* evidence, RecoveryMode mode,
                      std::vector<SubmapHit>* submap) {
    Verification out;
    if (submap) submap->clear();
    if (evidence) evidence->clear();
    // A sparse exposure can verify an independent submap fit even when
    // it cannot propose a pose through the single-frame solver.
    const bool sparse = query.descriptors.rows < 14;
    if (sparse && (!submap || query.descriptors.rows < 8)) return out;
    const auto local_rank = Shortlist(query.descriptors, predicted);
    const auto global_rank = Retrieve(query, out);
    std::vector<Fix> fits;
    std::unordered_set<int> visited;
    std::unordered_map<int, std::vector<cv::DMatch>> pairs;
    const auto pair = [&](int i) -> const std::vector<cv::DMatch>& {
      auto inserted = pairs.try_emplace(i);
      if (inserted.second)
        inserted.first->second =
            Match(query.descriptors, map.places[i].descriptors);
      return inserted.first->second;
    };
    const auto verify = [&](std::vector<Proposal> proposals,
                            bool joint = false) {
      ++out.candidates;
      auto matches =
          Correspondences(camera, query, local, std::move(proposals));
      out.matches = std::max(out.matches, static_cast<int>(matches.size()));
      if (auto fix = VerifyPose(camera, local, matches)) {
        if (joint) {
          if (!fix->ConstrainsPosition()) return;
          // Both learned references must explain actual, distinct inliers.
          // The query is still a single exposure, never two confirmations.
          const auto primary = std::count_if(
              fix->pixels.begin(), fix->pixels.end(),
              [&](const auto& p) { return p.reference == fix->reference; });
          if (primary < 4 || primary + 4 > static_cast<int>(fix->pixels.size()))
            return;
          fix->joint_recovery = true;
        }
        fits.push_back(std::move(*fix));
      }
    };
    const auto verify_group = [&](int ref) {
      std::vector<Proposal> proposals;
      const auto add = [&](int i) {
        visited.insert(i);
        const auto& v = map.places[i];
        for (const auto& m : pair(i))
          proposals.push_back({m.queryIdx, v.ids[m.trainIdx], m.distance, i});
      };
      add(ref);
      int extras = 0;
      for (const auto neighbor : covisible[ref]) {
        if (visited.count(neighbor)) continue;
        add(neighbor);
        if (++extras == 2) break;
      }
      verify(std::move(proposals));
    };
    // Keep all six local proposals even if the image model ranks repetitive
    // appearances first. Reuse visited views, then check distinct global
    // alternatives for ambiguity. Spend more on a cold or failed query.
    const auto search = [&](const std::vector<int>& rank, int budget) {
      for (size_t i = 0; i < std::min<size_t>(10, rank.size()); ++i) {
        const int ref = rank[i];
        if (visited.count(ref)) continue;
        verify_group(ref);
        if (--budget == 0) break;
      }
    };
    if (!sparse) {
      search(local_rank, 6);
      search(global_rank, fits.empty() ? 6 : 2);
    }
    std::vector<Proposal> learned;
    if (recovery && fits.empty() && !sparse) {
      // One image-level and one local vote. Keep learned probabilities
      // separate from descriptor distances. Both must pass the same geometry.
      std::vector<int> retry;
      if (!global_rank.empty()) retry.push_back(global_rank.front());
      for (int ref : local_rank) {
        if (retry.size() >= (mode == RecoveryMode::kFast ? 3u : 2u)) break;
        if (std::find(retry.begin(), retry.end(), ref) == retry.end() &&
            (retry.size() < 2 || map.places[ref].ids.size() >= 14))
          retry.push_back(ref);
      }
      std::vector<std::vector<Proposal>> recovered;
      for (int ref : retry) {
        // Always compare the first two alternatives for ambiguity. Only
        // spend the compact mode's extra pair when neither has worked.
        if (out.learned_pairs == 2 && !fits.empty()) break;
        const auto& view = map.places[ref];
        if (view.ids.size() < 14) continue;
        ++out.learned_pairs;
        std::vector<Proposal> proposals;
        for (const auto& m : recovery->Match(camera, query, map, view, mode))
          proposals.push_back(
              {m.queryIdx, view.ids.at(m.trainIdx), m.distance, ref});
        if (submap)
          learned.insert(learned.end(), proposals.begin(), proposals.end());
        recovered.push_back(proposals);
        verify(std::move(proposals));
        // Verify each complementary pair separately. Combining three
        // references could mask an unsupported or conflicting place.
        if (fits.empty()) {
          for (size_t i = 0; i + 1 < recovered.size(); ++i) {
            auto combined = recovered[i];
            combined.insert(combined.end(), recovered.back().begin(),
                            recovered.back().end());
            verify(std::move(combined), true);
          }
        }
      }
    }
    if (!fits.empty()) {
      const auto best = std::max_element(
          fits.begin(), fits.end(),
          [](const auto& a, const auto& b) { return a.inliers < b.inliers; });
      // Co-visibility density can differ sharply between repeated places.
      // A good independent pose is still a rival even when the best region
      // has far more descriptors or stronger texture.
      const Fix* rival = nullptr;
      for (const auto& other : fits) {
        if ((!other.Strong() && other.inliers < .7 * best->inliers) ||
            !Disagree(*best, other))
          continue;
        if (rival && Disagree(*rival, other)) out.additional_rival = true;
        if (!rival || other.inliers > rival->inliers) rival = &other;
      }
      if (rival) {
        out.ambiguous = true;
        out.alternatives.emplace(best->map_from_camera, rival->map_from_camera);
      } else {
        out.fix = *best;
      }
    }
    // Several views can independently match one query pixel to the
    // same 3D point. Rank these votes, then count the point only once.
    struct Vote {
      int count = 0, ref = -1;
      double best = 1.;
    };
    std::unordered_map<uint64_t, Vote> votes;
    if ((evidence || submap) && out.NeedsSequence()) {
      std::vector<int> rank = global_rank;
      if (rank.empty()) {
        rank = local_rank;
        for (int i : local_rank)
          for (int other : covisible[i]) {
            if (rank.size() >= 28) break;
            if (std::find(rank.begin(), rank.end(), other) == rank.end())
              rank.push_back(other);
          }
      }
      for (int i : rank) {
        const auto& view = map.places[i];
        for (const auto& m : pair(i)) {
          const uint32_t id = view.ids[m.trainIdx];
          if (!support[id]) continue;
          auto& v = votes[(uint64_t(m.queryIdx) << 32) | id];
          ++v.count;
          const double d = map.signature ? m.distance : m.distance / 85.;
          if (d < v.best) {
            v.best = d;
            v.ref = i;
          }
        }
      }
      std::vector<Proposal> proposals;
      for (const auto& [key, v] : votes) {
        const uint32_t id = key;
        const double w =
            (1. - v.best) * std::sqrt(std::min(v.count, 4)) * support[id];
        proposals.push_back(
            {int(key >> 32), id, static_cast<float>(-w), v.ref});
      }
      if (evidence && !sparse) {
        *evidence = Correspondences(camera, query, local, std::move(proposals));
        if (evidence->size() > 256) evidence->resize(256);
      }
    }
    if (submap && !out.ambiguous) {
      // Keep raw associations even after a successful full search so
      // L3 is ready for the first weak exposure. No extra image search,
      // no pose prior and no projection-only match enter this history.
      votes.clear();
      const auto vote = [&](int row, uint32_t id, int ref, double distance) {
        if (!support[id]) return;
        auto& v = votes[(uint64_t(row) << 32) | id];
        ++v.count;
        if (distance < v.best || (distance == v.best && ref < v.ref)) {
          v.best = distance;
          v.ref = ref;
        }
      };
      for (const auto& [i, matches] : pairs)
        for (const auto& m : matches)
          vote(m.queryIdx, map.places[i].ids[m.trainIdx], i,
               map.signature ? m.distance : m.distance / 85.);
      for (const auto& p : learned)
        vote(p.query, p.id, p.reference, .55 * p.distance);
      for (const auto& [key, v] : votes) {
        const uint32_t id = key;
        if (v.ref < 0) continue;
        const double quality =
            (1. - v.best) * std::sqrt(std::min(v.count, 4)) * support[id];
        submap->push_back({int(key >> 32), id, v.ref, float(quality)});
      }
      std::sort(submap->begin(), submap->end(),
                [](const auto& a, const auto& b) {
                  if (a.quality != b.quality) return a.quality > b.quality;
                  if (a.query != b.query) return a.query < b.query;
                  return a.landmark < b.landmark;
                });
      std::vector<int> count(query.pixels.size());
      submap->erase(
          std::remove_if(submap->begin(), submap->end(),
                         [&](const auto& p) { return ++count[p.query] > 3; }),
          submap->end());
      if (submap->size() > 768) submap->resize(768);
    }
    return out;
  }
};

PlaceIndex::PlaceIndex(const PlaceMap& map)
    : impl_(std::make_unique<Impl>(map)) {}
PlaceIndex::~PlaceIndex() = default;
Verification PlaceIndex::Search(
    const CameraModel& camera, const Features& query,
    const Matrix3& local_rotation, const std::optional<CameraPose>& predicted,
    LighterGlue* recovery, std::vector<Correspondence>* evidence,
    RecoveryMode mode, std::vector<SubmapHit>* submap) {
  return impl_->Search(camera, query, local_rotation, predicted, recovery,
                       evidence, mode, submap);
}
Verification PlaceIndex::Track(const CameraModel& camera, const Features& query,
                               const Matrix3& local_rotation,
                               const CameraPose& predicted,
                               ProjectionSupport* support) const {
  return impl_->Track(camera, query, local_rotation, predicted, support);
}

}  // namespace keyframe::prior
