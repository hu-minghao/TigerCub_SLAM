#include "vislam_reobservation.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <list>
#include <memory>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <unordered_map>
#include <unordered_set>

#include "tiger_vslam/image_geometry.h"
#include "vislam_landmark_precision.h"
#include "vislam_projection.h"
#include "vislam_wide_revisit.h"

namespace keyframe::inertial {
namespace {
using Frames = std::vector<StereoFrame>;
using Points = std::vector<Landmark>;
using Pixel = cv::Point2f;
constexpr int kLevels = 2;
const cv::Size kWindow(15, 15);
constexpr size_t kMinSupport = 10;

struct Image {
  cv::Mat left, right;
  std::vector<cv::Mat> pyramid;
};

// Re-read on demand so the trajectory length does not determine the amount
// of decoded image storage. Returning a shared handle pins the current pair.
class ImageCache {
 public:
  ImageCache(const StereoSequence& reader, bool flow,
             size_t limit = 512ULL * 1024 * 1024, ImageCache* decoded = nullptr)
      : reader_(reader), flow_(flow), limit_(limit), decoded_(decoded) {}
  std::shared_ptr<const Image> Get(int id) {
    auto it = lookup_.find(id);
    if (it != lookup_.end()) {
      queue_.splice(queue_.begin(), queue_, it->second);
      return it->second->second;
    }
    auto image = std::make_shared<Image>();
    if (decoded_) {
      // Patches and LK use the same immutable pixels. This Mat retains
      // the data if the bounded decoded cache evicts its own handle.
      image->left = decoded_->Get(id)->left;
    } else {
      auto sample = reader_.Read(id);
      image->left = std::move(sample.left);
      if (!flow_) image->right = std::move(sample.right);
    }
    if (flow_) {
      // Each online target is checked against several hosts in both
      // directions. Cache the derivatives once, within the same byte cap.
      cv::buildOpticalFlowPyramid(image->left, image->pyramid, kWindow, kLevels,
                                  decoded_ != nullptr, cv::BORDER_REFLECT_101,
                                  cv::BORDER_CONSTANT, false);
    }
    while (!queue_.empty() && bytes_ + Bytes(*image) > limit_) {
      bytes_ -= Bytes(*queue_.back().second);
      lookup_.erase(queue_.back().first);
      queue_.pop_back();
    }
    bytes_ += Bytes(*image);
    queue_.emplace_front(id, image);
    lookup_.emplace(id, queue_.begin());
    return image;
  }

 private:
  static size_t Bytes(const Image& image) {
    size_t total = image.left.total() + image.right.total();
    for (const auto& level : image.pyramid)
      total += level.step * (level.rows + 2 * kWindow.height);
    return total;
  }
  const StereoSequence& reader_;
  bool flow_;
  size_t limit_;
  ImageCache* decoded_;
  size_t bytes_ = 0;
  using Queue = std::list<std::pair<int, std::shared_ptr<const Image>>>;
  Queue queue_;
  std::unordered_map<int, Queue::iterator> lookup_;
};

bool Inside(const cv::Mat& image, Pixel p, int margin) {
  return p.x >= margin && p.y >= margin && p.x < image.cols - margin &&
         p.y < image.rows - margin;
}
double Correlation(const cv::Mat& a, const cv::Mat& b, Pixel x, Pixel y) {
  constexpr int width = 11, n = width * width;
  std::array<float, n> left, right;
  cv::Mat A(width, width, CV_32F, left.data()),
      B(width, width, CV_32F, right.data());
  cv::getRectSubPix(a, A.size(), x, A, CV_32F);
  cv::getRectSubPix(b, B.size(), y, B, CV_32F);
  double xx = 0, yy = 0, xy = 0, u = 0, v = 0;
  for (int k = 0; k < n; k++) {
    const double p = left[k], q = right[k];
    u += p;
    v += q;
    xx += p * p;
    yy += q * q;
    xy += p * q;
  }
  xx -= u * u / n;
  yy -= v * v / n;
  xy -= u * v / n;
  if (xx < 9 * n || yy < 9 * n) return 0;
  return xy / std::sqrt(xx * yy);
}

// Keep sources immutable for the entire search. A newly recovered match
// cannot bootstrap more matches in the same pass.
struct Source {
  Matrix3 rotation = Matrix3::Identity();
  std::vector<Observation> pixels;
  double depth = 0;
};
std::vector<Source> Prepare(const ViewProjection& camera, const Frames& views,
                            const Points& points) {
  std::vector<Source> sources(views.size());
  for (size_t i = 0; i < views.size(); i++) {
    const auto& view = views[i];
    if (view.observations.size() < kMinSupport) continue;
    auto& src = sources[i];
    src.pixels = view.observations;
    src.rotation = view.pose.rotation;
    std::vector<double> depths;
    for (const auto& o : src.pixels)
      depths.push_back(
          camera.Depth(view.pose.Transform(points.at(o.point).position)));
    auto middle = depths.begin() + depths.size() / 2;
    std::nth_element(depths.begin(), middle, depths.end());
    src.depth = *middle;
  }
  return sources;
}

// Rank candidate visits by predicted overlap, then diversify in time.
// Depth normalizes the translation so ranking is invariant to map units.
std::vector<size_t> Candidates(const StereoFrame& target, const Frames& views,
                               const std::vector<Source>& sources,
                               double minimum_age = 1.5,
                               int64_t diversity_ns = 1250000000) {
  std::vector<std::pair<double, size_t>> ranked;
  for (size_t j = 0; j < views.size(); ++j) {
    if (sources[j].depth <= 0.) continue;
    const auto& source = views[j];
    const double dt = std::abs(target.timestamp - source.timestamp) * 1.e-9;
    if (dt < minimum_age) continue;
    const Matrix3 relative =
        target.pose.rotation * source.pose.rotation.transpose();
    const double angle =
        std::acos(std::clamp((relative.trace() - 1.) * .5, -1., 1.));
    const double base =
        (target.pose.Center() - source.pose.Center()).norm() / sources[j].depth;
    if (angle > .65 || base > .6) continue;
    ranked.emplace_back((angle + 1.9 * base) * (dt < 10. ? 1.5 : 1.), j);
  }
  std::sort(ranked.begin(), ranked.end());
  std::vector<size_t> result;
  for (auto item : ranked) {
    if (std::any_of(result.begin(), result.end(), [&](size_t j) {
          return std::abs(views[j].timestamp - views[item.second].timestamp) <
                 diversity_ns;
        }))
      continue;
    result.push_back(item.second);
    if (result.size() == 12) break;
  }
  return result;
}

struct Match {
  int point;
  Pixel pixel;
  double quality;
};

void MatchPair(const Source& source, ImageCache& cache, int host, const Image& b,
               const ViewProjection& camera, const CameraPose& target,
               const Points& points, double scale,
               const std::unordered_set<int>& observed,
               std::vector<Match>& proposals, ReobservationStats& stats) {
  std::vector<Pixel> x, y;
  std::vector<int> ids;
  for (const auto& o : source.pixels) {
    if (observed.count(o.point)) continue;
    const Vector3 z = target.Transform(points[o.point].position);
    Pixel q;
    if (camera.Depth(z) * scale < .18 || !camera.Left(z, q)) continue;
    // Both endpoints use the same left camera. Reject unsupported pairs
    // before decoding a retired host or constructing its LK pyramid.
    if (!Inside(b.left, q, 10) || !Inside(b.left, o.pixel, 10)) continue;
    x.push_back(o.pixel);
    y.push_back(q);
    ids.push_back(o.point);
  }
  if (x.size() < kMinSupport) return;
  const auto source_image = cache.Get(host);
  const auto& a = *source_image;
  ++stats.pairs;
  const auto initial = y;
  auto back = x;
  std::vector<uchar> forward, reverse;
  const cv::TermCriteria term(cv::TermCriteria::EPS | cv::TermCriteria::COUNT,
                              20, .01);
  cv::calcOpticalFlowPyrLK(a.pyramid, b.pyramid, x, y, forward, cv::noArray(),
                           kWindow, kLevels, term,
                           cv::OPTFLOW_USE_INITIAL_FLOW);
  cv::calcOpticalFlowPyrLK(b.pyramid, a.pyramid, y, back, reverse,
                           cv::noArray(), kWindow, kLevels, term,
                           cv::OPTFLOW_USE_INITIAL_FLOW);
  std::vector<Pixel> from, to;
  std::vector<Match> matches;
  for (size_t k = 0; k < x.size(); k++) {
    if (!forward[k] || !reverse[k] || !Inside(b.left, y[k], 10)) continue;
    const double cycle = cv::norm(back[k] - x[k]);
    if (!(cycle < .5) || cv::norm(y[k] - initial[k]) > 28.) continue;
    const double score = Correlation(a.left, b.left, x[k], y[k]);
    if (score < .9) continue;
    from.push_back(x[k]);
    to.push_back(y[k]);
    matches.push_back({ids[k], y[k], score - .15 * cycle});
  }
  if (from.size() < kMinSupport) return;
  const auto keep = camera.TemporalInliers(
      from, to, target.rotation * source.rotation.transpose());
  if (keep.size() != from.size()) return;
  size_t inliers = 0;
  std::unordered_set<int> cells;
  for (size_t k = 0; k < matches.size(); ++k)
    if (keep[k]) {
      ++inliers;
      cells.insert(int(4 * to[k].x / b.left.cols) +
                   4 * int(4 * to[k].y / b.left.rows));
    }
  if (inliers < kMinSupport || cells.size() < 3) return;
  ++stats.verified_pairs;
  for (size_t k = 0; k < matches.size(); ++k)
    if (keep[k]) proposals.push_back(matches[k]);
}

constexpr double kRevisitSeconds = 8.;

// The median of the signed residuals suppresses isolated bad depths. Also
// count how many tracks agree with it before using a short revisit.
struct Displacement {
  Pixel shift;
  size_t support = 0;
  bool coherent = false;
};

Displacement MeasureShift(const ViewProjection& camera,
                          const StereoFrame& target, const Points& points,
                          const std::vector<Match>& matches) {
  if (matches.empty()) return {};
  std::vector<float> dx, dy;
  std::vector<Pixel> residuals;
  for (const auto& m : matches) {
    Pixel prediction;
    if (!camera.Left(target.pose.Transform(points[m.point].position),
                     prediction))
      return {};
    const auto d = prediction - m.pixel;
    residuals.push_back(d);
    dx.push_back(d.x);
    dy.push_back(d.y);
  }
  const auto median = [](std::vector<float>& v) {
    auto mid = v.begin() + v.size() / 2;
    std::nth_element(v.begin(), mid, v.end());
    return *mid;
  };
  Displacement result;
  result.shift = {median(dx), median(dy)};
  const double spread = std::max(1.5, .65 * cv::norm(result.shift));
  for (const auto& d : residuals)
    if (cv::norm(d - result.shift) < spread) ++result.support;
  result.coherent =
      result.support >= kMinSupport && 3 * result.support >= 2 * matches.size();
  return result;
}

// When a fast crossing only lasts a fraction of the probe interval, look
// for two confirmations on *other* exposures from both passes. Allow a
// reverse traverse. Duplicated stationary views cannot supply a baseline.
bool ConfirmCrossing(const ViewProjection& camera, const Frames& views,
                     const std::vector<Source>& sources, const Points& points,
                     double scale, size_t i, size_t j, Pixel shift,
                     ImageCache& cache, const std::function<void()>& checkpoint,
                     ReobservationStats& stats) {
  const auto neighbors = [&](size_t index) {
    std::vector<size_t> result;
    const auto& ref = views[index];
    for (int step : {-1, 1, -2, 2, -3, 3}) {
      const auto k = static_cast<int64_t>(index) + step;
      if (k < 0 || static_cast<size_t>(k) >= views.size()) continue;
      const auto& view = views[k];
      if (sources[k].depth <= 0. ||
          std::abs(view.timestamp - ref.timestamp) > 1250000000)
        continue;
      const double angle =
          Eigen::AngleAxisd(view.pose.rotation * ref.pose.rotation.transpose())
              .angle();
      if (angle >= .01 || (view.pose.Center() - ref.pose.Center()).norm() >=
                              .01 * sources[k].depth)
        result.push_back(k);
    }
    return result;
  };
  auto hosts = neighbors(j);
  if (hosts.size() < 2) return false;
  int confirmed = 0;
  for (const auto k : neighbors(i)) {
    const auto& target = views[k];
    if (checkpoint) checkpoint();
    const auto image = cache.Get(target.id);
    std::unordered_set<int> observed;
    for (const auto& o : target.observations) observed.insert(o.point);
    for (auto host = hosts.begin(); host != hosts.end(); ++host) {
      const auto& frame = views[*host];
      if (std::abs(frame.timestamp - target.timestamp) * 1.e-9 <
          kRevisitSeconds)
        continue;
      std::vector<Match> matches;
      MatchPair(sources[*host], cache, frame.id, *image, camera, target.pose, points,
                scale, observed, matches, stats);
      const auto d = MeasureShift(camera, target, points, matches);
      if (!d.coherent || cv::norm(d.shift) <= 3. ||
          cv::norm(d.shift - shift) > .5 * cv::norm(shift))
        continue;
      if (++confirmed == 2) return true;
      hosts.erase(host);
      break;
    }
  }
  return false;
}

// A large drift can put a loop outside the original search region. Use
// the improved geometry and fresh pixels, testing independent exposures
// before paying for a second pass. Only geometrically verified matches
// vote. The probe never changes an observation.
bool NeedsRevisit(const StereoSequence& reader, const Frames& views,
                  const std::vector<Source>& sources, const Points& points,
                  double scale, ImageCache& cache,
                  const std::function<void()>& checkpoint,
                  ReobservationStats& stats) {
  const ViewProjection camera(reader);
  // Disjoint pairs prevent a single wrong host from confirming itself
  // repeatedly, including when the search direction is reversed.
  std::vector<int64_t> used;
  constexpr int64_t separation = 1250000000;
  const auto nearby = [&](int64_t stamp) {
    return std::any_of(used.begin(), used.end(), [&](int64_t other) {
      return std::abs(stamp - other) < separation;
    });
  };
  int64_t next = views.front().timestamp;
  for (size_t i = 0; i < views.size(); ++i) {
    const auto& target = views[i];
    if (target.timestamp < next || target.observations.size() < kMinSupport ||
        nearby(target.timestamp))
      continue;
    next = target.timestamp + separation;
    const auto candidates = Candidates(target, views, sources, kRevisitSeconds);
    if (candidates.empty()) continue;
    if (checkpoint) checkpoint();
    const auto image = cache.Get(target.id);
    std::unordered_set<int> observed;
    for (const auto& o : target.observations) observed.insert(o.point);
    for (size_t k = 0; k < std::min<size_t>(4, candidates.size()); ++k) {
      const size_t j = candidates[k];
      if (nearby(views[j].timestamp)) continue;
      std::vector<Match> matches;
      MatchPair(sources[j], cache, views[j].id, *image, camera, target.pose, points, scale,
                observed, matches, stats);
      const auto d = MeasureShift(camera, target, points, matches);
      if (d.coherent && cv::norm(d.shift) > 4. &&
          ConfirmCrossing(camera, views, sources, points, scale, i, j, d.shift,
                          cache, checkpoint, stats)) {
        stats.revisit_support = 3;
        return true;
      }
      if (cv::norm(d.shift) > 3.) {
        used.push_back(views[j].timestamp);
        used.push_back(target.timestamp);
        stats.revisit_support = used.size() / 2;
        if (stats.revisit_support >= 3) return true;
        break;
      }
    }
  }
  return false;
}

void Link(const StereoSequence& reader, Frames& views,
          const std::vector<Source>& sources, const Points& points,
          double scale, double minimum_age, ImageCache& cache,
          const std::function<void()>& checkpoint, ReobservationStats& stats,
          size_t first = 0, size_t max_sources = 12,
          int64_t diversity_ns = 1250000000) {
  for (size_t i = first; i < views.size(); ++i) {
    auto& target = views[i];
    if (checkpoint) checkpoint();
    if (target.status == "placeholder" || target.status == "imu_bridge")
      continue;
    auto candidates =
        Candidates(target, views, sources, minimum_age, diversity_ns);
    if (candidates.size() > max_sources) candidates.resize(max_sources);
    if (candidates.empty()) continue;
    const auto image = cache.Get(target.id);
    std::unordered_set<int> observed;
    for (const auto& o : target.observations) observed.insert(o.point);
    std::vector<Match> proposals;
    for (auto j : candidates) {
      MatchPair(sources[j], cache, views[j].id, *image, ViewProjection(reader),
                target.pose, points, scale, observed, proposals, stats);
    }
    std::stable_sort(
        proposals.begin(), proposals.end(),
        [](const auto& a, const auto& b) { return a.quality > b.quality; });
    for (const auto& m : proposals) {
      if (!observed.insert(m.point).second) continue;
      if (std::any_of(
              target.observations.begin(), target.observations.end(),
              [&](const auto& o) { return cv::norm(o.pixel - m.pixel) < 2.; }))
        continue;
      target.observations.push_back({m.point, m.pixel});
      ++stats.linked;
    }
  }
}

struct Opportunity {
  size_t index;
  WideOverlap overlap;
};

// Choose by predicted shared surface area, not just the relative angle.
// Time diversity keeps a stationary burst from consuming all the slots.
void SelectOpportunities(std::vector<Opportunity>& opportunities,
                         const Frames& views, size_t limit) {
  std::stable_sort(opportunities.begin(), opportunities.end(),
                   [](const auto& a, const auto& b) {
                     return a.overlap.score > b.overlap.score;
                   });
  std::vector<Opportunity> selected;
  for (auto& candidate : opportunities) {
    const auto t = views[candidate.index].timestamp;
    if (std::any_of(selected.begin(), selected.end(), [&](const auto& other) {
          return std::abs(views[other.index].timestamp - t) < 2000000000;
        }))
      continue;
    selected.push_back(std::move(candidate));
    if (selected.size() == limit) break;
  }
  opportunities.swap(selected);
}

struct Crossing {
  size_t host, target;
  WideRevisit match;
  Vector3 OrderedShift() const {
    return host < target ? match.correction : -match.correction;
  }
};

// Check against two *other* pairs. Both visits must move. Reversing the
// direction of the search or repeating a still exposure cannot be evidence.
bool IndependentSupport(const Frames& views, double scale,
                        const std::vector<Crossing>& crossings,
                        const Crossing& proposal) {
  const auto different = [&](size_t a, size_t b) {
    const auto& x = views[a];
    const auto& y = views[b];
    return std::abs(x.timestamp - y.timestamp) >= 180000000 &&
           (scale * (x.pose.Center() - y.pose.Center()).norm() > .03 ||
            (x.pose.rotation - y.pose.rotation).norm() > .03);
  };
  const auto independent = [&](const Crossing& a, const Crossing& b) {
    return different(std::min(a.host, a.target), std::min(b.host, b.target)) &&
           different(std::max(a.host, a.target), std::max(b.host, b.target)) &&
           (a.OrderedShift() - b.OrderedShift()).norm() <
               .06 + .15 * std::min(a.match.correction.norm(),
                                    b.match.correction.norm());
  };
  const Crossing* witness = nullptr;
  for (const auto& other : crossings) {
    if (!independent(proposal, other)) continue;
    if (!witness)
      witness = &other;
    else if (independent(*witness, other))
      return true;
  }
  return false;
}

void LinkWideViews(const StereoSequence& reader, Frames& views,
                   const std::vector<Source>& sources, const Points& points,
                   double scale, ImageCache& cache,
                   const std::function<void()>& checkpoint,
                   ReobservationStats& stats) {
  const ViewProjection camera(reader);
  if (!camera.raw()) return;
  std::vector<size_t> support(points.size());
  std::vector<std::unordered_set<int>> used(views.size());
  for (size_t i = 0; i < views.size(); ++i) {
    for (const auto& o : views[i].observations) {
      used[i].insert(o.point);
      if (o.weight >= .4) ++support[o.point];
    }
  }

  const cv::Size size(reader.leftGeometry().width(),
                      reader.leftGeometry().height());
  std::vector<Crossing> crossings;
  for (size_t i = 0; i < views.size(); ++i) {
    if (checkpoint) checkpoint();
    const auto& host = views[i];
    std::vector<Observation> mature;
    for (const auto& o : sources[i].pixels)
      if (support[o.point] >= 3) mature.push_back(o);
    if (mature.size() < kMinSupport) continue;
    std::vector<Opportunity> opportunities;
    for (size_t j = 0; j < views.size(); ++j) {
      const auto& target = views[j];
      if (sources[j].depth <= 0. ||
          std::abs(target.timestamp - host.timestamp) * 1.e-9 < kRevisitSeconds)
        continue;
      auto overlap = PredictOverlap(camera, size, host.pose, target.pose,
                                    mature, points, scale);
      if (overlap.score > 0.) opportunities.push_back({j, std::move(overlap)});
    }
    SelectOpportunities(opportunities, views, 3);
    if (opportunities.empty()) continue;
    const auto a = cache.Get(host.id);
    for (auto& opportunity : opportunities) {
      const size_t j = opportunity.index;
      auto& guesses = opportunity.overlap.predictions;
      guesses.erase(std::remove_if(guesses.begin(), guesses.end(),
                                   [&](const auto& guess) {
                                     return used[j].count(guess.point);
                                   }),
                    guesses.end());
      if (guesses.size() < kMinSupport) continue;
      if (checkpoint) checkpoint();
      ++stats.wide_pairs;
      auto b = cache.Get(views[j].id);
      auto result = MatchWideView(camera, opportunity.overlap, a->left, b->left,
                                  host.pose, views[j].pose, points, scale);
      if (result.matches.empty()) continue;
      ++stats.wide_verified;
      if (result.median_error > 2.5)
        crossings.push_back({i, j, std::move(result)});
    }
  }

  // Only transfer measured pixels. Do not spend a pixel twice or give
  // the fitted translation an independent weight in the VI objective.
  std::vector<std::vector<WideRevisit::Match>> links(views.size());
  for (const auto& pair : crossings) {
    if (!IndependentSupport(views, scale, crossings, pair)) continue;
    ++stats.wide_confirmed;
    auto& dest = links[pair.target];
    dest.insert(dest.end(), pair.match.matches.begin(),
                pair.match.matches.end());
  }
  for (size_t i = 0; i < links.size(); ++i) {
    auto& added = links[i];
    std::stable_sort(added.begin(), added.end(),
                     [](const auto& a, const auto& b) {
                       return a.correlation > b.correlation;
                     });
    auto& obs = views[i].observations;
    for (const auto& m : added) {
      if (used[i].count(m.point) ||
          std::any_of(obs.begin(), obs.end(), [&](const auto& o) {
            return cv::norm(o.pixel - m.pixel) < 2.;
          }))
        continue;
      obs.push_back({m.point, m.pixel, -1, -1, .65f});
      used[i].insert(m.point);
      ++stats.wide_linked;
      ++stats.linked;
    }
  }
}
}  // namespace

void LinkViews(const StereoSequence& reader, Frames& views,
               const Points& points, double scale,
               const std::function<void()>& checkpoint,
               ReobservationStats& stats) {
  ImageCache cache(reader, true);
  Link(reader, views, Prepare(ViewProjection(reader), views, points), points,
       scale, 1.5, cache, checkpoint, stats);
}

bool RecoverRevisits(const StereoSequence& reader, Frames& views,
                     const Points& points, double scale,
                     const std::function<void()>& checkpoint,
                     ReobservationStats& stats) {
  if (views.empty() ||
      (views.back().timestamp - views.front().timestamp) * 1.e-9 <
          kRevisitSeconds)
    return false;
  const auto sources = Prepare(ViewProjection(reader), views, points);
  ImageCache cache(reader, true);
  const size_t before = stats.linked;
  if (NeedsRevisit(reader, views, sources, points, scale, cache, checkpoint,
                   stats))
    Link(reader, views, sources, points, scale, kRevisitSeconds, cache,
         checkpoint, stats);
  LinkWideViews(reader, views, sources, points, scale, cache, checkpoint,
                stats);
  return stats.linked != before;
}

namespace {
using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix2d;

double Interpolate(const cv::Mat& a, const Vec2& p) {
  const int i = static_cast<int>(p.x()), j = static_cast<int>(p.y());
  const auto* row = a.ptr<uchar>(j) + i;
  const double s = p.x() - i, t = p.y() - j;
  const double u = row[0] + (row[1] - row[0]) * s;
  row += a.step;
  return u + t * (row[0] + (row[1] - row[0]) * s - u);
}

// A single host patch limits accumulated drift from chained LK. Warp a
// small fronto-parallel surface in the host, then solve for translation,
// gain and offset. A poor photometric fit never creates a new observation.
class Patch {
 public:
  bool Read(const cv::Mat& a, Pixel x) {
    if (!Inside(a, x, kRadius + 1)) return false;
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
    if (!warp.allFinite() || warp.determinant() < .25 ||
        warp.determinant() > 4.)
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
  static constexpr int kRadius = 5;
  struct Sample {
    Vec2 delta;
    double value, weight;
  };
  std::array<Sample, (2 * kRadius + 1) * (2 * kRadius + 1)> values_;
};

struct Ray {
  const StereoFrame* frame;
  Observation* observation;
  double score = 0.;
};

void AlignTrack(const ViewProjection& camera, ImageCache& cache,
                const Vector3& x, std::vector<Ray>& track,
                ReobservationStats& stats) {
  Vector3 center = Vector3::Zero();
  for (const auto& r : track) center += r.frame->pose.Center();
  center /= track.size();
  const double range = std::max(1.e-8, (x - center).norm());
  for (auto& r : track) {
    const auto& pose = r.frame->pose;
    const Vector3 local = pose.Transform(x);
    const double error = camera.Error(local, r.observation->pixel);
    r.score = (pose.Center() - center).norm() / range + .13 * error +
              .25 * (1. - local.z() / local.norm());
  }
  std::stable_sort(track.begin(), track.end(), [](const Ray& a, const Ray& b) {
    return a.score < b.score;
  });
  Patch patch;
  const auto host = std::find_if(track.begin(), track.end(), [&](const Ray& r) {
    return patch.Read(cache.Get(r.frame->id)->left, r.observation->pixel);
  });
  if (host == track.end()) return;
  const auto& anchor = host->frame->pose;
  const Vector3 ray = (x - anchor.Center()).normalized();
  for (auto& r : track) {
    if (r.observation == host->observation) continue;
    auto& o = *r.observation;
    const auto& pose = r.frame->pose;
    const auto image = cache.Get(r.frame->id);
    const auto warp = camera.Warp(x, anchor, pose);
    Pixel q = o.pixel;
    if ((x - pose.Center()).normalized().dot(ray) < .85 ||
        !patch.Align(image->left, warp, q)) {
      o.weight *= .2f;
      ++stats.rejected;
      continue;
    }
    if (o.right >= 0) {
      Pixel right(o.right, camera.raw() ? o.right_y : o.pixel.y);
      const auto stereo =
          camera.raw() ? camera.Warp(x, anchor, pose, true) : warp;
      if (image->right.empty() || !patch.Align(image->right, stereo, right) ||
          !camera.StereoMatch(q, right, .75)) {
        o.right = o.right_y = -1.f;
      } else {
        o.right = right.x;
        o.right_y = right.y;
      }
    }
    o.pixel = q;
    ++stats.aligned;
  }
}
}  // namespace

void AlignTracks(const StereoSequence& reader, Frames& views,
                 const Points& points, const std::function<void()>& checkpoint,
                 ReobservationStats& stats) {
  ImageCache cache(reader, false);
  std::vector<std::vector<Ray>> tracks(points.size());
  for (auto& view : views)
    for (auto& o : view.observations) tracks.at(o.point).push_back({&view, &o});
  for (size_t i = 0; i < tracks.size(); ++i) {
    if (checkpoint && i % 128 == 0) checkpoint();
    if (tracks[i].size() < 2) continue;
    AlignTrack(ViewProjection(reader), cache, points[i].position, tracks[i],
               stats);
  }
}

namespace {
// A projected match is a new measurement, unlike realigning a known
// correspondence. Reserve its neighbourhood across all tracks, including
// weak observations that are not eligible to serve as a patch host.
struct SearchTarget {
  Vector3 center;
  cv::Mat1b occupied;
  std::vector<Observation> additions;

  bool Available(Pixel p) const {
    return Inside(occupied, p * .25f, 2) &&
           !occupied(static_cast<int>(p.y / 4), static_cast<int>(p.x / 4));
  }
  void Reserve(Pixel p) {
    if (!Inside(occupied, p * .25f, 2)) return;
    const int x = static_cast<int>(p.x / 4);
    const int y = static_cast<int>(p.y / 4);
    occupied(cv::Rect(x - 1, y - 1, 3, 3)).setTo(1);
  }
};
using Hit = std::pair<size_t, const Observation*>;

// Select a well-observed surface, close to the centroid of its observing
// cameras. A track without real angular baseline cannot guide a search.
const Hit* PatchHost(const ViewProjection& camera, const Frames& frames,
                     const std::vector<SearchTarget>& targets, const Vector3& x,
                     const std::vector<Hit>& track) {
  Vector3 mean = Vector3::Zero(), ray = Vector3::Zero();
  double baseline = 0.;
  size_t good = 0;
  for (const auto& [i, hit] : track) {
    if (hit->weight < .45) continue;
    const Vector3 direction = (x - targets[i].center).normalized();
    if (good == 0) ray = direction;
    ++good;
    baseline = std::max(baseline, ray.cross(direction).norm());
    mean += targets[i].center;
  }
  if (good < 3 || baseline < .025) return nullptr;
  mean /= good;
  const Hit* host = nullptr;
  double best = std::numeric_limits<double>::infinity();
  for (const auto& hit : track) {
    if (hit.second->weight < .45) continue;
    const size_t i = hit.first;
    const Vector3 local = frames[i].pose.Transform(x);
    const double error = camera.Error(local, hit.second->pixel);
    const double score = (targets[i].center - mean).norm() / local.norm() +
                         .25 * (error + 1. - local.z() / local.norm());
    if (score < best) {
      host = &hit;
      best = score;
    }
  }
  return host;
}

void Refind(const ViewProjection& camera, const Frames& frames,
            const Vector3& x, const std::vector<Hit>& track, const Hit& host,
            double scale, ImageCache& cache, std::vector<SearchTarget>& targets,
            ReobservationStats& stats, size_t first, float weight) {
  const auto& anchor = frames[host.first];
  const Pixel pixel = host.second->pixel;
  const double range = (x - targets[host.first].center).norm();
  const Vector3 ray = (x - targets[host.first].center) / range;
  std::vector<std::pair<double, size_t>> ranked;
  for (size_t i = first; i < frames.size(); ++i) {
    const auto& view = frames[i];
    const auto& dst = targets[i];
    if (dst.additions.size() >= 140 || view.status == "placeholder" ||
        view.status == "imu_bridge")
      continue;
    const Vector3 delta = x - dst.center;
    const double r = delta.norm(), ratio = r / range;
    if (ratio < .58 || ratio > 1.7 || ray.dot(delta) < .91 * r) continue;
    const Vector3 local = view.pose.Transform(x);
    Pixel projected;
    if ((!camera.raw() && local.z() < .4 * r) ||
        !camera.Left(local, projected) || !dst.Available(projected))
      continue;
    if (std::any_of(track.begin(), track.end(), [&](const auto& hit) {
          return std::abs(view.timestamp - frames[hit.first].timestamp) <
                 400000000;
        }))
      continue;
    double score = std::abs(std::log(ratio)) + .8 * (ray - delta / r).norm() +
                   .35 * (1. - local.z() / r);
    if (std::abs(view.timestamp - anchor.timestamp) < 2500000000LL)
      score += .25;
    ranked.emplace_back(score, i);
  }
  if (ranked.empty()) return;
  std::sort(ranked.begin(), ranked.end());
  const auto source = cache.Get(anchor.id);
  Patch patch;
  if (!patch.Read(source->left, pixel)) return;
  int attempts = 0;
  std::vector<int64_t> accepted;
  for (const auto& candidate : ranked) {
    if (attempts >= 18 || accepted.size() >= 6) break;
    const size_t i = candidate.second;
    const auto& view = frames[i];
    if (std::any_of(accepted.begin(), accepted.end(), [&](auto stamp) {
          return std::abs(view.timestamp - stamp) < 1000000000;
        }))
      continue;
    ++attempts;
    ++stats.searches;
    auto& dst = targets[i];
    const auto image = cache.Get(view.id);
    const auto warp = camera.Warp(x, anchor.pose, view.pose);
    const Vector3 local = view.pose.Transform(x);
    Pixel expected;
    if (!camera.Left(local, expected)) continue;
    Pixel q = expected, back = pixel;
    Patch reverse;
    if (!patch.Align(image->left, warp, q, .946) || !dst.Available(q) ||
        cv::norm(q - expected) > 2.5 || !reverse.Read(image->left, q) ||
        !reverse.Align(source->left, warp.inverse(), back, .936) ||
        cv::norm(back - pixel) > .3)
      continue;
    Observation observation{host.second->point, q};
    observation.weight = weight;
    if (!image->right.empty()) {
      Pixel right = q;
      // A raw right image has its own optical axis and distortion.
      // Failure to find a right match does not invalidate the left ray.
      bool predicted = true;
      if (camera.raw())
        predicted = camera.Right(scale * local, right);
      else
        right.x -= camera.nominal().fx * camera.nominal().baseline /
                   (scale * local.z());
      const auto stereo =
          camera.raw() ? camera.Warp(x, anchor.pose, view.pose, true, scale)
                       : warp;
      if (predicted && patch.Align(image->right, stereo, right, .92) &&
          camera.StereoMatch(q, right, .6)) {
        observation.right = right.x;
        observation.right_y = right.y;
      }
    }
    ++stats.refound;
    dst.Reserve(q);
    dst.additions.push_back(observation);
    accepted.push_back(view.timestamp);
  }
}

void Reproject(const StereoSequence& reader, Frames& views,
               const Points& points, double scale,
               const std::function<void()>& checkpoint,
               ReobservationStats& stats, ImageCache& cache, size_t first,
               float weight) {
  if (first >= views.size()) return;
  const auto size = cache.Get(views[first].id)->left.size();
  std::vector<std::vector<Hit>> tracks(points.size());
  std::vector<SearchTarget> targets(views.size());
  for (size_t i = 0; i < views.size(); ++i) {
    auto& dst = targets[i];
    dst.center = views[i].pose.Center();
    if (i >= first)
      dst.occupied = cv::Mat1b::zeros(size.height / 4, size.width / 4);
    for (const auto& o : views[i].observations) {
      tracks.at(o.point).emplace_back(i, &o);
      if (i >= first) dst.Reserve(o.pixel);
    }
  }
  for (size_t k = 0; k < tracks.size(); ++k) {
    if (checkpoint && k % 128 == 0) checkpoint();
    if (tracks[k].size() < 3) continue;
    const auto& x = points[k].position;
    const auto* host =
        PatchHost(ViewProjection(reader), views, targets, x, tracks[k]);
    if (host)
      Refind(ViewProjection(reader), views, x, tracks[k], *host, scale, cache,
             targets, stats, first, weight);
  }
  // Keep all host pointers and search evidence immutable until the end.
  for (size_t i = first; i < views.size(); ++i) {
    auto& out = views[i].observations;
    const auto& extra = targets[i].additions;
    out.insert(out.end(), extra.begin(), extra.end());
  }
}

}  // namespace

void RefindTracks(const StereoSequence& reader, Frames& views,
                  const Points& points, double scale,
                  const std::function<void()>& checkpoint,
                  ReobservationStats& stats) {
  ImageCache cache(reader, false);
  Reproject(reader, views, points, scale, checkpoint, stats, cache, 0, 1.f);
}

void BindActiveSightings(const std::unordered_map<int, size_t>& slots,
                         bool fresh, std::vector<Observation>& pixels,
                         std::vector<MapSighting>& fixed) {
  fixed.erase(
      std::remove_if(
          fixed.begin(), fixed.end(),
          [&](const MapSighting& hit) {
            const auto active = slots.find(hit.id);
            if (active == slots.end()) return false;
            const int point = static_cast<int>(active->second);
            // A track re-entering later retires the stale fixed constraint.
            // Do not retroactively create observations on accepted exposures.
            if (fresh &&
                std::none_of(pixels.begin(), pixels.end(), [&](const auto& o) {
                  return o.point == point ||
                         cv::norm(o.pixel - hit.pixel) < 2.5;
                })) {
              Observation pixel{point, hit.pixel};
              pixel.weight = .75f;
              pixels.push_back(pixel);
            }
            return true;
          }),
      fixed.end());
}

struct HistoryPatches::Impl {
  const StereoSequence& reader;
  ImageCache images, flow;
  ObservationNoise noise;
  double sigma;

  // Only poses, filtered rays and mature 3-D anchors survive eviction.
  // The decoded pyramids have a separate, byte-bounded LRU.
  Frames poses;
  std::vector<Source> sources;
  struct Geometry {
    Points points;
    std::vector<int> ids;
    std::vector<ArchivedPrecision> precision;
  };
  std::vector<Geometry> geometry;
  Frames recent;
  Geometry active;

  Impl(const StereoSequence& sequence, const StereoConfig& config)
      : reader(sequence),
        images(sequence, false, 64ULL * 1024 * 1024),
        flow(sequence, true, 64ULL * 1024 * 1024, &images),
        noise(config.pixel_noise, ViewProjection(sequence).raw()
                                      ? "raw_sensor_pixel"
                                      : "rectified_pixel"),
        sigma(config.visual_sigma) {}
};

HistoryPatches::HistoryPatches(const StereoSequence& reader,
                               const StereoConfig& config)
    : impl_(std::make_unique<Impl>(reader, config)) {}
HistoryPatches::~HistoryPatches() = default;

cv::Mat HistoryPatches::LeftImage(int frame) {
  return impl_->images.Get(frame)->left;
}

std::vector<Observation> HistoryPatches::LoopPixels(
    int host, int target, const CameraPose& target_from_host,
    const std::vector<Observation>& pixels,
    const std::vector<Landmark>& points_in_host) {
  auto& h = *impl_;
  const auto destination = h.flow.Get(target);
  std::vector<Match> matches;
  ReobservationStats stats;
  MatchPair({Matrix3::Identity(), pixels}, h.flow, host, *destination,
            ViewProjection(h.reader), target_from_host, points_in_host, 1.,
            {}, matches, stats);
  std::vector<Observation> result;
  result.reserve(matches.size());
  for (const auto& m : matches) result.push_back({m.point, m.pixel});
  return result;
}

void HistoryPatches::ClearHosts() {
  impl_->poses.clear();
  impl_->sources.clear();
  impl_->geometry.clear();
  impl_->recent.clear();
  impl_->active = {};
}

HistoryPatches::Recent HistoryPatches::ExtractRecent() {
  return {std::move(impl_->recent), std::move(impl_->active.points),
          std::move(impl_->active.ids)};
}

void HistoryPatches::InstallRecent(Recent recent) {
  impl_->recent = std::move(recent.views);
  impl_->active.points = std::move(recent.points);
  impl_->active.ids = std::move(recent.ids);
}

void HistoryPatches::RememberRecent(const Frames& views, const Points& points,
                                    const std::vector<int>& ids,
                                    const std::vector<size_t>& support,
                                    size_t budget) {
  auto& h = *impl_;
  h.recent.clear();
  h.active.points.clear();
  h.active.ids.clear();
  const ViewProjection camera(h.reader);
  // Keep the last four exposures that passed the joint pixel gate.
  // Copy only rays and compact local indices. No map or session bindings
  // can outlive the graph that validated them.
  for (auto it = views.rbegin(); it != views.rend() && h.recent.size() < 4;
       ++it) {
    if (it->status == "placeholder" || it->status == "imu_bridge") continue;
    const size_t begin = h.active.ids.size();
    StereoFrame host;
    host.id = it->id;
    host.timestamp = it->timestamp;
    host.pose = it->pose;
    for (const auto& o : it->observations) {
      if (h.active.ids.size() >= budget) break;
      if (support[o.point] < 3 || o.weight < .5) continue;
      const auto& x = points[o.point];
      const auto local = host.pose.Transform(x.position);
      if (camera.Depth(local) < .18 || camera.Error(local, o.pixel) > 1.)
        continue;
      host.observations.push_back(
          {static_cast<int>(h.active.ids.size()), o.pixel});
      h.active.ids.push_back(ids[o.point]);
      h.active.points.push_back(x);
    }
    if (host.observations.size() < kMinSupport) {
      h.active.ids.resize(begin);
      h.active.points.resize(begin);
    } else {
      h.recent.push_back(std::move(host));
    }
    if (h.active.ids.size() >= budget) break;
  }
}

std::vector<Observation> HistoryPatches::TrackRecent(
    int frame, int64_t timestamp, const CameraPose& camera_from_metric) {
  auto& h = *impl_;
  if (h.recent.empty() || timestamp <= h.recent.front().timestamp) return {};
  auto views = h.recent;
  auto& target = views.emplace_back();
  target.id = frame;
  target.timestamp = timestamp;
  target.pose = camera_from_metric;
  // LK is seeded by the predicted IMU pose. Both directions, normalized
  // correlation, epipolar consensus and image coverage still have to pass.
  ReobservationStats stats;
  Link(h.reader, views,
       Prepare(ViewProjection(h.reader), views, h.active.points),
       h.active.points, 1., .04, h.flow, {}, stats, h.recent.size(), 4,
       150000000);
  auto matches = std::move(target.observations);
  for (auto& hit : matches) hit.point = h.active.ids.at(hit.point);
  return matches;
}

void HistoryPatches::Remember(const Frames& views, const Points& points,
                              const std::vector<int>& ids) {
  auto& bank = *impl_;
  const auto& host = views.front();
  if (!bank.poses.empty() &&
      host.timestamp - bank.poses.back().timestamp < 799999000)
    return;
  const ViewProjection camera(bank.reader);
  // A small residual alone is insufficient at low parallax. Require four
  // consistent views with a separated camera centre before fixing depth.
  struct Evidence {
    LandmarkPrecision precision;
    size_t views = 0;
    bool baseline = false;
  };
  std::vector<Evidence> evidence(points.size());
  const auto center = host.pose.Center();
  for (const auto& view : views) {
    for (const auto& o : view.observations) {
      const auto& x = points[o.point].position;
      if (o.weight < .4 || camera.Error(view.pose.Transform(x), o.pixel) > .9)
        continue;
      auto& hit = evidence[o.point];
      ++hit.views;
      hit.precision.Observe(camera, bank.noise, view.pose, x, o);
      if (!hit.baseline)
        hit.baseline = (x - center)
                           .normalized()
                           .cross((x - view.pose.Center()).normalized())
                           .squaredNorm() >= .025 * .025;
    }
  }
  Source rays;
  rays.rotation = host.pose.rotation;
  Impl::Geometry geometry;
  std::vector<double> depths;
  for (const auto& o : host.observations) {
    const auto& hit = evidence[o.point];
    if (hit.views < 4 || !hit.baseline || o.weight < .5) continue;
    const auto p = host.pose.Transform(points[o.point].position);
    if (camera.Depth(p) < .3 || camera.Error(p, o.pixel) > .55) continue;
    // A sole camera obtains range information through parallax. Keep
    // its larger pixel-noise floor and reject singular triangulations.
    const auto precision = hit.precision.Freeze(bank.sigma);
    if (!precision) continue;
    geometry.precision.push_back(*precision);
    rays.pixels.push_back({static_cast<int>(geometry.points.size()), o.pixel});
    geometry.points.push_back(points[o.point]);
    geometry.ids.push_back(ids.at(o.point));
    depths.push_back(camera.Depth(p));
  }
  if (depths.size() < 2 * kMinSupport) return;
  auto middle = depths.begin() + depths.size() / 2;
  std::nth_element(depths.begin(), middle, depths.end());
  rays.depth = *middle;
  constexpr size_t kHosts = 192;
  if (bank.poses.size() == kHosts) {
    bank.poses.erase(bank.poses.begin());
    bank.sources.erase(bank.sources.begin());
    bank.geometry.erase(bank.geometry.begin());
  }
  auto& saved = bank.poses.emplace_back();
  saved.id = host.id;
  saved.timestamp = host.timestamp;
  saved.pose = host.pose;
  bank.sources.push_back(std::move(rays));
  bank.geometry.push_back(std::move(geometry));
}

std::vector<MapSighting> HistoryPatches::Revisit(
    const StereoFrame& target, const std::function<void()>& checkpoint) {
  auto& bank = *impl_;
  auto candidates = Candidates(target, bank.poses, bank.sources);
  if (candidates.empty()) return {};
  if (candidates.size() > 4) candidates.resize(4);
  const auto current = bank.flow.Get(target.id);
  std::unordered_set<int> observed;
  for (const auto& o : target.observations) observed.insert(o.point);
  struct Proposal {
    MapSighting hit;
    double quality;
  };
  std::vector<Proposal> proposals;
  const ViewProjection camera(bank.reader);
  ReobservationStats stats;
  for (const auto i : candidates) {
    if (checkpoint) checkpoint();
    const auto& geometry = bank.geometry[i];
    std::unordered_set<int> skip;
    for (size_t k = 0; k < geometry.ids.size(); ++k)
      if (observed.count(geometry.ids[k])) skip.insert(static_cast<int>(k));
    std::vector<Match> matches;
    MatchPair(bank.sources[i], bank.flow, bank.poses[i].id, *current, camera, target.pose,
              geometry.points, 1., skip, matches, stats);
    for (const auto& m : matches) {
      if (m.quality < .87) continue;
      const auto& x = geometry.points[m.point].position;
      const auto w = geometry.precision.at(m.point).Whitening(
          camera, bank.noise, target.pose, x);
      if (!w) continue;
      MapSighting sighting{geometry.ids[m.point], x, m.pixel, *w};
      proposals.push_back({sighting, m.quality});
    }
  }
  std::stable_sort(
      proposals.begin(), proposals.end(),
      [](const auto& a, const auto& b) { return a.quality > b.quality; });
  std::vector<MapSighting> result;
  // Old and live associations must not spend the same pixel twice.
  for (const auto& p : proposals) {
    if (!observed.insert(p.hit.id).second) continue;
    if (std::any_of(target.observations.begin(), target.observations.end(),
                    [&](const auto& o) {
                      return cv::norm(o.pixel - p.hit.pixel) < 2.5;
                    }) ||
        std::any_of(result.begin(), result.end(), [&](const auto& o) {
          return cv::norm(o.pixel - p.hit.pixel) < 5.;
        }))
      continue;
    result.push_back(p.hit);
    if (result.size() >= 55) break;
  }
  if (result.size() < 8) result.clear();
  return result;
}

void HistoryPatches::Align(Frames& views, const Points& points, size_t first,
                           bool recover,
                           const std::function<void()>& checkpoint) {
  ReobservationStats stats;
  if (recover)
    Link(impl_->reader, views,
         Prepare(ViewProjection(impl_->reader), views, points), points, 1., 1.5,
         impl_->flow, checkpoint, stats, first, 6);

  // Older observations have already been aligned. Always look backwards
  // and favour an early host to avoid accumulating frame-to-frame LK drift.
  auto& cache = impl_->images;
  const ViewProjection camera(impl_->reader);
  std::vector<std::vector<std::pair<size_t, Pixel>>> tracks(points.size());
  for (size_t i = 0; i < views.size(); ++i) {
    auto& view = views[i];
    if (i >= first && checkpoint) checkpoint();
    const auto image = i < first ? nullptr : cache.Get(view.id);
    for (auto& o : view.observations) {
      auto& track = tracks.at(o.point);
      if (image && !track.empty()) {
        const auto& x = points[o.point].position;
        const double range = (x - view.pose.Center()).norm();
        double best = std::numeric_limits<double>::infinity();
        const CameraPose* host = nullptr;
        size_t index = 0;
        for (size_t k = 0; k < track.size(); ++k) {
          const auto& pose = views[track[k].first].pose;
          const double baseline = (pose.Center() - view.pose.Center()).norm();
          if (baseline >= .35 * range) continue;
          const double score = baseline / range + .1 * k;
          if (score < best) {
            best = score;
            host = &pose;
            index = k;
          }
        }
        if (host) {
          const auto& hit = track[index];
          Patch patch;
          if (patch.Read(cache.Get(views[hit.first].id)->left, hit.second)) {
            const auto warp = camera.Warp(x, *host, view.pose);
            Pixel pixel = o.pixel;
            if (patch.Align(image->left, warp, pixel)) {
              o.pixel = pixel;
              if (o.right >= 0) {
                Pixel right(o.right, o.right_y >= 0 ? o.right_y : pixel.y);
                const auto stereo = camera.raw()
                                        ? camera.Warp(x, *host, view.pose, true)
                                        : warp;
                if (!image->right.empty() &&
                    patch.Align(image->right, stereo, right) &&
                    camera.StereoMatch(pixel, right, .75)) {
                  o.right = right.x;
                  o.right_y = right.y;
                } else {
                  o.right = o.right_y = -1;
                }
              }
            } else {
              o.weight *= .4f;
            }
          }
        }
      }
      if (o.weight >= .5) track.emplace_back(i, o.pixel);
    }
  }
  // Only search the newly arrived exposures. A projected match has no
  // independent epipolar consensus, so use a wider pixel uncertainty.
  if (recover)
    Reproject(impl_->reader, views, points, 1., checkpoint, stats, cache, first,
              .8f);
}
}  // namespace keyframe::inertial
