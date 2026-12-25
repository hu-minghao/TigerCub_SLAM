#include <algorithm>
#include <limits>
#include <map>
#include <utility>

#include "tiger_vslam/aliases.h"
#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/local_mapping_backend.h"

namespace keyframe {
namespace {
constexpr size_t kMaxBatch = 32;
bool RecentHost(const std::vector<StereoFrame>& frames,
                const StereoFrame& current, int host) {
  return host >= 0 && host < current.id && frames[host].keyframe &&
         frames[host].timestamp < current.timestamp &&
         current.timestamp - frames[host].timestamp <=
             kCrossKeyframeMaxHostAgeNs;
}
bool Visible(const StereoModelContext& model, const CameraPose& pose,
             const Landmark& point, cv::Point2f pixel) {
  const auto& rig = model.rig();
  const Eigen::Vector2d measured(pixel.x, pixel.y);
  const auto& calibration = rig.left().calibration();
  if (!measured.allFinite() || measured.x() < 0 || measured.y() < 0 ||
      measured.x() >= calibration.width || measured.y() >= calibration.height)
    return false;
  const auto local = pose.Transform(point.position);
  const double range = local.norm();
  if (!(range >= model.minLandmarkRange() && range <= model.maxLandmarkRange()))
    return false;
  Vector3 ray;
  Eigen::Vector2d projected;
  return rig.UnprojectLeft(measured, ray) && ray.dot(local) > 0 &&
         rig.ProjectLeft(local, projected) && projected.x() >= 0 &&
         projected.y() >= 0 && projected.x() < calibration.width &&
         projected.y() < calibration.height &&
         (projected - measured).squaredNorm() <= 4;
}
bool Unoccupied(const StereoFrame& frame, cv::Point2f pixel) {
  return std::none_of(frame.observations.begin(), frame.observations.end(),
                      [&](const Observation& observation) {
                        const auto delta = observation.pixel - pixel;
                        return delta.dot(delta) <= 9;
                      });
}
}  // namespace

void LocalMappingBackend::CheckCrossKeyframeSource(
    const LocalMapToken& source) const {
  CheckAvailable();
  if (pending_ || frames_.empty() || !frames_.back().keyframe ||
      source.reference_frame != token_.reference_frame ||
      source.reference_timestamp != token_.reference_timestamp ||
      source.revision != token_.revision ||
      !AcceptMapFeedback(
          {source, source.reference_frame, source.reference_timestamp}, token_,
          {frames_, points_, keyframes_}, nullptr))
    throw std::invalid_argument(
        "Cross-keyframe write requires current keyframe");
}

size_t LocalMappingBackend::CommitCrossKeyframeLandmarks(
    const LocalMapToken& source, const std::vector<CrossKeyframeMatch>& matches,
    int keyframe) {
  if (keyframe < 0) {
    CheckCrossKeyframeSource(source);
    keyframe = frames_.back().id;
  } else {
    CheckAvailable();
    if (pending_ || source.revision != token_.revision ||
        source.reference_frame != token_.reference_frame ||
        source.reference_timestamp != token_.reference_timestamp ||
        !AcceptMapFeedback(
            {source, source.reference_frame, source.reference_timestamp},
            token_, {frames_, points_, keyframes_}, nullptr))
      throw std::invalid_argument(
          "Cross-keyframe write requires a fresh map token");
    if (static_cast<size_t>(keyframe) >= frames_.size() ||
        !frames_[keyframe].keyframe ||
        frames_.back().timestamp - frames_[keyframe].timestamp >
            kCrossKeyframeMaxHostAgeNs)
      return 0;
  }
  if (matches.empty()) return 0;
  const auto reclaimed = [&](int id) {
    return static_cast<size_t>(id) < archived_keyframe_paths_.size() &&
           !archived_keyframe_paths_[id].empty();
  };
  if (reclaimed(keyframe)) return 0;
  if (keyframe < last_cross_birth_frame_) return 0;
  const size_t previous =
      keyframe == last_cross_birth_frame_ ? last_cross_birth_count_ : 0;
  const size_t remaining = kCrossKeyframeBirthLimit - previous;
  if (!remaining) return 0;
  if (points_.size() >
      static_cast<size_t>(std::numeric_limits<int>::max()) - remaining)
    throw std::overflow_error("Too many cross-keyframe landmark slots");
  auto current = frames_[keyframe];
  std::map<int, StereoFrame> hosts;
  std::vector<Landmark> points;
  LandmarkManager::Prepared origins;
  struct HostBirth {
    int host, support;
    size_t ordinal, support_ordinal;
    double sigma, parallax;
  };
  std::vector<HostBirth> host_births;
  const auto frame = [&](int id) -> const StereoFrame& {
    const auto staged = hosts.find(id);
    return staged == hosts.end() ? frames_[id] : staged->second;
  };
  for (size_t i = 0; i < std::min(matches.size(), kCrossKeyframeBirthLimit);
       ++i) {
    if (points.size() >= remaining ||
        current.observations.size() >= max_observations_)
      break;
    const auto& match = matches[i];
    if (!RecentHost(frames_, current, match.host) ||
        !RecentHost(frames_, current, match.support_frame) ||
        reclaimed(match.host) || reclaimed(match.support_frame) ||
        match.support_frame <= match.host ||
        frames_[match.support_frame].timestamp <=
            frames_[match.host].timestamp ||
        !Unoccupied(current, match.current_pixel))
      continue;
    const auto& host = frame(match.host);
    const auto& support = frame(match.support_frame);
    if (host.observations.size() >= max_observations_ ||
        support.observations.size() >= max_observations_ ||
        !Unoccupied(host, match.host_pixel) ||
        !Unoccupied(support, match.support_pixel))
      continue;
    const auto geometry =
        TriangulateCrossKeyframe(*factory_, host.pose, current.pose,
                                 match.host_pixel, match.current_pixel);
    if (!geometry || !CheckCrossKeyframeSupport(
                         *factory_, host.pose, current.pose, support.pose,
                         geometry->world, match.support_pixel))
      continue;
    const auto id = static_cast<int>(points_.size() + points.size());
    auto& staged_host = hosts.try_emplace(match.host, host).first->second;
    auto& staged_support =
        hosts.try_emplace(match.support_frame, support).first->second;
    host_births.push_back(
        {match.host, match.support_frame, staged_host.observations.size(),
         staged_support.observations.size(), geometry->relative_sigma,
         geometry->parallax_radians});
    staged_host.observations.push_back({id, match.host_pixel, -1, -1});
    staged_support.observations.push_back({id, match.support_pixel, -1, -1});
    current.observations.push_back({id, match.current_pixel, -1, -1});
    points.push_back({geometry->world});
    const auto local = current.pose.Transform(geometry->world);
    LandmarkOrigin origin;
    origin.source = LandmarkSource::kCrossKeyframe;
    origin.birth_keyframe = current.id;
    origin.point_left = {local.x(), local.y(), local.z()};
    origins.push_back(std::move(origin));
  }
  if (points.empty()) return 0;

  std::vector<FrozenObservationFrame> records;
  size_t observations = current.observations.size();
  const size_t offset = observations - points.size();
  // Frame order guarantees the host is stamped before its supporting view.
  // Each view keeps its own measurement identity and exposure.
  for (auto& [id, host] : hosts) {
    for (const auto& birth : host_births)
      if (birth.support == id)
        host.observations[birth.support_ordinal].binding =
            hosts.at(birth.host).observations[birth.ordinal].binding;
    Stamp(host);
    ValidateFrame(host, points_.size() + points.size());
    observations += host.observations.size();
    records.push_back(FreezeObservations(host));
  }
  for (size_t i = 0; i < origins.size(); ++i) {
    auto& origin = origins[i];
    const auto& [host, support, ordinal, support_ordinal, sigma, parallax] =
        host_births[i];
    const auto& observation = hosts.at(host).observations[ordinal];
    origin.cross_keyframe = std::make_shared<const CrossKeyframeBirth>(
        CrossKeyframeBirth{host, observation, sigma, parallax, support,
                           hosts.at(support).observations[support_ordinal]});
    current.observations[offset + i].binding = observation.binding;
  }
  Stamp(current);
  ValidateFrame(current, points_.size() + points.size());
  for (size_t i = 0; i < origins.size(); ++i)
    origins[i].measurement = current.observations[offset + i];
  records.push_back(FreezeObservations(current));
  PreparedObservationWrite prepared(observations_, std::move(records));

  // Reserve all storage before any formal write. Geometry generation changes
  // after the bound observations, point slots and origins are all installed.
  const size_t needed = points_.size() + points.size();
  if (needed > points_.capacity()) {
    const size_t capacity = points_.capacity();
    const size_t grown =
        capacity <= points_.max_size() / 2 ? capacity * 2 : points_.max_size();
    points_.reserve(std::max(needed, grown));
  }
  landmarks_.ReserveAppend(points.size());
  prepared.Commit();
  for (auto& [id, host] : hosts)
    frames_[id].observations.swap(host.observations);
  frames_[keyframe].observations.swap(current.observations);
  points_.insert(points_.end(), points.begin(), points.end());
  landmarks_.InstallAppend(std::move(origins));
  last_cross_birth_frame_ = keyframe;
  last_cross_birth_count_ = previous + points.size();
  RecordObservationUpdate(hosts.size() + 1, observations);
  Advance(true);
  return points.size();
}
size_t LocalMappingBackend::CommitCrossKeyframeLinks(
    const LocalMapToken& source, const std::vector<CrossKeyframeLink>& links) {
  CheckCrossKeyframeSource(source);
  if (links.empty() || frames_.back().observations.size() >= max_observations_)
    return 0;
  auto current = frames_.back();
  std::array<double, 2> exposure{};
  if (!current.observations.empty())
    exposure = current.observations.front().binding->exposure_seconds;
  const auto canonical = [&](int id) {
    return local_landmark_aliases_ ? local_landmark_aliases_->Canonical(id)
                                   : id;
  };
  const auto& model = *factory_->geometry()->workingModel();
  for (size_t i = 0; i < std::min(links.size(), kMaxBatch); ++i) {
    if (current.observations.size() >= max_observations_) break;
    const auto& link = links[i];
    if (!RecentHost(frames_, current, link.host) || link.point < 0 ||
        static_cast<size_t>(link.point) >= points_.size())
      continue;
    const int id = canonical(link.point);
    if (landmarks_.retired_[id] ||
        std::any_of(current.observations.begin(), current.observations.end(),
                    [&](const auto& o) { return canonical(o.point) == id; }) ||
        !Unoccupied(current, link.current_pixel))
      continue;
    const auto& host = frames_[link.host];
    const auto& point = points_[id];
    if (!Visible(model, current.pose, point, link.current_pixel)) continue;
    const auto match =
        std::find_if(host.observations.begin(), host.observations.end(),
                     [&](const Observation& o) {
                       return canonical(o.point) == id &&
                              Visible(model, host.pose, point, o.pixel) &&
                              factory_->Inlier(host.pose, o, point, 3.5);
                     });
    if (match == host.observations.end()) continue;

    // Bind the actual current measurement independently of the host while
    // preserving the track identity for cross-frame diagnostics.
    StereoFrame measurement;
    measurement.id = current.id;
    measurement.timestamp = current.timestamp;
    measurement.observations.push_back(
        {id, link.current_pixel, -1, -1, 1, match->binding});
    Stamp(measurement, exposure);
    auto& candidate = measurement.observations.front();
    if (factory_->Inlier(current.pose, candidate, point, 3.5))
      current.observations.push_back(std::move(candidate));
  }
  const size_t added =
      current.observations.size() - frames_.back().observations.size();
  if (!added) return 0;
  ValidateFrame(current, points_.size());
  std::vector<FrozenObservationFrame> records;
  records.push_back(FreezeObservations(current));
  PreparedObservationWrite prepared(observations_, std::move(records));
  prepared.Commit();
  const size_t count = current.observations.size();
  frames_.back().observations.swap(current.observations);
  RecordObservationUpdate(1, count);
  Advance(true);
  return added;
}
}  // namespace keyframe
