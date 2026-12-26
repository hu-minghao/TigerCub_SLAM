#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "tiger_vslam/euroc.h"

namespace keyframe {
Relocalizer::Relocalizer(bool rolling_shutter)
    : minimum_matches_(rolling_shutter ? 15 : 30), orb_(cv::ORB::create(2000)) {}
void Relocalizer::Remember(const cv::Mat& image, const StereoFrame& frame,
                           bool append_observations) {
  std::vector<cv::KeyPoint> features;
  for (const auto& observation : frame.observations) {
    const int x = cvRound(observation.pixel.x),
              y = cvRound(observation.pixel.y);
    if (x < 20 || y < 20 || x >= image.cols - 20 || y >= image.rows - 20)
      continue;
    int moment_x = 0, moment_y = 0;
    for (int dy = -15; dy <= 15; ++dy) {
      const int extent = static_cast<int>(std::sqrt(225 - dy * dy));
      for (int dx = -extent; dx <= extent; ++dx) {
        const int intensity = image.at<unsigned char>(y + dy, x + dx);
        moment_x += dx * intensity;
        moment_y += dy * intensity;
      }
    }
    features.emplace_back(observation.pixel, 31.f,
                          cv::fastAtan2(static_cast<float>(moment_y),
                                        static_cast<float>(moment_x)),
                          0, 0, observation.point);
  }
  Entry entry;
  entry.frame_id = frame.id;
  entry.pose = frame.pose;
  orb_->compute(image, features, entry.descriptors);
  for (const auto& feature : features)
    entry.point_ids.push_back(feature.class_id);
  if (entry.descriptors.empty()) return;
  if (!append_observations) {
    entries_.push_back(std::move(entry));
    return;
  }
  const auto position = std::lower_bound(
      entries_.begin(), entries_.end(), frame.id,
      [](const Entry& item, int id) { return item.frame_id < id; });
  if (position == entries_.end() || position->frame_id != frame.id) {
    entries_.insert(position, std::move(entry));
    return;
  }
  position->point_ids.reserve(position->point_ids.size() +
                              entry.point_ids.size());
  position->descriptors.push_back(entry.descriptors);
  position->point_ids.insert(position->point_ids.end(), entry.point_ids.begin(),
                             entry.point_ids.end());
}
void Relocalizer::ImportEntry(int frame_id, const CameraPose& pose,
                              const cv::Mat& descriptors,
                              const std::vector<int>& point_ids) {
  if (frame_id < 0 || descriptors.empty() ||
      descriptors.rows != static_cast<int>(point_ids.size()))
    throw std::invalid_argument("Invalid long-term relocalizer entry");
  Entry entry;
  entry.frame_id = frame_id;
  entry.pose = pose;
  entry.descriptors = descriptors.clone();
  entry.point_ids = point_ids;
  entries_.push_back(std::move(entry));
}
size_t Relocalizer::ResidentBytes() const {
  size_t bytes = 0;
  for (const auto& entry : entries_)
    bytes += entry.descriptors.total() * entry.descriptors.elemSize() +
             entry.point_ids.size() * sizeof(int) + 128;
  return bytes;
}
std::vector<RelocalizerExportEntry> Relocalizer::ExportEntries() const {
  std::vector<RelocalizerExportEntry> result;
  result.reserve(entries_.size());
  for (const auto& entry : entries_) {
    if (entry.frame_id < 0 || entry.descriptors.empty()) continue;
    result.push_back(
        {entry.frame_id, entry.descriptors.clone(), entry.point_ids});
  }
  return result;
}
void Relocalizer::RefreshPoses(const std::vector<StereoFrame>& frames) {
  std::vector<CameraPose> poses = PreparePoses(frames);
  CommitPoses(poses);
}
std::vector<CameraPose> Relocalizer::PreparePoses(
    const std::vector<StereoFrame>& frames) const {
  std::vector<CameraPose> poses;
  poses.reserve(entries_.size());
  for (const auto& entry : entries_)
    if (entry.frame_id < 0 ||
        static_cast<size_t>(entry.frame_id) >= frames.size() ||
        frames[entry.frame_id].id != entry.frame_id)
      throw std::invalid_argument("Relocalizer frame ID is unavailable");
    else
      poses.push_back(frames[entry.frame_id].pose);
  return poses;
}
void Relocalizer::CommitPoses(std::vector<CameraPose>& poses) noexcept {
  if (poses.size() != entries_.size()) return;
  for (size_t i = 0; i < entries_.size(); ++i)
    entries_[i].pose = std::move(poses[i]);
}
bool Relocalizer::Recover(
    const cv::Mat& image, StereoFrame& frame,
    const std::vector<Landmark>& points, const StereoOptimizer& optimizer,
    const std::function<void(StereoFrame&)>& prepare) const {
  return RecoverWithTracker(
      image, frame, [&](StereoFrame& f) { return optimizer.Track(f, points); },
      prepare);
}
bool Relocalizer::RecoverWithPointLookup(
    const cv::Mat& image, StereoFrame& frame,
    const std::function<Vector3(int)>& point_lookup,
    const StereoOptimizer& optimizer,
    const std::function<void(StereoFrame&)>& prepare) const {
  return RecoverWithTracker(
      image, frame,
      [&](StereoFrame& f) {
        return optimizer.TrackWithPointLookup(f, point_lookup);
      },
      prepare);
}
bool Relocalizer::RecoverWithTracker(
    const cv::Mat& image, StereoFrame& frame,
    const std::function<bool(StereoFrame&)>& track,
    const std::function<void(StereoFrame&)>& prepare) const {
  std::vector<cv::KeyPoint> features;
  cv::Mat descriptors;
  orb_->detectAndCompute(image, cv::noArray(), features, descriptors);
  if (descriptors.rows < minimum_matches_) return false;
  std::vector<std::vector<cv::DMatch>> candidates(entries_.size());
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  for (size_t i = 0; i < entries_.size(); ++i) {
    std::vector<std::vector<cv::DMatch>> pairs;
    matcher.knnMatch(entries_[i].descriptors, descriptors, pairs, 2);
    std::vector<unsigned char> used(features.size(), 0);
    for (const auto& pair : pairs)
      if (pair.size() == 2 && pair[0].distance < .75f * pair[1].distance &&
          pair[0].distance < 60 && !used[pair[0].trainIdx]) {
        used[pair[0].trainIdx] = 1;
        candidates[i].push_back(pair[0]);
      }
  }
  std::vector<int> order(entries_.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return candidates[a].size() > candidates[b].size();
  });
  for (size_t rank = 0; rank < std::min<size_t>(10, order.size()); ++rank) {
    const int index = order[rank];
    if (candidates[index].size() < static_cast<size_t>(minimum_matches_)) break;
    StereoFrame proposal = frame;
    proposal.observations.clear();
    proposal.pose = entries_[index].pose;
    for (const auto& match : candidates[index])
      proposal.observations.push_back(
          {entries_[index].point_ids[match.queryIdx],
           features[match.trainIdx].pt, -1});
    if (prepare) prepare(proposal);
    if (track(proposal) && proposal.observations.size() >= static_cast<size_t>(minimum_matches_) &&
        proposal.observations.size() >= .35 * candidates[index].size()) {
      frame = std::move(proposal);
      frame.status = "relocalized";
      return true;
    }
  }
  return false;
}
}  // namespace keyframe
