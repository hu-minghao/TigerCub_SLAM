#include "auxiliary_landmarks.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <map>
#include <stdexcept>

#include "tiger_vslam/stereo_model_context.h"

namespace keyframe {
namespace {
using Key = std::pair<int, uint64_t>;  // camera, local track
struct Ray {
  size_t slot;
  cv::Point2f pixel;
  CameraPose camera_from_world;
  Vector3 direction;
};
struct Track {
  std::shared_ptr<const StereoModelContext> model;
  std::vector<Ray> rays;
  std::map<int, int> votes;
};

bool Fits(const Ray& ray, const CameraModel& camera, const Vector3& x) {
  const Vector3 p = ray.camera_from_world.Transform(x);
  Eigen::Vector2d uv;
  const double depth = (x - ray.camera_from_world.Center()).dot(ray.direction);
  return depth > .1 && depth < 65. && camera.project(p, uv) &&
         (uv - Eigen::Vector2d(ray.pixel.x, ray.pixel.y)).squaredNorm() <= 9.;
}

// Use world-space lines, including rays behind the fisheye equator. Reject
// pure rotation and nearly parallel rays before creating a free XYZ block.
bool Triangulate(const std::vector<Ray>& rays, Vector3& point) {
  if (rays.size() < 3) return false;
  Matrix3 h = Matrix3::Zero();
  Vector3 b = Vector3::Zero();
  double parallax = 0.;
  for (const auto& r : rays) {
    const Matrix3 normal =
        Matrix3::Identity() - r.direction * r.direction.transpose();
    h += normal;
    b += normal * r.camera_from_world.Center();
    parallax =
        std::max(parallax, rays.front().direction.cross(r.direction).norm());
  }
  if (parallax < .012) return false;
  const auto solver = h.ldlt();
  if (solver.info() != Eigen::Success || !solver.isPositive()) return false;
  point = solver.solve(b);
  return point.allFinite();
}

// Pixel association survives local renumbering and subpixel realignment.
// Ambiguous or culled primary samples cast no vote.
int PrimaryIndex(const StereoFrame& frame, cv::Point2f pixel) {
  int id = -1;
  for (const auto& o : frame.observations) {
    if (o.point < 0 || cv::norm(o.pixel - pixel) > 1.5) continue;
    if (id >= 0 && id != o.point) return -1;
    id = o.point;
  }
  return id;
}

template <typename Id>
struct Winner {
  int count = 0;
  bool tied = false;
  Id partner{};
  void Consider(Id id, int votes) {
    if (votes == count) tied = true;
    if (votes > count) {
      partner = id;
      count = votes;
      tied = false;
    }
  }
  bool Accepted() const { return count >= 2 && !tied; }
};
}  // namespace

std::vector<AuxiliaryLandmark> BuildAuxiliaryLandmarks(
    const std::vector<StereoFrame>& frames,
    const std::vector<CameraPose>& world_from_body,
    const std::vector<Vector3>& metric,
    const inertial::CameraRotations& rotations) {
  if (world_from_body.size() != frames.size())
    throw std::invalid_argument("Auxiliary frame and pose counts differ");
  std::map<Key, Track> tracks;
  for (size_t i = 0; i < frames.size(); ++i) {
    const auto& frame = frames[i];
    if (!frame.auxiliary || frame.status == "placeholder") continue;
    for (const auto& view : frame.auxiliary->views) {
      const auto& ext = view.model->bodyFromLeft();
      Matrix3 rotation = ext.topLeftCorner<3, 3>();
      const auto delta = rotations.find(view.camera_id);
      if (delta != rotations.end())
        rotation *= inertial::RotationIncrement(delta->second);
      const auto wc = Compose(world_from_body[i], {rotation, ext.topRightCorner<3, 1>()});
      const auto cw = Inverse(wc);
      const auto& camera = view.model->rig().left();
      for (const auto& pixel : view.pixels) {
        Vector3 ray;
        const auto p = pixel.pixel;
        if (!camera.unproject({p.x, p.y}, ray)) continue;
        auto& t = tracks[{view.camera_id, pixel.track}];
        if (!t.rays.empty() && t.rays.back().slot == i)
          throw std::invalid_argument(
              "Duplicate auxiliary observation in one frame");
        t.model = view.model;
        t.rays.push_back({i, p, cw, wc.rotation * ray.normalized()});
        if (!pixel.primary) continue;
        const int j = PrimaryIndex(frame, *pixel.primary);
        if (j >= 0 && Fits(t.rays.back(), camera, metric.at(j))) ++t.votes[j];
      }
    }
  }

  // Vote only with exposures in the active graph. No lookahead in live VI.
  // One primary landmark may have one winning track per additional camera.
  std::map<std::pair<int, int>, Winner<uint64_t>> reverse;
  for (const auto& [key, t] : tracks)
    for (const auto& [j, count] : t.votes)
      reverse[{key.first, j}].Consider(key.second, count);
  std::vector<AuxiliaryLandmark> result;
  for (const auto& [key, t] : tracks) {
    AuxiliaryLandmark point;
    point.camera_id = key.first;
    point.model = t.model;
    Winner<int> best;
    for (const auto& [j, count] : t.votes) best.Consider(j, count);
    if (best.Accepted()) {
      const auto& other = reverse.at({key.first, best.partner});
      if (other.Accepted() && other.partner == key.second) {
        point.primary = best.partner;
        point.position = metric.at(best.partner);
      }
    }
    if (point.primary < 0 && !Triangulate(t.rays, point.position)) continue;
    for (const auto& r : t.rays)
      if (Fits(r, t.model->rig().left(), point.position))
        point.samples.push_back({r.slot, r.pixel});
    if (point.primary < 0 && (point.samples.size() < 3 ||
                              4 * point.samples.size() < 3 * t.rays.size()))
      continue;
    if (point.samples.size() >= 2) result.push_back(std::move(point));
  }
  return result;
}
}  // namespace keyframe
