#include "tiger_vslam/vi_map.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace keyframe;
void Require(bool ok, const char* error) {
  if (!ok) throw std::runtime_error(error);
}
CameraPose Pose(double angle, const Vector3& t) {
  return {Eigen::AngleAxisd(angle, Vector3::UnitZ()).toRotationMatrix(), t};
}
void CheckPose(const CameraPose& a, const CameraPose& b, const char* message) {
  Require((a.translation - b.translation).norm() < 1e-9 &&
              (a.rotation - b.rotation).norm() < 1e-10, message);
}
void TestGlobalTrack() {
  const Vector3 pivot(1500., -800., 1.);
  const auto raw = Pose(.5, pivot);
  auto about = [&](double yaw, double shift) {
    auto t = Pose(yaw, Vector3::Zero());
    t.translation = pivot - t.rotation * pivot + Vector3(shift, 0., 0.);
    return t;
  };
  const auto applied = about(.002, .01);
  const auto target = about(.15, 2.);
  const auto retained = Pose(-.3, Vector3(1., 2., 3.));
  auto k = std::make_shared<ViMapSolution>();
  k->knots = {{100, CameraPose{}}, {300, target}};
  const ViMapUpdate update{7, retained, applied, Compose(retained, target), k};
  const auto odom = Compose(applied, raw);
  const auto global = Compose(retained, Compose(target, raw));
  CheckPose(update.Global(odom), global, "smoothed correction was added twice");
  ViMapTrack track;
  ViMapUpdate initial{7, retained, retained, retained, {}};
  track.Append(1, 100, Compose(retained, raw), initial);
  track.Append(2, 200, Compose(retained, raw), initial);
  const auto before = track.Poses()[1].world_from_body;
  track.Append(3, 300, odom, update);
  track.Append(4, 400, odom, update);
  const auto& first = track.Poses();
  CheckPose(first[0].world_from_body, before, "graph moved the reference node");
  CheckPose(first[1].world_from_body, Compose(retained, Compose(about(.075, 1.), raw)),
            "interpolating around the distant origin moved the IMU pivot");
  CheckPose(first[2].world_from_body, global, "graph endpoint missing");
  CheckPose(first[3].world_from_body, global, "late exposure lost target");
  auto revised = std::make_shared<ViMapSolution>();
  revised->knots = {{100, CameraPose{}}, {300, CameraPose{}}};
  track.Append(5, 500, odom, ViMapUpdate{7, retained, applied, retained, revised});
  CheckPose(track.Poses()[2].world_from_body, before, "refit accumulated stale increments");
  track.Append(6, 600, raw, ViMapUpdate{8, {}, {}, target, k});
  CheckPose(track.Poses()[2].world_from_body, before, "disconnected map rewrote history");
  CheckPose(track.Poses()[5].world_from_body, Compose(target, raw), "map reset reused origin");
  CheckPose(update.Global(odom), global, "history rewrote the first publication");
}
}  // namespace

int main() {
  try {
    TestGlobalTrack();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
