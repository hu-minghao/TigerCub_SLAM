#include <stdexcept>

#include "tiger_vslam/bundle_worker.h"
#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/stereo_factor_factory.h"
using namespace keyframe;
namespace {
void Check(bool b, const char* m) {
  if (!b) throw std::runtime_error(m);
}
template <class F>
void Reject(F f) {
  bool rejected = false;
  try {
    f();
  } catch (const std::exception&) {
    rejected = true;
  }
  Check(rejected, "invalid accepted");
}
std::shared_ptr<const StereoObservationGeometry> Geometry(bool raw = true) {
  Camera c{200, 200, 320, 240, .2};
  auto context = std::make_shared<StereoModelContext>(c, 640, 480);
  auto model = MakeCameraModel(context->rig().left().calibration());
  ImageGeometrySpec l;
  l.camera_id = raw ? 0 : 2;
  l.source_camera_id = 0;
  l.domain = raw ? MeasurementDomain::kRawSensorPixel
                 : MeasurementDomain::kRectifiedPixel;
  l.source_model = model;
  l.working_model = model;
  l.calibration_version = context->fingerprint();
  l.working_calibration_version = context->fingerprint();
  l.processing_version = "test";
  auto r = l;
  r.camera_id = raw ? 1 : 3;
  r.source_camera_id = 1;
  return std::make_shared<StereoObservationGeometry>(
      c, context, context, ImageGeometry(l), ImageGeometry(r));
}
}  // namespace
int main() {
  auto g = Geometry();
  auto s = NewObservationSession();
  auto factory = std::make_shared<StereoFactorFactory>(g->camera(), g, s);
  ObservationPublisher pub(s, g);
  std::vector<Landmark> points;
  std::vector<StereoFrame> frames(3);
  for (int i = 0; i < 40; ++i)
    points.push_back(
        {Vector3((i % 8 - 4) * .12, (i / 8 - 2) * .13, 3 + .03 * i)});
  for (int i = 0; i < 3; ++i) {
    auto& f = frames[i];
    f.id = i;
    f.timestamp = i;
    f.keyframe = true;
    f.pose.translation.x() = .03 * i;
    for (int j = 0; j < 40; ++j) {
      Eigen::Vector2d l, r;
      auto local = f.pose.Transform(points[j].position);
      g->workingModel()->rig().ProjectLeft(local, l);
      g->workingModel()->rig().ProjectRight(local, r);
      f.observations.push_back(
          {j, {float(l.x()), float(l.y())}, float(r.x()), float(r.y())});
    }
    pub.Stamp(f);
  }
  StereoOptimizer opt(g->camera(), factory);
  auto tracked = frames[1];
  tracked.pose.translation.x() += .01;
  Check(opt.Track(tracked, points), "raw track failed");
  Check((tracked.pose.translation - frames[1].pose.translation).norm() < 1e-4,
        "track pose");
  {
    // A residual rolling-shutter row warp can push a true correspondence just
    // beyond the strict 95% gate; the scaled tracking fallback accepts it
    // while still rejecting gross outliers.
    const auto pose = frames[1].pose;
    const auto observation = frames[1].observations[0];
    const auto point = points[observation.point];
    Observation warped = observation;
    warped.pixel.x += 3.5;
    Check(!factory->Inlier(pose, warped, point, 2.5),
          "strict gate accepted warped pixel");
    Check(factory->InlierWithScale(pose, warped, point, 4.0),
          "scaled gate rejected warped pixel");
    Observation outlier = observation;
    outlier.pixel.x += 20;
    Check(!factory->InlierWithScale(pose, outlier, point, 4.0),
          "scaled gate accepted gross outlier");
  }
  auto displaced = frames[1];
  displaced.pose.translation = Vector3(1, .5, .2);
  Camera placeholder = g->camera();
  placeholder.fx = placeholder.fy = 1e30;
  StereoOptimizer raw_authority(placeholder, factory);
  Check(raw_authority.Track(displaced, points),
        "raw RANSAC used placeholder focal length");
  Check((displaced.pose.translation - frames[1].pose.translation).norm() < 1e-4,
        "raw RANSAC pose");
  auto invalid = frames[1];
  invalid.observations[0].right_y = -1;
  auto old = invalid.pose.translation;
  Check(!opt.Track(invalid, points) && invalid.pose.translation == old &&
            invalid.observations.size() == 40,
        "partial failed track");
  auto fixed = frames[0].pose;
  auto boundary = frames[1].pose;
  frames[2].pose.translation.x() += .01;
  opt.Bundle(frames, points, {0, 1, 2}, 2, 5);
  Check(frames[0].pose.translation == fixed.translation &&
            frames[0].pose.rotation.isApprox(fixed.rotation, 1e-14),
        "fixed history moved");
  Check(frames[1].pose.translation == boundary.translation &&
            frames[1].pose.rotation.isApprox(boundary.rotation, 1e-14),
        "fixed window boundary moved");
  // A displaced right row must affect the actual worker solve/mask.
  auto invalid_frames = frames;
  for (auto& o : invalid_frames[2].observations) o.right_y += 30;
  BundleWorker bad_worker(g->camera(), 2, 5, factory);
  Check(bad_worker.Submit(invalid_frames, points, {0, 1, 2}).submitted,
        "bad worker submit");
  Check(bad_worker.Finish(invalid_frames, points).applied_previous,
        "bad worker finish");
  Check(invalid_frames[2].observations.size() < 40,
        "worker ignored model right row");
  // Foreign bindings fail through the background solver and are delivered
  // safely.
  auto foreign_factory = std::make_shared<StereoFactorFactory>(
      g->camera(), g, NewObservationSession());
  BundleWorker foreign_worker(g->camera(), 2, 5, foreign_factory);
  foreign_worker.Submit(frames, points, {0, 1, 2});
  Reject([&] { foreign_worker.Finish(frames, points); });
  BundleWorker worker(g->camera(), 2, 5, factory);
  Check(worker.Submit(frames, points, {0, 1, 2}).submitted,
        "worker not submitted");
  Check(worker.Finish(frames, points).applied_previous, "worker did not solve");
  Check(frames[2].observations.size() == 40,
        "model worker removed valid points");
}
