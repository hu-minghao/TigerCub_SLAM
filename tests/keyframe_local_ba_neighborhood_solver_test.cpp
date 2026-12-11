#include <algorithm>
#include <iostream>
#include <stdexcept>

#include "tiger_vslam/local_ba_neighborhood.h"
#include "tiger_vslam/stereo_factor_factory.h"
using namespace keyframe;
namespace {
void Check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
std::shared_ptr<const StereoObservationGeometry> Geometry(bool raw) {
  Camera camera{200, 200, 320, 240, .2};
  auto context = std::make_shared<StereoModelContext>(camera, 640, 480);
  if (raw) {
    CameraCalibration fish{CameraProjection::kKannalaBrandt4,
                           640,
                           480,
                           {200, 200, 320, 240},
                           {.01, .001, 0, 0}};
    Eigen::Matrix4d left = Eigen::Matrix4d::Identity(), right = left;
    right(0, 3) = .2;
    context = std::make_shared<StereoModelContext>(fish, fish, left, right);
    camera = context->nominalCamera();
  }
  ImageGeometrySpec left;
  left.camera_id = raw ? 0 : 2;
  left.source_camera_id = 0;
  left.domain = raw ? MeasurementDomain::kRawSensorPixel
                    : MeasurementDomain::kRectifiedPixel;
  left.source_model = left.working_model =
      MakeCameraModel(context->rig().left().calibration());
  left.calibration_version = left.working_calibration_version =
      context->fingerprint();
  left.processing_version = "neighborhood-solver-test";
  auto right = left;
  right.camera_id = raw ? 1 : 3;
  right.source_camera_id = 1;
  return std::make_shared<StereoObservationGeometry>(
      camera, context, context, ImageGeometry(left), ImageGeometry(right));
}
void SolveAndMerge(bool raw) {
  auto geometry = Geometry(raw);
  const auto session = NewObservationSession();
  StereoFactorFactory factory(geometry->camera(), geometry, session);
  ObservationPublisher publisher(session, geometry);
  std::vector<Landmark> points(41);
  for (int j = 0; j < 41; ++j)
    points[j].position =
        Vector3((j % 8 - 4) * .12, (j / 8 - 2) * .13, 3 + .03 * j);
  std::vector<StereoFrame> frames(5);
  for (int i : {0, 3, 4}) {
    auto& frame = frames[i];
    frame.id = i;
    frame.timestamp = 100 + i;
    frame.keyframe = true;
    frame.pose.translation.x() = .03 * i;
    for (int j = 0; j < 40; ++j) {
      Eigen::Vector2d left, right;
      const auto local = frame.pose.Transform(points[j].position);
      geometry->workingModel()->rig().ProjectLeft(local, left);
      geometry->workingModel()->rig().ProjectRight(local, right);
      frame.observations.push_back({j,
                                    {float(left.x()), float(left.y())},
                                    float(right.x()),
                                    float(right.y())});
    }
    publisher.Stamp(frame);
  }
  const std::vector<int> keys{0, 1, 2, 3, 4};
  const LocalBaBudget budget{1, 40, 400, LocalBaNeighborhood::kCovisibility};
  auto nominal = SelectLocalBundle(frames, points, keys, 2, budget);
  auto changed = nominal;
  for (auto& feature : changed.data.features[0]) {
    feature.second.pixel.x += .5f;
    feature.second.right += .5f;
  }
  Check(nominal.usable && nominal.frame_ids == std::vector<int>({0, 3, 4}),
        "solver fixture lacks selected connected noncontinuous history");
  const auto fixed_history = nominal.data.poses[0];
  const auto fixed_anchor = nominal.data.poses[1];
  auto nominal_result = SolveWindowBundle(factory, nominal.data, 20, {});
  auto changed_result = SolveWindowBundle(factory, changed.data, 20, {});
  Check(nominal_result.usable && changed_result.usable,
        "real factory neighborhood solve unusable");
  for (auto* selection : {&nominal, &changed}) {
    Check(
        selection->data.poses[0].translation == fixed_history.translation &&
            selection->data.poses[0].rotation.isApprox(fixed_history.rotation,
                                                       1e-14) &&
            selection->data.poses[1].translation == fixed_anchor.translation &&
            selection->data.poses[1].rotation.isApprox(fixed_anchor.rotation,
                                                       1e-14),
        "solver moved fixed history or activity anchor");
  }
  const double influence =
      (nominal.data.poses[2].translation - changed.data.poses[2].translation)
          .norm();
  std::cout << "raw=" << raw
            << " historical perturbation influence=" << influence << '\n';
  Check(
      influence > 1e-6 &&
          (nominal.data.positions[0] - changed.data.positions[0]).norm() > 1e-6,
      "historical residual did not influence free activity geometry");
  auto mono_window = nominal.data;
  for (auto& row : mono_window.features)
    for (auto& entry : row)
      entry.second.right = entry.second.right_y = -1;
  mono_window.fixed_count = 1;
  mono_window.poses[1] = mono_window.poses[0];
  mono_window.poses[2] = mono_window.poses[0];
  const auto degenerate = SolveWindowBundle(factory, mono_window, 5, {});
  Check(degenerate.usable && !degenerate.timing.solver_started,
        "monocular local BA solved without a scale anchor");
  // A real rejected residual must remove its selected original ordinal only.
  frames[4].observations[0].pixel.y += 30;
  frames[4].observations[0].right_y += 30;
  frames[4].observations.push_back(frames[4].observations[0]);
  frames[4].pose.translation.x() += .02;
  const auto before = frames;
  auto outlier = SelectLocalBundle(frames, points, keys, 2, budget);
  auto result = SolveWindowBundle(factory, outlier.data, 20, {});
  Check(result.usable && result.keep_mask[2].at(0) == 0,
        "real solver failed to reject controlled activity outlier");
  Check(MergeLocalBundle(outlier, result, frames, points),
        "solved neighborhood did not merge");
  Check(frames[0].pose.translation == before[0].pose.translation &&
            frames[0].observations.size() == 40 &&
            frames[1].pose.translation == before[1].pose.translation &&
            points[40].position ==
                Vector3((40 % 8 - 4) * .12, (40 / 8 - 2) * .13, 3 + .03 * 40) &&
            frames[4].observations.back().point == 0 &&
            std::count_if(
                frames[4].observations.begin(), frames[4].observations.end(),
                [](const Observation& o) { return o.point == 0; }) == 1,
        "real solve merge corrupted history, unselected point or duplicate "
        "ordinal");
}
}  // namespace
void NeighborhoodSolverChecks() {
  SolveAndMerge(false);
  SolveAndMerge(true);
}
