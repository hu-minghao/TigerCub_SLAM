#include <algorithm>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/stereo_archive.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace {
using namespace keyframe;
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Fixture {
  const Camera camera{436.23458640269558, 436.23458640269558,
                      364.44123458862305, 256.95167541503906,
                      0.11007784219176112};
  StereoArchive archive;
  StereoFrame input;
  std::shared_ptr<const StereoFactorFactory> factory;

  explicit Fixture(const char* path) : archive(LoadStereoArchive(path)) {
    auto context = std::make_shared<const StereoModelContext>(camera, 752, 480);
    auto model = MakeCameraModel(context->rig().left().calibration());
    ImageGeometrySpec left;
    left.camera_id = 2;
    left.source_camera_id = 0;
    left.domain = MeasurementDomain::kRectifiedPixel;
    left.source_model = model;
    left.working_model = model;
    left.calibration_version = context->fingerprint();
    left.working_calibration_version = context->fingerprint();
    left.processing_version = "mh-final-refinement-reproduction";
    auto right = left;
    right.camera_id = 3;
    right.source_camera_id = 1;
    auto geometry = std::make_shared<const StereoObservationGeometry>(
        camera, context, context, ImageGeometry(left), ImageGeometry(right));
    auto noise = std::make_shared<const ObservationNoise>(StereoNoiseConfig{},
                                                          "rectified_pixel");
    const auto session = NewObservationSession();
    factory = std::make_shared<const StereoFactorFactory>(camera, geometry,
                                                          session, noise);
    input = archive.frames.at(1);
    ObservationPublisher(session, geometry, noise).Stamp(input);
    // Replay the caller's ordinary-frame input pose; no truth is in this
    // archive.
    input.pose =
        Compose(input.from_anchor, archive.frames.at(input.anchor).pose);
    Check(input.observations.size() == 899 && archive.points.size() == 899,
          "The complete failing map/measurement cohort must be retained");
  }

  void Recover(StereoFrame frame, const std::string& label,
               bool compare_first_pass = false) const {
    const auto observations = frame.observations;
    auto input_frame = frame;
    cv::setRNGSeed(7);
    PoseDiagnostics diagnostics;
    const bool success = StereoOptimizer(camera, factory)
                             .Track(frame, archive.points, &diagnostics);
    int support = 0;
    for (const auto& observation : observations)
      support += factory->Inlier(frame.pose, observation,
                                 archive.points.at(observation.point), 2.5);
    std::cout << label << " success=" << success
              << " ransac=" << diagnostics.ransac_inliers
              << " retained=" << diagnostics.refined_inliers
              << " independent_support=" << support << std::endl;
    Check(success, "The real MH final-refinement frame must track");
    Check(frame.pose.rotation.allFinite() && frame.pose.translation.allFinite(),
          "Recovered pose must be finite");
    Check(support >= 600,
          "Final pose needs actual support on the original cohort, not just "
          "retained observation count");
    Check(static_cast<int>(frame.observations.size()) == support,
          "Retained observations must match support of the published pose");
    for (const auto& observation : frame.observations)
      Check(factory->Inlier(frame.pose, observation,
                            archive.points.at(observation.point), 2.5),
            "Final refinement retained an outlier");
    Check((frame.pose.translation - input.pose.translation).norm() < .03 &&
              (frame.pose.rotation - input.pose.rotation).norm() < .01,
          "Recovery must stay near the original plausible tracking pose");
    Check(diagnostics.inputs == 899 &&
              diagnostics.refined_inliers ==
                  static_cast<int>(frame.observations.size()),
          "Diagnostics must retain their original input/refinement meaning");
    if (compare_first_pass) {
      TrackingBudget first_pass;
      first_pass.pose_refine_iterations = 0;
      cv::setRNGSeed(7);
      Check(StereoOptimizer(camera, factory, first_pass)
                .Track(input_frame, archive.points),
            "The first verified pose must be recoverable independently");
      Check(frame.observations.size() >= input_frame.observations.size(),
            "Second refinement must preserve verified support");
    }
  }
};

void OrderStress(const Fixture& fixture) {
  for (int trial = 0; trial < 10; ++trial) {
    auto frame = fixture.input;
    auto& observations = frame.observations;
    std::string label;
    if (trial < 5) {
      const int shifts[] = {0, 1, 7, 31, 449};
      std::rotate(observations.begin(), observations.begin() + shifts[trial],
                  observations.end());
      label = "shift-" + std::to_string(shifts[trial]);
    } else {
      const int seeds[] = {0, 1, 7, 42, 99};
      std::mt19937 random(seeds[trial - 5]);
      std::shuffle(observations.begin(), observations.end(), random);
      label = "shuffle-" + std::to_string(seeds[trial - 5]);
    }
    fixture.Recover(frame, label);
  }
}

void UnusablePrior(const Fixture& fixture) {
  for (int trial = 0; trial < 4; ++trial) {
    auto frame = fixture.input;
    switch (trial) {
      case 0:
        frame.pose.translation.x() = std::numeric_limits<double>::quiet_NaN();
        break;
      case 1:
        frame.pose.rotation(0, 0) = std::numeric_limits<double>::quiet_NaN();
        break;
      case 2:
        frame.pose.rotation *= 2;
        break;
      case 3:
        frame.pose.translation += Vector3(1000, -1000, 1000);
        break;
    }
    fixture.Recover(frame, "unusable-prior-" + std::to_string(trial));
  }
}

void RejectionBoundaries(const Fixture& fixture) {
  const StereoOptimizer optimizer(fixture.camera, fixture.factory);
  auto short_frame = fixture.input;
  short_frame.observations.resize(14);
  Check(!optimizer.Track(short_frame, fixture.archive.points),
        "Fewer than 15 observations must still fail");
  auto invalid = fixture.input;
  invalid.observations.front().pixel.x =
      std::numeric_limits<float>::quiet_NaN();
  Check(!optimizer.Track(invalid, fixture.archive.points),
        "Invalid measurements must still fail");
  auto degenerate = fixture.input;
  auto points = fixture.archive.points;
  for (auto& point : points) point.position = Vector3(0, 0, 4);
  cv::setRNGSeed(7);
  Check(!optimizer.Track(degenerate, points),
        "A cohort without usable geometric correspondences must fail");

  auto unsupported = fixture.input;
  for (auto& observation : unsupported.observations)
    observation.right = observation.pixel.x + 300;
  const auto original = unsupported;
  cv::setRNGSeed(7);
  Check(!optimizer.Track(unsupported, fixture.archive.points),
        "A left-image consensus with conflicting stereo evidence must fail");
  Check(unsupported.pose.translation == original.pose.translation &&
            unsupported.pose.rotation == original.pose.rotation &&
            unsupported.observations.size() == original.observations.size(),
        "Rejected refinement must leave the input pose and measurements intact");
}

void NormalRansacIgnoresInvalidPrior(const Fixture& fixture, bool left_only) {
  auto frame = fixture.input;
  frame.observations.clear();
  std::vector<Landmark> points;
  const CameraPose expected{};
  for (int i = 0; i < 80; ++i) {
    const Vector3 point((i % 10 - 4.5) * .2, (i / 10 - 3.5) * .15,
                        4 + .1 * (i % 7));
    points.push_back({point});
    const double u =
        fixture.camera.fx * point.x() / point.z() + fixture.camera.cx;
    const double v =
        fixture.camera.fy * point.y() / point.z() + fixture.camera.cy;
    auto observation = fixture.input.observations.at(i);
    observation.point = i;
    observation.pixel = cv::Point2f(u, v);
    observation.right = left_only
                            ? -1
                            : u - fixture.camera.fx * fixture.camera.baseline /
                                      point.z();
    if (left_only) observation.right_y = -1;
    observation.weight = 1;
    frame.observations.push_back(observation);
  }
  const auto valid_frame = frame;
  frame.pose.rotation *= 2;
  frame.pose.translation.x() = std::numeric_limits<double>::quiet_NaN();
  cv::setRNGSeed(7);
  PoseDiagnostics diagnostics;
  Check(StereoOptimizer(fixture.camera, fixture.factory)
            .Track(frame, points, &diagnostics),
        "Supported ordinary RANSAC must ignore an unusable input pose");
  Check(diagnostics.ransac_inliers == 80 && frame.observations.size() == 80 &&
            frame.pose.translation.norm() < 1e-5 &&
            (frame.pose.rotation - expected.rotation).norm() < 1e-5,
        "Normal RANSAC must preserve full support and pose accuracy");
  auto comparison = valid_frame;
  cv::setRNGSeed(7);
  Check(StereoOptimizer(fixture.camera, fixture.factory)
            .Track(comparison, points),
        "Normal RANSAC with a valid input must still succeed");
  Check((comparison.pose.translation - frame.pose.translation).norm() < 1e-12 &&
            (comparison.pose.rotation - frame.pose.rotation).norm() < 1e-12,
        "An ignored prior must not alter supported RANSAC output");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    Check(argc == 3, "Expected fixture path and test case");
    const Fixture fixture(argv[1]);
    cv::setNumThreads(4);
    const std::string test = argv[2];
    if (test == "failure")
      fixture.Recover(fixture.input, "original", true);
    else if (test == "order")
      OrderStress(fixture);
    else if (test == "prior")
      UnusablePrior(fixture);
    else if (test == "boundaries")
      RejectionBoundaries(fixture);
    else if (test == "normal") {
      NormalRansacIgnoresInvalidPrior(fixture, false);
      NormalRansacIgnoresInvalidPrior(fixture, true);
    } else
      throw std::invalid_argument("Unknown test case");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
