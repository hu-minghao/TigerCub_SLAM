#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/stereo_archive.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace {
using namespace keyframe;
void Check(bool yes, const char* text) {
  if (!yes) throw std::runtime_error(text);
}
struct Fixture {
  StereoArchive archive;
  StereoFrame input;
  std::shared_ptr<const StereoModelContext> context;
  std::shared_ptr<const StereoFactorFactory> factory;
  Fixture(const char* path, const char* model)
      : archive(LoadStereoArchive(path)) {
    std::ifstream in(model);
    Check(bool(in), "Missing raw calibration fixture");
    std::string record;
    Check(bool(in >> std::quoted(record)),
          "Invalid quoted raw calibration fixture");
    in >> std::ws;
    Check(in.eof(), "Unexpected data after raw calibration fixture");
    context = StereoModelContext::FromCanonicalRecord(record);
    Check(
        context->fingerprint() ==
            "f138e30217cfd5b049f8e757513980a7a9100ddcaba2eac6bad6a682d3d23637",
        "Fixture must restore the captured raw calibration");
    ImageGeometrySpec left;
    left.camera_id = left.source_camera_id = 0;
    left.source_model = left.working_model =
        MakeCameraModel(context->rig().left().calibration());
    left.calibration_version = left.working_calibration_version =
        context->fingerprint();
    left.processing_version = "raw-pnp-capture-replay";
    auto right = left;
    right.camera_id = right.source_camera_id = 1;
    right.source_model = right.working_model =
        MakeCameraModel(context->rig().right().calibration());
    auto geometry = std::make_shared<const StereoObservationGeometry>(
        context->nominalCamera(), context, context, ImageGeometry(left),
        ImageGeometry(right));
    auto noise = DefaultObservationNoise(true);
    const auto session = NewObservationSession();
    factory = std::make_shared<const StereoFactorFactory>(
        context->nominalCamera(), geometry, session, noise);
    input = archive.frames.at(1);
    Check(input.observations.size() == 22 && archive.points.size() == 22,
          "The complete captured cohort must remain intact");
    ObservationPublisher(session, geometry, noise).Stamp(input);
  }
  void Recover(StereoFrame frame, const std::string& label) const {
    const auto originals = frame.observations;
    cv::setRNGSeed(7);
    PoseDiagnostics diagnostics;
    const bool success = StereoOptimizer(context->nominalCamera(), factory)
                             .Track(frame, archive.points, &diagnostics);
    int support = 0;
    for (const auto& o : originals)
      support +=
          factory->Inlier(frame.pose, o, archive.points.at(o.point), 2.5);
    std::cout << label << " success=" << success
              << " inputs=" << diagnostics.inputs
              << " ransac=" << diagnostics.ransac_inliers
              << " refined=" << diagnostics.refined_inliers
              << " independent_support=" << support << std::endl;
    Check(success, "The real raw caller frame must recover valid tracking");
    Check(frame.pose.rotation.allFinite() &&
              frame.pose.translation.allFinite() &&
              (frame.pose.rotation.transpose() * frame.pose.rotation -
               Matrix3::Identity())
                      .norm() < 1e-6 &&
              std::abs(frame.pose.rotation.determinant() - 1) < 1e-6,
          "Recovered pose must be finite and rigid");
    Check(support >= 20 && frame.observations.size() >= 20,
          "The captured cohort must recover its independently verified 20 "
          "supports");
    Check(diagnostics.inputs == 22 && diagnostics.refined_inliers == support &&
              static_cast<int>(frame.observations.size()) == support,
          "Diagnostics and retained observations must describe the final pose");
  }
};
void Boundaries(const Fixture& f) {
  const StereoOptimizer optimizer(f.context->nominalCamera(), f.factory);
  auto short_frame = f.input;
  short_frame.observations.resize(14);
  const auto pose = short_frame.pose;
  Check(!optimizer.Track(short_frame, f.archive.points),
        "Fourteen observations must still fail");
  Check((short_frame.pose.translation - pose.translation).norm() == 0 &&
            short_frame.observations.size() == 14,
        "Rejected tracking must not partially modify caller state");
  auto invalid = f.input;
  invalid.observations.front().pixel.x =
      std::numeric_limits<float>::quiet_NaN();
  Check(!optimizer.Track(invalid, f.archive.points),
        "Invalid measurements must remain rejected");
  auto points = f.archive.points;
  for (auto& point : points) point.position = Vector3(0, 0, 4);
  auto degenerate = f.input;
  Check(!optimizer.Track(degenerate, points),
        "Unusable geometric correspondences must fail");
  Check((degenerate.pose.translation - f.input.pose.translation).norm() == 0 &&
            degenerate.observations.size() == f.input.observations.size(),
        "Failed fallback must leave the original frame intact");
}
void Normal(const Fixture& f) {
  auto frame = f.input;
  std::vector<Landmark> points;
  frame.observations.clear();
  for (int i = 0; i < 60; ++i) {
    Vector3 point((i % 10 - 4.5) * .2, (i / 10 - 2.5) * .2, 4 + .1 * (i % 7));
    points.push_back({point});
    Eigen::Vector2d left, right;
    Check(f.context->rig().ProjectLeft(point, left) &&
              f.context->rig().ProjectRight(point, right),
          "Normal test points must project");
    auto o = f.input.observations[i % 22];
    o.point = i;
    o.pixel = {float(left.x()), float(left.y())};
    o.right = right.x();
    o.right_y = right.y();
    o.weight = 1;
    frame.observations.push_back(o);
  }
  const StereoOptimizer optimizer(f.context->nominalCamera(), f.factory);
  auto comparison = frame;
  auto weak_stereo = frame;
  frame.pose = {};
  weak_stereo.pose = {};
  comparison.pose.rotation *= 2;
  comparison.pose.translation.x() = std::numeric_limits<double>::quiet_NaN();
  PoseDiagnostics first_diagnostics, second_diagnostics;
  cv::setRNGSeed(7);
  Check(optimizer.Track(frame, points, &first_diagnostics),
        "Normal raw EPNP must still succeed");
  cv::setRNGSeed(7);
  Check(optimizer.Track(comparison, points, &second_diagnostics),
        "Normal raw EPNP must ignore invalid prior");
  Check(first_diagnostics.inputs == 60 && second_diagnostics.inputs == 60 &&
            first_diagnostics.ransac_inliers == 60 &&
            second_diagnostics.ransac_inliers == 60,
        "Supported normal EPNP diagnostics must remain unchanged");
  for (const auto& o : frame.observations)
    Check(f.factory->Inlier(frame.pose, o, points.at(o.point), 2.5),
          "Every normal output must have actual factory support");
  for (const auto& o : comparison.observations)
    Check(f.factory->Inlier(comparison.pose, o, points.at(o.point), 2.5),
          "Every invalid-prior normal output must have factory support");
  Check(frame.observations.size() == 60 &&
            comparison.observations.size() == 60 &&
            frame.pose.translation.norm() < 1e-5 &&
            comparison.pose.translation.norm() < 1e-5 &&
            (frame.pose.rotation - Matrix3::Identity()).norm() < 1e-5 &&
            (comparison.pose.rotation - Matrix3::Identity()).norm() < 1e-5,
        "Supported normal EPNP path must remain independent of prior");

  // A left-image consensus can disagree with the right image. The ordinary
  // seed then has no strict stereo inliers, even when fitting both views can
  // recover enough support. Gross right-image outliers must still be rejected.
  for (auto& observation : weak_stereo.observations) {
    observation.right_y += observation.point < 52 ? 4 : 18;
    Check(!f.factory->Inlier(weak_stereo.pose, observation,
                            points.at(observation.point), 2.5),
          "The initial left PnP solution must fail native stereo verification");
  }
  PoseDiagnostics retry_diagnostics;
  cv::setRNGSeed(7);
  Check(optimizer.Track(weak_stereo, points, &retry_diagnostics),
        "Native stereo refinement must recover from a weak PnP seed");
  Check(retry_diagnostics.ransac_inliers == 60 &&
            weak_stereo.observations.size() >= 40,
        "Native recovery must produce strict support from the fitted pose");
  for (const auto& observation : weak_stereo.observations)
    Check(observation.point < 52 &&
              f.factory->Inlier(weak_stereo.pose, observation,
                                points.at(observation.point), 2.5),
          "Native recovery must reject gross outliers and keep strict inliers");
}
}  // namespace
int main(int argc, char** argv) {
  try {
    Check(argc == 4, "Expected archive, raw context and case");
    cv::setNumThreads(1);
    const Fixture f(argv[1], argv[2]);
    const std::string test(argv[3]);
    if (test == "failure")
      f.Recover(f.input, "captured");
    else if (test == "order") {
      for (int i = 0; i < 8; ++i) {
        auto frame = f.input;
        std::mt19937 random(i);
        std::shuffle(frame.observations.begin(), frame.observations.end(),
                     random);
        f.Recover(frame, "shuffle-" + std::to_string(i));
      }
    } else if (test == "prior") {
      for (int i = 0; i < 3; ++i) {
        auto frame = f.input;
        if (i == 0)
          frame.pose.translation.x() = std::numeric_limits<double>::quiet_NaN();
        else if (i == 1)
          frame.pose.rotation *= 2;
        else
          frame.pose.translation += Vector3(1000, -1000, 1000);
        f.Recover(frame, "invalid-prior-" + std::to_string(i));
      }
    } else if (test == "boundaries")
      Boundaries(f);
    else if (test == "normal")
      Normal(f);
    else
      throw std::invalid_argument("Unknown test case");
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
