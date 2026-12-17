#include <iostream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace {
using namespace keyframe;
void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
StereoFactorFactory Factory(bool raw) {
  auto model = std::make_shared<StereoModelContext>(
      Camera{210, 210, 320, 240, .2}, 640, 480);
  if (raw) {
    CameraCalibration calibration{CameraProjection::kKannalaBrandt4,
                                  640,
                                  480,
                                  {110, 110, 320, 240},
                                  {0, 0, 0, 0}};
    Eigen::Matrix4d left = Eigen::Matrix4d::Identity(), right = left;
    right(0, 3) = .2;
    model = std::make_shared<StereoModelContext>(calibration, calibration, left,
                                                 right);
  }
  ImageGeometrySpec left;
  left.camera_id = raw ? 0 : 2;
  left.domain = raw ? MeasurementDomain::kRawSensorPixel
                    : MeasurementDomain::kRectifiedPixel;
  left.source_model = left.working_model =
      MakeCameraModel(model->rig().left().calibration());
  left.calibration_version = left.working_calibration_version =
      model->fingerprint();
  left.processing_version = "cross-kf-test";
  auto right = left;
  right.source_camera_id = 1;
  right.camera_id = raw ? 1 : 3;
  const auto geometry = std::make_shared<StereoObservationGeometry>(
      model->nominalCamera(), model, model, ImageGeometry(left),
      ImageGeometry(right));
  return StereoFactorFactory(model->nominalCamera(), geometry,
                             NewObservationSession());
}
cv::Point2f Pixel(const StereoFactorFactory& f, const CameraPose& pose,
                  const Vector3& point) {
  Eigen::Vector2d pixel;
  Check(f.geometry()->workingModel()->rig().ProjectLeft(pose.Transform(point),
                                                        pixel),
        "fixture projection");
  return {float(pixel.x()), float(pixel.y())};
}
void Geometry(bool raw) {
  const auto factory = Factory(raw);
  CameraPose first, second;
  second.translation.x() = -.4;
  const Vector3 world = raw ? Vector3(0, 2, -1) : Vector3(.3, .2, 4);
  const auto a = Pixel(factory, first, world);
  const auto b = Pixel(factory, second, world);
  const auto candidate = TriangulateCrossKeyframe(factory, first, second, a, b);
  Check(candidate && (candidate->world - world).norm() < .001 &&
            candidate->relative_sigma > 0,
        "two-view geometry failed");
  Check(!TriangulateCrossKeyframe(factory, first, first, a, a),
        "zero baseline accepted");
  // Slow / rotation-dominant segments can have less inter-keyframe baseline
  // than the stereo rig; geometry quality gates (relative sigma, parallax and
  // reprojection) still accept well-conditioned points at that baseline.
  CameraPose half_baseline;
  half_baseline.translation.x() = -.1;
  const Vector3 nearby(.3, .2, 1);
  Check(static_cast<bool>(TriangulateCrossKeyframe(
            factory, first, half_baseline, Pixel(factory, first, nearby),
            Pixel(factory, half_baseline, nearby))),
        "well-conditioned sub-stereo baseline rejected");
  CameraPose tiny_baseline;
  tiny_baseline.translation.x() = -.01;
  Check(!TriangulateCrossKeyframe(factory, first, tiny_baseline,
                                  Pixel(factory, first, nearby),
                                  Pixel(factory, tiny_baseline, nearby)),
        "degenerate tiny baseline accepted");
  Check(!TriangulateCrossKeyframe(factory, first, second, a,
                                  b + cv::Point2f(0, 26)),
        "inconsistent match accepted");
  Check(!TriangulateCrossKeyframe(factory, first, second, b, a),
        "negative ray range accepted");
}
void Match() {
  const auto factory = Factory(false);
  cv::Mat host_image(480, 640, CV_8U), current_image;
  cv::RNG rng(143);
  rng.fill(host_image, cv::RNG::UNIFORM, 0, 256);
  cv::GaussianBlur(host_image, host_image, {3, 3}, .65);
  const cv::Matx23d warp{1, 0, -12, 0, 1, 0};
  cv::warpAffine(host_image, current_image, warp, host_image.size());
  StereoFrame host, current;
  host.keyframe = current.keyframe = true;
  host.timestamp = 1000000000;
  current.id = 1;
  current.timestamp = 1400000000;
  current.pose.translation.x() = -12.0 * 4 / 210;
  CrossKeyframeTracker tracker;
  tracker.Remember(host_image, host);
  const auto matches =
      tracker.Propose(current_image, current, {host}, {}, factory);
  Check(matches.empty(), "two unassociated views published a landmark");
  // The third-view projection is off by one pixel. Publication must use the
  // LK measurement at -12 px, not the projected initialization at -11 px.
  current.pose.translation.x() = -11.0 * 4 / 210;
  tracker.Remember(current_image, current);
  StereoFrame next = current;
  next.id = 2;
  next.timestamp += 400000000;
  next.pose.translation.x() = -24.0 * 4 / 210;
  cv::Mat next_image;
  cv::warpAffine(host_image, next_image, cv::Matx23d{1, 0, -24, 0, 1, 0},
                 host_image.size());
  const auto confirmed =
      tracker.Propose(next_image, next, {host, current}, {}, factory);
  Check(!confirmed.empty() && confirmed.size() <= 8,
        "actual LK matching did not provide bounded three-view points");
  for (const auto& m : confirmed)
    Check(
        m.host == 0 && m.support_frame == 1 &&
            cv::norm(m.current_pixel - m.host_pixel - cv::Point2f(-24, 0)) <
                .2 &&
            cv::norm(m.support_pixel - m.host_pixel - cv::Point2f(-12, 0)) < .2,
        "cross-keyframe proposal lost a measured pixel");
  Check(tracker.statistics().attempted >= confirmed.size() &&
            tracker.statistics().triangulated >= confirmed.size(),
        "matching statistics inconsistent");
  const auto orb =
      tracker.ProposeOrb(next_image, next, {host, current}, {}, factory, 3);
  Check(!orb.empty() && orb.size() <= 3,
        "ORB fallback did not produce bounded three-view points");
  for (const auto& m : orb)
    Check(
        m.host == 0 && m.support_frame == 1 &&
            cv::norm(m.current_pixel - m.host_pixel - cv::Point2f(-24, 0)) <
                1 &&
            cv::norm(m.support_pixel - m.host_pixel - cv::Point2f(-12, 0)) < .3,
        "ORB fallback lost a measured observation");
  const auto target = orb.back().current_pixel;
  const auto preferred = tracker.ProposeOrb(next_image, next, {host, current},
                                            {}, factory, 1, {target});
  Check(preferred.size() == 1 &&
            cv::norm(preferred.front().current_pixel - target) <= 5,
        "unmapped ORB fallback displaced a deferred stereo candidate");
}
void Link() {
  const auto factory = Factory(false);
  cv::Mat host_image(480, 640, CV_8U), current_image;
  cv::RNG rng(92);
  rng.fill(host_image, cv::RNG::UNIFORM, 0, 256);
  cv::GaussianBlur(host_image, host_image, {3, 3}, .65);
  cv::warpAffine(host_image, current_image, cv::Matx23d{1, 0, -10, 0, 1, 0},
                 host_image.size());
  StereoFrame host, current;
  host.keyframe = current.keyframe = true;
  host.timestamp = 1000000000;
  current.id = 1;
  current.timestamp = 1500000000;
  // Deliberately leave 1 px pose error. A fabricated projected measurement
  // would differ from the observed image shift.
  current.pose.translation.x() = -9.0 * 4 / 210;
  std::vector<Landmark> points;
  for (int y : {120, 190, 260, 320})
    for (int x : {150, 210, 270, 330, 390, 450}) {
      const Vector3 world((x - 320.) * 4 / 210, (y - 240.) * 4 / 210, 4.);
      const int id = static_cast<int>(points.size());
      points.push_back({world});
      host.observations.push_back(
          {id, Pixel(factory, host.pose, world), -1, -1});
    }
  current.observations.push_back(
      {0, host.observations[0].pixel - cv::Point2f(10, 0), -1, -1});
  CrossKeyframeTracker tracker;
  tracker.Remember(host_image, host);
  const auto links =
      tracker.ProposeLinks(current_image, current, {host}, points, factory);
  Check(links.size() >= 12 && links.size() <= 23,
        "supplement links did not recover missing existing points");
  for (const auto& link : links)
    Check(link.host == 0 && link.point > 0 &&
              cv::norm(link.current_pixel -
                       host.observations.at(link.point).pixel +
                       cv::Point2f(10, 0)) < .2,
          "supplement link reused existing ID or returned a projected pixel");
  Check(tracker.link_statistics().matched == links.size() &&
            tracker.link_statistics().attempted <= 192,
        "supplement link budget/statistics inconsistent");
}

void TrackedCandidatesUseMeasuredThirdView() {
  const auto factory = Factory(false);
  const cv::Mat image(480, 640, CV_8U, cv::Scalar(100));
  std::vector<StereoFrame> frames(3);
  std::vector<cv::Point2f> pixels;
  for (int i = 0; i < 3; ++i) {
    auto& frame = frames[i];
    frame.id = i;
    frame.timestamp = 1000000000 + i * 200000000;
    frame.keyframe = true;
    frame.pose.translation.x() = -.3 * i;
    pixels.push_back(Pixel(factory, frame.pose, Vector3(.1, .2, 4.)));
  }
  CrossKeyframeTracker tracker;
  tracker.Remember(image, frames[0], {}, true, {{17, pixels[0]}});
  tracker.Remember(image, frames[1], {}, true, {{17, pixels[1]}});
  tracker.Remember(image, frames[2], {}, true, {{17, pixels[2]}});
  auto work = tracker.CaptureWork(frames.back(), frames, {});
  const auto matches = work.tracker.Propose(
      image, work.frames.back(), work.frames, {}, factory, {}, work.candidates);
  Check(matches.size() == 1 && matches.front().support_pixel == pixels[1] &&
            matches.front().current_pixel == pixels[2],
        "three measured temporal observations must seed stereo map growth");
  const auto different = tracker.Propose(image, frames.back(), frames, {},
                                         factory, {}, {{91, pixels[2]}});
  Check(different.empty(), "unrelated track IDs cannot support a new point");
  const auto bad = tracker.Propose(image, frames.back(), frames, {}, factory,
                                   {}, {{17, pixels[2] + cv::Point2f(0, 15)}});
  Check(bad.empty(), "a shared track ID cannot override geometric rejection");
}

}  // namespace

int main() {
  try {
    cv::setNumThreads(1);
    Geometry(false);
    TrackedCandidatesUseMeasuredThirdView();
    Geometry(true);
    Match();
    Link();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
