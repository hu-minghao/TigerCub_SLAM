#include "tiger_vslam/mono_initializer.h"

#include <algorithm>
#include <cmath>
#include <opencv2/core/eigen.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <utility>

#include "tiger_vslam/stereo_camera_rig.h"

namespace keyframe {
namespace {

cv::Mat CameraMatrix(const CameraCalibration& c) {
  return (cv::Mat_<double>(3, 3) << c.intrinsics[0], 0, c.intrinsics[2], 0,
          c.intrinsics[1], c.intrinsics[3], 0, 0, 1);
}

void UndistortIfNeeded(std::vector<cv::Point2f>& a, std::vector<cv::Point2f>& b,
                       const CameraCalibration& c, const cv::Mat& K) {
  if (c.distortion.empty()) return;
  cv::Mat D(c.distortion, true);
  std::vector<cv::Point2f> ua, ub;
  cv::undistortPoints(a, ua, K, D, cv::noArray(), K);
  cv::undistortPoints(b, ub, K, D, cv::noArray(), K);
  a.swap(ua);
  b.swap(ub);
}

int CountInliers(const cv::Mat& mask, int n) {
  if (mask.empty()) return 0;
  int count = 0;
  for (int i = 0; i < n; ++i)
    if (mask.at<uchar>(i)) ++count;
  return count;
}

double HomographyScore(const cv::Mat& H, const std::vector<cv::Point2f>& a,
                       const std::vector<cv::Point2f>& b, const cv::Mat& mask,
                       double thresh) {
  const double thresh2 = thresh * thresh;
  double score = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!mask.empty() && !mask.at<uchar>(static_cast<int>(i))) continue;
    cv::Mat pa = (cv::Mat_<double>(3, 1) << a[i].x, a[i].y, 1.0);
    cv::Mat pb = H * pa;
    const double inv = 1.0 / pb.at<double>(2);
    const double dx = b[i].x - pb.at<double>(0) * inv;
    const double dy = b[i].y - pb.at<double>(1) * inv;
    score += std::min(dx * dx + dy * dy, thresh2);
  }
  return score;
}

double FundamentalScore(const cv::Mat& F, const std::vector<cv::Point2f>& a,
                        const std::vector<cv::Point2f>& b,
                        const cv::Mat& mask, double thresh) {
  const double thresh2 = thresh * thresh;
  double score = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!mask.empty() && !mask.at<uchar>(static_cast<int>(i))) continue;
    cv::Mat pa = (cv::Mat_<double>(3, 1) << a[i].x, a[i].y, 1.0);
    cv::Mat pb = (cv::Mat_<double>(3, 1) << b[i].x, b[i].y, 1.0);
    cv::Mat Fpa = F * pa;
    cv::Mat Ftb = F.t() * pb;
    const double num = pb.dot(Fpa);
    const double den = Fpa.at<double>(0) * Fpa.at<double>(0) +
                       Fpa.at<double>(1) * Fpa.at<double>(1) +
                       Ftb.at<double>(0) * Ftb.at<double>(0) +
                       Ftb.at<double>(1) * Ftb.at<double>(1);
    const double err = den > 1e-12 ? num * num / den : thresh2;
    score += std::min(err, thresh2);
  }
  return score;
}

struct Triangulated {
  std::vector<cv::Point2f> p0, p1;
  std::vector<Eigen::Vector3d> points;
};

Triangulated Triangulate(const std::vector<cv::Point2f>& a,
                         const std::vector<cv::Point2f>& b,
                         const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                         const cv::Mat& K, double reproj_thresh) {
  Triangulated result;
  if (a.size() < 4) return result;
  cv::Mat Rcv, tcv;
  cv::eigen2cv(R, Rcv);
  cv::eigen2cv(t, tcv);
  cv::Mat P0 = K * (cv::Mat_<double>(3, 4) << 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
                    0);
  cv::Mat Rt = cv::Mat::eye(3, 4, CV_64F);
  Rcv.copyTo(Rt(cv::Rect(0, 0, 3, 3)));
  tcv.copyTo(Rt(cv::Rect(3, 0, 1, 3)));
  cv::Mat P1 = K * Rt;
  cv::Mat x0(2, static_cast<int>(a.size()), CV_64F);
  cv::Mat x1(2, static_cast<int>(b.size()), CV_64F);
  for (int i = 0; i < static_cast<int>(a.size()); ++i) {
    x0.at<double>(0, i) = a[i].x;
    x0.at<double>(1, i) = a[i].y;
    x1.at<double>(0, i) = b[i].x;
    x1.at<double>(1, i) = b[i].y;
  }
  cv::Mat X4;
  cv::triangulatePoints(P0, P1, x0, x1, X4);
  const double fx = K.at<double>(0, 0), fy = K.at<double>(1, 1);
  const double cx = K.at<double>(0, 2), cy = K.at<double>(1, 2);
  (void)fx; (void)fy; (void)cx; (void)cy;
  for (int i = 0; i < X4.cols; ++i) {
    const double w = X4.at<double>(3, i);
    if (std::abs(w) < 1e-12) continue;
    Eigen::Vector3d p(X4.at<double>(0, i) / w, X4.at<double>(1, i) / w,
                      X4.at<double>(2, i) / w);
    if (!p.allFinite() || p.z() <= 1e-6) continue;
    const Eigen::Vector3d pc = R * p + t;
    if (pc.z() <= 1e-6) continue;
    const Eigen::Vector2d u0(p.x() / p.z(), p.y() / p.z());
    const Eigen::Vector2d u1(pc.x() / pc.z(), pc.y() / pc.z());
    const Eigen::Vector2d px0(K.at<double>(0, 0) * u0.x() + K.at<double>(0, 2),
                              K.at<double>(1, 1) * u0.y() + K.at<double>(1, 2));
    const Eigen::Vector2d px1(K.at<double>(0, 0) * u1.x() + K.at<double>(0, 2),
                              K.at<double>(1, 1) * u1.y() + K.at<double>(1, 2));
    if ((px0 - Eigen::Vector2d(a[i].x, a[i].y)).norm() > reproj_thresh)
      continue;
    if ((px1 - Eigen::Vector2d(b[i].x, b[i].y)).norm() > reproj_thresh)
      continue;
    result.p0.push_back(a[i]);
    result.p1.push_back(b[i]);
    result.points.push_back(p);
  }
  return result;
}

double MedianParallax(const std::vector<cv::Point2f>& a,
                      const std::vector<cv::Point2f>& b, const cv::Mat& K,
                      const Eigen::Matrix3d& R) {
  if (a.empty()) return 0;
  const double fx = K.at<double>(0, 0), fy = K.at<double>(1, 1);
  const double cx = K.at<double>(0, 2), cy = K.at<double>(1, 2);
  std::vector<double> angles;
  angles.reserve(a.size());
  for (size_t i = 0; i < a.size(); ++i) {
    Eigen::Vector3d r0((a[i].x - cx) / fx, (a[i].y - cy) / fy, 1.0);
    Eigen::Vector3d r1((b[i].x - cx) / fx, (b[i].y - cy) / fy, 1.0);
    r0.normalize();
    r1 = R.transpose() * r1;
    r1.normalize();
    angles.push_back(std::acos(std::clamp(r0.dot(r1), -1.0, 1.0)) *
                     180.0 / M_PI);
  }
  std::nth_element(angles.begin(), angles.begin() + angles.size() / 2,
                   angles.end());
  return angles[angles.size() / 2];
}

MonoInitialization InitializeModelPixels(
    const std::vector<cv::Point2f>& points0,
    const std::vector<cv::Point2f>& points1,
    const CameraCalibration& calibration, const MonoInitializerConfig& config) {
  const auto model = MakeCameraModel(calibration);
  const size_t count = std::min(points0.size(), points1.size());
  std::vector<cv::Point2f> mapped0, mapped1;
  std::vector<size_t> valid;
  std::vector<Eigen::Vector3d> bearings0(count), bearings1(count);
  const auto& k = calibration.intrinsics;
  const auto perspective_pixel = [&](const Eigen::Vector3d& ray) {
    return cv::Point2f(k[0] * ray.x() / ray.z() + k[2],
                       k[1] * ray.y() / ray.z() + k[3]);
  };
  for (size_t i = 0; i < count; ++i) {
    if (!model->unproject({points0[i].x, points0[i].y}, bearings0[i]) ||
        !model->unproject({points1[i].x, points1[i].y}, bearings1[i]))
      continue;
    valid.push_back(i);
    // Seed the same two-view estimator from rays away from the perspective
    // singularity. All calibrated rays can contribute to the final map.
    if (bearings0[i].z() < .35 || bearings1[i].z() < .35) continue;
    mapped0.push_back(perspective_pixel(bearings0[i]));
    mapped1.push_back(perspective_pixel(bearings1[i]));
  }
  auto perspective = calibration;
  perspective.projection = CameraProjection::kPinhole;
  perspective.distortion.clear();
  auto result = InitializeFromCorrespondences(mapped0, mapped1, perspective,
                                                config);
  result.matches = static_cast<int>(count);
  if (!result.success) return result;

  const StereoCameraRig views(model, model, result.rotation, result.translation);
  result.points0.clear();
  result.points1.clear();
  result.points3d.clear();
  std::vector<double> angles;
  for (size_t i : valid) {
    const Eigen::Vector2d a(points0[i].x, points0[i].y);
    const Eigen::Vector2d b(points1[i].x, points1[i].y);
    Eigen::Vector3d point;
    if (!views.Triangulate(a, b, config.min_landmark_range, 65, point)) continue;
    Eigen::Vector2d projected;
    if (!views.ProjectRight(point, projected) ||
        (projected - b).norm() > config.reproj_threshold_px)
      continue;
    const double cosine = (result.rotation * bearings0[i]).dot(bearings1[i]);
    angles.push_back(std::acos(std::clamp(cosine, -1., 1.)) * 180. / M_PI);
    result.points0.push_back(points0[i]);
    result.points1.push_back(points1[i]);
    result.points3d.push_back(point);
  }
  result.triangulated = static_cast<int>(angles.size());
  result.inliers = result.triangulated;
  result.parallax_deg = 0;
  if (!angles.empty()) {
    const auto middle = angles.begin() + angles.size() / 2;
    std::nth_element(angles.begin(), middle, angles.end());
    result.parallax_deg = *middle;
  }
  result.success = result.triangulated >= config.min_triangulated &&
                   result.parallax_deg >= config.min_parallax_deg &&
                   (result.model != "homography" ||
                    result.parallax_deg <= config.max_homography_parallax_deg);
  if (!result.success) result.model = "failure";
  return result;
}

}  // namespace

MonoInitialization InitializeFromCorrespondences(
    const std::vector<cv::Point2f>& points0,
    const std::vector<cv::Point2f>& points1,
    const CameraCalibration& calibration,
    const MonoInitializerConfig& config) {
  MonoInitialization result;
  result.matches = static_cast<int>(std::min(points0.size(), points1.size()));
  if (calibration.intrinsics.size() < 4 || result.matches < config.min_matches) {
    result.model = "failure";
    return result;
  }
  if (calibration.projection != CameraProjection::kPinhole)
    return InitializeModelPixels(points0, points1, calibration, config);
  const cv::Mat K = CameraMatrix(calibration);
  std::vector<cv::Point2f> a(points0.begin(), points0.begin() + result.matches);
  std::vector<cv::Point2f> b(points1.begin(), points1.begin() + result.matches);
  UndistortIfNeeded(a, b, calibration, K);

  if (config.calibrated_essential) {
    cv::Mat mask, rotation, translation;
    const cv::Mat essential = cv::findEssentialMat(
        a, b, K, cv::RANSAC, config.ransac_probability,
        config.ransac_threshold_px, mask);
    result.model = "failure";
    if (essential.rows != 3 ||
        cv::recoverPose(essential, a, b, K, rotation, translation, mask) <
            config.min_inliers)
      return result;
    std::vector<cv::Point2f> inliers0, inliers1;
    for (int i = 0; i < result.matches; ++i)
      if (mask.at<uchar>(i)) {
        inliers0.push_back(a[i]);
        inliers1.push_back(b[i]);
      }
    cv::cv2eigen(rotation, result.rotation);
    cv::cv2eigen(translation, result.translation);
    auto triangulated = Triangulate(inliers0, inliers1, result.rotation,
                                     result.translation, K,
                                     config.reproj_threshold_px);
    result.inliers = static_cast<int>(inliers0.size());
    result.triangulated = static_cast<int>(triangulated.points.size());
    result.parallax_deg = MedianParallax(triangulated.p0, triangulated.p1, K,
                                         result.rotation);
    if (result.triangulated < config.min_triangulated ||
        result.parallax_deg < config.min_parallax_deg)
      return result;
    result.model = "essential";
    result.points0 = std::move(triangulated.p0);
    result.points1 = std::move(triangulated.p1);
    result.points3d = std::move(triangulated.points);
    result.success = true;
    return result;
  }

  cv::Mat maskF, maskH;
  cv::Mat F = cv::findFundamentalMat(a, b, cv::FM_RANSAC,
                                     config.ransac_threshold_px,
                                     config.ransac_probability, maskF);
  cv::Mat H = cv::findHomography(a, b, cv::RANSAC,
                                 config.ransac_threshold_px, maskH,
                                 static_cast<int>(config.ransac_probability *
                                                  2000));
  const int inliersF = CountInliers(maskF, result.matches);
  const int inliersH = CountInliers(maskH, result.matches);
  if (F.empty() && H.empty()) {
    result.model = "failure";
    return result;
  }

  double scoreH = H.empty() ? 1e18
                            : HomographyScore(H, a, b, maskH,
                                              config.ransac_threshold_px);
  double scoreF = F.empty() ? 1e18
                            : FundamentalScore(F, a, b, maskF,
                                               config.ransac_threshold_px);
  const double ratioH = scoreH + scoreF > 1e-12 ? scoreH / (scoreH + scoreF) : 0;

  bool use_homography = false;
  if (!F.empty() && inliersF >= config.min_inliers) {
    use_homography = inliersH >= config.min_inliers && ratioH > 0.45;
  } else if (!H.empty() && inliersH >= config.min_inliers) {
    use_homography = true;
  }

  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
  Triangulated best;
  double best_parallax = 0;

  if (!use_homography && !F.empty()) {
    cv::Mat E = K.t() * F * K;
    cv::Mat Rcv, tcv, maskPose;
    if (cv::recoverPose(E, a, b, K, Rcv, tcv, maskPose) > 0) {
      cv::cv2eigen(Rcv, R);
      cv::cv2eigen(tcv, t);
      best = Triangulate(a, b, R, t, K, config.reproj_threshold_px);
      best_parallax = MedianParallax(best.p0, best.p1, K, R);
      result.model = "fundamental";
    }
  }

  const bool need_homography =
      use_homography || best.points.size() <
                            static_cast<size_t>(config.min_triangulated);
  if (need_homography && !H.empty()) {
    std::vector<cv::Mat> rotations, translations, normals;
    try {
      cv::decomposeHomographyMat(H, K, rotations, translations, normals);
    } catch (const cv::Exception&) {
      rotations.clear();
    }
    Triangulated best_h;
    Eigen::Matrix3d best_R = R;
    Eigen::Vector3d best_t = t;
    for (size_t i = 0; i < rotations.size(); ++i) {
      Eigen::Matrix3d Ri;
      Eigen::Vector3d ti;
      cv::cv2eigen(rotations[i], Ri);
      cv::cv2eigen(translations[i], ti);
      if (ti.norm() < 1e-9) continue;
      ti.normalize();
      Triangulated candidate = Triangulate(a, b, Ri, ti, K,
                                           config.reproj_threshold_px);
      if (candidate.points.size() > best_h.points.size()) {
        best_h = std::move(candidate);
        best_R = Ri;
        best_t = ti;
      }
    }
    if (best_h.points.size() >= best.points.size()) {
      best = std::move(best_h);
      R = best_R;
      t = best_t;
      best_parallax = MedianParallax(best.p0, best.p1, K, R);
      result.model = "homography";
    }
  }

  if (t.norm() < 1e-9) {
    result.model = "failure";
    return result;
  }
  result.inliers = static_cast<int>(best.points.size());
  result.triangulated = static_cast<int>(best.points.size());
  result.rotation = R;
  result.translation = t / t.norm();
  result.points0 = std::move(best.p0);
  result.points1 = std::move(best.p1);
  result.points3d = std::move(best.points);
  result.parallax_deg = best_parallax;
  result.success =
      result.triangulated >= config.min_triangulated &&
      result.parallax_deg >= config.min_parallax_deg &&
      (result.model == "homography"
           ? result.parallax_deg <= config.max_homography_parallax_deg
           : true);
  if (!result.success) result.model = "failure";
  return result;
}

MonoInitialization InitializeMonocular(const cv::Mat& image0,
                                       const cv::Mat& image1,
                                       const CameraCalibration& calibration,
                                       const MonoInitializerConfig& config,
                                       const cv::Mat& mask0,
                                       const cv::Mat& mask1) {
  MonoInitialization result;
  if (image0.empty() || image1.empty()) return result;
  cv::Mat g0 = image0.channels() == 1 ? image0 : cv::Mat();
  cv::Mat g1 = image1.channels() == 1 ? image1 : cv::Mat();
  if (g0.empty()) cv::cvtColor(image0, g0, cv::COLOR_BGR2GRAY);
  if (g1.empty()) cv::cvtColor(image1, g1, cv::COLOR_BGR2GRAY);
  cv::Ptr<cv::ORB> orb = cv::ORB::create(config.orb_features);
  std::vector<cv::KeyPoint> k0, k1;
  cv::Mat d0, d1;
  orb->detectAndCompute(g0, mask0, k0, d0);
  orb->detectAndCompute(g1, mask1, k1, d1);
  if (d0.empty() || d1.empty()) {
    result.model = "failure";
    return result;
  }
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  std::vector<std::vector<cv::DMatch>> knn;
  matcher.knnMatch(d0, d1, knn, 2);
  std::vector<cv::Point2f> a, b;
  for (const auto& m : knn) {
    if (m.size() < 2) continue;
    if (m[0].distance < config.match_ratio * m[1].distance) {
      a.push_back(k0[m[0].queryIdx].pt);
      b.push_back(k1[m[0].trainIdx].pt);
    }
  }
  return InitializeFromCorrespondences(a, b, calibration, config);
}

}  // namespace keyframe
