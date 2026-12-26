#ifndef TIGER_VSLAM_MONO_INITIALIZER_H_
#define TIGER_VSLAM_MONO_INITIALIZER_H_

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "tiger_vslam/camera_model.h"

namespace keyframe {

// ORB_SLAM2-style two-view monocular initialization: estimate the relative
// pose between two frames from 2D correspondences (homography / fundamental
// RANSAC), then triangulate the inliers. Translation is recovered only up to
// scale (|t| = 1); the pipeline must resolve scale later (e.g. Sim3 to truth or
// a metric prior).
struct MonoInitializerConfig {
  int orb_features = 1200;
  double match_ratio = 0.75;
  int min_matches = 60;
  int min_inliers = 40;
  int min_triangulated = 40;
  double ransac_threshold_px = 1.0;
  double reproj_threshold_px = 4.0;
  double min_parallax_deg = 3.0;
  double max_homography_parallax_deg = 1.0;
  double ransac_probability = 0.99;
  bool calibrated_essential = false;
  double min_landmark_range = .3;
};

struct MonoInitialization {
  bool success = false;
  std::string model;  // "fundamental", "homography", "essential" or "failure"
  // T_cam1_from_cam0: maps a point in camera-0 frame to camera-1 frame.
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  Eigen::Vector3d translation = Eigen::Vector3d::Zero();  // |t| = 1
  // Correspondences and triangulated points (in camera-0 frame), filtered to
  // the successfully triangulated inliers.
  std::vector<cv::Point2f> points0, points1;
  std::vector<Eigen::Vector3d> points3d;
  int matches = 0;
  int inliers = 0;
  int triangulated = 0;
  double parallax_deg = 0;
};

// Detect + match ORB features on the two grayscale images, then initialize.
MonoInitialization InitializeMonocular(const cv::Mat& image0,
                                       const cv::Mat& image1,
                                       const CameraCalibration& calibration,
                                       const MonoInitializerConfig& config = {},
                                       const cv::Mat& mask0 = {},
                                       const cv::Mat& mask1 = {});

// Core estimator for pre-matched correspondences (also used by tests).
MonoInitialization InitializeFromCorrespondences(
    const std::vector<cv::Point2f>& points0,
    const std::vector<cv::Point2f>& points1,
    const CameraCalibration& calibration,
    const MonoInitializerConfig& config = {});

}  // namespace keyframe

#endif  // TIGER_VSLAM_MONO_INITIALIZER_H_
