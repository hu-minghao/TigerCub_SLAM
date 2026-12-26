#include <opencv2/opencv.hpp>

#include "camodocal/camera_models/EquidistantCamera.h"
#include "points.h"
// The two upstream ROS nodes export incompatible globals for ROW and COL.
#define ROW trackerRows
#define COL trackerCols
#include "feature_tracker.cpp"
int MAX_CNT, MIN_DIST, ROW, COL, FOCAL_LENGTH = 460, FISHEYE = 1, EQUALIZE = 0;
double F_THRESHOLD = 1.0;
bool PUB_THIS_FRAME;
static FeatureTracker tracker;
void configureCamera(const Rig& r, int count, int dist) {
  MAX_CNT = count;
  MIN_DIST = dist;
  ROW = r.height;
  COL = r.width;
  tracker.m_camera.reset(
      new camodocal::EquidistantCamera("cam0", COL, ROW, r.D[0], r.D[1], r.D[2],
                                       r.D[3], r.K[0], r.K[1], r.K[2], r.K[3]));
}
bool extractFeatures(const cv::Mat& image, const cv::Mat& mask, double t,
                     bool publish, Points& points) {
  PUB_THIS_FRAME = publish;
  tracker.fisheye_mask = mask;
  tracker.readImage(image, t);
  for (unsigned k = 0; tracker.updateID(k); ++k) {
  }
  if (!publish) return false;
  for (size_t k = 0; k < tracker.ids.size(); ++k) {
    if (tracker.track_cnt[k] < 2) continue;
    const auto x = tracker.cur_un_pts[k], p = tracker.cur_pts[k],
               v = tracker.pts_velocity[k];
    Eigen::Matrix<double, 7, 1> measurement;
    measurement << x.x, x.y, 1, p.x, p.y, v.x, v.y;
    points[tracker.ids[k]].emplace_back(0, measurement);
  }
  return true;
}
