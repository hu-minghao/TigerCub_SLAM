// Offline substitute for the VINS-Mono ROS transport layer.
// Tracking, initialization, optimization, failure detection and reset come from
// the unmodified external VINS-Mono build. No ground truth enters this program.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "estimator.h"
#include "points.h"

using Clock = std::chrono::steady_clock;
int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             Clock::now().time_since_epoch())
      .count();
}

double INIT_DEPTH = 5, MIN_PARALLAX = 10. / 460.;
double ACC_N, ACC_W, GYR_N, GYR_W;
std::vector<Eigen::Matrix3d> RIC;
std::vector<Eigen::Vector3d> TIC;
Eigen::Vector3d G{0, 0, 9.81};
double BIAS_ACC_THRESHOLD = .1, BIAS_GYR_THRESHOLD = .1, SOLVER_TIME = .04;
int NUM_ITERATIONS = 8, ESTIMATE_EXTRINSIC = 0, ESTIMATE_TD = 0,
    ROLLING_SHUTTER = 0;
std::string EX_CALIB_RESULT_PATH, VINS_RESULT_PATH, IMU_TOPIC;
double ROW, COL, TD, TR;
static Estimator vio;

static void receive(void* p, size_t n) {
  if (fread(p, 1, n, stdin) != n) throw std::runtime_error("short input");
}
struct Sample {
  double time;
  Eigen::Vector3d w, a;
};
struct ImuFeed {
  std::vector<Sample> stream;
  size_t next = 0;
  double at = -1;
  explicit ImuFeed(const char* path) {
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream in(line);
      std_msgs::Header h;
      Sample s;
      if (!(in >> h.stamp.ns >> s.w[0] >> s.w[1] >> s.w[2] >> s.a[0] >>
            s.a[1] >> s.a[2]))
        throw std::runtime_error("invalid IMU record");
      s.time = h.stamp.toSec();
      if (!stream.empty() && s.time <= stream.back().time)
        throw std::runtime_error("unordered IMU");
      stream.push_back(s);
    }
    if (stream.empty()) throw std::runtime_error("missing IMU");
  }
  bool advance(double end) {
    if (stream.back().time <= end || stream[next].time >= end) return false;
    // Leave the first IMU packet at or after the image in the queue, as in
    // getMeasurements(). Interpolate the sample at the actual exposure time.
    if (at < 0) at = stream.front().time;
    while (stream[next].time < end) {
      const auto& s = stream[next++];
      if (s.time < at) throw std::runtime_error("non-causal IMU");
      vio.processIMU(s.time - at, s.a, s.w);
      at = s.time;
    }
    const auto& b = stream[next];
    const auto& a = stream[next - 1];
    const double u = (end - at) / (b.time - at);
    vio.processIMU(end - at, (1 - u) * a.a + u * b.a, (1 - u) * a.w + u * b.w);
    at = end;
    return true;
  }
};

int main(int argc, char** argv) try {
  if (argc != 7) return 2;
  cv::setNumThreads(1);
  const int freq = std::stoi(argv[3]), count = std::stoi(argv[4]),
            dist = std::stoi(argv[5]);
  const double hold = std::stod(argv[6]);
  Rig r;
  receive(&r, sizeof r);
  ROW = r.height;
  COL = r.width;
  TD = r.td;
  ACC_N = r.accel;
  ACC_W = r.accel_walk;
  GYR_N = r.gyro;
  GYR_W = r.gyro_walk;
  if (!r.corrected) {
    ROLLING_SHUTTER = 1;
    TR = r.readout;
    ESTIMATE_TD = 1;
  }
  Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> x(r.Tbc);
  RIC.push_back(
      Eigen::Quaterniond(x.leftCols<3>()).normalized().toRotationMatrix());
  TIC.push_back(x.col(3));
  configureCamera(r, count, dist);
  vio.setParameter();
  ImuFeed imu(argv[1]);
  std::ofstream log(argv[2]);
  if (!log) throw std::runtime_error("cannot open VINS event log");
  log << std::setprecision(15);
  log << "frame,stamp_ns,elapsed_s,io_and_process_ms,track_ms,process_ms,"
         "features,attempts,starts,restarts,active,td,px,py,pz,qx,qy,qz,qw,bg,"
         "ba,velocity\n";
  int64_t start = 0, t0 = 0, stable = 0;
  double epoch = 0, last = 0;
  int pubs = 1, skipped = 0, attempts = 0, starts = 0, restarts = 0;
  for (int i = 0; i < r.frames; ++i) {
    Frame f;
    receive(&f, sizeof f);
    // Each frame owns new storage: the tracker keeps the previous Mat.
    cv::Mat image(r.height, r.width, CV_8UC1), mask(r.height, r.width, CV_8UC1);
    receive(image.data, image.total());
    receive(mask.data, mask.total());
    std_msgs::Header h;
    h.stamp.ns = f.stamp;
    const double stamp = h.stamp.toSec();
    if (!i) {
      last = epoch = stamp;
      t0 = f.stamp;
      start = f.generated_steady_ns;
      continue;
    }
    if (stamp - last > 1. || stamp <= last)
      throw std::runtime_error("camera timestamp jump");
    last = stamp;
    const int rate = freq ? freq : 100;
    const double current = pubs / (stamp - epoch);
    const bool publish = std::round(current) <= rate;
    if (publish && std::abs(current - rate) < .01 * rate) {
      epoch = stamp;
      pubs = 0;
    }
    Points points;
    const int64_t a = now_ns();
    if (!extractFeatures(image, mask, stamp, publish, points)) continue;
    const int64_t b = now_ns();
    ++pubs;
    // Both feature_tracker_node (init_pub) and estimator_node (init_feature)
    // skip their first point packet. The image time origin does not change.
    if (skipped++ < 2 || !imu.advance(stamp + vio.td)) continue;
    const bool previous = vio.solver_flag == Estimator::NON_LINEAR;
    const double old_attempt = vio.initial_timestamp;
    vio.processImage(points, h);
    const int64_t c = now_ns();
    if (!previous && vio.initial_timestamp != old_attempt) ++attempts;
    const bool active = vio.solver_flag == Estimator::NON_LINEAR;
    if (active && !previous) {
      stable = f.stamp;
      ++starts;
    }
    if (!active && previous) {
      stable = 0;
      ++restarts;
    }
    const int k = WINDOW_SIZE;
    const Eigen::Vector3d p = vio.Ps[k] + vio.Rs[k] * vio.tic[0];
    const Eigen::Quaterniond q(vio.Rs[k] * vio.ric[0]);
    if (active && (!p.allFinite() || !q.coeffs().allFinite()))
      throw std::runtime_error("non-finite state");
    log << i << ',' << f.stamp << ',' << (f.stamp - t0) * 1e-9 << ','
        << (c - start) * 1e-6 << ',' << (b - a) * 1e-6 << ',' << (c - b) * 1e-6
        << ',' << points.size() << ',' << attempts << ',' << starts << ','
        << restarts << ',' << active << ',' << vio.td << ',' << p.x() << ','
        << p.y() << ',' << p.z() << ',' << q.x() << ',' << q.y() << ',' << q.z()
        << ',' << q.w() << ',' << vio.Bgs[k].norm() << ',' << vio.Bas[k].norm()
        << ',' << vio.Vs[k].norm() << '\n';
    log.flush();
    if (!log) return 3;
    if (hold >= 0 && active && (f.stamp - stable) * 1.e-9 >= hold) break;
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "VINS estimator error: " << e.what() << '\n';
  return 1;
}
