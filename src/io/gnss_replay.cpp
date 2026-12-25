#include "tiger_vslam/gnss_replay.h"

#include <yaml-cpp/yaml.h>

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "tiger_vslam/stereo_pipeline_config.h"

namespace keyframe {
namespace {
using Path = std::filesystem::path;
constexpr char fix_header[] =
    "timestamp_ns,latitude_deg,longitude_deg,height_m,"
    "sigma_e_m,sigma_n_m,sigma_u_m,status";
constexpr char raw_header[] =
    "timestamp_ns,satellite,sx_m,sy_m,sz_m,svx_mps,svy_mps,svz_mps,"
    "sat_clock_s,sat_drift_sps,pseudorange_m,doppler_hz,carrier_hz,"
    "sigma_range_m,sigma_rate_mps,code_delay_m,cn0_dbhz";

GnssSettings Settings(const Path& input, GnssMode mode, std::string& source) {
  const auto yaml = YAML::LoadFile((input / "sensor.yaml").string());
  if (!yaml.IsMap() || !yaml["mode"] ||
      yaml["mode"].as<std::string>() != GnssModeName(mode))
    throw std::invalid_argument("GNSS mode disagrees with sensor.yaml");
  std::unordered_set<std::string> keys{"mode",
                                       "body_to_antenna_m",
                                       "estimate_lever_arm",
                                       "lever_arm_prior_sigma_m",
                                       "time_offset_s",
                                       "source",
                                       "window_size",
                                       "min_baseline_m",
                                       "max_horizontal_sigma_m",
                                       "max_bracket_s",
                                       "coast_after_s"};
  for (const auto& item : yaml)
    if (!keys.erase(item.first.as<std::string>()))
      throw std::invalid_argument("Unknown or duplicate GNSS setting " +
                                  item.first.Scalar());
  GnssSettings s;
  s.mode = mode;
  if (yaml["source"]) {
    source = yaml["source"].as<std::string>();
    if (source.empty() || source.size() > 128 ||
        source.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRS"
                                 "TUVWXYZ0123456789_.-") != std::string::npos)
      throw std::invalid_argument(
          "GNSS source must be a short ASCII identifier");
  }
  const auto arm = yaml["body_to_antenna_m"];
  if (!arm.IsSequence() || arm.size() != 3)
    throw std::invalid_argument(
        "GNSS requires a 3-D body_to_antenna_m in sensor.yaml");
  for (int i = 0; i < 3; ++i) s.body_to_antenna_m[i] = arm[i].as<double>();
  if (yaml["estimate_lever_arm"])
    s.estimate_lever_arm = yaml["estimate_lever_arm"].as<bool>();
  if (yaml["lever_arm_prior_sigma_m"])
    s.lever_arm_prior_sigma_m = yaml["lever_arm_prior_sigma_m"].as<double>();
  const double offset = yaml["time_offset_s"].as<double>();
  if (!(std::abs(offset) <= 60.))
    throw std::invalid_argument(
        "GNSS time_offset_s requires a common time base");
  s.time_offset_ns = std::llround(offset * 1.e9);
  if (yaml["window_size"]) s.window_size = yaml["window_size"].as<int>();
  if (yaml["min_baseline_m"])
    s.min_baseline_m = yaml["min_baseline_m"].as<double>();
  if (yaml["max_horizontal_sigma_m"])
    s.max_horizontal_sigma_m = yaml["max_horizontal_sigma_m"].as<double>();
  if (yaml["max_bracket_s"])
    s.max_bracket_s = yaml["max_bracket_s"].as<double>();
  if (yaml["coast_after_s"])
    s.coast_after_s = yaml["coast_after_s"].as<double>();
  return s;
}

template <class T>
T Integer(const std::string& field) {
  T x{};
  const auto end = field.data() + field.size();
  const auto result = std::from_chars(field.data(), end, x);
  if (result.ec != std::errc() || result.ptr != end)
    throw std::invalid_argument("Expected integer field");
  return x;
}
double Number(const std::string& field) {
  size_t consumed = 0;
  const double x = std::stod(field, &consumed);
  if (consumed != field.size()) throw std::invalid_argument("Invalid number");
  return x;
}

struct Reader {
  std::string source = "unspecified";
  GnssSettings settings;
  std::ifstream stream;
  size_t line = 1;
  std::optional<GnssEpoch> next;
  std::vector<std::string> row;
  std::optional<int64_t> stamp;
  Reader(const Path& input, GnssMode mode, std::optional<bool> estimate_arm)
      : settings(Settings(input, mode, source)), stream(input / "data.csv") {
    if (estimate_arm) settings.estimate_lever_arm = *estimate_arm;
    std::string header;
    if (!std::getline(stream, header))
      throw std::invalid_argument("Missing or empty GNSS data.csv");
    if (!header.empty() && header.back() == '\r') header.pop_back();
    if (!header.empty() && header.front() == '#') header.erase(0, 1);
    if (header != (mode == GnssMode::kFix ? fix_header : raw_header))
      throw std::invalid_argument("Unexpected GNSS data.csv header or units");
    Read();
    if (!next) throw std::invalid_argument("No epochs in GNSS data.csv");
  }
  void NextRow() {
    std::string text;
    stamp.reset();
    while (std::getline(stream, text)) {
      ++line;
      if (!text.empty() && text.back() == '\r') text.pop_back();
      if (text.empty() || text[0] == '#') continue;
      row.clear();
      std::istringstream csv(text);
      for (std::string field; std::getline(csv, field, ',');)
        row.push_back(field);
      if (text.back() == ',' ||
          row.size() != (settings.mode == GnssMode::kFix ? 8u : 17u))
        throw std::invalid_argument("Incorrect column count");
      stamp = Integer<int64_t>(row[0]);
      if (*stamp < 0 || *stamp > INT64_MAX - 60000000000LL ||
          *stamp + settings.time_offset_ns < 0)
        throw std::invalid_argument("Invalid epoch timestamp");
      return;
    }
    if (!stream.eof()) throw std::runtime_error("GNSS read failed");
  }
  void Read() {
    try {
      next.reset();
      if (!stamp) NextRow();
      if (!stamp) return;
      GnssEpoch epoch;
      epoch.timestamp_ns = *stamp;
      std::unordered_set<std::string> seen;
      do {
        const auto vec = [&](int i) -> Vector3 {
          return {Number(row[i]), Number(row[i + 1]), Number(row[i + 2])};
        };
        if (settings.mode == GnssMode::kFix) {
          if (epoch.fix) throw std::invalid_argument("Duplicate position fix");
          epoch.fix = GnssFix{vec(1), vec(4), Integer<int>(row[7])};
        } else {
          if (!seen.insert(row[1]).second || seen.size() > 160)
            throw std::invalid_argument("Excess or duplicate satellite");
          epoch.satellites.push_back({row[1], vec(2), vec(5), Number(row[8]),
                                      Number(row[9]), Number(row[10]),
                                      Number(row[11]), Number(row[12]),
                                      Number(row[13]), Number(row[14]),
                                      Number(row[15]), Number(row[16])});
        }
        NextRow();
      } while (stamp && *stamp == epoch.timestamp_ns);
      if (stamp && *stamp < epoch.timestamp_ns)
        throw std::invalid_argument("Decreasing GNSS time");
      next = std::move(epoch);
    } catch (const std::exception& e) {
      throw std::invalid_argument("GNSS data.csv line " + std::to_string(line) +
                                  " " + e.what());
    }
  }
};

void Transform(std::ostream& out, const CameraPose& pose) {
  const Eigen::Quaterniond q(pose.rotation);
  out << ',' << pose.translation.x() << ',' << pose.translation.y() << ','
      << pose.translation.z() << ',' << q.x() << ',' << q.y() << ',' << q.z()
      << ',' << q.w();
}
}  // namespace

struct GnssReplay::Impl {
  Reader reader;
  std::ofstream poses, events;
  Path output;
  size_t epochs = 0, accepted = 0, rejected = 0, published = 0, coasting = 0;
  size_t correcting = 0;
  size_t recoveries = 0;
  bool started = false;
  GnssInputCallback observer;
  GnssNavigator navigation;
  std::optional<GlobalPose> last;
  bool live = false;
  std::ofstream joint;
  size_t joint_trials = 0, joint_updates = 0;
  int64_t joint_epoch = -1;
  std::shared_ptr<const GnssJointInput> pending;

  Impl(const Path& input, const Path& out, GnssMode mode,
       GnssInputCallback observe, std::optional<bool> estimate_arm)
      : reader(input, mode, estimate_arm),
        output(out),
        observer(std::move(observe)),
        navigation(reader.settings, [this](const GnssEvent& event) {
          ++epochs;
          if (event.recovery_sigma_m > 0.) ++recoveries;
          if (event.status == "aligned" || event.status == "fused")
            ++accepted;
          else if (event.status != "initializing")
            ++rejected;
          events << event.timestamp_ns << ',' << event.status << ','
                 << event.satellite_count << ',' << event.innovation_m;
          for (int j = 0; j < 4; ++j) events << ',' << event.clock_m[j];
          const auto& c = event.calibration;
          events << ',' << event.drift_mps;
          for (int j = 0; j < 3; ++j) events << ',' << c.body_to_antenna_m[j];
          events << ',' << c.lever_arm_observable_rank;
          if (accepted) {
            for (int j = 0; j < 3; ++j) events << ',' << c.anchor_ecef_m[j];
            events << ',' << c.yaw_enu_local_rad;
          } else {
            events << ",,,,";
          }
          events << ',' << event.recovery_sigma_m << '\n';
          if (!events) throw std::runtime_error("Cannot record GNSS event");
        }) {
    std::filesystem::create_directories(output);
    poses.open(output / "global_poses.csv");
    events.open(output / "gnss_events.csv");
    if (!poses || !events) throw std::runtime_error("Cannot open GNSS output");
    poses
        << std::setprecision(17)
        << "timestamp_ns,last_gnss_ns,coasting,east_m,north_m,up_m,qx,qy,qz,qw,"
           "latitude_deg,longitude_deg,height_m,enu_from_odom_tx,enu_from_odom_"
           "ty,"
           "enu_from_odom_tz,enu_from_odom_qx,enu_from_odom_qy,enu_from_odom_"
           "qz,"
           "enu_from_odom_qw,pending_east_m,pending_north_m,pending_up_m,"
           "pending_yaw_rad\n";
    events << std::setprecision(17)
           << "timestamp_ns,status,satellite_count,innovation_m,gps_clock_m,"
              "glo_clock_m,"
              "gal_clock_m,bds_clock_m,clock_drift_mps,"
              "lever_arm_x_m,lever_arm_y_m,lever_arm_z_m,lever_arm_observable_"
              "rank,"
              "anchor_ecef_x_m,anchor_ecef_y_m,anchor_ecef_z_m,yaw_enu_local_"
              "rad,recovery_sigma_m\n";
  }
};

GnssReplay::GnssReplay(const Path& input, const Path& output, GnssMode mode,
                       GnssInputCallback observe,
                       std::optional<bool> estimate_arm)
    : impl_(std::make_unique<Impl>(input, output, mode, std::move(observe),
                                   estimate_arm)) {}
GnssReplay::~GnssReplay() = default;
GnssMode GnssReplay::DetectMode(const Path& input) {
  const auto yaml = YAML::LoadFile((input / "sensor.yaml").string());
  if (!yaml.IsMap() || !yaml["mode"])
    throw std::invalid_argument("Missing GNSS mode in sensor.yaml");
  const auto mode = ParseGnssMode(yaml["mode"].as<std::string>());
  if (mode == GnssMode::kOff)
    throw std::invalid_argument(
        "--gvins requires mode fix or raw in GNSS sensor.yaml");
  return mode;
}
GnssSettings GnssReplay::Check(const Path& input, GnssMode mode,
                               std::optional<bool> estimate_arm) {
  Reader reader(input, mode, estimate_arm);
  GnssNavigator check(reader.settings);
  while (reader.next) reader.Read();
  return reader.settings;
}

void GnssReplay::ObserveBeforeStart(int64_t stamp) {
  auto& v = *impl_;
  if (v.started) return;
  auto& reader = v.reader;
  while (reader.next &&
         reader.next->timestamp_ns + reader.settings.time_offset_ns < stamp) {
    if (v.observer) v.observer(*reader.next, reader.settings);
    reader.Read();
  }
}

void GnssReplay::EnableJoint() {
  auto& v = *impl_;
  if (v.started || v.live)
    throw std::logic_error(
        "Install one GNSS refiner before starting the stream");
  v.live = true;
  v.joint.open(v.output / "gnss_joint.csv");
  if (!v.joint) throw std::runtime_error("Cannot open GNSS joint output");
  v.joint
      << std::setprecision(17)
      << "timestamp_ns,last_gnss_ns,accepted,solve_ms,status,incoming_prior,"
         "epochs,satellites,"
         "pixels,points,yaw_active,yaw_enu_local_rad,anchor_ecef_x_m,"
         "anchor_ecef_y_m,anchor_ecef_z_m,ve_mps,vn_mps,vu_mps,bgx,bgy,bgz,"
         "bax,bay,baz,lever_arm_x_m,lever_arm_y_m,lever_arm_z_m,gps_clock_m,"
         "glo_clock_m,gal_clock_m,bds_clock_m,clock_drift_mps,camera_imu_"
         "offset_ns,"
         "body_from_camera_tx,body_from_camera_ty,body_from_camera_tz,"
         "body_from_camera_qx,body_from_camera_qy,body_from_camera_qz,body_"
         "from_camera_qw\n";
}

std::shared_ptr<const GnssJointInput> GnssReplay::PendingWindow() const {
  return impl_->pending;
}

void GnssReplay::RecordWindow(int64_t stamp, const GnssJointFit& fit) {
  auto& v = *impl_;
  if (!v.pending) return;
  const auto epoch = v.pending->seed.last_gnss_ns;
  v.pending.reset();
  ++v.joint_trials;
  const bool ok = fit.status == "accepted";
  auto& joint = v.joint;
  joint << stamp << ',' << epoch << ',' << ok << ',' << fit.solve_ms << ','
        << fit.status << ',' << fit.incoming_prior;
  if (!ok) {
    joint << std::string(6 + 5 * 3 + 5 + 1 + 7, ',');
  } else {
    ++v.joint_updates;
    joint << ',' << fit.epochs << ',' << fit.satellites << ',' << fit.pixels
          << ',' << fit.points << ',' << fit.yaw_active << ',' << fit.yaw;
    for (const auto* vec : {&fit.anchor_ecef_m, &fit.velocity, &fit.gyro_bias,
                            &fit.accel_bias, &fit.body_to_antenna_m})
      for (int j = 0; j < 3; ++j) joint << ',' << (*vec)[j];
    for (int j = 0; j < 4; ++j) joint << ',' << fit.clock_m[j];
    joint << ',' << fit.drift_mps << ',' << fit.camera_imu_offset_ns;
    Transform(joint, fit.body_from_camera);
  }
  joint << '\n';
  if (!joint) throw std::runtime_error("Cannot record joint GNSS estimate");
}

std::optional<GlobalPose> GnssReplay::Advance(
    int64_t stamp, const CameraPose& odometry,
    const CameraPose& gravity_from_odom) {
  auto& v = *impl_;
  auto& reader = v.reader;
  ObserveBeforeStart(stamp);
  while (reader.next &&
         reader.next->timestamp_ns + reader.settings.time_offset_ns <= stamp) {
    if (v.observer) v.observer(*reader.next, reader.settings);
    if (!v.navigation.Push(std::move(*reader.next)))
      throw std::invalid_argument("Invalid or unordered GNSS epoch");
    reader.Read();
  }
  v.started = true;
  const auto local = Compose(gravity_from_odom, odometry);
  v.last = v.navigation.Advance(stamp, local);
  if (v.last) {
    if (v.live && v.last->last_gnss_ns > v.joint_epoch) {
      v.joint_epoch = v.last->last_gnss_ns;
      v.pending = std::make_shared<GnssJointInput>(
          v.navigation.JointInput(*v.last, false));
    }
    v.last->enu_from_odom = Compose(v.last->enu_from_odom, gravity_from_odom);
    const auto& pose = *v.last;
    ++v.published;
    v.coasting += pose.coasting;
    v.correcting += pose.Correcting();
    v.poses << stamp << ',' << pose.last_gnss_ns << ',' << int(pose.coasting);
    Transform(v.poses, pose.enu_from_body);
    v.poses << ',' << pose.body_geodetic.x() << ',' << pose.body_geodetic.y()
            << ',' << pose.body_geodetic.z();
    Transform(v.poses, pose.enu_from_odom);
    v.poses << ',' << pose.pending_enu_m.x() << ',' << pose.pending_enu_m.y()
            << ',' << pose.pending_enu_m.z() << ',' << pose.pending_yaw_rad
            << '\n';
    if (!v.poses) throw std::runtime_error("Cannot record global pose");
  }
  return v.last;
}
bool GnssReplay::Finish() {
  auto& v = *impl_;
  v.poses.close();
  v.events.close();
  if (v.live) v.joint.close();
  std::ofstream out(v.output / "gnss_summary.json");
  const auto& settings = v.reader.settings;
  const auto calibration =
      v.last ? v.last->calibration : v.navigation.Calibration();
  const auto vector = [&](const char* key, const Vector3& x) {
    out << ",\"" << key << "\":[" << x.x() << ',' << x.y() << ',' << x.z()
        << ']';
  };
  out << std::setprecision(17) << "{\"mode\":\""
      << GnssModeName(v.reader.settings.mode) << "\",\"source\":\""
      << v.reader.source
      << "\",\"time_offset_ns\":" << v.reader.settings.time_offset_ns
      << ",\"aligned\":" << (v.last ? "true" : "false")
      << ",\"epochs\":" << v.epochs << ",\"updates\":" << v.accepted
      << ",\"rejected\":" << v.rejected << ",\"poses\":" << v.published
      << ",\"coasting\":" << v.coasting << ",\"correcting\":" << v.correcting
      << ",\"motion_recoveries\":" << v.recoveries
      << ",\"joint_viba\":" << (v.live ? "true" : "false")
      << ",\"joint_trials\":" << v.joint_trials
      << ",\"joint_updates\":" << v.joint_updates << ",\"estimate_lever_arm\":"
      << (settings.estimate_lever_arm ? "true" : "false")
      << ",\"lever_arm_prior_sigma_m\":" << settings.lever_arm_prior_sigma_m
      << ",\"lever_arm_observable_rank\":"
      << calibration.lever_arm_observable_rank;
  vector("initial_body_to_antenna_m", settings.body_to_antenna_m);
  vector("body_to_antenna_m", calibration.body_to_antenna_m);
  if (v.last) {
    vector("origin_lla", v.last->origin_geodetic);
    vector("anchor_ecef_m", calibration.anchor_ecef_m);
    out << ",\"yaw_enu_local_rad\":" << calibration.yaw_enu_local_rad;
  }
  out << "}\n";
  out.close();
  if (!out || !v.poses || !v.events || (v.live && !v.joint))
    throw std::runtime_error("Cannot write GNSS result");
  if (!v.last)
    std::clog << "[TigerVSLAM WARN] GNSS alignment unavailable. Check clocks, "
                 "quality and motion.\n";
  return v.navigation.Aligned();
}
}  // namespace keyframe
