#include <QApplication>
#include <QBuffer>
#include <QCheckBox>
#include <QElapsedTimer>
#include <QFile>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QPainter>
#include <QTemporaryDir>
#include <QThread>
#include <QTimer>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "runtime_camera_rig.h"
#include "runtime_ground_map.h"
#include "runtime_map_tiles.h"
#include "tiger_vslam/gnss_replay.h"

namespace {
using namespace keyframe;
void Check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
void Wait(const std::function<bool()>& ready) {
  QElapsedTimer clock;
  clock.start();
  while (!ready()) {
    QApplication::processEvents();
    QThread::msleep(5);
    if (clock.elapsed() > 4000) throw std::runtime_error("Map load timeout");
  }
}
int Count(const QImage& image, const QColor& color) {
  int count = 0;
  for (int y = 45; y < image.height() - 54; ++y)
    for (int x = 122; x < image.width() - 10; ++x)
      count += image.pixelColor(x, y) == color;
  return count;
}

void RigGeometry() {
  RuntimeSnapshot frame;
  frame.trajectory.push_back(
      {1,
       {Eigen::AngleAxisd(.3, Vector3::UnitY()).toRotationMatrix(),
        {3., 4., 5.}},
       true,
       0});
  frame.rig_calibrated = true;
  frame.body_from_cam0 = {
      Eigen::AngleAxisd(.6, Vector3::UnitX()).toRotationMatrix(),
      {.8, -.2, .05}};
  frame.map_meters_per_unit = .25;
  const auto mono = CameraRigInScene(frame, false, false);
  Check(!mono.cam1 && !mono.imu, "Monocular scene must have just cam0");
  const auto vi = CameraRigInScene(frame, false, true);
  Check(vi.imu && !vi.cam1, "Monocular VI needs its own IMU pose");
  CameraPose arm = frame.body_from_cam0;
  arm.translation *= 4.;
  Check(
      (Compose(*vi.imu, arm).translation - vi.cam0.translation).norm() < 1.e-8,
      "Monocular VI arm must use the current visual scale");
  frame.map_meters_per_unit = 1.;
  frame.cam0_from_cam1 =
      CameraPose{Eigen::AngleAxisd(-.13, Vector3::UnitY()).toRotationMatrix(),
                 {.28, .03, -.01}};
  const auto stereo = CameraRigInScene(frame, false, false);
  Check(stereo.cam1 && !stereo.imu, "Stereo scene needs two physical cameras");
  auto check = [&](const CameraRigPoses& rig) {
    const auto relative = Compose(Inverse(rig.cam0), *rig.cam1);
    Check(
        (relative.rotation - frame.cam0_from_cam1->rotation).norm() < 1.e-10 &&
            (relative.translation - frame.cam0_from_cam1->translation).norm() <
                1.e-10,
        "Right camera must retain its full calibrated rotation and "
        "translation");
  };
  check(stereo);
  frame.global_pose.emplace();
  frame.global_pose->enu_from_body = {
      Eigen::AngleAxisd(1., Vector3::UnitZ()).toRotationMatrix(),
      {40., -7., 1.}};
  Check(!CameraRigInScene(frame, true, true).antenna,
        "Zero lever arm must not draw an unrelated antenna");
  const Vector3 antenna_arm(.45, -.2, 1.);
  frame.global_pose->calibration.body_to_antenna_m = antenna_arm;
  const auto fused = CameraRigInScene(frame, true, true);
  check(fused);
  Check(fused.imu &&
            (fused.imu->translation - Vector3(40., -7., 1.)).norm() < 1.e-8 &&
            (fused.cam0.translation -
             Compose(*fused.imu, frame.body_from_cam0).translation)
                    .norm() < 1.e-8,
        "GNSS IMU and both cameras must refer to the same exposure");
  Check(fused.antenna &&
            (*fused.antenna - fused.imu->Transform(antenna_arm)).norm() < 1.e-8 &&
            !CameraRigInScene(frame, true, false).antenna,
        "Antenna must rotate with the IMU and respect its visibility");
}

void RigControls() {
  TrajectoryView view(nullptr, true);
  view.resize(760, 530);
  view.show();
  auto frame = std::make_shared<RuntimeSnapshot>();
  frame->trajectory = {{1, {}, true, 0}};
  frame->rig_calibrated = true;
  frame->body_from_cam0.translation = {-.04, .02, .005};
  view.SetSnapshot(frame);
  auto* imu = view.findChild<QCheckBox*>("imuLayerControl");
  auto* magnify = view.findChild<QCheckBox*>("magnifyRigControl");
  Check(imu && magnify && magnify->isVisible(), "Mono VI rig control missing");
  Check(!magnify->toolTip().contains("C1"),
        "Mono rig should not mention a right camera");
  imu->setChecked(false);
  Check(!magnify->isVisible(),
        "Disabling IMU on a paused mono VI frame left a phantom rig");
  auto stereo = std::make_shared<RuntimeSnapshot>(*frame);
  stereo->cam0_from_cam1 = CameraPose{Matrix3::Identity(), {.12, 0., 0.}};
  view.SetSnapshot(stereo);
  Check(magnify->isVisible() && magnify->toolTip().contains("0.1200"),
        "Disabling IMU hid the physical stereo baseline");
  imu->setChecked(true);
  Check(magnify->toolTip().contains("IMU"),
        "Paused rig tooltip did not show the IMU lever arm");
  const auto magnified = view.grab().toImage();
  magnify->setChecked(false);
  Check(magnified != view.grab().toImage(),
        "Rig magnification did not affect drawing");
}

void LocalMap() {
  QTemporaryDir tmp;
  const auto file = tmp.filePath("map.geojson");
  QFile out(file);
  Check(out.open(QIODevice::WriteOnly), "Create map fixture");
  out.write(R"({"type":"FeatureCollection","features":[
    {"type":"Feature","properties":{"building":"yes"},"geometry":{"type":"Polygon",
     "coordinates":[[[0.00003,0.00003],[0.00025,0.00003],[0.00025,0.00025],
                     [0.00003,0.00025],[0.00003,0.00003]]]}},
    {"type":"Feature","properties":{"highway":"primary"},"geometry":{"type":"LineString",
     "coordinates":[[-0.0005,0.0],[0.0005,0.0]]}}]})");
  out.close();
  TrajectoryView view(nullptr, true,
                      GroundMapOptions{file.toStdString(), false});
  view.resize(820, 560);
  view.show();
  auto frame = std::make_shared<RuntimeSnapshot>();
  frame->trajectory = {{1, {Matrix3::Identity(), {3, 4, 0}}, true, 0}};
  frame->global_pose.emplace();
  auto& g = *frame->global_pose;
  g.origin_geodetic.setZero();
  g.enu_from_body.rotation =
      Eigen::AngleAxisd(.8, Vector3::UnitZ()).toRotationMatrix();
  g.enu_from_body.translation = {29., 0., 1.};
  frame->map_meters_per_unit = 2.;
  frame->body_from_cam0.translation = {1., 2., .5};
  const auto relation = GeoFromVisual(*frame);
  const auto local = frame->trajectory.back().pose.Center();
  Check(
      (relation.Apply(local) - g.enu_from_body.Transform({1., 2., .5})).norm() <
          1.e-8,
      "Extrinsic lever arm was rescaled");
  Check(std::abs(
            (relation.Apply(local + Vector3::UnitX()) - relation.Apply(local))
                .norm() -
            2.) < 1.e-8,
        "Map scale is wrong");
  std::vector<RuntimeGlobalPoint> track;
  for (int i = -30; i < 30; ++i)
    track.push_back({i + 30, {double(i), 0., 1.}, i > 7, {}});
  frame->global_track =
      std::make_shared<const std::vector<RuntimeGlobalPoint>>(track);
  view.SetSnapshot(frame);
  view.Fit();
  auto* map = view.findChild<QCheckBox*>("groundLayerControl");
  auto* gnss = view.findChild<QCheckBox*>("gnssLayerControl");
  Check(map && gnss && map->isChecked() && gnss->isChecked(),
        "GNSS layers must start enabled");
  Check(gnss->text() == "GVINS", "The global track is fused GVINS, not a receiver fix");
  Check(!view.findChild<QCheckBox*>("visualLayerControl"),
        "A second local camera estimate must not be shown in the ENU scene");
  Wait([&] { return Count(view.grab().toImage(), QColor("#3b5264")) > 200; });
  const auto image = view.grab().toImage();
  Check(Count(image, QColor("#37efb2")) > 60 &&
            Count(image, QColor("#ffae54")) > 30,
        "Fused and coasting segments should be visible together");
  map->setChecked(false);
  const auto hidden = view.grab().toImage();
  Check(!Count(hidden, QColor("#3b5264")) &&
            Count(hidden, QColor("#37efb2")) > 60,
        "Ground visibility affected GNSS trajectory");
  gnss->setChecked(false);
  Check(!Count(view.grab().toImage(), QColor("#37efb2")),
        "Hidden GNSS track remained visible");
  TrajectoryView local_only(nullptr, true);
  Check(!local_only.findChild<QCheckBox*>("groundLayerControl"),
        "Pure VIO must not load a map");
}

void FusedHistory() {
  TrajectoryView view(nullptr, true, GroundMapOptions{{}, false});
  view.resize(820, 600);
  view.show();
  auto frame = std::make_shared<RuntimeSnapshot>();
  frame->final = true;
  frame->rig_calibrated = true;
  frame->body_from_cam0.translation = {1., .3, .4};
  frame->global_pose.emplace();
  frame->global_pose->enu_from_body.translation = {18., 0., 0.};
  std::vector<RuntimeGlobalPoint> track;
  for (int i = 0; i < 4; ++i) {
    track.push_back({i, {12. * i - 18., i == 1 ? -12. : i == 2 ? 5. : 0., 0.}, false, {}});
    frame->trajectory.push_back(
        {100+i, {Matrix3::Identity(), {18.-12.*i, i%2 ? -12. : 12., 0.}}, true, i});
  }
  frame->global_track = std::make_shared<const std::vector<RuntimeGlobalPoint>>(track);
  frame->before_refinement = frame->trajectory;
  frame->metrics.truth = {{-10., -5., 0.}, {10., -5., 0.}};
  auto metrics = std::make_shared<RuntimeMetrics>();
  metrics->truth = {{-18., 8., 0.}, {18., 8., 0.}};
  frame->global_metrics = metrics;
  frame->loop_edges.emplace_back(0, 3);
  frame->associations.keyframe_edges.push_back({1, 2, 20});
  frame->associations.current_edges.push_back({3, 1, 10});
  view.SetSnapshot(frame);
  view.Fit();
  QApplication::processEvents();
  const auto grab = [&] { return view.grab().toImage(); };
  const auto primary = grab();
  Check(Count(primary, QColor("#37efb2")) > 50 &&
            Count(primary, QColor("#ff9f43")) == 0,
        "Terminal visual refinement must not add a second path to GVINS");
  for (const char* name : {"beforeRefinementControl", "afterRefinementControl"}) {
    auto* box = view.findChild<QCheckBox*>(name);
    Check(!box || box->isHidden(), "Local map comparison exposed in GVINS");
  }
  view.SetTruthVisible(true);
  const auto reference = grab();
  Check(Count(reference, QColor("#b5c1d0")) > 20,
        "Missing aligned reference in global scene");
  auto* keys = view.findChild<QCheckBox*>("gvinsKeyframesControl");
  Check(keys && !keys->isChecked(), "Keyframes are an optional overlay");
  keys->setChecked(true);
  Check(Count(grab(), QColor("#f0c665")) > 5, "Missing fused keyframe markers");
  keys->setChecked(false);
  view.SetLoopEdgesVisible(true);
  view.SetAssociationsVisible(true);
  const auto links = grab();
  Check(Count(links, QColor("#f080d0")) > 40, "Missing loop edge in global scene");
  const std::vector<RuntimeGlobalPoint> sparse{track[1], track[3]};
  const auto segments = ResolveAssociationSegments(
      frame->trajectory, {{1, 3, 9}, {2, 3, 8}}, &sparse);
  Check(segments.size() == 1 && segments[0].from == track[1].position &&
            segments[0].to == track[3].position &&
            ResolveLoopSegments(frame->trajectory, {{0, 3}}, &sparse).empty(),
        "A missing global marker must not fall back to a local camera position");
  // Replacing the terminal map or its scale cannot move a global pose,
  // history edge, IMU lever arm or the ENU-aligned reference.
  auto revised = std::make_shared<RuntimeSnapshot>(*frame);
  revised->map_meters_per_unit = .12;
  revised->metrics.truth.clear();
  revised->before_refinement.clear();
  for (auto& pose : revised->trajectory) pose.pose.translation.y() *= -2.;
  view.SetSnapshot(revised);
  Check(grab() == links, "Visual map drift changed fused history or its reference");
}

void LandmarkHistory() {
  QTemporaryDir temporary;
  Check(temporary.isValid(), "Missing landmark test directory");
  RuntimeRecorder recorder(temporary.path().toStdString(), true);
  StereoFrame a, b;
  a.id = 4;
  a.timestamp = 1000000000;
  a.pose.translation = {-3., 0., 0.};
  b.id = 9;
  b.timestamp = 1500000000;
  b.pose.translation = {-7., 0., 0.};
  const CameraPose rig{
      Eigen::AngleAxisd(.6, Vector3::UnitY()).toRotationMatrix(),
      {.3, .15, 0.}};
  GlobalPose first, next;
  first.timestamp_ns = a.timestamp;
  first.enu_from_body = {
      Eigen::AngleAxisd(.2, Vector3::UnitZ()).toRotationMatrix(),
      {12., 37., 2.}};
  next.timestamp_ns = b.timestamp;
  next.enu_from_body.translation = {29., 24., 3.};
  recorder.RecordOdometry(a.timestamp, {}, a.id, first, rig, .8);
  FrameDiagnostics d;
  d.global_pose = first;
  const Vector3 p(4., 1., 10.);
  LandmarkDisplaySample old{11, p, LandmarkState::kConfirmed, a.timestamp,
                            a.pose.Transform(p)};
  const auto one = recorder.Frame({}, {a}, {}, {}, d, {old});
  const Vector3 expected =
      Compose(first.enu_from_body, rig).Transform(.8 * a.pose.Transform(p));
  Check(one->map[0].enu && one->map[0].enu->isApprox(expected),
        "Landmark did not use the host exposure, rig and scale");
  recorder.RecordOdometry(b.timestamp, {}, b.id, next, {}, 1.);
  d.global_pose = next;
  LandmarkDisplaySample recent{12, p, LandmarkState::kConfirmed, b.timestamp,
                               b.pose.Transform(p)};
  const auto two = recorder.Frame({}, {a, b}, {}, {}, d, {old, recent});
  Check(two->map[0].enu && two->map[0].enu->isApprox(expected) &&
            two->map[1].enu &&
            two->map[1].enu->isApprox(
                next.enu_from_body.Transform(b.pose.Transform(p))),
        "Latest GNSS correction moved earlier landmarks");
  old.host_position.z() -= .5;
  const auto refined = recorder.Frame({}, {a, b}, {}, {}, d, {old});
  Check(refined->map[0].enu && refined->map[0].enu->isApprox(
                                   Compose(first.enu_from_body, rig)
                                       .Transform(.8 * old.host_position)),
        "Landmark host incorrectly froze later depth refinement");
}

void ReceiverLayer() {
  QTemporaryDir temporary;
  Check(temporary.isValid(), "Missing GNSS test directory");
  const std::filesystem::path root(temporary.path().toStdString());
  std::ofstream(root / "sensor.yaml") <<
      "mode: fix\nbody_to_antenna_m: [1, 0, 0]\ntime_offset_s: -0.1\n";
  std::ofstream(root / "data.csv") <<
      "timestamp_ns,latitude_deg,longitude_deg,height_m,sigma_e_m,sigma_n_m,sigma_u_m,status\n"
      "1100000000,0,-0.00015,10,1,1,1,0\n"
      "1300000000,0,0,10,100,100,100,0\n"  // Reported, but too uncertain for fusion.
      "1500000000,0,0,10,1,1,1,-1\n"
      "1700000000,0,0.0001,10,1,1,1,0\n"
      "5400000000,0,0.00015,10,1,1,1,0\n";
  RuntimeRecorder recorder(root);
  std::ofstream(root / "receiver.csv") <<
      "timestamp_ns,satellite_count,position_accuracy_m,navigation_status,position_mode\n"
      "1100000000,7,0.08,4,5\n"
      "malformed\n"
      "1700000000,5,0.15,4,5\n"
      "5400000000,9,0.05,4,6\n";
  recorder.OpenReceiverLog(root / "receiver.csv");
  int received = 0;
  GnssReplay receiver(root, root / "out", GnssMode::kFix,
                      [&](const GnssEpoch& epoch, const GnssSettings& settings) {
                        ++received;
                        recorder.RecordGnssInput(epoch, settings);
                      });
  StereoFrame frame;
  FrameDiagnostics diagnostics;
  const auto snapshot = [&](int64_t timestamp) {
    frame.timestamp = timestamp;
    ++frame.id;
    return recorder.Frame({}, {frame}, {}, {}, diagnostics);
  };
  receiver.ObserveBeforeStart(1100000000);
  const auto early = snapshot(1100000000);
  Check(received == 1 && early->gnss_input && !early->gnss_track &&
            early->gnss_input->quality && early->gnss_input->quality->satellites == 7 &&
            early->gnss_input->quality->position_accuracy_m == .08 &&
            early->gnss_input->image_timestamp_ns == 1000000000 &&
            early->gnss_input->epoch.timestamp_ns == 1100000000,
        "Receiver signal should precede alignment, without future observations");
  receiver.Advance(1200000000, {});
  diagnostics.global_pose.emplace();
  diagnostics.global_pose->origin_geodetic = {0., 0., 10.};
  const auto first = snapshot(1200000000);
  Check(received == 2 && first->gnss_track && first->gnss_track->size() == 2 &&
            !first->gnss_input->quality &&
            first->gnss_input->epoch.fix->sigma_enu_m.x() == 100. &&
            first->gnss_track->front().position.x() < -16. &&
            first->gnss_track->back().position.norm() < 1.e-6,
        "Use original receiver positions before gating, without a body lever-arm correction");
  receiver.Advance(1400000000, {});
  const auto lost = snapshot(1400000000);
  Check(!lost->gnss_input->has_position && first->gnss_track == lost->gnss_track,
        "Invalid fixes must not turn into trajectory points");
  receiver.Advance(5300000000, {});
  const auto last = snapshot(5300000000);
  const auto& track = *last->gnss_track;
  Check(received == 5 && first->gnss_track->size() == 2 && track.size() == 4 &&
            last->gnss_input->quality && last->gnss_input->quality->satellites == 9 &&
            track[0].segment_start && !track[1].segment_start &&
            track[2].segment_start && track[3].segment_start,
        "Invalid fixes and long outages must break the line and preserve older snapshots");
  TrajectoryView view(nullptr, true, GroundMapOptions{{}, false});
  view.resize(820, 600);
  view.show();
  view.SetSnapshot(early);
  auto* input = view.findChild<QCheckBox*>("rawGnssLayerControl");
  Check(input && !input->isEnabled(), "Do not mix pre-alignment data with the local map");
  view.SetSnapshot(last);
  view.Fit();
  Check(input->isEnabled() && !input->isChecked(), "Receiver overlay must be opt-in");
  const auto hidden = view.grab().toImage();
  input->setChecked(true);
  Check(Count(view.grab().toImage(), QColor("#55baff")) > 15,
        "Missing GNSS input points after enabling receiver visibility");
  input->setChecked(false);
  Check(view.grab().toImage() == hidden, "Toggling GNSS input moved the scene");
  RuntimeRecorder raw(root);
  GnssEpoch epoch;
  epoch.timestamp_ns = 7400000000;
  epoch.satellites.resize(2);
  epoch.satellites.front().cn0_dbhz = 39.;
  raw.RecordGnssInput(epoch, {});
  frame.timestamp = epoch.timestamp_ns;
  const auto raw_snapshot = raw.Frame({}, {frame}, {}, {}, diagnostics);
  view.SetSnapshot(raw_snapshot);
  Check(raw_snapshot->gnss_input && raw_snapshot->gnss_input->epoch.satellites.size() == 2 &&
            raw_snapshot->gnss_input->epoch.satellites.front().cn0_dbhz == 39. &&
            !raw_snapshot->gnss_track && !input->isEnabled(),
        "Raw satellites supply signal metrics, never a fabricated receiver path");
}

class Reply : public QNetworkReply {
 public:
  Reply(const QNetworkRequest& request, QObject* owner, bool offline)
      : QNetworkReply(owner) {
    setUrl(request.url());
    setRequest(request);
    open(QIODevice::ReadOnly);
    QTimer::singleShot(1, this, [this, offline] {
      if (offline) {
        setError(QNetworkReply::HostNotFoundError, "offline");
      } else {
        QImage tile(256, 256, QImage::Format_RGB32);
        tile.fill(QColor("#2c87e4"));
        QBuffer data(&bytes_);
        data.open(QIODevice::WriteOnly);
        tile.save(&data, "PNG");
        setAttribute(QNetworkRequest::HttpStatusCodeAttribute, 200);
        emit readyRead();
      }
      setFinished(true);
      emit finished();
    });
  }
  void abort() override {}
  qint64 bytesAvailable() const override {
    return bytes_.size() + QNetworkReply::bytesAvailable();
  }
  qint64 readData(char* data, qint64 count) override {
    const int n = int(std::min<qint64>(count, bytes_.size()));
    if (!n) return -1;
    std::memcpy(data, bytes_.constData(), n);
    bytes_.remove(0, n);
    return n;
  }

 private:
  QByteArray bytes_;
};
class Network : public QNetworkAccessManager {
 public:
  bool offline = false;
  QList<QNetworkRequest> requests;
  QNetworkReply* createRequest(Operation, const QNetworkRequest& request,
                               QIODevice*) override {
    requests.push_back(request);
    return new Reply(request, this, offline);
  }
};

void OnlineMap() {
  QWidget view;
  view.resize(420, 260);
  view.show();
  const auto clip = view.rect();
  const Vector3 origin{49.01, 8.41, 127.};
  const QTransform screen(.9, -.1, -.3, -.7, 210, 130);
  const auto visible = VisibleMapTiles(clip, screen, origin);
  Check(!visible.empty() && visible.size() <= 32, "Unexpected tile count");
  Check(VisibleMapTiles(clip, QTransform(1, 0, 0, 0, 0, 0), origin).empty(),
        "Side view must not request a map");
  Check(!VisibleMapTiles(clip, screen, {1., 179.99999, 100.}).empty(),
        "Antimeridian wrap");
  for (bool offline : {false, true}) {
    Network network;
    network.offline = offline;
    MapTiles tiles(&view, &network);
    QImage target(clip.size(), QImage::Format_RGB32);
    target.fill(Qt::black);
    QPainter p(&target);
    auto render = [&] { return tiles.Draw(p, clip, screen, origin); };
    Wait([&] { return render() == (offline ? "部分底图不可用" : "OSM"); });
    Check(!network.requests.empty() &&
              network.requests.size() <= int(visible.size()),
          "Requests should be bounded to the viewport");
    for (const auto& request : network.requests)
      Check(request.url().scheme() == "https" &&
                request.url().host() == "tile.openstreetmap.org" &&
                request.rawHeader("User-Agent").contains("TigerCub"),
            "Unexpected tile provider or identification");
    if (!offline) {
      Check(int(visible.size()) == network.requests.size(),
            "Incomplete viewport");
      Check(target.pixelColor(210, 130) != Qt::black,
            "Map not drawn under vehicle");
      const auto count = network.requests.size();
      for (int i = 0; i < 8; ++i) render();
      Check(network.requests.size() == count, "Visible tiles fetched twice");
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  QApplication app(argc, argv);
  try {
    RigGeometry();
    RigControls();
    LocalMap();
    FusedHistory();
    LandmarkHistory();
    ReceiverLayer();
    OnlineMap();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
