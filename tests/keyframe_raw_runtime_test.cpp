#include <QApplication>
#include <QComboBox>
#include <QElapsedTimer>
#include <QLabel>
#include <QPushButton>
#include <QThread>
#include <algorithm>
#include <future>
#include <iostream>
#include <sstream>

#include "keyframe_raw_runtime_fixture.h"
#include "tiger_vslam/local_ba_neighborhood.h"
#include "tiger_vslam/map_export.h"
#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/runtime_window.h"
#include "tiger_vslam/stereo_input.h"
#include "tiger_vslam/stereo_model_context.h"

namespace {
using namespace keyframe;
void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
std::string Read(const std::filesystem::path& path) {
  std::ifstream input(path);
  Check(bool(input), "Expected output file");
  return std::string(std::istreambuf_iterator<char>(input), {});
}
void Wait(QApplication& app, RuntimeController& c,
          const std::function<bool()>& ready, int timeout = 30000) {
  QElapsedTimer clock;
  clock.start();
  while (!ready()) {
    Check(c.State().error.empty(), c.State().error.c_str());
    app.processEvents();
    QThread::msleep(5);
    Check(clock.elapsed() < timeout, "Timed out awaiting raw runtime state");
  }
  app.processEvents();
}
QPushButton* Button(RuntimeWindow& w, const char* name) {
  auto* button = w.findChild<QPushButton*>(name);
  Check(button != nullptr, "Expected shared runtime control");
  return button;
}
void Click(RuntimeWindow& w, const char* name) {
  w.Refresh();
  auto* button = Button(w, name);
  Check(button->isEnabled(), "Expected enabled runtime control");
  button->click();
}
void Capabilities(RuntimeWindow& w, bool save) {
  w.Refresh();
  Check(Button(w, "savePosesButton")->isEnabled() == save,
        "Raw pose/cloud save must follow paused/final boundaries");
  Check(!Button(w, "saveMapButton")->isEnabled() &&
            Button(w, "saveMapButton")->toolTip().contains("原始"),
        "Raw descriptor map save must be disabled with a reason");
  Check(!w.findChild<QPushButton*>("finalJointBaButton") &&
            !w.findChild<QPushButton*>("skipFinalJointBaButton"),
        "Final BA controls must be absent");
}
void Export(const RuntimeSnapshot& s, const MapBundle& map,
            const std::filesystem::path& output) {
  Check(map.geometry && map.geometry->kind() == StereoFactorKind::kModelPixel &&
            map.rectification.isIdentity() &&
            map.points.size() == static_cast<size_t>(s.landmarks) &&
            map.poses.size() == s.trajectory.size() &&
            !map.keyframe_ids.empty() && map.keyframes.empty() &&
            map.vocabulary_path.empty(),
        "Raw runtime map must retain complete geometry without descriptors");
  for (size_t i = 0; i < map.poses.size(); ++i) {
    Check(map.poses[i].timestamp == s.trajectory[i].timestamp &&
              map.poses[i].pose.rotation.isApprox(
                  s.trajectory[i].pose.rotation) &&
              map.poses[i].pose.translation.isApprox(
                  s.trajectory[i].pose.translation),
          "Raw runtime and map must share physical cam0 poses");
  }
  SavePosesAndCloud(map, output);
  const auto pcd = Read(output / "points.pcd");
  Check(pcd.find("POINTS " + std::to_string(map.points.size()) + "\n") !=
            std::string::npos,
        "Point export must use full map, not the display sample");
  const auto tum = Read(output / "poses.tum");
  Check(static_cast<size_t>(std::count(tum.begin(), tum.end(), '\n')) ==
            map.poses.size(),
        "Pose export must contain every captured frame");
  bool rejected = false;
  try {
    SaveDescriptorMap(map, {}, output / "unsupported");
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Check(rejected && !std::filesystem::exists(output / "unsupported"),
        "Raw descriptor API must reject before filesystem writes");
}
void Finished(QApplication& app, RuntimeController& c) {
  Wait(app, c, [&] { return c.State().finished; }, 7200000);
  Check(c.State().error.empty(), c.State().error.c_str());
  Check(c.Latest() && c.Latest()->final && c.CurrentMap(),
        "Raw completion must publish final snapshot and complete map");
}
void MonocularPreview(QApplication& app, const std::filesystem::path& dataset,
                      const std::filesystem::path& output) {
  // The synthetic left images have no parallax. They must still be visible
  // before a successful two-view initialization produces a tracked pose.
  StereoConfig config;
  config.image_mode = StereoImageMode::kRawModel;
  config.monocular = true;
  RuntimeController c(dataset, output, config);
  RuntimeWindow w(c);
  w.show();
  c.Run();
  auto* view = w.findChild<QWidget*>("featureView");
  auto* phase = w.findChild<QLabel*>("phaseLabel");
  Check(view && phase, "Missing monocular preview controls");
  Wait(app, c, [&] {
    w.Refresh();
    return phase->text().contains("单目初始化") || c.State().finished;
  });
  Check(phase->text().contains("单目初始化"), "No preview during monocular startup");
  const auto image = view->grab().toImage();
  int lit = 0;
  for (int y = image.height() * 4 / 10; y < image.height() * 6 / 10; ++y)
    for (int x = image.width() / 4; x < image.width() * 3 / 4; ++x)
      lit += qGray(image.pixel(x, y)) > 60;
  Check(lit > image.width() * image.height() / 20, "Camera preview is blank");
  Check(!c.Latest() && !c.CanCaptureCurrentMap(),
        "A preview cannot be a tracked pose or an exportable map");
}
void Run(QApplication& app, const std::filesystem::path& dataset,
         const std::filesystem::path& output, StereoConfig config,
         bool synthetic) {
  EurocReader reader(dataset, StereoImageMode::kRawModel);
  std::shared_ptr<const StereoSequence> sequence;
  if (synthetic) {
    const auto& physical = *reader.physicalModel();
    const auto& rig = physical.rig();
    const StereoRigCalibration calibration{
        rig.left().calibration(), rig.right().calibration(),
        physical.bodyFromLeft(), physical.bodyFromRight(), config.image_mode};
    sequence = std::make_shared<const StereoSequence>(
        OpenStereoFolders({dataset / "cam0/data", dataset / "cam1/data",
                           dataset / "cam0/data.csv"},
                          calibration));
  }
  RuntimeController c(dataset, output / "gui", config, sequence);
  RuntimeWindow w(c);
  w.show();
  app.processEvents();
  Check(c.imageMode() == StereoImageMode::kRawModel,
        "Runtime capability mode must follow validated config");
  Check(c.State().paused && !c.Latest(), "Raw GUI must start paused");
  Capabilities(w, false);
  Click(w, "stepButton");
  Wait(app, c, [&] { return c.CanCaptureCurrentMap(); });
  const auto first = c.Latest();
  Check(first->image_mode == StereoImageMode::kRawModel,
        "Raw runtime snapshot must retain original image mode");
  Check(first->frame == 0 && first->trajectory.size() == 1 &&
            first->trajectory[0].pose.rotation.isIdentity() &&
            first->trajectory[0].pose.translation.isZero(),
        "Raw first step must expose original physical camera pose");
  const auto original = reader.Read(0);
  Check(cv::norm(first->images.left, original.left) == 0 &&
            cv::norm(first->images.right, original.right) == 0,
        "Raw snapshot must preserve original sensor pixels");
  Check(std::any_of(first->features.begin(), first->features.end(),
                    [](const RuntimeFeature& f) {
                      return f.stereo && std::abs(f.pixel.y - f.right.y) > 1;
                    }),
        "Raw matches must retain independent right-image rows");
  const auto paused_map = c.RequestCurrentMap();
  Check(paused_map != nullptr, "Paused raw map capture failed");
  Export(*first, *paused_map, output / "paused_export");
  Capabilities(w, true);
  Check(w.findChild<QWidget*>("stereoView")->toolTip().contains("原始"),
        "Raw image panel must identify original sensor images");
  auto* speed = w.findChild<QComboBox*>("speedControl");
  Check(speed != nullptr, "Shared speed control required");
  speed->setCurrentIndex(0);
  Click(w, "runButton");
  Wait(app, c, [&] { return c.Latest()->frame >= 1; });
  Click(w, "pauseButton");
  Wait(app, c, [&] { return c.CanCaptureCurrentMap(); });
  const int paused = c.Latest()->frame;
  QThread::msleep(100);
  Check(c.Latest()->frame == paused, "Pause must stop at a frame boundary");
  Click(w, "stepButton");
  Wait(app, c, [&] {
    return c.Latest()->frame == paused + 1 && c.CanCaptureCurrentMap();
  });
  Check(c.State().paused, "Single-step must retain pause state");
  // A restart racing a pending capture must release its caller even when
  // the capture request is cancelled before the worker sees it.
  auto capture =
      std::async(std::launch::async, [&] { return c.RequestCurrentMap(); });
  Click(w, "restartButton");
  Check(capture.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
        "Restart must release a pending map capture");
  capture.get();
  Check(c.State().generation == 1 && c.State().paused && !c.Latest() &&
            !c.CurrentMap(),
        "Restart must clear raw snapshots and pause fresh state");
  Capabilities(w, false);
  Click(w, "stepButton");
  Wait(app, c, [&] { return c.CanCaptureCurrentMap(); });
  Check(c.Latest()->frame == 0 && c.Latest()->generation == 1 &&
            c.Latest()->tracked == 0,
        "Restart must reset raw frame sequence and feature history");
  speed->setCurrentIndex(4);
  Click(w, "runButton");
  if (synthetic) {
    // Deliberately do not process Qt events or paint. The estimator and
    // recorder must both be able to progress while the GUI thread is busy.
    for (int i = 0; i < 2000 && !c.State().finished; ++i) {
      const auto snapshot = c.Latest();
      if (snapshot && snapshot->frame > 0) break;
      QThread::msleep(5);
    }
    const auto advanced = c.Latest();
    Check(advanced && advanced->frame > 0,
          "Tracking waited for the GUI event loop");
  }
  Finished(app, c);
  const auto final = c.Latest();
  Check(final->frame + 1 == final->total &&
            final->trajectory.size() == static_cast<size_t>(final->total) &&
            paused_map->poses.size() == 1 &&
            cv::norm(first->images.left, original.left) == 0,
        "Completion must preserve every frame and prior immutable snapshots");
  Export(*final, *c.CurrentMap(), output / "final_export");
  Capabilities(w, true);
  if (synthetic) {
    std::istringstream waits(Read(output / "gui/frontend_waits.csv"));
    std::string row;
    std::getline(waits, row);
    int interior_frames = 0;
    while (std::getline(waits, row)) {
      const int frame = std::stoi(row);
      if (frame == 0 || frame + 1 == final->total) continue;
      ++interior_frames;
      Check(std::stod(row.substr(row.find_last_of(',') + 1)) == 0,
            "Live display must not request synchronous full-map history");
    }
    Check(interior_frames == final->total - 2,
          "Wait profiling must cover all interior frames");
    const auto* accuracy = w.findChild<QLabel*>("translationRmseLabel");
    Check(!final->metrics.ate_valid && final->metrics.covered == 0 &&
              accuracy && accuracy->text().contains("N/A"),
          "Missing truth must remain N/A");
  }
  const auto manifest = Read(output / "gui/run.json");
  for (const auto* field :
       {"\"completed\":true", "\"image_processing\":\"raw\"",
        "\"pose_frame\":\"physical_cam0\""})
    Check(manifest.find(field) != std::string::npos,
          "Raw runtime completion metadata missing");
  Check(
      w.grab().save(QString::fromStdString((output / "runtime.png").string())),
      "Save raw runtime screenshot");
  if (synthetic) {
    // With asynchronous BA disabled the runtime must make no estimator changes.
    ProcessEuroc(dataset, output / "headless", config);
    Check(Read(output / "gui/trajectory.csv") ==
              Read(output / "headless/trajectory.csv"),
          "Raw GUI and headless must produce identical BA-off trajectories");
  }
}
void LocalBaCompletion(
    QApplication& app, const std::filesystem::path& dataset,
    const std::filesystem::path& output, bool defer = false,
    LocalBaNeighborhood mode = LocalBaNeighborhood::kLegacy) {
  StereoConfig config;
  config.defer_local_ba = defer;
  config.profile_frontend = defer;
  config.local_ba_budget.neighborhood = mode;
  if (mode != LocalBaNeighborhood::kLegacy) config.ba_window = 2;
  config.image_mode = StereoImageMode::kRawModel;
  config.max_frames = 6;
  config.features = 800;
  config.keyframe_gap = 2;
  config.ba_iterations = 2;
  RuntimeController c(dataset, output, config);
  RuntimeWindow w(c);
  c.SetSpeed(0);
  // Step through all inputs before letting the backend drain.
  for (int i = 0; i < config.max_frames; ++i) {
    c.Step();
    Wait(app, c, [&] {
      return c.Latest() && c.Latest()->frame == i &&
             (i == config.max_frames - 1 || c.CanCaptureCurrentMap());
    });
  }
  c.Run();
  Finished(app, c);
  Capabilities(w, true);
  const auto manifest = Read(output / "run.json");
  Check(manifest.find("\"local_ba\":true") != std::string::npos &&
            manifest.find("\"completed\":true") != std::string::npos &&
            Read(output / "progress.csv") == Read(output / "trajectory.csv"),
        "Raw final export must preserve the drained local BA trajectory");
  cv::FileStorage json((output / "run.json").string(), cv::FileStorage::READ);
  Check(std::string(json["local_ba_neighborhood"]["mode"]) ==
            LocalBaNeighborhoodName(mode),
        "raw GUI lost configured neighborhood mode");
  if (mode != LocalBaNeighborhood::kLegacy)
    Check(
        int(json["local_ba_neighborhood"]
                ["submitted_historical_observations"]) > 0 &&
            int(json["local_ba_neighborhood"]["maximum_historical_frames"]) > 0,
        "raw GUI must submit actual shared historical constraints");
  if (defer) {
    cv::FileStorage json((output / "run.json").string(), cv::FileStorage::READ);
    Check(int(json["local_ba_schedule"]["enabled"]) == 1 &&
              int(json["local_ba_schedule"]["requested"]) > 0 &&
              int(json["local_ba_schedule"]["pending"]) == 0 &&
              std::filesystem::exists(output / "local_ba_schedule.csv"),
          "Raw GUI must preserve deferred BA configuration and drain");
  }
}
}  // namespace
int main(int argc, char** argv) {
  QApplication app(argc, argv);
  try {
    Check(
        argc == 2 || argc >= 4,
        "Usage: test output | test dataset output max_frames "
        "[--defer-local-ba] [--ba-neighborhood legacy|temporal|covisibility]");
    const bool synthetic = argc == 2;
    const std::filesystem::path output = argv[synthetic ? 1 : 2];
    const std::filesystem::path dataset =
        synthetic ? output / "input" : std::filesystem::path(argv[1]);
    if (synthetic) RawRuntimeFixture(dataset);
    if (synthetic) MonocularPreview(app, dataset, output / "mono_preview");
    StereoConfig config;
    config.image_mode = StereoImageMode::kRawModel;
    if (synthetic) {
      config.features = 800;
      config.bundle_adjustment = false;
      config.profile_frontend = true;
    } else {
      for (int i = 4; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--defer-local-ba")
          config.defer_local_ba = true;
        else if (option == "--ba-neighborhood") {
          Check(i + 1 < argc, "Missing --ba-neighborhood value");
          config.local_ba_budget.neighborhood =
              ParseLocalBaNeighborhood(argv[++i]);
        } else
          throw std::invalid_argument("Unknown raw runtime option: " + option);
      }
      config.max_frames = std::stoi(argv[3]);
      config.anchor_tracking = true;
      config.stereo_temporal_cycle = true;
      config.profile_frontend = true;
      config.record_online_odometry = true;
      config.cv_threads = 1;
    }
    Run(app, dataset, output, config, synthetic);
    if (synthetic) {
      LocalBaCompletion(app, dataset, output / "ordinary_ba");
      LocalBaCompletion(app, dataset, output / "deferred_ba", true);
      LocalBaCompletion(app, dataset, output / "temporal_ba", false,
                        LocalBaNeighborhood::kTemporal);
      LocalBaCompletion(app, dataset, output / "covisibility_ba", true,
                        LocalBaNeighborhood::kCovisibility);
    }
    std::cout << "Raw runtime controls, pixels, complete map exports and "
                 "completion passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
