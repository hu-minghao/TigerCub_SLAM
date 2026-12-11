#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QElapsedTimer>
#include <QKeyEvent>
#include <QLabel>
#include <QPushButton>
#include <QScrollArea>
#include <QSplitter>
#include <QThread>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "tiger_vslam/map_export.h"
#include "tiger_vslam/runtime_window.h"

namespace {
using namespace keyframe;
void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void Wait(QApplication& app, const std::function<bool()>& ready,
          int timeout = 20000) {
  QElapsedTimer clock;
  clock.start();
  while (!ready()) {
    app.processEvents();
    QThread::msleep(5);
    if (clock.elapsed() > timeout)
      throw std::runtime_error("Timed out awaiting runtime state");
  }
  app.processEvents();
}
void Settle(QApplication& app, int milliseconds) {
  QElapsedTimer clock;
  clock.start();
  Wait(app, [&] { return clock.elapsed() > milliseconds; });
}
void Click(RuntimeWindow& w, const char* name) {
  auto* b = w.findChild<QPushButton*>(name);
  Check(b && b->isEnabled(), "Expected enabled runtime control");
  b->click();
}
void PressSpace(QWidget* target, bool repeat = false) {
  QKeyEvent press(QEvent::KeyPress, Qt::Key_Space, Qt::NoModifier, " ", repeat);
  QKeyEvent release(QEvent::KeyRelease, Qt::Key_Space, Qt::NoModifier, " ",
                    repeat);
  QApplication::sendEvent(target, &press);
  QApplication::sendEvent(target, &release);
}
void Compare(const std::filesystem::path& a, const std::filesystem::path& b) {
  std::ifstream left(a), right(b);
  Check(bool(left) && bool(right), "Both trajectory outputs must exist");
  std::string la, lb;
  int rows = 0;
  while (std::getline(left, la)) {
    Check(bool(std::getline(right, lb)), "GUI cannot skip frames");
    if (rows++ == 0) {
      Check(la == lb, "CSV header differs");
      continue;
    }
    std::istringstream sa(la), sb(lb);
    std::string x, y;
    int column = 0;
    while (std::getline(sa, x, ',')) {
      Check(bool(std::getline(sb, y, ',')), "CSV columns differ");
      // The background local BA applies refinements at timing-dependent frame
      // boundaries, so the GUI/headless pair can drift slightly; poses must
      // stay within the asynchronous BA tolerance and frame rows must match.
      if (column == 0)
        Check(x == y, "GUI changed timestamps");
      else if (column <= 7)
        Check(std::abs(std::stod(x) - std::stod(y)) < .05,
              "GUI changed an estimated pose");
      ++column;
    }
  }
  Check(!std::getline(right, lb), "GUI cannot add frames");
}
std::string Read(const std::filesystem::path& path) {
  std::ifstream input(path);
  Check(bool(input), "Expected diagnostic output file");
  return std::string(std::istreambuf_iterator<char>(input), {});
}
}  // namespace
int main(int argc, char** argv) {
  QApplication app(argc, argv);
  app.setFont(QFont("Noto Sans CJK SC", 10));
  try {
    Check(argc >= 4, "Usage: test dataset output max_frames");
    const std::filesystem::path dataset = argv[1], output = argv[2];
    StereoConfig config;
    config.max_frames = std::stoi(argv[3]);
    std::filesystem::create_directories(output);
    RuntimeController c(dataset, output / "gui", config);
    RuntimeWindow w(c);
    w.resize(1366, 720);
    w.show();
    app.processEvents();
    const auto* center = w.findChild<QSplitter*>("centerSplitter");
    const auto* loop_view = w.findChild<QWidget*>("loopView");
    const auto* loop_match = w.findChild<QWidget*>("loopMatchView");
    Check(center && loop_view && loop_match &&
              loop_match->mapTo(&w, QPoint()).y() ==
                  loop_view->mapTo(&w, QPoint()).y() &&
              loop_match->mapTo(&w, QPoint()).x() <
                  loop_view->mapTo(&w, QPoint()).x(),
          "Loop images and event diagnostics share a horizontal row");
    Check(center->sizes().at(0) >= 2 * center->sizes().at(1),
          "The trajectory occupies at least two thirds of the center column");
    if (w.size() != QSize(1366, 720))
      throw std::runtime_error("The dashboard must fit 1366x720, got " +
                               std::to_string(w.width()) + "x" +
                               std::to_string(w.height()));
    Check(!w.findChild<QScrollArea*>(),
          "The dashboard has no scrolling sidebar");
    const auto* status = w.findChild<QLabel*>("statusLabel");
    Check(status && status->isVisible() &&
              status->mapTo(&w, QPoint()).y() >
                  center->mapTo(&w, QPoint()).y() + center->height(),
          "The run state is below the mapping dashboard");
    Check(!c.Latest() && c.State().paused, "GUI starts paused");
    auto* scene = w.findChild<QWidget*>("trajectoryView");
    Check(scene, "The dashboard includes a trajectory view");
    int previous_bottom = 0;
    for (const auto* name :
         {"followCameraControl", "mapLayerControl", "referenceLayerControl",
          "loopEdgesControl", "associationsControl", "beforeRefinementControl",
          "afterRefinementControl"}) {
      const auto* layer = w.findChild<QCheckBox*>(name);
      Check(layer && layer->isVisible() && scene->isAncestorOf(layer),
            "The 3D options are visible inside the trajectory view");
      const auto position = layer->mapTo(scene, QPoint());
      Check(position.x() < 30 && position.y() >= previous_bottom,
            "Trajectory options form a vertical column on the left");
      previous_bottom = position.y() + layer->height();
    }
    auto* before_control = w.findChild<QCheckBox*>("beforeRefinementControl");
    auto* after_control = w.findChild<QCheckBox*>("afterRefinementControl");
    auto* loop_edges_control = w.findChild<QCheckBox*>("loopEdgesControl");
    auto* final_ba = w.findChild<QPushButton*>("finalJointBaButton");
    auto* final_ba_skip = w.findChild<QPushButton*>("skipFinalJointBaButton");
    auto* save_poses = w.findChild<QPushButton*>("savePosesButton");
    auto* save_map = w.findChild<QPushButton*>("saveMapButton");
    Check(before_control && after_control && !before_control->isEnabled() &&
              !after_control->isEnabled(),
          "Comparison layers are unavailable before final optimization");
    Check(
        !final_ba && !final_ba_skip && save_poses && save_map &&
            !save_poses->isEnabled() && !save_map->isEnabled(),
        "Final BA controls must be absent and map saves unavailable initially");
    Check(loop_edges_control && !loop_edges_control->isChecked() &&
              loop_view->isVisible(),
          "Accepted loop edges start optional and concise loop metrics are "
          "shown");
    Click(w, "stepButton");
    Wait(app,
         [&] { return c.Latest() != nullptr || !c.State().error.empty(); });
    Check(c.State().error.empty(), "First step failed");
    Check(c.Latest()->frame == 0,
          "Single step consumes exactly one input frame");
    const auto& initial_points = c.Latest()->map;
    Check(!initial_points.empty() &&
              std::any_of(initial_points.begin(), initial_points.end(),
                          [](const RuntimeLandmark& point) {
                            return point.state == LandmarkState::kCandidate &&
                                   point.role ==
                                       LandmarkObservationRole::kCurrentStereo;
                          }),
          "Map owner supplies lifecycle state for current stereo points");
    Wait(app, [&] { return c.CanCaptureCurrentMap(); });
    auto current_map = c.RequestCurrentMap();
    Check(current_map && !current_map->keyframes.empty(),
          "Paused frame boundary must expose the current map snapshot");
    w.Refresh();
    Check(save_poses->isEnabled() && save_map->isEnabled(),
          "Map saves must be available while paused");
    Settle(app, 1200);
    Check(c.Latest()->tracked == 0,
          "The initial stereo detections cannot be reported as continuous "
          "tracks");
    auto* resources = w.findChild<QLabel*>("resourcesLabel");
    Check(resources && !resources->text().contains("N/A"),
          "Resources must update while the algorithm is paused before any new "
          "snapshot");
    Check(w.findChild<QLabel*>("motionLabel")->text().contains("N/A"),
          "Insufficient image history must not produce fake one-second motion");
    Check(c.Latest()->frame == 0, "Paused processing advanced unexpectedly");
    auto* speed = w.findChild<QComboBox*>("speedControl");
    Check(speed, "Speed control exists");
    speed->setCurrentIndex(4);
    Click(w, "runButton");
    Wait(app, [&] { return c.Latest()->frame >= 5; });
    loop_edges_control->setFocus();
    PressSpace(loop_edges_control);
    Check(c.State().paused && !loop_edges_control->isChecked(),
          "Space pauses playback even when a layer checkbox has focus");
    PressSpace(loop_edges_control, true);
    Check(c.State().paused && !loop_edges_control->isChecked(),
          "Holding Space does not repeatedly toggle playback");
    Settle(app, 500);
    const int paused = c.Latest()->frame;
    Settle(app, 200);
    Check(c.Latest()->frame == paused,
          "Pause must settle at the current frame boundary");
    w.Refresh();
    Click(w, "stepButton");
    Wait(app, [&] { return c.Latest()->frame == paused + 1; });
    Settle(app, 200);
    Check(c.Latest()->frame == paused + 1, "Step must not run a second frame");
    w.Refresh();
    PressSpace(loop_edges_control);
    Check(!c.State().paused, "A second Space press resumes playback");
    Settle(app, 30);
    Click(w, "restartButton");
    Settle(app, 300);
    Check(c.State().generation == 1 && c.State().paused && !c.Latest() &&
              !c.CanCaptureCurrentMap() && !c.CurrentMap(),
          "Restart must clear snapshots and pause fresh state");
    w.Refresh();
    Click(w, "stepButton");
    Wait(app, [&] { return c.Latest() != nullptr; });
    Check(c.Latest()->frame == 0 && c.Latest()->generation == 1,
          "Restart starts from original first frame");
    Check(c.Latest()->accepted_loops == 0 && c.Latest()->loop_edges.empty(),
          "Restart must clear accepted loop telemetry for the new generation");
    for (const auto& f : c.Latest()->features)
      Check(f.age_seconds == 0, "Restart must clear feature ages");
    w.Refresh();
    Click(w, "runButton");
    Wait(app, [&] { return c.State().finished; }, 1800000);
    Check(c.State().error.empty(), c.State().error.c_str());
    Check(c.Latest()->final,
          "Final optimization must refresh history and metrics");
    Check(c.Latest()->frame + 1 == c.Latest()->total,
          "Display trajectory includes all input frames");
    Check(c.Latest()->motion.pose_valid && c.Latest()->motion.interval_valid,
          "Final optimized history must supply physical camera pose and "
          "one-second motion");
    const auto tracked =
        std::count_if(c.Latest()->features.begin(), c.Latest()->features.end(),
                      [](const RuntimeFeature& f) {
                        return f.state == FeatureState::kTracked;
                      });
    Check(tracked == c.Latest()->tracked && tracked > 0,
          "Track count excludes new, rejected and lost features");
    const auto final = c.Latest();
    Check(final->online_pose && final->online_pose->frame == final->frame &&
              final->online_pose->timestamp_ns == final->timestamp,
          "Final snapshot must preserve the last online pose identity");
    Check(final->before_refinement.size() == final->trajectory.size(),
          "Both trajectories cover every original timestamp");
    for (size_t i = 0; i < final->trajectory.size(); ++i)
      Check(final->before_refinement[i].timestamp ==
                final->trajectory[i].timestamp,
            "Completion must preserve the frame timestamps");
    Compare(output / "gui/progress.csv", output / "gui/trajectory.csv");
    Check(std::abs(final->metrics.translation_rmse.back().value -
                   final->metrics.translation_cm) < 1e-12 &&
              std::abs(final->metrics.rotation_rmse.back().value -
                       final->metrics.rotation_deg) < 1e-12,
          "Final curves are rebuilt from optimized poses and retain the final "
          "RMSE endpoints");
    w.Refresh();
    auto* translation_label = w.findChild<QLabel*>("translationRmseLabel");
    const auto* residual = w.findChild<QLabel*>("poseResidualsLabel");
    const auto* waits = w.findChild<QLabel*>("backendWaitLabel");
    Check(residual && residual->isVisible() &&
              final->tracking_quality.normalized_rmse &&
              residual->text().startsWith(
                  QString::number(*final->tracking_quality.normalized_rmse, 'f',
                                  3) +
                  " / ") &&
              waits && waits->isVisible() && waits->text().endsWith("ms"),
          "The dashboard shows measured pose residuals and backend waits");
    const auto* comparison_label = w.findChild<QLabel*>("finalLoopComparison");
    Check(
        comparison_label && comparison_label->isVisible() &&
            final->final_loop_comparison.status != FinalLoopStatus::kPending &&
            !comparison_label->text().contains("待收尾补检"),
        "The comparison panel publishes the outcome of the final loop scan");
    Check(translation_label->mapTo(&w, QPoint()).y() >
              w.findChild<QWidget*>("translationRpePlot")
                  ->mapTo(&w, QPoint())
                  .y(),
          "RMSE numeric value appears below its plot");
    Check(before_control->isEnabled() && after_control->isEnabled(),
          "Final comparison controls become available");
    w.Refresh();
    Check(c.CurrentMap() && save_poses->isEnabled() && save_map->isEnabled(),
          "Completed runs must expose map save controls");
    const auto both = scene->grab().toImage();
    before_control->click();
    const auto only_after = scene->grab().toImage();
    Check(both != only_after,
          "The before checkbox must change the rendered trajectory layer");
    after_control->click();
    Check(only_after != scene->grab().toImage(),
          "The after checkbox must change the rendered trajectory layer");
    before_control->click();
    after_control->click();
    Check(!w.findChild<QLabel*>("poseLabel")->text().contains("—") &&
              !w.findChild<QLabel*>("motionLabel")->text().contains("N/A"),
          "Valid current pose and motion must be visible");
    Settle(app, 60);
    Check(w.grab().save(
              QString::fromStdString((output / "runtime.png").string())),
          "Save inspectable UI screenshot");
    const auto* feature = w.findChild<QWidget*>("featureView");
    const auto* stereo = w.findChild<QWidget*>("stereoView");
    Check(w.findChild<QPushButton*>("runButton")->height() >= 34 &&
              w.findChild<QPushButton*>("saveMapButton")->height() >= 34,
          "Playback and export controls have larger click targets");
    Check(feature->mapTo(&w, QPoint()).y() < stereo->mapTo(&w, QPoint()).y(),
          "Stereo matches appear below temporal tracking");
    Check(translation_label->mapTo(&w, QPoint()).x() >
              w.findChild<QWidget*>("trajectoryView")->mapTo(&w, QPoint()).x(),
          "Metrics appear on the far right");
    Check(w.findChild<QPushButton*>("runButton")->mapTo(&w, QPoint()).y() >
              stereo->mapTo(&w, QPoint()).y(),
          "Run controls appear at the bottom");
    ProcessEuroc(dataset, output / "headless", config);
    Compare(output / "gui/trajectory.csv", output / "headless/trajectory.csv");
    StereoConfig diagnostic_config;
    diagnostic_config.max_frames = 4;
    diagnostic_config.bundle_adjustment = false;
    diagnostic_config.profile_frontend = true;
    diagnostic_config.record_online_odometry = true;
    const auto diagnostic_output = output / "diagnostic_frontend";
    ProcessEuroc(dataset, diagnostic_output, diagnostic_config);
    Compare(diagnostic_output / "progress.csv",
            diagnostic_output / "online_odometry.csv");
    Check(Read(diagnostic_output / "online_odometry_state.csv").find("3,") !=
              std::string::npos,
          "Online state must include the last processed frame");
    const std::string stages = Read(diagnostic_output / "frontend_stages.csv");
    Check(stages.find("local_ba_build_ms") != std::string::npos &&
              std::count(stages.begin(), stages.end(), '\n') == 5,
          "Frontend stage telemetry must include four ordered frame rows");
    Click(w, "restartButton");
    w.Refresh();
    Check(!c.Latest() && !before_control->isEnabled() &&
              !after_control->isEnabled() &&
              translation_label->text().contains("N/A"),
          "Restart clears comparison history and RMSE display");
    Click(w, "runButton");
    Wait(app, [&] { return c.State().finished; }, 1800000);
    Check(c.State().error.empty() && c.Latest()->final && c.CurrentMap(),
          "Restarted run must complete and publish its map");
    std::cout << "Runtime control transitions, layout, final refresh and "
                 "GUI/headless pose equivalence passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
