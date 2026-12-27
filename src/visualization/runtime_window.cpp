#include "tiger_vslam/runtime_window.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFrame>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QIcon>
#include <QLabel>
#include <QPixmap>
#include <QProgressBar>
#include <QPushButton>
#include <QScreen>
#include <QShortcut>
#include <QSplitter>
#include <QTimer>
#include <QVBoxLayout>
#include <QVariant>
#include <algorithm>

#include "tiger_vslam/runtime_views.h"
namespace keyframe {
namespace {
QLabel* Label(const QString& name) {
  auto* label = new QLabel;
  label->setObjectName(name);
  label->setTextInteractionFlags(Qt::TextSelectableByMouse);
  return label;
}
QGridLayout* TelemetryCard(QHBoxLayout* parent, const QString& title) {
  auto* card = new QWidget;
  card->setProperty("panel", true);
  auto* grid = new QGridLayout(card);
  grid->setContentsMargins(6, 5, 6, 5);
  grid->setHorizontalSpacing(4);
  grid->setVerticalSpacing(2);
  grid->setColumnStretch(1, 1);
  grid->setRowStretch(6, 1);
  auto* heading = new QLabel(title);
  heading->setProperty("sectionTitle", true);
  grid->addWidget(heading, 0, 0, 1, 2);
  parent->addWidget(card, 1);
  return grid;
}
QLabel* TelemetryValue(QGridLayout* grid, int row, const QString& key,
                       const QString& name) {
  auto* caption = new QLabel(key);
  caption->setProperty("telemetryKey", true);
  grid->addWidget(caption, row, 0);
  auto* value = Label(name);
  value->setProperty("telemetryValue", true);
  grid->addWidget(value, row, 1);
  return value;
}
void AddControlDivider(QHBoxLayout* controls) {
  auto* divider = new QFrame;
  divider->setFrameShape(QFrame::VLine);
  divider->setFixedSize(1, 18);
  divider->setStyleSheet("background:#1e3148;");
  controls->addWidget(divider);
}
}  // namespace
RuntimeWindow::RuntimeWindow(RuntimeController& controller, const std::string& gnss_map)
    : controller_(controller) {
  setWindowTitle("TigerCub SLAM");
  setWindowIcon(QIcon(":/tiger_vslam/logo.png"));
  setObjectName("runtimeWindow");
  resize(1600, 950);
  setStyleSheet(
      "QWidget {font-family:'Noto Sans CJK SC';font-size:12px;color:#eef6ff;}"
      "QWidget#runtimeWindow {background:#0b121e;}"
      "QLabel#brandTitle {font-size:17px;font-weight:bold;color:#eef6ff;}"
      "QLabel#brandSubtitle {font-size:11px;color:#2ee6df;}"
      "QWidget[panel='true'] {background:#111c2d;border:1px solid #1e3148;"
      "border-radius:6px;}"
      "QLabel[sectionTitle='true'] {font-weight:bold;color:#eef6ff;}"
      "QLabel[telemetryKey='true'] {font-size:11px;color:#8fa6c0;}"
      "QLabel[telemetryValue='true'] {font-family:'DejaVu Sans Mono';"
      "font-size:10px;color:#eef6ff;}"
      "QLabel[badge='true'] {border-radius:5px;padding:2px 5px;"
      "font-size:11px;font-weight:bold;background:#1e3148;color:#8fa6c0;}"
      "QLabel[badge='true'][tone='good'] {background:#133733;color:#2ee6df;}"
      "QLabel[badge='true'][tone='warning'] {background:#36291d;color:#ff9f43;}"
      "QLabel[badge='true'][tone='error'] {background:#3b242d;color:#ff6b6b;}"
      "QLabel#phaseLabel {font-size:11px;font-weight:bold;color:#eef6ff;}"
      "QPushButton,QComboBox,QDoubleSpinBox {background:#111c2d;"
      "border:1px solid #1e3148;border-radius:5px;padding:4px 9px;"
      "font-size:13px;min-height:26px;}"
      "QPushButton {min-width:40px;}"
      "QPushButton:hover {background:#1e3148;} "
      "QPushButton:pressed {background:#233c55;}"
      "QPushButton:disabled,QCheckBox:disabled {color:#68819b;}"
      "QPushButton#runButton:enabled {background:#15605c;color:#eef6ff;"
      "font-weight:bold;}"
      "QComboBox QAbstractItemView {background:#111c2d;color:#eef6ff;"
      "selection-background-color:#1e3148;}"
      "QCheckBox {spacing:4px;font-size:13px;padding:4px 2px;}"
      "QCheckBox::indicator {width:14px;height:14px;border:1px solid #526984;"
      "border-radius:2px;background:#111c2d;}"
      "QCheckBox::indicator:checked {border-color:#2ee6df;background:#2ee6df;}"
      "QCheckBox::indicator:disabled {border-color:#30465b;background:#263b55;}"
      "QCheckBox::indicator:checked:disabled {background:#345b62;}"
      "QProgressBar {border:0;background:#1e3148;border-radius:3px;}"
      "QProgressBar::chunk {background:#2ee6df;border-radius:3px;}"
      "QSplitter::handle {background:#1e3148;}");
  auto* root = new QVBoxLayout(this);
  root->setContentsMargins(8, 6, 8, 6);
  root->setSpacing(5);
  auto* brand_row = new QHBoxLayout;
  brand_row->setContentsMargins(2, 0, 2, 0);
  brand_row->setSpacing(8);
  auto* logo = new QLabel;
  logo->setObjectName("brandLogo");
  logo->setPixmap(
      QPixmap(":/tiger_vslam/logo.png")
          .scaled(28, 28, Qt::KeepAspectRatio, Qt::SmoothTransformation));
  logo->setFixedSize(28, 28);
  brand_row->addWidget(logo);
  auto* brand = new QLabel("TigerCub SLAM");
  brand->setObjectName("brandTitle");
  brand_row->addWidget(brand);
  auto* brand_subtitle = new QLabel(
      controller_.monocular()
          ? (controller_.vislam() ? "单目视觉惯性里程计" : "单目视觉 SLAM 调试台")
          : (controller_.vislam() ? "双目视觉惯性 SLAM" : "双目视觉 SLAM 调试台"));
  if (controller_.gnss())
    brand_subtitle->setText(controller_.monocular() ? "单目 GVINS" : "双目 GVINS");
  brand_subtitle->setObjectName("brandSubtitle");
  brand_row->addWidget(brand_subtitle);
  status_ = Label("statusLabel");
  status_->setProperty("badge", true);
  status_->setText("暂停");
  status_->setToolTip("暂停在当前帧或优化迭代边界生效。");
  brand_row->addWidget(status_);
  progress_ = new QProgressBar;
  progress_->setTextVisible(false);
  progress_->setFixedHeight(6);
  progress_->setRange(0, 1);
  progress_->setValue(0);
  progress_->setObjectName("runProgress");
  brand_row->addWidget(progress_, 1);
  auto* split = new QSplitter(Qt::Horizontal);
  split->setChildrenCollapsible(false);
  split->setHandleWidth(4);
  split->setObjectName("mainSplitter");
  auto* images = new QSplitter(Qt::Vertical);
  images->setChildrenCollapsible(false);
  images->setHandleWidth(4);
  features_ = new FeatureView(false);
  features_->SetPaintObserver([this](const RuntimeSnapshot& s, double ms) {
    RecordPaint(s, ms);
  });
  stereo_ = new FeatureView(true);
  images->addWidget(features_);
  if (controller_.monocular())
    stereo_->hide();
  else
    images->addWidget(stereo_);
  images->setSizes({430, 330});
  std::optional<GroundMapOptions> ground;
  if (controller_.gnss()) {
    ground.emplace();
    ground->online = gnss_map == "auto" || gnss_map == "osm";
    if (gnss_map == "auto" || gnss_map == "offline")
      ground->local_file = controller_.GnssDirectory() / "map.geojson";
    else if (gnss_map != "osm")
      ground->local_file = gnss_map;
  }
  trajectory_ = new TrajectoryView(nullptr, controller_.vislam(), ground);
  if (controller_.gnss() && !controller_.loopsEnabled())
    trajectory_->findChild<QCheckBox*>("loopEdgesControl")->hide();
  auto* center = new QSplitter(Qt::Vertical);
  center->setChildrenCollapsible(false);
  center->setHandleWidth(4);
  center->setObjectName("centerSplitter");
  center->addWidget(trajectory_);
  auto* loop_panel = new QWidget;
  loop_panel->setObjectName("loopPanel");
  auto* loop_layout = new QHBoxLayout(loop_panel);
  loop_layout->setContentsMargins(0, 0, 0, 0);
  loop_layout->setSpacing(4);
  loop_match_view_ = new LoopMatchView;
  loop_view_ = new LoopView;
  loop_layout->addWidget(loop_match_view_, 1);
  loop_layout->addWidget(loop_view_, 1);
  center->addWidget(loop_panel);
  if (!controller_.loopsEnabled()) loop_panel->hide();
  center->setSizes({720, 280});
  split->addWidget(images);
  split->addWidget(center);

  auto* metric_widget = new QWidget;
  metric_widget->setObjectName("metricPanel");
  auto* metrics = new QVBoxLayout(metric_widget);
  metrics->setContentsMargins(0, 0, 0, 0);
  metrics->setSpacing(5);
  auto* metric_header = new QHBoxLayout;
  metric_header->setSpacing(4);
  phase_ = Label("phaseLabel");
  phase_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
  metric_header->addWidget(phase_, 1);
  tracking_ = Label("trackingBadge");
  tracking_->setProperty("badge", true);
  metric_header->addWidget(tracking_);
  metrics->addLayout(metric_header);

  auto* motion_panel = new QWidget;
  motion_panel->setObjectName("motionPanel");
  motion_panel->setProperty("panel", true);
  auto* motion_layout = new QVBoxLayout(motion_panel);
  motion_layout->setContentsMargins(6, 4, 6, 4);
  motion_layout->setSpacing(1);
  motion_ = Label("motionLabel");
  motion_->setProperty("sectionTitle", true);
  motion_->setToolTip(
      "按图像时间戳计算最近2秒。位移为首尾距离，速度为窗口内路程 / 2，"
      "转角为首尾相对旋转主角度。单目位移和速度使用地图相对单位。");
  motion_layout->addWidget(motion_);
  const QString distance_unit = controller_.monocular() && !controller_.gnss() ? "地图单位" : "m";
  if (controller_.gnss())
    motion_->setToolTip("最近两秒已发布的 GVINS 机体位姿，距离以米为单位。");
  displacement_bar_ = new MetricBar("位移", distance_unit, QColor("#4da3ff"));
  speed_bar_ = new MetricBar("速度", distance_unit + "/s", QColor("#2ee6df"));
  rotation_bar_ = new MetricBar("转角", "°", QColor("#ff9f43"));
  motion_layout->addWidget(displacement_bar_);
  motion_layout->addWidget(speed_bar_);
  motion_layout->addWidget(rotation_bar_);
  metrics->addWidget(motion_panel);

  auto* telemetry = new QHBoxLayout;
  telemetry->setSpacing(5);
  auto* localization = TelemetryCard(telemetry, controller_.gnss() ? "GVINS 机体位姿" : "位姿与漂移");
  pose_ = TelemetryValue(localization, 1, controller_.gnss() ? "ENU" : "XYZ", "poseLabel");
  orientation_ = TelemetryValue(localization, 2, "RPY", "orientationLabel");
  const QString pose_help =
      "物理左相机 cam0 在 SLAM 地图中的位姿。XYZ 单位 m，RPY 单位度。"
      "RPY 采用 Rz(Yaw) Ry(Pitch) Rx(Roll)。";
  pose_->setToolTip(pose_help);
  orientation_->setToolTip(pose_help);
  localization_ = TelemetryValue(localization, 3, controller_.gnss() ? "椭球高" : "漂移",
                                 "localizationLabel");
  if (controller_.gnss()) {
    gnss_ = TelemetryValue(localization, 4, "更新", "gnssStatusLabel");
    gnss_->setToolTip("距上一次有效 GNSS 融合的时长。信号中断期间由 VIO 推算。");
    localization_->setToolTip("GVINS 机体在 WGS84 椭球面上的高度，单位 m。");
    enu_ = TelemetryValue(localization, 5, "纬经", "gnssGeodeticLabel");
    pose_->setToolTip("IMU 原点相对 GNSS 原点的东、北、天位置，单位 m。");
    orientation_->setToolTip("IMU 机体坐标系在 ENU 下的滚转、俯仰、偏航角，单位度。");
  }
  auto* mapping = TelemetryCard(telemetry, "建图与性能");
  frame_ = TelemetryValue(mapping, 1, "帧", "frameLabel");
  statistics_ = TelemetryValue(mapping, 2, "追踪", "statisticsLabel");
  map_counts_ = TelemetryValue(mapping, 3, "地图", "mapCountsLabel");
  performance_ = TelemetryValue(mapping, 4, "性能", "performanceLabel");
  resources_ = TelemetryValue(mapping, 5, "资源", "resourcesLabel");
  metrics->addLayout(telemetry);
  auto* comparison_panel = new QWidget;
  comparison_panel->setProperty("panel", true);
  auto* comparison_layout = new QVBoxLayout(comparison_panel);
  comparison_layout->setContentsMargins(6, 4, 6, 4);
  comparison_layout->setSpacing(1);
  auto* comparison_title = new QLabel(controller_.gnss() ? "GVINS 定位精度" :
                                      controller_.vislam() ? "视觉惯性精度" : "收尾回环精度");
  comparison_title->setProperty("sectionTitle", true);
  comparison_layout->addWidget(comparison_title);
  final_loop_comparison_ = Label("finalLoopComparison");
  final_loop_comparison_->setTextFormat(Qt::RichText);
  final_loop_comparison_->setStyleSheet("font-size:11px;color:#8fa6c0;");
  final_loop_comparison_->setToolTip(
      "同一套真值和时间戳，比较收尾位姿与地图点联合优化提交前后。"
      "ATE 采用 SE3 对齐，RPE 使用 2 秒帧对，差值为优化后减优化前。"
      "有真值分段文件时，只使用覆盖区间内的轨迹，RPE 在各段内配对。");
  if (controller_.vislam())
    final_loop_comparison_->setToolTip(
        "在线值取每帧首次发布的 IMU 机体位姿，固定尺度 SE3 对齐。"
        "地图值使用相机轨迹，单目按视觉地图尺度对齐。二者分别评估。");
  if (controller_.gnss())
    final_loop_comparison_->setToolTip(
        "GVINS 为融合结果。本地 VIO 仅供对照。两者分别对首次发布的机体位姿做固定尺度 SE3 对齐。\n"
        "初始化时间可能不同。KITTI OXTS 定位和参考同源，仅供一致性检查。");
  comparison_layout->addWidget(final_loop_comparison_);
  if (controller_.gnss()) {
    gnss_input_ = Label("gnssInputLabel");
    gnss_input_->setTextFormat(Qt::PlainText);
    gnss_input_->setStyleSheet("font-size:11px;color:#79c9ff;");
    comparison_layout->addWidget(gnss_input_);
  }
  metrics->addWidget(comparison_panel);

  translation_ = new MetricPlot(controller_.gnss() ? "GVINS 2 s RPE" :
                                controller_.vislam() ? "在线 2 s RPE" : "2 s RPE", "cm");
  translation_->setObjectName("translationRpePlot");
  times_ = new MetricPlot("单帧耗时", "ms");
  times_->setObjectName("frameTimePlot");
  ate_ = new MetricPlot(controller_.gnss() ? "GVINS ATE" :
                         controller_.vislam() ? "在线 ATE" : "ATE", "cm");
  ate_->setObjectName("atePlot");
  translation_rmse_ = Label("translationRmseLabel");
  translation_rmse_->setStyleSheet("color:#8fa6c0;font-size:10px;");
  auto* rpe_section = new QWidget;
  auto* rpe_layout = new QVBoxLayout(rpe_section);
  rpe_layout->setContentsMargins(0, 0, 0, 0);
  rpe_layout->setSpacing(0);
  rpe_layout->addWidget(translation_, 1);
  rpe_layout->addWidget(translation_rmse_);
  metrics->addWidget(rpe_section, 1);
  auto* diagnostics = new QHBoxLayout;
  diagnostics->setSpacing(5);
  auto* tracking_quality = TelemetryCard(diagnostics, "位姿质量");
  pose_support_ =
      TelemetryValue(tracking_quality, 1, "保留/覆盖", "poseSupportLabel");
  pose_residuals_ =
      TelemetryValue(tracking_quality, 2, "RMSE/P95", "poseResidualsLabel");
  pose_residuals_->setToolTip(
      "白化重投影残差的均方根 / 观测组马氏残差范数 P95，均无量纲。");
  auto* backend = TelemetryCard(diagnostics, "后端诊断");
  backend_tasks_ = TelemetryValue(backend, 1, "局部 BA", "backendTasksLabel");
  backend_wait_ = TelemetryValue(backend, 2, "前端等待", "backendWaitLabel");
  backend_wait_->setToolTip(
      "当前帧发出请求至收到响应的耗时，依次为地图快照和帧提交。");
  metrics->addLayout(diagnostics);
  auto* plots = new QHBoxLayout;
  plots->setContentsMargins(0, 0, 0, 0);
  plots->setSpacing(6);
  plots->addWidget(ate_, 1);
  plots->addWidget(times_, 1);
  metrics->addLayout(plots, 1);
  translation_->setToolTip(
      "蓝色为平移（左轴 cm），橙色为旋转（右轴 °）。淡线为帧对误差，"
      "实线为累计 RMSE。虚线参考超出纵轴时，图底部标注参考阈值。");
  ate_->setToolTip(controller_.vislam()
      ? "首次发布的 IMU 机体位姿累计 ATE，固定尺度 SE3 对齐。终局优化保留在线曲线。"
      : "ATE 随图像时间的累计曲线，单位 cm。");
  times_->setToolTip("逐帧计算耗时，单位 ms。");
  split->addWidget(metric_widget);
  split->setSizes({300, 450, 250});
  root->addWidget(split, 1);
  auto* controls = new QHBoxLayout;
  controls->setSpacing(5);
  controls->setAlignment(Qt::AlignVCenter);
  run_ = new QPushButton("运行");
  run_->setObjectName("runButton");
  run_->setToolTip("运行或继续（空格）");
  pause_ = new QPushButton("暂停");
  pause_->setObjectName("pauseButton");
  pause_->setToolTip("暂停（空格）");
  step_ = new QPushButton("单步");
  step_->setObjectName("stepButton");
  auto* restart = new QPushButton("重启");
  restart->setObjectName("restartButton");
  for (auto* button : {run_, pause_, step_, restart})
    controls->addWidget(button);
  controls->addWidget(new QLabel("速度"));
  auto* speed = new QComboBox;
  speed->setObjectName("speedControl");
  for (const auto& pair : std::vector<std::pair<QString, double>>{
           {"0.25×", .25}, {"0.5×", .5}, {"1×", 1}, {"2×", 2}, {"最快", 0}})
    speed->addItem(pair.first, pair.second);
  speed->setCurrentIndex(controller_.vislam() ? 2 : 4);
  controls->addWidget(speed);
  AddControlDivider(controls);
  auto* tails = new QCheckBox("尾迹");
  tails->setObjectName("tailsControl");
  tails->setChecked(true);
  tails->setToolTip("最多80条短尾迹，关闭后仅显示特征点。");
  controls->addWidget(tails);
  AddControlDivider(controls);
  save_poses_ = new QPushButton(controller_.gnss() ? "保存局部位姿" : "保存位姿");
  save_poses_->setObjectName("savePosesButton");
  save_map_ = new QPushButton("保存地图");
  save_map_->setObjectName("saveMapButton");
  save_poses_->setToolTip(
      "暂停在帧边界或完整结束后可用；保存当前地图的 poses.tum 和 points.pcd。");
  if (controller_.gnss())
    save_poses_->setToolTip("保存局部相机位姿与点云。GVINS 机体轨迹自动写入输出目录的 global_poses.csv。");
  save_map_->setToolTip(
      "暂停在帧边界或完整结束后可用；保存当前地图的 poses.tum、points.pcd、"
      "keyframes.bin、bow.bin、meta.json。");
  save_status_ = new QLabel("未选保存目录");
  save_status_->setObjectName("saveStatusLabel");
  controls->addWidget(save_poses_);
  controls->addWidget(save_map_);
  save_status_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
  controls->addWidget(save_status_, 1);
  controls->addWidget(new QLabel("色阶"));
  auto* ages = new QDoubleSpinBox;
  ages->setObjectName("ageMaximum");
  ages->setRange(.1, 60);
  ages->setValue(5);
  ages->setSuffix(" s");
  ages->setSingleStep(.5);
  controls->addWidget(ages);
  root->addLayout(brand_row);
  root->addLayout(controls);
  auto* playback_shortcut = new QShortcut(QKeySequence(Qt::Key_Space), this);
  playback_shortcut->setAutoRepeat(false);
  connect(playback_shortcut, &QShortcut::activated, this, [this] {
    const auto state = controller_.State();
    if (state.finished) return;
    if (state.paused)
      controller_.Run();
    else
      controller_.Pause();
  });
  connect(run_, &QPushButton::clicked, this, [this] { controller_.Run(); });
  connect(save_poses_, &QPushButton::clicked, this,
          [this] { SavePosesCloud(); });
  connect(save_map_, &QPushButton::clicked, this,
          [this] { SaveDescriptorMap(); });
  connect(pause_, &QPushButton::clicked, this, [this] { controller_.Pause(); });
  connect(step_, &QPushButton::clicked, this, [this] { controller_.Step(); });
  connect(restart, &QPushButton::clicked, this,
          [this] { controller_.Restart(); });
  connect(speed, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
          [this, speed](int) {
            controller_.SetSpeed(speed->currentData().toDouble());
          });
  connect(tails, &QCheckBox::toggled, features_, &FeatureView::SetTailsVisible);
  connect(ages, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
          [this](double value) {
            features_->SetAgeMaximum(value);
            stereo_->SetAgeMaximum(value);
          });
  auto* timer = new QTimer(this);
  // Check only the pointer between refreshes. Expensive status and plot
  // updates remain rate limited when there is no new feature image.
  timer->setTimerType(Qt::PreciseTimer);
  connect(timer, &QTimer::timeout, this, [this, idle = QElapsedTimer{}]() mutable {
    const auto latest = controller_.Latest();
    if ((!latest || latest == displayed_) && idle.isValid() && idle.elapsed() < 32) return;
    idle.start();
    Refresh();
  });
  timer->start(5);
  render_clock_.start();
  Refresh();
}
int RunStereoWindow(int argc, char** argv, const std::filesystem::path& dataset,
                    const std::filesystem::path& output,
                    const StereoConfig& config,
                    std::shared_ptr<const StereoSequence> sequence,
                    LogLevel log_level, int pose_every, bool autoplay, bool exit_on_finish,
                    const std::string& gnss_map, const std::filesystem::path& rtk_reference) {
  QApplication app(argc, argv);
  app.setApplicationName("TigerCub SLAM");
  app.setFont(QFont("Noto Sans CJK SC", 10));
  RuntimeController controller(dataset, output, config, std::move(sequence),
                               log_level, pose_every, rtk_reference);
  RuntimeWindow window(controller, gnss_map);
  const auto available = QApplication::primaryScreen()->availableGeometry();
  window.resize(std::min(1600, available.width() - 40),
                std::min(950, available.height() - 50));
  window.show();
  QTimer finished;
  if (exit_on_finish) {
    QObject::connect(&finished, &QTimer::timeout, &window, [&] {
      const auto state = controller.State();
      if (state.finished) app.exit(state.error.empty() ? 0 : 1);
    });
    finished.start(100);
  }
  if (autoplay)
    QTimer::singleShot(0, &window, [&controller] { controller.Run(); });
  return app.exec();
}
}  // namespace keyframe
