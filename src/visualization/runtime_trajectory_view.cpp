#include <QCheckBox>
#include <QImage>
#include <QLinearGradient>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPushButton>
#include <QSignalBlocker>
#include <QTransform>
#include <QVBoxLayout>
#include <QWheelEvent>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
#include <map>
#include <opencv2/imgproc.hpp>

#include "runtime_camera_rig.h"
#include "tiger_vslam/online_vislam.h"
#include "tiger_vslam/runtime_views.h"
#include "runtime_ground_map.h"
namespace keyframe {
namespace {
QColor AssociationColor(int shared, int maximum) {
  const double ratio =
      maximum > 0 ? std::clamp(shared / double(maximum), 0.0, 1.0) : 0.5;
  return QColor(124, 156, 255, static_cast<int>(55 + ratio * 165));
}
double DrawMetricGrid(QPainter& painter, const QRectF& area,
                      const QPointF& origin, const QPointF& unit_x,
                      const QPointF& unit_y) {
  const QTransform to_screen(unit_x.x(), unit_x.y(), unit_y.x(), unit_y.y(),
                             origin.x(), origin.y());
  const double pixel_separation = std::abs(to_screen.determinant()) /
                                  std::max(std::hypot(unit_x.x(), unit_x.y()),
                                           std::hypot(unit_y.x(), unit_y.y()));
  // An edge-on plane has no readable spacing.
  if (pixel_separation < .01) return 0;
  const auto visible = to_screen.inverted().mapRect(area);
  const double required = std::max(1.0, 15.0 / pixel_separation);
  const double decade = std::pow(10.0, std::floor(std::log10(required)));
  const double factor = required / decade;
  const double step = decade * (factor <= 1   ? 1
                                : factor <= 2 ? 2
                                : factor <= 5 ? 5
                                              : 10);
  const QPen minor(QColor(123, 157, 181, 65), 1);
  const QPen major(QColor(143, 181, 204, 125), 1);
  const auto lines = [&](double low, double high, bool vertical) {
    const double first = std::ceil(low / step);
    const int count = static_cast<int>(std::floor(high / step) - first + 1);
    for (int i = 0; i < count; ++i) {
      const double index = first + i;
      const double coordinate = index * step;
      painter.setPen(std::fmod(index, 5) == 0 ? major : minor);
      const QLineF line =
          vertical
              ? QLineF(coordinate, visible.top(), coordinate, visible.bottom())
              : QLineF(visible.left(), coordinate, visible.right(), coordinate);
      painter.drawLine(to_screen.map(line));
    }
  };
  painter.save();
  painter.setClipRect(area);
  lines(visible.left(), visible.right(), true);
  lines(visible.top(), visible.bottom(), false);
  painter.restore();
  return step;
}

const QColor kCandidate("#ffbc6b"), kConfirmed("#42e6ba"), kDormant("#a4b1c3"),
    kRetired("#ff6c82"), kMono("#78b7ff"), kStereo("#ffffff");
const QColor kMarkerOutline("#14232e");

void DrawLandmark(QPainter& painter, const QPointF& pixel,
                  const RuntimeLandmark& landmark) {
  const auto state = landmark.state;
  painter.setPen(QPen(kMarkerOutline, 1));
  if (state == LandmarkState::kRetired) {
    painter.setPen(QPen(kRetired, 1.5));
    const QPointF diagonal(3, 3), opposite(3, -3);
    painter.drawLine(pixel - diagonal, pixel + diagonal);
    painter.drawLine(pixel - opposite, pixel + opposite);
  } else if (state == LandmarkState::kCandidate) {
    painter.setBrush(kCandidate);
    const QPointF diamond[] = {pixel + QPointF(0, -3.8),
                               pixel + QPointF(3.8, 0), pixel + QPointF(0, 3.8),
                               pixel + QPointF(-3.8, 0)};
    painter.drawConvexPolygon(diamond, 4);
  } else if (state == LandmarkState::kConfirmed) {
    painter.setBrush(kConfirmed);
    painter.drawEllipse(pixel, 2.45, 2.45);
  } else {
    painter.setBrush(Qt::NoBrush);
    painter.setPen(QPen(kDormant, 1.15));
    painter.drawRect(QRectF(pixel.x() - 2, pixel.y() - 2, 4, 4));
  }
  if (landmark.role == LandmarkObservationRole::kMapOnly) return;
  painter.setBrush(Qt::NoBrush);
  painter.setPen(QPen(kMarkerOutline, 3));
  painter.drawEllipse(pixel, 5.5, 5.5);
  const bool stereo = landmark.role == LandmarkObservationRole::kCurrentStereo;
  painter.setPen(QPen(stereo ? kStereo : kMono, 1.5,
                      stereo ? Qt::SolidLine : Qt::DashLine));
  painter.drawEllipse(pixel, 5.5, 5.5);
}

// Avoid sending thousands of sub-pixel edges through Qt's antialiased
// stroker. Keep both ends of every continuous segment, including short ones.
// Re-project on each paint, so zooming in restores the original detail.
class ScreenPath {
 public:
  explicit ScreenPath(double pixel_ratio) : tolerance_(.5 / pixel_ratio) {}
  void Start(const QPointF& pixel) {
    Finish();
    Append(pixel);
  }
  void Append(const QPointF& pixel) {
    points_.emplace_back(pixel.x(), pixel.y());
  }
  const QPainterPath& Finish() {
    if (points_.empty()) return path_;
    // Keep the line open at segment boundaries, even on a return to the
    // exact same position. OpenCV treats identical endpoints as a polygon.
    const bool closed = points_.front() == points_.back();
    if (!closed && points_.size() > 2) {
      cv::approxPolyDP(points_, simplified_, tolerance_, false);
      points_.swap(simplified_);
    }
    path_.moveTo(points_.front().x, points_.front().y);
    for (size_t i = 1; i < points_.size(); ++i)
      path_.lineTo(points_[i].x, points_[i].y);
    points_.clear();
    return path_;
  }

 private:
  const double tolerance_;
  std::vector<cv::Point2f> points_, simplified_;
  QPainterPath path_;
};

void DrawLandmarkLegend(QPainter& painter, int width, int height) {
  const std::pair<const char*, QColor> legend[] = {
      {"◆ 候选", kCandidate}, {"● 确认", kConfirmed}, {"□ 休眠", kDormant},
      {"× 退役", kRetired},   {"○ 单目", kMono},      {"○ 双目", kStereo}};
  int right = width - 8;
  for (auto it = std::rbegin(legend); it != std::rend(legend); ++it) {
    const auto text = QString::fromUtf8(it->first);
    const int text_width = painter.fontMetrics().horizontalAdvance(text);
    const int left = right - text_width;
    if (left < 8) break;
    painter.setPen(it->second);
    painter.drawText(QRect(left, height - 42, text_width, 16), Qt::AlignVCenter,
                     text);
    right = left - 7;
  }
}
}  // namespace
TrajectoryView::TrajectoryView(QWidget* parent, bool imu,
                               std::optional<GroundMapOptions> ground)
    : QWidget(parent), imu_visible_(imu) {
  if (ground) {
    ground_ = new GroundMapLayer(this, *ground);
    map_ = truth_ = keyframes_visible_ = associations_visible_ = false;
    yaw_ = -.18;
    pitch_ = -.56;
  }
  setMinimumSize(300, 300);
  setObjectName("trajectoryView");
  auto* header = new QVBoxLayout(this);
  header->setContentsMargins(8, 5, 8, 0);
  fit_button_ = new QPushButton("适配视图", this);
  fit_button_->setObjectName("fitTrajectoryButton");
  fit_button_->setFixedHeight(32);
  fit_button_->setToolTip("退出跟随，重新居中并缩放，使整段轨迹适合视图。");
  header->addWidget(fit_button_, 0, Qt::AlignRight);
  connect(fit_button_, &QPushButton::clicked, this, &TrajectoryView::Fit);
  layers_ = new QWidget(this);
  layers_->setObjectName("trajectoryLayers");
  layers_->setAttribute(Qt::WA_StyledBackground);
  layers_->setStyleSheet(
      "QWidget#trajectoryLayers {background:#21313e;border:1px solid #3b5363;"
      "border-radius:5px;}");
  auto* layer_column = new QVBoxLayout(layers_);
  layer_column->setContentsMargins(5, 4, 5, 4);
  layer_column->setSpacing(3);
  const auto add_layer = [&](const QString& title, const QString& name,
                             const QString& hint, bool checked,
                             void (TrajectoryView::*set_visible)(bool)) {
    auto* box = new QCheckBox(title, layers_);
    box->setObjectName(name);
    box->setToolTip(hint);
    box->setChecked(checked);
    layer_column->addWidget(box);
    connect(box, &QCheckBox::toggled, this, set_visible);
    return box;
  };
  follow_control_ =
      add_layer("跟随", "followCameraControl", "将三维视图中心跟随当前相机。",
                false, &TrajectoryView::SetFollow);
  if (ground_) {
    add_layer("底图", "groundLayerControl",
              ground->online ? "地面显示道路与建筑。在线瓦片请求会透露当前视野的大致区域。"
                             : "在 ENU 地面显示本地 GeoJSON，禁止联网。",
              ground_visible_, &TrajectoryView::SetGroundVisible);
    add_layer("GVINS", "gnssLayerControl",
              "绿色为视觉、IMU 和 GNSS 融合后的机体位置。橙色虚线为断星期间的推算。",
              global_visible_, &TrajectoryView::SetGlobalVisible);
    gnss_control_ = add_layer("原始 GNSS", "rawGnssLayerControl",
              "蓝色点线为融合前的接收机位置解。无效定位或长时间缺测时断开。"
              "逐星观测没有直接位置解。",
              gnss_visible_, &TrajectoryView::SetGnssVisible);
    gnss_control_->setEnabled(false);
    add_layer("关键帧", "gvinsKeyframesControl",
              "用金色圆点标出关键帧曝光时的 GVINS 机体位置。",
              keyframes_visible_, &TrajectoryView::SetKeyframesVisible);
  }
  add_layer(ground_ ? "点云" : "地图", "mapLayerControl",
            ground_ ? "显示按当前相机配准的局部稀疏点云。" : "显示稀疏地图点及当前观测标记。", map_,
            &TrajectoryView::SetMapVisible);
  if (imu)
    add_layer("IMU", "imuLayerControl",
              "紫色为 IMU 轨迹和相机连接。红、绿、蓝分别表示曝光时机体 X、Y、Z 轴。",
              true, &TrajectoryView::SetImuVisible);
  magnify_control_ = add_layer("放大外参", "magnifyRigControl",
              "远景按同一倍率放大传感器间距。取消勾选恢复真实尺度。轨迹和地图不缩放。",
              magnify_rig_, &TrajectoryView::SetRigMagnified);
  magnify_control_->hide();
  add_layer("参考", "referenceLayerControl", "显示对齐后的参考轨迹。", truth_,
            &TrajectoryView::SetTruthVisible);
  add_layer("回环", "loopEdgesControl", "显示已提交的回环边。",
            loop_edges_visible_, &TrajectoryView::SetLoopEdgesVisible);
  add_layer("共视", "associationsControl", "显示关键帧共视边与当前帧匹配关联。",
            associations_visible_, &TrajectoryView::SetAssociationsVisible);
  before_control_ =
      add_layer("精化前", "beforeRefinementControl", "显示最终精化前的轨迹。",
                before_, &TrajectoryView::SetBeforeVisible);
  after_control_ = add_layer("精化后", "afterRefinementControl",
                             "显示最终精化后的轨迹、关键帧和相机。", after_,
                             &TrajectoryView::SetAfterVisible);
  before_control_->setEnabled(false);
  after_control_->setEnabled(false);
  if (ground_) {
    before_control_->hide();
    after_control_->hide();
  }
  header->addWidget(layers_, 0, Qt::AlignLeft);
  header->addStretch();
  setToolTip(
      "左键旋转 · 右键平移 · 滚轮缩放 · "
      "双击适配\n青色：估计；灰色虚线：对齐后的参考轨迹"
      "；金色：关键帧。\n最终结果：橙色虚线为收尾精化前轨迹，青色实线为精化后轨"
      "迹"
      "，两条轨迹使用相同坐标系。收尾保留视角，点击适配视图可查看全貌。\n"
      "共视：蓝色连线表示关键帧共享地图点，"
      "线宽/亮度随共享点数增加；金色连线表示当前帧与关键帧的匹配。\n"
      "地图点：橙菱形为候选、青圆为确认、空心灰方块为休眠、红叉为退役。"
      "蓝色虚线环为当前单目观测，白色实线环为当前双目观测。\n"
      "网格位于地图 XY 平面（Z = 0），单目划分为地图单位，双目以米为单位。\n"
      "视锥前框的小方形标出相机图像的左上角，并随相机滚转。");
  if (ground_)
    setToolTip("左键旋转 · 右键平移 · 滚轮缩放 · 双击适配\n"
               "对齐前显示局部跟踪。对齐后底图位于 ENU 水平面。\n"
               "GVINS 绿线为融合机体轨迹，橙色虚线为断星推算。\n"
               "原始 GNSS 蓝色点线为接收机位置解，保留未通过融合筛选的有效定位点。\n"
               "紫色为按各自参考帧校正的 IMU 高频传播。相机由同一机体位姿与外参计算。\n"
               "OpenStreetMap 许可  https://www.openstreetmap.org/copyright");
}
void TrajectoryView::SetRigMagnified(bool enabled) {
  magnify_rig_ = enabled;
  update();
}
void TrajectoryView::SetImuVisible(bool visible) {
  imu_visible_ = visible;
  UpdateRigControl();
  update();
}
void TrajectoryView::UpdateRigControl() {
  const bool stereo = snapshot_ && snapshot_->cam0_from_cam1.has_value();
  const bool imu = snapshot_ && snapshot_->rig_calibrated && imu_visible_;
  magnify_control_->setVisible(stereo || imu);
  if (!stereo && !imu) return;
  QString info = stereo ? "C0 为左相机，C1 为右相机。实线连接两个光心。" : "C0 为单目相机。";
  if (stereo)
    info += QString("\n双目基线 %1 m").arg(snapshot_->cam0_from_cam1->translation.norm(), 0, 'f', 4);
  if (imu) {
    info += QString("\n紫色虚线连接曝光时刻的 IMU 与相机。IMU 至 C0 距离 %1 m")
                .arg(snapshot_->body_from_cam0.translation.norm(), 0, 'f', 4);
    if (stereo)
      info += QString("\nIMU 至 C1 距离 %1 m")
                  .arg(Compose(snapshot_->body_from_cam0, *snapshot_->cam0_from_cam1)
                           .translation.norm(), 0, 'f', 4);
    if (snapshot_->global_pose) {
      const auto& c = snapshot_->global_pose->calibration;
      const auto& arm = c.body_to_antenna_m;
      info += QString("\nIMU 至 GNSS 测量点（机体系，m） [%1, %2, %3]")
                  .arg(arm.x(), 0, 'f', 3).arg(arm.y(), 0, 'f', 3).arg(arm.z(), 0, 'f', 3);
      info += c.estimate_lever_arm
                  ? QString("  在线估计，可观测 %1/3 维").arg(c.lever_arm_observable_rank)
                  : "  固定";
    }
  }
  info += "\n远景同倍率放大传感器间距。取消勾选恢复真实尺度，轨迹始终不变。";
  if (magnify_control_->toolTip() != info) magnify_control_->setToolTip(info);
}
void TrajectoryView::AppendImu(const std::vector<ImuOdometrySample>& samples,
                               int generation, bool paused, bool finished) {
  if (generation != imu_generation_) {
    imu_points_.clear();
    imu_arrivals_.clear();
    imu_generation_ = generation;
    update();
  }
  // Retain the last packet per visual anchor and the live propagation head.
  for (const auto& sample : samples) {
    if (sample.reference_frame < 0) continue;
    if (!imu_points_.empty() && imu_points_.back().segment != sample.segment)
      imu_arrivals_.clear();
    imu_arrivals_.push_back(sample.published_steady_ns);
    while (imu_arrivals_.back() - imu_arrivals_.front() > 1000000000)
      imu_arrivals_.pop_front();
    if (!imu_points_.empty() &&
        imu_points_.back().reference == sample.reference_frame &&
        imu_points_.back().segment == sample.segment)
      imu_points_.pop_back();
    imu_points_.push_back({sample.reference_frame, sample.reference_from_body,
                           sample.segment, sample.InertialOnly(), sample.odom_from_body});
    if (imu_points_.size() > 12000) imu_points_.pop_front();
  }
  QString label = "IMU";
  if (paused || finished) {
    imu_arrivals_.clear();
  } else if (imu_arrivals_.size() > 1) {
    const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
    const auto span = imu_arrivals_.back() - imu_arrivals_.front();
    if (now - imu_arrivals_.back() > 250000000)
      label += " 等待更新";
    else if (span > 0)
      label += QString(" %1 Hz").arg(1e9 * (imu_arrivals_.size() - 1) / span, 0,
                                     'f', 1);
  }
  if (!imu_points_.empty() && imu_points_.back().inertial_only)
    label += " · 纯惯性推算";
  if (imu_visible_ && (!samples.empty() || label != imu_label_)) update();
  imu_label_ = label;
}
void TrajectoryView::SetSnapshot(
    std::shared_ptr<const RuntimeSnapshot> snapshot) {
  const bool entering_enu = ground_ && snapshot && snapshot->global_pose && !GlobalScene();
  const bool entering_vi = snapshot && snapshot->live_vi_map &&
                           (!snapshot_ || !snapshot_->live_vi_map);
  const bool reset = !snapshot || !snapshot_ || entering_enu || entering_vi ||
                     snapshot->generation != snapshot_->generation;
  const bool keep_view = !reset && snapshot->final && !snapshot_->trajectory.empty() &&
                         !snapshot->trajectory.empty() && !GlobalScene();
  if (reset) {
    if (view_mode_ == ViewMode::kManual) view_mode_ = ViewMode::kFit;
    center_.setZero();
    live_from_world_.setIdentity();
    pan_ = {};
    scale_ = 25;
  } else if (keep_view && !snapshot_->final) {
    // The output gauge is y = s (R x + t). Transform the view once so
    // projection of the original trajectory stays fixed in screen pixels.
    const auto& change = snapshot->final_map_transform;
    center_ = change.scale * change.gravity_from_map.Transform(center_);
    scale_ /= change.scale;
    live_from_world_ = change.gravity_from_map.rotation.transpose();
  }
  snapshot_ = std::move(snapshot);
  UpdateRigControl();
  if (ground_ && !GlobalScene()) ground_->Hide();
  if (gnss_control_)
    gnss_control_->setEnabled(GlobalScene() && snapshot_->gnss_track &&
                              !snapshot_->gnss_track->empty());
  const bool comparison = !ground_ && snapshot_ && snapshot_->final &&
                          !snapshot_->before_refinement.empty();
  before_control_->setEnabled(comparison);
  after_control_->setEnabled(comparison);
  if (keep_view)
    update();
  else
    UpdateViewport();
}
void TrajectoryView::Fit() { SetFollow(false); }
bool TrajectoryView::GlobalScene() const {
  return ground_ && snapshot_ && snapshot_->global_pose && !snapshot_->trajectory.empty();
}
void TrajectoryView::SetGroundVisible(bool visible) {
  ground_visible_ = visible;
  if (!visible) ground_->Hide();
  update();
}
void TrajectoryView::SetGlobalVisible(bool visible) {
  global_visible_ = visible;
  update();
}
void TrajectoryView::SetGnssVisible(bool visible) {
  gnss_visible_ = visible;
  update();
}
void TrajectoryView::SetKeyframesVisible(bool visible) {
  keyframes_visible_ = visible;
  update();
}
void TrajectoryView::UpdateViewport() {
  if (view_mode_ == ViewMode::kFit) FitBounds();
  if (view_mode_ == ViewMode::kFollow && snapshot_ &&
      !snapshot_->trajectory.empty())
    center_ = GlobalScene() ? snapshot_->global_pose->enu_from_body.translation
                             : snapshot_->trajectory.back().pose.Center();
  update();
}
void TrajectoryView::FitBounds() {
  if (!snapshot_ || snapshot_->trajectory.empty()) {
    center_.setZero();
    scale_ = 25;
    pan_ = {};
    return;
  }
  if (GlobalScene()) {
    const Matrix3 r = (Eigen::AngleAxisd(pitch_, Vector3::UnitX()) *
                       Eigen::AngleAxisd(yaw_, Vector3::UnitZ())).toRotationMatrix();
    Vector3 low = r * snapshot_->global_pose->enu_from_body.translation, high = low;
    if (snapshot_->global_track) {
      for (const auto& point : *snapshot_->global_track) {
        const Vector3 pixel = r * point.position;
        low = low.cwiseMin(pixel);
        high = high.cwiseMax(pixel);
      }
    }
    center_ = r.transpose() * (.5 * (low + high));
    const auto scene = SceneRect();
    // Keep the active rig and its labels inside the plot when the last
    // pose lies on an edge of the trajectory, including at small window sizes.
    const auto span = [](int pixels) {
      const double margin = std::clamp(86., .10 * pixels, .19 * pixels);
      return std::max(1., pixels - 2. * margin);
    };
    scale_ = std::min(span(scene.width()) / std::max(60., high.x() - low.x()),
                      span(scene.height()) / std::max(60., high.y() - low.y()));
    pan_ = {};
    return;
  }
  Vector3 low = snapshot_->trajectory.front().pose.Center(), high = low;
  for (const auto& pose : snapshot_->trajectory) {
    low = low.cwiseMin(pose.pose.Center());
    high = high.cwiseMax(pose.pose.Center());
  }
  if (!ground_ && snapshot_->final && before_)
    for (const auto& pose : snapshot_->before_refinement) {
      low = low.cwiseMin(pose.pose.Center());
      high = high.cwiseMax(pose.pose.Center());
    }
  center_ = (low + high) / 2;
  const auto scene = SceneRect();
  scale_ = std::max(1, std::min(scene.width(), scene.height())) * .75 /
           std::max(1.0, (high - low).norm());
  pan_ = {};
}
void TrajectoryView::SetFollow(bool enabled) {
  const QSignalBlocker signal_blocker(follow_control_);
  follow_control_->setChecked(enabled);
  view_mode_ = enabled ? ViewMode::kFollow : ViewMode::kFit;
  pan_ = {};
  UpdateViewport();
}
void TrajectoryView::SetMapVisible(bool visible) {
  map_ = visible;
  update();
}
void TrajectoryView::SetTruthVisible(bool visible) {
  truth_ = visible;
  update();
}
void TrajectoryView::SetBeforeVisible(bool visible) {
  before_ = visible;
  update();
}
void TrajectoryView::SetAfterVisible(bool visible) {
  after_ = visible;
  update();
}
void TrajectoryView::SetLoopEdgesVisible(bool visible) {
  loop_edges_visible_ = visible;
  update();
}
void TrajectoryView::SetAssociationsVisible(bool visible) {
  associations_visible_ = visible;
  update();
}
QRect TrajectoryView::SceneRect() const {
  const int left = layers_->geometry().right() + 7;
  const int top = fit_button_->geometry().bottom() + 6;
  return QRect(left, top, std::max(0, width() - left - 3),
               std::max(0, height() - top - (map_ ? 63 : 45)));
}
void TrajectoryView::paintEvent(QPaintEvent*) {
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  QLinearGradient background(0, 0, 0, height());
  background.setColorAt(0, QColor("#2c3d4c"));
  background.setColorAt(1, QColor("#192833"));
  p.fillRect(rect(), background);
  p.setPen(QColor("#ecf3fc"));
  QFont title = font();
  title.setBold(true);
  p.setFont(title);
  p.drawText(QRect(16, 10, width() - 32, 24), "轨迹与地图");
  p.setFont(font());
  const auto scene = SceneRect();
  // All layers share the same viewport until this paint event finishes.
  const Matrix3 rotation = (Eigen::AngleAxisd(pitch_, Vector3::UnitX()) *
                            Eigen::AngleAxisd(yaw_, Vector3::UnitZ()))
                               .toRotationMatrix() * live_from_world_;
  const QPointF middle = QRectF(scene).center();
  const auto project_world = [&](const Vector3& point) {
    const Vector3 local = rotation * (point - center_);
    return middle + QPointF(local.x() * scale_, -local.y() * scale_) + pan_;
  };
  const bool geo = GlobalScene();
  const auto* prior = snapshot_ && snapshot_->online_pose
                          ? snapshot_->online_pose->prior_map.get() : nullptr;
  const QPointF origin = project_world(Vector3::Zero());
  const auto east = project_world(Vector3::UnitX()) - origin;
  const auto north = project_world(Vector3::UnitY()) - origin;
  if (geo && ground_visible_) {
    const QTransform plane(east.x(), east.y(), north.x(), north.y(), origin.x(), origin.y());
    ground_->Draw(p, scene, plane, *snapshot_->global_pose);
  }
  p.save();
  if (geo && ground_visible_) p.setOpacity(.29);
  const double grid_step = DrawMetricGrid(p, scene, origin, east, north);
  p.restore();
  p.setPen(QColor("#b8ccdc"));
  const char* unit = !geo && snapshot_ && snapshot_->relative_scale &&
                     !(snapshot_->final && snapshot_->online_metrics) ? "地图单位" : "m";
  QString grid_label = grid_step > 0
                                 ? QString("XY 网格 · %1 %2 / 格").arg(grid_step).arg(unit)
                                 : "XY 网格 · 侧视";
  if (ground_) {
    grid_label = !geo ? "GVINS 等待对齐"
                      : QString("ENU · %1 m / 格").arg(grid_step);
    if (geo && ground_visible_) grid_label += " · " + ground_->Status();
  }
  if (prior) {
    using State = PriorMapPose::State;
    const QString state = prior->state == State::kTracking ? "已定位" :
                          prior->state == State::kCoasting ? "短时推算" :
                          prior->state == State::kExpired ? "等待重定位" :
                          prior->state == State::kConfirming ? "多帧确认中" : "正在搜索";
    grid_label = QString("先验 v%1 · %2 · %3").arg(prior->revision).arg(state).arg(grid_label);
  }
  const QRect grid_header(102, 10, std::max(0, fit_button_->x() - 112), 24);
  p.drawText(grid_header, Qt::AlignRight | Qt::AlignVCenter,
             p.fontMetrics().elidedText(grid_label, Qt::ElideRight,
                                        grid_header.width()));
  p.setPen(QColor("#94a9c2"));
  if (!snapshot_ || snapshot_->trajectory.empty()) {
    p.drawText(scene, Qt::AlignCenter, "等待轨迹");
    return;
  }
  // In ENU, use the body history at publication time, including at EOF.
  // A single similarity from the newest camera only describes local geometry.
  const bool show_after = ground_ || !snapshot_->final || after_;
  const bool show_before = !ground_ && snapshot_->final && before_ &&
                           !snapshot_->before_refinement.empty();
  const auto* global = geo ? snapshot_->global_track.get() : nullptr;
  const auto* reference = geo ? snapshot_->global_metrics.get() : &snapshot_->metrics;
  const bool show_reference = truth_ && reference && reference->truth.size() > 1;
  p.save();
  p.setClipRect(scene);
  // Sparse display copy only. Fit uses the trajectory, so distant landmarks
  // cannot shrink the useful scene to a dot.
  if (map_) {
    if (prior && prior->landmarks && snapshot_->scene_from_prior) {
      QPolygonF cloud;
      cloud.reserve(static_cast<int>(prior->landmarks->size()));
      for (const auto& position : *prior->landmarks) {
        const auto px = project_world(snapshot_->scene_from_prior->Transform(position));
        if (QRectF(scene).contains(px)) cloud.append(px);
      }
      p.setPen(QPen(QColor(171,151,255,155), 1.8));
      p.drawPoints(cloud);
    }
    const auto transform = geo ? GeoFromVisual(*snapshot_)
                               : GeoAlignment{Matrix3::Identity(), Vector3::Zero(), 1.};
    // A state/observation pair has identical styling throughout one paint.
    // Rasterize it only once at the display's native resolution.
    using Style = std::pair<std::optional<LandmarkState>, LandmarkObservationRole>;
    std::map<Style, QImage> markers;
    constexpr int radius = 8;
    const QRect visible = scene.adjusted(-radius, -radius, radius, radius);
    const auto draw = [&](const RuntimeLandmark& point) {
      const auto pixel = project_world(
          geo && point.enu ? *point.enu : transform.Apply(point.position));
      if (!QRectF(visible).contains(pixel)) return;
      auto& marker = markers[{point.state, point.role}];
      if (marker.isNull()) {
        const int size = std::ceil(2 * radius * devicePixelRatioF());
        marker = QImage(size, size, QImage::Format_ARGB32_Premultiplied);
        marker.setDevicePixelRatio(devicePixelRatioF());
        marker.fill(Qt::transparent);
        QPainter brush(&marker);
        brush.setRenderHint(QPainter::Antialiasing);
        DrawLandmark(brush, QPointF(radius, radius), point);
      }
      p.drawImage(pixel - QPointF(radius, radius), marker);
    };
    for (const auto& point : snapshot_->map)
      if (point.role == LandmarkObservationRole::kMapOnly) draw(point);
    for (const auto& point : snapshot_->map)
      if (point.role != LandmarkObservationRole::kMapOnly) draw(point);
    p.setBrush(Qt::NoBrush);
  }
  const double axis = std::max(.5, 40 / scale_);
  const QColor colors[] = {QColor("#f17979"), QColor("#7ad69a"),
                           QColor("#73a8ff")};
  for (int i = 0; i < 3; ++i) {
    p.setPen(QPen(colors[i], 1.5));
    Vector3 end = Vector3::Zero();
    end[i] = axis;
    p.drawLine(origin, project_world(end));
    p.drawText(project_world(end), QString("%1").arg((geo ? "ENU" : "XYZ")[i]));
  }
  if (show_reference) {
    ScreenPath path(devicePixelRatioF());
    const auto& metrics = *reference;
    auto segment = metrics.truth_segment_starts.begin();
    for (size_t i = 0; i < metrics.truth.size(); ++i) {
      const auto pixel = project_world(metrics.truth[i]);
      const bool new_segment = segment != metrics.truth_segment_starts.end() &&
                               i == *segment;
      if (i == 0 || new_segment)
        path.Start(pixel);
      else
        path.Append(pixel);
      if (new_segment) ++segment;
    }
    p.setPen(QPen(QColor("#b5c1d0"), 2, Qt::DashLine));
    p.drawPath(path.Finish());
  }
  if (!geo && show_after) {
    ScreenPath path(devicePixelRatioF());
    path.Start(project_world(snapshot_->trajectory.front().pose.Center()));
    for (const auto& pose : snapshot_->trajectory)
      path.Append(project_world(pose.pose.Center()));
    p.setPen(QPen(QColor("#2ee6df"), 2));
    p.drawPath(path.Finish());
  }
  const QColor prior_color("#c8acff");
  if (prior && !snapshot_->prior_track.empty()) {
    const RuntimePriorPoint* previous = nullptr;
    for (const auto& sample : snapshot_->prior_track) {
      if (previous && previous->epoch == sample.epoch && previous->frame+1 == sample.frame) {
        p.setPen(QPen(prior_color, 2.1, sample.coasting ? Qt::DotLine : Qt::SolidLine));
        p.drawLine(project_world(previous->position),project_world(sample.position));
      }
      previous = &sample;
    }
    if (prior->valid()) {
      p.setPen(QPen(prior_color,2));
      p.drawEllipse(project_world(snapshot_->prior_track.back().position),5.,5.);
    }
  }
  const auto keyframes = [&] {
    p.setPen(Qt::NoPen);
    p.setBrush(QColor("#f0c665"));
    const size_t stride = std::max<size_t>(1, snapshot_->trajectory.size() / 300);
    size_t index = 0;
    for (size_t i = 0; i < snapshot_->trajectory.size(); i += stride) {
      const auto& pose = snapshot_->trajectory[i];
      if (!pose.keyframe) continue;
      if (!geo) {
        p.drawEllipse(project_world(pose.pose.Center()), 2, 2);
        continue;
      }
      while (index < global->size() && (*global)[index].frame < pose.frame) ++index;
      if (index == global->size()) break;
      if ((*global)[index].frame == pose.frame)
        p.drawEllipse(project_world((*global)[index].position), 2, 2);
    }
    p.setBrush(Qt::NoBrush);
  };
  if (!geo && show_after && keyframes_visible_) keyframes();
  if (associations_visible_ && (!geo || global)) {
    const int maximum = std::max(1, snapshot_->associations.max_shared);
    const auto draw_links = [&](const std::vector<RuntimePose>& trajectory) {
      for (const auto& edge : ResolveAssociationSegments(
               trajectory, snapshot_->associations.keyframe_edges, global)) {
        p.setPen(QPen(AssociationColor(edge.shared, maximum),
                      1.2 + 2.4 * edge.shared / maximum));
        p.drawLine(project_world(edge.from), project_world(edge.to));
      }
    };
    if (show_after) draw_links(snapshot_->trajectory);
    if (show_before) draw_links(snapshot_->before_refinement);
  }
  if (associations_visible_ && !snapshot_->associations.current_edges.empty() &&
      show_after && (!geo || global)) {
    const int maximum = std::max(1, snapshot_->associations.max_shared);
    for (const auto& edge : ResolveAssociationSegments(
             snapshot_->trajectory, snapshot_->associations.current_edges, global)) {
      p.setPen(QPen(QColor(255, 209, 102,
                           static_cast<int>(120 + 110 * edge.shared / maximum)),
                    1.5 + 1.5 * edge.shared / maximum));
      p.drawLine(project_world(edge.from), project_world(edge.to));
    }
  }
  // Draw dashed baseline last so coincident paths retain both colors.
  p.setBrush(Qt::NoBrush);
  if (show_before) {
    QPainterPath before;
    before.moveTo(project_world(snapshot_->before_refinement.front().pose.Center()));
    for (const auto& pose : snapshot_->before_refinement)
      before.lineTo(project_world(pose.pose.Center()));
    p.setPen(QPen(QColor("#ff9f43"), 1.6, Qt::DashLine));
    p.drawPath(before);
  }
  if (loop_edges_visible_ && (!geo || global)) {
    p.setPen(QPen(QColor("#f080d0"), 2.5));
    if (show_after)
      for (const auto& edge :
           ResolveLoopSegments(snapshot_->trajectory, snapshot_->loop_edges, global))
        p.drawLine(project_world(edge.reference), project_world(edge.current));
    if (show_before)
      for (const auto& edge : ResolveLoopSegments(snapshot_->before_refinement,
                                                  snapshot_->loop_edges))
        p.drawLine(project_world(edge.reference), project_world(edge.current));
  }
  const QColor input_color("#55baff");
  const bool show_gnss = geo && gnss_visible_ && snapshot_->gnss_track &&
                         !snapshot_->gnss_track->empty();
  QPolygonF input_dots;
  if (show_gnss) {
    // Positions are the unfiltered antenna fixes in the same ENU frame.
    // Fit depends only on GVINS, so an outlier cannot move the viewport.
    ScreenPath path(devicePixelRatioF());
    for (const auto& fix : *snapshot_->gnss_track) {
      const auto pixel = project_world(fix.position);
      if (fix.segment_start || input_dots.isEmpty())
        path.Start(pixel);
      else
        path.Append(pixel);
      if (fix.segment_start || input_dots.isEmpty() ||
          (pixel - input_dots.back()).manhattanLength() > 14.)
        input_dots.append(pixel);
    }
    p.setPen(QPen(input_color, 1.5, Qt::DashLine));
    p.drawPath(path.Finish());
  }
  const QColor fused_color("#37efb2"), coast_color("#ffae54");
  bool has_coast = false;
  if (global_visible_ && global) {
    const auto& track = *global;
    ScreenPath fused(devicePixelRatioF()), coast(devicePixelRatioF());
    QPointF previous;
    for (size_t i = 0; i < track.size(); ++i) {
      const auto screen = project_world(track[i].position);
      auto& path = track[i].coasting ? coast : fused;
      if (i == 0 || track[i].frame != track[i-1].frame + 1) {
        path.Start(screen);
      } else {
        if (track[i].coasting != track[i-1].coasting) path.Start(previous);
        path.Append(screen);
      }
      has_coast |= track[i].coasting;
      previous = screen;
    }
    p.setBrush(Qt::NoBrush);
    p.setPen(QPen(QColor(12, 28, 39, 210), 5.4, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawPath(fused.Finish());
    p.drawPath(coast.Finish());
    p.setPen(QPen(fused_color, 3.6, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawPath(fused.Finish());
    p.setPen(QPen(coast_color, 3.1, Qt::DashLine, Qt::RoundCap, Qt::RoundJoin));
    p.drawPath(coast.Finish());
  }
  if (show_gnss) {
    // Keep the green centreline readable when the two estimates agree.
    p.setPen(QPen(QColor("#152c46"), 6., Qt::SolidLine, Qt::RoundCap));
    p.drawPoints(input_dots);
    p.setPen(QPen(input_color, 4.5, Qt::SolidLine, Qt::RoundCap));
    p.drawPoints(input_dots);
  }
  if (global && keyframes_visible_) keyframes();
  const QColor imu_color("#e19bff");
  std::optional<CameraPose> map_from_body;
  if (imu_visible_ && imu_generation_ == snapshot_->generation) {
    // Use the exact cam0 anchor in the currently displayed map revision.
    // The render snapshot can omit older frames or lag the IMU producer.
    auto anchor = snapshot_->trajectory.begin();
    size_t aligned = 0;
    uint64_t segment = 0;
    ScreenPath path(devicePixelRatioF());
    for (const auto& point : imu_points_) {
      const bool start = !map_from_body || segment != point.segment;
      if (geo) {
        if (!snapshot_->global_track) break;
        const auto& track = *snapshot_->global_track;
        while (aligned < track.size() && track[aligned].frame < point.reference) ++aligned;
        if (aligned == track.size()) break;
        if (track[aligned].frame != point.reference) continue;
        // Apply the correction published with this visual anchor, never
        // the most recent transform to an entire historical IMU stream.
        map_from_body = Compose(track[aligned].enu_from_odom, point.odom_from_body);
      } else if (snapshot_->vi_global_metrics) {
        // The graph shares the initial metric gauge of the continuous
        // odometer. Reattaching its samples would hide the loop correction.
        map_from_body = point.odom_from_body;
      } else {
        while (anchor != snapshot_->trajectory.end() && anchor->frame < point.reference) ++anchor;
        if (anchor == snapshot_->trajectory.end()) break;
        if (anchor->frame != point.reference) continue;
        auto relative = point.reference_from_body;
        relative.translation *= snapshot_->final_map_transform.scale;
        map_from_body = Compose(Inverse(anchor->pose), relative);
      }
      const auto at = project_world(map_from_body->translation);
      if (start)
        path.Start(at);
      else
        path.Append(at);
      segment = point.segment;
    }
    if (map_from_body) {
      p.setPen(QPen(imu_color, geo ? 1.3 : 2.2, Qt::DashLine));
      p.drawPath(path.Finish());
      // The last propagated sample may be ahead of the camera. It is a
      // trajectory head, never the endpoint of a rigid extrinsic.
      const auto head = project_world(map_from_body->translation);
      p.setPen(QPen(imu_color, 1.7));
      p.setBrush(Qt::NoBrush);
      p.drawEllipse(head, 3., 3.);
    }
  }
  if (geo && global_visible_) {
    const auto& current = *snapshot_->global_pose;
    const auto& position = current.enu_from_body.translation;
    const auto here = project_world(position);
    const auto color = current.coasting ? coast_color : fused_color;
    p.setPen(QPen(color, 1., Qt::DotLine));
    p.drawLine(here, project_world({position.x(), position.y(), 0.}));
    p.setBrush(color);
    p.setPen(QPen(QColor("#122630"), 1.7));
    p.drawEllipse(here, 5.5, 5.5);
    p.setPen(QPen(Qt::white, 1.3));
    p.drawEllipse(here, 7., 7.);
  }
  double rig_factor = 1.;
  if (show_after) {
    const auto rig = CameraRigInScene(*snapshot_, geo, imu_visible_);
    rig_factor = DrawCameraRig(p, rig, project_world, scale_, magnify_rig_);
  }
  p.restore();
  if (rig_factor > 1.001) {
    p.save();
    QFont label = p.font();
    label.setPixelSize(11);
    p.setFont(label);
    const auto text = QString("外参示意 ×%1").arg(rig_factor, 0, 'f', 1);
    auto box = p.fontMetrics().boundingRect(text).adjusted(-5, -3, 5, 3);
    box.moveTopRight(scene.topRight() + QPoint(-5, 5));
    p.fillRect(box, QColor(12, 28, 39, 210));
    p.setPen(QColor("#ffe3b4"));
    p.drawText(box, Qt::AlignCenter, text);
    p.restore();
  }
  if (geo && ground_visible_ && !ground_->Credit().isEmpty()) {
    p.save();
    auto credit_font = font();
    credit_font.setPixelSize(11);
    p.setFont(credit_font);
    auto box = p.fontMetrics().boundingRect(ground_->Credit()).adjusted(-5,-2,5,2);
    box.moveBottomRight(scene.bottomRight());
    p.fillRect(box, QColor(12, 28, 39, 218));
    p.setPen(QColor("#e1e9f2"));
    p.drawText(box, Qt::AlignCenter, ground_->Credit());
    p.restore();
  }
  p.setPen(QColor("#8fa6c0"));
  p.drawText(QRect(8, height() - (map_ ? 61 : 42), width() - 16, 16),
             Qt::AlignRight,
             QString("关键帧 %1 · 地图点 %2 · 共视 %3 · 关联 %4")
                 .arg(snapshot_->keyframes)
                 .arg(snapshot_->landmarks)
                 .arg(snapshot_->associations.keyframe_edges.size())
                 .arg(snapshot_->associations.current_links));
  if (map_) DrawLandmarkLegend(p, width(), height());
  struct Legend {
    QString label;
    QColor color;
    Qt::PenStyle style = Qt::SolidLine;
  };
  std::vector<Legend> legend;
  if (show_before)
    legend.push_back({"精化前", QColor("#ff9f43"), Qt::DashLine});
  if (!geo && show_after)
    legend.push_back({ground_ ? "局部跟踪" : snapshot_->live_vi_map ? "VI 全局地图" :
                       snapshot_->final ? "精化后" : "估计",
                      QColor("#2ee6df")});
  if (keyframes_visible_ && show_after)
    legend.push_back({"关键帧", QColor("#f0c665"), Qt::DotLine});
  if (show_reference)
    legend.push_back({"参考", QColor("#b5c1d0"), Qt::DashLine});
  if (loop_edges_visible_ && !snapshot_->loop_edges.empty())
    legend.push_back({"回环", QColor("#f080d0")});
  if (associations_visible_ && !snapshot_->associations.keyframe_edges.empty())
    legend.push_back({"共视", QColor("#4da3ff")});
  if (map_from_body) legend.push_back({imu_label_, imu_color, Qt::DashLine});
  if (prior && !snapshot_->prior_track.empty()) legend.push_back({"先验定位", prior_color});
  if (show_gnss) legend.push_back({"原始 GNSS", input_color, Qt::DashLine});
  if (geo && global_visible_) {
    if (has_coast) legend.push_back({"断星推算", coast_color, Qt::DashLine});
    legend.push_back({"GVINS", fused_color});
  }
  int right = width() - 8;
  for (auto it = legend.rbegin(); it != legend.rend(); ++it) {
    const int label_width = p.fontMetrics().horizontalAdvance(it->label);
    const int left = right - label_width - 15;
    if (left < 8) break;
    p.setPen(QPen(it->color, 2, it->style));
    p.drawLine(left, height() - 14, left + 10, height() - 14);
    p.setPen(QColor("#8fa6c0"));
    p.drawText(QRect(left + 15, height() - 23, label_width, 18),
               Qt::AlignVCenter, it->label);
    right = left - 8;
  }
}
void TrajectoryView::mousePressEvent(QMouseEvent* e) { mouse_ = e->pos(); }
void TrajectoryView::mouseMoveEvent(QMouseEvent* e) {
  const QPoint delta = e->pos() - mouse_;
  mouse_ = e->pos();
  if (view_mode_ == ViewMode::kFit) view_mode_ = ViewMode::kManual;
  if (e->buttons() & Qt::LeftButton) {
    yaw_ += delta.x() * .008;
    pitch_ += delta.y() * .008;
  }
  if (e->buttons() & Qt::RightButton) pan_ += delta;
  update();
}
void TrajectoryView::mouseDoubleClickEvent(QMouseEvent*) { Fit(); }
void TrajectoryView::wheelEvent(QWheelEvent* e) {
  if (view_mode_ == ViewMode::kFit) view_mode_ = ViewMode::kManual;
  scale_ =
      std::clamp(scale_ * std::exp(e->angleDelta().y() * .001), .1, 10000.0);
  update();
}
}  // namespace keyframe
