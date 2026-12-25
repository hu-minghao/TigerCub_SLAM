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

#include "tiger_vslam/camera_frustum.h"
#include "tiger_vslam/online_vislam.h"
#include "tiger_vslam/runtime_views.h"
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
TrajectoryView::TrajectoryView(QWidget* parent, bool imu)
    : QWidget(parent), imu_visible_(imu) {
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
  add_layer("地图", "mapLayerControl", "显示稀疏地图点及当前观测标记。", map_,
            &TrajectoryView::SetMapVisible);
  if (imu)
    add_layer("IMU", "imuLayerControl",
              "紫色虚线显示 IMU 原点的轨迹。红、绿、蓝分别表示机体 X、Y、Z 轴。",
              true, &TrajectoryView::SetImuVisible);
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
  header->addWidget(layers_, 0, Qt::AlignLeft);
  header->addStretch();
  setToolTip(
      "左键旋转 · 右键平移 · 滚轮缩放 · "
      "双击适配\n青色：估计；灰色虚线：对齐后的参考轨迹"
      "；金色：关键帧。\n最终结果：橙色虚线为收尾精化前轨迹，青色实线为精化后轨"
      "迹"
      "，同一地图坐标，无额外对齐。\n共视：蓝色连线表示关键帧共享地图点，"
      "线宽/亮度随共享点数增加；金色连线表示当前帧与关键帧的匹配。\n"
      "地图点：橙菱形为候选、青圆为确认、空心灰方块为休眠、红叉为退役。"
      "蓝色虚线环为当前单目观测，白色实线环为当前双目观测。\n"
      "网格位于地图 XY 平面（Z = 0），单目划分为地图单位，双目以米为单位。\n"
      "视锥前框的小方形标出相机图像的左上角，并随相机滚转。");
}
void TrajectoryView::SetImuVisible(bool visible) {
  imu_visible_ = visible;
  update();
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
                           sample.segment, sample.InertialOnly()});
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
  if (!snapshot || !snapshot_ ||
      snapshot->generation != snapshot_->generation) {
    if (view_mode_ == ViewMode::kManual) view_mode_ = ViewMode::kFit;
    center_.setZero();
    pan_ = {};
    scale_ = 25;
  }
  snapshot_ = std::move(snapshot);
  const bool comparison =
      snapshot_ && snapshot_->final && !snapshot_->before_refinement.empty();
  before_control_->setEnabled(comparison);
  after_control_->setEnabled(comparison);
  UpdateViewport();
}
void TrajectoryView::Fit() { SetFollow(false); }
void TrajectoryView::UpdateViewport() {
  if (view_mode_ == ViewMode::kFit) FitBounds();
  if (view_mode_ == ViewMode::kFollow && snapshot_ &&
      !snapshot_->trajectory.empty())
    center_ = snapshot_->trajectory.back().pose.Center();
  update();
}
void TrajectoryView::FitBounds() {
  if (!snapshot_ || snapshot_->trajectory.empty()) {
    center_.setZero();
    scale_ = 25;
    pan_ = {};
    return;
  }
  Vector3 low = snapshot_->trajectory.front().pose.Center(), high = low;
  for (const auto& pose : snapshot_->trajectory) {
    low = low.cwiseMin(pose.pose.Center());
    high = high.cwiseMax(pose.pose.Center());
  }
  if (snapshot_->final && before_)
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
                               .toRotationMatrix();
  const QPointF middle = QRectF(scene).center();
  const auto project = [&](const Vector3& point) {
    const Vector3 local = rotation * (point - center_);
    return middle + QPointF(local.x() * scale_, -local.y() * scale_) + pan_;
  };
  const QPointF origin = project(Vector3::Zero());
  const double grid_step =
      DrawMetricGrid(p, scene, origin, project(Vector3::UnitX()) - origin,
                     project(Vector3::UnitY()) - origin);
  p.setPen(QColor("#b8ccdc"));
  const char* unit = snapshot_ && snapshot_->relative_scale ? "地图单位" : "m";
  const QString grid_label = grid_step > 0
                                 ? QString("XY 网格 · %1 %2 / 格").arg(grid_step).arg(unit)
                                 : "XY 网格 · 侧视";
  const QRect grid_header(102, 10, std::max(0, fit_button_->x() - 112), 24);
  p.drawText(grid_header, Qt::AlignRight | Qt::AlignVCenter,
             p.fontMetrics().elidedText(grid_label, Qt::ElideRight,
                                        grid_header.width()));
  p.setPen(QColor("#94a9c2"));
  if (!snapshot_ || snapshot_->trajectory.empty()) {
    p.drawText(scene, Qt::AlignCenter, "等待轨迹");
    return;
  }
  p.save();
  p.setClipRect(scene);
  // Sparse display copy only. Fit uses the trajectory, so distant landmarks
  // cannot shrink the useful scene to a dot.
  if (map_) {
    // A state/observation pair has identical styling throughout one paint.
    // Rasterize it only once at the display's native resolution.
    using Style = std::pair<std::optional<LandmarkState>, LandmarkObservationRole>;
    std::map<Style, QImage> markers;
    constexpr int radius = 8;
    const QRect visible = scene.adjusted(-radius, -radius, radius, radius);
    const auto draw = [&](const RuntimeLandmark& point) {
      const auto pixel = project(point.position);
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
    p.drawLine(project(Vector3::Zero()), project(end));
    p.drawText(project(end), QString("%1").arg("XYZ"[i]));
  }
  if (truth_ && snapshot_->metrics.truth.size() > 1) {
    ScreenPath path(devicePixelRatioF());
    const auto& metrics = snapshot_->metrics;
    auto segment = metrics.truth_segment_starts.begin();
    for (size_t i = 0; i < metrics.truth.size(); ++i) {
      const auto pixel = project(metrics.truth[i]);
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
  if (!snapshot_->final || after_) {
    ScreenPath path(devicePixelRatioF());
    path.Start(project(snapshot_->trajectory.front().pose.Center()));
    for (const auto& pose : snapshot_->trajectory)
      path.Append(project(pose.pose.Center()));
    p.setPen(QPen(QColor("#2ee6df"), 2));
    p.drawPath(path.Finish());
    p.setPen(Qt::NoPen);
    p.setBrush(QColor("#f0c665"));
    const int stride =
        std::max(1, static_cast<int>(snapshot_->trajectory.size() / 300));
    for (size_t i = 0; i < snapshot_->trajectory.size(); i += stride)
      if (snapshot_->trajectory[i].keyframe)
        p.drawEllipse(project(snapshot_->trajectory[i].pose.Center()), 2, 2);
    const auto& pose = snapshot_->trajectory.back().pose;
    const Vector3 camera = pose.Center();
    const double size = std::max(.12, 12 / scale_);
    const auto project_frustum = [&](const CameraFrustumPoints& geometry) {
      std::array<QPointF, 4> projection;
      for (size_t i = 0; i < geometry.size(); ++i)
        projection[i] =
            project(camera + pose.rotation.transpose() *
                                 (size * Vector3(geometry[i].data())));
      return projection;
    };
    const auto corners = project_frustum(kCameraFrustumFront);
    const QPointF camera_pixel = project(camera);
    p.setPen(QPen(QColor("#ffb360"), 2));
    for (int i = 0; i < 4; ++i) {
      p.drawLine(camera_pixel, corners[i]);
      p.drawLine(corners[i], corners[(i + 1) % 4]);
    }
    // Image coordinates increase to the right and down in the camera frame.
    const auto marker = project_frustum(kCameraFrustumTopLeft);
    p.setPen(QPen(QColor("#633e25"), .75));
    p.setBrush(QColor("#fff0b4"));
    p.drawConvexPolygon(marker.data(), marker.size());
    p.setBrush(Qt::NoBrush);
  }
  if (associations_visible_) {
    const int maximum = std::max(1, snapshot_->associations.max_shared);
    const auto draw_links = [&](const std::vector<RuntimePose>& trajectory) {
      for (const auto& edge : ResolveAssociationSegments(
               trajectory, snapshot_->associations.keyframe_edges)) {
        p.setPen(QPen(AssociationColor(edge.shared, maximum),
                      1.2 + 2.4 * edge.shared / maximum));
        p.drawLine(project(edge.from), project(edge.to));
      }
    };
    if (!snapshot_->final || after_) draw_links(snapshot_->trajectory);
    if (snapshot_->final && before_) draw_links(snapshot_->before_refinement);
  }
  if (associations_visible_ && !snapshot_->associations.current_edges.empty() &&
      (!snapshot_->final || after_)) {
    const int maximum = std::max(1, snapshot_->associations.max_shared);
    for (const auto& edge : ResolveAssociationSegments(
             snapshot_->trajectory, snapshot_->associations.current_edges)) {
      p.setPen(QPen(QColor(255, 209, 102,
                           static_cast<int>(120 + 110 * edge.shared / maximum)),
                    1.5 + 1.5 * edge.shared / maximum));
      p.drawLine(project(edge.from), project(edge.to));
    }
  }
  // Draw dashed baseline last so coincident paths retain both colors.
  p.setBrush(Qt::NoBrush);
  if (snapshot_->final && before_ && !snapshot_->before_refinement.empty()) {
    QPainterPath before;
    before.moveTo(project(snapshot_->before_refinement.front().pose.Center()));
    for (const auto& pose : snapshot_->before_refinement)
      before.lineTo(project(pose.pose.Center()));
    p.setPen(QPen(QColor("#ff9f43"), 1.6, Qt::DashLine));
    p.drawPath(before);
  }
  if (loop_edges_visible_) {
    p.setPen(QPen(QColor("#f080d0"), 2.5));
    if (!snapshot_->final || after_)
      for (const auto& edge :
           ResolveLoopSegments(snapshot_->trajectory, snapshot_->loop_edges))
        p.drawLine(project(edge.reference), project(edge.current));
    if (snapshot_->final && before_)
      for (const auto& edge : ResolveLoopSegments(snapshot_->before_refinement,
                                                  snapshot_->loop_edges))
        p.drawLine(project(edge.reference), project(edge.current));
  }
  const QColor imu_color("#e19bff");
  std::optional<CameraPose> map_from_body;
  if (imu_visible_ && imu_generation_ == snapshot_->generation) {
    // Use the exact cam0 anchor in the currently displayed map revision.
    // The render snapshot can omit older frames or lag the IMU producer.
    auto anchor = snapshot_->trajectory.begin();
    uint64_t segment = 0;
    ScreenPath path(devicePixelRatioF());
    for (const auto& point : imu_points_) {
      while (anchor != snapshot_->trajectory.end() &&
             anchor->frame < point.reference)
        ++anchor;
      if (anchor == snapshot_->trajectory.end()) break;
      if (anchor->frame != point.reference) continue;
      const bool start = !map_from_body || segment != point.segment;
      map_from_body = Compose(Inverse(anchor->pose), point.reference_from_body);
      const auto at = project(map_from_body->translation);
      if (start)
        path.Start(at);
      else
        path.Append(at);
      segment = point.segment;
    }
    if (map_from_body) {
      p.setPen(QPen(imu_color, 2.2, Qt::DashLine));
      p.drawPath(path.Finish());
      const auto& body = *map_from_body;
      const auto origin = project(body.translation);
      const QColor axes[] = {QColor("#ff6b68"), QColor("#77e493"),
                             QColor("#69a9ff")};
      for (int i = 0; i < 3; ++i) {
        p.setPen(QPen(axes[i], 2));
        p.drawLine(origin, project(body.translation +
                                   (23 / scale_) * body.rotation.col(i)));
      }
      p.setPen(QPen(imu_color, 2));
      p.drawEllipse(origin, 4, 4);
      const auto label = origin + QPointF(10, -11);
      p.fillRect(QRectF(label + QPointF(-3, -14), QSizeF(35, 19)),
                 QColor(15, 25, 36, 215));
      p.drawText(label, "IMU");
    }
  }
  p.restore();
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
  if (snapshot_->final && before_ && !snapshot_->before_refinement.empty())
    legend.push_back({"精化前", QColor("#ff9f43"), Qt::DashLine});
  if (!snapshot_->final || after_) {
    legend.push_back({snapshot_->final ? "精化后" : "估计", QColor("#2ee6df")});
    legend.push_back({"关键帧", QColor("#f0c665"), Qt::DotLine});
  }
  if (truth_ && !snapshot_->metrics.truth.empty())
    legend.push_back({"参考", QColor("#b5c1d0"), Qt::DashLine});
  if (loop_edges_visible_ && !snapshot_->loop_edges.empty())
    legend.push_back({"回环", QColor("#f080d0")});
  if (associations_visible_ && !snapshot_->associations.keyframe_edges.empty())
    legend.push_back({"共视", QColor("#4da3ff")});
  if (map_from_body) legend.push_back({imu_label_, imu_color, Qt::DashLine});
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
