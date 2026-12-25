#include <QPainter>
#include <algorithm>
#include <array>
#include <cmath>

#include "tiger_vslam/runtime_views.h"
namespace keyframe {
namespace {
QPointF Pixel(const cv::Point2f& p) { return {p.x, p.y}; }
// Limit both the time span and screen-space length, even during fast turns.
void DrawTail(QPainter& painter, const RuntimeFeature& feature, double scale,
              const QColor& color) {
  double remaining = 20;
  const int end = static_cast<int>(feature.tail.size()) - 1;
  for (int i = end; i > std::max(0, end - 2) && remaining > .01; --i) {
    const QPointF from = Pixel(feature.tail[i]),
                  to = Pixel(feature.tail[i - 1]);
    const double length = QLineF(from, to).length() * scale;
    if (length < .01) continue;
    const double used = std::min(remaining, length);
    const QPointF clipped = from + (to - from) * (used / length);
    QColor near = color, far = color;
    near.setAlphaF(.7 * remaining / 20);
    far.setAlphaF(.7 * (remaining - used) / 20);
    QLinearGradient fade(from, clipped);
    fade.setColorAt(0, near);
    fade.setColorAt(1, far);
    painter.setPen(QPen(QBrush(fade), 1 / scale, Qt::SolidLine, Qt::RoundCap));
    painter.drawLine(from, clipped);
    remaining -= used;
  }
}
}  // namespace
QColor AgeColor(double seconds, double maximum) {
  const double position =
      std::clamp(seconds / std::max(.1, maximum), 0.0, 1.0) * 3;
  const QColor colors[] = {QColor("#438bff"), QColor("#2ee6df"),
                           QColor("#f8de55"), QColor("#ff6655")};
  const int i = std::min(2, static_cast<int>(position));
  const double f = position - i;
  return QColor::fromRgbF(
      colors[i].redF() * (1 - f) + colors[i + 1].redF() * f,
      colors[i].greenF() * (1 - f) + colors[i + 1].greenF() * f,
      colors[i].blueF() * (1 - f) + colors[i + 1].blueF() * f);
}
FeatureView::FeatureView(bool stereo, QWidget* parent)
    : QWidget(parent), stereo_(stereo) {
  setMinimumSize(230, stereo ? 150 : 180);
  setObjectName(stereo ? "stereoView" : "featureView");
  setToolTip(stereo ? "左右校正图像，连线最多显示120对；颜色表示连续追踪时长。"
                    : "颜色表示连续追踪时长。白圈：新增；叉号：几何剔除；灰圈："
                      "失跟前位置。\n"
                      "尾迹仅显示最近3帧，最长20像素，每个网格最多一条。暂停与"
                      "调速不影响配色。");
}
void FeatureView::SetSnapshot(std::shared_ptr<const RuntimeSnapshot> snapshot) {
  snapshot_ = std::move(snapshot);
  const bool raw =
      snapshot_ && snapshot_->image_mode == StereoImageMode::kRawModel;
  if (stereo_)
    setToolTip(raw ? "左右原始传感器图像，连线使用真实左右像素坐标，最多显示120"
                     "对；颜色表示连续追踪时长。"
                   : "左右校正图像，连线最多显示120对；颜色表示连续追踪时长。");
  update();
}
void FeatureView::SetAgeMaximum(double seconds) {
  maximum_ = seconds;
  update();
}
void FeatureView::SetTailsVisible(bool visible) {
  tails_visible_ = visible;
  update();
}
void FeatureView::paintEvent(QPaintEvent*) {
  const auto started = std::chrono::steady_clock::now();
  // The recorder already owns a snapshot of the pixels. Borrow its immutable
  // storage only during this paint instead of copying both images per pane.
  const auto image = [](const cv::Mat& source) {
    if (source.empty()) return QImage{};
    return QImage(source.ptr<uchar>(), source.cols, source.rows,
                  static_cast<int>(source.step), QImage::Format_Grayscale8);
  };
  const QImage left = snapshot_ ? image(snapshot_->images.left) : QImage{};
  QPainter p(this);
  p.setRenderHint(QPainter::Antialiasing);
  p.fillRect(rect(), QColor("#111c2d"));
  p.setPen(QColor("#eef6ff"));
  QFont title = font();
  title.setBold(true);
  p.setFont(title);
  const bool raw =
      snapshot_ && snapshot_->image_mode == StereoImageMode::kRawModel;
  const bool preview = snapshot_ && snapshot_->phase == "mono_preview";
  p.drawText(QRect(14, 8, width() - 28, 24), Qt::AlignVCenter,
             preview ? "单目初始化 · 图像预览"
             : raw   ? (stereo_ ? "原始双目匹配" : "原始图像追踪")
                     : (stereo_ ? "左右匹配" : "特征追踪"));
  p.setFont(font());
  if (left.isNull()) {
    p.setPen(QColor("#8fa6c0"));
    p.drawText(rect(), Qt::AlignCenter, "等待图像");
    return;
  }
  const double source_width = left.width() * (stereo_ ? 2.0 : 1.0);
  const QRectF area(8, 38, width() - 16, height() - 66);
  const double scale =
      std::min(area.width() / source_width, area.height() / left.height());
  const QPointF origin(area.center().x() - source_width * scale / 2,
                       area.center().y() - left.height() * scale / 2);
  p.save();
  p.translate(origin);
  p.scale(scale, scale);
  p.drawImage(QPointF(0, 0), left);
  if (preview) {
    p.restore();
    return;
  }
  if (stereo_) p.drawImage(QPointF(left.width(), 0), image(snapshot_->images.right));
  const int matches = std::max(1, snapshot_->stereo_matches);
  const int stride = std::max(1, (matches + 119) / 120);
  int matched = 0;
  // Stable IDs/ages select one representative per cell; all dots remain
  // visible.
  std::array<const RuntimeFeature*, 80> tails{};
  if (!stereo_ && tails_visible_) {
    for (const auto& feature : snapshot_->features) {
      if (feature.state != FeatureState::kTracked || feature.tail.size() < 2 ||
          !std::isfinite(feature.pixel.x) || !std::isfinite(feature.pixel.y))
        continue;
      const int x = std::clamp(int(feature.pixel.x * 10 / left.width()), 0, 9);
      const int y = std::clamp(int(feature.pixel.y * 8 / left.height()), 0, 7);
      auto& selected = tails[y * 10 + x];
      if (!selected || feature.age_seconds > selected->age_seconds ||
          (feature.age_seconds == selected->age_seconds &&
           feature.id < selected->id))
        selected = &feature;
    }
    for (const auto* feature : tails)
      if (feature)
        DrawTail(p, *feature, scale, AgeColor(feature->age_seconds, maximum_));
  }
  for (const auto& f : snapshot_->features) {
    const QColor color = AgeColor(f.age_seconds, maximum_);
    p.setPen(QPen(color, 1.3 / scale));
    if (stereo_) {
      if (!f.stereo) continue;
      const QPointF right(f.right.x + left.width(), f.right.y);
      if (matched++ % stride == 0) {
        QColor line = color;
        line.setAlpha(100);
        p.setPen(QPen(line, .8 / scale));
        p.drawLine(Pixel(f.pixel), right);
      }
      p.setPen(QPen(color, 1.2 / scale));
      p.setBrush(color);
      p.drawEllipse(Pixel(f.pixel), 1.8 / scale, 1.8 / scale);
      p.drawEllipse(right, 2 / scale, 2 / scale);
      continue;
    }
    if (f.state == FeatureState::kLost) {
      p.setPen(QPen(QColor("#a9b4c1"), 1 / scale));
      p.setBrush(Qt::NoBrush);
      p.drawEllipse(Pixel(f.pixel), 3 / scale, 3 / scale);
      continue;
    }
    if (f.state == FeatureState::kRejected) {
      const double r = 3 / scale;
      p.drawLine(Pixel(f.pixel) + QPointF(-r, -r),
                 Pixel(f.pixel) + QPointF(r, r));
      p.drawLine(Pixel(f.pixel) + QPointF(-r, r),
                 Pixel(f.pixel) + QPointF(r, -r));
      continue;
    }
    p.setBrush(color);
    p.drawEllipse(Pixel(f.pixel), 1.8 / scale, 1.8 / scale);
    if (f.state == FeatureState::kNew) {
      p.setPen(QPen(Qt::white, .8 / scale));
      p.setBrush(Qt::NoBrush);
      p.drawEllipse(Pixel(f.pixel), 3.5 / scale, 3.5 / scale);
    }
  }
  p.restore();
  const int bar_y = height() - 16;
  QLinearGradient gradient(14, 0, 134, 0);
  for (int i = 0; i < 4; ++i)
    gradient.setColorAt(i / 3.0, AgeColor(maximum_ * i / 3, maximum_));
  p.fillRect(QRect(14, bar_y, 120, 6), gradient);
  p.setPen(QColor("#c0cfdf"));
  p.drawText(QRect(143, bar_y - 7, 90, 20),
             QString("0–%1 s").arg(maximum_, 0, 'g', 2));
  p.drawText(QRect(width() - 110, bar_y - 7, 96, 20), Qt::AlignRight,
             stereo_ ? QString("%1 对").arg(snapshot_->stereo_matches)
                     : QString("%1 点").arg(snapshot_->observations));
  if (painted_) {
    p.end();
    const auto elapsed = std::chrono::steady_clock::now() - started;
    painted_(*snapshot_, std::chrono::duration<double, std::milli>(elapsed).count());
  }
}
}  // namespace keyframe
