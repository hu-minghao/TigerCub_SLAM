#include "runtime_camera_rig.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "tiger_vslam/camera_frustum.h"

namespace keyframe {
namespace {
CameraPose InSceneUnits(CameraPose offset, double metres_per_unit) {
  offset.translation /= metres_per_unit;
  return offset;
}
// Choose a label position around a sensor without moving the sensor, even
// when two nearly co-located optical centres project to the same pixel.
void Label(QPainter& p, const QPointF& center, const QString& text,
           const QColor& color, int side, std::vector<QRect>& occupied) {
  const QRect visible =
      p.clipBoundingRect().toAlignedRect().adjusted(2, 2, -2, -2);
  if (!visible.contains(center.toPoint())) return;
  auto box = p.fontMetrics().boundingRect(text).adjusted(-4, -2, 4, 2);
  const int x = side < 0 ? -1 : 1;
  const int y = side ? -1 : 1;
  const QPoint offsets[] = {
      {side * 19, y * 20}, {x * 27, 0},  {x * 19, -y * 20},  {0, y * 27},
      {-x * 19, y * 20},   {-x * 27, 0}, {-x * 19, -y * 20}, {0, -y * 27}};
  int best_cost = std::numeric_limits<int>::max();
  QRect best;
  for (const auto& offset : offsets) {
    box.moveCenter(center.toPoint() + offset);
    if (!visible.contains(box)) continue;
    int cost = 0;
    for (const auto& area : occupied) {
      const auto overlap = area.intersected(box);
      if (!overlap.isEmpty()) cost += overlap.width() * overlap.height();
    }
    if (cost < best_cost) {
      best_cost = cost;
      best = box;
    }
    if (!cost) break;
  }
  if (best.isEmpty()) return;
  box = best;
  occupied.push_back(box.adjusted(-2, -2, 2, 2));
  p.setBrush(QColor(14, 28, 43, 226));
  p.setPen(Qt::NoPen);
  p.drawRoundedRect(box, 3, 3);
  p.setPen(color);
  p.drawText(box, Qt::AlignCenter, text);
}
}  // namespace

CameraRigPoses CameraRigInScene(const RuntimeSnapshot& s, bool enu, bool imu) {
  const double metres =
      !enu && s.map_meters_per_unit > 0. ? s.map_meters_per_unit : 1.;
  CameraRigPoses rig;
  if (enu) {
    rig.cam0 = Compose(s.global_pose->enu_from_body, s.body_from_cam0);
  } else {
    rig.cam0 = Inverse(s.trajectory.back().pose);
  }
  if (s.cam0_from_cam1)
    rig.cam1 = Compose(rig.cam0, InSceneUnits(*s.cam0_from_cam1, metres));
  if (imu && s.rig_calibrated)
    rig.imu = enu ? s.global_pose->enu_from_body
                  : Compose(rig.cam0,
                            InSceneUnits(Inverse(s.body_from_cam0), metres));
  if (enu && rig.imu) {
    const auto& arm = s.global_pose->calibration.body_to_antenna_m;
    if (arm.norm() > .001) rig.antenna = rig.imu->Transform(arm);
  }
  return rig;
}

double DrawCameraRig(QPainter& p, const CameraRigPoses& rig,
                     const std::function<QPointF(const Vector3&)>& project,
                     double pixels_per_unit, bool magnify) {
  const QColor left("#ffb360"), right("#63c8ff"), imu("#e19bff");
  const auto& anchor = rig.imu ? *rig.imu : rig.cam0;
  const bool multiple = rig.imu || rig.cam1;
  // Preserve all angular relationships and baseline ratios with a single
  // factor about the body (cam0 for visual-only stereo). Never shift an axis
  // artificially when the camera pair is viewed exactly end-on.
  double shortest = 1.e20, longest = 0.;
  const auto measure = [&](const Vector3& a, const Vector3& b) {
    const double distance = (a - b).norm() * pixels_per_unit;
    if (distance > 1.e-8) shortest = std::min(shortest, distance);
    longest = std::max(longest, distance);
  };
  if (rig.cam1) measure(rig.cam0.translation, rig.cam1->translation);
  if (rig.imu) {
    measure(rig.imu->translation, rig.cam0.translation);
    if (rig.cam1) measure(rig.imu->translation, rig.cam1->translation);
    if (rig.antenna) measure(rig.imu->translation, *rig.antenna);
  }
  const double factor =
      magnify && longest > 1.e-8
          ? std::max(1., std::min(38. / shortest, 75. / longest))
          : 1.;
  const auto glyph = [&](const CameraPose& pose) -> Vector3 {
    return anchor.translation +
           factor * (pose.translation - anchor.translation);
  };
  const auto pixel = [&](const CameraPose& pose) {
    return project(glyph(pose));
  };
  const double length = std::clamp(.12 * pixels_per_unit, multiple ? 9. : 12.,
                                   multiple ? 15. : 38.) /
                        pixels_per_unit;
  p.save();
  QFont font = p.font();
  font.setPixelSize(11);
  font.setBold(true);
  p.setFont(font);
  std::vector<QRect> occupied;
  const auto connection = [&](const CameraPose& a, const CameraPose& b,
                              QColor color, Qt::PenStyle style) {
    const QLineF edge(pixel(a), pixel(b));
    p.setPen(QPen(QColor(15, 25, 36, 220), 4.5, Qt::SolidLine, Qt::RoundCap));
    p.drawLine(edge);
    p.setPen(QPen(color, 2.2, style, Qt::RoundCap));
    p.drawLine(edge);
  };
  if (rig.cam1)
    connection(rig.cam0, *rig.cam1, QColor("#83d9ee"), Qt::SolidLine);
  if (rig.imu) {
    connection(*rig.imu, rig.cam0, imu, Qt::DashLine);
    if (rig.cam1) connection(*rig.imu, *rig.cam1, imu, Qt::DashLine);
    const auto center = pixel(*rig.imu);
    if (rig.antenna) {
      const auto tip = project(anchor.translation +
                               factor * (*rig.antenna - anchor.translation));
      const QColor receiver("#79c9ff");
      p.setPen(QPen(receiver, 2., Qt::DotLine, Qt::RoundCap));
      p.drawLine(center, tip);
      p.setPen(QPen(QColor("#102230"), 1.2));
      p.setBrush(receiver);
      p.drawEllipse(tip, 4., 4.);
      Label(p, tip, "GNSS", receiver, tip.x() < center.x() ? -1 : 1, occupied);
    }
    occupied.push_back(QRect(center.toPoint() - QPoint(9, 9), QSize(18, 18)));
    const QColor axes[] = {QColor("#ff6b68"), QColor("#77e493"),
                           QColor("#69a9ff")};
    for (int i = 0; i < 3; ++i) {
      p.setPen(QPen(axes[i], 2.1));
      p.drawLine(center,
                 project(rig.imu->translation +
                         (19. / pixels_per_unit) * rig.imu->rotation.col(i)));
    }
    p.setPen(QPen(imu, 1.7));
    p.setBrush(QColor("#102230"));
    p.drawEllipse(center, 4., 4.);
  }
  const auto camera = [&](const CameraPose& pose, QColor color) {
    const Vector3 origin = glyph(pose);
    const auto frustum = [&](const CameraFrustumPoints& geometry) {
      std::array<QPointF, 4> corners;
      for (size_t i = 0; i < corners.size(); ++i)
        corners[i] = project(
            origin + pose.rotation * (length * Vector3(geometry[i].data())));
      return corners;
    };
    const auto corners = frustum(kCameraFrustumFront);
    const auto center = pixel(pose);
    QRect footprint(center.toPoint(), QSize(1, 1));
    for (const auto& corner : corners)
      footprint |= QRect(corner.toPoint(), QSize(1, 1));
    occupied.push_back(footprint.adjusted(-3, -3, 3, 3));
    p.setPen(QPen(color, 1.9));
    for (int i = 0; i < 4; ++i) {
      p.drawLine(center, corners[i]);
      p.drawLine(corners[i], corners[(i + 1) % 4]);
    }
    const auto marker = frustum(kCameraFrustumTopLeft);
    p.setPen(QPen(QColor("#172535"), .75));
    p.setBrush(color == left ? QColor("#fff0b4") : QColor("#c2edff"));
    p.drawConvexPolygon(marker.data(), marker.size());
    p.setBrush(color);
    p.drawEllipse(center, 2.8, 2.8);
    if (factor > 1.) p.drawEllipse(project(pose.translation), 1.8, 1.8);
  };
  if (rig.cam1) camera(*rig.cam1, right);
  camera(rig.cam0, left);
  if (multiple) {
    // Labels move in screen space only. The physical assembly remains rigid.
    const auto c0 = pixel(rig.cam0);
    const bool first_left = rig.cam1 ? c0.x() <= pixel(*rig.cam1).x()
                                     : c0.x() <= pixel(*rig.imu).x();
    Label(p, c0, "C0", left, first_left ? -1 : 1, occupied);
    if (rig.cam1)
      Label(p, pixel(*rig.cam1), "C1", right, first_left ? 1 : -1, occupied);
    if (rig.imu) Label(p, pixel(*rig.imu), "IMU", imu, 0, occupied);
  }
  p.restore();
  return factor;
}
}  // namespace keyframe
