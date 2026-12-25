#pragma once

#include <QPolygonF>
#include <QTransform>
#include <memory>

#include "tiger_vslam/global_pose.h"

class QPainter;
class QNetworkAccessManager;
class QWidget;

namespace keyframe {
struct VisibleTile {
  QString key;
  QPolygonF pixels;
};
std::vector<VisibleTile> VisibleMapTiles(const QRect& clip,
                                         const QTransform& pixels_from_enu,
                                         const Vector3& origin);

class MapTiles {
 public:
  explicit MapTiles(QWidget* view, QNetworkAccessManager* network = nullptr);
  ~MapTiles();
  QString Draw(QPainter& painter, const QRect& clip,
               const QTransform& pixels_from_enu, const Vector3& origin);
  void Hide();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace keyframe
