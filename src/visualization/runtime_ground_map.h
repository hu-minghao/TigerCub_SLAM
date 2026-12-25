#pragma once

#include <QObject>
#include <QTransform>
#include <memory>

#include "tiger_vslam/runtime_views.h"

namespace keyframe {

// Rendering-only plane in the GNSS tangent frame. All slow operations
// complete independently of the estimator. No map geometry can enter BA.
class GroundMapLayer : public QObject {
 public:
  GroundMapLayer(QWidget* view, GroundMapOptions options);
  ~GroundMapLayer() override;
  void Draw(QPainter& painter, const QRect& clip,
            const QTransform& pixels_from_enu, const GlobalPose& pose);
  void Hide();
  QString Status() const;
  QString Credit() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> state_;
};

struct GeoAlignment {
  Matrix3 rotation;
  Vector3 translation;
  double scale;
  Vector3 Apply(const Vector3& value) const {
    return translation + rotation * (scale * value);
  }
};
// Match the physical camera centre. Its lever arm is already in metres.
GeoAlignment GeoFromVisual(const RuntimeSnapshot& frame);

}  // namespace keyframe
