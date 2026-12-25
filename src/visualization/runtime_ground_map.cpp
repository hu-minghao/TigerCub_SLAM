#include "runtime_ground_map.h"

#include <QFile>
#include <QFutureWatcher>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QPainter>
#include <QPainterPath>
#include <QSet>
#include <QtConcurrent/QtConcurrentRun>
#include <array>
#include <cmath>

#include "runtime_map_tiles.h"
#include "tiger_vslam/gnss.h"

namespace keyframe {
GeoAlignment GeoFromVisual(const RuntimeSnapshot& frame) {
  const auto camera =
      Compose(frame.global_pose->enu_from_body, frame.body_from_cam0);
  const auto& local = frame.trajectory.back().pose;
  const Matrix3 rotation = camera.rotation * local.rotation;
  const double scale = frame.map_meters_per_unit;
  return {rotation, camera.translation - rotation * (scale * local.Center()),
          scale};
}

namespace {
enum Style {
  kLand,
  kGreen,
  kWater,
  kBuilding,
  kStream,
  kTrack,
  kRail,
  kStreet,
  kRoad,
  kCount
};
struct VectorMap {
  std::array<QPainterPath, kCount> paths;
  QRectF bounds;
  std::vector<std::pair<QPointF, QString>> names;
  QString credit;
  QString error;
};
using Map = std::shared_ptr<VectorMap>;
Style Select(const QJsonObject& props, bool area) {
  const auto highway = props.value("highway").toString();
  const auto land = props.value("landuse").toString();
  const auto type = props.value("natural").toString();
  if (area) {
    if (props.contains("building")) return kBuilding;
    if (type == "water" || props.contains("waterway") || land == "reservoir")
      return kWater;
    if (type == "wood" || land == "grass" || land == "forest" ||
        land == "meadow" || props.contains("leisure"))
      return kGreen;
    return kLand;
  }
  if (props.contains("waterway")) return kStream;
  if (props.contains("railway")) return kRail;
  if (highway == "track" || highway == "footway" || highway == "steps" ||
      highway == "cycleway" || highway == "path" || highway == "pedestrian")
    return kTrack;
  if (highway == "motorway" || highway == "trunk" || highway == "primary" ||
      highway == "secondary" || highway == "tertiary")
    return kRoad;
  return kStreet;
}

Map ReadMap(const QString& file, Vector3 origin) {
  auto m = std::make_shared<VectorMap>();
  QFile input(file);
  if (!input.open(QIODevice::ReadOnly)) {
    m->error = "无本地底图";
    return m;
  }
  constexpr qint64 limit = 32 * 1024 * 1024;
  m->error = "底图格式或大小异常";
  if (input.size() > limit) return m;
  const auto doc = QJsonDocument::fromJson(input.read(limit + 1)).object();
  if (doc.value("type") != "FeatureCollection") return m;
  const Matrix3 axes = GnssEnuFromEcef(origin);
  const Vector3 center = GnssEcef(origin);
  m->credit = doc.value("attribution").toString().left(80).simplified();
  if (m->credit.contains("OpenStreetMap"))
    m->credit = "© OpenStreetMap contributors · ODbL";
  const auto features = doc.value("features").toArray();
  if (features.size() > 100000) return m;
  for (const auto& feature : features) {
    const auto obj = feature.toObject();
    const auto props = obj.value("properties").toObject();
    const auto geom = obj.value("geometry").toObject();
    const auto kind = geom.value("type").toString();
    const auto coords = geom.value("coordinates").toArray();
    if (kind != "LineString" && kind != "Polygon" &&
        kind != "MultiLineString" && kind != "MultiPolygon")
      continue;
    const bool area = kind.endsWith("Polygon");
    const Style style = Select(props, area);
    const auto add = [&](const QJsonArray& line) {
      QPolygonF poly;
      if (line.size() < (area ? 4 : 2)) return;
      for (const auto& point : line) {
        const auto xy = point.toArray();
        if (xy.size() < 2 || !xy[0].isDouble() || !xy[1].isDouble()) return;
        const double lon = xy[0].toDouble(), lat = xy[1].toDouble();
        if (std::abs(lon) > 180. || std::abs(lat) > 90.) return;
        const Vector3 offset = GnssEcef({lat, lon, origin.z()}) - center;
        if (offset.norm() > 200000.) return;
        const Vector3 p = axes * offset;
        poly << QPointF(p.x(), p.y());
      }
      if (area && !poly.isClosed()) return;
      m->paths[style].addPolygon(poly);
      if (area) m->paths[style].closeSubpath();
      const auto bounds = poly.boundingRect().adjusted(-.01, -.01, .01, .01);
      m->bounds |= bounds;
      if (style == kRoad || style == kStreet) {
        const auto name = props.value("name").toString().left(48).simplified();
        if (!name.isEmpty() && m->names.size() < 5000)
          m->names.emplace_back(bounds.center(), name);
      }
    };
    if (kind == "LineString")
      add(coords);
    else if (kind == "MultiPolygon") {
      for (const auto& polygon : coords)
        for (const auto& ring : polygon.toArray()) add(ring.toArray());
    } else {
      for (const auto& part : coords) add(part.toArray());
    }
  }
  if (!m->bounds.isEmpty()) m->error.clear();
  return m;
}

void DrawVector(QPainter& p, const QTransform& screen, const QRect& clip,
                const VectorMap& map) {
  const double scale = std::max(std::hypot(screen.m11(), screen.m12()),
                                std::hypot(screen.m21(), screen.m22()));
  p.save();
  p.setClipRect(clip);
  p.setTransform(screen, true);
  const auto area = [&](Style style, QColor color,
                        QColor edge = Qt::transparent) {
    p.setBrush(color);
    p.setPen(edge.alpha() ? QPen(edge, 0.) : QPen(Qt::NoPen));
    p.drawPath(map.paths[style]);
  };
  area(kLand, QColor("#263b49"));
  area(kGreen, QColor("#244a40"));
  area(kWater, QColor("#184f70"));
  area(kBuilding, QColor("#3b5264"), QColor("#48637a"));
  p.setBrush(Qt::NoBrush);
  const auto road = [&](Style style, QColor color, double metres,
                        double minimum) {
    p.setPen(QPen(color, std::max(metres, minimum / scale), Qt::SolidLine,
                  Qt::RoundCap, Qt::RoundJoin));
    p.drawPath(map.paths[style]);
  };
  road(kStream, QColor("#2175a0"), 3., 1.5);
  road(kTrack, QColor("#53646a"), 1., .7);
  road(kRail, QColor("#788395"), 1.3, 1.);
  road(kStreet, QColor("#152634"), 6.5, 3.);
  road(kRoad, QColor("#152634"), 10., 5.);
  road(kStreet, QColor("#637a8c"), 4.8, 1.7);
  road(kRoad, QColor("#9f9172"), 8., 3.);
  p.restore();
  if (scale < .28) return;
  p.save();
  QFont font = p.font();
  font.setPixelSize(11);
  p.setFont(font);
  QSet<QString> drawn;
  QRegion labels;
  for (const auto& label : map.names) {
    auto pixel = screen.map(label.first).toPoint();
    if (!clip.contains(pixel) || drawn.contains(label.second)) continue;
    auto box =
        p.fontMetrics().boundingRect(label.second).adjusted(-4, -2, 4, 2);
    box.moveCenter(pixel);
    if (!clip.contains(box) || labels.intersects(box)) continue;
    labels += box.adjusted(-10, -16, 10, 16);
    drawn.insert(label.second);
    p.fillRect(box, QColor(24, 42, 56, 175));
    p.setPen(QColor("#c1d0dc"));
    p.drawText(box, Qt::AlignCenter, label.second);
    if (drawn.size() == 14) break;
  }
  p.restore();
}
}  // namespace

struct GroundMapLayer::Impl {
  GroundMapOptions options;
  std::optional<Vector3> origin;
  Map data;
  MapTiles tiles;
  QFutureWatcher<Map> watcher;
  QString status, credit;
  Impl(QWidget* view, GroundMapOptions config)
      : options(std::move(config)), tiles(view) {}
};

GroundMapLayer::GroundMapLayer(QWidget* view, GroundMapOptions options)
    : QObject(view), state_(std::make_unique<Impl>(view, std::move(options))) {
  connect(&state_->watcher, &QFutureWatcher<Map>::finished, this, [this, view] {
    if (!state_->watcher.isFinished()) return;
    state_->data = state_->watcher.result();
    view->update();
  });
}
GroundMapLayer::~GroundMapLayer() = default;
void GroundMapLayer::Hide() { state_->tiles.Hide(); }
QString GroundMapLayer::Status() const { return state_->status; }
QString GroundMapLayer::Credit() const { return state_->credit; }

void GroundMapLayer::Draw(QPainter& p, const QRect& clip,
                          const QTransform& screen, const GlobalPose& pose) {
  auto& s = *state_;
  auto origin = pose.origin_geodetic;
  s.credit.clear();
  if (!s.origin || !s.origin->isApprox(origin, 1.e-13)) {
    s.origin = origin;
    s.data.reset();
    s.tiles.Hide();
    if (!s.options.local_file.empty()) {
      const auto file = QString::fromStdString(s.options.local_file.string());
      s.watcher.setFuture(
          QtConcurrent::run([file, origin] { return ReadMap(file, origin); }));
    }
  }
  const double scale2 =
      std::max(screen.m11() * screen.m11() + screen.m12() * screen.m12(),
               screen.m21() * screen.m21() + screen.m22() * screen.m22());
  if (clip.isEmpty() || std::abs(screen.determinant()) < .04 * scale2 ||
      scale2 < 1.e-6) {
    s.tiles.Hide();
    s.status = "底图侧视";
    return;
  }
  if (!s.options.local_file.empty() && !s.data) {
    s.status = "读取底图";
    return;
  }
  if (s.data && s.data->error.isEmpty() &&
      screen.mapRect(s.data->bounds).intersects(clip) &&
      (!s.options.online ||
       s.data->bounds.contains(screen.inverted().map(QRectF(clip).center())))) {
    s.tiles.Hide();
    DrawVector(p, screen, clip, *s.data);
    s.status = "本地底图";
    s.credit = s.data->credit;
  } else if (s.options.online) {
    s.status = s.tiles.Draw(p, clip, screen, origin);
    s.credit = "© OpenStreetMap contributors · ODbL";
  } else {
    s.status =
        s.data && !s.data->error.isEmpty() ? s.data->error : "底图范围外";
  }
}
}  // namespace keyframe
