#include "runtime_map_tiles.h"

#include <QCache>
#include <QDateTime>
#include <QDir>
#include <QImageReader>
#include <QNetworkAccessManager>
#include <QNetworkDiskCache>
#include <QNetworkReply>
#include <QPainter>
#include <QSet>
#include <QStandardPaths>
#include <QTimer>
#include <QWidget>
#include <algorithm>
#include <cmath>

#include "tiger_vslam/gnss.h"

namespace keyframe {
namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double max_lat = 85.05112878;
constexpr int tile_side = 256;
constexpr int request_limit = 3;
constexpr int tile_limit = 32;
constexpr int max_bytes = 2 * 1024 * 1024;
QPointF Fraction(const Vector3& llh, double longitude) {
  const double lat = std::clamp(llh.x(), -max_lat, max_lat) * pi / 180.;
  // Keep a continuous world across +/-180 degrees until building the URL.
  const double lon = longitude + std::remainder(llh.y() - longitude, 360.);
  return {(180. + lon) / 360., (1. - std::asinh(std::tan(lat)) / pi) * .5};
}
}  // namespace

std::vector<VisibleTile> VisibleMapTiles(const QRect& clip,
                                         const QTransform& screen,
                                         const Vector3& origin) {
  if (clip.isEmpty() || !origin.allFinite() || std::abs(origin.x()) > max_lat)
    return {};
  bool ok = false;
  const auto inverse = screen.inverted(&ok);
  const double ppm = std::max(std::hypot(screen.m11(), screen.m12()),
                              std::hypot(screen.m21(), screen.m22()));
  if (!ok || ppm < .001 || std::abs(screen.determinant()) < .04 * ppm * ppm)
    return {};
  const Vector3 ecef = GnssEcef(origin);
  const Matrix3 enu = GnssEnuFromEcef(origin);
  QPolygonF fractions;
  for (const auto& corner : QPolygonF(QRectF(clip))) {
    const auto p = inverse.map(corner);
    // Keep geodetic conversion local to the tangent plane.
    if (std::hypot(p.x(), p.y()) > 150000.) return {};
    fractions << Fraction(
        GnssGeodetic(ecef + enu.transpose() * Vector3(p.x(), p.y(), 0.)),
        origin.y());
  }
  const auto bounds = fractions.boundingRect();
  int z = std::clamp(
      int(std::lround(
          std::log2(156543.033928 * std::cos(origin.x() * pi / 180.) * ppm))),
      2, 19);
  for (; z >= 2; --z) {
    const int n = 1 << z;
    const int left = int(std::floor(n * bounds.left()));
    const int right = int(std::floor(n * bounds.right()));
    const int top = std::max(0, int(std::floor(n * bounds.top())));
    const int bottom = std::min(n - 1, int(std::floor(n * bounds.bottom())));
    if (int64_t(right - left + 1) * (bottom - top + 1) > tile_limit) continue;
    const auto pixel = [&](int x, int y) {
      const double lon = std::remainder(360. * x / n - 180., 360.);
      const double lat =
          std::atan(std::sinh(pi * (1. - 2. * y / n))) * 180. / pi;
      const Vector3 p = enu * (GnssEcef({lat, lon, origin.z()}) - ecef);
      return screen.map(QPointF(p.x(), p.y()));
    };
    std::vector<VisibleTile> result;
    const QPolygonF viewport{QRectF(clip)};
    for (int y = top; y <= bottom; ++y) {
      for (int x = left; x <= right; ++x) {
        QPolygonF corners;
        corners << pixel(x, y) << pixel(x + 1, y) << pixel(x + 1, y + 1)
                << pixel(x, y + 1);
        if (!corners.intersects(viewport)) continue;
        result.push_back(
            {QString("%1/%2/%3.png").arg(z).arg((x % n + n) % n).arg(y),
             std::move(corners)});
      }
    }
    const auto distance = [&](const VisibleTile& tile) {
      return (tile.pixels.boundingRect().center() - clip.center())
          .manhattanLength();
    };
    std::sort(result.begin(), result.end(), [&](const auto& a, const auto& b) {
      return distance(a) < distance(b);
    });
    return result;
  }
  return {};
}

struct MapTiles::Impl : QObject {
  QWidget* view;
  QNetworkAccessManager* network;
  QCache<QString, QImage> images{96};
  QSet<QString> pending;
  QHash<QString, qint64> retry;
  qint64 blocked_until = 0;
  QStringList wanted;
  QTimer scheduler;

  Impl(QWidget* widget, QNetworkAccessManager* injected)
      : view(widget), network(injected) {
    scheduler.setSingleShot(true);
    connect(&scheduler, &QTimer::timeout, this, [this] { Dispatch(); });
  }
  void Dispatch() {
    if (!view->isVisible() || wanted.isEmpty()) return;
    const auto now = QDateTime::currentMSecsSinceEpoch();
    if (now < blocked_until || pending.size() >= request_limit) return;
    if (!network) {
      network = new QNetworkAccessManager(this);
      auto* cache = new QNetworkDiskCache(network);
      cache->setCacheDirectory(
          QStandardPaths::writableLocation(QStandardPaths::CacheLocation) +
          "/osm-v1");
      cache->setMaximumCacheSize(128 * 1024 * 1024);
      network->setCache(cache);
    }
    for (const auto& key : wanted) {
      if (images.contains(key) || pending.contains(key) ||
          now < retry.value(key))
        continue;
      QNetworkRequest request(QUrl("https://tile.openstreetmap.org/" + key));
      request.setRawHeader("User-Agent",
                           "TigerCub-VSLAM/0.0.2 "
                           "(+https://github.com/hu-minghao/TigerCub_VSLAM)");
      request.setAttribute(QNetworkRequest::CacheLoadControlAttribute,
                           QNetworkRequest::PreferCache);
      request.setAttribute(QNetworkRequest::RedirectPolicyAttribute,
                           QNetworkRequest::SameOriginRedirectPolicy);
      auto* reply = network->get(request);
      pending.insert(key);
      QTimer::singleShot(10000, reply, [reply] {
        if (!reply->isFinished()) reply->abort();
      });
      connect(reply, &QNetworkReply::readyRead, reply, [reply] {
        if (reply->bytesAvailable() > max_bytes) reply->abort();
      });
      connect(reply, &QNetworkReply::finished, this, [this, key, reply] {
        reply->deleteLater();
        pending.remove(key);
        const int status =
            reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        QImage image;
        if (reply->error() == QNetworkReply::NoError && status == 200 &&
            reply->bytesAvailable() <= max_bytes) {
          QImageReader reader(reply, "png");
          if (reader.size() == QSize(tile_side, tile_side))
            image = reader.read();
        }
        if (!image.isNull()) {
          retry.remove(key);
          images.insert(
              key, new QImage(image.convertToFormat(QImage::Format_RGB32)));
        } else {
          const auto now = QDateTime::currentMSecsSinceEpoch();
          if (retry.size() > 256) retry.clear();
          retry[key] = now + 60000;
          if (status == 403 || status == 429)
            blocked_until =
                now +
                std::max<qint64>(
                    300000, 1000LL * reply->rawHeader("Retry-After").toInt());
          else if (status == 0 || status >= 500)
            blocked_until = now + 30000;
          QTimer::singleShot(60000, this, [this] { view->update(); });
        }
        view->update();
      });
      // Space requests during interactive pan and zoom. Only the current
      // visible footprint survives to the next timer tick.
      scheduler.start(150);
      break;
    }
  }
};

MapTiles::MapTiles(QWidget* view, QNetworkAccessManager* network)
    : impl_(std::make_unique<Impl>(view, network)) {}
MapTiles::~MapTiles() = default;

void MapTiles::Hide() {
  impl_->scheduler.stop();
  impl_->wanted.clear();
}

QString MapTiles::Draw(QPainter& painter, const QRect& clip,
                       const QTransform& screen, const Vector3& origin) {
  auto& s = *impl_;
  const auto tiles = VisibleMapTiles(clip, screen, origin);
  const auto last = s.wanted;
  s.wanted.clear();
  int missing = 0;
  bool failed = false;
  const auto now = QDateTime::currentMSecsSinceEpoch();
  QPolygonF source;
  source << QPointF(0, 0) << QPointF(256, 0) << QPointF(256, 256)
         << QPointF(0, 256);
  painter.save();
  painter.setClipRect(clip);
  painter.setRenderHint(QPainter::SmoothPixmapTransform);
  painter.setOpacity(.63);
  for (const auto& tile : tiles) {
    s.wanted.push_back(tile.key);
    if (const auto* image = s.images.object(tile.key)) {
      QTransform mapping;
      if (!QTransform::quadToQuad(source, tile.pixels, mapping)) continue;
      painter.save();
      painter.setTransform(mapping, true);
      painter.drawImage(QPointF(0, 0), *image);
      painter.restore();
    } else {
      ++missing;
      failed |= now < s.retry.value(tile.key) || now < s.blocked_until;
    }
  }
  painter.restore();
  if (tiles.empty()) return "当前视角无底图";
  if (!missing) return "OSM";
  if (last != s.wanted || !s.scheduler.isActive())
    s.scheduler.start(last == s.wanted ? 120 : 250);
  return failed ? "部分底图不可用" : "底图加载中";
}
}  // namespace keyframe
