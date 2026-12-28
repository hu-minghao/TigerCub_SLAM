#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <unordered_set>

#include "vi_place_map.h"

namespace keyframe::prior {
namespace {
namespace fs = std::filesystem;

constexpr uint64_t kHeader =
    0x0150414d49564754ULL;  // TGVIMAP + version 1, little endian.
constexpr uint64_t kEmbeddingHeader = 0x0250414d49564754ULL;
constexpr uint64_t kObservationHeader = 0x0350414d49564754ULL;
constexpr size_t kMaxBytes = 240ULL << 20;

void Require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(std::string("VI map: ") + why);
}

bool SameSurvey(const PlaceMap& a, const PlaceMap& b) {
  // Revision one is the immutable metric gauge and the identity of the
  // survey. A model fingerprint by itself cannot identify a site.
  if (a.signature != b.signature ||
      a.retrieval_signature != b.retrieval_signature)
    return false;
  size_t i = 0;
  for (; i < a.places.size() && a.places[i].revision == 1; ++i) {
    if (i >= b.places.size()) return false;
    const auto& x = a.places[i];
    const auto& y = b.places[i];
    if (y.revision != 1 || x.stamp != y.stamp || x.ids != y.ids ||
        x.image_size != y.image_size || x.pixels != y.pixels ||
        x.map_from_camera.rotation != y.map_from_camera.rotation ||
        x.map_from_camera.translation != y.map_from_camera.translation ||
        cv::norm(x.descriptors, y.descriptors, cv::NORM_INF) != 0. ||
        (a.retrieval_signature &&
         (x.embedding.cols != y.embedding.cols ||
          cv::norm(x.embedding, y.embedding, cv::NORM_INF) != 0.)))
      return false;
    for (const auto id : x.ids)
      if (a.points.at(id) != b.points.at(id)) return false;
  }
  return i > 0 && (i == b.places.size() || b.places[i].revision > 1);
}

void Validate(const PlaceMap& map) {
  Require(map.revision && map.points.size() >= 24 &&
              map.points.size() <= kMaxRows && map.places.size() >= 3 &&
              map.places.size() <= kMaxPlaces,
          "invalid dimensions");
  for (const auto& p : map.points)
    Require(p.squaredNorm() < 1e14, "invalid point");
  std::vector<int> support(map.points.size());
  size_t rows = 0;
  Require(map.places.front().revision == 1, "missing original survey");
  uint64_t last_revision = 0;
  int64_t last_stamp = 0;
  for (const auto& v : map.places) {
    if (map.retrieval_signature)
      Require(v.embedding.type() == CV_32F && v.embedding.rows == 1 &&
                  v.embedding.cols == map.places.front().embedding.cols &&
                  v.embedding.cols >= 16 &&
                  v.embedding.cols <= kMaxEmbeddingDim &&
                  std::abs(cv::norm(v.embedding) - 1.) < .002,
              "invalid retrieval descriptor");
    else
      Require(v.embedding.empty(), "unidentified retrieval descriptor");
    Require(v.revision > last_revision ||
                (v.revision == last_revision && v.stamp > last_stamp),
            "duplicate or unordered exposure");
    last_revision = v.revision;
    last_stamp = v.stamp;
    const auto& pose = v.map_from_camera;
    Require(
        pose.translation.squaredNorm() < 1e14 &&
            (pose.rotation.transpose() * pose.rotation - Matrix3::Identity())
                    .norm() < 1e-6 &&
            std::abs(pose.rotation.determinant() - 1.) < 1e-6,
        "invalid pose");
    rows += v.ids.size();
    Require(v.revision > 0 && v.revision <= map.revision && !v.ids.empty() &&
                v.ids.size() <= 768 && rows <= kMaxRows &&
                static_cast<int>(v.ids.size()) == v.descriptors.rows &&
                v.descriptors.type() == (map.signature ? CV_32F : CV_8U) &&
                v.descriptors.cols == (map.signature ? 64 : 32),
            "invalid descriptors");
    const auto size = v.image_size;
    Require(
        (v.pixels.empty() && size == cv::Size()) ||
            (v.pixels.size() == v.ids.size() && size.width > 0 &&
             size.width <= 65536 && size.height > 0 && size.height <= 65536),
        "invalid observation dimensions");
    for (const auto& pixel : v.pixels)
      Require(pixel.x >= 0 && pixel.x < size.width && pixel.y >= 0 &&
                  pixel.y < size.height,
              "reference pixel outside camera");
    std::unordered_set<uint32_t> seen;
    for (size_t i = 0; i < v.ids.size(); ++i) {
      const uint32_t id = v.ids[i];
      Require(id < support.size() && seen.insert(id).second,
              "invalid landmark association");
      ++support[id];
      if (map.signature)
        Require(std::abs(cv::norm(v.descriptors.row(i)) - 1.) < .02,
                "invalid descriptor norm");
    }
  }
  for (const int n : support)
    Require(n >= 2, "landmark without independent views");
}

// Serialize scalar fields individually. No ABI-dependent container headers,
// Eigen padding, paths, model binaries, cached search index or raw images.
struct Bytes {
  std::vector<uint8_t> data;
  size_t cursor = 0;
  void Append(const void* src, size_t n) {
    const auto* p = static_cast<const uint8_t*>(src);
    data.insert(data.end(), p, p + n);
  }
  template <class T>
  void Put(T x) {
    Append(&x, sizeof(x));
  }
  void Read(void* dst, size_t n) {
    Require(n <= data.size() - cursor, "truncated data");
    std::memcpy(dst, data.data() + cursor, n);
    cursor += n;
  }
  template <class T>
  T Get() {
    T result;
    Read(&result, sizeof(result));
    return result;
  }
};

Bytes Serialize(const PlaceMap& map) {
  Validate(map);
  Bytes b;
  b.Put(kObservationHeader);
  b.Put(map.revision);
  b.Put(map.signature);
  b.Put(map.retrieval_signature);
  b.Put<uint32_t>(map.retrieval_signature ? map.places.front().embedding.cols
                                          : 0);
  b.Put<uint32_t>(map.points.size());
  b.Put<uint32_t>(map.places.size());
  for (const auto& p : map.points) b.Append(p.data(), 3 * sizeof(double));
  for (const auto& v : map.places) {
    b.Put(v.revision);
    b.Put(v.stamp);
    b.Append(v.map_from_camera.rotation.data(), 9 * sizeof(double));
    b.Append(v.map_from_camera.translation.data(), 3 * sizeof(double));
    if (map.retrieval_signature)
      b.Append(v.embedding.data, v.embedding.cols * sizeof(float));
    b.Put<uint32_t>(v.ids.size());
    b.Put<int32_t>(v.image_size.width);
    b.Put<int32_t>(v.image_size.height);
    for (const auto& p : v.pixels) {
      b.Put(p.x);
      b.Put(p.y);
    }
    b.Append(v.ids.data(), v.ids.size() * sizeof(uint32_t));
    for (int i = 0; i < v.descriptors.rows; ++i)
      b.Append(v.descriptors.ptr(i),
               v.descriptors.cols * v.descriptors.elemSize());
  }
  b.Put(Fingerprint(b.data.data(), b.data.size()));
  Require(b.data.size() <= kMaxBytes, "archive too large");
  return b;
}

struct Fd {
  int fd;
  explicit Fd(int handle) : fd(handle) {
    if (fd < 0)
      throw std::system_error(errno, std::generic_category(), "VI map open");
  }
  ~Fd() { close(fd); }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
};

struct Cleanup {
  fs::path path;
  ~Cleanup() {
    std::error_code ec;
    fs::remove(path, ec);
  }
};
}  // namespace

PlaceMap LoadMap(const fs::path& path) {
  Require(fs::is_regular_file(fs::symlink_status(path)),
          "expected a regular map file");
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const auto n = in.tellg();
  Require(n >= 40 && n <= static_cast<std::streamoff>(kMaxBytes),
          "bad archive size");
  Bytes b;
  b.data.resize(static_cast<size_t>(n) - sizeof(uint64_t));
  PlaceMap map;
  in.seekg(0);
  in.read(reinterpret_cast<char*>(b.data.data()), b.data.size());
  in.read(reinterpret_cast<char*>(&map.digest), sizeof(map.digest));
  Require(in.good() && map.digest &&
              map.digest == Fingerprint(b.data.data(), b.data.size()),
          "checksum mismatch");
  const auto header = b.Get<uint64_t>();
  Require(header == kHeader || header == kEmbeddingHeader ||
              header == kObservationHeader,
          "unsupported version, byte order or map format");
  map.revision = b.Get<uint64_t>();
  map.signature = b.Get<uint64_t>();
  uint32_t dimensions = 0;
  if (header != kHeader) {
    map.retrieval_signature = b.Get<uint64_t>();
    dimensions = b.Get<uint32_t>();
    Require((header == kObservationHeader && !map.retrieval_signature &&
             !dimensions) ||
                (map.retrieval_signature && dimensions >= 16 &&
                 dimensions <= kMaxEmbeddingDim),
            "invalid image descriptor dimensions");
  }
  const auto points = b.Get<uint32_t>(), places = b.Get<uint32_t>();
  Require(points <= kMaxRows && places <= kMaxPlaces, "capacity exceeded");
  map.points.resize(points);
  map.places.resize(places);
  for (auto& p : map.points) b.Read(p.data(), 3 * sizeof(double));
  size_t rows = 0;
  for (auto& v : map.places) {
    v.revision = b.Get<uint64_t>();
    v.stamp = b.Get<int64_t>();
    b.Read(v.map_from_camera.rotation.data(), 9 * sizeof(double));
    b.Read(v.map_from_camera.translation.data(), 3 * sizeof(double));
    if (dimensions) {
      v.embedding.create(1, dimensions, CV_32F);
      b.Read(v.embedding.data, dimensions * sizeof(float));
    }
    const auto count = b.Get<uint32_t>();
    rows += count;
    Require(count && count <= 768 && rows <= kMaxRows, "invalid row count");
    if (header == kObservationHeader) {
      v.image_size.width = b.Get<int32_t>();
      v.image_size.height = b.Get<int32_t>();
      if (v.image_size.width) {
        v.pixels.resize(count);
        for (auto& p : v.pixels) {
          p.x = b.Get<float>();
          p.y = b.Get<float>();
        }
      }
    }
    v.ids.resize(count);
    b.Read(v.ids.data(), count * sizeof(uint32_t));
    v.descriptors.create(count, map.signature ? 64 : 32,
                         map.signature ? CV_32F : CV_8U);
    b.Read(v.descriptors.data,
           v.descriptors.total() * v.descriptors.elemSize());
  }
  Require(b.cursor == b.data.size(), "trailing data");
  Validate(map);
  return map;
}

void StoreMap(const fs::path& path, const PlaceMap& map,
              uint64_t expected_digest,
              const std::function<void()>& checkpoint) {
  const fs::path parent = fs::absolute(path).parent_path();
  fs::create_directories(parent);
  auto name = (parent / ".tiger-map-XXXXXX").string();
  Fd file(mkstemp(name.data()));
  Cleanup tmp{name};
  {
    const auto bytes = Serialize(map);
    for (size_t n = 0; n < bytes.data.size();) {
      const auto written =
          write(file.fd, bytes.data.data() + n, bytes.data.size() - n);
      if (written < 0 && errno == EINTR) continue;
      Require(written > 0, "could not write candidate");
      n += written;
    }
    Require(fsync(file.fd) == 0, "could not flush candidate");
  }
  Require(LoadMap(tmp.path).revision == map.revision,
          "candidate readback failed");
  if (checkpoint) checkpoint();

  // Lock the directory, not the old inode that rename will replace. Readers
  // see exactly one generation. A writer that started on an older generation
  // must never overwrite another session's update.
  Fd directory(open(parent.c_str(), O_RDONLY | O_DIRECTORY));
  Require(flock(directory.fd, LOCK_EX) == 0, "could not lock directory");
  const fs::path backup = path.string() + ".prev";
  if (expected_digest) {
    const auto previous = LoadMap(path);
    Require(previous.digest == expected_digest &&
                previous.revision + 1 == map.revision &&
                SameSurvey(previous, map),
            "stale or incompatible writer");
    if (fs::exists(fs::symlink_status(backup))) {
      const auto old = LoadMap(backup);
      Require(SameSurvey(old, previous) && old.revision <= previous.revision,
              "backup does not belong to this map");
    }
    const fs::path link = name + ".prev";
    if (checkpoint) checkpoint();
    fs::create_hard_link(path, link);
    Cleanup guard{link};
    fs::rename(link, backup);
    Require(fsync(directory.fd) == 0, "could not flush rollback copy");
    fs::rename(tmp.path, path);
  } else {
    Require(map.revision == 1, "invalid initial revision");
    Require(!fs::exists(fs::symlink_status(backup)),
            "found orphaned .prev backup");
    if (checkpoint) checkpoint();
    // link(2) fails on EEXIST, including dangling symlinks.
    fs::create_hard_link(tmp.path, path);
  }
  Require(fsync(directory.fd) == 0, "published but could not sync directory");
}
}  // namespace keyframe::prior
