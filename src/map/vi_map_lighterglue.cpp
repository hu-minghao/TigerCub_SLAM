#include <cmath>
#include <opencv2/features2d.hpp>
#include <stdexcept>

#include "vi_place_map.h"
#ifdef TIGER_MAP_ONNX
#include <onnxruntime_cxx_api.h>
#endif

namespace keyframe::prior {
namespace {
// The archive has only triangulated or BA-supported features. Keep likely
// counterparts of those rows before filling free slots in detector order.
// A detector-only cutoff loses weak keypoints after a viewpoint change.
std::vector<int> CompactQuery(const cv::Mat& query, const cv::Mat& reference) {
  constexpr int limit = 384;
  if (query.rows <= limit) return {};
  std::vector<std::vector<cv::DMatch>> nearest;
  cv::BFMatcher(cv::NORM_L2).knnMatch(reference, query, nearest, 3);
  std::vector<char> used(query.rows);
  std::vector<int> picks;
  picks.reserve(limit);
  const auto add = [&](int row) {
    if (used[row] || picks.size() >= limit) return;
    used[row] = true;
    picks.push_back(row);
  };
  for (size_t rank = 0; rank < 3 && picks.size() < limit; ++rank) {
    std::vector<cv::DMatch> candidates;
    for (const auto& list : nearest)
      if (rank < list.size()) candidates.push_back(list[rank]);
    std::sort(candidates.begin(), candidates.end());
    for (const auto& match : candidates) add(match.trainIdx);
  }
  for (int i = 0; picks.size() < limit; ++i) add(i);
  std::sort(picks.begin(), picks.end());
  return picks;
}

void Pack(cv::Mat& dst, int row, cv::Size size, const cv::Point2f& pixel,
          const float* desc) {
  const float half = .5f * std::max(size.width, size.height);
  float* data = dst.ptr<float>(row);
  data[0] = (pixel.x - .5f * size.width) / half;
  data[1] = (pixel.y - .5f * size.height) / half;
  std::copy_n(desc, 64, data + 2);
}
}  // namespace

struct LighterGlue::Network {
#ifdef TIGER_MAP_ONNX
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "vi-map-matcher"};
  Ort::Session session{nullptr};
  std::string output;

  explicit Network(const std::filesystem::path& path) {
    if (!std::filesystem::is_regular_file(path) ||
        std::filesystem::file_size(path) > (64ull << 20))
      throw std::invalid_argument("Invalid VI map LighterGlue model: " +
                                  path.string());
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    session = Ort::Session(env, path.c_str(), options);
    if (session.GetInputCount() != 2 || session.GetOutputCount() != 1)
      throw std::invalid_argument(
          "Expected a model from export_vi_map_lighterglue.py");
    Ort::AllocatorWithDefaultOptions allocator;
    output = session.GetOutputNameAllocated(0, allocator).get();
    // Force dynamic unequal lengths and validate the model before starting VI.
    cv::Mat features(53, 66, CV_32F);
    cv::RNG(7).fill(features, cv::RNG::UNIFORM, -.2, .2);
    Run(features.rowRange(0, 31), features);
  }

  std::vector<cv::DMatch> Run(const cv::Mat& query, const cv::Mat& ref) {
    auto memory =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = [&](const cv::Mat& m) {
      const int64_t shape[]{m.rows, m.cols};
      return Ort::Value::CreateTensor<float>(
          memory, reinterpret_cast<float*>(m.data), m.total(), shape, 2);
    };
    Ort::Value inputs[]{tensor(query), tensor(ref)};
    const char* names[]{"query", "reference"};
    const char* outputs[]{output.c_str()};
    auto values =
        session.Run(Ort::RunOptions{nullptr}, names, inputs, 2, outputs, 1);
    const auto info = values[0].GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        info.GetShape() != std::vector<int64_t>{query.rows, 2})
      throw std::runtime_error("Invalid VI map LighterGlue output");
    const float* data = values[0].GetTensorData<float>();
    std::vector<char> used(ref.rows);
    std::vector<cv::DMatch> matches;
    for (int i = 0; i < query.rows; ++i) {
      const float index = data[2 * i], score = data[2 * i + 1];
      if (!(score >= 0.f && score <= 1.0001f && index >= -1 &&
            index < ref.rows && index == std::floor(index)))
        throw std::runtime_error("Invalid VI map learned match");
      if (index < 0 || score <= .1f) continue;
      const int row = static_cast<int>(index);
      if (used[row])
        throw std::runtime_error("Non-mutual VI map learned match");
      used[row] = 1;
      matches.emplace_back(i, row, 1.f - score);
    }
    return matches;
  }
#else
  explicit Network(const std::filesystem::path&) {
    throw std::runtime_error(
        "--vi-map-lighterglue requires VSLAM_ONNXRUNTIME_ROOT");
  }
  std::vector<cv::DMatch> Run(const cv::Mat&, const cv::Mat&) {
    throw std::logic_error("LighterGlue unavailable");
  }
#endif
};

LighterGlue::LighterGlue(const std::filesystem::path& path)
    : network_(std::make_unique<Network>(path)) {}
LighterGlue::~LighterGlue() = default;

std::vector<cv::DMatch> LighterGlue::Match(const CameraModel& camera,
                                           const Features& query,
                                           const PlaceMap& map,
                                           const Place& place,
                                           RecoveryMode mode) {
  if (!map.signature || query.descriptors.type() != CV_32F ||
      query.descriptors.cols != 64 ||
      query.descriptors.rows != static_cast<int>(query.pixels.size()) ||
      place.descriptors.type() != CV_32F || place.descriptors.cols != 64)
    throw std::invalid_argument("VI map LighterGlue requires XFeat features");
  if (query.pixels.size() < 14 || place.ids.size() < 14) return {};

  const cv::Size size(camera.width(), camera.height());
  std::vector<int> selected;
  if (mode == RecoveryMode::kFast)
    selected = CompactQuery(query.descriptors, place.descriptors);
  cv::Mat left(selected.empty() ? query.descriptors.rows
                                : static_cast<int>(selected.size()),
               66, CV_32F);
  for (int i = 0; i < left.rows; ++i) {
    const int j = selected.empty() ? i : selected[i];
    Pack(left, i, size, query.pixels[j], query.descriptors.ptr<float>(j));
  }

  const auto cm = Inverse(place.map_from_camera);
  cv::Mat right(place.descriptors.rows, 66, CV_32F);
  std::vector<int> rows;
  for (int i = 0; i < right.rows; ++i) {
    cv::Point2f pixel;
    const bool measured = !place.pixels.empty();
    if (measured) {
      pixel = place.pixels.at(i);
    } else {
      // v1/v2 do not store original pixels. Form a virtual calibrated
      // reference only for the positional encoding, never as a measurement.
      Eigen::Vector2d uv;
      if (!camera.project(cm.Transform(map.points.at(place.ids.at(i))), uv) ||
          uv.x() < 0 || uv.x() >= size.width || uv.y() < 0 ||
          uv.y() >= size.height)
        continue;
      pixel = {static_cast<float>(uv.x()), static_cast<float>(uv.y())};
    }
    Pack(right, rows.size(), measured ? place.image_size : size, pixel,
         place.descriptors.ptr<float>(i));
    rows.push_back(i);
  }
  if (rows.size() < 14) return {};
  auto matches =
      network_->Run(left, right.rowRange(0, static_cast<int>(rows.size())));
  for (auto& m : matches) {
    m.trainIdx = rows.at(m.trainIdx);
    if (!selected.empty()) m.queryIdx = selected.at(m.queryIdx);
  }
  return matches;
}
}  // namespace keyframe::prior
