#include <algorithm>
#include <cmath>
#include <fstream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "vi_place_map.h"
#ifdef TIGER_MAP_ONNX
#include <onnxruntime_cxx_api.h>
#endif

namespace keyframe::prior {
namespace {

constexpr int kFeatures = 768;

#ifdef TIGER_MAP_ONNX
Ort::SessionOptions InferenceOptions() {
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  options.SetInterOpNumThreads(1);
  options.AddConfigEntry("session.intra_op.allow_spinning", "0");
  return options;
}
#endif
}  // namespace

struct FeatureExtractor::ImageNetwork {
#ifdef TIGER_MAP_ONNX
  Ort::Env environment{ORT_LOGGING_LEVEL_WARNING, "vi-retrieval"};
  Ort::Session session{nullptr};
  std::string input_name, output_name;
  std::vector<int64_t> shape;
  cv::Size size;
  int dimension = 0;

  ImageNetwork(const std::filesystem::path& path, uint64_t& signature) {
    if (!std::filesystem::is_regular_file(path) ||
        std::filesystem::file_size(path) > (1200ull << 20))
      throw std::invalid_argument("Invalid VI map retrieval model: " +
                                  path.string());
    std::ifstream input(path, std::ios::binary);
    std::vector<char> buffer(1 << 20);
    signature = Fingerprint("raw-gray-v1", 11);
    while (input.read(buffer.data(), buffer.size()) || input.gcount())
      signature = Fingerprint(buffer.data(), input.gcount(), signature);
    if (!input.eof() || !signature)
      throw std::runtime_error("Cannot read VI retrieval model");
    session = Ort::Session(environment, path.c_str(), InferenceOptions());
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
      throw std::invalid_argument(
          "Expected a VI retrieval model with one input and one output");
    Ort::AllocatorWithDefaultOptions allocator;
    input_name = session.GetInputNameAllocated(0, allocator).get();
    output_name = session.GetOutputNameAllocated(0, allocator).get();
    const auto input_type = session.GetInputTypeInfo(0);
    const auto tensor = input_type.GetTensorTypeAndShapeInfo();
    shape = tensor.GetShape();
    if (shape.size() != 4 || shape[0] != 1 ||
        (shape[1] != 1 && shape[3] != 1) ||
        tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        std::any_of(shape.begin(), shape.end(),
                    [](int64_t d) { return d <= 0 || d > 1536; }))
      throw std::invalid_argument(
          "Expected fixed 1x1xHxW or 1xHxWx1 float VI retrieval input");
    size = shape[1] == 1 ? cv::Size(shape[3], shape[2])
                         : cv::Size(shape[2], shape[1]);
    cv::Mat test(120, 160, CV_8U);
    cv::RNG(27).fill(test, cv::RNG::UNIFORM, 0, 256);
    dimension = Run(test).cols;
  }

  cv::Mat Run(const cv::Mat& gray) {
    cv::Mat resized, input;
    cv::resize(gray, resized, size);
    resized.convertTo(input, CV_32F);
    auto memory =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(
        memory, input.ptr<float>(), input.total(), shape.data(), shape.size());
    const char* inputs[] = {input_name.c_str()};
    const char* outputs[] = {output_name.c_str()};
    auto values =
        session.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 1);
    const auto info = values[0].GetTensorTypeAndShapeInfo();
    const auto dims = info.GetShape();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        !(dims.size() == 1 || (dims.size() == 2 && dims[0] == 1)) ||
        dims.back() < 16 || dims.back() > kMaxEmbeddingDim ||
        (dimension && dims.back() != dimension))
      throw std::runtime_error("Invalid VI retrieval output size");
    cv::Mat view(1, static_cast<int>(dims.back()), CV_32F,
                 values[0].GetTensorMutableData<float>());
    const double n = cv::norm(view);
    if (!std::isfinite(n) || n <= 1e-8)
      throw std::runtime_error("Invalid VI retrieval descriptor");
    cv::Mat descriptor;
    view.convertTo(descriptor, CV_32F, 1. / n);
    return descriptor;
  }
#else
  ImageNetwork(const std::filesystem::path&, uint64_t&) {
    throw std::runtime_error(
        "--vi-map-retrieval requires VSLAM_ONNXRUNTIME_ROOT");
  }
  cv::Mat Run(const cv::Mat&) {
    throw std::logic_error("VI map retrieval unavailable");
  }
#endif
};

struct FeatureExtractor::Network {
#ifdef TIGER_MAP_ONNX
  Ort::Env environment{ORT_LOGGING_LEVEL_WARNING, "vi-map"};
  Ort::Session session{nullptr};

  explicit Network(const std::filesystem::path& path, uint64_t& signature) {
    if (!std::filesystem::is_regular_file(path))
      throw std::invalid_argument("VI map XFeat model not found: " +
                                  path.string());
    const auto bytes = std::filesystem::file_size(path);
    if (!bytes || bytes > (64u << 20))
      throw std::invalid_argument("Invalid XFeat model size");
    std::vector<char> model(bytes);
    if (!std::ifstream(path, std::ios::binary).read(model.data(), bytes))
      throw std::runtime_error("Cannot read XFeat model " + path.string());
    signature = Fingerprint(model.data(), bytes);
    session =
        Ort::Session(environment, model.data(), bytes, InferenceOptions());
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 2)
      throw std::invalid_argument(
          "Expected a model from export_vi_map_xfeat.py");
    // Verify names, dynamic sizes and tensor layout before playback. Otherwise
    // a valid but incompatible ONNX file could fail only at finalization.
    cv::Mat image(128, 160, CV_8U);
    cv::RNG(71).fill(image, cv::RNG::UNIFORM, 0, 256);
    if (Run(image, {}).pixels.empty())
      throw std::invalid_argument(
          "VI map XFeat model returned no usable descriptors");
  }

  Features Run(const cv::Mat& gray, const cv::Mat& mask) {
    // Bound the network cost independently of sensor resolution. Map all
    // accepted keypoints back into the actual calibrated working image.
    const double scale = std::min(1., 768. / std::max(gray.cols, gray.rows));
    const auto side = [&](int size) {
      return std::clamp(cvRound(size * scale / 32.), 1, 24) * 32;
    };
    const int w = side(gray.cols), h = side(gray.rows);
    cv::Mat small, input;
    cv::resize(gray, small, {w, h}, 0, 0, cv::INTER_LINEAR);
    small.convertTo(input, CV_32F);
    const int64_t shape[] = {1, 1, h, w};
    auto memory =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(memory, input.ptr<float>(),
                                                  input.total(), shape, 4);
    const char* inputs[] = {"gray"};
    const char* outputs[] = {"keypoints", "descriptors"};
    auto values =
        session.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 2);
    for (int i = 0; i < 2; ++i) {
      const auto info = values[i].GetTensorTypeAndShapeInfo();
      if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          info.GetShape() != std::vector<int64_t>{kFeatures, i == 0 ? 3 : 64})
        throw std::runtime_error("Invalid sparse XFeat output");
    }
    const auto* points = values[0].GetTensorData<float>();
    const auto* desc = values[1].GetTensorData<float>();
    Features result;
    result.descriptors.create(kFeatures, 64, CV_32F);
    for (int i = 0; i < kFeatures; ++i) {
      const auto* p = points + 3 * i;
      if (!(p[2] > 0 && p[0] >= 0 && p[0] < w && p[1] >= 0 && p[1] < h))
        continue;
      const cv::Point2f pixel((p[0] + .5f) * gray.cols / w - .5f,
                              (p[1] + .5f) * gray.rows / h - .5f);
      if (pixel.x < 2 || pixel.y < 2 || pixel.x >= gray.cols - 2 ||
          pixel.y >= gray.rows - 2 ||
          (!mask.empty() &&
           !mask.at<uint8_t>(cvRound(pixel.y), cvRound(pixel.x))))
        continue;
      const auto* row = desc + 64 * i;
      const Eigen::Map<const Eigen::Matrix<float, 64, 1>> d(row);
      if (!(std::abs(d.squaredNorm() - 1.f) < .01f)) continue;
      std::copy_n(row, 64, result.descriptors.ptr<float>(result.pixels.size()));
      result.pixels.push_back(pixel);
    }
    result.descriptors =
        result.descriptors.rowRange(0, static_cast<int>(result.pixels.size()));
    return result;
  }
#else
  Network(const std::filesystem::path&, uint64_t&) {
    throw std::runtime_error(
        "--vi-map-xfeat requires a build with VSLAM_ONNXRUNTIME_ROOT");
  }
  Features Run(const cv::Mat&, const cv::Mat&) {
    throw std::logic_error("XFeat unavailable");
  }
#endif
};

FeatureExtractor::FeatureExtractor(
    const std::filesystem::path& model,
    const std::filesystem::path& retrieval_model) {
  if (model.empty())
    orb_ = cv::ORB::create(kFeatures);
  else
    network_ = std::make_unique<Network>(model, signature_);
  if (!retrieval_model.empty())
    retrieval_ =
        std::make_unique<ImageNetwork>(retrieval_model, retrieval_signature_);
}

FeatureExtractor::~FeatureExtractor() = default;

Features FeatureExtractor::Extract(const cv::Mat& gray, const cv::Mat& mask) {
  auto result = ExtractLocal(gray, mask);
  Embed(gray, result);
  return result;
}

Features FeatureExtractor::ExtractLocal(const cv::Mat& gray,
                                        const cv::Mat& mask) {
  if (gray.empty() || gray.type() != CV_8U ||
      (!mask.empty() && (mask.type() != CV_8U || mask.size() != gray.size())))
    throw std::invalid_argument(
        "Expected grayscale VI map image and optional valid-area mask");
  if (!mask.empty() && cv::countNonZero(mask) == 0) return {};
  double lo, hi;
  cv::minMaxLoc(gray, &lo, &hi, nullptr, nullptr, mask);
  if (hi - lo < 8.) return {};
  Features result;
  if (network_)
    result = network_->Run(gray, mask);
  else {
    std::vector<cv::KeyPoint> detected;
    orb_->detectAndCompute(gray, mask, detected, result.descriptors);
    if (detected.size() > kFeatures) {
      detected.resize(kFeatures);
      result.descriptors = result.descriptors.rowRange(0, kFeatures);
    }
    cv::KeyPoint::convert(detected, result.pixels);
  }
  return result;
}

void FeatureExtractor::Embed(const cv::Mat& gray, Features& result) {
  if (retrieval_ && !result.pixels.empty())
    result.embedding = retrieval_->Run(gray);
}
}  // namespace keyframe::prior
