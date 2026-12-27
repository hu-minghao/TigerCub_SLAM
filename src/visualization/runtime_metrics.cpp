#include "tiger_vslam/runtime_metrics.h"

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace keyframe {
namespace {
constexpr int64_t kRpeIntervalNs = kRuntimeRpeIntervalSeconds * 1000000000LL;

std::vector<std::pair<int64_t, int64_t>> ReadCoverage(
    const std::filesystem::path& file) {
  std::ifstream stream(file);
  std::string line;
  if (!std::getline(stream, line)) return {};
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != "start_ns,end_ns") return {};
  std::vector<std::pair<int64_t, int64_t>> ranges;
  while (std::getline(stream, line)) {
    if (line.empty()) continue;
    std::istringstream row(line);
    int64_t start, end;
    char separator;
    if (!(row >> start >> separator >> end) || separator != ',' ||
        start > end || (!ranges.empty() && start <= ranges.back().second))
      return {};
    ranges.emplace_back(start, end);
  }
  return ranges;
}
}  // namespace
void RuntimeEvaluator::ReadPositions(const std::filesystem::path& file) {
  std::ifstream stream(file);
  if (!stream) throw std::runtime_error("无法打开 RTK 文件");
  coverage_.emplace();
  for (std::string line; std::getline(stream, line);) {
    std::istringstream row(line.substr(0, line.find('#')));
    if ((row >> std::ws).eof()) continue;
    TruthPose pose;
    long double seconds;
    if (!(row >> seconds >> pose.position.x() >> pose.position.y() >> pose.position.z()) ||
        !pose.position.allFinite() || !std::isfinite(seconds) || seconds < 0 ||
        seconds * 1.e9L >= std::numeric_limits<int64_t>::max())
      throw std::runtime_error("RTK 时间或位置格式错误");
    std::string token;
    int trailing = 0;
    while (row >> token) ++trailing;
    if (trailing != 0 && trailing != 4) throw std::runtime_error("RTK 应有 4 或 8 列");
    pose.timestamp = std::llround(seconds * 1.e9L);
    // The receiver heading is not a calibrated body orientation. Never
    // use it to synthesize a camera pose or a relative rotation metric.
    pose.rotation.setIdentity();
    if (!truth_.empty() && pose.timestamp <= truth_.back().timestamp)
      throw std::runtime_error("RTK 时间戳需要严格递增");
    if (truth_.empty() || pose.timestamp - truth_.back().timestamp > 150000000)
      coverage_->emplace_back(pose.timestamp, pose.timestamp);
    coverage_->back().second = pose.timestamp;
    truth_.push_back(pose);
  }
  if (truth_.size() < 2) throw std::runtime_error("RTK 不足两帧");
  status_ = "RTK 仅评估机体位置 · 假设天线与 IMU 同点";
}

RuntimeEvaluator::RuntimeEvaluator(const std::filesystem::path& dataset,
                                   const std::filesystem::path& rtk)
    : position_only_(!rtk.empty()) {
  const auto file = dataset / "state_groundtruth_estimate0/data.csv";
  if (!position_only_ && !std::filesystem::exists(file)) {
    status_ = "未找到参考真值；精度指标 N/A";
    return;
  }
  try {
    if (position_only_) {
      ReadPositions(rtk);
      return;
    }
    std::ifstream calibration(dataset / "cam0/sensor.yaml");
    const std::string text((std::istreambuf_iterator<char>(calibration)), {});
    const auto key = text.find("T_BS:");
    const auto begin = text.find('[', key), end = text.find(']', begin);
    if (key == std::string::npos || end == std::string::npos)
      throw std::runtime_error("缺少 T_BS 标定");
    auto array = text.substr(begin + 1, end - begin - 1);
    std::replace(array.begin(), array.end(), ',', ' ');
    std::istringstream values(array);
    Eigen::Matrix4d transform;
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 4; ++c)
        if (!(values >> transform(r, c)))
          throw std::runtime_error("T_BS 格式错误");
    body_rotation_ = transform.topLeftCorner<3, 3>();
    body_translation_ = transform.topRightCorner<3, 1>();
    std::ifstream stream(file);
    for (std::string line; std::getline(stream, line);) {
      if (line.empty() || line[0] == '#') continue;
      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream row(line);
      TruthPose pose;
      double w, x, y, z;
      if (!(row >> pose.timestamp >> pose.position.x() >> pose.position.y() >>
            pose.position.z() >> w >> x >> y >> z))
        throw std::runtime_error("真值行格式错误");
      pose.rotation = Eigen::Quaterniond(w, x, y, z);
      // Some EuRoC references (including MH_04) have small quaternion
      // norm errors. Normalize before interpolation, as in the CSV scorer.
      constexpr double kReferenceNormTolerance = 1e-3;
      if (!pose.position.allFinite() || !pose.rotation.coeffs().allFinite() ||
          std::abs(pose.rotation.norm() - 1) > kReferenceNormTolerance ||
          (!truth_.empty() && pose.timestamp <= truth_.back().timestamp))
        throw std::runtime_error("真值非有限、四元数无效或时间戳非递增");
      pose.rotation.normalize();
      truth_.push_back(pose);
    }
    if (truth_.size() < 2) throw std::runtime_error("真值不足两帧");
    if (std::filesystem::exists(dataset / "kitti.json")) {
      // This adapter has one reference pose per exposure. At ~103.6 ms
      // per frame no 2 s pair meets the EuRoC 1 ms tolerance. Match the
      // closest real exposure within half the median camera period.
      std::vector<int64_t> periods;
      for (size_t i = 1; i < truth_.size(); ++i)
        periods.push_back(truth_[i].timestamp - truth_[i - 1].timestamp);
      std::sort(periods.begin(), periods.end());
      const auto n = periods.size();
      rpe_tolerance_ns_ = (periods[(n - 1) / 2] + periods[n / 2] + 3) / 4;
    }
    const auto coverage = file.parent_path() / "coverage.csv";
    if (std::filesystem::exists(coverage)) coverage_ = ReadCoverage(coverage);
    status_ = "参考仅用于评价";
  } catch (const std::exception& error) {
    truth_.clear();
    status_ = std::string("真值不可用：") + error.what();
  }
}
std::optional<RuntimeEvaluator::TruthPose> RuntimeEvaluator::Interpolate(
    int64_t timestamp, Target target) const {
  if (truth_.empty() || timestamp < truth_.front().timestamp ||
      timestamp > truth_.back().timestamp)
    return std::nullopt;
  auto b = std::lower_bound(
      truth_.begin(), truth_.end(), timestamp,
      [](const TruthPose& p, int64_t t) { return p.timestamp < t; });
  TruthPose result = *b;
  if (b->timestamp != timestamp) {
    const auto a = b - 1;
    const double fraction =
        double(timestamp - a->timestamp) / (b->timestamp - a->timestamp);
    result.position = a->position + fraction * (b->position - a->position);
    result.rotation = a->rotation.slerp(fraction, b->rotation);
  }
  result.timestamp = timestamp;
  if (target == Target::kCamera) {
    result.position += result.rotation * body_translation_;
    result.rotation = result.rotation * Eigen::Quaterniond(body_rotation_);
  }
  return result;
}
RuntimeMetrics RuntimeEvaluator::Evaluate(
    const std::vector<RuntimePose>& estimates,
    bool restrict_to_reference_segments, bool scale_align, Target sensor) const {
  RuntimeMetrics result;
  result.truth_status = status_;
  if (position_only_) {
    if (sensor != Target::kBody) return result;
    restrict_to_reference_segments = true;
    scale_align = false;
  }
  if (!truth_.empty())
    result.truth_status += scale_align ? " · Sim3 对齐" : " · SE3 对齐";
  std::vector<RuntimePose> selected;
  std::vector<TruthPose> truth;
  const auto* coverage =
      restrict_to_reference_segments && coverage_ ? &*coverage_ : nullptr;
  std::vector<size_t> segments;
  size_t segment = 0;
  for (const auto& pose : estimates) {
    if (coverage) {
      while (segment < coverage->size() &&
             pose.timestamp > (*coverage)[segment].second)
        ++segment;
      if (segment == coverage->size()) break;
      if (pose.timestamp < (*coverage)[segment].first) continue;
    }
    const auto match = Interpolate(pose.timestamp, sensor);
    if (match) {
      selected.push_back(pose);
      truth.push_back(*match);
      if (coverage) segments.push_back(segment);
    }
  }
  result.covered = static_cast<int>(truth.size());
  struct Alignment {
    double scale = 1;
    Matrix3 rotation = Matrix3::Identity();
    Vector3 estimate_center = Vector3::Zero(), truth_center = Vector3::Zero();
  };
  const auto align = [&](size_t first, size_t end) {
    Alignment fit;
    const double count = static_cast<double>(end - first);
    for (size_t i = first; i < end; ++i) {
      fit.estimate_center += selected[i].pose.Center();
      fit.truth_center += truth[i].position;
    }
    fit.estimate_center /= count;
    fit.truth_center /= count;
    Matrix3 covariance = Matrix3::Zero();
    double source_variance = 0;
    for (size_t i = first; i < end; ++i) {
      const Vector3 a = selected[i].pose.Center() - fit.estimate_center;
      const Vector3 b = truth[i].position - fit.truth_center;
      covariance += a * b.transpose();
      source_variance += a.squaredNorm();
    }
    const Eigen::JacobiSVD<Matrix3> svd(
        covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Matrix3 sign = Matrix3::Identity();
    sign(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant();
    fit.rotation = svd.matrixV() * sign * svd.matrixU().transpose();
    if (scale_align && source_variance / count > 1e-12) {
      const double scale =
          svd.singularValues().dot(sign.diagonal()) / source_variance;
      if (scale > 0 && std::isfinite(scale)) fit.scale = scale;
    }
    return fit;
  };
  const bool have_alignment = truth.size() >= 3;
  const auto global = have_alignment ? align(0, truth.size()) : Alignment{};
  double translation_squared = 0, rotation_squared = 0;
  for (size_t i = 0; !position_only_ && i < selected.size(); ++i) {
    const auto target = selected[i].timestamp + kRpeIntervalNs;
    auto end = std::lower_bound(
        selected.begin(), selected.end(), target,
        [](const RuntimePose& p, int64_t t) { return p.timestamp < t; });
    if (end == selected.end()) --end;
    if (end != selected.begin() && std::abs((end - 1)->timestamp - target) <
                                       std::abs(end->timestamp - target))
      --end;
    const auto j = static_cast<size_t>(end - selected.begin());
    if (coverage && segments[i] != segments[j]) continue;
    if (j <= i || std::abs(end->timestamp - target) > rpe_tolerance_ns_)
      continue;
    const Matrix3 ra = selected[i].pose.rotation.transpose();
    const Matrix3 rb = selected[j].pose.rotation.transpose();
    const Matrix3 ga = truth[i].rotation.toRotationMatrix();
    const Matrix3 gb = truth[j].rotation.toRotationMatrix();
    const Vector3 de = ra.transpose() *
                       (selected[j].pose.Center() - selected[i].pose.Center());
    const Vector3 dg = ga.transpose() * (truth[j].position - truth[i].position);
    const double t = (global.scale * de - dg).norm() * 100;
    const double r = Eigen::AngleAxisd((ga.transpose() * gb).transpose() *
                                       (ra.transpose() * rb))
                         .angle() *
                     180 / std::acos(-1.0);
    const double seconds =
        (selected[j].timestamp - estimates.front().timestamp) * 1e-9;
    result.translation_errors.push_back({seconds, t});
    result.rotation_errors.push_back({seconds, r});
    translation_squared += t * t;
    rotation_squared += r * r;
    const double count = static_cast<double>(result.translation_errors.size());
    result.translation_rmse.push_back(
        {seconds, std::sqrt(translation_squared / count)});
    result.rotation_rmse.push_back(
        {seconds, std::sqrt(rotation_squared / count)});
  }
  result.pairs = static_cast<int>(result.translation_errors.size());
  if (result.pairs) {
    result.translation_cm = std::sqrt(translation_squared / result.pairs);
    result.rotation_deg = std::sqrt(rotation_squared / result.pairs);
  }
  if (!have_alignment) return result;
  double ate_squared = 0;
  for (size_t first = 0; first < truth.size();) {
    size_t end = first + 1;
    while (end < truth.size() && (!coverage || segments[end] == segments[first]))
      ++end;
    const bool local = !position_only_ && coverage && end - first >= 3 &&
                       (first != 0 || end != truth.size());
    const auto display = local ? align(first, end) : global;
    result.truth_segment_starts.push_back(first);
    for (size_t i = first; i < end; ++i) {
      ate_squared +=
          (global.scale * global.rotation *
               (selected[i].pose.Center() - global.estimate_center) -
           (truth[i].position - global.truth_center)).squaredNorm();
      result.truth.push_back(display.estimate_center +
          display.rotation.transpose() * (truth[i].position - display.truth_center) /
              display.scale);
    }
    first = end;
  }
  if (!position_only_ && result.truth_segment_starts.size() > 1)
    result.truth_status += " · 参考线分段对齐，误差全局对齐";
  result.ate_cm = std::sqrt(ate_squared / truth.size()) * 100;
  result.ate_valid = true;
  return result;
}
}  // namespace keyframe
