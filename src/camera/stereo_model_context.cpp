#include "tiger_vslam/stereo_model_context.h"

#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>

#include "tiger_vslam/sha256.h"
namespace keyframe {
namespace {
void Validate(const Eigen::Matrix4d& t) {
  if (!t.allFinite() ||
      !t.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-9) ||
      !(t.topLeftCorner<3, 3>().transpose() * t.topLeftCorner<3, 3>())
           .isApprox(Eigen::Matrix3d::Identity(), 1e-8) ||
      std::abs(t.topLeftCorner<3, 3>().determinant() - 1) > 1e-8)
    throw std::runtime_error("Invalid camera SE3");
}
CameraCalibration Legacy(const Camera& c, int w, int h) {
  return {CameraProjection::kPinhole, w, h, {c.fx, c.fy, c.cx, c.cy}, {}};
}
Eigen::Matrix4d Right(const Camera& c) {
  Eigen::Matrix4d t = Eigen::Matrix4d::Identity();
  t(0, 3) = c.baseline;
  return t;
}
void RecordCamera(std::ostream& out, const CameraCalibration& c) {
  out << static_cast<int>(c.projection) << ' ' << c.width << ' ' << c.height
      << ' ';
  for (double v : c.intrinsics) out << (v == 0 ? 0 : v) << ' ';
  out << c.distortion.size() << ' ';
  for (double v : c.distortion) out << (v == 0 ? 0 : v) << ' ';
}
}  // namespace
StereoModelContext::StereoModelContext(const CameraCalibration& l,
                                       const CameraCalibration& r,
                                       const Eigen::Matrix4d& bl,
                                       const Eigen::Matrix4d& br)
    : StereoModelContext(MakeCameraModel(l), MakeCameraModel(r), bl, br) {}
StereoModelContext::StereoModelContext(std::shared_ptr<const CameraModel> left,
                                       std::shared_ptr<const CameraModel> right,
                                       const Eigen::Matrix4d& bl,
                                       const Eigen::Matrix4d& br)
    : StereoModelContext(std::move(left), std::move(right), bl, br, false) {}
StereoModelContext::StereoModelContext(const CameraCalibration& camera,
                                       const Eigen::Matrix4d& body)
    : StereoModelContext(MakeCameraModel(camera), MakeCameraModel(camera),
                         body, body, true) {}
StereoModelContext::StereoModelContext(std::shared_ptr<const CameraModel> left,
                                       std::shared_ptr<const CameraModel> right,
                                       const Eigen::Matrix4d& bl,
                                       const Eigen::Matrix4d& br,
                                       bool monocular)
    : width_(left ? left->width() : 0),
      height_(left ? left->height() : 0),
      body_from_left_(bl),
      body_from_right_(br) {
  Validate(bl);
  Validate(br);
  if (!left || !right)
    throw std::invalid_argument("Stereo context requires camera models");
  const auto l = left->calibration(), r = right->calibration();
  // Validate metadata before indexing intrinsics, even for external models.
  (void)MakeCameraModel(l);
  (void)MakeCameraModel(r);
  if (left->width() != l.width || left->height() != l.height ||
      right->width() != r.width || right->height() != r.height)
    throw std::invalid_argument("Camera dimensions differ from calibration");
  if (l.width != r.width || l.height != r.height)
    throw std::runtime_error("Stereo image sizes differ");
  Eigen::Matrix4d rl = Eigen::Matrix4d::Identity();
  if (!monocular) rl = br.inverse() * bl;
  rig_ = std::make_shared<StereoCameraRig>(std::move(left), std::move(right),
                                           rl.topLeftCorner<3, 3>(),
                                           rl.topRightCorner<3, 1>(), monocular);
  camera_ = {l.intrinsics[0], l.intrinsics[1], l.intrinsics[2], l.intrinsics[3],
             rig_->baseline()};
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(17)
      << (monocular ? "mono-geometry-v1 " : "stereo-geometry-v1 ");
  RecordCamera(out, rig_->left().calibration());
  RecordCamera(out, rig_->right().calibration());
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) out << (bl(i, j) == 0 ? 0 : bl(i, j)) << ' ';
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) out << (br(i, j) == 0 ? 0 : br(i, j)) << ' ';
  const auto l_cal = rig_->left().calibration(),
             r_cal = rig_->right().calibration();
  legacy_compatible_ =
      l_cal.projection == CameraProjection::kPinhole &&
      r_cal.projection == CameraProjection::kPinhole &&
      l_cal.intrinsics == r_cal.intrinsics &&
      rig_->rotation().isApprox(Eigen::Matrix3d::Identity(), 1e-9) &&
      std::abs(rig_->translation().y()) < 1e-9 &&
      std::abs(rig_->translation().z()) < 1e-9 && rig_->translation().x() < 0;
  canonical_ = out.str();
  fingerprint_ = Sha256Bytes(canonical_);
}
StereoModelContext::StereoModelContext(const Camera& c, int w, int h)
    : StereoModelContext(Legacy(c, w, h), Legacy(c, w, h),
                         Eigen::Matrix4d::Identity(), Right(c)) {}

std::shared_ptr<const StereoModelContext>
StereoModelContext::FromCanonicalRecord(const std::string& record) {
  if (record.size() > 65536)
    throw std::runtime_error("Camera record too large");
  std::istringstream in(record);
  in.imbue(std::locale::classic());
  std::string version;
  if (!(in >> version) ||
      (version != "stereo-geometry-v1" && version != "mono-geometry-v1"))
    throw std::runtime_error("Unknown camera record version");
  auto camera = [&]() {
    CameraCalibration c;
    int projection;
    size_t count;
    if (!(in >> projection >> c.width >> c.height) || projection < 0 ||
        projection > 2)
      throw std::runtime_error("Invalid camera record");
    c.projection = static_cast<CameraProjection>(projection);
    c.intrinsics.resize(4);
    for (auto& v : c.intrinsics)
      if (!(in >> v)) throw std::runtime_error("Truncated camera record");
    if (!(in >> count) || count > 4)
      throw std::runtime_error("Invalid distortion size");
    c.distortion.resize(count);
    for (auto& v : c.distortion)
      if (!(in >> v)) throw std::runtime_error("Truncated distortion record");
    return c;
  };
  auto left = camera(), right = camera();
  Eigen::Matrix4d bl, br;
  for (auto* matrix : {&bl, &br})
    for (int row = 0; row < 4; ++row)
      for (int col = 0; col < 4; ++col)
        if (!(in >> (*matrix)(row, col)))
          throw std::runtime_error("Truncated rig record");
  in >> std::ws;
  if (!in.eof()) throw std::runtime_error("Trailing camera record data");
  auto result = version == "mono-geometry-v1"
                    ? std::make_shared<StereoModelContext>(left, bl)
                    : std::make_shared<StereoModelContext>(left, right, bl, br);
  if (result->canonicalRecord() != record)
    throw std::runtime_error("Noncanonical camera record");
  return result;
}
}  // namespace keyframe
