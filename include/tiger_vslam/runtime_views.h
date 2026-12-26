#ifndef TIGER_VSLAM_RUNTIME_VIEWS_H_
#define TIGER_VSLAM_RUNTIME_VIEWS_H_
#include <QColor>
#include <QImage>
#include <QPoint>
#include <QWidget>
#include <deque>
#include <utility>
#include <vector>

#include "tiger_vslam/runtime_data.h"
class QCheckBox;
class QPushButton;
namespace keyframe {
struct ImuOdometrySample;
struct RuntimeLoopSegment {
  Vector3 reference = Vector3::Zero();
  Vector3 current = Vector3::Zero();
};
std::vector<RuntimeLoopSegment> ResolveLoopSegments(
    const std::vector<RuntimePose>& trajectory,
    const std::vector<std::pair<int, int>>& edges,
    const std::vector<RuntimeGlobalPoint>* global = nullptr);
struct RuntimeAssociationSegment {
  Vector3 from, to;
  int shared = 0;
};
std::vector<RuntimeAssociationSegment> ResolveAssociationSegments(
    const std::vector<RuntimePose>& trajectory,
    const std::vector<RuntimeAssociationEdge>& edges,
    const std::vector<RuntimeGlobalPoint>* global = nullptr);
QColor AgeColor(double seconds, double maximum);
class FeatureView : public QWidget {
 public:
  explicit FeatureView(bool stereo, QWidget* parent = nullptr);
  void SetSnapshot(std::shared_ptr<const RuntimeSnapshot> snapshot);
  void SetAgeMaximum(double seconds);
  void SetTailsVisible(bool visible);
  using PaintObserver = std::function<void(const RuntimeSnapshot&, double)>;
  void SetPaintObserver(PaintObserver observer) { painted_ = std::move(observer); }

 protected:
  void paintEvent(QPaintEvent*) override;

 private:
  bool stereo_;
  bool tails_visible_ = true;
  double maximum_ = 5;
  PaintObserver painted_;
  std::shared_ptr<const RuntimeSnapshot> snapshot_;
};
struct GroundMapOptions {
  std::filesystem::path local_file;
  bool online = false;
};
class GroundMapLayer;
class TrajectoryView : public QWidget {
 public:
  explicit TrajectoryView(QWidget* parent = nullptr, bool imu = false,
                          std::optional<GroundMapOptions> ground = std::nullopt);
  void AppendImu(const std::vector<ImuOdometrySample>& samples, int generation,
                 bool paused = false, bool finished = false);
  void SetImuVisible(bool visible);
  void SetSnapshot(std::shared_ptr<const RuntimeSnapshot> snapshot);
  void Fit();
  void SetFollow(bool enabled);
  void SetMapVisible(bool visible);
  void SetTruthVisible(bool visible);
  void SetBeforeVisible(bool visible);
  void SetAfterVisible(bool visible);
  void SetLoopEdgesVisible(bool visible);
  void SetAssociationsVisible(bool visible);

 protected:
  void paintEvent(QPaintEvent*) override;
  void mousePressEvent(QMouseEvent* event) override;
  void mouseMoveEvent(QMouseEvent* event) override;
  void mouseDoubleClickEvent(QMouseEvent*) override;
  void wheelEvent(QWheelEvent* event) override;

 private:
  struct ImuPoint {
    int reference;
    CameraPose reference_from_body;
    uint64_t segment;
    bool inertial_only;
    CameraPose odom_from_body;
  };
  std::deque<ImuPoint> imu_points_;
  std::deque<int64_t> imu_arrivals_;
  QString imu_label_;
  int imu_generation_ = -1;
  bool imu_visible_;
  enum class ViewMode { kFit, kFollow, kManual };
  QRect SceneRect() const;
  void FitBounds();
  void UpdateViewport();
  bool GlobalScene() const;
  void SetGroundVisible(bool visible);
  void SetGlobalVisible(bool visible);
  void SetGnssVisible(bool visible);
  void SetKeyframesVisible(bool visible);
  void SetRigMagnified(bool enabled);
  void UpdateRigControl();
  GroundMapLayer* ground_ = nullptr;
  bool ground_visible_ = true, global_visible_ = true, keyframes_visible_ = true;
  bool gnss_visible_ = false;
  QCheckBox* gnss_control_ = nullptr;
  bool magnify_rig_ = true;
  QCheckBox* magnify_control_ = nullptr;
  QPushButton* fit_button_;
  QWidget* layers_;
  QCheckBox *follow_control_, *before_control_, *after_control_;
  std::shared_ptr<const RuntimeSnapshot> snapshot_;
  Vector3 center_ = Vector3::Zero();
  Matrix3 live_from_world_ = Matrix3::Identity();
  double yaw_ = -.4, pitch_ = -.9, scale_ = 25;
  ViewMode view_mode_ = ViewMode::kFit;
  bool map_ = true, truth_ = true;
  bool before_ = true, after_ = true;
  bool loop_edges_visible_ = false;
  bool associations_visible_ = true;
  QPoint mouse_;
  QPointF pan_;
};
class MetricPlot : public QWidget {
 public:
  MetricPlot(QString title, QString unit, double threshold = 0,
             QWidget* parent = nullptr);
  void SetSamples(const std::vector<PlotSample>& samples);
  void SetRmseSamples(const std::vector<PlotSample>& samples);
  // Optional second series with its own unit, scale, color and threshold.
  void SetSecondarySeries(const std::vector<PlotSample>& samples,
                          const std::vector<PlotSample>& rmse, QString unit,
                          QColor color, double threshold = 0);

 protected:
  void paintEvent(QPaintEvent*) override;

 private:
  QString title_, unit_;
  double threshold_;
  std::vector<PlotSample> samples_, rmse_;
  bool secondary_ = false;
  QString secondary_unit_;
  QColor secondary_color_ = QColor("#e49362");
  double secondary_threshold_ = 0;
  std::vector<PlotSample> secondary_samples_, secondary_rmse_;
};
// Compact gauge for one scalar: label, exact value and a proportional bar.
class MetricBar : public QWidget {
 public:
  MetricBar(QString name, QString unit, QColor color,
            QWidget* parent = nullptr);
  void SetValue(double value, double maximum, bool valid);

 protected:
  void paintEvent(QPaintEvent*) override;

 private:
  QString name_, unit_;
  QColor color_;
  double value_ = 0, maximum_ = 1;
  bool valid_ = false;
};
// Recent loop-closure candidates as a compact timeline plus latest metrics.
class LoopView : public QWidget {
 public:
  explicit LoopView(QWidget* parent = nullptr);
  void SetSnapshot(std::shared_ptr<const RuntimeSnapshot> snapshot);

 protected:
  void paintEvent(QPaintEvent*) override;

 private:
  std::shared_ptr<const RuntimeSnapshot> snapshot_;
};
// Verified loop inlier correspondences between the reference and current
// left images.
class LoopMatchView : public QWidget {
 public:
  explicit LoopMatchView(QWidget* parent = nullptr);
  void SetSnapshot(std::shared_ptr<const RuntimeSnapshot> snapshot);

 protected:
  void paintEvent(QPaintEvent*) override;

 private:
  QImage reference_, current_;
  std::vector<LoopMatchPixel> matches_;
  int reference_frame_ = -1, current_frame_ = -1;
  bool valid_ = false;
};
}  // namespace keyframe
#endif
