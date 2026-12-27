#ifndef TIGER_VSLAM_RUNTIME_WINDOW_H_
#define TIGER_VSLAM_RUNTIME_WINDOW_H_
#include <QElapsedTimer>
#include <QWidget>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "tiger_vslam/runtime_controller.h"
#include "tiger_vslam/runtime_resources.h"
class QLabel;
class QProgressBar;
class QPushButton;
namespace keyframe {
struct MapSaveState;
struct RuntimeSnapshot;
class FeatureView;
class TrajectoryView;
class MetricPlot;
class MetricBar;
class LoopView;
class LoopMatchView;
class RuntimeWindow : public QWidget {
 public:
  explicit RuntimeWindow(RuntimeController& controller,
                         const std::string& gnss_map = "auto");
  ~RuntimeWindow() override;
  void Refresh();

 private:
  void RecordPaint(const RuntimeSnapshot& snapshot, double paint_ms);
  RuntimeController& controller_;
  FeatureView *features_, *stereo_;
  TrajectoryView* trajectory_;
  MetricPlot *translation_, *times_, *ate_;
  MetricBar *speed_bar_, *displacement_bar_, *rotation_bar_;
  LoopView* loop_view_;
  LoopMatchView* loop_match_view_;
  QLabel *status_, *statistics_, *performance_, *phase_;
  QLabel *pose_, *orientation_, *motion_, *localization_, *tracking_;
  QLabel *gnss_ = nullptr, *enu_ = nullptr, *gnss_input_ = nullptr;
  QLabel *frame_, *map_counts_, *resources_;
  QLabel *translation_rmse_, *final_loop_comparison_;
  QLabel *pose_support_, *pose_residuals_, *backend_tasks_, *backend_wait_;
  ProcessResourceSampler resource_sampler_;
  QProgressBar* progress_;
  QPushButton *run_, *pause_, *step_, *save_poses_, *save_map_;
  QLabel* save_status_;
  std::string save_directory_;
  std::shared_ptr<MapSaveState> save_state_;
  std::thread save_thread_;
  void UpdateSaveState();
  void UpdateDiagnostics(const RuntimeSnapshot* snapshot);
  bool ChooseSaveDirectory();
  void SavePosesCloud();
  void SaveDescriptorMap();
  std::shared_ptr<const RuntimeSnapshot> displayed_;
  QElapsedTimer render_clock_, preview_clock_;
  int renders_ = 0, painted_generation_ = -1, painted_frame_ = -1;
  double render_fps_ = 0, display_age_ms_ = 0;
  std::chrono::steady_clock::time_point last_paint_{};
  std::ofstream display_timing_;
};
int RunStereoWindow(int argc, char** argv, const std::filesystem::path& dataset,
                    const std::filesystem::path& output,
                    const StereoConfig& config,
                    std::shared_ptr<const StereoSequence> sequence = {},
                    LogLevel log_level = LogLevel::kInfo,
                    int pose_every = kDefaultPoseInterval,
                    bool autoplay = false, bool exit_on_finish = false,
                    const std::string& gnss_map = "auto",
                    const std::filesystem::path& rtk_reference = {});
}  // namespace keyframe
#endif
