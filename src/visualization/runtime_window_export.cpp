#include <QFileDialog>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <algorithm>
#include <filesystem>

#include "tiger_vslam/long_term_map.h"
#include "tiger_vslam/map_export.h"
#include "tiger_vslam/runtime_window.h"
namespace keyframe {
struct MapSaveState {
  std::mutex mutex;
  bool running = false;
  bool finished = false;
  bool success = false;
  std::string message;
};
RuntimeWindow::~RuntimeWindow() {
  if (save_thread_.joinable()) save_thread_.join();
}

bool RuntimeWindow::ChooseSaveDirectory() {
  if (!save_directory_.empty()) return true;
  const QString path = QFileDialog::getExistingDirectory(
      this, "选择保存目录", QString::fromStdString(save_directory_));
  if (path.isEmpty()) return false;
  save_directory_ = path.toStdString();
  save_status_->setText(QString("保存目录：%1").arg(path));
  return true;
}

void RuntimeWindow::UpdateSaveState() {
  const auto state = controller_.State();
  const bool has_map = controller_.CurrentMap() != nullptr;
  bool running = false;
  bool finished = false;
  bool success = false;
  std::string message;
  if (save_state_) {
    std::lock_guard<std::mutex> lock(save_state_->mutex);
    running = save_state_->running;
    finished = save_state_->finished;
    success = save_state_->success;
    message = save_state_->message;
  }
  if (running) {
    save_status_->setText(
        QString("保存中：%1").arg(QString::fromStdString(save_directory_)));
  } else if (finished) {
    save_status_->setText(QString("%1：%2")
                              .arg(success ? "保存完成" : "保存失败")
                              .arg(QString::fromStdString(message)));
  }
  const bool can_capture = controller_.CanCaptureCurrentMap();
  const bool can_save =
      !running && (has_map || can_capture) && (state.finished || can_capture);
  save_poses_->setEnabled(can_save);
  const bool raw = controller_.imageMode() == StereoImageMode::kRawModel;
  const bool mono = controller_.monocular();
  save_map_->setEnabled(can_save && !raw && !mono);
  if (mono)
    save_map_->setToolTip("单目模式可保存位姿和点云，描述子地图暂未接入。");
  else if (raw)
    save_map_->setToolTip("原始图像模式不支持描述子地图；可保存位姿和点云。");
}

void RuntimeWindow::SavePosesCloud() {
  if (save_state_ && save_state_->running) return;
  const auto state = controller_.State();
  if (!state.finished && !controller_.CanCaptureCurrentMap()) {
    save_status_->setText("保存位姿/点云：需要暂停在帧边界或完整运行结束");
    return;
  }
  if (!ChooseSaveDirectory()) return;
  const auto directory = std::filesystem::path(save_directory_);
  if ((std::filesystem::exists(directory / "poses.tum") ||
       std::filesystem::exists(directory / "points.pcd")) &&
      QMessageBox::question(this, "覆盖文件",
                            "目标目录已有 poses.tum 或 points.pcd，覆盖？") !=
          QMessageBox::Yes)
    return;
  try {
    const auto bundle = controller_.CanCaptureCurrentMap()
                            ? controller_.RequestCurrentMap()
                            : controller_.CurrentMap();
    if (!bundle) throw std::runtime_error("当前地图快照不可用");
    SavePosesAndCloud(*bundle, directory);
    save_status_->setText("已保存 poses.tum 和 points.pcd 到 " +
                          QString::fromStdString(save_directory_));
  } catch (const std::exception& error) {
    save_status_->setText(QString("保存失败：%1").arg(error.what()));
  }
}

void RuntimeWindow::SaveDescriptorMap() {
  if (controller_.monocular()) return;
  if (controller_.imageMode() == StereoImageMode::kRawModel) {
    save_status_->setText("原始图像模式不支持描述子地图；可保存位姿和点云。");
    return;
  }
  if (save_state_ && save_state_->running) return;
  const auto state = controller_.State();
  if (!state.finished && !controller_.CanCaptureCurrentMap()) {
    save_status_->setText("保存描述子地图：需要暂停在帧边界或完整运行结束");
    return;
  }
  if (!ChooseSaveDirectory()) return;
  const auto directory = std::filesystem::path(save_directory_);
  std::shared_ptr<const MapBundle> bundle;
  try {
    bundle = controller_.CanCaptureCurrentMap()
                 ? controller_.RequestCurrentMap()
                 : controller_.CurrentMap();
  } catch (const std::exception& error) {
    save_status_->setText(QString("保存失败：%1").arg(error.what()));
    return;
  }
  if (!bundle) {
    save_status_->setText("保存描述子地图：当前地图快照不可用");
    return;
  }
  const std::vector<std::filesystem::path> files = {
      directory / "poses.tum", directory / "points.pcd",
      directory / "keyframes.bin", directory / "bow.bin",
      directory / "meta.json"};
  const bool exists = std::any_of(
      files.begin(), files.end(),
      [](const auto& file) { return std::filesystem::exists(file); });
  if (exists &&
      QMessageBox::question(this, "覆盖文件", "目标目录已有地图文件，覆盖？") !=
          QMessageBox::Yes)
    return;
  if (save_thread_.joinable()) save_thread_.join();
  save_state_ = std::make_shared<MapSaveState>();
  save_state_->running = true;
  const auto save_shared = save_state_;
  save_thread_ = std::thread([bundle, directory, save_shared] {
    try {
      const auto bow = ComputeMapBow(*bundle);
      keyframe::SaveDescriptorMap(*bundle, bow, directory);
      keyframe::LongTermMapWriter::Save(directory / "long_term_map.bin",
                                        bundle->namespace_id, *bundle);
      std::lock_guard<std::mutex> lock(save_shared->mutex);
      save_shared->success = true;
      save_shared->message = directory.string();
    } catch (const std::exception& error) {
      std::lock_guard<std::mutex> lock(save_shared->mutex);
      save_shared->success = false;
      save_shared->message = error.what();
    }
    std::lock_guard<std::mutex> lock(save_shared->mutex);
    save_shared->running = false;
    save_shared->finished = true;
  });
  save_status_->setText("保存中：正在生成描述子与 BoW...");
}

}  // namespace keyframe
