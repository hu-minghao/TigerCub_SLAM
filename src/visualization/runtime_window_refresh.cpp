#include <QLabel>
#include <QProgressBar>
#include <QPushButton>
#include <QStyle>
#include <QVariant>
#include <algorithm>
#include <cmath>

#include "tiger_vslam/runtime_views.h"
#include "tiger_vslam/runtime_window.h"
namespace keyframe {
namespace {
void ShowGnssInput(QLabel* label, const RuntimeSnapshot* snapshot) {
  if (!snapshot || !snapshot->gnss_input) {
    label->setText("原始 GNSS　等待接收机数据");
    label->setToolTip({});
    return;
  }
  const auto& input = *snapshot->gnss_input;
  const auto& epoch = input.epoch;
  const double age = (snapshot->timestamp - input.image_timestamp_ns) * 1.e-9;
  const auto freshness = QString("%1%2 s")
      .arg(age > input.coast_after_s ? "已中断 " : "距今 ").arg(age, 0, 'f', 1);
  auto details = QString("接收机时刻 %1 ns\n图像时钟 %2 ns\n")
                     .arg(epoch.timestamp_ns).arg(input.image_timestamp_ns);
  if (epoch.fix) {
    const auto& fix = *epoch.fix;
    const auto number = [](double x) {
      return std::isfinite(x) && x > 0. ? QString::number(x, 'f', 2) : QString("—");
    };
    const auto sigma = QString("σ E / N / U　%1 / %2 / %3 m")
                           .arg(number(fix.sigma_enu_m.x()), number(fix.sigma_enu_m.y()),
                                number(fix.sigma_enu_m.z()));
    const QString state = input.has_position ? "有效定位" : "无效定位";
    if (input.quality) {
      const auto& q = *input.quality;
      const auto accuracy = q.position_accuracy_m > 0.
                                ? QString::number(q.position_accuracy_m, 'f', 3) : QString("—");
      label->setText(QString("原始 GNSS　%1 星 · %2\n%3 · 接收机精度 %4 m")
                         .arg(q.satellites).arg(freshness, state, accuracy));
      details += QString("导航状态 %1　位置模式 %2\n")
                     .arg(q.navigation_status).arg(q.position_mode);
    } else {
      label->setText(QString("原始 GNSS　%1 · %2\n%3").arg(state, freshness, sigma));
    }
    details += QString("定位状态 %1\n").arg(fix.status);
    if (input.has_position)
      details += QString("纬度 %1°  经度 %2°  椭球高 %3 m\n")
                     .arg(fix.geodetic.x(), 0, 'f', 7).arg(fix.geodetic.y(), 0, 'f', 7)
                     .arg(fix.geodetic.z(), 0, 'f', 2);
    details += "融合输入 " + sigma + "\n";
    details += "接收机报告的精度与融合使用的标准差可能不同。有效位置解仍可能被后端拒绝。"
               "\nKITTI 的位置解来自 OXTS GNSS/INS。";
  } else {
    double cn0 = 0.;
    int count = 0;
    for (const auto& signal : epoch.satellites) {
      if (std::isfinite(signal.cn0_dbhz) && signal.cn0_dbhz > 0.) {
        cn0 += signal.cn0_dbhz;
        ++count;
      }
      details += QString("%1　%2 dB-Hz　%3 m　%4 Hz\n")
                     .arg(QString::fromStdString(signal.satellite).toHtmlEscaped())
                     .arg(signal.cn0_dbhz, 0, 'f', 1)
                     .arg(signal.pseudorange_m, 0, 'f', 2)
                     .arg(signal.doppler_hz, 0, 'f', 2);
    }
    label->setText(QString("原始 GNSS　%1 星 · %2\n平均载噪比　%3 dB-Hz")
                       .arg(epoch.satellites.size()).arg(freshness)
                       .arg(count ? QString::number(cn0 / count, 'f', 1) : QString("—")));
    details += "逐星观测依次为载噪比、伪距和多普勒。输入没有独立位置轨迹。";
  }
  label->setToolTip(details);
}

QString TrackingName(TrackingState state) {
  switch (state) {
    case TrackingState::kInitializing:
      return "初始化";
    case TrackingState::kTracking:
      return "追踪";
    case TrackingState::kDegraded:
      return "降级";
    case TrackingState::kLost:
      return "丢失";
  }
  return "—";
}
QString TrackingBadge(const RuntimeSnapshot& s) {
  if (s.relocalized) return "重定位";
  if (s.tracking_state == TrackingState::kDegraded) {
    if (s.tracking_reason == "tracking budget truncated") return "降级 · 限额";
    if (s.tracking_reason == "frontend soft deadline exceeded") return "降级 · 超时";
    if (s.tracking_reason == "IMU prediction without visual support") return "纯惯性推算";
    if (s.tracking_reason == "IMU prediction with sparse visual support") return "降级 · 弱视觉";
  }
  return TrackingName(s.tracking_state);
}
QString Drift(const RuntimeSnapshot& s) {
  if (!s.online_pose) return "—";
  if (s.online_pose->vi_map) {
    const auto& odom = s.online_pose->odom_from_body;
    const auto global = s.online_pose->vi_map->Global(odom);
    return QString("%1 m / %2°")
        .arg((global.translation - odom.translation).norm(), 0, 'f', 3)
        .arg(Eigen::AngleAxisd(global.rotation * odom.rotation.transpose()).angle() *
             180 / std::acos(-1.0), 0, 'f', 2);
  }
  const auto& drift = s.online_pose->map_from_odom;
  const double degrees = std::abs(Eigen::AngleAxisd(drift.rotation).angle()) *
                         180 / std::acos(-1.0);
  return QString("%1 %2 / %3°")
      .arg(drift.translation.norm(), 0, 'f', 3)
      .arg(s.relative_scale && !s.global_pose ? "地图单位" : "m")
      .arg(degrees, 0, 'f', 2);
}
const char* TrackingTone(const RuntimeSnapshot& s) {
  if (s.relocalized) return "warning";
  switch (s.tracking_state) {
    case TrackingState::kTracking:
      return "good";
    case TrackingState::kDegraded:
      return "warning";
    case TrackingState::kLost:
      return "error";
    case TrackingState::kInitializing:
      return "";
  }
  return "";
}
void SetBadge(QLabel* label, const QString& text, const QString& tone = {}) {
  if (label->text() != text) label->setText(text);
  if (label->property("tone").toString() == tone) return;
  label->setProperty("tone", tone);
  label->style()->unpolish(label);
  label->style()->polish(label);
  label->update();
}
QString Coordinates(const Vector3& values, int precision) {
  return QString("%1 %2 %3")
      .arg(values.x(), 0, 'f', precision)
      .arg(values.y(), 0, 'f', precision)
      .arg(values.z(), 0, 'f', precision);
}
QString LocalizationDetails(const RuntimeSnapshot& s) {
  QString text = QString("状态：%1").arg(TrackingName(s.tracking_state));
  if (!s.tracking_reason.empty())
    text += "\n原因：" + QString::fromStdString(s.tracking_reason);
  const auto& quality = s.tracking_quality;
  if (quality.inlier_ratio)
    text += QString("\n内点率 %1%").arg(*quality.inlier_ratio * 100, 0, 'f', 1);
  if (quality.normalized_rmse)
    text +=
        QString(" · 归一化 RMSE %1").arg(*quality.normalized_rmse, 0, 'f', 3);
  if (quality.mahalanobis_p95)
    text += QString("\nMahalanobis p95 %1")
                .arg(*quality.mahalanobis_p95, 0, 'f', 2);
  if (s.online_pose) {
    text +=
        QString("\n会话 %1 · 地图修订 %2 · 几何版本 %3 · epoch %4")
            .arg(static_cast<qulonglong>(s.online_pose->session))
            .arg(static_cast<qulonglong>(s.online_pose->map_revision))
            .arg(static_cast<qulonglong>(s.online_pose->geometry_generation))
            .arg(static_cast<qulonglong>(s.online_pose->global_epoch));
  }
  text += QString(
              "\n共视边由关键帧共享地图点构成，最多显示 %1 个关键帧；"
              "当前关联表示最新帧观测命中的关键帧。")
              .arg(s.associations.keyframe_nodes);
  return text;
}
QString PhaseName(const RuntimeSnapshot& s) {
  if (s.phase == "vi_map")
    return QString("正在校验和保存先验地图 · %1 / %2").arg(s.stage_progress).arg(s.stage_total);
  if (s.phase == "final_loop_detection")
    return QString("收尾回环补检 · %1 / %2")
        .arg(s.stage_progress)
        .arg(s.stage_total);
  if (s.phase == "final_loop_optimization") return "全局位姿与地图点联合优化";
  if (s.phase == "photometric_ba")
    return QString("光度 BA · 迭代 %1 / %2")
        .arg(s.stage_progress)
        .arg(s.stage_total);
  if (s.phase == "inertial_ba")
    return QString("惯性优化 · 迭代 %1 / %2")
        .arg(s.stage_progress)
        .arg(s.stage_total);
  if (s.phase == "refining")
    return QString("精化 %1 / %2").arg(s.stage_progress).arg(s.stage_total);
  if (s.final) return "最终结果";
  return "当前估计";
}
QString Value(double value, bool valid, const QString& unit,
              int precision = 3) {
  return valid ? QString::number(value, 'f', precision) + " " + unit : "N/A";
}
QString ComparisonRow(const QString& name, const std::optional<double>& before,
                      const std::optional<double>& after) {
  const auto format = [](const std::optional<double>& value) {
    return value ? QString::number(*value, 'f', 3) : QString("—");
  };
  QString change = "—";
  const char* color = "#8fa6c0";
  if (before && after) {
    const double difference = *after - *before;
    if (std::abs(difference) < .0005) {
      change = "0.000";
    } else {
      change =
          (difference > 0 ? "+" : "") + QString::number(difference, 'f', 3);
      color = difference > 0 ? "#ff6b6b" : "#2ee6df";
    }
  }
  return QString(
             "<tr><td>%1</td><td align='right'>%2</td><td align='right'>%3</td>"
             "<td align='right'><span style='color:%4'>%5</span></td></tr>")
      .arg(name, format(before), format(after), color, change);
}
QString FinalLoopText(const RuntimeSnapshot& s) {
  const auto& comparison = s.final_loop_comparison;
  switch (comparison.status) {
    case FinalLoopStatus::kPending:
      if (s.phase == "final_loop_detection") return "正在补检";
      if (s.phase == "final_loop_optimization") return "正在优化";
      return "待收尾补检";
    case FinalLoopStatus::kUnavailable:
      return "本次运行未执行收尾补检";
    case FinalLoopStatus::kNoNewLoop:
      return "补检未发现新回环";
    case FinalLoopStatus::kRejected:
      return "补检发现新回环，优化未提交";
    case FinalLoopStatus::kCommitted:
      break;
  }
  const auto& before = comparison.before;
  const auto& after = comparison.after;
  if (!before.ate_cm && !after.ate_cm && !before.translation_cm &&
      !after.translation_cm)
    return "优化已提交 · 无可用真值";
  return "<table width='100%' cellspacing='3'><tr><td></td>"
         "<td align='right'>优化前</td><td align='right'>优化后</td>"
         "<td align='right'>变化</td></tr>" +
         ComparisonRow("ATE (cm)", before.ate_cm, after.ate_cm) +
         ComparisonRow("平移 RPE (cm)", before.translation_cm,
                       after.translation_cm) +
         ComparisonRow("旋转 RPE (°)", before.rotation_deg,
                       after.rotation_deg) +
         "</table>";
}
}  // namespace
void RuntimeWindow::UpdateDiagnostics(const RuntimeSnapshot* snapshot) {
  const QString support_help =
      "位姿求解前观测的保留率 / 左图 4×4 网格中有观测的覆盖率。";
  const QString backend_help =
      "跟踪前采集的局部 BA 负载，后台模式依次为排队、运行、结果待应用。";
  if (!snapshot) {
    for (auto* label :
         {pose_support_, pose_residuals_, backend_tasks_, backend_wait_})
      label->setText("—");
    pose_support_->setToolTip(support_help);
    backend_tasks_->setToolTip(backend_help);
    return;
  }
  const auto& quality = snapshot->tracking_quality;
  const auto percent = [](double fraction) {
    return QString::number(fraction * 100, 'f', 1) + "%";
  };
  const auto format_residual = [](const std::optional<double>& value) {
    return value ? QString::number(*value, 'f', 3) : QString("—");
  };
  pose_support_->setText(QString("%1 / %2").arg(
      quality.inlier_ratio ? percent(*quality.inlier_ratio) : "—",
      quality.final_observations > 0 ? percent(quality.image_coverage) : "—"));
  pose_support_->setToolTip(support_help +
                            QString("\n保留 %1/%2，覆盖 %3/16 格。")
                                .arg(quality.retained_input_observations)
                                .arg(quality.input_observations)
                                .arg(quality.occupied_cells));
  pose_residuals_->setText(
      QString("%1 / %2").arg(format_residual(quality.normalized_rmse),
                             format_residual(quality.mahalanobis_p95)));
  const auto& backend = snapshot->backend;
  backend_wait_->setText(backend
                             ? QString("%1 / %2 ms")
                                   .arg(backend->snapshot_wait_ms, 0, 'f', 1)
                                   .arg(backend->commit_wait_ms, 0, 'f', 1)
                             : "—");
  QString load = "—", details = backend_help;
  if (backend && backend->local_ba) {
    const auto& ba = *backend->local_ba;
    if (ba.worker) {
      load = QString("%1 %2/%3/%4")
                 .arg(snapshot->final ? "末帧" : "后台")
                 .arg(ba.worker->queued)
                 .arg(ba.worker->running)
                 .arg(ba.worker->result_ready);
      if (ba.worker->last_completed)
        details += "\n最近完成的 BA 任务墙钟耗时（含准备）：" +
                   Value(ba.worker->last_completed->solve_ms, true, "ms", 1);
    } else if (ba.mode == BackendOptimizationMode::kDisabled) {
      load = "停用";
    } else if (ba.mode == BackendOptimizationMode::kSynchronous) {
      load = "同步";
    }
  }
  const auto& history = snapshot->loop_history;
  const auto last_loop = std::find_if(
      history.rbegin(), history.rend(), [](const LoopEvent& event) {
        return event.accepted && event.online_effect_frame >= 0 &&
               event.enqueue_to_apply_ms >= 0;
      });
  if (last_loop != history.rend())
    details += "\n近期在线回环从入队至生效：" +
               Value(last_loop->enqueue_to_apply_ms, true, "ms", 1);
  backend_tasks_->setText(load);
  backend_tasks_->setToolTip(details);
}

void RuntimeWindow::RecordPaint(const RuntimeSnapshot& s, double paint_ms) {
  using Clock = std::chrono::steady_clock;
  if (s.phase != "tracking" || s.frame < 0) return;
  if (painted_generation_ != s.generation) {
    painted_generation_ = s.generation;
    painted_frame_ = -1;
    last_paint_ = {};
    render_clock_.restart();
    renders_ = 0;
    const auto path = controller_.DisplayTimingPath();
    if (display_timing_.is_open()) display_timing_.close();
    if (!path.empty()) {
      display_timing_.open(path);
      display_timing_ << "frame,timestamp_ns,posted_ns,painted_ns,queue_ms,"
                         "prepare_ms,gui_ms,paint_ms,age_ms,interval_ms,skipped,sample_ms\n";
    }
  }
  // A window exposure, splitter movement or repaint isn't a new camera frame.
  if (s.frame <= painted_frame_) return;
  const auto now = Clock::now();
  const auto ms = [](auto delta) {
    return std::chrono::duration<double, std::milli>(delta).count();
  };
  const auto ns = [](auto t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
  };
  ++renders_;
  if (s.display_posted != Clock::time_point{}) {
    display_age_ms_ = ms(now - s.display_posted);
    if (display_timing_.is_open()) {
      display_timing_ << s.frame << ',' << s.timestamp << ',' << ns(s.display_posted)
                      << ',' << ns(now) << ',' << ms(s.display_started - s.display_posted)
                      << ',' << ms(s.display_ready - s.display_started) << ','
                      << ms(now - s.display_ready) << ',' << paint_ms << ','
                      << display_age_ms_ << ','
                      << (painted_frame_ < 0 ? 0. : ms(now - last_paint_)) << ','
                      << (painted_frame_ < 0 ? 0 : s.frame - painted_frame_ - 1) << ','
                      << s.display_sample_ms << '\n';
    }
  }
  painted_frame_ = s.frame;
  last_paint_ = now;
}

void RuntimeWindow::Refresh() {
  UpdateSaveState();
  if (save_status_->toolTip() != save_status_->text())
    save_status_->setToolTip(save_status_->text());
  const auto usage = resource_sampler_.Sample();
  resources_->setText(QString("%1 / %2").arg(
      Value(usage.cpu_percent, usage.cpu_valid, "%", 1),
      Value(usage.rss_mib, usage.memory_valid, "MiB", 1)));
  resources_->setToolTip(
      QString(
          "CPU / RSS，含算法和界面线程；每秒采样，暂停时仍更新。\n"
          "CPU 100%表示一个逻辑核心，多线程可超过100%。\nRSS驻留内存；峰值 %1")
          .arg(Value(usage.peak_mib, usage.memory_valid, "MiB", 1)));
  const auto state = controller_.State();
  const auto snapshot = controller_.Latest();
  if (controller_.vislam())
    trajectory_->AppendImu(controller_.TakeImu(), state.generation,
                           state.paused, state.finished);
  run_->setEnabled(!state.finished && state.paused);
  pause_->setEnabled(!state.finished && !state.paused);
  step_->setEnabled(!state.finished && state.paused);
  SetBadge(status_,
           !state.error.empty() ? "运行失败"
           : state.finished     ? "已完成"
           : state.paused       ? "暂停"
                                : "运行中",
           !state.error.empty()              ? "error"
           : state.paused && !state.finished ? "warning"
                                             : "good");
  status_->setToolTip(state.error.empty()
                          ? QString("暂停在当前帧或优化迭代边界生效。")
                          : QString::fromStdString(state.error));
  if (!snapshot) {
    if (displayed_ != state.preview) {
      if (!displayed_ || displayed_->generation != state.generation)
        preview_clock_.start();
      displayed_ = state.preview;
      features_->SetSnapshot(displayed_);
      stereo_->SetSnapshot(nullptr);
      loop_match_view_->SetSnapshot(nullptr);
      trajectory_->SetSnapshot(nullptr);
    }
    UpdateDiagnostics(nullptr);
    if (gnss_) {
      gnss_->setText("等待对齐");
      ShowGnssInput(gnss_input_, nullptr);
      enu_->setText("—");
      enu_->setToolTip({});
    }
    for (auto* label : {pose_, orientation_, localization_, frame_, statistics_,
                        map_counts_, performance_})
      label->setText("—");
    motion_->setText("近 2 s 运动 · N/A");
    speed_bar_->SetValue(0, 1.5, false);
    displacement_bar_->SetValue(0, 2.0, false);
    rotation_bar_->SetValue(0, 30.0, false);
    loop_view_->SetSnapshot(nullptr);
    const bool initializing = state.preview && !state.finished;
    SetBadge(tracking_, initializing ? "初始化" : "等待图像");
    translation_rmse_->setText("RMSE  N/A");
    translation_->SetRmseSamples({});
    translation_->SetSecondarySeries({}, {}, "°", QColor("#ff9f43"));
    phase_->setText(initializing ? "单目初始化" : "当前估计");
    if (initializing)
      frame_->setText(QString("启动预览 · 第 %1 帧 · %2 s")
                          .arg(std::max(1, state.preview->stage_progress))
                          .arg(preview_clock_.elapsed() / 1000));
    final_loop_comparison_->setText(controller_.gnss() ? "等待 GVINS 对齐" :
                                    controller_.vislam() ? "等待 VI 初始化" : "待收尾补检");
    phase_->setToolTip({});
    progress_->setRange(0, initializing ? 0 : 1);
    for (auto* plot : {translation_, times_, ate_}) plot->SetSamples({});
    progress_->setValue(0);
    return;
  }
  if (render_clock_.elapsed() >= 1000) {
    render_fps_ = renders_ * 1000.0 / render_clock_.elapsed();
    if (display_timing_.is_open()) display_timing_.flush();
    renders_ = 0;
    render_clock_.restart();
  }
  const auto& current = *snapshot;
  performance_->setText(QString("%1 ms / %2 FPS")
                            .arg(current.frame_ms, 0, 'f', 1)
                            .arg(current.compute_fps, 0, 'f', 1));
  performance_->setToolTip(
      QString("单帧耗时 / 计算 FPS。当前显示 %1 FPS，最近一帧交付到绘制 %2 ms。"
              "\n计算 FPS 不含暂停、限速与显示评价。\n%3")
          .arg(render_fps_, 0, 'f', 1)
          .arg(display_age_ms_, 0, 'f', 1)
          .arg(QString::fromStdString(current.global_metrics ? current.global_metrics->truth_status :
               current.online_metrics ? current.online_metrics->truth_status : current.metrics.truth_status)));
  if (snapshot == displayed_) return;
  if (snapshot->generation != state.generation) return;
  displayed_ = snapshot;
  const auto& s = *snapshot;
  UpdateDiagnostics(&s);
  features_->SetSnapshot(snapshot);
  stereo_->SetSnapshot(snapshot);
  loop_match_view_->SetSnapshot(snapshot);
  trajectory_->SetSnapshot(snapshot);
  const auto phase = PhaseName(s);
  phase_->setText(phase);
  phase_->setToolTip(phase);
  const RuntimeMetrics empty;
  const auto& local = controller_.vislam()
      ? (s.online_metrics ? *s.online_metrics : empty) : s.metrics;
  const auto& metrics = controller_.gnss()
      ? (s.global_metrics ? *s.global_metrics : empty)
      : s.vi_global_metrics ? *s.vi_global_metrics : local;
  if (controller_.gnss()) {
    final_loop_comparison_->setText(
        QString("GVINS ATE　<b>%1</b>　%2 帧<br/>本地 VIO 对照　%3　%4 帧")
            .arg(Value(metrics.ate_cm, metrics.ate_valid, "cm", 2)).arg(metrics.covered)
            .arg(Value(local.ate_cm, local.ate_valid, "cm", 2)).arg(local.covered));
  } else if (s.vi_global_metrics) {
    final_loop_comparison_->setText(
        QString("在线全局 ATE　<b>%1</b>　%2 帧<br/>连续里程计　%3　%4　%5")
            .arg(Value(metrics.ate_cm, metrics.ate_valid, "cm", 2)).arg(metrics.covered)
            .arg(Value(local.ate_cm, local.ate_valid, "cm", 2))
            .arg(controller_.rtkReference()
                ? (s.live_vi_map ? "地图机体" : "终局机体")
                : (s.live_vi_map ? "地图相机" : "终局相机"))
            .arg(Value(s.metrics.ate_cm, s.metrics.ate_valid, "cm", 2)));
  } else if (controller_.vislam()) {
    final_loop_comparison_->setText(
        QString("在线机体 ATE　<b>%1</b>　%2 帧<br/>%3 ATE　%4　%5")
            .arg(Value(metrics.ate_cm, metrics.ate_valid, "cm", 2))
            .arg(metrics.covered)
            .arg(s.final ? "终局相机" : "地图相机")
            .arg(Value(s.metrics.ate_cm, s.metrics.ate_valid, "cm", 2))
            .arg(s.relative_scale ? "Sim3" : "SE3"));
  } else {
    final_loop_comparison_->setText(FinalLoopText(s));
  }
  const RuntimeMotion pending;
  const auto& motion = controller_.gnss() && !s.global_pose ? pending : s.motion;
  pose_->setText(motion.pose_valid ? Coordinates(motion.position, 3) : "—");
  orientation_->setText(motion.pose_valid ? Coordinates(motion.rpy_degrees, 2)
                                          : "—");
  motion_->setText(motion.interval_valid ? "近 2 s 运动" : "近 2 s 运动 · N/A");
  displacement_bar_->SetValue(motion.displacement_m, 2.0,
                              motion.interval_valid);
  speed_bar_->SetValue(motion.speed_mps, 1.5, motion.interval_valid);
  rotation_bar_->SetValue(motion.rotation_degrees, 30.0, motion.interval_valid);
  loop_view_->SetSnapshot(snapshot);
  const auto details = LocalizationDetails(s);
  if (gnss_) {
    const auto& g = s.global_pose;
    ShowGnssInput(gnss_input_, &s);
    localization_->setText(g ? QString("%1 m").arg(g->body_geodetic.z(), 0, 'f', 2) : "—");
    gnss_->setText(
        !g ? "等待对齐"
           : QString("%1 · %2 s")
                 .arg(g->coasting       ? "VIO 推算"
                      : g->Correcting() ? "恢复定位"
                                        : "融合中")
                 .arg((g->timestamp_ns - g->last_gnss_ns) * 1.e-9, 0, 'f', 1));
    enu_->setText(g ? QString("%1  %2").arg(g->body_geodetic.x(), 0, 'f', 5)
                      .arg(g->body_geodetic.y(), 0, 'f', 5) : "—");
    enu_->setToolTip(g ? QString("东、北、天 (m)\n纬度 %1°  经度 %2°  高 %3 m\n距上次更新 %4 s")
                             .arg(g->body_geodetic.x(), 0, 'f', 7)
                             .arg(g->body_geodetic.y(), 0, 'f', 7)
                             .arg(g->body_geodetic.z(), 0, 'f', 2)
                             .arg((g->timestamp_ns - g->last_gnss_ns) * 1.e-9, 0, 'f', 2)
                       : QString{});
  } else {
    localization_->setText(Drift(s));
    localization_->setToolTip((s.vi_global_metrics
        ? QString("当前 IMU 中心的全局位姿与连续里程计之差。\n")
        : QString("在线 map_from_odom 的平移与转角。\n")) + details);
  }
  SetBadge(tracking_, TrackingBadge(s), TrackingTone(s));
  tracking_->setToolTip(details);
  const bool rpe = metrics.pairs > 0;
  translation_rmse_->setText(
      QString("平移 RMSE %1 · 旋转 RMSE %2")
          .arg(Value(metrics.translation_cm, rpe, "cm"),
               Value(metrics.rotation_deg, rpe, "°")));
  translation_->SetSamples(metrics.translation_errors);
  translation_->SetRmseSamples(metrics.translation_rmse);
  translation_->SetSecondarySeries(metrics.rotation_errors,
                                   metrics.rotation_rmse, "°",
                                   QColor("#ff9f43"));
  ate_->SetSamples(metrics.ate);
  times_->SetSamples(s.frame_times);
  const QString ratio =
      s.pose.inputs
          ? QString::number(100.0 * s.pose.refined_inliers / s.pose.inputs, 'f',
                            1) +
                "%"
          : "N/A";
  frame_->setText(QString("%1/%2 · %3 s")
                      .arg(s.frame + 1)
                      .arg(s.total)
                      .arg(s.seconds, 0, 'f', 1));
  statistics_->setText(
      QString("%1/%2 · %3").arg(s.tracked).arg(s.observations).arg(ratio));
  map_counts_->setText(QString("%1/%2/%3")
                           .arg(s.keyframes)
                           .arg(s.landmarks)
                           .arg(s.associations.keyframe_edges.size()));
  map_counts_->setToolTip(
      QString("关键帧 / 地图点 / 显示共视边。当前帧有 %1 条关联。")
          .arg(s.associations.current_links));
  statistics_->setToolTip(
      QString("追踪数 / 观测数 · PnP 内点率\n双目 %1 · 新增 %2\nPnP %3 · "
              "RANSAC %4 · 精化 %5\n状态 %6 · "
              "真值覆盖 %7 帧\n内点率 = 精化内点 / PnP "
              "输入\n追踪数：当前有效观测中连续跨帧保留的数量，不含本帧补点、剔"
              "除及失跟点。")
          .arg(s.stereo_matches)
          .arg(s.new_points)
          .arg(s.pose.inputs)
          .arg(s.pose.ransac_inliers)
          .arg(s.pose.refined_inliers)
          .arg(QString::fromStdString(s.tracking_status))
          .arg(metrics.covered));
  progress_->setToolTip(
      QString("帧 %1/%2 · %3").arg(s.frame + 1).arg(s.total).arg(phase));
  if (s.phase == "final_loop_detection") {
    progress_->setRange(0, s.stage_total);
    progress_->setValue(s.stage_progress);
  } else if (s.phase == "final_loop_optimization") {
    progress_->setRange(0, 0);
  } else {
    progress_->setRange(0, s.total);
    progress_->setValue(s.frame + 1);
  }
}
}  // namespace keyframe
