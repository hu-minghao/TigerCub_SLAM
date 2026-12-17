# VISLAM 前端时延被同步窗口求解阻塞（待解决）

## 问题描述

开启在线 VISLAM（`--config config/vislam.yaml`）并进行完整回放时，运行明显变慢。以 `results/vislam-v4-full-mh01` 为例，`async_summary.json` 中：

- `frontend_elapsed_ms = 1974731.047`
- 3682 帧，平均约 536 ms/帧

使用 `--profile-frontend` 在 MH_01 前 100 帧采集的结果（`results/profile-v4-mh01/`）：

| 阶段 | p50 | p95 | 最大 |
| --- | ---: | ---: | ---: |
| 前端跟踪各阶段合计 | 约 18 ms | 约 30 ms | 约 33 ms |
| `local_ba_ms` | 324.5 ms | 732.8 ms | 981.5 ms |
| `frontend_total_ms` | 349.7 ms | 748.6 ms | 1004.7 ms |
| `frontend_waits.commit_ms` | 336.8 ms | 733.5 ms | 990.9 ms |

纯前端跟踪本身已经满足 p95 < 50 ms 的目标，但总 `frontend_total_ms` 的 p95 约为 749 ms。目标是：

- 端到端 `frontend_total_ms` p95 < 50 ms；
- 同时保持当前 VISLAM 精度不回退：
  - MH_01：相机 ATE 2.003 cm，1 s 平移 RPE 1.085 cm，旋转 RPE 0.0553°；
  - MH_04：相机 ATE 7.958 cm，1 s 平移 RPE 3.390 cm，旋转 RPE 0.1004°。

## 根因：虽然运行在局部建图线程，但提交事务是同步的

VISLAM 求解本身确实在 `LocalMappingWorker` 线程执行，但它位于同步提交事务的关键路径上。

调用顺序：

1. 前端主线程在 `src/pipeline/euroc_pipeline.cpp:604-613` 构造 `CommitMessage`：

   ```cpp
   message.after_commit = [&](LocalMappingBackend& backend) {
     auto context = make_updates(backend);
     mapping_worker.RunCommittedFrame(context, images);
     RefreshBackendLoad(context, id, "after_update");
   };
   mapping_worker.Submit(std::move(message));
   const auto commit_result = mapping_worker.WaitResult();
   ```

   前端随后阻塞等待 `WaitResult()`。

2. `LocalMappingWorker` 处理 `CommitMessage` 时，在返回 `CommitResult` 之前同步调用 `after_commit`（`src/local_mapping/local_mapping_worker.cpp:500`）。

3. `RunCommittedFrame()` 在 `src/local_mapping/local_mapping_worker.cpp:780` 调用 VISLAM：

   ```cpp
   if (c.vislam && id > 0)
     c.telemetry.Measure(Stage::kLocalBa, [&] {
       c.vislam->Refine(c.backend);
     });
   ```

   `OnlineVislam::Refine()` 完成当前帧的窗口联合求解、边缘化、位姿和地图点写回，以及初始化/异常重置处理。

4. worker 只有在 `RunCommittedFrame()` 全部结束后才发布 `CommitResult`，前端 `WaitResult()` 才返回；这一整段时间被计入 `frontend_waits.commit_ms` 和 `frontend_total_ms`（`src/pipeline/euroc_pipeline.cpp:735-739`）。

因此 `local_ba_ms` 和 `commit_ms` 基本相等。耗时在哪个线程执行并不改变它阻塞了前端的事实。

## 名称造成的误解

`frontend_stages.csv` 中的 `local_ba_ms` 现在复用于 `OnlineVislam::Refine()`，并不等同于纯视觉模式的异步局部 BA：

- 纯视觉模式：局部 BA 由 `BundleWorker` / `LocalBaScheduler` 在后台调度，结果通过 token/版本校验后应用，前端通常不等待单次局部 BA 完成。
- VISLAM 模式：`OnlineVislam::Refine()` 被直接放进 `CommitFrameMessage` 的 `after_commit` 事务里，前端下一帧前必须等待它完成，以保证下一帧拿到的地图位姿和几何已通过惯性窗口校验并写回。

## `OnlineVislam::Refine()` 内部耗时拆分

对窗口求解做临时计时（MH_01 前 80 帧）得到：

- `Geometry` 构建：约 1–2 ms/帧；
- `VislamWindow::Solve()`：约 400–650 ms/帧；
  - 其中 Ceres 求解约 350–600 ms；
  - Ceres 的线性求解占绝大部分（约 300–550 ms）；
  - 非线性残差/雅可比评估本身约 20–40 ms；
- `Marginalize()`（平方根先验的 QR 压缩）：约 40–120 ms/帧；
- 写回与视觉一致性门限检查：约 0.1 ms/帧。

窗口容量为 40 时，状态约 43 个（每个 15 维姿态/速度/偏置状态，共约 645 维）和约 700–1100 个可变地图点。当前 `Marginalize()` 生成的平方根先验是横跨整个窗口状态的稠密残差块。将其放回 Ceres 作为普通残差块后：

- Ceres 需要装配并求解由该稠密块贡献的约 660 维法方程；
- 实测 Ceres 线性求解耗时数百毫秒，而直接用 Eigen 对该规模矩阵做 LLT 仅约 9 ms。

## 为什么不能简单“换个线程”

把 `Refine()` 直接移到另一个线程并不能直接解决问题，原因包括：

1. **地图所有权与版本一致性**：`LocalMappingBackend` 由 `LocalMappingWorker` 独占；前端下一帧的 `CaptureSnapshot()` 需要最新的帧位姿、地图点和 token 版本。若 VISLAM 写回异步进行，需要设计双缓冲地图、版本提交或明确的延迟应用策略。
2. **结果时效性**：VISLAM 每帧都可能更新窗口内多个历史状态和地图点；如果后台处理速度慢于帧率，队列会积压，延迟结果是否还适用于当前地图需要重新校验，否则会触发 `stale_geometry` / `map_changed` 重置。
3. **精度约束**：简单降低求解频率、缩小窗口或冻结旧状态会降低精度。已验证的结果包括：
   - 窗口从 40 降到 11：MH_01 精度退化到约 2.66 cm，MH_04 出现 `map_changed` 重置；
   - 只优化最近 4–10 个状态其余冻结：MH_01 ATE 退化到 7.17 cm；
   - 同步窗口求解与视觉局部 BA 并行运行：产生冲突，精度明显恶化；
   - 因此不能只把工作搬走或通过降低计算量换取表面实时性。

## 解决方向

### 方向 A：优化窗口求解本身（优先，可保持同步语义和精度）

目标是把单帧 `Refine()` 降到约 15–20 ms，使前端 p95 < 50 ms。

1. **消除稠密先验块在 Ceres 中的低效装配**
   - 当前稠密 prior 残差块是主要瓶颈；
   - 可将 prior 改为直接贡献法方程的稠密 Hessian/梯度，或实现专用的窗口 Gauss-Newton/Schur 求解器；
   - 已有实验表明状态拆分为 6 维位姿 + 9 维速度/偏置、双目残差拆成 2 维块后，Ceres 可以选择更快的 Schur 模板；但稠密 prior 块仍占主导，需要同时处理 prior。
2. **降低/延迟边缘化频率或优化边缘化算法**
   - 当前每帧 `Marginalize()` 约 40–120 ms；
   - 可批量延迟边缘化，在保持先验覆盖和精度的前提下摊薄成本；
   - 或者用稀疏 Cholesky/方块结构求解代替 Eigen Householder QR 压缩。
3. **减少单次迭代开销**
   - 窗口已经热启动时评估 1–2 次迭代是否仍能保持精度；
   - 避免在 Ceres 内部重复装配固定先验的稠密项。

### 方向 B：把 VISLAM 求解真正移出前端关键路径（需要一致性设计）

1. 为 VISLAM 建立独立的执行上下文/地图快照；
2. 前端提交帧后立即返回，用不可变快照继续跟踪；
3. 后台 VISLAM 完成后按 `revision/geometry_generation` 原子提交；
4. 若结果过期，需要明确的丢弃或重放策略，并在精度验收中确认不会引入 map_changed 重置或轨迹回退。

## 验收标准

1. 使用相同数据和参数分别运行 MH_01 / MH_04 全序列：

   ```bash
   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
   build-headless/extras/tiger_vslam \
     --euroc-dir <MH01_MAV0> \
     --output <out> \
     --config config/vislam.yaml \
     --image-mode rectified \
     --stereo-cycle \
     --no-cross-keyframe-landmarks \
     --async-loop-max-queue-wait-ms 0 \
     --no-gui \
     --profile-frontend
   ```

2. 采样 `results/<out>/frontend_stages.csv` 或 `frontend_waits.csv`：
   - `frontend_total_ms` p95 < 50 ms（同时报告 p50/p99/max）；
   - 前端跟踪各阶段 p95 不恶化；
   - 不允许通过隐藏 `local_ba_ms`、剔除阶段计时或减少有效帧来达标。
3. 精度不低于当前基线：

   | 序列 | 指标 | 当前基线 |
   | --- | --- | ---: |
   | MH_01 | 相机 ATE | 2.003 cm |
   | MH_01 | 1 s 平移 RPE | 1.085 cm |
   | MH_01 | 1 s 旋转 RPE | 0.0553° |
   | MH_04 | 相机 ATE | 7.958 cm |
   | MH_04 | 1 s 平移 RPE | 3.390 cm |
   | MH_04 | 1 s 旋转 RPE | 0.1004° |

4. 全序列完成，轨迹覆盖、状态统计、段数及测试（`extra_vislam_test`、`tests/online_vislam_test.py`）不回退。

## 复现材料

- `results/vislam-v4-full-mh01/`
- `results/vislam-v4-full-mh04/`
- `results/profile-v4-mh01/`
  - `frontend_stages.csv`
  - `frontend_waits.csv`
  - `frontend_profile.csv`
- 代码位置：
  - `src/pipeline/euroc_pipeline.cpp:604-613`
  - `src/local_mapping/local_mapping_worker.cpp:500`
  - `src/local_mapping/local_mapping_worker.cpp:780`
  - `src/optimization/online_vislam.cpp`（`Refine`）
  - `src/optimization/vislam_window.cpp`
  - `src/optimization/vislam_marginalization.cpp`
