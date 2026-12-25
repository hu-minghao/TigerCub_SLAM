#include <Eigen/QR>
#include <algorithm>
#include <unordered_set>

#include "tiger_vslam/depth_loss.h"
#include "tiger_vslam/landmark_quality.h"
#include "vislam_factors.h"

namespace keyframe::inertial {
std::optional<BiasMatrix> WindowPrior::BiasCovariance(Bias* mean) const {
  if (pose_only >= ids.size()) return std::nullopt;
  const int first = Column(pose_only) + 9;
  const int n = root.cols();
  if (first + 6 > n || !root.allFinite()) return std::nullopt;
  // Eliminate poses, velocities, other biases and shared calibration, even
  // when the original prior has gauge null directions.
  Eigen::MatrixXd system(root.rows(), n + 1);
  system.leftCols(first) = root.leftCols(first);
  system.middleCols(first, n - first - 6) = root.rightCols(n - first - 6);
  system.middleCols(n - 6, 6) = root.middleCols(first, 6);
  if (mean) {
    if (reference.size() <= pose_only || offset.size() != root.rows())
      return std::nullopt;
    system.col(n) = offset;
  } else {
    system.col(n).setZero();
  }
  const auto reduced = Eliminate(system, n - 6);
  const BiasMatrix r = reduced.leftCols(6);
  if (!r.allFinite() || r.diagonal().cwiseAbs().minCoeff() < 1e-8)
    return std::nullopt;
  const BiasMatrix inverse =
      r.triangularView<Eigen::Upper>().solve(BiasMatrix::Identity());
  if (mean) {
    *mean = reference[pose_only].BiasValues() - inverse * reduced.col(6);
    if (!mean->allFinite()) return std::nullopt;
  }
  return inverse * inverse.transpose();
}

void GyroHistory::Capture(const WindowPrior& prior, int64_t epoch_ns,
                          int64_t through_ns) {
  if (epoch_ns > through_ns ||
      (last_attempt_ns_ && through_ns - *last_attempt_ns_ < 500000000))
    return;
  last_attempt_ns_ = through_ns;
  Bias mean;
  const auto covariance = prior.BiasCovariance(&mean);
  if (!covariance || !covariance->allFinite() || mean.head<3>().norm() > .3)
    return;
  samples_.push_back({epoch_ns, through_ns, mean.head<3>(),
                      covariance->topLeftCorner<3, 3>()});
  if (samples_.size() > 48) samples_.pop_front();
}

bool GyroHistory::Restore(VislamWindow& rebuilt, int64_t begin_ns,
                          double walk) const {
  if (rebuilt.prior || rebuilt.restart_covariance) return false;
  for (auto it = samples_.rbegin(); it != samples_.rend(); ++it) {
    // Exclude all replayed intervals, including up to +/-10 ms of clock
    // recalibration between the retained QR and the new integration.
    if (begin_ns - it->through_ns <= 20000000) continue;
    const double dt = (begin_ns - it->epoch_ns) * 1e-9;
    Matrix3 covariance = it->covariance;
    // Model uncertainty floor of 0.2 mrad/s in addition to random walk.
    covariance.diagonal().array() += walk * walk * dt + 4e-8;
    if (covariance.trace() >= 3 * .02 * .02) return false;
    // Gravity and accelerometer bias are coupled. Retain only the gyro
    // marginal in body coordinates, preserving the normal loose Ba prior.
    rebuilt.bias_center.head<3>() = it->mean;
    auto& seed = rebuilt.restart_covariance.emplace();
    seed.setZero();
    seed.topLeftCorner<3, 3>() = covariance;
    seed.bottomRightCorner<3, 3>().diagonal().setConstant(.25);
    return true;
  }
  return false;
}

bool Marginalize(ceres::Problem& problem, VislamWindow& window,
                 const std::vector<size_t>& drops,
                 const std::vector<ceres::ResidualBlockId>& previous,
                 const std::vector<TrackRows>& tracks,
                 const std::vector<MotionRows>& motion,
                 const WindowGeometry* mono) {
  const bool deferred = mono && window.stats.latest_only;
  auto& frames = window.frames;
  ceres::Problem::EvaluateOptions options;
  const size_t compact = window.PoseOnlyCount();
  const auto dim = [compact](size_t i) { return i < compact ? 6 : 15; };
  if (motion.size() != frames.size()) return false;
  std::vector<bool> departing(frames.size());
  int eliminate = 0;
  const auto append_state = [&](size_t i) {
    auto* pose = frames[i].state.pose.data();
    options.parameter_blocks.push_back(pose);
    if (i >= compact) options.parameter_blocks.push_back(pose + 6);
  };
  for (size_t drop : drops) {
    departing[drop] = true;
    append_state(drop);
    eliminate += dim(drop);
  }
  // Compute the cut AFTER full removals. Ordinary frames always keep their
  // motion variables. Never recreate eliminated variables when the window
  // shrinks; only a rebuild from raw measurements may do that.
  const size_t kept = frames.size() - drops.size();
  const auto recent = window.recent_full_states;
  size_t cut = compact;
  if (recent && kept > recent) {
    size_t n = 0;
    for (size_t i = 0; i < frames.size() && n < kept - recent; ++i) {
      if (departing[i]) continue;
      if (!frames[i].keyframe) break;
      cut = std::max(cut, i + 1);
      ++n;
    }
  }
  if (drops.empty() && cut == compact) return true;

  // A fix only needs poses. Doppler also needs both velocities. Keep the
  // newest receiver clock as a bridge to the next epoch, even when its
  // velocity endpoints disappear before that epoch arrives.
  std::unordered_set<int> lost_pose, lost_motion;
  std::vector<double*> clocks;
  std::unordered_set<int64_t> keep_clock;
  const auto retire = [&](const GnssState::Row& row) {
    return lost_pose.count(row.left) || lost_pose.count(row.right) ||
           (row.clock_ns >= 0 &&
            (lost_motion.count(row.left) || lost_motion.count(row.right)));
  };
  if (window.gnss) {
    for (size_t i : drops) lost_pose.insert(frames[i].id);
    for (size_t i = compact; i < cut; ++i) lost_motion.insert(frames[i].id);
    auto& knots = window.gnss->clocks;
    if (!knots.empty()) keep_clock.insert(knots.rbegin()->first);
    for (const auto& row : window.gnss->rows)
      if (row.clock_ns >= 0 && !retire(row)) keep_clock.insert(row.clock_ns);
    for (auto& [stamp, knot] : knots) {
      if (keep_clock.count(stamp)) continue;
      auto* clock = knot.x.data();
      problem.SetParameterBlockVariable(clock);
      options.parameter_blocks.push_back(clock);
      clocks.push_back(clock);
      eliminate += 5;
    }
  }
  // Each pose precedes its optional motion block. Scatter columns into QR
  // order: [departing states, retiring v/bg/ba, surviving poses and full
  // states].
  int motion_col = eliminate;
  for (size_t i = compact; i < cut; ++i)
    if (!departing[i]) eliminate += 9;
  const int nav = window.prior ? window.prior->Column(frames.size())
                               : static_cast<int>(15 * frames.size());
  const int cols = nav + (window.rig ? 7 : 0) + (window.gnss ? 7 : 0) +
                   5 * static_cast<int>(clocks.size() + keep_clock.size());
  std::vector<int> dest_col;
  dest_col.reserve(cols);
  for (int j = 0; j < motion_col; ++j) dest_col.push_back(j);
  WindowPrior next;
  int keep_col = eliminate;
  for (size_t i = 0; i < frames.size(); ++i) {
    if (departing[i]) continue;
    append_state(i);
    next.ids.push_back(frames[i].id);
    next.reference.push_back(frames[i].state);
    if (i < cut) ++next.pose_only;
    for (int j = 0; j < dim(i); ++j)
      dest_col.push_back(i < cut && j >= 6 ? motion_col++ : keep_col++);
  }
  // Always retain all shared columns, even on a frozen or latest-only
  // solve. The permanent rig regularizer never enters this QR.
  if (window.rig) {
    auto* x = window.rig->x.data();
    for (auto* block : {x, x + 3, x + 6}) {
      problem.SetParameterBlockVariable(block);
      options.parameter_blocks.push_back(block);
    }
    next.rig = window.rig->x;
    for (int j = 0; j < 7; ++j) dest_col.push_back(keep_col++);
  }
  if (window.gnss) {
    auto* x = window.gnss->x.data();
    for (auto* block : {x, x + 3, x + 4}) {
      problem.SetParameterBlockVariable(block);
      options.parameter_blocks.push_back(block);
    }
    next.gnss = window.gnss->x;
    for (int j = 0; j < 7; ++j) dest_col.push_back(keep_col++);
    for (auto& [stamp, knot] : window.gnss->clocks) {
      if (!keep_clock.count(stamp)) continue;
      problem.SetParameterBlockVariable(knot.x.data());
      options.parameter_blocks.push_back(knot.x.data());
      next.clocks.emplace(stamp, knot.x);
      for (int j = 0; j < 5; ++j) dest_col.push_back(keep_col++);
    }
  }
  if (keep_col != cols || motion_col != eliminate) return false;
  // Conditional monocular solves omit constant historical pixels. Restore
  // only departing fixed-point rows and every view of each retiring XYZ.
  const auto materialize = [&](const TrackRows& rows, size_t j) {
    if (rows.rows[j]) return rows.rows[j];
    auto& track = *rows.track;
    const auto& [i, obs] = track.observations[j];
    return problem.AddResidualBlock(
        PixelCost(*mono, obs), DepthWeightedHuber(2.5, track.depth_information),
        frames.at(i).state.pose.data(), track.position.data());
  };
  if (deferred) {
    for (const auto& t : tracks) {
      if (!t.track->fixed) continue;
      for (size_t j = 0; j < t.rows.size(); ++j)
        if (departing[t.track->observations[j].first]) materialize(t, j);
    }
  }
  // For an interior removal both adjacent IMU factors go into the same
  // prior. Never also add a re-integrated edge across this interval.
  // Adjacent departures can share an IMU edge and the previous prior.
  auto& blocks = options.residual_blocks;
  std::unordered_set<ceres::ResidualBlockId> seen(previous.begin(),
                                                  previous.end());
  blocks.insert(blocks.end(), previous.begin(), previous.end());
  const auto collect = [&](double* parameters) {
    std::vector<ceres::ResidualBlockId> connected;
    problem.GetResidualBlocksForParameterBlock(parameters, &connected);
    for (auto block : connected)
      if (seen.insert(block).second) blocks.push_back(block);
  };
  for (auto* clock : clocks) collect(clock);
  for (size_t drop : drops) {
    auto* pose = frames[drop].state.pose.data();
    collect(pose);
    if (drop >= compact) collect(pose + 6);
  }

  // Collect each retiring velocity's Doppler as well as its motion rows.
  // Keep pose anchors and active pixels nonlinear.
  for (size_t i = compact; i < cut; ++i) {
    if (departing[i]) continue;
    if (!keep_clock.empty()) collect(frames[i].state.pose.data() + 6);
    for (auto block : {motion[i].stationary, motion[i].from_previous,
                       motion[i + 1].from_previous})
      if (block && seen.insert(block).second) blocks.push_back(block);
  }

  // Shared points are nuisance variables. Retire a track when its host
  // leaves, eliminating XYZ against ALL its live views. For redundant
  // non-host views discard just that pixel so the track can still be
  // relinearized at the surviving keyframes.
  std::unordered_set<ceres::ResidualBlockId> variable_pixels;
  std::vector<const TrackRows*> retiring;
  FixedView released;
  for (const auto& t : tracks) {
    if (t.track->fixed || t.rows.empty()) continue;
    if (!deferred) variable_pixels.insert(t.rows.begin(), t.rows.end());
    const auto& views = t.track->observations;
    // A released keyframe can remain a fixed-pose observer. Keep its
    // pixels nonlinear, outside QR, while the point still has a live view.
    // At most one keyframe departs per solve (other drops are ordinary).
    if (window.fixed_capacity &&
        std::any_of(views.begin(), views.end(),
                    [&](const auto& v) { return !departing[v.first]; })) {
      bool retained = !t.track->boundary.empty();
      for (const auto& [i, obs] : views) {
        if (!departing[i] || !frames[i].keyframe) continue;
        released.id = frames[i].id;
        released.measurements.insert(MeasurementKey(obs));
        retained = true;
      }
      if (retained) continue;
    }
    if (!departing[views.front().first]) continue;
    // A track spanning the protected pair stays live even when an earlier
    // observation leaves. XYZ is world-parameterized, so no reanchoring
    // transform is needed.
    const auto sees = [&](int id) {
      return id >= 0 &&
             std::any_of(views.begin(), views.end(), [&](const auto& v) {
               return frames[v.first].id == id;
             });
    };
    if (!sees(window.protected_id) || !sees(window.partner_id))
      retiring.push_back(&t);
  }
  blocks.erase(std::remove_if(blocks.begin(), blocks.end(),
                              [&](auto b) { return variable_pixels.count(b); }),
               blocks.end());
  const auto rows = [&](ceres::ResidualBlockId block) {
    return problem.GetCostFunctionForResidualBlock(block)->num_residuals();
  };
  int nav_rows = 0;
  for (auto b : blocks) nav_rows += rows(b);
  size_t pixel_block = blocks.size();
  for (const auto* t : retiring) {
    options.parameter_blocks.push_back(t->track->position.data());
    for (size_t j = 0; j < t->rows.size(); ++j)
      blocks.push_back(materialize(*t, j));
  }
  ceres::CRSMatrix jac;
  std::vector<double> residual;
  double cost;
  if (!problem.Evaluate(options, &cost, &residual, nullptr, &jac) ||
      jac.num_cols != cols + int(3 * retiring.size()))
    return false;
  // The explicit block order above makes each XYZ elimination independent.
  // Never form a dense matrix with one column group per landmark.
  Eigen::MatrixXd system = Eigen::MatrixXd::Zero(jac.num_rows, cols + 1);
  int source = 0, dest = 0;
  auto read = [&](int n, Eigen::MatrixXd* point) {
    for (int k = 0; k < n; ++k, ++source) {
      for (int j = jac.rows[source]; j < jac.rows[source + 1]; ++j) {
        const int column = jac.cols[j];
        if (column < cols)
          system(dest + k, dest_col[column]) = jac.values[j];
        else if (point)
          (*point)(k, (column - cols) % 3) = jac.values[j];
      }
      system(dest + k, cols) = residual[source];
    }
  };
  read(nav_rows, nullptr);
  dest = nav_rows;
  for (const auto* t : retiring) {
    int count = 0;
    for (size_t j = 0; j < t->rows.size(); ++j)
      count += rows(blocks[pixel_block++]);
    Eigen::MatrixXd point = Eigen::MatrixXd::Zero(count, 3);
    system.middleRows(dest, count).setZero();
    read(count, &point);
    const auto qr = point.colPivHouseholderQr();
#ifndef VSLAM_EXPERIMENTAL_MONO_INVERSE_DEPTH
    // Condition on the current poses only for this observability test.
    // For Jp P = Q R, the radial variance is ||R^-T P^T ray||^2.
    // Never freeze a weak two-view linearization into the navigation prior.
    // Skipped surviving pixels remain available for later triangulation.
    if (mono && t->rows.size() == 2) {
      if (qr.rank() != 3) continue;
      const auto& host = frames.at(t->track->observations.front().first).state;
      const Vector3 delta = t->track->position - host.Position() -
                            host.Rotation() * mono->body_from_camera.translation;
      const double range = delta.norm();
      if (!(range > 0)) continue;
      const Vector3 direction = qr.colsPermutation().transpose() * (delta / range);
      const Vector3 sigma = qr.matrixR().topLeftCorner<3, 3>().transpose()
                                .triangularView<Eigen::Lower>().solve(direction);
      if (!sigma.allFinite() || sigma.norm() > kWeakDepthRelativeSigma * range)
        continue;
    }
#endif
    const int keep = count - qr.rank();
    auto track_rows = system.middleRows(dest, count);
    system.middleRows(dest, keep) =
        (qr.householderQ().adjoint() * track_rows).eval().bottomRows(keep);
    dest += keep;
    for (const auto& [i, obs] : t->track->observations)
      frames[i].absorbed.insert(MeasurementKey(obs));
  }
  system.conservativeResize(dest, Eigen::NoChange);
  for (size_t i = 0; i < next.reference.size(); ++i) {
    const Eigen::Map<const Vector3> a(next.reference[i].pose.data());
    system.middleCols<3>(eliminate + next.Column(i)) *= RightInverse(a);
  }
  if (!system.allFinite()) return false;
  const auto compressed = Eliminate(system, eliminate);
  if (!compressed.allFinite()) return false;
  next.root = compressed.leftCols(cols - eliminate);
  next.offset = compressed.col(cols - eliminate);
  window.prior = std::move(next);
  if (window.gnss) {
    auto& rows = window.gnss->rows;
    const auto first = std::remove_if(rows.begin(), rows.end(), retire);
    window.gnss->retired += static_cast<int>(rows.end() - first);
    rows.erase(first, rows.end());
    auto& knots = window.gnss->clocks;
    for (auto it = knots.begin(); it != knots.end();) {
      if (keep_clock.count(it->first))
        ++it;
      else
        it = knots.erase(it);
    }
  }
  if (released.id >= 0) {
    window.boundary.push_back(std::move(released));
    while (window.boundary.size() > window.fixed_capacity)
      window.boundary.pop_front();
  }
  for (size_t i = compact; i < cut; ++i) {
    frames[i].RetireInterval();
    frames[i + 1].RetireInterval();
  }
  for (auto it = drops.rbegin(); it != drops.rend(); ++it) {
    frames.erase(frames.begin() + *it);
    if (*it < frames.size()) frames[*it].RetireInterval();
  }
  return true;
}
}  // namespace keyframe::inertial
