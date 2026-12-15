#include <Eigen/QR>
#include <algorithm>
#include <unordered_set>

#include "vislam_factors.h"

namespace keyframe::inertial {
bool Marginalize(ceres::Problem& problem, VislamWindow& window,
                 const std::vector<size_t>& drops,
                 ceres::ResidualBlockId previous,
                 const std::vector<TrackRows>& tracks) {
  auto& frames = window.frames;
  ceres::Problem::EvaluateOptions options;
  std::vector<bool> departing(frames.size());
  for (size_t drop : drops) {
    departing[drop] = true;
    options.parameter_blocks.push_back(frames[drop].state.pose.data());
  }
  const int eliminate = 15 * drops.size();
  WindowPrior next;
  for (size_t i = 0; i < frames.size(); ++i) {
    if (departing[i]) continue;
    options.parameter_blocks.push_back(frames[i].state.pose.data());
    next.ids.push_back(frames[i].id);
    next.reference.push_back(frames[i].state);
  }
  // For an interior removal both adjacent IMU factors go into the same
  // prior. Never also add a re-integrated edge across this interval.
  // Adjacent departures can share an IMU edge and the previous prior.
  auto& blocks = options.residual_blocks;
  std::unordered_set<ceres::ResidualBlockId> seen{previous};
  blocks.push_back(previous);
  for (size_t drop : drops) {
    std::vector<ceres::ResidualBlockId> connected;
    problem.GetResidualBlocksForParameterBlock(frames[drop].state.pose.data(),
                                               &connected);
    for (auto block : connected)
      if (seen.insert(block).second) blocks.push_back(block);
  }

  // Shared points are nuisance variables. Retire a track when its host
  // leaves, eliminating XYZ against ALL its live views. For redundant
  // non-host views discard just that pixel so the track can still be
  // relinearized at the surviving keyframes.
  std::unordered_set<ceres::ResidualBlockId> variable_pixels;
  std::vector<const TrackRows*> retiring;
  for (const auto& t : tracks) {
    if (t.track->fixed) continue;
    variable_pixels.insert(t.rows.begin(), t.rows.end());
    const auto& views = t.track->observations;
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
  for (const auto* t : retiring) {
    options.parameter_blocks.push_back(t->track->position.data());
    blocks.insert(blocks.end(), t->rows.begin(), t->rows.end());
  }
  ceres::CRSMatrix jac;
  std::vector<double> residual;
  double cost;
  const int cols = 15 * frames.size();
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
          system(dest + k, column) = jac.values[j];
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
    for (auto b : t->rows) count += rows(b);
    Eigen::MatrixXd point = Eigen::MatrixXd::Zero(count, 3);
    system.middleRows(dest, count).setZero();
    read(count, &point);
    const auto qr = point.colPivHouseholderQr();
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
    system.middleCols<3>(eliminate + 15 * i) *= RightInverse(a);
  }
  if (!system.allFinite()) return false;
  const auto compressed = Eliminate(system, eliminate);
  if (!compressed.allFinite()) return false;
  next.root = compressed.leftCols(cols - eliminate);
  next.offset = compressed.col(cols - eliminate);
  window.prior = std::move(next);
  for (auto it = drops.rbegin(); it != drops.rend(); ++it) {
    frames.erase(frames.begin() + *it);
    if (*it < frames.size()) frames[*it].from_previous.clear();
  }
  return true;
}
}  // namespace keyframe::inertial
