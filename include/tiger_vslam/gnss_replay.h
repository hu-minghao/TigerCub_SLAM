#pragma once

#include "tiger_vslam/gnss.h"

namespace keyframe {

// Timestamp-ordered, one-epoch lookahead. The raw data file is independent
// of the trajectory reference and is never opened in the default VIO mode.
class GnssReplay {
 public:
  GnssReplay(const std::filesystem::path& input,
             const std::filesystem::path& output, GnssMode mode,
             GnssInputCallback input_observer = {},
             std::optional<bool> estimate_lever_arm = {});
  ~GnssReplay();
  static GnssMode DetectMode(const std::filesystem::path& input);
  static GnssSettings Check(const std::filesystem::path& input, GnssMode mode,
                            std::optional<bool> estimate_lever_arm = {});
  // During VIO startup report inputs that precede the first possible
  // odometry bracket. They are never submitted to the navigation graph.
  void ObserveBeforeStart(int64_t timestamp_ns);
  // New screened measurements become available to the next exposure.
  void EnableJoint();
  std::shared_ptr<const GnssJointInput> PendingWindow() const;
  void RecordWindow(int64_t timestamp_ns, const GnssJointFit& result);
  std::optional<GlobalPose> Advance(int64_t timestamp_ns,
                                    const CameraPose& odometry,
                                    const CameraPose& gravity_from_odom = {});
  bool Finish();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace keyframe
