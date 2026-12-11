#ifndef TIGER_VSLAM_STEREO_GRAPH_CORRECTION_H_
#define TIGER_VSLAM_STEREO_GRAPH_CORRECTION_H_

#include <vector>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/sim3.h"

namespace keyframe {
struct StereoGraphGeometry {
  std::vector<CameraPose> poses;
  std::vector<CameraPose> from_anchors;
  std::vector<int> anchors;
  std::vector<Landmark> points;
};

StereoGraphGeometry PrepareStereoGraphGeometry(
    const std::vector<int>& keyframes, const std::vector<CameraPose>& corrected,
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    const std::vector<int>& archived_hosts = {}, bool monocular = false);

StereoGraphGeometry PrepareMonocularGraphGeometry(
    const std::vector<int>& keyframes, const std::vector<Sim3>& corrections,
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    int active_start_frame = -1);

void InstallStereoGraphGeometry(const StereoGraphGeometry& geometry,
                                std::vector<StereoFrame>& frames,
                                std::vector<Landmark>& points) noexcept;

// corrected[k] is the optimized world-to-camera pose for keyframes[k].
void ApplyStereoPoseGraphCorrection(const std::vector<int>& keyframes,
                                    const std::vector<CameraPose>& corrected,
                                    std::vector<StereoFrame>& frames,
                                    std::vector<Landmark>& points,
                                    bool monocular = false);
}  // namespace keyframe

#endif
