#ifndef TIGER_VSLAM_GLOBAL_LOOP_DETECTOR_H_
#define TIGER_VSLAM_GLOBAL_LOOP_DETECTOR_H_

#include <cstdint>
#include <filesystem>
#include <map>
#include <vector>

#include "tiger_vslam/loop_bow.h"
#include "tiger_vslam/loop_features.h"
#include "tiger_vslam/loop_place_index.h"

namespace keyframe {
class FeatureParallelExecutor;

struct LoopQueryTiming {
  double features_ms = 0;
  double vocabulary_ms = 0;
  double index_ms = 0;
};

class GlobalLoopDetector {
 public:
  GlobalLoopDetector(const Camera& camera,
                     const std::filesystem::path& vocabulary_path,
                     FeatureParallelExecutor* parallel = nullptr,
                     int loop_features = 2000,
                     std::shared_ptr<const StereoModelContext> raw = {});

  void SetMonocular(bool monocular) { monocular_ = monocular; }
  std::vector<LoopPlace> QueryAndRemember(
      const StereoImages& images, const StereoFrame& frame, int ordinal,
      int query_stride = 1, LoopQueryTiming* timing = nullptr,
      const std::vector<Landmark>* map_points = nullptr);
  const LoopFeatures& Features(int frame) const;
  bool HasFeatures(int frame) const { return features_.count(frame) != 0; }
  void Clear();
  void Accepted(int ordinal);

 private:
  Camera camera_;
  LoopVocabulary vocabulary_;
  LoopPlaceIndex index_;
  FeatureParallelExecutor* parallel_ = nullptr;
  int loop_features_ = 2000;
  std::shared_ptr<const StereoModelContext> raw_;
  bool monocular_ = false;
  std::map<int, LoopFeatures> features_;
  struct CandidateStreak {
    int ordinal;
    int hits;
  };
  std::vector<CandidateStreak> previous_candidates_;
  int previous_query_ordinal_ = -1;
  int last_accepted_ordinal_ = -1;
};

}  // namespace keyframe

#endif  // TIGER_VSLAM_GLOBAL_LOOP_DETECTOR_H_
