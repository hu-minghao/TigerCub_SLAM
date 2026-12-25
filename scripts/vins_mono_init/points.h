#pragma once
#include <Eigen/Dense>
#include <map>
#include <opencv2/core.hpp>
#include <utility>
#include <vector>

#include "wire.h"
using Points =
    std::map<int, std::vector<std::pair<int, Eigen::Matrix<double, 7, 1>>>>;
void configureCamera(const Rig&, int count, int dist);
bool extractFeatures(const cv::Mat&, const cv::Mat&, double stamp, bool publish,
                     Points&);
