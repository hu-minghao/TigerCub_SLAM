#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "tiger_vslam/frontend_telemetry.h"

namespace keyframe {
namespace {
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::vector<std::string> Split(const std::string& line) {
  std::vector<std::string> fields;
  size_t begin = 0;
  for (size_t end = line.find(','); end != std::string::npos;
       end = line.find(',', begin)) {
    fields.push_back(line.substr(begin, end - begin));
    begin = end + 1;
  }
  fields.push_back(line.substr(begin));
  return fields;
}

void MeasuresReturnValuesAndSeparatesBundleBreakdown() {
  const auto output = std::filesystem::temp_directory_path() /
                      "keyframe_frontend_telemetry_test";
  std::filesystem::remove_all(output);
  FrontendTelemetry telemetry(output, true);
  Check(telemetry.Measure(FrontendStage::kRead, [] { return 17; }) == 17,
        "Measure must preserve callable return value");
  telemetry.AddBundle(BundleTiming{1, 2, 3});
  telemetry.Add(FrontendStage::kPose, 4);
  telemetry.WriteFrame(0, 10);
  std::ifstream input(output / "frontend_stages.csv");
  const std::string contents((std::istreambuf_iterator<char>(input)), {});
  Check(contents.find("candidate_tracking_ms") != std::string::npos,
        "Temporal candidate tracking and replenishment must be measured");
  Check(contents.find("snapshot_ms,unattributed_ms") != std::string::npos,
        "Snapshot construction must have a separate measured stage");
  Check(contents.find("read_ms") != std::string::npos,
        "Stage output must name read duration");
  Check(contents.find("local_ba_build_ms") != std::string::npos,
        "Stage output must include BA breakdown");
  Check(contents.find("10") != std::string::npos,
        "Stage output must include frontend total");
  const auto newline = contents.find('\n');
  const auto row_end = contents.find('\n', newline + 1);
  const std::vector<std::string> fields =
      Split(contents.substr(newline + 1, row_end - newline - 1));
  const auto header = Split(contents.substr(0, newline));
  const auto unattributed =
      std::find(header.begin(), header.end(), "unattributed_ms");
  Check(unattributed != header.end() && fields.size() == header.size(),
        "Stage row must match the telemetry header");
  double stage_total = 0;
  for (size_t i = 1; i <= static_cast<size_t>(unattributed - header.begin());
       ++i)
    stage_total += std::stod(fields.at(i));
  Check(header.back() == "frontend_total_ms" &&
            std::abs(stage_total - std::stod(fields.back())) < 1e-8,
        "Stage rows must aggregate to the old frontend total");
  std::filesystem::remove_all(output);
}

void DisabledDoesNotCreateOutput() {
  const auto output = std::filesystem::temp_directory_path() /
                      "keyframe_frontend_telemetry_disabled_test";
  std::filesystem::remove_all(output);
  FrontendTelemetry telemetry(output, false);
  Check(telemetry.Measure(FrontendStage::kRead, [] { return 23; }) == 23,
        "Disabled Measure must preserve callable return value");
  Check(!std::filesystem::exists(output),
        "Disabled telemetry must not create files");
}
}  // namespace
}  // namespace keyframe

int main() {
  keyframe::MeasuresReturnValuesAndSeparatesBundleBreakdown();
  keyframe::DisabledDoesNotCreateOutput();
}
