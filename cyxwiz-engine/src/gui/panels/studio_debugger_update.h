#pragma once
#include <memory>
#include <string>
#include <vector>
#include <cstdint>

namespace cyxwiz {
struct TrainingRunRecord;
struct StudioRecording;
namespace studio_update {
struct View;
struct Selection {
    std::string name;
    std::vector<size_t> shape;
    int offset=0;
};
bool Draw(std::shared_ptr<View>& view, const TrainingRunRecord& run, const StudioRecording& graph,
          int epoch, Selection& selection, bool& precision);
void CaptureOption();
bool CaptureEnabled();
}
}
