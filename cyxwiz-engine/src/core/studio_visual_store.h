#pragma once

#include <cstdint>
#include <string>
#include <optional>
#include <vector>

namespace cyxwiz {
struct StudioRecording;
struct TrainingConfiguration;
struct TrainingRunRecord;
class LayerCapture;
}

namespace cyxwiz::studio_visuals {
struct Head {
    int loss = -1, input = -1, node = -1, pin = -1;
    int target = -1, source = -1, labels = -1;
    std::string name;
};
std::vector<Head> Heads(const StudioRecording& graph);
bool SaveFixedCapture(const LayerCapture&, const TrainingRunRecord&, const TrainingConfiguration&,
                      const std::string& run, const std::string& label, std::string* error);
struct Output {
    std::string project, port;
    uint64_t revision = 0;
    int node = -1;
    size_t module = 0, call = 0, rows = 0, classes = 0;
    std::vector<float> scores;
};
struct Frame {
    Output output;
    int pin = -1, source = -1;
    std::vector<int64_t> rows;
    std::vector<int> parts;
    std::string rule, reason;
    bool legacy = false, aligned = false;
};
// Read only this route on a worker. A null head denotes a single final output.
Frame ReadFrame(const std::string& run, int epoch, const Head* head);
}
