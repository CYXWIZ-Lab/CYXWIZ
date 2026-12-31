#pragma once

#include "studio_recording.h"
#include <atomic>
#include <memory>
#include <optional>

namespace cyxwiz {
class LayerCapture;
struct TrainingRunRecord;

namespace controlled {
// Only immutable graph metadata crosses from the editor to the reader.
struct Recipe {
    StudioRecording graph;
    std::map<int, std::map<std::string, std::string>> losses;
    std::map<int, std::map<std::string, std::string>> sequences;
};
Recipe Describe(StudioRecording graph, const std::vector<gui::MLNode>& nodes);
enum class Mode { Verify, Mask, Weight, Replace };
struct Edit {
    Mode mode = Mode::Verify;
    int node = -1, pin = -1; // consumer input, loss node, or activation output
    float weight = 0;
};
struct Call {
    int node = -1, in = -1, out = -1, parent = -1;
    std::string name;
    bool relu = false, branch = false, changed = false;
    std::vector<float> saved_in, saved_out, input, output, trial_in, trial_out;
};
struct Scores {
    float weight = 0;
    double mean = 0;
    std::vector<float> probability, loss;
    std::vector<int> prediction;
    double Contribution() const { return weight * mean; }
};
struct Head {
    int node = -1, source = -1;
    std::string name;
    Scores base, trial;
};
struct Difference {
    int call;
    bool output;
    size_t offset;
};
inline constexpr double kTolerance = 1e-5;
struct Result {
    std::string error, device;
    std::vector<Call> path;
    std::vector<Head> heads;
    std::vector<int> targets;
    std::optional<Difference> mismatch;
    size_t compared = 0, read_bytes = 0, snapshot_bytes = 0;
    double peak = 0, elapsed_ms = 0;
    bool verified = false, applied = false;
    size_t ValueBytes() const;
};
struct Source {
    const TrainingRunRecord& run;
    const LayerCapture& capture;
};
Result Evaluate(const Recipe& recipe, Source fixed, Edit edit, std::optional<Source> reference,
                const std::atomic_bool& cancel);
struct Request {
    Recipe recipe;
    std::string run, label, reference_run, reference_label;
    Edit edit;
};
// Call on a reader task. Device arrays are created and destroyed on that task.
Result Read(const Request& request, const std::atomic_bool& cancel);
} // namespace controlled
} // namespace cyxwiz
