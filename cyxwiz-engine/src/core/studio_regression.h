#pragma once

#include "studio_controlled_replay.h"
#include <filesystem>

namespace cyxwiz::regression {
enum class Rule { Isolation, Bias, ZeroWeight };
struct Step {
    int node, input, output, parent; // parent node, -1 for the shared loader
    bool relu;
};
struct Definition {
    Rule rule = Rule::Isolation;
    std::vector<Step> path;
    controlled::Edit edit;
    int watch = -1, pin = -1;
    double tolerance = controlled::kTolerance;
    std::string device; // exact ArrayFire route
    // Local tests only. No run id, graph text, learned weights or example values.
    std::string binding;
    int epoch = 0;
    size_t items = 2, width = 3;
    std::map<int, float> coefficients;
    bool Local() const { return !binding.empty(); }
};
struct Choices {
    std::vector<Definition> tests;
    std::string reason;
};
// Reader task, after the exact edit was applied. Never called from training.
Choices Describe(const controlled::Request&, const controlled::Result&, int epoch);
Definition Portable(Definition);
std::string Encode(const Definition&, bool pretty = false);
std::optional<Definition> Decode(const std::string&);
std::filesystem::path LastTest();
bool Save(const Definition&);
std::optional<Definition> Load(const std::filesystem::path&);
enum class Status { Passed, Failed, Blocked, Skipped, Cancelled };
struct Check {
    size_t index = 0;
    double expected = 0, actual = 0;
};
struct Outcome {
    Status status = Status::Blocked;
    std::string message;
    size_t compared = 0;
    double peak = 0;
    std::optional<Check> first;
    std::vector<Check> examples;
};
struct Report {
    Outcome current;
    std::optional<Outcome> control;
    size_t baseline = 0;
    std::string device;
};
// Local runs must be explicitly rebound. A GUI caller also supplies its current
// graph.
Report Run(const Definition&, const std::string& run, const StudioRecording* current,
           const std::atomic_bool& stop);
int Command(int argc, char** argv, const std::filesystem::path& launch_dir);
} // namespace cyxwiz::regression
