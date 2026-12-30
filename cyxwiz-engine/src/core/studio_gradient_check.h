#pragma once
#include "studio_controlled_replay.h"
#include <array>
namespace cyxwiz::gradient {
enum class Kind { Input, Output, Weight, Bias };
struct Target {
    int node = -1, pin = -1;
    Kind kind = Kind::Output;
    size_t rows = 0, cols = 0;
    std::string label;
    bool operator==(const Target&) const = default;
};
struct Settings {
    Target target;
    size_t offset = 0;
    double step = .01, tolerance = .02;
    bool vector = false, reference = true;
};
enum class Status { Agree, Different, Boundary, Flat, Rounding, Invalid };
struct Probe {
    double step = 0, minus = 0, plus = 0, slope = 0, absolute = 0, relative = 0;
    Status status = Status::Invalid;
};
struct Branch {
    int node = -1;
    std::string name, path;
    double weight = 0, loss = 0, contribution = 0;
    bool included = false;
    Target input;
};
struct Risk {
    float time;
    bool event;
    size_t at_risk, included;
};
struct Result {
    std::string error, device;
    std::vector<Target> choices;
    Settings settings;
    std::array<Probe, 5> probes{};
    std::vector<Branch> heads;
    std::vector<Risk> risk;
    std::vector<float> saved, gradient;
    Target shared, prediction;
    float probe_origin = 0;
    double peak = 0, base = 0, backward = 0, elapsed_ms = 0, range = 0;
    size_t calls = 0, compared = 0, read_bytes = 0, reads = 0, snapshot_bytes = 0;
    bool complete = false;
    size_t ValueBytes() const;
};
Probe Compare(double step, double minus, double base, double plus, double backward, double tolerance,
              bool boundary);
std::pair<std::string, std::string> Describe(Status flag);
double Direction(const Settings& s, size_t index);
Result Evaluate(const controlled::Recipe&, controlled::Source, Settings, const std::atomic_bool&);
Result Read(const controlled::Request&, Settings, const std::atomic_bool&);
} // namespace cyxwiz::gradient
