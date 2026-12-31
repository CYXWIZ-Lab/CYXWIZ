#pragma once
#include "studio_controlled_replay.h"

namespace cyxwiz::paired {
enum class Mode { Rows, Future, Padding, Reset };
enum class Prior { Reversed, Opposite, Shifted };
struct Settings {
    Mode mode = Mode::Rows;
    int node = -1;
    size_t sample = 0, position = 0; // zero selects the first legal edit
    bool freeze_labels = false;
    Prior prior = Prior::Reversed;
};
struct Call {
    int node = -1, pin = -1;
    std::string name;
    size_t rows = 0, checked_rows = 0;
    bool loss = false;
    std::vector<float> a, b; // B in execution order
    size_t Width() const { return rows ? a.size() / rows : 0; }
};
struct Point {
    size_t call = 0, offset = 0;
};
struct Tolerance {
    double absolute = 1e-5, relative = 1e-4;
    bool Valid() const;
    double Limit(double a) const;
};
struct Counts {
    size_t checked = 0, different = 0;
    double peak = 0;
};
struct Report : Counts {
    std::optional<Point> first;
    std::vector<Counts> path;
};
struct Result {
    std::string error, device;
    Settings settings;
    std::vector<Call> calls;
    std::vector<int> labels;
    std::vector<float> features;
    size_t rows = 0, samples = 0, length = 0, window = 0;
    bool causal = false, complete = false;
    float original = 0, changed = 0;
    size_t compared = 0, read_bytes = 0, snapshot_bytes = 0;
    double peak = 0, elapsed_ms = 0;
    size_t ValueBytes() const;
    size_t BRow(size_t row) const;
    double Difference(const Call &call, size_t offset) const;
    Report Compare(Tolerance tolerance) const;
};
Result Evaluate(const controlled::Recipe &, controlled::Source, Settings, const std::atomic_bool &);
Result Read(const controlled::Request &, Settings, const std::atomic_bool &);
} // namespace cyxwiz::paired
