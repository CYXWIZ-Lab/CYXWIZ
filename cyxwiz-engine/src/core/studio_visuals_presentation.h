#pragma once

#include "studio_debugger_presentation.h"
#include "studio_recording.h"
#include "studio_visual_store.h"
#include <optional>

namespace cyxwiz::backward_history { struct Event; struct Pass; }

namespace cyxwiz::studio_visuals {

struct Change {
    int target = -1, before = -1, after = -1;
    double from = 0, to = 0;
    double Points() const { return 100. * (to - from); }
};
struct Comparison {
    std::vector<Change> items;
    size_t classes = 0, represented = 0, flips = 0, paired = 0;
    std::string reason;
};
Comparison Compare(const Output& a, const Output& b, const std::vector<float>& labels,
                   const std::string& rule, size_t source_count);
std::string Probability(double p);
std::string Points(double delta);

struct Evaluation {
    std::string project, rule;
    uint64_t revision = 0;
    int source = -1;
    std::vector<int64_t> rows;
    std::vector<int> parts;
    std::vector<float> labels;
    std::vector<size_t> shape;
};
void Verify(Frame&, const Evaluation&, const Head*);
Comparison CompareFrames(const Frame&, const Frame&, const Evaluation&);
std::optional<size_t> SameItem(const Frame& from, size_t row, const Frame& to);
std::vector<size_t> Filter(const Comparison&, int filter);

struct Coverage {
    size_t width = 0, saved = 0;
    float peak = 0, shared = 0;
    bool paired = false, changed = false;
    int target = -1, peer_target = -1;
};
Coverage Measure(const backward_history::Pass& pass, size_t event, size_t slot,
                 const backward_history::Pass* peer);
std::optional<size_t> FindEvent(const backward_history::Pass& pass, const backward_history::Event& key);

struct Path {
    DebuggerGraphLayout layout;
    std::map<int, size_t> first;
    std::map<int, size_t> boxes;
    std::vector<RecordedEdge> wires;
};
Path MakePath(const StudioRecording& graph, const backward_history::Pass& pass);
bool Highlights(const RecordedEdge& wire, const backward_history::Event& event);
} // namespace cyxwiz::studio_visuals
