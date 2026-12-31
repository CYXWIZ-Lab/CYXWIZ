#include "studio_visuals_presentation.h"
#include "backward_history.h"
#include "sample_trace_presentation.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

namespace cyxwiz::studio_visuals {
namespace bh = backward_history;
namespace st = sample_trace;

Comparison Compare(const Output& a, const Output& b, const std::vector<float>& labels,
                   const std::string& rule, size_t source_count) {
    Comparison result;
    if (a.project != b.project || a.revision != b.revision || a.module != b.module ||
        a.node != b.node || a.call != b.call || a.port != b.port) {
        result.reason = "The saved outputs belong to different graphs, calls or ports.";
    } else if (!a.rows || a.rows > 256 || a.rows != b.rows || a.classes < 2 ||
               a.classes > 4096 || a.classes != b.classes || a.rows * a.classes > 65536 ||
               a.scores.size() != a.rows * a.classes || a.scores.size() != b.scores.size() ||
               (source_count && source_count != a.rows)) {
        result.reason = "The saved class scores do not align with the fixed items.";
    } else {
        result.classes = a.classes;
        std::set<int> seen;
        for (size_t i = 0; i < a.rows; ++i) {
            const int target = st::Target(labels, a.rows, i, a.classes);
            auto& row = result.items.emplace_back();
            if (target < 0) continue;
            const auto read = [&](const Output& output) {
                auto first = output.scores.begin() + i * a.classes;
                return st::Predict({first, first + a.classes}, rule, target);
            };
            const auto x = read(a), y = read(b);
            if (x.best < 0 || y.best < 0) continue;
            row = {target, x.best, y.best, x.probabilities[target], y.probabilities[target]};
            seen.insert(target);
            ++result.paired;
            if (x.best != y.best) ++result.flips;
        }
        result.represented = seen.size();
        if (seen.empty()) result.reason = "No paired class scores with known targets. Inspect the saved outputs in Node replay.";
    }
    return result;
}

void Verify(Frame& f, const Evaluation& fixed, const Head* head) {
    const auto& out = f.output;
    if (out.scores.empty()) return;
    if (!head || f.legacy) {
        f.rows = fixed.rows;
        f.parts = fixed.parts;
        f.source = fixed.source;
        if (!head) f.rule = fixed.rule;
    }
    if (head && (fixed.project.empty() || !fixed.revision || out.project != fixed.project ||
                 out.revision != fixed.revision || out.node != head->node || f.pin != head->pin)) {
        f.reason = "The recorded graph, revision or output pin differs. Inspect this tensor separately.";
        return;
    }
    f.aligned = f.rows == fixed.rows && f.parts == fixed.parts && f.source == fixed.source &&
        f.source >= 0 && f.rows.size() == out.rows && f.parts.size() == out.rows;
    std::set<std::pair<int,int64_t>> seen;
    for (size_t i = 0; f.aligned && i < out.rows; ++i)
        f.aligned = f.rows[i] >= 0 && f.parts[i] >= 0 && f.parts[i] <= 2 &&
                    seen.emplace(f.parts[i], f.rows[i]).second;
    if (!f.reason.empty()) return;
    if (head && !f.aligned)
        f.reason = "The source, split or fixed row order cannot be verified. Inspect each epoch separately.";
    else if (f.rule != "softmax" && f.rule != "probabilities")
        f.reason = "No supported class rule was saved. Inspect the recorded output.";
    else if (head && !(((fixed.shape == std::vector<size_t>{out.rows} ||
                        fixed.shape == std::vector<size_t>{out.rows, 1}) && fixed.labels.size()==out.rows) ||
                       (fixed.shape == std::vector<size_t>{out.rows, out.classes} &&
                        fixed.labels.size()==out.rows*out.classes)))
        f.reason = "The fixed targets do not match this head.";
}

Comparison CompareFrames(const Frame& a, const Frame& b, const Evaluation& fixed) {
    Comparison result;
    if (!a.reason.empty()) result.reason = a.reason;
    else if (!b.reason.empty()) result.reason = b.reason;
    else if (a.pin != b.pin || a.rule != b.rule)
        result.reason = "The output pin or class rule changed between epochs.";
    else if (a.output.call != b.output.call || a.output.module != b.output.module)
        result.reason = "The two captures refer to different module calls.";
    else return Compare(a.output, b.output, fixed.labels, a.rule, fixed.rows.size());
    return result;
}

std::optional<size_t> SameItem(const Frame& from, size_t row, const Frame& to) {
    if (from.output.project != to.output.project || from.output.revision != to.output.revision ||
        from.source < 0 || from.source != to.source || row >= from.rows.size() ||
        row >= from.parts.size() || from.rows[row] < 0 || from.parts[row] < 0 || from.parts[row] > 2)
        return {};
    auto find = [&](const Frame& f) -> std::optional<size_t> {
        if (f.rows.size() != f.output.rows || f.parts.size() != f.rows.size()) return {};
        std::optional<size_t> match;
        for (size_t i = 0; i < f.rows.size(); ++i) {
            if (f.rows[i] != from.rows[row] || f.parts[i] != from.parts[row]) continue;
            if (match) return {};
            match = i;
        }
        return match;
    };
    return find(from) == row ? find(to) : std::nullopt;
}

std::vector<size_t> Filter(const Comparison& data, int filter) {
    std::vector<size_t> indices;
    for (size_t i = 0; i < data.items.size(); ++i) {
        const auto& row = data.items[i];
        if (!filter || (row.target >= 0 && (filter == 1 ? row.before != row.after : row.to < row.from)))
            indices.push_back(i);
    }
    return indices;
}

std::string Probability(double p) {
    char s[48];
    std::snprintf(s, sizeof s, "%.6f%%", 100. * p);
    if (p > 0 && std::string(s) == "0.000000%") return "<0.000001%";
    if (p < 1 && std::string(s) == "100.000000%") return ">99.999999%";
    return s;
}

std::string Points(double delta) {
    if (!delta) return "0.00000 pp";
    char s[48];
    std::snprintf(s, sizeof s, std::abs(delta) < .00001 ? "%+.4g pp" : "%+.5f pp", delta);
    return s;
}

std::optional<size_t> FindEvent(const bh::Pass& pass, const bh::Event& key) {
    if (key.node < 0 || key.pin < 0) return {};
    std::optional<size_t> found;
    for (size_t i = 0; i < pass.events.size(); ++i) {
        const auto& e = pass.events[i];
        if (e.node == key.node && e.pin == key.pin && e.input == key.input &&
            e.call == key.call && e.module == key.module && e.slot == key.slot) {
            if (found) return {};
            found = i;
        }
    }
    return found;
}

Coverage Measure(const bh::Pass& pass, size_t index, size_t slot, const bh::Pass* peer) {
    Coverage c;
    if (index >= pass.events.size() || slot >= pass.rows.size()) return c;
    const auto& e = pass.events[index];
    if (e.Structural()) return c;
    const auto slice = st::Gradient(e.values, e.shape, pass.rows.size(), slot);
    if (!slice.width) return c;
    c.width = slice.width;
    c.saved = slice.values.size();
    c.peak = c.shared = st::Scale(e.values);
    const auto target = [slot](const bh::Pass& p) {
        return p.columns ? st::Target(p.targets, p.rows.size(), slot, p.columns) : -1;
    };
    c.target = target(pass);
    if (!peer || pass.run.empty() || pass.run != peer->run || pass.epoch == peer->epoch ||
        pass.dataset != peer->dataset || pass.partition != peer->partition ||
        pass.rows.size() != peer->rows.size() || FindEvent(pass, e) != index) return c;
    const auto match = FindEvent(*peer, e);
    if (!match) return c;
    const auto& other = peer->events[*match];
    if (other.Structural() || e.shape != other.shape || e.op != other.op || e.dtype != other.dtype ||
        !st::Gradient(other.values, other.shape, peer->rows.size(), slot).width) return c;
    c.paired = true;
    c.changed = pass.rows[slot] != peer->rows[slot];
    c.peer_target = target(*peer);
    c.shared = std::max(c.peak, st::Scale(other.values));
    return c;
}

Path MakePath(const StudioRecording& graph, const bh::Pass& pass) {
    Path path;
    std::vector<DebuggerGraphNodeInput> nodes;
    std::vector<DebuggerGraphLinkInput> links;
    for (size_t i = 0; i < pass.events.size(); ++i) {
        const int id = pass.events[i].node;
        if (id >= 0) path.first.emplace(id, i);
    }
    std::set<std::array<int, 3>> pins;
    std::map<std::pair<int, int>, int> sources;
    for (const auto& n : graph.nodes) {
        if (!path.first.count(n.id) || !path.boxes.emplace(n.id, nodes.size()).second) continue;
        nodes.push_back({n.id, n.name});
        for (const auto& p : n.pins) pins.insert({n.id, p[0], p[1]});
    }
    for (const auto& w : graph.edges) ++sources[{w[2], w[3]}];
    for (const auto& w : graph.edges) {
        if (!pins.count({w[0], 1, w[1]}) || !pins.count({w[2], 0, w[3]}) ||
            sources[{w[2], w[3]}] != 1) continue;
        path.wires.push_back(w);
        links.push_back({w[0], w[2]});
    }
    // Use dependency depths, independent of stale or overlapping canvas positions.
    path.layout = LayoutDebuggerGraph(nodes, links, 1.f, 1.f, 0.f, 0.f);
    return path;
}

bool Highlights(const RecordedEdge& w, const bh::Event& e) {
    if (e.pin < 0 || e.note == "Unwired") return false;
    if (!e.input) return e.node == w[0] && e.pin == w[1];
    return e.node == w[2] && e.pin == w[3] &&
        (e.source < 0 || (e.source == w[0] && (e.output < 0 || e.output == w[1])));
}
} // namespace cyxwiz::studio_visuals
