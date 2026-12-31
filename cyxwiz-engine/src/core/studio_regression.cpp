#include "studio_regression.h"
#include "atomic_json_file.h"
#include "debug_run_paths.h"
#include "layer_capture_store.h"
#include "sha256_digest.h"

#include <algorithm>
#include <cmath>
#include <set>

namespace cyxwiz::regression {
namespace {
using Json = nlohmann::json;
using Mode = controlled::Mode;
constexpr size_t kMaxDefinition = 32768;

bool DeviceName(const std::string& name) {
    for (const auto* prefix : {"CPU ", "CUDA ", "OpenCL "}) {
        const size_t begin = std::char_traits<char>::length(prefix);
        if (name.compare(0, begin, prefix) == 0 && name.size() > begin && name.size() <= begin + 3 &&
            name.find_first_not_of("0123456789", begin) == std::string::npos &&
            (name[begin] != '0' || name.size() == begin + 1))
            return true;
    }
    return false;
}

// Bind a local slot to the verified evaluation without serializing a run name
// or any tensor.
std::string Binding(const controlled::Request& request, const controlled::Result& result) {
    Sha256Hasher hash;
    std::string error, id;
    auto add = [&](const auto& data) {
        const auto bytes = data.size() * sizeof(*data.data());
        return hash.Update(std::to_string(bytes) + "/", error) &&
               hash.Update({reinterpret_cast<const char*>(data.data()), bytes}, error);
    };
    const auto& graph = request.recipe.graph;
    if (!add(request.run) || !add(request.label) || !add(graph.project) ||
        !add(std::to_string(graph.replay_revision ? graph.replay_revision : graph.revision)) ||
        !add(graph.edges) || !add(result.targets))
        return {};
    for (const auto& h : result.heads) {
        if (!add(std::to_string(h.node)) ||
            !hash.Update({reinterpret_cast<const char*>(&h.base.weight), sizeof(h.base.weight)}, error))
            return {};
    }
    for (const auto& c : result.path) {
        if (!add(std::to_string(c.node) + "/" + std::to_string(c.in) + "/" + std::to_string(c.out)) ||
            !add(c.saved_in) || !add(c.saved_out))
            return {};
    }
    return hash.Finish(id, error) ? id : std::string{};
}

bool Valid(const Definition& d) {
    if (d.path.empty() || d.path.size() > 128 || !std::isfinite(d.tolerance) || d.tolerance < 0 ||
        d.tolerance > 0.01 || !DeviceName(d.device) || d.items < 1 || d.items > 4096 || d.width < 1 ||
        d.items * d.width > (1u << 20) || d.width > (1u << 20) || d.edit.node < 0 || d.edit.weight != 0)
        return false;
    if (d.Local()) {
        if (d.binding.size() != 64 || d.binding.find_first_not_of("0123456789abcdef") != std::string::npos ||
            d.epoch <= 0 || d.coefficients.empty() || d.coefficients.size() > 16)
            return false;
        for (const auto& [loss, w] : d.coefficients)
            if (loss < 0 || !std::isfinite(w) || w < 0) return false;
    } else if (d.epoch || !d.coefficients.empty() || d.items != 2 || d.width != 3)
        return false;
    std::map<int, const Step*> seen;
    int branches = 0, leaves = 0;
    std::map<int, int> children;
    for (const auto& s : d.path) {
        if (s.node < 0 || s.input < 0 || s.output < 0 || seen.count(s.node) ||
            (seen.empty() ? s.parent != -1 : !seen.count(s.parent)))
            return false;
        seen.emplace(s.node, &s);
        if (++children[s.parent] == 2) ++branches;
    }
    for (const auto& s : d.path)
        if (!children[s.node]) ++leaves;
    if (!seen.count(d.watch) || seen.at(d.watch)->output != d.pin || children[d.watch]) return false;
    if (d.rule == Rule::ZeroWeight)
        return d.edit.mode == Mode::Weight && d.edit.pin == -1 && !seen.count(d.edit.node) && leaves == 1 &&
               (!d.Local() || d.coefficients.count(d.edit.node));
    if (d.edit.mode != Mode::Mask || !seen.count(d.edit.node) || children[d.edit.node] || branches != 1 ||
        leaves != 2)
        return false;
    const auto& c = *seen.at(d.edit.node);
    if (c.input != d.edit.pin || c.parent < 0 || children[c.parent] != 2 || d.path.size() < 3 ||
        d.path[d.path.size() - 2].parent != c.parent || d.path.back().parent != c.parent)
        return false;
    return d.rule == Rule::Bias ? c.node == d.watch && !c.relu : d.rule == Rule::Isolation && c.node != d.watch;
}

Json Document(const Definition& d) {
    Json path = Json::array();
    for (const auto& s : d.path)
        path.push_back({s.node, s.input, s.output, s.parent, s.relu ? "relu" : "dense"});
    const char* rule = d.rule == Rule::Isolation ? "sibling_unchanged"
                       : d.rule == Rule::Bias    ? "preserve_bias"
                                                 : "zero_weight_keep_probabilities";
    Json doc = {{"schema", "cyxwiz.studio.regression.v1"},
                {"source", d.Local() ? "local" : "generated_pair.v1"},
                {"expect", rule},
                {"absolute_error", d.tolerance},
                {"device", d.device},
                {"dtype", "float32"},
                {"path", std::move(path)},
                {"watch", {{"node", d.watch}, {"output", d.pin}, {"call", 1}, {"shape", {d.items, d.width}}}}};
    if (d.rule == Rule::ZeroWeight)
        doc["edit"] = {{"loss", d.edit.node}, {"weight", 0}};
    else
        doc["edit"] = {{"consumer", d.edit.node}, {"input", d.edit.pin}, {"mask", 0}};
    if (d.Local()) {
        doc["binding"] = d.binding;
        doc["epoch"] = d.epoch;
        auto& loss = doc["loss_coefficients"] = Json::array();
        for (const auto& [node, weight] : d.coefficients) loss.push_back({node, weight});
    }
    return doc;
}
} // namespace

Choices Describe(const controlled::Request& req, const controlled::Result& r, int epoch) {
    Choices out;
    if (!r.applied || !r.verified || !r.error.empty() || r.targets.empty() || epoch < 1 ||
        req.label != EpochCaptureLabel(epoch) || req.run.empty() || r.path.size() > 128) {
        out.reason = "Verify the baseline and apply an experiment first.";
        return out;
    }
    if (req.edit.mode != Mode::Mask && !(req.edit.mode == Mode::Weight && req.edit.weight == 0)) {
        out.reason = "Mask one branch or set a loss weight to zero to create a test.";
        return out;
    }
    Definition base;
    base.device = r.device;
    base.binding = Binding(req, r);
    base.edit = req.edit;
    base.epoch = epoch;
    base.items = r.targets.size();
    for (const auto& h : r.heads) base.coefficients.emplace(h.node, h.base.weight);
    auto add = [&](Rule rule, int edited, int watched) {
        Definition d = base;
        d.rule = rule;
        const auto& c = r.path.at(watched);
        d.watch = c.node;
        d.pin = c.out;
        d.width = c.output.size() / d.items;
        std::set<int> required;
        for (int i : {edited, watched}) {
            while (i >= 0 && required.insert(i).second) i = r.path.at(i).parent;
        }
        for (int i : required) {
            const auto& p = r.path.at(i);
            d.path.push_back({p.node, p.in, p.out, p.parent < 0 ? -1 : r.path.at(p.parent).node, p.relu});
        }
        if (Valid(d)) out.tests.push_back(std::move(d));
    };
    if (req.edit.mode == Mode::Weight) {
        for (const auto& h : r.heads)
            if (h.node == req.edit.node && h.trial.weight == 0 && h.base.weight > 0)
                add(Rule::ZeroWeight, h.source, h.source);
    } else {
        for (int i = 0; i < int(r.path.size()); ++i) {
            const auto& c = r.path[i];
            if (c.node != req.edit.node || c.in != req.edit.pin || !c.changed || !c.branch) continue;
            int sibling = -1;
            for (int j = 0; j < int(r.path.size()); ++j)
                if (j != i && r.path[j].parent == c.parent) {
                    sibling = j;
                    add(Rule::Isolation, i, j);
                }
            if (!c.relu && sibling >= 0) add(Rule::Bias, sibling, i);
        }
    }
    if (out.tests.empty())
        out.reason = "Choose a split with two captured consumer calls or a nonzero "
                     "loss to disable.";
    return out;
}

Definition Portable(Definition d) {
    d.binding.clear();
    d.coefficients.clear();
    d.epoch = 0;
    d.items = 2;
    d.width = 3;
    return d;
}
std::string Encode(const Definition& d, bool pretty) {
    if (!Valid(d)) return {};
    return Document(d).dump(pretty ? 2 : -1);
}

std::optional<Definition> Decode(const std::string& text) try {
    if (text.empty() || text.size() > kMaxDefinition) return {};
    const auto obj = Json::parse(text, [](int depth, Json::parse_event_t, Json&) {
        if (depth > 8) throw std::invalid_argument("depth");
        return true;
    });
    Definition d;
    const auto& watch = obj.at("watch");
    watch.at("node").get_to(d.watch);
    watch.at("output").get_to(d.pin);
    watch.at("shape").at(0).get_to(d.items);
    watch.at("shape").at(1).get_to(d.width);
    obj.at("absolute_error").get_to(d.tolerance);
    obj.at("device").get_to(d.device);
    for (const auto& s : obj.at("path")) {
        if (d.path.size() >= 128) return {};
        d.path.push_back({s.at(0).get<int>(), s.at(1).get<int>(), s.at(2).get<int>(), s.at(3).get<int>(),
                          s.at(4) == "relu"});
    }
    const auto& e = obj.at("edit");
    if (obj.at("expect") == "zero_weight_keep_probabilities") {
        d.rule = Rule::ZeroWeight;
        d.edit = {Mode::Weight, e.at("loss").get<int>(), -1, 0};
    } else {
        d.rule = obj.at("expect") == "preserve_bias" ? Rule::Bias : Rule::Isolation;
        d.edit = {Mode::Mask, e.at("consumer").get<int>(), e.at("input").get<int>()};
    }
    if (obj.at("source") == "local") {
        obj.at("binding").get_to(d.binding);
        obj.at("epoch").get_to(d.epoch);
        for (const auto& p : obj.at("loss_coefficients"))
            d.coefficients.emplace(p.at(0).get<int>(), p.at(1).get<float>());
    }
    // Accept only our closed, versioned compact or pretty serialization. This
    // also rejects duplicate keys, unreviewed fields and narrowing numeric
    // conversions.
    if (!Valid(d) || (text != Encode(d) && text != Encode(d, true))) return {};
    return d;
} catch (const std::exception&) {
    return {};
}

std::filesystem::path LastTest() {
    const auto root = GetDebugRunRoot();
    return root.empty() ? std::filesystem::path{} : root / "regression" / "last.json";
}
bool Save(const Definition& d) try {
    const auto path = LastTest();
    if (path.empty() || !Valid(d) || Encode(d, true).size() > kMaxDefinition) return false;
    std::filesystem::create_directories(path.parent_path());
    return WriteJsonFileAtomically(path, Document(d));
} catch (const std::exception&) {
    return false;
}

std::optional<Definition> Load(const std::filesystem::path& path) try {
    if (!std::filesystem::is_regular_file(path) || std::filesystem::file_size(path) > kMaxDefinition + 2)
        return {};
    std::ifstream f(path);
    std::string text(kMaxDefinition + 2, 0);
    f.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (!f.eof() || f.bad()) return {};
    text.resize(static_cast<size_t>(f.gcount()));
    if (!text.empty() && text.back() == '\n') text.pop_back();
    if (!text.empty() && text.back() == '\r') text.pop_back();
    return Decode(text);
} catch (const std::exception&) {
    return {};
}
} // namespace cyxwiz::regression
