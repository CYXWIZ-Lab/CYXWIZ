#include "training_difference.h"
#include "backward_history.h"
#include "checkpoint_payload_io.h"
#include "layer_capture_store.h"
#include "studio_recording.h"
#include "training_checkpoint.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <tuple>

namespace cyxwiz::training_difference {
using std::to_string;

Error Measure(double a, double b, const Request& q) {
    const double delta = std::abs(b - a), limit = q.absolute + q.relative * std::abs(a);
    const double relative = a ? delta / std::abs(a) : (b ? std::numeric_limits<double>::infinity() : 0.);
    return {delta, relative, limit, !std::isfinite(a) || !std::isfinite(b) || delta > limit};
}

std::string Coordinate(const std::vector<size_t>& shape, size_t index) {
    std::string result;
    for (auto i = shape.rbegin(); i != shape.rend(); ++i) {
        if (!*i) return "?";
        result = to_string(index % *i) + (result.empty() ? "" : ", " + result);
        index /= *i;
    }
    return "[" + result + "]";
}

Position Report::Next(Position from, bool backwards) const {
    for (int i = from.row; i >= 0 && i < static_cast<int>(rows.size()); i += backwards ? -1 : 1) {
        const auto& offsets = rows[i].hits;
        if (offsets.empty()) continue;
        if (i != from.row) return {i, backwards ? offsets.back() : offsets.front()};
        if (backwards) {
            auto it = std::lower_bound(offsets.begin(), offsets.end(), from.offset);
            if (it != offsets.begin()) return {i, *--it};
        } else {
            auto it = std::upper_bound(offsets.begin(), offsets.end(), from.offset);
            if (it != offsets.end()) return {i, *it};
        }
    }
    return {};
}

namespace {
using Json = nlohmann::json;
void AddCheck(Report& out, std::string label, Status status, std::string detail) {
    out.checks.push_back({std::move(label), std::move(detail), status});
    out.blocked |= status == Status::Block;
    out.uncertain |= status == Status::Unknown;
}
Status Test(bool pass) { return pass ? Status::Match : Status::Block; }

struct Evidence {
    CheckpointManifestV2 manifest;
    TrainingResumeRuntime runtime;
    std::map<int, bool> frozen{};
    std::map<std::string, std::string> providers{};
};

std::optional<Evidence> ReadEvidence(const TrainingRunRecord& run, const std::filesystem::path& root) {
    const auto& id = run.checkpoint_id.empty() ? run.run_id : run.checkpoint_id;
    if (!root.is_absolute() || id.empty() || id == "." || id == ".." ||
        std::filesystem::path(id).filename() != id || id.find(':') != std::string::npos) return {};
    auto path = FindRunCheckpoint(root / "checkpoints" / id, RunCheckpoint::LatestResume);
    if (!path) return {};
    std::string error;
    auto view = OpenCheckpoint(*path, error);
    auto m = LoadCheckpointManifestV2(*path, error);
    if (!view || !m || m->run_id != id || m->kind != "resume" || view->Runtime().in_epoch ||
        m->completed_epoch != view->Runtime().completed_epoch || m->optimizer_step != view->Runtime().optimizer_step_count ||
        view->Summary().run_id != id) return {};
    Evidence e{*m, view->Runtime()};
    auto graph = Json::parse(view->Identity().graph_json, nullptr, false);
    if (graph.contains("nodes")) for (const auto& n : graph["nodes"]) {
        if (n.contains("parameters") && n["parameters"].contains("frozen")) {
            const auto& value = n["parameters"]["frozen"];
            e.frozen[n.at("id").get<int>()] = value == "true" || value == true;
        }
    }
    auto compute = Json::parse(e.runtime.compute_path_json, nullptr, false);
    if (compute.contains("parts")) for (const auto& part : compute["parts"]) {
        auto ran = part.value("ran", "");
        e.providers[part.value("what", "")] = (ran.empty() ? "No provider recorded" : ran) +
                                               std::string(part.value("mixed", false) ? " (mixed)" : "");
    }
    return e;
}

std::string PlanChanges(const TrainingRunPlan& a, const TrainingRunPlan& b) {
    std::string fields;
    auto field = [&](bool differs, const char* name) { if (differs) fields += std::string(" ") + name; };
    field(a.epochs != b.epochs, "epochs");
    field(a.batch_size != b.batch_size, "batch size");
    field(a.grad_accum_steps != b.grad_accum_steps, "accumulation");
    field(a.validation_freq != b.validation_freq, "validation frequency");
    field(a.patience != b.patience, "patience");
    field(a.strict != b.strict, "strict mode");
    field(a.optimizer != b.optimizer || a.optimizer_hyperparameters != b.optimizer_hyperparameters, "optimizer");
    field(a.learning_rate != b.learning_rate, "learning rate");
    field(a.schedule_over_epochs != b.schedule_over_epochs, "schedule");
    field(a.stop_after_steps != b.stop_after_steps || a.stop_after_minutes != b.stop_after_minutes, "stop after");
    field(a.validation_batch_size != b.validation_batch_size, "validation batch size");
    const bool same = std::equal(a.losses.begin(), a.losses.end(), b.losses.begin(), b.losses.end(),
        [](const auto& x, const auto& y) {
            return std::tie(x.node_id, x.label, x.name, x.parameters, x.weight) ==
                   std::tie(y.node_id, y.label, y.name, y.parameters, y.weight);
        });
    field(!same || a.loss != b.loss || a.loss_parameters != b.loss_parameters, "loss");
    return fields;
}

void Align(Report& out, const TrainingRunRecord& a, const TrainingRunRecord& b, const Request& q) {
    auto ga = StudioRecording::Decode(a.studio_graph), gb = StudioRecording::Decode(b.studio_graph);
    const bool project = !ga.project.empty() && ga.project == gb.project;
    AddCheck(out, "Project", Test(project), project ? "Same recorded project." : "Different or missing project identity.");
    const bool local = project && ga.project == StudioProjectKey(q.project);
    auto x = local ? ReadEvidence(a, q.project) : std::nullopt;
    auto y = local ? ReadEvidence(b, q.project) : std::nullopt;
    // Report project and graph separately. A different project always blocks.
    ga.project = gb.project = "comparison";
    auto match = MatchStudioGraph(ga, gb, ga.nodes.empty() ? -1 : ga.nodes.front().id);
    std::string graph = match.allowed ? "Revision " + to_string(ga.revision) + " and wiring match." : match.reason + ".";
    if (x && y) {
        if (x->manifest.graph_fingerprint != y->manifest.graph_fingerprint) {
            match.allowed = false;
            graph += " Saved graph fingerprints differ.";
        }
        for (const auto& node : ga.nodes) {
            bool u = x->frozen[node.id], v = y->frozen[node.id];
            if (u != v) {
                match.allowed = false;
                graph += "\n" + node.name + " #" + to_string(node.id) +
                    (u ? "   A Frozen   B Trainable" : "   A Trainable   B Frozen");
            }
        }
    }
    AddCheck(out, "Graph", Test(match.allowed), graph);
    if (!x || !y) {
        for (auto label : {"Data and split", "Initialization", "Training plan", "Environment", "Resume cursor"})
            AddCheck(out, label, Status::Unknown, "No verified pair of resume checkpoints in the open project. Inspection only.");
        return;
    }
    auto& m = x->manifest;
    auto& n = y->manifest;
    auto& u = x->runtime;
    auto& v = y->runtime;
    bool data = m.dataset_fingerprint == n.dataset_fingerprint && m.partition_fingerprint == n.partition_fingerprint;
    bool exact = u.data_order_exact && v.data_order_exact && !m.dataset_fingerprint.empty() && !m.partition_fingerprint.empty();
    AddCheck(out, "Data and split", data && !exact ? Status::Unknown : Test(data),
          !data ? "Dataset or partition differs." : exact ? "Same dataset, partition and repeatable ordering." : "Order or fingerprint unavailable.");
    bool init = u.model_seed == v.model_seed && u.dataloader_seed == v.dataloader_seed &&
        u.model_seed_drawn == v.model_seed_drawn && u.dataloader_seed_drawn == v.dataloader_seed_drawn &&
        u.initialized_from == v.initialized_from && m.parent_checkpoint_id == n.parent_checkpoint_id;
    auto seeds = [](const auto& r) { return to_string(r.model_seed) + " / " + to_string(r.dataloader_seed); };
    AddCheck(out, "Initialization", init && (u.model_seed < 0 || u.dataloader_seed < 0) ? Status::Unknown : Test(init),
          "Model / loader seeds   A " + seeds(u) + "   B " + seeds(v) +
          (init ? ". Initial weights unverified." : ". Seed settings or starting source differ."));
    auto plan = PlanChanges(u.plan, v.plan);
    AddCheck(out, "Training plan", Test(plan.empty()), plan.empty() ? "Recorded training settings match." : "Changed settings:" + plan);
    auto environment = [](const Evidence& e) {
        return e.runtime.plan.execution_device + "   " + e.manifest.engine_version + "   " +
               e.manifest.backend_version + "   " + e.manifest.precision;
    };
    bool env = environment(*x) == environment(*y);
    std::string detail = "A  " + environment(*x) + "\nB  " + environment(*y);
    const bool recorded = !x->providers.empty() && !y->providers.empty();
    if (recorded) {
        auto keys = x->providers;
        keys.insert(y->providers.begin(), y->providers.end());
        for (const auto& [name, _] : keys) {
            auto& p = x->providers[name];
            auto& r = y->providers[name];
            if (p != r) {
                env = false;
                detail += "\n" + name + "\nA  " + (p.empty() ? "Unrecorded" : p) + "\nB  " + (r.empty() ? "Unrecorded" : r);
            }
        }
    } else detail += "\nProvider history unavailable.";
    AddCheck(out, "Environment", env && !recorded ? Status::Unknown : Test(env), detail);
    bool cursor = m.completed_epoch == n.completed_epoch && m.optimizer_step == n.optimizer_step;
    auto point = [](const auto& c) { return "epoch " + to_string(c.completed_epoch) + ", update " + to_string(c.optimizer_step); };
    AddCheck(out, "Resume cursor", Test(cursor), "A  " + point(m) + "\nB  " + point(n));
    if (cursor) { out.update_epoch = m.completed_epoch; out.update = m.optimizer_step; }
}

using Key = std::tuple<int, size_t, size_t, std::string, int>;
struct Observation {
    Key key;
    std::string name;
    const Tensor* tensor;
};
std::vector<Observation> Outputs(const LayerCapture& capture) {
    std::vector<Observation> rows;
    for (const auto& layer : capture.Layers()) {
        auto add = [&](const std::string& name, int pin, const Tensor* tensor) {
            rows.push_back({{layer.node_id, layer.module_index, layer.invocation, name, pin}, layer.node_name, tensor});
        };
        const auto before = rows.size();
        for (const auto& t : layer.tensors) if (t.role == CapturedTensorRole::Output) {
            int pin = -1;
            for (const auto& port : layer.ports)
                if (port.output && port.tensor_name == t.name) pin = port.pin_id;
            add(t.name, pin, &t.tensor);
        }
        for (const auto& p : layer.ports)
            if (p.output && !p.unavailable.empty()) add(p.tensor_name, p.pin_id, nullptr);
        if (rows.size() == before) add("output", -1, nullptr);
    }
    return rows;
}

bool Read(const Tensor& t, std::vector<double>& values) {
    const auto* data = t.ReadData();
    if (!data || !t.NumElements()) return false;
    auto copy = [&](auto* p) {
        values.resize(t.NumElements());
        std::transform(p, p + t.NumElements(), values.begin(), [](auto v) { return static_cast<double>(v); });
    };
    switch (t.GetDataType()) {
        case DataType::Float32: copy(static_cast<const float*>(data)); break;
        case DataType::Float64: copy(static_cast<const double*>(data)); break;
        case DataType::Int32: copy(static_cast<const int32_t*>(data)); break;
        case DataType::UInt8: copy(static_cast<const uint8_t*>(data)); break;
        case DataType::Int64: {
            const auto* p = static_cast<const int64_t*>(data);
            constexpr int64_t bound = 1LL << 53;
            for (size_t i = 0; i < t.NumElements(); ++i) if (p[i] < -bound || p[i] > bound) return false;
            copy(p);
            break;
        }
        default: return false;
    }
    return true;
}

// Gradients are collected once per module after evaluation backward. The
// forward invocation holding them is a storage detail, not a backward call.
struct GradientPair {
    std::string name;
    const Tensor* side[2]{};
    bool duplicate = false;
};
using GradientKey = std::tuple<size_t, int, std::string>;
void CollectGradients(std::map<GradientKey, GradientPair>& pairs, const LayerCapture& capture, int side) {
    for (const auto& layer : capture.Layers()) for (const auto& t : layer.tensors) {
        if (t.role != CapturedTensorRole::Gradient) continue;
        auto& p = pairs[{layer.module_index, layer.node_id, t.name}];
        if (p.name.empty()) p.name = layer.node_name;
        if (p.side[side]) p.duplicate = true;
        p.side[side] = &t.tensor;
    }
}

void Scan(Report& out, const Request& q, int epoch, const LayerCapture& a, const LayerCapture& b) {
    const bool gradients = q.kind == Kind::Gradients;
    auto add = [&](const Observation& r, const Tensor* other, std::string gap) {
        auto& row = out.rows.emplace_back();
        row.epoch = epoch;
        row.name = r.name;
        std::tie(row.node, row.module, row.call, row.output, row.pin) = r.key;
        if (!gradients) ++row.call;
        const auto* t = r.tensor;
        if (t) row.shape = t->Shape();
        if (gap.empty()) {
            if (!t || !other || row.node < 0) gap = "Tensor or node identity unavailable";
            else if (row.shape != other->Shape() || t->GetDataType() != other->GetDataType()) gap = "Shape or type differs";
            else if (t->NumElements() > 8000000 - out.values) gap = "Inspection limit reached. Select one epoch.";
            else if (!Read(*t, row.a) || !Read(*other, row.b)) gap = "Empty or unsupported tensor";
        }
        if (!gap.empty()) {
            ++out.gaps;
            row.gap = std::move(gap);
            row.a = {}; row.b = {};
            return;
        }
        for (uint32_t i = 0; i < row.a.size(); ++i) {
            if (!Measure(row.a[i], row.b[i], q).outside) continue;
            if (!out.hits) out.first = {static_cast<int>(out.rows.size()) - 1, i};
            row.hits.push_back(i);
            ++out.hits;
        }
        out.values += row.a.size();
    };
    if (gradients) {
        std::map<GradientKey, GradientPair> pairs;
        CollectGradients(pairs, a, 0);
        CollectGradients(pairs, b, 1);
        for (const auto& [key, p] : pairs) {
            const auto& [module, node, name] = key;
            std::string reason;
            if (p.duplicate) reason = "Ambiguous gradient identity";
            else if (module == CapturedLayer::kGraphOperation || name.empty()) reason = "Unknown module or parameter";
            else if (!p.side[0]) reason = "Missing in A";
            else if (!p.side[1]) reason = "Missing in B";
            const int index = static_cast<int>(out.rows.size());
            add({{node, module, 0, name, -1}, p.name, p.side[0] ? p.side[0] : p.side[1]}, p.side[1], reason);
            const auto& row = out.rows.back();
            if (out.modules.empty() || out.modules.back().end != index ||
                out.rows[index-1].epoch != epoch || out.rows[index-1].module != module || out.rows[index-1].node != node)
                out.modules.push_back({index, index, index, 0, 0});
            auto& group = out.modules.back();
            ++group.end;
            ++out.gradient_tensors;
            if (row.gap.empty()) { ++group.paired; ++out.paired_gradients; }
            if (!group.hits && (!row.hits.empty() || (!row.gap.empty() && out.rows[group.target].gap.empty())))
                group.target = index;
            group.hits += row.hits.size();
        }
        return;
    }
    auto left = Outputs(a), right = Outputs(b);
    std::map<Key, size_t> countA, countB, index;
    for (auto& r : left) ++countA[r.key];
    for (size_t i = 0; i < right.size(); ++i) {
        ++countB[right[i].key];
        index[right[i].key] = i;
    }
    // Reference order wins. Insert B-only gaps before the next shared call.
    size_t next = 0;
    auto extra = [&](size_t end) {
        for (; next < end; ++next)
            if (!countA.count(right[next].key)) add(right[next], nullptr, "Missing in A");
    };
    for (const auto& r : left) {
        if (!index.count(r.key)) { add(r, nullptr, "Missing in B"); continue; }
        size_t i = index.at(r.key);
        extra(i);
        add(r, right[i].tensor, countA[r.key] == 1 && countB[r.key] == 1 ? "" : "Ambiguous call");
    }
    extra(right.size());
}

namespace bh = backward_history;
// The runtime description also carries a per-session generation and validation
// metadata. Compare only the effective route and any recorded physical identity.
struct RecordedDevice {
    std::string label, physical;
    explicit RecordedDevice(const std::string& text) {
        auto field = [&](const std::string& name) -> std::string {
            auto pos = text.find(name + "=");
            if (pos == std::string::npos) return {};
            pos += name.size() + 1;
            const bool quoted = pos < text.size() && text[pos] == '\'';
            if (quoted) ++pos;
            return text.substr(pos, text.find(quoted ? '\'' : ' ', pos) - pos);
        };
        auto backend = field("effective_backend");
        auto id = field("effective_device");
        physical = field("physical_identity");
        if (backend.empty() || id.empty()) {
            if (text.find('=') == std::string::npos) label = text;
            return;
        }
        label = backend + "  " + id;
        if (auto name = field("device_name"); !name.empty()) label += "    " + name;
        if (field("selection_fallback") == "true") label += "    fallback from " + field("requested_backend");
    }
    std::string Display() const { return label.empty() ? "Device unavailable" : label; }
};

auto PinKey(const bh::Event& e) {
    return std::tuple{e.node, e.module, e.call, e.input, e.pin, e.slot, e.source, e.output};
}

Report CompareHistory(const Request& q, const TrainingRunRecord& a, const TrainingRunRecord* b) {
    Report out;
    out.epochs = bh::Epochs(q.a);
    if (out.epochs.empty()) {
        AddCheck(out, "Run A", Status::Block, "No backward history. Enable recording before starting a new training run.");
        return out;
    }
    const int epoch = q.epoch ? q.epoch : out.epochs.front();
    auto left = bh::Load(q.a, epoch);
    if (!left) {
        AddCheck(out, "Epoch", Status::Block, "Select an epoch recorded in A.");
        return out;
    }
    auto right = b ? bh::Load(q.b, epoch) : std::nullopt;
    auto& x = *left;
    if (b && right) {
        auto& y = *right;
        const auto ga = StudioRecording::Decode(a.studio_graph), gb = StudioRecording::Decode(b->studio_graph);
        const bool same = !ga.nodes.empty() && ga.revision && ga.revision == gb.revision &&
            MatchStudioGraph(ga, gb, ga.nodes.front().id).allowed;
        AddCheck(out, "Graph and project", Test(same), same ? "Same recorded wiring and revision." :
                 "Different or missing project, graph revision or pin wiring.");
        const bool step = x.update == y.update && x.batch == y.batch && x.accumulation == y.accumulation &&
            x.window == y.window && !x.weights.empty() && x.weights == y.weights;
        AddCheck(out, "Step and objective", Test(step), step ? "Update, accumulation window and loss weights match." :
                 "Update, accumulation window or objective weights differ.");
        const bool rows = !x.rows.empty() && x.rows == y.rows && x.dataset == y.dataset && x.partition == y.partition;
        AddCheck(out, "Ordered batch", Test(rows), rows ? to_string(x.rows.size()) + " row IDs in the same order." :
                 "Ordered row IDs, dataset or partition differ or row IDs are absent.");
        if (rows && (x.dataset.empty() || x.partition.empty()))
            AddCheck(out, "Source", Status::Unknown, "Dataset or partition fingerprint unavailable. Row IDs alone do not prove identical inputs.");
        const RecordedDevice first(x.device), second(y.device);
        const bool route = !first.label.empty() && first.label == second.label && first.physical == second.physical;
        AddCheck(out, "Execution route", route ? Status::Match : Status::Unknown,
                 route ? first.Display() : "A   " + first.Display() + "\nB   " + second.Display());
        if (out.blocked) return out;
    } else {
        if (b) AddCheck(out, "Run B", Status::Unknown, "No pin history at this epoch. Showing A only.");
        out.checks.push_back({"Execution route", RecordedDevice(x.device).Display(), Status::Unknown});
    }

    out.observed_only = !right;
    std::map<decltype(PinKey(bh::Event{})), size_t> index;
    if (right) for (size_t j = 0; j < right->events.size(); ++j) {
        if (!index.emplace(PinKey(right->events[j]), j).second) {
            AddCheck(out, "Calls", Status::Block, "Ambiguous B pin identity.");
            return out;
        }
    }
    if (x.truncated || (right && right->truncated))
        AddCheck(out, "Observation limit", Status::Unknown, "Only a prefix of the backward pass is available.");
    for (const auto& e : x.events) {
        auto& r = out.rows.emplace_back();
        r.name = e.name;
        r.node = e.node;
        r.call = e.call;
        r.epoch = epoch;
        r.pin = e.pin;
        // Slot is local to the operation. Only a captured pin ID can be
        // compared to the canvas and the live stop.
        r.output = e.pin >= 0 ? (e.input ? "IN " : "OUT ") + to_string(e.pin)
                              : (e.input ? "Input slot " : "Output slot ") + to_string(size_t(e.slot) + 1);
        r.shape = e.shape;
        r.a.assign(e.values.begin(), e.values.end());
        auto it = index.find(PinKey(e));
        if (it != index.end()) {
            r.other_order = static_cast<int>(it->second + 1);
            out.reordered |= size_t(r.other_order) != out.rows.size();
            const auto& other = right->events[it->second];
            if (other.shape != e.shape || other.dtype != e.dtype || other.axis != e.axis ||
                other.note != e.note || other.count != e.count)
                r.gap = "Shape, dtype, axis or gradient status differs";
            else r.b.assign(other.values.begin(), other.values.end());
            index.erase(it);
        } else if (right) r.gap = "No matching B call or pin";
        if (e.Structural() && r.gap.empty()) continue;
        if (r.gap.empty() && (r.a.empty() || (right && r.b.empty()))) r.gap = "Pin values unavailable";
        if (!r.gap.empty()) { ++out.gaps; continue; }
        const auto n = right ? std::min(r.a.size(), r.b.size()) : r.a.size();
        r.partial = n < e.count;
        if (r.partial) ++out.partial;
        if (!right) continue;
        r.a.resize(n);
        r.b.resize(n);
        out.values += n;
        for (size_t j = 0; j < n; ++j) if (Measure(r.a[j], r.b[j], q).outside) {
            if (!out.hits++) out.first = {int(out.rows.size()) - 1, j};
            r.hits.push_back(static_cast<uint32_t>(j));
        }
    }
    if (!index.empty()) AddCheck(out, "Additional observations in B", Status::Unknown,
                                to_string(index.size()) + " observations in B have no A counterpart.");
    out.history = std::make_shared<bh::Pass>(std::move(x));
    return out;
}

Status Input(const LayerCapture& a, const LayerCapture& b) {
    if (a.Layers().empty() || b.Layers().empty()) return Status::Unknown;
    const auto& left = a.Layers().front();
    const auto& right = b.Layers().front();
    if (left.node_id != right.node_id || left.module_index != right.module_index ||
        left.invocation != right.invocation) return Status::Unknown;
    size_t count = 0;
    for (const auto& t : left.tensors) if (t.role == CapturedTensorRole::Input) {
        auto other = right.Find(t.role, t.name);
        if (!other || !t.tensor.NumBytes()) return Status::Unknown;
        if (t.tensor.Shape() != other->tensor.Shape() || t.tensor.GetDataType() != other->tensor.GetDataType() ||
            std::memcmp(t.tensor.ReadData(), other->tensor.ReadData(), t.tensor.NumBytes())) return Status::Block;
        ++count;
    }
    for (const auto& t : right.tensors)
        if (t.role == CapturedTensorRole::Input && !left.Find(t.role, t.name)) return Status::Unknown;
    return count ? Status::Match : Status::Unknown;
}
}  // namespace

Report Compare(const Request& q) {
    Report out;
    auto a = LoadTrainingRunRecord(q.a), b = q.b.empty() ? std::nullopt : LoadTrainingRunRecord(q.b);
    const bool single = q.kind == Kind::History && q.b.empty();
    if (!a || (!single && (!b || b->run_id != q.b)) || q.a == q.b || a->run_id != q.a ||
        !std::isfinite(q.absolute) || !std::isfinite(q.relative) || q.absolute < 0 || q.relative < 0 || q.epoch < 0) {
        AddCheck(out, "Selection", Status::Block, "Select two distinct saved training runs and valid nonnegative tolerances.");
        return out;
    }
    if (q.kind == Kind::History) return CompareHistory(q, *a, b ? &*b : nullptr);
    Align(out, *a, *b, q);
    std::map<int, LayerCaptureInfo> left, right;
    std::set<int> epochs;
    auto collect = [&](const TrainingRunRecord& r, auto& items) {
        for (auto& e : r.epochs) if (e.epoch > 0) epochs.insert(e.epoch);
        for (auto& c : ListLayerCaptureInfo(r.run_id)) if (c.epoch > 0) {
            epochs.insert(c.epoch);
            items.emplace(c.epoch, c);
        }
    };
    collect(*a, left); collect(*b, right);
    out.epochs.assign(epochs.begin(), epochs.end());
    if (epochs.empty() || (q.epoch && !epochs.count(q.epoch))) {
        AddCheck(out, "Epoch", Status::Block, "No saved captures in this range.");
        return out;
    }
    if (a->label_values != b->label_values || a->label_shape != b->label_shape ||
        a->item_names != b->item_names || a->class_names != b->class_names) {
        AddCheck(out, "Evaluation batch", Status::Block, "Evaluation labels, names or item order differ.");
        return out;
    }
    bool unknown = a->label_values.empty();
    for (int epoch : epochs) {
        if (q.epoch && q.epoch != epoch) continue;
        auto gap = [&](std::string reason) {
            auto& row = out.rows.emplace_back();
            row.epoch = epoch;
            row.name = "Capture";
            row.gap = std::move(reason);
            ++out.gaps;
        };
        auto& l = left[epoch]; auto& r = right[epoch];
        if (l.label.empty() || r.label.empty() || l.bytes > (128u << 20) || r.bytes > (128u << 20)) {
            unknown = true;
            gap(l.label.empty() || r.label.empty() ? "Missing epoch capture" : "Capture exceeds 128 MiB per run");
            continue;
        }
        auto x = LoadLayerCapture(q.a, l.label), y = LoadLayerCapture(q.b, r.label);
        if (!x || !y || x->Layers().empty() || y->Layers().empty()) {
            unknown = true;
            gap("Unreadable or empty capture");
            continue;
        }
        auto input = Input(*x, *y);
        if (input == Status::Block) {
            AddCheck(out, "Evaluation batch", Status::Block, "First-layer input differs at epoch " + to_string(epoch) + ".");
            out.rows.clear(); out.values = out.hits = out.gaps = 0; out.first = {};
            out.modules.clear(); out.gradient_tensors = out.paired_gradients = 0;
            return out;
        }
        unknown |= input == Status::Unknown;
        if (out.blocked) continue;
        if (q.kind == Kind::Gradients && (!x->Options().gradients || !y->Options().gradients)) {
            const auto side = x->Options().gradients ? "B" : y->Options().gradients ? "A" : "A and B";
            gap(std::string("Parameter gradients unavailable in ") + side +
                ". Enable Gradients in Layer capture before recording. Multiple losses disable gradient capture.");
            continue;
        }
        if (x->Truncated() || y->Truncated()) gap("Capture truncated");
        const auto before = out.rows.size();
        Scan(out, q, epoch, *x, *y);
        if (q.kind == Kind::Gradients && out.rows.size() == before)
            gap("Neither capture contains named parameter gradients.");
    }
    AddCheck(out, "Evaluation batch", unknown ? Status::Unknown : Status::Match,
          unknown ? "Some inputs or labels unavailable. Inspection only." : "First-layer inputs and ordered evaluation labels match.");
    return out;
}
}  // namespace cyxwiz::training_difference
