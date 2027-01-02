#include "layer_capture_store.h"
#include "saved_run_revision.h"
#include "studio_visual_store.h"
#include "graph_compiler.h"
#include "studio_recording.h"
#include "training_run_scores_json.h"

#include "algorithms/arrayfire_backend_utils.h"
#include "debug_run_paths.h"
#include "tensor_file.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <optional>
#include <system_error>
#include <utility>
#include <chrono>
#include <mutex>
#include <shared_mutex>
#include <set>

#ifdef _WIN32
#include <windows.h>
#endif

namespace cyxwiz {
namespace sample_trace {
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(PairCheck, kind)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(PairAudit, validation, test)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(GroupAudit, basis, assigned, checked, distinct, shared, crossings, requested, examples)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(WindowSpan, row, first, last, part)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(WindowAudit, total, width, shift, purged, spans)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(Facts, available, stratified, shuffled, seed,
    policy, membership, objective, counts, assigned, evaluation_rows, evaluation_parts, classes,
    dataset, source_nodes, evaluation_source, source_parts, indexed, before_split, after_split, excluded_before, excluded_after)

// Isolate optional evidence. Damaged diagnostics must not invalidate the base
// sample trace or cause the reader to report an empty, successful scan.
static nlohmann::json EncodeFacts(const Facts& facts) {
    nlohmann::json doc = facts;
    if (facts.available) {
        if (facts.pairs.Available()) doc["pairs"] = facts.pairs;
        if (facts.groups.Valid()) doc["groups"] = facts.groups;
        if (facts.windows.total && facts.windows.Valid()) doc["windows"] = facts.windows;
    }
    return doc;
}
template<class T>
static void ReadAudit(const nlohmann::json& doc, const char* key, T& out) {
    const auto it = doc.find(key);
    if (it == doc.end() || !it->is_object()) return;
    try {
        auto audit = it->get<T>();
        // Reject narrowing conversions such as role 0.7 becoming Train.
        if (audit.Valid() && nlohmann::json(audit) == *it) out = std::move(audit);
    } catch (const nlohmann::json::exception&) {
        // Unsupported or incomplete extensions remain unavailable.
    }
}
static Facts DecodeFacts(const nlohmann::json& doc) {
    auto facts = doc.get<Facts>();
    if (!facts.available) return facts;
    ReadAudit(doc, "pairs", facts.pairs);
    const auto groups = doc.find("groups");
    if (groups != doc.end() && groups->contains("examples") &&
        groups->at("examples").size() <= GroupAudit::kExamples)
        ReadAudit(doc, "groups", facts.groups);
    const auto matches = [&](int64_t total) {
        if (facts.assigned.size() != 3) return false;
        for (auto n : facts.assigned) {
            if (n < 0 || n > total) return false;
            total -= n;
        }
        return total == 0;
    };
    if (!facts.groups.basis.empty()) {
        auto left = facts.assigned;
        bool ok = matches(facts.groups.assigned);
        if (ok) {
            for (const auto& counts : facts.groups.examples)
                for (size_t i = 0; i < 3; ++i)
                    if ((left[i] -= counts[i]) < 0) ok = false;
        }
        if (!ok) facts.groups = {};
    }
    const auto windows = doc.find("windows");
    if (windows != doc.end() && windows->contains("spans") && windows->at("spans").size() <= kWindowLimit)
        ReadAudit(doc, "windows", facts.windows);
    if (facts.windows.total) {
        auto left = facts.assigned;
        bool ok = matches(facts.windows.total - facts.windows.purged);
        if (ok) {
            for (const auto& span : facts.windows.spans)
                if (span.part >= 0 && --left[span.part] < 0) ok = false;
        }
        if (!ok) facts.windows = {};
    }
    return facts;
}
} // namespace sample_trace

namespace fs = std::filesystem;

namespace {

constexpr const char* kSchema = "cyxwiz.debug.layer_capture.v1";
constexpr const char* kIndexFile = "capture.json";
constexpr const char* kTrainingSchema = "cyxwiz.debug.training_run.v1";
constexpr const char* kTrainingFile = "training.json";

// Run ids and labels name folders: letters, digits, '.', '_' and '-' only.
bool SafeFolderName(const std::string& name) {
    if (name.empty() || name == "." || name == "..") return false;
    return std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
               c == '_' || c == '-';
    });
}

template <typename T>
T Fail(std::string* error, std::string message, T result) {
    if (error) *error = std::move(message);
    return result;
}

std::string FileName(size_t module_index, CapturedTensorRole role, const std::string& name) {
    std::string file = std::to_string(module_index) + "_" + CapturedTensorRoleName(role) + "_";
    for (char c : name)
        file += ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) ? c : '_';
    return file + ".bin";
}

std::optional<CapturedTensorRole> RoleFromName(const std::string& name) {
    for (auto role : {CapturedTensorRole::Input, CapturedTensorRole::Output, CapturedTensorRole::Parameter,
                      CapturedTensorRole::State, CapturedTensorRole::Gradient})
        if (name == CapturedTensorRoleName(role)) return role;
    return std::nullopt;
}

}  // namespace

std::string EpochCaptureLabel(int epoch) {
    char label[32];
    std::snprintf(label, sizeof(label), "epoch_%04d", epoch);
    return label;
}

fs::path LayerCaptureDir(const std::string& run_id, const std::string& label) {
    return GetDebugRunStoreRoot() / run_id / "layers" / label;
}

// A capture whose first layer took an image batch first [N, H, W, C] and
// returned rows [N, H x W x C] (a Flatten-first model, saved before the
// image layout was recorded).
static bool LooksBatchFirst(const std::vector<CapturedLayer>& layers) {
    const CapturedLayer* first = nullptr;
    for (const auto& layer : layers)
        if (layer.module_index == 0) first = &layer;
    if (!first) return false;
    const CapturedTensor* in = first->Find(CapturedTensorRole::Input);
    const CapturedTensor* out = first->Find(CapturedTensorRole::Output);
    if (!in || !out) return false;
    const auto& i = in->tensor.Shape();
    const auto& o = out->tensor.Shape();
    return i.size() == 4 && o.size() == 2 && o[0] == i[0] && o[1] == i[1] * i[2] * i[3];
}

namespace {
// Legacy indexes have no verified owner and never qualify for automatic cleanup.
// Keep readers and writers out of the short deletion phase.
std::shared_mutex capture_io;
std::mutex leases_mutex;
std::vector<std::pair<std::string, std::weak_ptr<const LayerCapture>>> leases;

bool InUse(const std::string& id) {
    std::lock_guard lock(leases_mutex);
    std::erase_if(leases, [](const auto& item) { return item.second.expired(); });
    return std::any_of(leases.begin(), leases.end(), [&](const auto& item) { return item.first == id; });
}

bool Plain(const fs::path& path, bool folder) {
#ifdef _WIN32
    // Directory junctions must not lead retention into another store.
    const DWORD flags = GetFileAttributesW(path.c_str());
    if (flags == INVALID_FILE_ATTRIBUTES || (flags & FILE_ATTRIBUTE_REPARSE_POINT)) return false;
    return bool(flags & FILE_ATTRIBUTE_DIRECTORY) == folder;
#else
    std::error_code ec;
    const auto status = fs::symlink_status(path, ec);
    if (ec || fs::is_symlink(status)) return false;
    return folder ? fs::is_directory(status) : fs::is_regular_file(status);
#endif
}
bool SnapshotName(const std::string& label) {
    return label == kLocalDebugCaptureLabel || (label.starts_with("epoch_") && label.size() >= 10 &&
                                                label.find_first_not_of("0123456789", 6) == std::string::npos);
}
}  // namespace

void ProtectOpenCapture(const std::string& run, const std::shared_ptr<const LayerCapture>& capture) {
    std::lock_guard lock(leases_mutex);
    std::erase_if(leases, [](const auto& item) { return item.second.expired(); });
    leases.emplace_back(run, capture);
}

namespace studio_visuals {
namespace {
using Type = gui::NodeType;
using Kind = gui::PinType;

bool HasPin(const RecordedNode& n, int direction, int pin, Kind type) {
    return pin >= 0 && std::count(n.pins.begin(), n.pins.end(),
        std::array<int,3>{direction, pin, static_cast<int>(type)}) == 1;
}

// The graph owns the route. Only the compiled objective can assign its meaning.
nlohmann::json Bindings(const TrainingRunRecord& run, const TrainingConfiguration& config) {
    const auto graph = StudioRecording::Decode(run.studio_graph);
    const auto& plan = config.graph_plan;
    auto entries = nlohmann::json::array();
    for (const auto& h : Heads(graph)) {
        const auto loss = std::find_if(config.losses.begin(), config.losses.end(),
            [&](const auto& l) { return l.node_id == h.loss && l.prediction_pin_id == h.input; });
        if (loss == config.losses.end()) continue;
        const auto& l = *loss;
        const auto* source = graph.Find(h.source);
        const auto* producer = graph.Find(h.node);
        const auto direct = [&](int node, int pin, int input) {
            return std::count_if(plan.edges.begin(), plan.edges.end(), [&](const auto& e) {
                return e.from_node_id == node && e.from_pin_id == pin &&
                       e.to_node_id == h.loss && e.to_pin_id == input;
            }) == 1;
        };
        const bool exact = plan.available && std::count_if(plan.heads.begin(), plan.heads.end(),
            [&](const auto& p) { return p.loss_node_id == h.loss && p.prediction_pin_id == h.input &&
                                        p.label_target_pin_id == h.target; }) == 1;
        bool shared = source && (Type(source->type) == Type::DataLoader || Type(source->type) == Type::DataInput ||
                                 Type(source->type) == Type::DataSplit) &&
                      !l.target_padded && !l.target_made_by && l.target_part.empty() &&
                      direct(h.source, h.labels, h.target);
        std::string rule;
        if (exact && producer && direct(h.node, h.pin, h.input) && l.extension_type_id.empty()) {
            if (l.continuous) rule = "value";
            else if (Type(producer->type) == Type::Softmax) rule = "probabilities";
            else if (l.type == Type::CrossEntropyLoss || l.type == Type::FocalLoss) rule = "softmax";
        }
        entries.push_back({{"loss",h.loss},{"input",h.input},{"node",h.node},{"pin",h.pin},
                           {"source",h.source},{"labels",h.labels},{"target",h.target},
                           {"fixed_labels",shared},{"classes",l.output_size},{"rule",rule}});
    }
    return {{"heads",std::move(entries)},{"source",run.trace.evaluation_source},
            {"rows",run.trace.evaluation_rows},{"parts",run.trace.evaluation_parts}};
}
} // namespace

std::vector<Head> Heads(const StudioRecording& graph) {
    std::vector<Head> heads;
    for (const auto& n : graph.nodes) {
        if (!IsBuiltInLossNodeType(Type(n.type))) continue;
        Head h;
        h.name = n.name;
        h.loss = n.id;
        int predictions = 0, targets = 0;
        for (const auto& e : graph.edges) {
            if (e[2] != n.id) continue;
            const auto* src = graph.Find(e[0]);
            if (!src) continue;
            if (HasPin(n, 0, e[3], Kind::Tensor) && HasPin(*src, 1, e[1], Kind::Tensor)) {
                ++predictions;
                h.node = e[0]; h.pin = e[1]; h.input = e[3];
            }
            if (HasPin(n, 0, e[3], Kind::Labels) && HasPin(*src, 1, e[1], Kind::Labels)) {
                ++targets;
                h.source = e[0]; h.labels = e[1]; h.target = e[3];
            }
        }
        if (predictions != 1) h.node = h.pin = h.input = -1;
        if (targets != 1) h.source = h.labels = h.target = -1;
        heads.push_back(std::move(h));
    }
    return heads;
}
} // namespace studio_visuals

static bool WriteCapture(const LayerCapture& capture, const std::string& run_id, const std::string& label,
                         const nlohmann::json* bindings, std::string* error) {
    if (!SafeFolderName(run_id) || !SafeFolderName(label))
        return Fail(error, "the run id or capture label is not a folder name", false);
    try {
        std::shared_lock guard(capture_io);
        const auto start = std::chrono::steady_clock::now();
        const fs::path dir = LayerCaptureDir(run_id, label);
        if (!fs::create_directories(dir)) {
            // Replacement is uncommon. A new snapshot needs no removal pass.
            fs::remove_all(dir);
            fs::create_directories(dir);
        }
        nlohmann::json layers = nlohmann::json::array();
        for (const auto& layer : capture.Layers()) {
            nlohmann::json tensors = nlohmann::json::array();
            for (const auto& t : layer.tensors) {
                std::string file;
                // A graph input and its observed producer have separate identities
                // in v1 but can name the same immutable tensor in this snapshot.
                if (const auto* source = capture.InputSource({layers.size(), tensors.size()})) {
                    file = layers.at(source->first).at("tensors").at(source->second).at("file").get<std::string>();
                } else {
                    file = std::to_string(layers.size()) + "_" + std::to_string(tensors.size()) +
                           "_" + FileName(layer.module_index, t.role, t.name);
                    std::string written;
                    if (!WriteTensorFile(dir / file, t.tensor, ArrayFireHostSyncCategory::DebugSampleDump,
                                         "SaveLayerCapture", &written))
                        return Fail(error, written, false);
                }
                tensors.push_back({{"role", CapturedTensorRoleName(t.role)}, {"name", t.name}, {"file", file}});
            }
            nlohmann::json ports = nlohmann::json::array();
            for (const auto& port : layer.ports)
                ports.push_back({{"output", port.output}, {"pin", port.pin_id}, {"tensor", port.tensor_name},
                                 {"unavailable", port.unavailable}});
            layers.push_back({{"module_index", layer.module_index},
                              {"invocation", layer.invocation},
                              {"ports", std::move(ports)},
                              {"node_id", layer.node_id},
                              {"node_name", layer.node_name},
                              {"tensors", std::move(tensors)}});
        }
        const auto& options = capture.Options();
        nlohmann::json index = {
            {"schema", kSchema},
            {"run", run_id},
            {"label", label},
            {"project", options.selection.project},
            {"revision", options.selection.revision},
            {"samples", options.samples},
            {"payload_bytes", capture.BytesHeld()},
            {"priority_kept", capture.priority_kept},
            {"priorities", options.selection.stars.size()},
            {"evaluation_ms", capture.evaluation_ms},
            {"tensor_write_ms",
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()},
            {"options",
             {{"activations", options.activations},
              {"parameters", options.parameters},
              {"gradients", options.gradients},
              {"byte_budget", options.byte_budget},
              {"images_batch_first", options.images_batch_first},
              {"input_channel_names", options.input_channels.names},
              {"input_colour_channels", options.input_channels.colour}}},
            // Every rank-4 input / output is kept as [H, W, C, N] (TOFIX207).
            {"image_layout", "HWCN"},
            {"skipped_tensors", capture.SkippedTensors()},
            {"skipped_bytes", capture.SkippedBytes()},
            {"layers", std::move(layers)}};
        if (bindings) index["predictions"] = *bindings;
        // Publish only once all referenced files and the complete index have closed.
        const auto pending = dir / "capture.json.next";
        std::ofstream file(pending, std::ios::trunc);
        file << index.dump(1) << '\n';
        file.close();
        if (!file.good()) return Fail(error, "writing " + pending.string() + " failed", false);
        fs::rename(pending, dir / kIndexFile);
        SavedRunRevision::Published();
        return true;
    } catch (const std::exception& e) {
        return Fail(error, std::string("saving the layer capture failed: ") + e.what(), false);
    }
}

bool SaveLayerCapture(const LayerCapture& capture, const std::string& run, const std::string& label,
                      std::string* error) {
    return WriteCapture(capture, run, label, nullptr, error);
}

bool studio_visuals::SaveFixedCapture(const LayerCapture& capture, const TrainingRunRecord& record,
                                     const TrainingConfiguration& config, const std::string& run,
                                     const std::string& label, std::string* error) {
    if (config.losses.size() < 2 || record.studio_graph.empty())
        return SaveLayerCapture(capture, run, label, error);
    const auto bindings = Bindings(record, config);
    return WriteCapture(capture, run, label, &bindings, error);
}

std::shared_ptr<LayerCapture> LoadLayerCapture(const std::string& run_id, const std::string& label,
                                               std::string* error) {
    std::shared_lock guard(capture_io);
    const std::shared_ptr<LayerCapture> none;
    if (!SafeFolderName(run_id) || !SafeFolderName(label))
        return Fail(error, "the run id or capture label is not a folder name", none);
    try {
        const fs::path dir = LayerCaptureDir(run_id, label);
        std::ifstream file(dir / kIndexFile);
        if (!file.is_open()) return Fail(error, "no layer capture is saved at " + dir.string(), none);
        nlohmann::json index;
        file >> index;
        if (index.value("schema", std::string{}) != kSchema)
            return Fail(error, "the layer capture at " + dir.string() + " has an unknown schema", none);
        if ((index.contains("run") && index.at("run") != run_id) ||
            (index.contains("label") && index.at("label") != label))
            return Fail(error, "the saved layer capture belongs to a different run or snapshot", none);
        LayerCaptureOptions options;
        options.selection.project = index.value("project", std::string{});
        options.selection.revision = index.value("revision", uint64_t{0});
        options.samples = index.value("samples", size_t{1});
        const auto& o = index.at("options");
        options.activations = o.value("activations", options.activations);
        options.parameters = o.value("parameters", options.parameters);
        options.gradients = o.value("gradients", options.gradients);
        options.byte_budget = o.value("byte_budget", options.byte_budget);
        options.images_batch_first = o.value("images_batch_first", options.images_batch_first);
        options.input_channels.names = o.value("input_channel_names", std::vector<std::string>{});
        options.input_channels.colour = o.value("input_colour_channels", size_t{0});
        std::vector<CapturedLayer> layers;
        for (const auto& l : index.at("layers")) {
            CapturedLayer layer;
            layer.module_index = l.at("module_index").get<size_t>();
            layer.node_id = l.value("node_id", -1);
            layer.invocation = l.value("invocation", size_t{0});
            if (l.contains("ports")) {
                for (const auto& port : l.at("ports"))
                    layer.ports.push_back({port.at("output").get<bool>(), port.at("pin").get<int>(),
                                           port.at("tensor").get<std::string>(), port.value("unavailable", std::string{})});
            }
            layer.node_name = l.value("node_name", std::string{});
            for (const auto& t : l.at("tensors")) {
                const auto role = RoleFromName(t.at("role").get<std::string>());
                const std::string name = t.at("name").get<std::string>();
                const std::string file_name = t.at("file").get<std::string>();
                if (!role || !SafeFolderName(file_name))
                    return Fail(error, "the layer capture at " + dir.string() + " lists an invalid tensor", none);
                std::string read;
                auto tensor = ReadTensorFile(dir / file_name, &read);
                if (!tensor) return Fail(error, read, none);
                layer.tensors.push_back({*role, name, std::move(*tensor)});
            }
            layers.push_back(std::move(layer));
        }
        // Saved before the layout was recorded: a Flatten-first model kept
        // its image batch first. Its first layer turns [N, H, W, C] into
        // [N, H x W x C] rows (a spatial model's Flatten or pool comes after
        // a spatial layer); convert those captures to [H, W, C, N].
        if (!index.contains("image_layout") && LooksBatchFirst(layers)) {
            options.images_batch_first = true;
            for (auto& layer : layers)
                for (auto& t : layer.tensors)
                    if (t.role == CapturedTensorRole::Input || t.role == CapturedTensorRole::Output)
                        t.tensor = ImagesBatchLast(t.tensor);
        }
        auto loaded =
            std::make_shared<LayerCapture>(options, std::move(layers), index.value("skipped_tensors", size_t{0}),
                                           index.value("skipped_bytes", size_t{0}));
        loaded->evaluation_ms = index.value("evaluation_ms", -1.0);
        loaded->priority_kept = index.value("priority_kept", size_t{0});
        ProtectOpenCapture(run_id, loaded);
        return loaded;
    } catch (const std::exception& e) {
        return Fail(error, std::string("reading the layer capture failed: ") + e.what(), none);
    }
}

studio_visuals::Frame studio_visuals::ReadFrame(const std::string& run, int epoch, const Head* head) try {
    Frame frame;
    auto& result = frame.output;
    const auto stop = [&](const std::string& why) {
        frame.reason = why;
        return std::move(frame);
    };
    if (!SafeFolderName(run) || epoch < 1) return stop("Unknown recording.");
    const auto label = EpochCaptureLabel(epoch);
    std::shared_lock guard(capture_io);
    const auto dir = LayerCaptureDir(run, label);
    std::ifstream file(dir / kIndexFile);
    if (!file) return stop("No saved capture at this epoch.");
    nlohmann::json index;
    file >> index;
    if (index.at("schema") != kSchema || index.at("run") != run || index.at("label") != label ||
        index.at("layers").empty()) return stop("No matching saved evaluation.");
    result.project = index.value("project", std::string{});
    result.revision = index.value("revision", uint64_t{0});
    const auto& layers = index.at("layers");
    const auto* layer = &layers.back();
    size_t width = 0;
    if (head) {
        if (head->node < 0 || head->pin < 0) return stop("No unique prediction edge for this loss.");
        layer = nullptr;
        for (const auto& l : layers) {
            if (l.value("node_id", -1) != head->node) continue;
            if (layer) return stop("Several calls produced this node. The loss call is ambiguous.");
            layer = &l;
        }
        if (!layer) return stop("The prediction node was not captured.");
        result.node = head->node;
        result.module = layer->at("module_index").get<size_t>();
        result.call = layer->at("invocation").get<size_t>();
        const nlohmann::json* match = nullptr;
        const nlohmann::json* sole = nullptr;
        size_t count = 0;
        for (const auto& p : layer->at("ports")) {
            if (!p.at("output").get<bool>()) continue;
            ++count;
            sole = &p;
            if (p.at("pin") != head->pin) continue;
            if (match) return stop("Duplicate output pins in this capture.");
            match = &p;
        }
        if (!match && count == 1) match = sole; // Show a mismatched pin as raw evidence only.
        if (!match) return stop("The selected output pin was not saved.");
        frame.pin = match->at("pin").get<int>();
        result.port = match->at("tensor").get<std::string>();
        if (result.port.empty() || !match->value("unavailable",std::string{}).empty())
            return stop(match->value("unavailable",std::string{}).empty() ?
                "No tensor for this output pin." : match->at("unavailable").get<std::string>());
        if (frame.pin != head->pin) frame.reason = "The captured output pin differs from the graph.";
        else if (!index.contains("predictions")) {
            frame.legacy = true;
            frame.reason = "This recording has no rule for each loss. Inspect raw scores or record a new run.";
        } else {
            const auto& evidence = index.at("predictions");
            frame.source = evidence.at("source").get<int>();
            if (evidence.at("rows").size() > 256 || evidence.at("parts").size() > 256)
                return stop("Fixed item identity exceeds the inspection limit.");
            evidence.at("rows").get_to(frame.rows);
            evidence.at("parts").get_to(frame.parts);
            const nlohmann::json* binding = nullptr;
            for (const auto& h : evidence.at("heads")) {
                if (h.at("loss") != head->loss) continue;
                if (binding) return stop("Duplicate loss bindings.");
                binding = &h;
            }
            if (!binding || binding->at("input") != head->input || binding->at("node") != head->node ||
                binding->at("pin") != head->pin) frame.reason = "No matching prediction binding.";
            else {
                const auto& h = *binding;
                width = h.at("classes").get<size_t>();
                frame.rule = h.at("rule").get<std::string>();
                if (frame.rule == "value") frame.reason = "Continuous output. Class changes do not apply.";
                else if (frame.rule != "softmax" && frame.rule != "probabilities")
                    frame.reason = "No supported class rule for this loss.";
                else if (!h.at("fixed_labels").get<bool>() || head->source < 0 ||
                    h.at("source") != head->source || h.at("labels") != head->labels ||
                    h.at("target") != head->target)
                    frame.reason = "The target for this loss is not bound to the fixed labels.";
            }
        }
    } else {
        if (index.contains("predictions")) return stop("Select a recorded prediction head.");
        result.node = layer->value("node_id", -1);
        result.module = layer->at("module_index").get<size_t>();
        result.call = layer->value("invocation",size_t{0});
    }
    const nlohmann::json* output = nullptr;
    for (const auto& t : layer->at("tensors")) {
        if (RoleFromName(t.at("role").get<std::string>()) != CapturedTensorRole::Output ||
            (head && t.at("name") != result.port)) continue;
        if (output) return stop("Several tensors match this output.");
        output = &t;
    }
    if (!output) return stop("Output tensor not retained at this epoch.");
    result.port = output->at("name").get<std::string>();
    const auto name = output->at("file").get<std::string>();
    std::error_code ec;
    if (!SafeFolderName(name) || !fs::is_regular_file(dir / name, ec))
        return stop("The saved output file is missing.");
    if (fs::file_size(dir / name) > 65536 * sizeof(double) + 24)
        return stop("Output exceeds the 65,536 value limit.");
    const auto tensor = ReadTensorFile(dir / name);
    if (!tensor || tensor->Shape().size() != 2 || tensor->NumElements() > 65536 ||
        !tensor->Shape()[0] || tensor->Shape()[0] > 256 || !tensor->Shape()[1] || tensor->Shape()[1] > 4096)
        return stop("Expected up to 256 fixed items and 4,096 columns within 65,536 values.");
    result.rows = tensor->Shape()[0];
    result.classes = tensor->Shape()[1];
    if (frame.reason.empty() && ((width && result.classes != width) ||
        index.value("samples",result.rows) != result.rows))
        frame.reason = "The saved dimensions differ from this evaluation.";
    // The file already holds row-major host data. Avoid a device round trip during replay.
    const auto copy = [&](const auto* data) {
        result.scores.reserve(tensor->NumElements());
        for (size_t i = 0; i < tensor->NumElements(); ++i)
            result.scores.push_back(static_cast<float>(data[i]));
    };
    switch (tensor->GetDataType()) {
        case DataType::Float32: copy(static_cast<const float*>(tensor->ReadData())); break;
        case DataType::Float64: copy(static_cast<const double*>(tensor->ReadData())); break;
        default: return stop("Expected a floating point output.");
    }
    return frame;
} catch (const std::exception&) {
    Frame bad;
    bad.reason = "The output or its capture metadata could not be read.";
    return bad;
}

std::vector<std::string> ListLayerCaptures(const std::string& run_id) {
    std::vector<std::string> labels;
    if (!SafeFolderName(run_id)) return labels;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(GetDebugRunStoreRoot() / run_id / "layers", ec))
        if (entry.is_directory(ec) && fs::exists(entry.path() / kIndexFile, ec))
            labels.push_back(entry.path().filename().string());
    std::sort(labels.begin(), labels.end());
    return labels;
}

std::vector<LayerCaptureInfo> ListLayerCaptureInfo(const std::string& run_id, CaptureRead read) {
    std::vector<LayerCaptureInfo> infos;
    for (const auto& label : ListLayerCaptures(run_id)) {
        LayerCaptureInfo info;
        info.label = label;
        int epoch = 0;
        if (std::sscanf(label.c_str(), "epoch_%d", &epoch) == 1) info.epoch = epoch;
        if (read == CaptureRead::Full) {
            std::error_code ec;
            for (const auto& entry : fs::directory_iterator(LayerCaptureDir(run_id, label), ec)) {
                if (!entry.is_regular_file(ec)) continue;
                const auto bytes = entry.file_size(ec);
                if (!ec) info.bytes += bytes;
            }
        }
        infos.push_back(std::move(info));
    }
    return infos;
}

std::vector<std::string> ListRunsWithLayerCaptures(bool include_metrics) {
    std::vector<std::pair<fs::file_time_type, std::string>> runs;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(GetDebugRunStoreRoot(), ec)) {
        const std::string run_id = entry.path().filename().string();
        if (!entry.is_directory(ec) || !SafeFolderName(run_id) ||
            (!(include_metrics && fs::is_regular_file(entry.path() / "layers" / kTrainingFile, ec)) &&
             ListLayerCaptures(run_id).empty())) continue;
        const auto stamp = fs::last_write_time(entry.path() / "layers", ec);
        runs.emplace_back(ec ? fs::file_time_type{} : stamp, run_id);
    }
    std::sort(runs.begin(), runs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<std::string> ids;
    for (auto& run : runs) ids.push_back(std::move(run.second));
    return ids;
}

bool SaveTrainingRunRecord(const TrainingRunRecord& record, std::string* error) {
    if (!SafeFolderName(record.run_id)) return Fail(error, "the run id is not a folder name", false);
    try {
        const fs::path dir = GetDebugRunStoreRoot() / record.run_id / "layers";
        fs::create_directories(dir);
        nlohmann::json epochs = nlohmann::json::array();
        for (const auto& e : record.epochs) {
            nlohmann::json row = {{"epoch", e.epoch}, {"train_loss", e.train_loss}};
            if (!e.log_line.empty()) row["log"] = e.log_line;
            if (e.train_metric) row["train_metric"] = *e.train_metric;
            if (e.train_rmse) row["train_rmse"] = *e.train_rmse;
            if (e.val_rmse) row["val_rmse"] = *e.val_rmse;
            if (e.train_no_pairs) row["train_no_pairs"] = true;
            if (e.val_no_pairs) row["val_no_pairs"] = true;
            if (!e.train_detail.empty()) row["train_detail"] = e.train_detail;
            if (!e.val_detail.empty()) row["val_detail"] = e.val_detail;
            if (e.val_loss) row["val_loss"] = *e.val_loss;
            if (e.val_metric) row["val_metric"] = *e.val_metric;
            epochs.push_back(std::move(row));
        }
        const nlohmann::json json = {{"schema", kTrainingSchema},
                                     {"graph_name", record.graph_name},
                                     {"sample_trace", sample_trace::EncodeFacts(record.trace)},
                                     {"studio_graph", record.studio_graph},
                                     {"checkpoint_id", record.checkpoint_id},
                                     {"module_nodes", record.module_nodes},
                                     {"checkpoint_folder", record.checkpoint_folder},
                                     {"total_epochs", record.total_epochs},
                                     {"regression", record.regression},
                                     {"run_scores", record.scores},
                                     {"epochs", std::move(epochs)},
                                     {"sample",
                                      {{"item_names", record.item_names},
                                       {"class_names", record.class_names},
                                       {"label_values", record.label_values},
                                       {"label_shape", record.label_shape},
                                       {"output_rule", record.output_rule}}}};
        // Written beside, then moved over the old one: a reader never sees half a file.
        const fs::path next = dir / (std::string(kTrainingFile) + ".next");
        {
            std::ofstream file(next, std::ios::trunc);
            file << json.dump(1) << '\n';
            file.close();
            if (!file.good()) return Fail(error, "writing " + next.string() + " failed", false);
        }
        fs::rename(next, dir / kTrainingFile);
        SavedRunRevision::Published();
        return true;
    } catch (const std::exception& e) {
        return Fail(error, std::string("saving the training record failed: ") + e.what(), false);
    }
}

std::optional<TrainingRunRecord> LoadTrainingRunRecord(const std::string& run_id, CaptureRead read) {
    if (!SafeFolderName(run_id)) return std::nullopt;
    try {
        std::ifstream file(GetDebugRunStoreRoot() / run_id / "layers" / kTrainingFile);
        if (!file.is_open()) return std::nullopt;
        using Json = nlohmann::json;
        Json::parser_callback_t filter;
        if (read == CaptureRead::History) {
            filter = [](int depth, Json::parse_event_t event, Json& value) {
                if (depth != 1 || event != Json::parse_event_t::key) return true;
                return value != "sample_trace" && value != "sample";
            };
        }
        const auto json = Json::parse(file, filter);
        if (json.value("schema", std::string{}) != kTrainingSchema) return std::nullopt;
        TrainingRunRecord record;
        record.run_id = run_id;
        record.studio_graph = json.value("studio_graph", "");
        record.checkpoint_id = json.value("checkpoint_id", "");
        record.module_nodes = json.value("module_nodes", std::vector<int>{});
        record.checkpoint_folder = json.value("checkpoint_folder", "");
        record.graph_name = json.value("graph_name", std::string{});
        if (json.contains("sample_trace")) {
            try { record.trace = sample_trace::DecodeFacts(json.at("sample_trace")); }
            catch (const nlohmann::json::exception&) { record.trace = {}; }
        }
        record.total_epochs = json.value("total_epochs", 0);
        record.regression = json.value("regression", false);
        record.scores = json.value("run_scores", TrainingRunScores{});
        for (const auto& row : json.at("epochs")) {
            TrainingEpochRecord e;
            e.epoch = row.at("epoch").get<int>();
            e.train_loss = row.value("train_loss", 0.0f);
            const auto number = [&](const char* key) -> std::optional<float> {
                if (row.contains(key) && row.at(key).is_number()) return row.at(key).get<float>();
                return std::nullopt;
            };
            e.log_line = row.value("log", "");
            e.train_metric = number("train_metric");
            e.val_loss = number("val_loss");
            e.val_metric = number("val_metric");
            e.train_rmse = number("train_rmse");
            e.val_rmse = number("val_rmse");
            e.train_no_pairs = row.value("train_no_pairs", false);
            e.val_no_pairs = row.value("val_no_pairs", false);
            e.train_detail = row.value("train_detail", "");
            e.val_detail = row.value("val_detail", "");
            if (record.Metric() == RunMetric::Unknown) {
                // An older untyped zero may be an unused accumulator.
                e.train_metric.reset();
                e.val_metric.reset();
            }
            record.epochs.push_back(std::move(e));
        }
        if (json.contains("sample")) {
            const auto& s = json.at("sample");
            record.item_names = s.value("item_names", std::vector<std::string>{});
            record.class_names = s.value("class_names", std::vector<std::string>{});
            record.label_values = s.value("label_values", std::vector<float>{});
            record.label_shape = s.value("label_shape", std::vector<size_t>{});
            record.output_rule = s.value("output_rule", std::string{});
        }
        return record;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::optional<CaptureTiming> ReadCaptureTiming(const std::string& run, const std::string& label) {
    if (!SafeFolderName(run) || !SnapshotName(label)) return {};
    try {
        const auto dir = LayerCaptureDir(run, label);
        std::ifstream file(dir / kIndexFile);
        nlohmann::json index;
        if (!(file >> index) || index.at("schema") != kSchema) return {};
        CaptureTiming timing;
        timing.evaluation_ms = index.value("evaluation_ms", -1.0);
        timing.write_ms = index.value("tensor_write_ms", -1.0);
        timing.samples = index.value("samples", size_t{0});
        timing.payload = index.value("payload_bytes", uintmax_t{0});
        timing.missed = index.value("skipped_tensors", size_t{0});
        timing.priorities = index.value("priorities", size_t{0});
        timing.kept = index.value("priority_kept", size_t{0});
        for (const auto& l : index.at("layers")) timing.tensors += l.at("tensors").size();
        for (const auto& entry : fs::directory_iterator(dir))
            if (Plain(entry.path(), false)) timing.files += entry.file_size();
        return timing;
    } catch (const std::exception&) {
        return {};
    }
}

namespace {
struct OwnedSnapshot {
    fs::path dir;
    std::set<fs::path> payload;
};
bool InspectFolder(const fs::path& dir, const std::string& project, CaptureFolder& row,
                   std::vector<OwnedSnapshot>& snapshots) {
    if (!Plain(dir.parent_path(), true) || !Plain(dir, true)) return false;
    row.run = dir.parent_path().filename().string();
    if (!SafeFolderName(row.run)) return false;
    std::set<std::string> records;
    for (const auto& item : fs::directory_iterator(dir)) {
        const auto name = item.path().filename().string();
        if (Plain(item.path(), false)) {
            row.other_bytes += item.file_size();
            records.insert(name == kTrainingFile             ? "Training"
                           : name == "preparation.json"      ? "Data preparation"
                           : name.starts_with("backward-")   ? "Backward history"
                           : name.starts_with("validation-") ? "Validation"
                                                             : "Other");
            continue;
        }
        if (!Plain(item.path(), true)) return false;
        if (!SnapshotName(name)) continue;
        const auto index_path = item.path() / kIndexFile;
        if (!fs::exists(index_path)) continue;  // unfinished write
        if (!Plain(index_path, false)) return false;
        std::ifstream input(index_path);
        nlohmann::json index;
        if (!(input >> index) || index.at("schema") != kSchema || index.at("project") != project ||
            index.at("run") != row.run || index.at("label") != name || !index.at("layers").is_array())
            return false;
        OwnedSnapshot snap{item.path(), {}};
        std::set<std::string> outputs;
        size_t i = 0;
        for (const auto& layer : index.at("layers")) {
            size_t j = 0;
            for (const auto& tensor : layer.at("tensors")) {
                auto role = RoleFromName(tensor.at("role").get<std::string>());
                if (!role) return false;
                const auto slot = j++;
                const auto file = tensor.at("file").get<std::string>();
                // A reference can only reuse an output already verified here.
                // Never give an arbitrary index entry ownership of another file.
                if (*role == CapturedTensorRole::Input && outputs.contains(file)) continue;
                const auto expected =
                    std::to_string(i) + "_" + std::to_string(slot) + "_" +
                    FileName(layer.at("module_index").get<size_t>(), *role, tensor.at("name").get<std::string>());
                if (file != expected || !Plain(item.path() / expected, false)) return false;
                snap.payload.insert(item.path() / expected);
                if (*role == CapturedTensorRole::Output) outputs.insert(file);
            }
            ++i;
        }
        for (const auto& entry : fs::directory_iterator(item.path())) {
            if (entry.path() != index_path && !snap.payload.contains(entry.path())) return false;
            row.snapshot_bytes += entry.file_size();
        }
        row.latest =
            row.snapshots ? std::max(row.latest, fs::last_write_time(index_path)) : fs::last_write_time(index_path);
        ++row.snapshots;
        snapshots.push_back(std::move(snap));
    }
    for (const auto& name : records) row.records += (row.records.empty() ? "" : ", ") + name;
    row.loaded = InUse(row.run);
    return row.snapshots > 0;
}
}  // namespace

std::vector<CaptureFolder> ProjectCaptures(const std::string& project) {
    std::vector<CaptureFolder> folders;
    if (project.empty()) return folders;
    std::error_code ec;
    for (fs::directory_iterator it(GetDebugRunStoreRoot(), ec), end; !ec && it != end; it.increment(ec)) {
        try {
            CaptureFolder row;
            std::vector<OwnedSnapshot> snapshots;
            if (InspectFolder(it->path() / "layers", project, row, snapshots)) folders.push_back(std::move(row));
        } catch (const std::exception&) { /* Unknown ownership or incomplete records stay untouched. */
        }
    }
    if (ec) return {};
    std::sort(folders.begin(), folders.end(),
              [](const auto& a, const auto& b) { return a.latest != b.latest ? a.latest > b.latest : a.run > b.run; });
    return folders;
}

size_t PruneLayerCaptures(size_t keep_runs, const std::string& project, const std::string& current) {
    if (!keep_runs || project.empty() || !SafeFolderName(current)) return 0;
    // All entries, including other projects, bound the number of eligible runs.
    // Under the limit there is no need to open indexes or stat any tensor files.
    std::error_code ec;
    size_t count = 0;
    for (fs::directory_iterator it(GetDebugRunStoreRoot(), ec), end; !ec && it != end; it.increment(ec))
        if (++count > keep_runs) break;
    if (ec || count <= keep_runs) return 0;
    const auto folders = ProjectCaptures(project);
    if (folders.size() <= keep_runs || folders.front().run != current) return 0;
    size_t cleared = 0;
    for (size_t i = keep_runs; i < folders.size(); ++i) {
        const auto& candidate = folders[i];
        if (candidate.loaded) continue;
        try {
            std::unique_lock guard(capture_io, std::try_to_lock);
            if (!guard) break;
            CaptureFolder verified;
            std::vector<OwnedSnapshot> snapshots;
            if (!InspectFolder(GetDebugRunStoreRoot() / candidate.run / "layers", project, verified, snapshots) ||
                verified.loaded || verified.latest != candidate.latest || verified.snapshots != candidate.snapshots)
                continue;
            bool complete = true;
            for (const auto& snap : snapshots) {
                if (!fs::remove(snap.dir / kIndexFile)) {
                    complete = false;
                    break;
                }
                SavedRunRevision::Published();
                for (const auto& payload : snap.payload) fs::remove(payload);
                fs::remove(snap.dir);  // only an empty snapshot folder
            }
            if (complete) ++cleared;
        } catch (const std::exception&) { /* Leave inaccessible files in place. */
        }
    }
    return cleared;
}

}  // namespace cyxwiz
