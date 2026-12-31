#include "live_graph_compile.h"

#include "extension_node_registry.h"
#include "model_builder.h"
#include "graph_executable_model.h"
#include "captured_node_name.h"
#include "layer_capture.h"
#include "normalize_from_training.h"
#include "rl/engine_terms.h"
#include "weight_start.h"

#include <cyxwiz/device.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <functional>
#include <numeric>
#include <map>
#include <string>
#include <string_view>
#include <stdexcept>
#include <tuple>

namespace cyxwiz {

namespace {

size_t ElementBytes(DataType type) {
    switch (type) {
        case DataType::UInt8: return 1;
        case DataType::Float32:
        case DataType::Int32: return 4;
        case DataType::Float64:
        case DataType::Int64: return 8;
        default: return 0;
    }
}

// Match the module and name order in LayerCapture::RecordModuleTensors.
using ModuleState = std::map<size_t, std::map<std::string, const CutState*>>;

// Use the runtime's ordered edges, including slots for optional inputs. The
// compiler's shapes exclude the batch axis. Never read a tensor value here.
std::vector<layer_capture::Request> CaptureRequestsFor(const ModelLayers& layers, const ModuleState& state,
                                                       const TrainingConfiguration& config) {
    using namespace layer_capture;
    std::vector<Request> activations, parameters;
    const auto& modules = layers.provenance;
    const bool graph = config.RunsOnGraphRuntime();
    if (graph) {
        const auto& plan = config.graph_plan;
        const auto routing = GraphExecutableModel::BuildNodeEdges(plan);
        std::vector<int> ids;
        for (const auto& p : modules) {
            if (!p.module_index) continue;
            if (*p.module_index >= ids.size()) ids.resize(*p.module_index + 1, -1);
            ids[*p.module_index] = p.node_id;
        }
        const auto& ops = config.graph_op_node_ids;
        for (size_t i = 0; i < plan.nodes.size(); ++i) {
            const auto& node = plan.nodes[i];
            const auto it = std::find(ids.begin(), ids.end(), node.node_id);
            if (it == ids.end() && std::find(ops.begin(), ops.end(), node.node_id) == ops.end()) continue;
            const size_t index = it == ids.end() ? CapturedLayer::kGraphOperation : size_t(it - ids.begin());
            auto add = [&](int pin, int source, const char* role, size_t slot) {
                std::string name = role;
                if (slot) name += " " + std::to_string(slot + 1);
                Request row{{index, node.node_id, 0, pin, role, name}, node.name, {}};
                auto found = config.output_pin_shapes.find(source);
                if (found != config.output_pin_shapes.end()) row.shape = found->second;
                for (const auto& field : config.fields) {
                    if (field.pin_id < 0 || field.pin_id != source) continue;
                    row.width = ElementBytes(field.dtype);
                    break;
                }
                activations.push_back(std::move(row));
            };
            const auto& edges = routing[i].incoming;
            for (size_t j = 0; j < edges.size(); ++j)
                if (edges[j].from_node_id >= 0) add(edges[j].to_pin_id, edges[j].from_pin_id, "input", j);
            if (node.type == gui::NodeType::Split) {
                for (size_t j = 0; j < node.output_pin_ids.size(); ++j)
                    add(node.output_pin_ids[j], node.output_pin_ids[j], "output", j);
            } else {
                int pin = routing[i].output_pin;
                if (pin < 0 && !node.output_pin_ids.empty()) pin = node.output_pin_ids.front();
                add(pin, pin, "output", 0);
            }
        }
    }
    for (size_t i = 0; i < modules.size(); ++i) {
        const auto& p = modules[i];
        if (!p.module_index) continue;
        const auto index = *p.module_index;
        const auto name = CapturedNodeName(p);
        if (!graph) {
            // Layout adapters can share a compiled layer. Only the boundary
            // shapes are known before their first forward.
            auto in = p.input_shape, out = p.output_shape;
            if (i && modules[i - 1].compiled_layer_index == p.compiled_layer_index) in.clear();
            if (i + 1 < modules.size() && modules[i + 1].compiled_layer_index == p.compiled_layer_index) out.clear();
            activations.push_back({{index, p.node_id, 0, -1, "input", "input"}, name, in});
            activations.push_back({{index, p.node_id, 0, -1, "output", "output"}, name, out});
        }
        const auto group = state.find(index);
        if (group == state.end()) continue;
        for (bool gradient : {false, true}) {
            for (const auto& [key, tensor] : group->second) {
                const bool kept = tensor->role == ModelStateRole::Statistic;
                if (gradient && kept) continue;
                const char* role = gradient ? "gradient" : kept ? "state" : "parameter";
                parameters.push_back({{index, p.node_id, 0, -1, role, key},
                                      name, *tensor->shape, ElementBytes(tensor->dtype)});
            }
        }
    }
    activations.insert(activations.end(), parameters.begin(), parameters.end());
    return activations;
}

void Mix(uint64_t& h, std::string_view text) {
    // Eight bytes at a time: this runs on every frame, and a Row Filter that
    // names its files can hold megabytes.
    for (; text.size() >= sizeof(uint64_t); text.remove_prefix(sizeof(uint64_t))) {
        uint64_t word = 0;
        std::memcpy(&word, text.data(), sizeof(word));
        h = (h ^ word) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 32;
    }
    for (unsigned char c : text) {
        h ^= c;
        h *= 0x100000001b3ULL;
    }
    h ^= 0xff;
    h *= 0x100000001b3ULL;
}

void Mix(uint64_t& h, long long value) {
    // This revision is local to the live compiler. Mix numeric fields
    // directly instead of formatting every pin and link on every frame.
    h ^= static_cast<uint64_t>(value);
    h *= 0x100000001b3ULL;
}

// Skip the sort buffer for strictly increasing keys. Keep the
// same canonical order for imported or reordered graphs without moving nodes.
template <typename T, typename Less, typename Visit>
void VisitSorted(const std::vector<T>& rows, Less less, Visit visit) {
    const auto unordered = [&](const T& a, const T& b) { return !less(a, b); };
    if (std::adjacent_find(rows.begin(), rows.end(), unordered) == rows.end()) {
        for (const auto& row : rows) visit(row);
        return;
    }
    std::vector<const T*> sorted;
    sorted.reserve(rows.size());
    for (const auto& row : rows) sorted.push_back(&row);
    std::sort(sorted.begin(), sorted.end(), [&](const T* a, const T* b) { return less(*a, *b); });
    for (const auto* row : sorted) visit(*row);
}

}  // namespace

LiveGraphCompile::~LiveGraphCompile() {
    // A running compile holds only its own graph copy; wait so it does not
    // outlive the objects it logs through.
    if (pending_.valid()) pending_.wait();
}

uint64_t LiveGraphCompile::HashGraph(const std::vector<gui::MLNode>& nodes,
                                     const std::vector<gui::NodeLink>& links) {
    uint64_t h = 0xcbf29ce484222325ULL;
    Mix(h, nodes.size());
    Mix(h, links.size());
    const auto mix_pins = [&](const auto& pins) {
        Mix(h, pins.size());
        for (const auto& pin : pins) {
            Mix(h, pin.id);
            Mix(h, pin.name);
            Mix(h, static_cast<long long>(pin.type));
            Mix(h, pin.is_input);
            Mix(h, pin.is_variadic);
            Mix(h, pin.min_connections);
            Mix(h, pin.max_connections);
        }
    };
    VisitSorted(nodes, [](const auto& a, const auto& b) { return a.id < b.id; }, [&](const auto& node) {
        Mix(h, node.id);
        Mix(h, static_cast<long long>(node.type));
        Mix(h, node.name);
        if (node.type == gui::NodeType::PluginCustom) {
            Mix(h, node.extension_type_id);
            Mix(h, node.extension_version);
            Mix(h, node.extension_content_hash);
            Mix(h, node.extension_missing);
            Mix(h, node.extension_load_note);
        }
        Mix(h, node.parameters.size());
        for (const auto& [key, value] : node.parameters) {
            Mix(h, key);
            Mix(h, value);
        }
        mix_pins(node.inputs);
        mix_pins(node.outputs);
    });
    const auto link_key = [](const auto& link) {
        return std::tie(link.from_node, link.from_pin, link.to_node, link.to_pin);
    };
    VisitSorted(links, [&](const auto& a, const auto& b) { return link_key(a) < link_key(b); },
                [&](const auto& link) {
                    Mix(h, link.from_node);
                    Mix(h, link.from_pin);
                    Mix(h, link.to_node);
                    Mix(h, link.to_pin);
                });
    return h;
}

void LiveGraphCompile::Collect() {
    if (!pending_.valid() ||
        pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return;
    }
    try {
        auto completed = pending_.get();
        if (completed->revision != seen_revision_) return;
        result_ = std::move(completed);
        ++result_serial_;
    } catch (const std::exception& error) {
        spdlog::warn("Live graph compile failed: {}", error.what());
        pending_ = {};
    }
}

void LiveGraphCompile::Update(const std::vector<gui::MLNode>& nodes,
                              const std::vector<gui::NodeLink>& links,
                              bool count_parameters,
                              Clock::time_point now) {
    canvas_empty_ = nodes.empty();
    // An extension (or a task's Python term) registered, removed or approved changes what the graph
    // compiles to, without a graph edit; so does a table or a profile the Normalize column check can
    // now read (its notes).
    uint64_t revision =
        HashGraph(nodes, links) ^ (ExtensionNodeRegistry::Instance().Generation() * 0x9E3779B97F4A7C15ULL) ^
        (rl::EngineTermRegistry::Instance().Changes() * 0xD6E8FEB86659FD93ULL) ^
        (invalidations_ * 0xC2B2AE3D27D4EB4FULL) ^ (ColumnCheckSourcesGeneration() * 0x165667B19E3779F9ULL);
    // A different project can resolve the same relative weights to a different file.
    Mix(revision, project_root);
    if (!seen_any_ || revision != seen_revision_) {
        seen_any_ = true;
        seen_revision_ = revision;
        last_change_ = now;
    }
    // Compare a finished worker against this frame, including a change made
    // while the worker was running or waiting for collection.
    Collect();
    const bool up_to_date = result_ && result_->revision == revision &&
                            (result_->parameters_requested || !count_parameters);
    const bool running = pending_.valid();
    if (up_to_date || running || now - last_change_ < debounce) return;
    if (nodes.empty()) {
        result_.reset();
        return;
    }

    requested_revision_ = revision;
    pending_ = std::async(std::launch::async,
        [nodes, links, revision, count_parameters, root = project_root]() {
            auto result = std::make_shared<Result>();
            result->revision = revision;
            result->parameters_requested = count_parameters;
            // allow_unloaded_data: the canvas view compiles from the saved
            // data contract; data readiness is reported as issues. Off the
            // GUI thread, so a table on disk may be read for its notes.
            const QuietModelBuildScope quiet;  // no Console lines per edit
            result->config = GraphCompiler{}.ReadTableFiles(true).Compile(nodes, links, true);
            if (!count_parameters || result->config.layers.empty()) return result;
            try {
                TrainingConfiguration buildable = result->config;
                ResolveProjectRelativePaths(buildable, root);
                // Build where training would: the worker otherwise starts on
                // ArrayFire's default backend, not the selected route.
                Device::ActivateProcessDeviceOnThisThread();
                ModelLayers layers;
                std::string error;
                if (ReadModelLayers(buildable, layers, error)) {
                    // Learnable parameters: state such as BatchNorm's running
                    // statistics is not trained.
                    std::vector<std::pair<std::string, long long>> named;
                    ModuleParameterShapes shapes;
                    ModuleState state;
                    for (const CutState& tensor : layers.state) {
                        // "layer<module>.<name>"
                        const size_t dot = tensor.name.find('.');
                        if (!tensor.shape || dot == std::string::npos || dot <= 5)
                            throw std::runtime_error("Missing layer state metadata for " + tensor.name);
                        const size_t module = std::stoul(tensor.name.substr(5, dot - 5));
                        const auto key = tensor.name.substr(dot + 1);
                        shapes[module].emplace_back(key, *tensor.shape);
                        state[module].emplace(key, &tensor);
                        if (tensor.role == ModelStateRole::Statistic) continue;
                        named.emplace_back(tensor.name, std::accumulate(tensor.shape->begin(), tensor.shape->end(), 1LL,
                                                                        std::multiplies<>()));
                    }
                    result->layer_parameters = CountParametersPerLayer(named, CompiledLayerOfModule(layers.provenance));
                    result->weight_slots = ::cyxwiz::WeightSlots(shapes, layers.provenance);
                    result->requests = CaptureRequestsFor(layers, state, result->config);
                    result->memory = EstimateTrainingMemory(buildable, layers);
                    if (const auto selected = Device::GetProcessDevice()) {
                        const DeviceInfo device = Device(selected->type, selected->device_id).GetInfo();
                        if (device.memory_total_known) {
                            result->memory.device_name = device.name;
                            result->memory.device_memory_bytes = device.memory_total;
                        }
                    }
                    result->parameters_counted = true;
                } else {
                    spdlog::debug("Live graph compile: parameter count skipped: {}", error);
                }
            } catch (const std::exception& error) {
                spdlog::debug("Live graph compile: parameter count skipped: {}", error.what());
            }
            return result;
        });
}

LiveCompileState LiveGraphCompile::State() const {
    if (pending_.valid()) return LiveCompileState::Compiling;
    if (!result_) return LiveCompileState::NotCompiled;
    return result_->config.is_valid ? LiveCompileState::Compiled : LiveCompileState::Failed;
}

const std::map<size_t, long long>& LiveGraphCompile::LayerParameters() const {
    static const std::map<size_t, long long> empty;
    return result_ ? result_->layer_parameters : empty;
}

const std::vector<weight_match::LayerSlot>& LiveGraphCompile::WeightSlots() const {
    static const std::vector<weight_match::LayerSlot> empty;
    return result_ ? result_->weight_slots : empty;
}

const ModelMemoryEstimate& LiveGraphCompile::Memory() const {
    static const ModelMemoryEstimate none;
    return result_ ? result_->memory : none;
}

const TrainingConfiguration* LiveGraphCompile::CleanConfig() const {
    if (!UpToDate()) return nullptr;
    const auto& issues = result_->config.issues;
    const bool error = std::any_of(issues.begin(), issues.end(),
                                   [](const ValidationIssue& i) { return i.level == IssueLevel::Error; });
    return error ? nullptr : &result_->config;
}

bool LiveGraphCompile::NodeHasError(int node_id) const {
    if (!UpToDate()) return false;
    for (const auto& issue : result_->config.issues)
        if (issue.node_id == node_id && issue.level == IssueLevel::Error && !issue.message.empty()) return true;
    return false;
}

std::string LiveGraphCompile::NodeErrorMessage(int node_id) const {
    if (!UpToDate()) return {};
    for (const auto& issue : result_->config.issues) {
        if (issue.node_id == node_id && issue.level == IssueLevel::Error) return issue.message;
    }
    return {};
}

}  // namespace cyxwiz
