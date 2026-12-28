#include "live_graph_compile.h"

#include "extension_node_registry.h"
#include "model_builder.h"
#include "graph_executable_model.h"
#include "captured_node_name.h"
#include "layer_capture.h"
#include "rl/engine_terms.h"
#include "weight_start.h"

#include <cyxwiz/device.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <exception>
#include <string>
#include <string_view>
#include <tuple>

namespace cyxwiz {

namespace {

// Use the runtime's ordered edges, including slots for optional inputs. The
// compiler's shapes exclude the batch axis. Never read a tensor value here.
std::vector<layer_capture::Request> CaptureRequestsFor(BuiltExecutableModel& built,
                                                       const TrainingConfiguration& config) {
    using namespace layer_capture;
    std::vector<Request> activations, parameters;
    auto* graph = dynamic_cast<GraphExecutableModel*>(built.model.get());
    const auto& modules = built.module_provenance;
    if (graph) {
        const auto& plan = graph->Plan();
        const auto& ids = graph->LayerNodeIds();
        const auto& ops = graph->GraphOpNodeIds();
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
                    switch (field.dtype) {
                        case DataType::UInt8:
                            row.width = 1;
                            break;
                        case DataType::Float32:
                        case DataType::Int32:
                            row.width = 4;
                            break;
                        case DataType::Float64:
                        case DataType::Int64:
                            row.width = 8;
                            break;
                        default:
                            row.width = 0;
                            break;
                    }
                }
                activations.push_back(std::move(row));
            };
            const auto& edges = graph->CaptureInputs(i);
            for (size_t j = 0; j < edges.size(); ++j)
                if (edges[j].from_node_id >= 0) add(edges[j].to_pin_id, edges[j].from_pin_id, "input", j);
            if (node.type == gui::NodeType::Split) {
                for (size_t j = 0; j < node.output_pin_ids.size(); ++j)
                    add(node.output_pin_ids[j], node.output_pin_ids[j], "output", j);
            } else {
                int pin = graph->CaptureOutput(i);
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
        auto* module = built.model->LayerModule(index);
        if (!module) continue;
        const auto tensors = module->GetParameters();
        const auto state = module->GetStateNames();
        for (bool gradient : {false, true}) {
            for (const auto& [key, tensor] : tensors) {
                const bool kept = std::find(state.begin(), state.end(), key) != state.end();
                if (gradient && kept) continue;
                const char* role = gradient ? "gradient" : kept ? "state" : "parameter";
                parameters.push_back({{index, p.node_id, 0, -1, role, key},
                                      name,
                                      tensor.Shape(),
                                      tensor.NumElements() ? tensor.NumBytes() / tensor.NumElements() : 0});
            }
        }
    }
    activations.insert(activations.end(), parameters.begin(), parameters.end());
    return activations;
}

void Mix(uint64_t& h, std::string_view text) {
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
    // compiles to, without a graph edit.
    uint64_t revision =
        HashGraph(nodes, links) ^ (ExtensionNodeRegistry::Instance().Generation() * 0x9E3779B97F4A7C15ULL) ^
        (rl::EngineTermRegistry::Instance().Changes() * 0xD6E8FEB86659FD93ULL) ^
        (invalidations_ * 0xC2B2AE3D27D4EB4FULL);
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
            // data contract; data readiness is reported as issues.
            const QuietModelBuildScope quiet;  // no Console lines per edit
            result->config = GraphCompiler{}.Compile(nodes, links, true);
            if (!count_parameters || result->config.layers.empty()) return result;
            try {
                TrainingConfiguration buildable = result->config;
                ResolveProjectRelativePaths(buildable, root);
                // Build where training would: the worker otherwise starts on
                // ArrayFire's default backend, not the selected route.
                Device::ActivateProcessDeviceOnThisThread();
                auto built = BuildExecutableFromConfig(buildable);
                if (built.ok()) {
                    // Learnable parameters: state such as BatchNorm's running
                    // statistics is not trained.
                    const auto state = built.model->GetStateParameterNames();
                    std::vector<std::pair<std::string, long long>> named;
                    for (const auto& [name, tensor] : built.model->GetParameters()) {
                        if (state.count(name)) continue;
                        named.emplace_back(name, static_cast<long long>(tensor.NumElements()));
                    }
                    result->layer_parameters = CountParametersPerLayer(named, CompiledLayerOfModule(built.module_provenance));
                    result->weight_slots = ::cyxwiz::WeightSlots(*built.model, built.module_provenance);
                    result->requests = CaptureRequestsFor(built, result->config);
                    result->memory = EstimateTrainingMemory(built, result->config.input_shape,
                                                            result->config.batch_size);
                    if (const auto selected = Device::GetProcessDevice()) {
                        const DeviceInfo device = Device(selected->type, selected->device_id).GetInfo();
                        if (device.memory_total_known) {
                            result->memory.device_name = device.name;
                            result->memory.device_memory_bytes = device.memory_total;
                        }
                    }
                    result->parameters_counted = true;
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
