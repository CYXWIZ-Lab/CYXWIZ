#include "backward_history.h"
#include "debug_host_read.h"
#include "debug_run_paths.h"
#include "captured_node_name.h"
#include "studio_recording.h"
#include "training_pass.h"
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>

namespace cyxwiz::backward_history {
namespace fs = std::filesystem;
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Event, node, module, call, pin, slot, source, output, axis, dtype,
                                  input, name, op, note, shape, values, count)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Pass, version, epoch, batch, update, accumulation, window, truncated,
                                  run, dataset, partition, device, rows, weights, events)
namespace {
constexpr size_t kFileLimit = 4 * 1024 * 1024;
fs::path File(const std::string& run, int epoch) {
    if (run.empty() || run == "." || run == ".." || run.find_first_not_of(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") != std::string::npos ||
        epoch < 1 || epoch > kEpochs) throw std::invalid_argument("Invalid backward history selection");
    return GetDebugRunStoreRoot() / run / "layers" / ("backward-" + std::to_string(epoch) + ".cbor");
}

std::string Operation(int type) {
    using T = gui::NodeType;
    switch (static_cast<T>(type)) {
    case T::Concatenate: return "Concatenate";
    case T::Split: return "Split";
    case T::Add: return "Add";
    case T::Flatten: return "Flatten";
    case T::ReLU: return "ReLU";
    case T::Tanh: return "Tanh";
    case T::Embedding: return "Embedding";
    case T::Dropout: return "Dropout";
    case T::Dense: return "Dense";
    default: return "Backward";
    }
}

void Identify(const StudioRecording& graph, Event& e) {
    const auto* node = graph.Find(e.node);
    if (!node) return;
    if (e.name.empty()) e.name = node->name;
    if (e.op.empty()) e.op = Operation(node->type);
    if (e.pin < 0) {
        for (const auto& p : node->pins) if (p[0] == (e.input ? 0 : 1)) {
            e.pin = p[1];
            break;
        }
    }
    if (e.input && e.source < 0) for (const auto& edge : graph.edges) {
        if (edge[2] == e.node && edge[3] == e.pin) {
            e.source = edge[0];
            e.output = edge[1];
            break;
        }
    }
}
} // namespace

void Save(const Pass& pass) {
    auto file = File(pass.run, pass.epoch);
    nlohmann::json record = pass;
    if (pass.columns) {
        record["row_targets"] = pass.targets;
        record["row_scores"] = pass.scores;
        record["row_columns"] = pass.columns;
    }
    auto bytes = nlohmann::json::to_cbor(record);
    if (bytes.size() > kFileLimit && pass.columns)
        bytes = nlohmann::json::to_cbor(nlohmann::json(pass)); // retain the original pin history first
    if (bytes.size() > kFileLimit) throw std::runtime_error("Backward history exceeded its byte limit");
    fs::create_directories(file.parent_path());
    auto tmp = file;
    tmp += ".tmp";
    std::ofstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.open(tmp, std::ios::binary | std::ios::trunc);
    stream.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    stream.close();
    fs::rename(tmp, file);
}

std::vector<int> Epochs(const std::string& run) {
    std::vector<int> epochs;
    std::error_code ec;
    for (int i = 1; i <= kEpochs; ++i)
        if (fs::is_regular_file(File(run, i), ec)) epochs.push_back(i);
    return epochs;
}

std::optional<Pass> Load(const std::string& run, int epoch) {
    const auto file = File(run, epoch);
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) return {};
    if (fs::file_size(file, ec) > kFileLimit) throw std::runtime_error("Oversized backward history");
    std::ifstream stream(file, std::ios::binary);
    const auto record = nlohmann::json::from_cbor(stream);
    auto pass = record.get<Pass>();
    if (record.contains("row_columns")) {
        const size_t n = record.at("row_columns").get<size_t>();
        const auto& scores = record.at("row_scores");
        const auto& labels = record.at("row_targets");
        if (n < 2 || n > 4096 || scores.size() > 4096 || scores.size() != pass.rows.size()*n ||
            (labels.size() != pass.rows.size() && labels.size() != scores.size()))
            throw std::runtime_error("Invalid sample trace shape");
        pass.columns = n;
        pass.targets = labels.get<std::vector<float>>();
        pass.scores = scores.get<std::vector<float>>();
    }
    if (pass.version != 1 || pass.run != run || pass.epoch != epoch || pass.batch != 1 ||
        pass.events.size() > kEvents || pass.rows.size() > 65536)
        throw std::runtime_error("Invalid backward history header");
    for (const auto& e : pass.events) {
        size_t product = 1;
        for (size_t n : e.shape) {
            if (!n || product > SIZE_MAX / n) throw std::runtime_error("Invalid pin shape");
            product *= n;
        }
        if (e.shape.size() > 16 || (e.count && product != e.count) ||
            e.values.size() > std::min(kValues, e.count) || e.slot < 0 || e.call < 1)
            throw std::runtime_error("Invalid backward pin record");
    }
    return pass;
}

Recorder::Recorder(IExecutableModel& model, const std::vector<BuiltModuleProvenance>& modules,
                   const RunObjective& objective, const StudioRecording& graph, Pass pass)
    : model_(model), modules_(modules), objective_(objective), graph_(graph), pass_(std::move(pass)) {
    for (size_t i = 0; i < objective.Count(); ++i) pass_.weights.push_back(objective.At(i).weight);
    prior_ = model_.ExchangeHistory(this);
}

Recorder::~Recorder() { model_.ExchangeHistory(prior_); }

void Recorder::CaptureRows(const Tensor& targets, const Tensor& scores) noexcept try {
    const auto& shape = scores.Shape();
    const size_t rows = pass_.rows.size();
    if (!rows || shape.size() != 2 || shape[0] != rows || shape[1] < 2 || scores.NumElements() > 4096 ||
        targets.Shape().empty() || targets.Shape().front() != rows ||
        (targets.NumElements() != rows && targets.Shape() != shape)) return;
    std::vector<float> labels(targets.NumElements()), output(scores.NumElements());
    ReadDebugValues(targets.GetRowMajorFlatArray(), labels.data(), "StudioSampleTrace", "training targets");
    ReadDebugValues(scores.GetRowMajorFlatArray(), output.data(), "StudioSampleTrace", "loss input scores");
    pass_.columns = shape[1];
    pass_.scores = std::move(output);
    pass_.targets = std::move(labels);
} catch (...) {
    // Optional debugger reads must never prevent the optimizer step.
}

void Recorder::Finish() noexcept {
    try {
        if (pass_.events.empty()) return;
        Save(pass_);
        spdlog::info("Backward history saved for {} epoch {} batch {} ({} pin observations)",
                     pass_.run, pass_.epoch, pass_.batch, pass_.events.size());
    } catch (const std::exception& e) {
        spdlog::warn("Backward history could not be saved: {}", e.what());
    }
}

void Recorder::Append(Event e, const Tensor* tensor) {
    if (pass_.events.size() >= kEvents || pass_.truncated) { pass_.truncated = true; return; }
    Identify(graph_, e);
    if (e.name.empty()) e.name = e.op.empty() ? "Node" : e.op;
    if (e.name.size() > 256) e.name.resize(256);
    for (const auto& old : pass_.events)
        if (old.node == e.node && old.module == e.module && old.input == e.input && old.slot == e.slot)
            ++e.call;
    if (tensor && !e.input && e.op == "Dense" && e.name == "Dense N" && !tensor->Shape().empty())
        e.name = "Dense " + std::to_string(tensor->Shape().back());
    if (e.input && e.op == "Dense" && !pass_.events.empty() && e.name == "Dense N")
        e.name = pass_.events.back().name;
    if (e.input && e.op == "Embedding") {
        e.note = "No derivative";
        tensor = nullptr;
    }
    if (tensor) {
        e.shape = tensor->Shape();
        e.dtype = static_cast<int>(tensor->GetDataType());
        e.count = tensor->NumElements();
        if (e.count && tensor->GetDataType() == DataType::Float32) {
            try {
                const auto count = std::min(e.count, kValues);
                e.values.resize(count);
                const auto flat = tensor->GetRowMajorFlatArray();
                ReadDebugValues(flat(af::seq(0, static_cast<int>(count)-1)), e.values.data(),
                                "StudioBackwardHistory", "training pin prefix");
            } catch (...) {
                e.values.clear();
                e.note = "Read unavailable";
            }
        } else e.note = "Unsupported or empty gradient";
    }
    pass_.events.push_back(std::move(e));
}

void Recorder::LossReturn(size_t head, const Tensor& value) noexcept try {
    const auto& loss = objective_.At(head);
    Event e;
    e.node = loss.node_id;
    e.name = loss.label;
    e.op = "Loss";
    e.input = true;
    e.pin = loss.prediction_pin_id;
    e.module = -2 - static_cast<int>(head);
    Append(std::move(e), &value);
} catch (...) { pass_.truncated = true; }

void Recorder::Sequential(size_t module, bool input, const Tensor& value) noexcept try {
    Event e;
    e.module = static_cast<int>(module);
    e.input = input;
    for (const auto& m : modules_) if (m.module_index == module) {
        // One compiled layer may include reshape adapters. Its last module
        // receives the output gradient and its first returns the input gradient.
        // Intermediate tensors have no corresponding canvas pin.
        size_t first = module, last = module;
        for (const auto& other : modules_) {
            if (other.compiled_layer_index != m.compiled_layer_index || other.node_id != m.node_id ||
                !other.module_index) continue;
            first = std::min(first, *other.module_index);
            last = std::max(last, *other.module_index);
        }
        if (module != (input ? first : last)) return;
        e.module = static_cast<int>(first);
        e.node = m.node_id;
        e.name = CapturedNodeName(m);
        e.op = Operation(static_cast<int>(m.node_type));
        break;
    }
    Append(std::move(e), &value);
} catch (...) { pass_.truncated = true; }

void Recorder::Graph(int node, int pin, int slot, bool input, int source, int output,
                     const Tensor* value, int axis, const char* note) noexcept try {
    Event e;
    e.node = node;
    e.input = input;
    e.pin = pin;
    e.slot = slot;
    e.source = source;
    e.output = output;
    e.axis = axis;
    e.note = note;
    for (const auto& m : modules_) if (m.node_id == node && m.module_index) {
        e.module = static_cast<int>(*m.module_index);
        if (!m.node_name.empty()) e.name = CapturedNodeName(m);
        break;
    }
    Append(std::move(e), value);
} catch (...) { pass_.truncated = true; }

std::optional<size_t> MapIndex(const Pass& pass, size_t from, size_t to, size_t index) {
    const auto& a = pass.events.at(from);
    const auto& b = pass.events.at(to);
    if (index >= a.count || !b.count) return {};
    auto feeds = [](const Event& x, const Event& y) {
        return x.input && !y.input && x.source >= 0 && x.source == y.node && x.output == y.pin;
    };
    if (from == to || ((feeds(a,b) || feeds(b,a)) && a.shape == b.shape)) return index;
    if (a.node != b.node || a.module != b.module || a.call != b.call || a.input == b.input) return {};
    if (a.op == "Flatten" && a.count == b.count) return index;
    if (a.op == "ReLU" || a.op == "Dropout" || a.op == "Tanh" || a.op == "Add")
        return a.shape == b.shape ? std::optional<size_t>(index) : std::nullopt;
    if (a.op != "Concatenate" && a.op != "Split") return {};
    const bool join = a.input == (a.op == "Concatenate");
    const auto& part = join ? a : b;
    const auto& whole = join ? b : a;
    if (a.axis < 0 || a.axis != b.axis || a.axis >= int(whole.shape.size()) ||
        part.shape.size() != whole.shape.size()) return {};
    size_t stride = 1, offset = 0;
    for (size_t j = a.axis + 1; j < whole.shape.size(); ++j) stride *= whole.shape[j];
    const size_t width = whole.shape[a.axis] * stride, size = part.shape[a.axis] * stride;
    for (const auto& x : pass.events) {
        if (x.node != a.node || x.call != a.call || x.input != part.input || x.slot >= part.slot) continue;
        if (x.shape.size() != whole.shape.size() || x.shape[a.axis] > (width - offset)/stride) return {};
        offset += x.shape[a.axis] * stride;
    }
    if (!size || size > width - offset) return {};
    if (join) return index/size*width + offset + index%size;
    const size_t col = index%width;
    if (col < offset || col-offset >= size) return {};
    return index/width*size + col-offset;
}
} // namespace cyxwiz::backward_history
