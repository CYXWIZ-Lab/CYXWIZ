#include "backward_history.h"
#include <cyxwiz/losses/classification.h>
#include "debug_host_read.h"
#include "debug_run_paths.h"
#include "captured_node_name.h"
#include "studio_recording.h"
#include "training_pass.h"
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

namespace cyxwiz::backward_history {
namespace fs = std::filesystem;
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(RowLoss, node, pin, mean, denominator, reduced, smoothing, terms, mass, valid, class_weights, class_weight_count)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(TransformStep, name, before, after, decisions)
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
    if (!pass.losses.empty() || !pass.transforms.empty()) record["detail_version"] = 1;
    if (!pass.losses.empty()) record["row_losses"] = pass.losses;
    if (!pass.transforms.empty()) record["transforms"] = pass.transforms;
    auto bytes = nlohmann::json::to_cbor(record);
    if (bytes.size() > kFileLimit && (!pass.transforms.empty() || !pass.losses.empty())) {
        record.erase("detail_version");
        record.erase("transforms");
        record.erase("row_losses");
        bytes = nlohmann::json::to_cbor(record);
    }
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
    // Optional detail schema evolves independently of the pin history.
    if (record.value("detail_version",0)!=1) return pass;
    if (record.contains("row_losses")) {
        const auto& data = record.at("row_losses");
        if (!data.is_array() || data.size() > 16 || pass.rows.empty() || pass.rows.size() > 4096)
            throw std::runtime_error("Invalid loss detail size");
        for (const auto& item : data) {
            auto loss = item.get<RowLoss>();
            if (loss.class_weights.size()!=std::min<size_t>(loss.class_weight_count,128) ||
                loss.terms.size()!=pass.rows.size() || loss.mass.size()!=pass.rows.size() ||
                loss.valid.size()!=pass.rows.size() ||
                std::any_of(loss.valid.begin(),loss.valid.end(),[](float v){return v!=0 && v!=1;}))
                throw std::runtime_error("Invalid loss detail shape");
            pass.losses.push_back(std::move(loss));
        }
    }
    if (record.contains("transforms")) {
        const auto& data = record.at("transforms");
        if (!data.is_array() || data.size()>32) throw std::runtime_error("Invalid transform count");
        for (const auto& item : data) {
            auto step = item.get<TransformStep>();
            if (step.name.size()>96 || step.before.size()>96 || step.after.size()>96 ||
                step.decisions.size()!=std::min<size_t>(pass.rows.size(),128) ||
                std::any_of(step.decisions.begin(),step.decisions.end(),[](const auto& s){return s.size()>512;}))
                throw std::runtime_error("Invalid transform detail");
            pass.transforms.push_back(std::move(step));
        }
    }
    return pass;
}

std::optional<double> Contribution(const RowLoss& loss, size_t slot, float weight) {
    if (slot >= loss.terms.size() || !(loss.denominator > 0) ||
        !std::isfinite(loss.denominator) || !std::isfinite(loss.reduced) ||
        !std::isfinite(loss.terms[slot]) || !std::isfinite(weight)) return {};
    return double(loss.terms[slot]) * weight / loss.denominator;
}

std::optional<BranchCheck> CheckBranch(const Pass& pass, size_t event, size_t index,
                                        const std::vector<size_t>& inputs) {
    if (pass.truncated || event>=pass.events.size() || inputs.size()<2) return {};
    const auto& out=pass.events[event];
    if (out.input || index>=out.values.size() || !std::isfinite(out.values[index])) return {};
    BranchCheck result;
    for (auto i:inputs) {
        if (i>=event) return {};
        const auto& in=pass.events[i];
        if (!in.input || in.source!=out.node || in.output!=out.pin || in.shape!=out.shape ||
            index>=in.values.size() || !std::isfinite(in.values[index])) return {};
        result.sum+=in.values[index];
    }
    result.residual=result.sum-out.values[index];
    result.tolerance=1e-6+1e-5*std::abs(double(out.values[index]));
    result.matches=std::abs(result.residual)<=result.tolerance;
    return result;
}

void LossCapture::OnCrossEntropy(const Loss* owner, const af::array& terms, const af::array& mass,
        const af::array& valid, const af::array* denominator, const af::array& reduced,
        float smoothing) noexcept try {
    const auto n=terms.elements();
    if (n<1 || n>4096 || mass.elements()!=n || valid.elements()!=n || reduced.elements()!=1 ||
        (denominator && denominator->elements()!=1) || heads_++>=16) return;
    // A single bounded debug transfer per head. No new objective evaluation.
    auto rows=af::join(0,af::flat(terms),af::flat(mass),af::flat(valid));
    auto packed=af::join(0,rows,af::flat(reduced),af::flat(denominator ? *denominator : reduced));
    std::vector<float> data(static_cast<size_t>(packed.elements()));
    ReadDebugValues(packed,data.data(),"StudioSampleTrace","cross entropy terms and reduction");
    RowLoss loss;
    loss.terms.assign(data.begin(),data.begin()+n);
    loss.mass.assign(data.begin()+n,data.begin()+2*n);
    loss.valid.assign(data.begin()+2*n,data.begin()+3*n);
    loss.mean=denominator!=nullptr;
    loss.denominator=denominator ? data.back() : 1.f;
    loss.reduced=data[3*n];
    loss.smoothing=smoothing;
    if (const auto* ce=dynamic_cast<const CrossEntropyLoss*>(owner)) {
        const auto& weights=ce->GetClassWeights();
        loss.class_weight_count=weights.size();
        loss.class_weights.assign(weights.begin(),weights.begin()+std::min<size_t>(128,weights.size()));
    }
    recorder_.AddLoss(owner,std::move(loss));
} catch (...) {
    // An optional read must never change a training step.
}

void Recorder::AddLoss(const Loss* owner, RowLoss&& loss) noexcept try {
    if (loss.terms.empty() || loss.terms.size()!=pass_.rows.size() || pass_.losses.size()>=16) return;
    for (size_t i=0;i<objective_.Count();++i) {
        if (&objective_.LossAt(i)!=owner) continue;
        loss.node=objective_.At(i).node_id;
        loss.pin=objective_.At(i).prediction_pin_id;
        pass_.losses.push_back(std::move(loss));
        return;
    }
} catch (...) {}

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
