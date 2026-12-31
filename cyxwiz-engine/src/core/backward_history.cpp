#include "backward_history.h"
#include "studio_pin_binding.h"
#include "classification_argmax.h"
#include <cyxwiz/loss.h>
#include "debug_host_read.h"
#include "debug_run_paths.h"
#include "captured_node_name.h"
#include "studio_recording.h"
#include "training_pass.h"
#include "optimizer_update_branches.h"
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

namespace cyxwiz::backward_history {
namespace fs = std::filesystem;
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(RowLoss, node, pin, mean, denominator, reduced, smoothing, terms, mass, valid, class_weights, class_weight_count, kind, parameter)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(TransformStep, name, before, after, decisions)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(ValidationHead, node, pin, name, weight, loss, metric, divisor, regression)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(ValidationBatch::Input, reduction, pass_weight, targets, predictions, probabilities)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(ValidationBatch, batch, rows, transforms, inputs)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Validation, run, epoch, processed, batches, total, prefix, heads)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Event, node, module, call, pin, slot, source, output, axis, dtype,
                                  input, name, op, note, shape, values, count)
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Pass, version, epoch, batch, update, accumulation, window, truncated,
                                  run, dataset, partition, device, rows, weights, events)
namespace {
constexpr size_t kFileLimit = 4 * 1024 * 1024;
// Optional and independently versioned. Old readers can ignore this field.
template<class Batch>
void WriteOrigin(nlohmann::json& record, const Batch& batch) {
    const auto& o = batch.origin;
    if (o.reader != ReaderKind::Unknown)
        record["origin"] = {{"version",1}, {"reader",static_cast<int>(o.reader)},
                            {"first_draw",o.first_draw}, {"stages",o.stages}};
}

template<class Batch>
void ReadOrigin(const nlohmann::json& record, Batch& batch, size_t expected) {
    const auto it = record.find("origin");
    if (it == record.end() || !it->is_object() || it->find("version")==it->end() ||
        it->at("version") != 1) return;
    // Discard inconsistent optional metadata without discarding an older pin or loss.
    for (const auto* key : {"reader","first_draw","stages"})
        if (!it->contains(key) || !it->at(key).is_number_unsigned()) return;
    const auto kind = it->at("reader").get<uint64_t>();
    const auto count = it->at("stages").get<uint64_t>();
    if (!kind || kind > static_cast<unsigned>(ReaderKind::Sparse) || batch.rows.empty() ||
        it->at("first_draw") != expected || count > UINT32_MAX ||
        std::min<uint64_t>(count,32) != batch.transforms.size()) return;
    batch.origin = {static_cast<ReaderKind>(kind),expected,static_cast<uint32_t>(count)};
}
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
    if (e.pin < 0) e.pin = StudioBoundaryPin(graph, *node, e.input);
    if (e.input && e.pin >= 0 && e.source < 0 && e.note != "Unwired") for (const auto& edge : graph.edges) {
        if (edge[2] == e.node && edge[3] == e.pin) {
            if (e.source >= 0) { e.source = e.output = -1; break; }
            e.source = edge[0];
            e.output = edge[1];
        }
    }
}
} // namespace

namespace {
fs::path ValidationFile(const std::string& run,int epoch) {
    return File(run,epoch).parent_path()/("validation-"+std::to_string(epoch)+".cbor");
}

// Take only one target, decision and confidence per slot. Class scores stay on the device.
void Decisions(ValidationBatch::Input& input,const Tensor& targets,const Tensor& outputs,size_t n) {
    const auto& shape=outputs.Shape();
    if (shape.empty() || shape.size()>2 || shape.front()<n || targets.Shape().empty() ||
        targets.Shape().front()!=shape.front() || targets.Shape().size()>2) return;
    const auto width=outputs.NumElements()/shape.front();
    if (!width || width>4096) return;
    const auto& kind=input.reduction.kind;
    const bool classes=kind=="Cross-entropy" || kind=="NLL";
    const bool binary=kind=="BCE" || kind=="BCE with logits";
    if ((!classes && width!=1) || (classes && width<2)) return;
    const af::seq rows(0,static_cast<double>(n-1));
    const af::array output=outputs.GetSemanticArray();
    const af::array labels=targets.GetSemanticArray();
    af::array scores=output(rows,af::span), truth=labels(rows,af::span);
    af::array prediction, probability;
    if (truth.elements()!=static_cast<dim_t>(n)) {
        if (!classes || shape!=targets.Shape()) return;
        truth=FirstArgmaxRows(truth).as(f32);
    }
    truth=truth.as(f32);
    if (classes) {
        const auto peak=af::max(scores,1);
        prediction=FirstArgmaxRows(scores).as(f32);
        // Ignore labels can be negative. Never use them directly as device indices.
        const auto safe=af::min(af::max(truth,0.f),static_cast<float>(width-1)).as(u32);
        const auto offsets=af::range(safe.dims(),0,u32)+safe*static_cast<unsigned>(n);
        af::array selected=af::lookup(af::flat(scores),offsets,0);
        if (kind=="NLL") probability=af::exp(selected);
        else probability=af::exp(selected-peak)/af::sum(af::exp(scores-af::tile(peak,1,static_cast<unsigned>(width))),1);
    } else if (binary) {
        af::array prob=kind=="BCE" ? scores : af::sigmoid(scores);
        prediction=(scores>=(kind=="BCE"?0.5f:0.f)).as(f32);
        truth=(truth>=0.5f).as(f32);
        probability=af::select(truth>0.f,prob,1.f-prob);
    } else prediction=scores;
    af::array packed=af::join(0,af::flat(truth),af::flat(prediction));
    if (classes || binary) packed=af::join(0,packed,af::flat(probability));
    if (packed.elements()!=static_cast<dim_t>(n*((classes||binary)?3:2))) return;
    std::vector<float> values(static_cast<size_t>(packed.elements()));
    ReadDebugValues(packed,values.data(),"StudioSampleTrace","validation targets and decisions");
    input.targets.assign(values.begin(),values.begin()+n);
    input.predictions.assign(values.begin()+n,values.begin()+2*n);
    input.probabilities.assign(values.begin()+2*n,values.end());
}
} // namespace

size_t Validation::Retained() const noexcept {
    size_t count=0;
    for (const auto& batch:prefix) count+=batch.rows.size();
    return count;
}

void Validation::Append(const RunObjective& objective,const TrainingStepInput& step,
                        const std::vector<Tensor>& predictions,const Pass& observed) noexcept try {
    if (processed>=kValidationRows || processed!=Retained() || observed.rows.empty() ||
        predictions.size()!=objective.Count()) return;
    const size_t n=std::min(kValidationRows-processed,observed.rows.size());
    ValidationBatch batch;
    batch.batch=static_cast<int>(batches+1);
    batch.rows.assign(observed.rows.begin(),observed.rows.begin()+n);
    if (const auto& receipt=step.batch->trace; receipt && receipt->rows==observed.rows) {
        batch.transforms=receipt->steps;
        if (receipt->origin.first_draw==processed) batch.origin=receipt->origin;
        for (auto& stage:batch.transforms) stage.decisions.resize(n);
    }
    for (size_t i=0;i<objective.Count();++i) {
        const auto& desc=objective.At(i);
        auto& input=batch.inputs.emplace_back();
        const auto found=std::find_if(observed.losses.begin(),observed.losses.end(),[&](const auto& loss){
            return loss.node==desc.node_id && loss.pin==desc.prediction_pin_id;
        });
        if (found==observed.losses.end()) continue;
        auto& loss=input.reduction;
        loss=*found;
        loss.terms.resize(n);
        loss.mass.resize(n);
        loss.valid.resize(n);
        const auto part=step.ForLoss(i);
        const auto weight=StepLossWeight(objective.LossAt(i),part);
        input.pass_weight=weight.device ? loss.denominator : weight.host;
        if (part.targets) try {
            Decisions(input,*part.targets,predictions[i],n);
        } catch (...) { input.targets.clear(); input.predictions.clear(); input.probabilities.clear(); }
    }
    prefix.push_back(std::move(batch));
} catch (...) {}

std::optional<double> EpochShare(const ValidationHead& head,const ValidationBatch::Input& input,size_t slot) {
    const auto& loss=input.reduction;
    if (head.node!=loss.node || head.pin!=loss.pin || !(head.divisor>0)) return {};
    const auto term=Contribution(loss,slot,head.weight);
    if (!term) return {};
    const double share=*term*input.pass_weight/head.divisor;
    return std::isfinite(share)?std::optional<double>(share):std::nullopt;
}

void Validation::Finish(const RunObjective& objective,ObjectivePass& pass) noexcept try {
    if (prefix.empty() || objective.Count()!=pass.Count()) return;
    for (size_t i=0;i<pass.Count();++i) {
        const auto& desc=objective.At(i);
        auto& part=pass.Part(i);
        const auto divisor=objective.LossAt(i).GetReduction()==Reduction::Mean ? part.totals.weight_sum : 1.;
        heads.push_back({desc.node_id,desc.prediction_pin_id,desc.label,desc.weight,pass.Loss(i),
                         part.Regression()?part.Mae():part.Accuracy(),divisor,part.Regression()});
    }
    total=pass.Total();
    const auto file=ValidationFile(run,epoch);
    nlohmann::json record=*this;
    record["version"]=1;
    for (size_t i=0;i<prefix.size();++i) WriteOrigin(record["prefix"][i],prefix[i]);
    const auto bytes=nlohmann::json::to_cbor(record);
    if (bytes.size()>kFileLimit) throw std::runtime_error("Validation detail exceeded byte limit");
    fs::create_directories(file.parent_path());
    auto tmp=file;
    tmp+=".tmp";
    std::ofstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.open(tmp,std::ios::binary | std::ios::trunc);
    stream.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
    stream.close();
    fs::rename(tmp,file);
    spdlog::info("Validation history saved for {} epoch {} ({} of {} rows, {} heads)",
                 run,epoch,Retained(),processed,heads.size());
} catch (const std::exception& ex) {
    spdlog::warn("Validation history could not be saved: {}",ex.what());
}

std::optional<Validation> LoadValidation(const std::string& run,int epoch) {
    const auto file=ValidationFile(run,epoch);
    std::error_code ec;
    if (!fs::is_regular_file(file,ec)) return {};
    if (fs::file_size(file,ec)>kFileLimit) throw std::runtime_error("Oversized validation history");
    std::ifstream stream(file,std::ios::binary);
    const auto record=nlohmann::json::from_cbor(stream);
    if (record.at("version")!=1) return {};
    auto v=record.get<Validation>();
    const auto n=v.Retained();
    if (v.run!=run || v.epoch!=epoch || !n || n>kValidationRows || n>v.processed || v.prefix.size()>v.batches ||
        v.heads.empty() || v.heads.size()>16 || !std::isfinite(v.total)) return {};
    int number=0;
    size_t first_draw=0;
    for (auto& b:v.prefix) {
        const size_t m=b.rows.size();
        if (b.batch!=++number || !m || b.inputs.size()!=v.heads.size() || b.transforms.size()>32) return {};
        ReadOrigin(record.at("prefix").at(static_cast<size_t>(number-1)),b,first_draw);
        first_draw+=m;
        for (const auto& step:b.transforms)
            if (step.decisions.size()!=m || step.name.size()>96 || step.before.size()>96 || step.after.size()>96 ||
                std::any_of(step.decisions.begin(),step.decisions.end(),[](const auto& s){return s.size()>512;})) return {};
        for (size_t i=0;i<b.inputs.size();++i) {
            const auto& input=b.inputs[i];
            const auto& loss=input.reduction;
            const auto& h=v.heads[i];
            if (h.name.size()>512 || !std::isfinite(h.weight) || !std::isfinite(h.divisor) ||
                !std::isfinite(h.loss) || !std::isfinite(input.pass_weight)) return {};
            if (loss.terms.empty() && input.targets.empty() && input.predictions.empty()) continue;
            if (loss.node!=h.node || loss.pin!=h.pin || loss.terms.size()!=m || loss.valid.size()!=m ||
                loss.mass.size()!=m || loss.kind.size()>64 || input.targets.size()!=input.predictions.size() ||
                (!input.targets.empty() && input.targets.size()!=m) ||
                (!input.probabilities.empty() && input.probabilities.size()!=m)) return {};
        }
    }
    return v;
}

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
    WriteOrigin(record,pass);
    auto bytes = nlohmann::json::to_cbor(record);
    if (bytes.size() > kFileLimit && (!pass.transforms.empty() || !pass.losses.empty())) {
        record.erase("detail_version");
        record.erase("origin");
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
            if (loss.kind.size()>64 || loss.class_weights.size()!=std::min<size_t>(loss.class_weight_count,128) ||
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
    ReadOrigin(record,pass,0);
    return pass;
}

std::optional<double> Contribution(const RowLoss& loss, size_t slot, float weight) {
    if (slot >= loss.terms.size() || !(loss.denominator > 0) ||
        !std::isfinite(loss.denominator) || !std::isfinite(loss.reduced) ||
        !std::isfinite(loss.terms[slot]) || !std::isfinite(weight)) return {};
    return double(loss.terms[slot]) * weight / loss.denominator;
}

// Older captures have no producer invocation. Only use a unique directed arrival.
static bool UniqueArrival(const Pass& pass, const Event& out) {
    return out.node >= 0 && out.pin >= 0 && !out.input &&
        std::count_if(pass.events.begin(), pass.events.end(), [&](const Event& x) {
            return !x.input && x.node == out.node && x.pin == out.pin;
        }) == 1;
}

std::optional<BranchCheck> CheckBranch(const Pass& pass, size_t event, size_t index,
                                        const std::vector<size_t>& inputs) {
    if (pass.truncated || event>=pass.events.size() || inputs.size()<2) return {};
    const auto& out=pass.events[event];
    if (out.input || index>=out.values.size() || !std::isfinite(out.values[index])) return {};
    if (!UniqueArrival(pass, out)) return {};
    size_t terms = 0;
    for (size_t i = 0; i < pass.events.size(); ++i) {
        const auto& term = pass.events[i];
        if (!term.input || term.source != out.node || term.output != out.pin || term.Structural()) continue;
        if (std::count(inputs.begin(), inputs.end(), i) != 1) return {};
        ++terms;
    }
    if (terms != inputs.size()) return {};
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

void LossCapture::OnRowReduction(const Loss* owner, const char* kind, const af::array& terms,
        const af::array& mass, const af::array& valid, const af::array* denominator,
        const af::array& reduced) noexcept {
    kind_=kind;
    OnCrossEntropy(owner,terms,mass,valid,denominator,reduced,0.f);
    kind_="Cross-entropy";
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
    ReadDebugValues(packed,data.data(),"StudioSampleTrace","per-row loss terms and reduction");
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
    loss.kind=kind_;
    if (const auto* smooth=dynamic_cast<const SmoothL1Loss*>(owner)) loss.parameter=smooth->GetDelta();
    if (const auto* huber=dynamic_cast<const HuberLoss*>(owner)) loss.parameter=huber->GetDelta();
    if (const auto* bce=dynamic_cast<const BCEWithLogitsLoss*>(owner)) loss.parameter=bce->GetPosWeight();
    AddLoss(owner,std::move(loss));
} catch (...) {
    // An optional read must never change a training step.
}

void LossCapture::AddLoss(const Loss* owner, RowLoss&& loss) noexcept try {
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
                   const RunObjective& objective, const StudioRecording& graph, Pass pass,
                   update_history::Step* update)
    : model_(model), modules_(modules), objective_(objective), graph_(graph), pass_(std::move(pass)) {
    for (size_t i = 0; i < objective.Count(); ++i) pass_.weights.push_back(objective.At(i).weight);
    branches_ = update_history::BranchCollector::Start(model, objective, update);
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
    if (branches_) branches_->Finish(pass_);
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
    if (branches_) branches_->Observe(loss.node_id, loss.prediction_pin_id, -1, -1, &value);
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
    if (input && branches_) branches_->Observe(node, pin, source, output, value);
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

static std::optional<size_t> DirectIndex(const Pass& pass, size_t from, size_t to, size_t index) {
    const auto& a = pass.events.at(from);
    const auto& b = pass.events.at(to);
    if (index >= a.count || !b.count) return {};
    auto feeds = [&](const Event& x, const Event& y) {
        return x.input && !y.input && x.source >= 0 && x.source == y.node && x.output == y.pin &&
               !pass.truncated && UniqueArrival(pass, y);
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
    if (!stride || !width || part.slot < 0 || size_t(part.slot) >= pass.events.size()) return {};
    for (int slot = 0; slot <= part.slot; ++slot) {
        const Event* piece = nullptr;
        for (const auto& x : pass.events) {
            if (x.node != a.node || x.module != a.module || x.call != a.call ||
                x.input != part.input || x.slot != slot) continue;
            if (piece || x.axis != a.axis || x.shape.size() != whole.shape.size()) return {};
            for (size_t d = 0; d < whole.shape.size(); ++d)
                if (int(d) != a.axis && x.shape[d] != whole.shape[d]) return {};
            piece = &x;
        }
        if (!piece || piece->shape[a.axis] > (width - offset)/stride) return {};
        if (slot < part.slot) offset += piece->shape[a.axis] * stride;
    }
    if (!size || size > width - offset) return {};
    if (join) return index/size*width + offset + index%size;
    const size_t col = index%width;
    if (col < offset || col-offset >= size) return {};
    return index/width*size + col-offset;
}

std::optional<size_t> MapIndex(const Pass& pass, size_t from, size_t to, size_t index) {
    if (from >= pass.events.size() || to >= pass.events.size()) return {};
    if (const auto hit = DirectIndex(pass, from, to, index)) return hit;
    const auto& a = pass.events[from];
    const auto& b = pass.events[to];
    if (pass.truncated || a.input != b.input || a.node == b.node) return {};
    // Cross exactly one wire plus one slice. Reject ambiguous paths.
    std::optional<size_t> result;
    for (size_t i = 0; i < pass.events.size(); ++i) {
        const auto& mid = pass.events[i];
        if (mid.input == a.input || (mid.node != a.node && mid.node != b.node) ||
            (mid.op != "Split" && mid.op != "Concatenate")) continue;
        auto mapped = DirectIndex(pass, from, i, index);
        if (!mapped) continue;
        auto target = DirectIndex(pass, i, to, *mapped);
        if (!target) continue;
        if (result) return {};
        result = target;
    }
    return result;
}
} // namespace cyxwiz::backward_history
