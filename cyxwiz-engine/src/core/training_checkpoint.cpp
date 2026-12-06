#include "training_checkpoint.h"

#include "checkpoint_payload_io.h"
#include "executable_model.h"
#include "sha256_digest.h"

#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/optimizer.h>
#include <nlohmann/json.hpp>

#ifdef CYXWIZ_HAS_ARRAYFIRE
#include <arrayfire.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace cyxwiz {
namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr const char* kModelPath = "model/parameters.bin";
constexpr const char* kOptimizerPath = "optimizer/state.bin";
constexpr const char* kSchedulerPath = "scheduler.json";
constexpr const char* kRuntimePath = "runtime.json";
constexpr const char* kPreparationPath = "preparation.json";
constexpr const char* kGraphPath = "graph.cyxgraph";
constexpr const char* kDatasetsPath = "datasets.json";
constexpr const char* kDecisionPath = "decision.json";
// The tokenizer's files (checkpoint_tokenizer.h), each its own payload.
constexpr const char* kTokenizerPaths[] = {"tokenizer/config.json", "tokenizer/vocab.txt", "tokenizer/sequence.json"};
// How the run's random draws follow from its seeds (training_executor.cpp).
constexpr const char* kRandomScheme = "splitmix64(seed,epoch[,batch]) -> philox4x32_10";

std::string UtcNow() {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &now);
#else
    gmtime_r(&now, &utc);
#endif
    std::ostringstream out;
    out << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    return out.str();
}

// The ArrayFire build the weights were computed with: a resume is bitwise
// only on the same one.
std::string BackendVersion() {
#ifdef CYXWIZ_HAS_ARRAYFIRE
    int major = 0, minor = 0, patch = 0;
    if (af_get_version(&major, &minor, &patch) == AF_SUCCESS)
        return "arrayfire " + std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
#endif
    return "none";
}

// A text payload written in place (the directory is new and the manifest is
// published last), described with its size and SHA-256.
bool WriteTextPayload(const fs::path& root, const std::string& relative, CheckpointPayloadKind kind,
                      const std::string& text, CheckpointPayloadDescriptor& descriptor, std::string& error) {
    const fs::path path = root / relative;
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out || !(out << text)) {
            error = "cannot write " + path.string();
            return false;
        }
    }
    descriptor.kind = kind;
    descriptor.relative_path = relative;
    descriptor.byte_size = static_cast<std::uint64_t>(fs::file_size(path, ec));
    descriptor.required = true;
    return Sha256File(path, descriptor.sha256, error);
}

bool ReadTextPayload(const fs::path& root, const CheckpointPayloadDescriptor& descriptor, std::string& text,
                     std::string& error) {
    if (!VerifyCheckpointPayloadFile(root, descriptor, error)) return false;
    std::ifstream in(root / descriptor.relative_path, std::ios::binary);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    text = buffer.str();
    return true;
}

const CheckpointPayloadDescriptor* FindPayload(const CheckpointManifestV2& manifest, CheckpointPayloadKind kind) {
    for (const auto& payload : manifest.payloads) {
        if (payload.kind == kind) return &payload;
    }
    return nullptr;
}

// ---- runtime.json (schema 2) ----

json PlanToJson(const TrainingRunPlan& p) {
    return {{"epochs", p.epochs},
            {"batch_size", p.batch_size},
            {"grad_accum_steps", p.grad_accum_steps},
            {"validation_freq", p.validation_freq},
            {"patience", p.patience},
            {"execution_device", p.execution_device},
            {"strict", p.strict}};
}

TrainingRunPlan PlanFromJson(const json& j) {
    TrainingRunPlan p;
    p.epochs = j.at("epochs").get<int>();
    p.batch_size = j.at("batch_size").get<int>();
    p.grad_accum_steps = j.at("grad_accum_steps").get<int>();
    p.validation_freq = j.at("validation_freq").get<int>();
    p.patience = j.at("patience").get<int>();
    p.execution_device = j.at("execution_device").get<std::string>();
    p.strict = j.at("strict").get<bool>();
    return p;
}

json RuntimeToJson(const TrainingResumeRuntime& r) {
    json j{{"runtime_schema_version", kTrainingRuntimeSchemaVersion},
           {"plan", PlanToJson(r.plan)},
           {"position",
            {{"completed_epoch", r.completed_epoch},
             {"next_batch", r.in_epoch ? r.in_epoch->next_batch : 0},
             {"optimizer_step", r.optimizer_step_count},
             {"scheduler_step", r.scheduler_step_count}}},
           {"rng",
            {{"scheme", kRandomScheme},
             {"model_seed", r.model_seed},
             {"dataloader_seed", r.dataloader_seed},
             {"model_seed_drawn", r.model_seed_drawn},
             {"dataloader_seed_drawn", r.dataloader_seed_drawn}}},
           {"data_order_exact", r.data_order_exact},
           {"initialized_from", r.initialized_from},
           {"early_stopping",
            {{"best_val_loss", r.best_val_loss_set ? json(r.best_val_loss) : json(nullptr)},
             {"epochs_without_improvement", r.epochs_without_improvement}}},
           {"histories",
            {{"loss", r.loss_history},
             {"accuracy", r.accuracy_history},
             {"mae", r.mae_history},
             {"rmse", r.rmse_history},
             {"val_loss", r.val_loss_history},
             {"val_accuracy", r.val_accuracy_history},
             {"val_mae", r.val_mae_history},
             {"val_rmse", r.val_rmse_history},
             {"learning_rate", r.learning_rate_history}}}};
    if (r.in_epoch) {
        const auto& e = *r.in_epoch;
        j["in_epoch"] = {{"epoch_loss", e.epoch_loss},
                         {"loss_weight_sum", e.loss_weight_sum},
                         {"sample_count", e.sample_count},
                         {"correct_tokens", e.metrics.correct_tokens},
                         {"total_tokens", e.metrics.total_tokens},
                         {"token_accuracy", e.metrics.token_accuracy},
                         {"predicted_entities", e.metrics.predicted_entities},
                         {"gold_entities", e.metrics.gold_entities},
                         {"matched_entities", e.metrics.matched_entities},
                         {"entity_precision", e.metrics.entity_precision},
                         {"entity_recall", e.metrics.entity_recall},
                         {"entity_f1", e.metrics.entity_f1}};
    } else {
        j["in_epoch"] = nullptr;
    }
    return j;
}

TrainingResumeRuntime RuntimeFromJson(const json& j) {
    TrainingResumeRuntime r;
    r.runtime_schema_version = j.at("runtime_schema_version").get<int>();
    r.plan = PlanFromJson(j.at("plan"));
    const auto& position = j.at("position");
    r.completed_epoch = position.at("completed_epoch").get<int>();
    const int next_batch = position.at("next_batch").get<int>();
    r.optimizer_step_count = position.at("optimizer_step").get<int>();
    r.scheduler_step_count = position.at("scheduler_step").get<int>();
    const auto& rng = j.at("rng");
    r.model_seed = rng.at("model_seed").get<std::int64_t>();
    r.dataloader_seed = rng.at("dataloader_seed").get<std::int64_t>();
    r.model_seed_drawn = rng.at("model_seed_drawn").get<bool>();
    r.dataloader_seed_drawn = rng.at("dataloader_seed_drawn").get<bool>();
    r.data_order_exact = j.at("data_order_exact").get<bool>();
    r.initialized_from = j.at("initialized_from").get<std::string>();
    const auto& early = j.at("early_stopping");
    r.best_val_loss_set = !early.at("best_val_loss").is_null();
    r.best_val_loss = r.best_val_loss_set ? early.at("best_val_loss").get<float>()
                                          : std::numeric_limits<float>::infinity();
    r.epochs_without_improvement = early.at("epochs_without_improvement").get<int>();
    const auto& h = j.at("histories");
    r.loss_history = h.at("loss").get<std::vector<float>>();
    r.accuracy_history = h.at("accuracy").get<std::vector<float>>();
    r.mae_history = h.at("mae").get<std::vector<float>>();
    r.rmse_history = h.at("rmse").get<std::vector<float>>();
    r.val_loss_history = h.at("val_loss").get<std::vector<float>>();
    r.val_accuracy_history = h.at("val_accuracy").get<std::vector<float>>();
    r.val_mae_history = h.at("val_mae").get<std::vector<float>>();
    r.val_rmse_history = h.at("val_rmse").get<std::vector<float>>();
    r.learning_rate_history = h.at("learning_rate").get<std::vector<double>>();
    if (!j.at("in_epoch").is_null()) {
        const auto& e = j.at("in_epoch");
        TrainingEpochProgress p;
        p.epoch = r.completed_epoch + 1;
        p.next_batch = next_batch;
        p.epoch_loss = e.at("epoch_loss").get<float>();
        p.loss_weight_sum = e.at("loss_weight_sum").get<float>();
        p.sample_count = e.at("sample_count").get<std::uint64_t>();
        p.metrics.correct_tokens = e.at("correct_tokens").get<size_t>();
        p.metrics.total_tokens = e.at("total_tokens").get<size_t>();
        p.metrics.token_accuracy = e.at("token_accuracy").get<double>();
        p.metrics.predicted_entities = e.at("predicted_entities").get<size_t>();
        p.metrics.gold_entities = e.at("gold_entities").get<size_t>();
        p.metrics.matched_entities = e.at("matched_entities").get<size_t>();
        p.metrics.entity_precision = e.at("entity_precision").get<double>();
        p.metrics.entity_recall = e.at("entity_recall").get<double>();
        p.metrics.entity_f1 = e.at("entity_f1").get<double>();
        r.in_epoch = p;
    }
    return r;
}

// ---- scheduler.json ----

json SchedulerStateToJson(const SchedulerState& s) {
    return {{"schema_version", s.schema_version}, {"scheduler_type", s.scheduler_type},
            {"base_learning_rate", s.base_learning_rate}, {"current_learning_rate", s.current_learning_rate},
            {"last_step", s.last_step}, {"hyperparameters", s.hyperparameters},
            {"string_hyperparameters", s.string_hyperparameters}, {"values", s.values}};
}

SchedulerState SchedulerStateFromJson(const json& j) {
    SchedulerState s;
    s.schema_version = j.at("schema_version").get<int>();
    s.scheduler_type = j.at("scheduler_type").get<std::string>();
    s.base_learning_rate = j.at("base_learning_rate").get<double>();
    s.current_learning_rate = j.at("current_learning_rate").get<double>();
    s.last_step = j.at("last_step").get<int>();
    s.hyperparameters = j.at("hyperparameters").get<std::map<std::string, double>>();
    s.string_hyperparameters = j.at("string_hyperparameters").get<std::map<std::string, std::string>>();
    s.values = j.at("values").get<std::map<std::string, double>>();
    return s;
}

// ---- preparation.json ----

const char* LabelModeName(LabelMode mode) {
    switch (mode) {
        case LabelMode::None: return "none";
        case LabelMode::ClassIndex: return "class_index";
        case LabelMode::Binary: return "binary";
        case LabelMode::SequenceTags: return "sequence_tags";
        case LabelMode::CausalLM: return "causal_lm";
    }
    return "none";
}

LabelMode LabelModeFrom(const std::string& name) {
    if (name == "none") return LabelMode::None;
    if (name == "class_index") return LabelMode::ClassIndex;
    if (name == "binary") return LabelMode::Binary;
    if (name == "sequence_tags") return LabelMode::SequenceTags;
    if (name == "causal_lm") return LabelMode::CausalLM;
    throw std::runtime_error("unknown label mode '" + name + "'");
}

const char* TargetFormName(TargetForm form) {
    switch (form) {
        case TargetForm::ClassIndex: return "class_index";
        case TargetForm::OneHot: return "one_hot";
        case TargetForm::Float: return "float";
    }
    return "class_index";
}

TargetForm TargetFormFrom(const std::string& name) {
    if (name == "class_index") return TargetForm::ClassIndex;
    if (name == "one_hot") return TargetForm::OneHot;
    if (name == "float") return TargetForm::Float;
    throw std::runtime_error("unknown target form '" + name + "'");
}

json LabelPolicyToJson(const LabelPolicy& p) {
    json numbers = json::array();
    for (const auto& [value, cls] : p.number_classes) numbers.push_back({value, cls});
    // Sorted, so the file is the same for the same policy.
    std::map<std::string, int32_t> sorted_texts(p.text_classes.begin(), p.text_classes.end());
    json texts = json::array();
    for (const auto& [text, cls] : sorted_texts) texts.push_back({text, cls});
    return {{"mode", LabelModeName(p.mode)},
            {"column", p.column},
            {"num_classes", p.num_classes},
            {"ignore_index", p.ignore_index},
            {"classes", p.classes},
            {"number_classes", std::move(numbers)},
            {"text_classes", std::move(texts)},
            {"train_counts", p.train_counts},
            {"train_missing", p.train_missing},
            {"class_weights", p.class_weights}};
}

std::shared_ptr<LabelPolicy> LabelPolicyFromJson(const json& j) {
    auto p = std::make_shared<LabelPolicy>();
    p->mode = LabelModeFrom(j.at("mode").get<std::string>());
    p->column = j.at("column").get<std::string>();
    p->num_classes = j.at("num_classes").get<size_t>();
    p->ignore_index = j.at("ignore_index").get<int>();
    p->classes = j.at("classes").get<std::vector<std::string>>();
    for (const auto& pair : j.at("number_classes")) p->number_classes[pair.at(0).get<double>()] = pair.at(1).get<int32_t>();
    for (const auto& pair : j.at("text_classes"))
        p->text_classes[pair.at(0).get<std::string>()] = pair.at(1).get<int32_t>();
    p->train_counts = j.at("train_counts").get<std::vector<uint64_t>>();
    p->train_missing = j.at("train_missing").get<uint64_t>();
    p->class_weights = j.at("class_weights").get<std::vector<float>>();
    return p;
}

json RoleTransformToJson(const RoleTransform& t) {
    json j{{"form", TargetFormName(t.form)},
           {"classes", t.classes},
           {"target_width", t.target_width},
           {"class_values", t.class_values},
           {"target_offsets", t.target_offsets},
           {"target_scales", t.target_scales},
           {"excluded_columns", t.excluded_columns},
           {"token_pad_id", t.token_padding ? json(t.token_padding->pad_id) : json(nullptr)}};
    if (t.normalize) {
        j["normalize"] = {{"mean", t.norm_mean},
                          {"std", t.norm_std},
                          {"channel_mean", t.channel_mean},
                          {"channel_std", t.channel_std}};
    } else {
        j["normalize"] = nullptr;
    }
    return j;
}

RoleTransform RoleTransformFromJson(const json& j, std::shared_ptr<const LabelPolicy> labels) {
    RoleTransform t;
    t.labels = std::move(labels);
    t.form = TargetFormFrom(j.at("form").get<std::string>());
    t.classes = j.at("classes").get<size_t>();
    t.target_width = j.at("target_width").get<size_t>();
    t.class_values = j.at("class_values").get<std::vector<float>>();
    t.target_offsets = j.at("target_offsets").get<std::vector<double>>();
    t.target_scales = j.at("target_scales").get<std::vector<double>>();
    t.excluded_columns = j.at("excluded_columns").get<std::vector<std::string>>();
    if (!j.at("token_pad_id").is_null()) t.token_padding = TokenPadding{j.at("token_pad_id").get<int64_t>()};
    if (!j.at("normalize").is_null()) {
        const auto& n = j.at("normalize");
        t.normalize = true;
        t.norm_mean = n.at("mean").get<float>();
        t.norm_std = n.at("std").get<float>();
        t.channel_mean = n.at("channel_mean").get<std::vector<float>>();
        t.channel_std = n.at("channel_std").get<std::vector<float>>();
    }
    return t;
}

json DataSplitToJson(const CheckpointDataSplit& s) {
    if (!s.known) return nullptr;
    return {{"train", s.train},           {"val", s.val},         {"test", s.test},
            {"stratified", s.stratified}, {"seed", s.seed},       {"shuffle", s.shuffle},
            {"excluded_files", s.excluded_files}};
}

CheckpointDataSplit DataSplitFromJson(const json& j) {
    CheckpointDataSplit s;
    if (j.is_null()) return s;
    s.known = true;
    s.train = j.at("train").get<float>();
    s.val = j.at("val").get<float>();
    s.test = j.at("test").get<float>();
    s.stratified = j.at("stratified").get<bool>();
    s.seed = j.at("seed").get<int>();
    s.shuffle = j.at("shuffle").get<bool>();
    s.excluded_files = j.at("excluded_files").get<std::vector<std::string>>();
    return s;
}

bool ParseJson(const std::string& text, const char* what, json& out, std::string& error) {
    out = json::parse(text, nullptr, false);
    if (out.is_discarded()) {
        error = std::string("the checkpoint's ") + what + " is not valid JSON";
        return false;
    }
    return true;
}

}  // namespace

const char* CheckpointKindName(CheckpointKind kind) { return kind == CheckpointKind::Best ? "best" : "resume"; }

std::string SchedulerResumeStateJson(const TrainingSchedulerResumeState& state) {
    return json{{"state", SchedulerStateToJson(state.scheduler_state)},
                {"completed_epochs", state.completed_epochs},
                {"completed_optimizer_steps", state.completed_optimizer_steps}}
        .dump(2);
}

std::optional<TrainingSchedulerResumeState> SchedulerResumeStateFromJson(const std::string& text, std::string& error) {
    json j;
    if (!ParseJson(text, "scheduler state", j, error)) return std::nullopt;
    try {
        TrainingSchedulerResumeState state;
        state.scheduler_state = SchedulerStateFromJson(j.at("state"));
        state.completed_epochs = j.at("completed_epochs").get<int>();
        state.completed_optimizer_steps = j.at("completed_optimizer_steps").get<int>();
        return state;
    } catch (const std::exception& e) {
        error = std::string("the checkpoint's scheduler state is incomplete: ") + e.what();
        return std::nullopt;
    }
}

std::string PreparationManifestJson(const PreparationManifest& preparation) {
    json j{{"label_policy", preparation.label_policy ? LabelPolicyToJson(*preparation.label_policy) : json(nullptr)},
           {"role_transform",
            preparation.role_transform ? RoleTransformToJson(*preparation.role_transform) : json(nullptr)},
           {"data_split", DataSplitToJson(preparation.data_split)}};
    return j.dump(2);
}

std::optional<PreparationManifest> PreparationManifestFromJson(const std::string& text, std::string& error) {
    json j;
    if (!ParseJson(text, "preparation manifest", j, error)) return std::nullopt;
    try {
        PreparationManifest preparation;
        if (!j.at("label_policy").is_null()) preparation.label_policy = LabelPolicyFromJson(j.at("label_policy"));
        if (!j.at("role_transform").is_null())
            preparation.role_transform = RoleTransformFromJson(j.at("role_transform"), preparation.label_policy);
        preparation.data_split = DataSplitFromJson(j.at("data_split"));
        return preparation;
    } catch (const std::exception& e) {
        error = std::string("the checkpoint's preparation manifest is incomplete: ") + e.what();
        return std::nullopt;
    }
}

std::uint64_t TrainingEpochSeed(std::uint64_t run_seed, int epoch) {
    std::uint64_t z = run_seed + 0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(epoch + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

std::uint64_t TrainingStepSeed(std::uint64_t run_seed, int epoch, int batch) {
    return TrainingEpochSeed(TrainingEpochSeed(run_seed, epoch), batch);
}

bool SaveTrainingCheckpoint(const fs::path& directory, CheckpointKind kind, IExecutableModel& model,
                            const Optimizer& optimizer, const TrainingCheckpointState& state, std::string& error) {
    std::error_code ec;
    if (fs::exists(directory, ec)) {
        error = "the checkpoint already exists: " + directory.string();
        return false;
    }
    fs::create_directories(directory, ec);
    if (ec) {
        error = "cannot create " + directory.string() + ": " + ec.message();
        return false;
    }
    const RunIdentity& identity = state.identity;
    const TrainingResumeRuntime& runtime = state.runtime;

    CheckpointManifestV2 manifest;
    manifest.kind = CheckpointKindName(kind);
    manifest.checkpoint_id = identity.run_id + "-" + directory.filename().string();
    manifest.run_id = identity.run_id;
    manifest.created_at = UtcNow();
    manifest.engine_version = GetVersionString();
    manifest.backend_version = BackendVersion();
    const auto recorded = [](const std::string& value) { return value.empty() ? std::string("unrecorded") : value; };
    manifest.graph_fingerprint = recorded(identity.graph_fingerprint);
    manifest.dataset_fingerprint = recorded(identity.dataset_fingerprint);
    manifest.partition_fingerprint = recorded(identity.partition_fingerprint);
    manifest.model_type = identity.model_type;
    manifest.optimizer_type = recorded(identity.optimizer_type);
    manifest.scheduler_type = state.scheduler ? state.scheduler->scheduler_state.scheduler_type : std::string{};
    manifest.loss_type = recorded(identity.loss_type);
    manifest.precision = "float32";
    manifest.completed_epoch = runtime.completed_epoch;
    manifest.next_batch = runtime.in_epoch ? runtime.in_epoch->next_batch : 0;
    manifest.optimizer_step = runtime.optimizer_step_count;
    // Randomness by derivation: the draws follow from the recorded seeds (the
    // scheme is in runtime.json), and the data order from the loader's seed
    // when every batcher replays its epoch.
    manifest.rng_state_present = runtime.model_seed >= 0;
    manifest.sampler_state_present = runtime.data_order_exact && runtime.dataloader_seed >= 0;
    manifest.early_stopping_enabled = runtime.plan.patience > 0;
    manifest.early_stopping_state_present = true;  // runtime.json "early_stopping"

    CheckpointPayloadDescriptor payload;
    const auto add_text = [&](const char* relative, CheckpointPayloadKind payload_kind, const std::string& text) {
        if (!WriteTextPayload(directory, relative, payload_kind, text, payload, error)) return false;
        manifest.payloads.push_back(payload);
        return true;
    };
    if (!SaveModelPayloadV2(directory, kModelPath, model, payload, error)) return false;
    manifest.payloads.push_back(payload);
    if (!SaveOptimizerPayloadV2(directory, kOptimizerPath, optimizer, payload, error)) return false;
    manifest.payloads.push_back(payload);
    if (state.scheduler &&
        !add_text(kSchedulerPath, CheckpointPayloadKind::SchedulerState, SchedulerResumeStateJson(*state.scheduler))) {
        return false;
    }
    if (!add_text(kRuntimePath, CheckpointPayloadKind::RuntimeState, RuntimeToJson(runtime).dump(2))) return false;
    if (!add_text(kPreparationPath, CheckpointPayloadKind::PreparationManifest,
                  PreparationManifestJson(state.preparation))) {
        return false;
    }
    if (!state.tokenizer.empty()) {
        if (!WriteCheckpointTokenizer(directory, state.tokenizer, error)) return false;
        for (const char* relative : kTokenizerPaths) {
            const fs::path path = directory / relative;
            // An empty file (a tokenizer without settings) is not a payload.
            if (!fs::exists(path, ec) || fs::file_size(path, ec) == 0) continue;
            payload = {};
            payload.kind = CheckpointPayloadKind::Tokenizer;
            payload.relative_path = relative;
            payload.byte_size = static_cast<std::uint64_t>(fs::file_size(path, ec));
            if (!Sha256File(path, payload.sha256, error)) return false;
            manifest.payloads.push_back(payload);
        }
    }
    if (!identity.graph_json.empty() &&
        !add_text(kGraphPath, CheckpointPayloadKind::GraphSnapshot, identity.graph_json)) {
        return false;
    }
    if (!identity.dataset_manifest_json.empty() &&
        !add_text(kDatasetsPath, CheckpointPayloadKind::DatasetManifest, identity.dataset_manifest_json)) {
        return false;
    }
    return SaveCheckpointManifestV2Atomic(directory, manifest, error);
}

std::optional<CheckpointView> OpenCheckpoint(const fs::path& path, std::string& error) {
    error.clear();
    std::error_code ec;
    if (path.empty() || !fs::is_directory(path, ec)) {
        error = "checkpoint folder not found: " + path.string();
        return std::nullopt;
    }
    auto manifest = LoadCheckpointManifestV2(path, error);
    if (!manifest) return std::nullopt;
    for (const auto& descriptor : manifest->payloads) {
        if (!VerifyCheckpointPayloadFile(path, descriptor, error)) return std::nullopt;
    }
    CheckpointView view;
    view.path_ = path;
    view.summary_.kind = manifest->kind == "best" ? CheckpointKind::Best : CheckpointKind::Resume;
    view.summary_.run_id = manifest->run_id;
    view.summary_.completed_epoch = manifest->completed_epoch;
    view.summary_.next_batch = manifest->next_batch;
    view.summary_.saved_at = manifest->created_at;
    auto& state = view.state_;
    state.identity.run_id = manifest->run_id;
    state.identity.graph_fingerprint = manifest->graph_fingerprint;
    state.identity.dataset_fingerprint = manifest->dataset_fingerprint;
    state.identity.partition_fingerprint = manifest->partition_fingerprint;
    state.identity.model_type = manifest->model_type;
    state.identity.optimizer_type = manifest->optimizer_type;
    state.identity.loss_type = manifest->loss_type;
    state.identity.scheduler_type = manifest->scheduler_type;

    std::string text;
    const auto* runtime_payload = FindPayload(*manifest, CheckpointPayloadKind::RuntimeState);
    if (!runtime_payload) {
        error = "the checkpoint has no runtime state: " + path.string();
        return std::nullopt;
    }
    if (!ReadTextPayload(path, *runtime_payload, text, error)) return std::nullopt;
    json runtime_json;
    if (!ParseJson(text, "runtime state", runtime_json, error)) return std::nullopt;
    view.summary_.runtime_schema_version =
        runtime_json.is_object() && runtime_json.contains("runtime_schema_version")
            ? runtime_json.at("runtime_schema_version").get<int>()
            : 1;
    if (view.summary_.runtime_schema_version == kTrainingRuntimeSchemaVersion) {
        try {
            state.runtime = RuntimeFromJson(runtime_json);
        } catch (const std::exception& e) {
            error = std::string("the checkpoint's runtime state is incomplete: ") + e.what();
            return std::nullopt;
        }
        const auto& history = state.runtime.val_loss_history;
        if (view.summary_.kind == CheckpointKind::Best && state.runtime.best_val_loss_set) {
            view.summary_.val_loss = state.runtime.best_val_loss;
            view.summary_.val_loss_known = true;
        } else if (!history.empty() && std::isfinite(history.back())) {
            view.summary_.val_loss = history.back();
            view.summary_.val_loss_known = true;
        }
        view.summary_.can_resume = view.summary_.kind == CheckpointKind::Resume;
        if (!view.summary_.can_resume)
            view.summary_.resume_refusal = "a best checkpoint holds the run's best weights, not a place to continue from";
    } else {
        view.summary_.resume_refusal =
            "it was written by an older Engine (runtime schema " +
            std::to_string(view.summary_.runtime_schema_version) +
            "), which did not record everything a run needs to continue exactly; it opens for testing and warm "
            "start only";
    }
    if (const auto* scheduler = FindPayload(*manifest, CheckpointPayloadKind::SchedulerState)) {
        if (!ReadTextPayload(path, *scheduler, text, error)) return std::nullopt;
        state.scheduler = SchedulerResumeStateFromJson(text, error);
        if (!state.scheduler) return std::nullopt;
    }
    if (const auto* preparation = FindPayload(*manifest, CheckpointPayloadKind::PreparationManifest)) {
        if (!ReadTextPayload(path, *preparation, text, error)) return std::nullopt;
        auto read = PreparationManifestFromJson(text, error);
        if (!read) return std::nullopt;
        state.preparation = std::move(*read);
    }
    if (FindPayload(*manifest, CheckpointPayloadKind::Tokenizer)) {
        auto tokenizer = ReadCheckpointTokenizer(path, error);
        if (!tokenizer) {
            if (error.empty()) error = "the checkpoint's tokenizer is missing: " + path.string();
            return std::nullopt;
        }
        state.tokenizer = std::move(*tokenizer);
    }
    if (const auto* graph = FindPayload(*manifest, CheckpointPayloadKind::GraphSnapshot)) {
        if (!ReadTextPayload(path, *graph, state.identity.graph_json, error)) return std::nullopt;
    }
    if (const auto* datasets = FindPayload(*manifest, CheckpointPayloadKind::DatasetManifest)) {
        if (!ReadTextPayload(path, *datasets, state.identity.dataset_manifest_json, error)) return std::nullopt;
    }
    view.manifest_ = std::move(*manifest);
    return view;
}

bool CheckpointView::LoadModel(IExecutableModel& model, std::string& error) const {
    const auto* payload = FindPayload(manifest_, CheckpointPayloadKind::ModelParameters);
    if (!payload) {
        error = "the checkpoint has no model parameters: " + path_.string();
        return false;
    }
    return LoadModelPayloadV2(path_, *payload, model, error);
}

bool CheckpointView::LoadTrainingState(IExecutableModel& model, Optimizer& optimizer, TrainingCheckpointState& state,
                                       std::string& error) const {
    if (summary_.runtime_schema_version != kTrainingRuntimeSchemaVersion) {
        error = "the checkpoint " + path_.filename().string() + " cannot continue a run: " + summary_.resume_refusal;
        return false;
    }
    const auto* model_payload = FindPayload(manifest_, CheckpointPayloadKind::ModelParameters);
    const auto* optimizer_payload = FindPayload(manifest_, CheckpointPayloadKind::OptimizerState);
    if (!model_payload || !optimizer_payload) {
        error = "the checkpoint is missing its model or optimizer state: " + path_.string();
        return false;
    }
    if (!LoadModelPayloadV2(path_, *model_payload, model, error)) return false;
    if (!LoadOptimizerPayloadV2(path_, *optimizer_payload, optimizer, error)) return false;
    state = state_;
    return true;
}

std::string CheckpointView::Decision() const {
    std::ifstream in(path_ / kDecisionPath, std::ios::binary);
    if (!in.is_open()) return {};
    const json decision = json::parse(in, nullptr, false);
    return decision.is_object() ? decision.dump() : std::string{};
}

std::string WriteCheckpointDecision(const fs::path& checkpoint, const std::string& decision_json) {
    try {
        const fs::path dir = fs::is_directory(checkpoint) ? checkpoint : checkpoint.parent_path();
        std::error_code ec;
        if (fs::exists(dir / "manifest.json", ec)) {
            // Checkpoint v2: the sidecar beside the immutable payloads.
            const fs::path path = dir / kDecisionPath;
            if (decision_json.empty()) {
                fs::remove(path, ec);
                return ec ? "could not remove " + path.string() + ": " + ec.message() : "";
            }
            const fs::path temporary = dir / "decision.json.tmp";
            {
                std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
                out << json::parse(decision_json).dump(2);
                if (!out.good()) return "could not write " + temporary.string();
            }
            fs::rename(temporary, path);
            return "";
        }
        // A checkpoint of format 1.0: the decision inside its metadata.json.
        const fs::path path = dir / "metadata.json";
        json j;
        {
            std::ifstream in(path);
            if (!in.is_open()) return "the checkpoint has no readable metadata.json (" + path.string() + ")";
            in >> j;
        }
        if (decision_json.empty()) j.erase("decision");
        else j["decision"] = json::parse(decision_json);
        const fs::path temporary = dir / "metadata.json.tmp";
        {
            std::ofstream out(temporary);
            out << j.dump(2);
            if (!out.good()) return "could not write " + temporary.string();
        }
        fs::rename(temporary, path);
        return "";
    } catch (const std::exception& error) {
        return error.what();
    }
}

std::string TrainingResumeCheckpointName(int epoch, int next_batch) {
    char name[40];
    std::snprintf(name, sizeof(name), "resume-%04d-%07d", epoch, next_batch);
    return name;
}

namespace {

// The run folder's complete resume checkpoints, oldest first.
std::vector<fs::path> ResumeCheckpoints(const fs::path& run_folder) {
    std::error_code ec;
    std::vector<fs::path> found;
    for (const auto& entry : fs::directory_iterator(run_folder, ec)) {
        if (entry.is_directory() && entry.path().filename().string().rfind("resume-", 0) == 0 &&
            fs::exists(entry.path() / "manifest.json", ec)) {
            found.push_back(entry.path());
        }
    }
    std::sort(found.begin(), found.end());
    return found;
}

}  // namespace

std::optional<fs::path> FindRunCheckpoint(const fs::path& run_folder, RunCheckpoint which) {
    (void)which;  // LatestResume
    const auto found = ResumeCheckpoints(run_folder);
    if (found.empty()) return std::nullopt;
    return found.back();
}

void PruneRunCheckpoints(const fs::path& run_folder, int keep_resume) {
    std::error_code ec;
    const auto found = ResumeCheckpoints(run_folder);
    for (size_t i = 0; i + static_cast<size_t>(std::max(0, keep_resume)) < found.size(); ++i) {
        fs::remove_all(found[i], ec);
    }
}

}  // namespace cyxwiz
