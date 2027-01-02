#include "training_checkpoint.h"

#include "checkpoint_integer.h"
#include "checkpoint_payload_io.h"
#include "graph_run_identity.h"
#include "loss_node_types.h"
#include "measure_history_json.h"
#include "path_text.h"
#include "run_measure.h"
#include "executable_model.h"
#include "sha256_digest.h"
#include "tensor_file.h"
#include "validated_epochs.h"

#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/optimizer.h>
#include <nlohmann/json.hpp>

#ifdef CYXWIZ_HAS_ARRAYFIRE
#include <arrayfire.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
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
constexpr const char* kPairScoresPath = "pair_scores.json";
// The tokenizer's files (checkpoint_tokenizer.h), each its own payload.
constexpr const char* kTokenizerPaths[] = {"tokenizer/config.json", "tokenizer/vocab.txt", "tokenizer/sequence.json"};
// How the run's random draws follow from its seeds (training_executor.cpp).
constexpr const char* kRandomScheme = "splitmix64(seed,epoch[,batch]) -> philox4x32_10";

}  // namespace

std::string CheckpointUtcNow() {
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

std::string CheckpointBackendVersion() {
#ifdef CYXWIZ_HAS_ARRAYFIRE
    int major = 0, minor = 0, patch = 0;
    if (af_get_version(&major, &minor, &patch) == AF_SUCCESS)
        return "arrayfire " + std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
#endif
    return "none";
}

int BestEpochSoFar(const TrainingResumeRuntime& runtime) {
    if (runtime.best) return runtime.best->epoch;
    const std::optional<RunMeasure> measure = RunMeasureByKey(runtime.measure);
    const bool judges = measure && measure->judges_run;
    const std::vector<float>& values = judges ? runtime.val_measure_history : runtime.val_loss_history;
    std::optional<float> best;
    if (judges) best = runtime.best_val_measure;
    else if (runtime.best_val_loss_set) best = runtime.best_val_loss;
    if (!best || runtime.completed_epoch < 1) return 0;
    const auto at = std::find(values.begin(), values.end(), *best);
    if (at == values.end()) return 0;
    return ValidatedEpochOf(runtime.validated_epochs, values.size(), static_cast<size_t>(at - values.begin()));
}

namespace {

bool IsCheckpointFolder(const fs::path& path) {
    std::error_code ec;
    return fs::exists(path / "manifest.json", ec) || fs::exists(path / "metadata.json", ec);
}

// A text payload written in place (the directory is new and the manifest is
// published last), described with its size and SHA-256.
bool WriteTextPayload(const fs::path& root, const std::string& relative, CheckpointPayloadKind kind,
                      const std::string& text, CheckpointPayloadDescriptor& descriptor, std::string& error) {
    const fs::path path = root / relative;
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    {
        // Flushed and closed before it is hashed: a full disk shows at the
        // flush or the close, not at the write into the stream's buffer.
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out || !(out << text) || !out.flush()) {
            error = "cannot write " + path.string();
            return false;
        }
        out.close();
        if (out.fail()) {
            error = "cannot close " + path.string();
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

json PlanLossesToJson(const std::vector<TrainingRunPlan::Loss>& losses);

json PlanToJson(const TrainingRunPlan& p) {
    json out{{"epochs", p.epochs},
             {"batch_size", p.batch_size},
             {"grad_accum_steps", p.grad_accum_steps},
             {"validation_freq", p.validation_freq},
             {"patience", p.patience},
             {"execution_device", p.execution_device},
             {"strict", p.strict},
             {"optimizer",
              {{"type", p.optimizer},
               {"learning_rate", p.learning_rate},
               {"hyperparameters", p.optimizer_hyperparameters}}},
             {"loss", {{"type", p.loss}, {"parameters", p.loss_parameters}}},
             {"schedule_over_epochs", p.schedule_over_epochs}};
    if (p.stop_after_steps > 0) out["stop_after_steps"] = p.stop_after_steps;
    if (p.stop_after_minutes > 0) out["stop_after_minutes"] = p.stop_after_minutes;
    if (p.validation_batch_size > 0) out["validation_batch_size"] = p.validation_batch_size;
    if (!p.losses.empty()) out["losses"] = PlanLossesToJson(p.losses);
    return out;
}

// Every loss of a graph with several (TOFIX251 251.15): written only then.
json PlanLossesToJson(const std::vector<TrainingRunPlan::Loss>& losses) {
    json out = json::array();
    for (const auto& loss : losses)
        out.push_back({{"node_id", loss.node_id},
                       {"label", loss.label},
                       {"name", loss.name},
                       {"parameters", loss.parameters},
                       {"weight", loss.weight}});
    return out;
}

TrainingRunPlan PlanFromJson(const json& j) {
    TrainingRunPlan p;
    p.epochs = CheckpointInt(j, "epochs");
    p.batch_size = CheckpointInt(j, "batch_size");
    p.grad_accum_steps = CheckpointInt(j, "grad_accum_steps");
    p.validation_freq = CheckpointInt(j, "validation_freq");
    p.patience = j.at("patience").get<int>();
    p.execution_device = j.at("execution_device").get<std::string>();
    p.strict = j.at("strict").get<bool>();
    const auto& optimizer = j.at("optimizer");
    p.optimizer = optimizer.at("type").get<std::string>();
    p.learning_rate = optimizer.at("learning_rate").get<double>();
    p.optimizer_hyperparameters = optimizer.at("hyperparameters").get<std::map<std::string, double>>();
    p.loss = j.at("loss").at("type").get<std::string>();
    p.loss_parameters = j.at("loss").at("parameters").get<std::map<std::string, std::string>>();
    p.schedule_over_epochs = j.at("schedule_over_epochs").get<std::string>();
    if (j.contains("stop_after_steps")) p.stop_after_steps = CheckpointInt(j, "stop_after_steps");
    if (j.contains("stop_after_minutes")) p.stop_after_minutes = CheckpointInt(j, "stop_after_minutes");
    if (j.contains("validation_batch_size")) p.validation_batch_size = CheckpointInt(j, "validation_batch_size");
    if (j.contains("losses")) {
        for (const auto& loss : j.at("losses")) {
            TrainingRunPlan::Loss l;
            l.node_id = loss.at("node_id").get<int>();
            l.label = loss.at("label").get<std::string>();
            l.name = loss.at("name").get<std::string>();
            l.parameters = loss.at("parameters").get<std::map<std::string, std::string>>();
            l.weight = loss.at("weight").get<double>();
            p.losses.push_back(std::move(l));
        }
    }
    return p;
}

// An epoch's sums in runtime.json's "sums" form.
json TotalsToJson(const MetricTotals& t) {
    return {{"loss_sum", t.loss_sum},
            {"weight_sum", t.weight_sum},
            {"correct", t.correct},
            {"total", t.total},
            {"absolute_error_sum", t.absolute_error_sum},
            {"squared_error_sum", t.squared_error_sum},
            {"regression_values", t.regression_values},
            {"batches", t.batches}};
}

MetricTotals TotalsFromJson(const json& sums) {
    MetricTotals t;
    t.loss_sum = sums.at("loss_sum").get<double>();
    t.weight_sum = sums.at("weight_sum").get<double>();
    t.correct = sums.at("correct").get<std::uint64_t>();
    t.total = sums.at("total").get<std::uint64_t>();
    t.absolute_error_sum = sums.at("absolute_error_sum").get<double>();
    t.squared_error_sum = sums.at("squared_error_sum").get<double>();
    t.regression_values = sums.at("regression_values").get<std::uint64_t>();
    t.batches = sums.at("batches").get<std::uint64_t>();
    return t;
}

// A number as a message shows it (0.01, not 0.010000).
std::string Shown(double value) {
    std::ostringstream out;
    out << std::setprecision(7) << value;  // a float setting as it was typed
    return out.str();
}

// A folder of images or recordings this run reads that the checkpoint's run
// did not record by its files: an Engine before folder fingerprints saved it,
// and its record holds no entry for the folder (none at all when the folder
// was its only data, or only the other inputs' files), or the Data Input's
// file path in its place. Empty when the checkpoint records the folder.
std::string UnrecordedFolder(const json& saved, const std::string& name, const json& file) {
    if (!file.contains("folder_fingerprint")) return {};
    if (saved.contains(name) && saved.at(name).contains("folder_fingerprint")) return {};
    return "an older Engine saved the checkpoint and did not record which files its run read from the folder " +
           file.at("path").get<std::string>() +
           ", so the run cannot continue exactly from it: start the run again (with images, a warm start from the "
           "checkpoint keeps its weights)";
}

// The first difference between the data files the checkpoint's run read and
// this run's (DataFilesManifestJson), named; empty when they are the same.
std::string DataFilesDifference(const std::string& saved_text, const std::string& now_text) {
    try {
        const json now = json::parse(now_text);
        const json saved = saved_text.empty() ? json::object() : json::parse(saved_text);
        for (const auto& [name, file] : now.items())
            if (auto older = UnrecordedFolder(saved, name, file); !older.empty()) return older;
        if (saved_text.empty()) return "the checkpoint does not record the data files its run read";
        for (const auto& [name, file] : now.items()) {
            if (!saved.contains(name))
                return "this run reads the data '" + name + "', which the checkpoint's run did not";
            const json& was = saved.at(name);
            const std::string path = file.at("path").get<std::string>();
            const std::string was_path = was.at("path").get<std::string>();
            if (path != was_path)
                return "the data '" + name + "' is read from " + path + "; the checkpoint's run read " + was_path;
            if (file.contains("folder_fingerprint") || was.contains("folder_fingerprint")) {
                // A folder of recordings or images, by the files read from it.
                if (file.value("folder_fingerprint", std::string()) != was.at("folder_fingerprint").get<std::string>())
                    return "the files of the data '" + name + "' (" + path +
                           ") are not those the checkpoint's run read: some were added, removed or rewritten";
                // A table that names them is a file of its own; a folder has no size.
                if (file.value("bytes", std::uint64_t{0}) == 0 || was.value("bytes", std::uint64_t{0}) == 0) continue;
            }
            const auto bytes = file.at("bytes").get<std::uint64_t>();
            const auto was_bytes = was.at("bytes").get<std::uint64_t>();
            if (bytes != was_bytes)
                return "the data file " + path + " changed since the checkpoint (" + std::to_string(bytes) +
                       " bytes; it had " + std::to_string(was_bytes) + ")";
            // A file known by its content (fetched and verified) compares it;
            // any other its modification time.
            if (file.contains("sha256") || was.contains("sha256")) {
                if (file.value("sha256", std::string()) != was.value("sha256", std::string()))
                    return "the data file " + path + " holds other content than the checkpoint's run read (its "
                           "SHA-256 differs)";
            } else if (file.at("modified_ns").get<std::int64_t>() != was.at("modified_ns").get<std::int64_t>()) {
                return "the data file " + path + " was rewritten since the checkpoint (its modification time changed)";
            }
        }
        for (const auto& [name, file] : saved.items()) {
            if (!now.contains(name))
                return "the checkpoint's run also read the data '" + name + "', which this run does not";
        }
    } catch (const std::exception& e) {
        return std::string("the checkpoint's record of its data files cannot be compared: ") + e.what();
    }
    return {};
}

// The backend of a "backend:id" device.
std::string BackendOf(const std::string& device) { return device.substr(0, device.find(':')); }

// The measure's values an epoch. Older checkpoints wrote -1 for an epoch whose
// C-index had no pair to compare.
std::vector<float> CheckpointMeasures(const json& values, const std::string& key) {
    std::vector<float> out = MeasuresFromJson(values);
    if (key == kCIndexKey)
        for (float& value : out)
            if (value < 0.0f) value = std::numeric_limits<float>::quiet_NaN();
    return out;
}

json RuntimeToJson(const TrainingResumeRuntime& r) {
    json j{{"runtime_schema_version", kTrainingRuntimeSchemaVersion},
           {"plan", PlanToJson(r.plan)},
           {"position",
            {{"completed_epoch", r.completed_epoch},
             {"next_batch", r.in_epoch ? r.in_epoch->next_batch : 0},
             {"optimizer_step", r.optimizer_step_count},
             {"scheduler_step", r.scheduler_step_count},
             {"training_seconds", r.training_seconds}}},
           {"rng",
            {{"scheme", kRandomScheme},
             {"model_seed", r.model_seed},
             {"dataloader_seed", r.dataloader_seed},
             {"model_seed_drawn", r.model_seed_drawn},
             {"dataloader_seed_drawn", r.dataloader_seed_drawn}}},
           {"data_order_exact", r.data_order_exact},
           {"initialized_from", r.initialized_from},
           {"best", r.best ? json{{"folder", r.best->folder},
                                  {"checkpoint_id", r.best->checkpoint_id},
                                  {"manifest_sha256", r.best->manifest_sha256},
                                  {"epoch", r.best->epoch},
                                  {"val_loss", std::isfinite(r.best->val_loss) ? json(r.best->val_loss)
                                                                               : json(nullptr)}}
                           : json(nullptr)},
           {"early_stopping",
            {{"best_val_loss", r.best_val_loss_set ? json(r.best_val_loss) : json(nullptr)},
             {"epochs_without_improvement", r.epochs_without_improvement}}},
           {"histories",
            {{"loss", r.loss_history},
             {"accuracy", r.accuracy_history},
             {"mae", r.mae_history},
             {"rmse", r.rmse_history},
             {"validated_epochs", r.validated_epochs},
             {"val_loss", r.val_loss_history},
             {"val_accuracy", r.val_accuracy_history},
             {"val_mae", r.val_mae_history},
             {"val_rmse", r.val_rmse_history},
             {"learning_rate", r.learning_rate_history},
             {"margin", r.margin_history},
             {"reward_accuracy", r.reward_accuracy_history},
             {"val_margin", r.val_margin_history},
             {"val_reward_accuracy", r.val_reward_accuracy_history}}}};
    // The run's own measure, under its key ("c_index", "val_c_index").
    if (!r.measure.empty()) {
        j["measure"] = r.measure;
        j["early_stopping"]["best_val_" + r.measure] = r.best_val_measure ? json(*r.best_val_measure) : json(nullptr);
        j["histories"][r.measure] = MeasuresToJson(r.measure_history);
        j["histories"]["val_" + r.measure] = MeasuresToJson(r.val_measure_history);
        if (r.best_measure_table) j["early_stopping"]["best_table"] = MeasureTableToJson(*r.best_measure_table);
    }
    for (const auto& [key, history] : r.learned_histories) j["histories"]["learned"][key] = MeasuresToJson(history);
    // Each loss's histories, only with several (a one-loss file as before).
    if (!r.loss_histories.empty()) {
        json losses = json::array();
        for (const LossPartHistory& h : r.loss_histories) losses.push_back({{"train", h.train}, {"val", h.val}});
        j["histories"]["losses"] = std::move(losses);
    }
    if (!r.compute_path_json.empty()) {
        const json record = json::parse(r.compute_path_json, nullptr, false);
        if (record.is_object()) j["compute_path"] = record;
    }
    if (r.in_epoch) {
        const auto& e = *r.in_epoch;
        j["in_epoch"] = {{"sums", TotalsToJson(e.totals)},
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
        if (!e.loss_totals.empty()) {
            json more = json::array();
            for (const MetricTotals& t : e.loss_totals) more.push_back(TotalsToJson(t));
            j["in_epoch"]["loss_sums"] = std::move(more);
        }
        if (!e.gain_totals.empty()) {
            json gain = json::array();
            for (const MetricTotals& t : e.gain_totals) gain.push_back(TotalsToJson(t));
            j["in_epoch"]["gain_sums"] = std::move(gain);
        }
        if (e.margins.pairs > 0) {
            j["in_epoch"]["preference"] = {{"margin_sum", e.margins.margin_sum},
                                           {"preferred", e.margins.preferred},
                                           {"pairs", e.margins.pairs}};
        }
    } else {
        j["in_epoch"] = nullptr;
    }
    return j;
}

// An older checkpoint does not name its measure: only the C-index was kept,
// and every file has its keys, filled for a time-to-event run.
std::string MeasureKeyOf(const json& runtime) {
    if (runtime.contains("measure")) return runtime.at("measure").get<std::string>();
    const std::string key = kCIndexKey;
    const auto& early = runtime.at("early_stopping");
    const auto& histories = runtime.at("histories");
    const bool best = early.contains("best_val_" + key) && !early.at("best_val_" + key).is_null();
    const bool epochs = histories.contains(key) && !histories.at(key).empty();
    return best || epochs ? key : std::string();
}

TrainingResumeRuntime RuntimeFromJson(const json& j) {
    TrainingResumeRuntime r;
    r.plan = PlanFromJson(j.at("plan"));
    const auto& position = j.at("position");
    r.completed_epoch = CheckpointInt(position, "completed_epoch");
    const int next_batch = CheckpointInt(position, "next_batch");
    r.optimizer_step_count = CheckpointInt(position, "optimizer_step");
    r.scheduler_step_count = CheckpointInt(position, "scheduler_step");
    r.training_seconds = position.value("training_seconds", 0.0);
    const auto& rng = j.at("rng");
    r.model_seed = CheckpointInt(rng, "model_seed", -1);
    r.dataloader_seed = CheckpointInt(rng, "dataloader_seed", -1);
    r.model_seed_drawn = rng.at("model_seed_drawn").get<bool>();
    r.dataloader_seed_drawn = rng.at("dataloader_seed_drawn").get<bool>();
    r.data_order_exact = j.at("data_order_exact").get<bool>();
    r.initialized_from = j.at("initialized_from").get<std::string>();
    if (j.contains("compute_path") && j["compute_path"].is_object()) r.compute_path_json = j["compute_path"].dump();
    if (!j.at("best").is_null()) {
        const auto& b = j.at("best");
        TrainingBestRecord best;
        best.folder = b.at("folder").get<std::string>();
        best.checkpoint_id = b.at("checkpoint_id").get<std::string>();
        best.manifest_sha256 = b.at("manifest_sha256").get<std::string>();
        best.epoch = CheckpointInt(b, "epoch");
        best.val_loss = b.at("val_loss").is_null() ? std::numeric_limits<float>::quiet_NaN()
                                                   : b.at("val_loss").get<float>();
        r.best = best;
    }
    const auto& early = j.at("early_stopping");
    r.best_val_loss_set = !early.at("best_val_loss").is_null();
    r.best_val_loss = r.best_val_loss_set ? early.at("best_val_loss").get<float>()
                                          : std::numeric_limits<float>::infinity();
    r.measure = MeasureKeyOf(j);
    if (const std::string best = "best_val_" + r.measure;
        !r.measure.empty() && early.contains(best) && !early.at(best).is_null())
        r.best_val_measure = early.at(best).get<float>();
    if (r.best_val_measure && early.contains("best_table"))
        r.best_measure_table = std::make_shared<const RunMeasureTable>(MeasureTableFromJson(early.at("best_table")));
    r.epochs_without_improvement = CheckpointInt(early, "epochs_without_improvement");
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
    if (h.contains("losses"))
        for (const auto& loss : h.at("losses"))
            r.loss_histories.push_back(
                {loss.at("train").get<std::vector<float>>(), loss.at("val").get<std::vector<float>>()});
    // Kept since the preference metrics: absent in older checkpoints.
    const auto optional_series = [&h](const char* key, std::vector<float>& out) {
        if (h.contains(key)) out = h.at(key).get<std::vector<float>>();
    };
    optional_series("margin", r.margin_history);
    optional_series("reward_accuracy", r.reward_accuracy_history);
    optional_series("val_margin", r.val_margin_history);
    optional_series("val_reward_accuracy", r.val_reward_accuracy_history);
    if (!r.measure.empty()) {
        if (h.contains(r.measure)) r.measure_history = CheckpointMeasures(h.at(r.measure), r.measure);
        if (h.contains("val_" + r.measure))
            r.val_measure_history = CheckpointMeasures(h.at("val_" + r.measure), r.measure);
    }
    const size_t validations = std::max(r.val_loss_history.size(), r.val_measure_history.size());
    if (h.contains("validated_epochs")) r.validated_epochs = h.at("validated_epochs").get<std::vector<int>>();
    if (r.validated_epochs.size() < validations)
        r.validated_epochs = GuessValidatedEpochs(validations, r.plan.validation_freq, r.completed_epoch);
    if (h.contains("learned"))
        for (const auto& [key, history] : h.at("learned").items()) r.learned_histories[key] = MeasuresFromJson(history);
    if (!j.at("in_epoch").is_null()) {
        const auto& e = j.at("in_epoch");
        TrainingEpochProgress p;
        if (r.completed_epoch == (std::numeric_limits<int>::max)())
            throw std::out_of_range("checkpoint has no representable next epoch");
        p.epoch = r.completed_epoch + 1;
        p.next_batch = next_batch;
        p.totals = TotalsFromJson(e.at("sums"));
        if (e.contains("loss_sums"))
            for (const auto& sums : e.at("loss_sums")) p.loss_totals.push_back(TotalsFromJson(sums));
        if (e.contains("gain_sums"))
            for (const auto& sums : e.at("gain_sums")) p.gain_totals.push_back(TotalsFromJson(sums));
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
        if (e.contains("preference")) {
            const auto& pairs = e.at("preference");
            p.margins.margin_sum = pairs.at("margin_sum").get<double>();
            p.margins.preferred = pairs.at("preferred").get<std::uint64_t>();
            p.margins.pairs = pairs.at("pairs").get<std::uint64_t>();
        }
        r.in_epoch = p;
    }
    return r;
}

// Why a checkpoint of an older runtime schema does not continue a run.
std::string OlderRuntimeRefusal(int runtime_schema_version) {
    return "it was written by an older Engine (runtime schema " + std::to_string(runtime_schema_version) +
           "), which did not record everything a run needs to continue exactly; it opens for testing and warm "
           "start only";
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
    s.schema_version = CheckpointInt(j, "schema_version");
    s.scheduler_type = j.at("scheduler_type").get<std::string>();
    s.base_learning_rate = j.at("base_learning_rate").get<double>();
    s.current_learning_rate = j.at("current_learning_rate").get<double>();
    s.last_step = CheckpointInt(j, "last_step");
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
        case TargetForm::None: return "none";
    }
    return "class_index";
}

TargetForm TargetFormFrom(const std::string& name) {
    if (name == "class_index") return TargetForm::ClassIndex;
    if (name == "one_hot") return TargetForm::OneHot;
    if (name == "float") return TargetForm::Float;
    if (name == "none") return TargetForm::None;
    throw std::runtime_error("unknown target form '" + name + "'");
}

json LabelPolicyToJson(const LabelPolicy& p) {
    json numbers = json::array();
    for (const auto& [value, cls] : p.number_classes) numbers.push_back({value, cls});
    // Sorted, so the file is the same for the same policy.
    std::map<std::string, int32_t> sorted_texts(p.text_classes.begin(), p.text_classes.end());
    json texts = json::array();
    for (const auto& [text, cls] : sorted_texts) texts.push_back({text, cls});
    json j{{"mode", LabelModeName(p.mode)},
           {"column", p.column},
           {"num_classes", p.num_classes},
           {"ignore_index", p.ignore_index},
           {"classes", p.classes},
           {"number_classes", std::move(numbers)},
           {"text_classes", std::move(texts)},
           {"train_counts", p.train_counts},
           {"train_missing", p.train_missing},
           {"class_weights", p.class_weights}};
    // Only when set (whole classes apart): every other run writes the file it
    // always wrote.
    if (!p.other_classes.empty()) j["other_classes"] = p.other_classes;
    if (!p.item_classes.empty()) j["item_classes"] = p.item_classes;
    return j;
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
    p->other_classes = j.value("other_classes", std::vector<std::string>());
    p->item_classes = j.value("item_classes", std::vector<int32_t>());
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
    // Only when set: a target without one writes the file it always wrote.
    if (!t.event_column.empty()) j["event_column"] = t.event_column;
    if (t.normalize) {
        j["normalize"] = {{"statistics", t.statistics},
                          {"mean", t.norm_mean},
                          {"std", t.norm_std},
                          {"channel_mean", t.channel_mean},
                          {"channel_std", t.channel_std}};
        // Only when set: one pair or one per channel write what they always wrote.
        if (t.per_column) {
            j["normalize"]["per_column"] = true;
            j["normalize"]["columns"] = t.norm_columns;
        }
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
    t.event_column = j.value("event_column", std::string());
    if (!j.at("token_pad_id").is_null()) t.token_padding = TokenPadding{j.at("token_pad_id").get<int64_t>()};
    if (!j.at("normalize").is_null()) {
        const auto& n = j.at("normalize");
        t.normalize = true;
        // Absent before audio features had their own (TOFIX251 251.7).
        t.statistics = n.value("statistics", std::string("same"));
        t.norm_mean = n.at("mean").get<float>();
        t.norm_std = n.at("std").get<float>();
        t.channel_mean = n.at("channel_mean").get<std::vector<float>>();
        t.channel_std = n.at("channel_std").get<std::vector<float>>();
        t.per_column = n.value("per_column", false);
        if (t.per_column && n.contains("columns")) t.norm_columns = n.at("columns").get<std::vector<std::string>>();
    }
    return t;
}

json DataSplitToJson(const CheckpointDataSplit& s) {
    if (!s.known) return nullptr;
    json j = {{"train", s.train},           {"val", s.val},         {"test", s.test},
              {"stratified", s.stratified}, {"seed", s.seed},       {"shuffle", s.shuffle},
              {"excluded_files", s.excluded_files}};
    // Only when set: a split without one writes the file it always wrote.
    if (!s.group_column.empty()) j["group_column"] = s.group_column;
    if (s.whole_classes) j["whole_classes"] = true;
    return j;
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
    s.group_column = j.value("group_column", std::string());
    s.whole_classes = j.value("whole_classes", false);
    return s;
}

// ---- checkpoint format 1.0 (metadata.json), read only ----

constexpr const char* kFormatOneVersion = "1.0";

bool ReadFormatOneMetadata(const fs::path& dir, CheckpointMetadata& m, std::string& error) {
    const fs::path path = dir / "metadata.json";
    std::ifstream file(path);
    if (!file.is_open()) {
        error = "the checkpoint's metadata.json cannot be read: " + path.string();
        return false;
    }
    const json j = json::parse(file, nullptr, false);
    if (!j.is_object()) {
        error = "the checkpoint's metadata.json is not valid JSON: " + path.string();
        return false;
    }
    m.version = j.value("version", std::string(kFormatOneVersion));
    if (m.version != kFormatOneVersion) {
        error = "unsupported checkpoint format '" + m.version + "' (" + path.string() + ")";
        return false;
    }
    try {
        m.epoch = j.value("epoch", 0);
        m.best_epoch = m.epoch;  // format 1.0 wrote best checkpoints only
        m.global_step = j.value("global_step", 0);
        m.train_loss = j.value("train_loss", 0.0f);
        m.train_accuracy = j.value("train_accuracy", 0.0f);
        m.train_mae = j.value("train_mae", 0.0f);
        m.train_rmse = j.value("train_rmse", 0.0f);
        m.val_loss = j.value("val_loss", 0.0f);
        m.val_accuracy = j.value("val_accuracy", 0.0f);
        m.val_mae = j.value("val_mae", 0.0f);
        m.val_rmse = j.value("val_rmse", 0.0f);
        m.model_name = j.value("model_name", std::string());
        m.optimizer_type = j.value("optimizer_type", std::string());
        m.learning_rate = j.value("learning_rate", 0.0f);
        if (j.contains("randomness")) m.randomness = j.at("randomness").get<TrainingRandomness>();
        m.timestamp = j.value("timestamp", std::string());
        m.tokenizer_sha256 = j.value("tokenizer_sha256", std::string());
        m.context = j.value("context", 0);
        m.initialized_from = j.value("initialized_from", std::string());
        if (j.contains("decision") && j["decision"].is_object()) m.decision_json = j["decision"].dump();
        if (j.contains("compute_path") && j["compute_path"].is_object())
            m.compute_path_json = j["compute_path"].dump();
        if (j.contains("data_split") && j["data_split"].is_object()) {
            const auto& s = j["data_split"];
            m.split.known = true;
            m.split.train = s.value("train", 0.8f);
            m.split.val = s.value("val", 0.1f);
            m.split.test = s.value("test", 0.1f);
            m.split.stratified = s.value("stratified", false);
            m.split.seed = s.value("seed", 42);
            m.split.shuffle = s.value("shuffle", true);
            if (s.contains("excluded_files") && s["excluded_files"].is_array())
                m.split.excluded_files = s["excluded_files"].get<std::vector<std::string>>();
        }
        const auto floats = [&j](const char* key) {
            return j.contains(key) ? j[key].get<std::vector<float>>() : std::vector<float>{};
        };
        m.loss_history = floats("loss_history");
        m.accuracy_history = floats("accuracy_history");
        m.mae_history = floats("mae_history");
        m.rmse_history = floats("rmse_history");
        m.val_loss_history = floats("val_loss_history");
        m.val_accuracy_history = floats("val_accuracy_history");
        m.val_mae_history = floats("val_mae_history");
        m.val_rmse_history = floats("val_rmse_history");
    } catch (const std::exception& e) {
        error = std::string("the checkpoint's metadata.json is invalid: ") + e.what();
        return false;
    }
    return true;
}

// model/manifest.json (file -> parameter name) and one tensor file per
// parameter. The model is changed only when every tensor matches.
bool LoadFormatOneModel(const fs::path& dir, IExecutableModel& model, std::string& error) {
    try {
        const fs::path model_dir = dir / "model";
        std::ifstream manifest_file(model_dir / "manifest.json");
        if (!manifest_file.is_open()) {
            error = "the checkpoint's parameter list was not found: " + (model_dir / "manifest.json").string();
            return false;
        }
        const json manifest = json::parse(manifest_file, nullptr, false);
        if (!manifest.is_object()) {
            error = "the checkpoint's parameter list is not a JSON object: " + (model_dir / "manifest.json").string();
            return false;
        }
        std::map<std::string, Tensor> params;
        for (auto item = manifest.begin(); item != manifest.end(); ++item) {
            const std::string name = item.value().get<std::string>();
            std::string read_error;
            auto tensor = ReadTensorFile(model_dir / item.key(), &read_error);
            if (!tensor) {
                error = "could not load checkpoint parameter '" + name + "': " + read_error;
                return false;
            }
            params[name] = std::move(*tensor);
        }
        const auto expected = model.GetParameters();
        const auto state_names = model.GetStateParameterNames();
        for (const auto& [name, expected_tensor] : expected) {
            const auto found = params.find(name);
            if (found == params.end()) {
                const bool running_statistic = name.ends_with(".running_mean") || name.ends_with(".running_var");
                error = running_statistic && state_names.count(name)
                            ? "the checkpoint was saved before BatchNorm kept its running statistics ('" + name +
                                  "' is missing); train the model again"
                            : "the checkpoint is missing model parameter '" + name + "'";
                return false;
            }
            if (found->second.Shape() != expected_tensor.Shape()) {
                error = "checkpoint shape mismatch for parameter '" + name + "'";
                return false;
            }
            if (found->second.GetDataType() != expected_tensor.GetDataType()) {
                error = "checkpoint data type mismatch for parameter '" + name + "'";
                return false;
            }
        }
        if (expected.size() != params.size()) {
            error = "checkpoint parameter count (" + std::to_string(params.size()) +
                    ") does not match the graph's model (" + std::to_string(expected.size()) + ")";
            return false;
        }
        model.SetParameters(params);
        return true;
    } catch (const std::exception& e) {
        error = std::string("checkpoint parameter loading failed: ") + e.what();
        return false;
    }
}

// Checkpoints written before tokenizer identity was recorded carry none; the
// same run's generation previews recorded it next to them. Every preview of
// the run must agree, otherwise the identity is unknown.
std::string TokenizerFromRunPreviews(const fs::path& checkpoint, std::string& error) {
    const fs::path previews = checkpoint.parent_path() / "generation_previews";
    std::string found;
    std::error_code ec;
    if (!fs::is_directory(previews, ec)) return found;
    for (const auto& entry : fs::directory_iterator(previews, ec)) {
        if (entry.path().extension() != ".json") continue;
        std::ifstream file(entry.path());
        const json preview = json::parse(file, nullptr, false);
        const std::string sha = preview.is_object() ? preview.value("tokenizer_sha256", "") : "";
        if (sha.empty()) continue;
        if (!found.empty() && found != sha) {
            error = "the run's generation previews record different tokenizers";
            return {};
        }
        found = sha;
    }
    return found;
}

// The record of a checkpoint v2: its last epoch's figures and its provenance.
CheckpointMetadata RecordOf(const CheckpointManifestV2& manifest, const TrainingCheckpointState& state,
                            const std::string& decision_json) {
    CheckpointMetadata m;
    const auto& r = state.runtime;
    const auto last = [](const std::vector<float>& history, float none = 0.0f) {
        return history.empty() ? none : history.back();
    };
    m.version = "2";
    m.epoch = manifest.completed_epoch;
    m.global_step = manifest.optimizer_step;
    m.train_loss = last(r.loss_history);
    m.train_accuracy = last(r.accuracy_history, kNoAccuracy);
    m.train_mae = last(r.mae_history);
    m.train_rmse = last(r.rmse_history);
    m.val_loss = last(r.val_loss_history);
    m.val_accuracy = last(r.val_accuracy_history, kNoAccuracy);
    m.val_mae = last(r.val_mae_history);
    m.val_rmse = last(r.val_rmse_history);
    m.measure = r.measure;
    if (!r.val_measure_history.empty() && std::isfinite(r.val_measure_history.back()))
        m.val_measure = r.val_measure_history.back();
    m.best_val_measure = r.best_val_measure;
    // A best checkpoint is of its own epoch; a resume one has the run's best.
    m.best_epoch = manifest.kind == CheckpointKindName(CheckpointKind::Best) ? manifest.completed_epoch : BestEpochSoFar(r);
    m.optimizer_type = manifest.optimizer_type;
    if (!r.learning_rate_history.empty()) m.learning_rate = static_cast<float>(r.learning_rate_history.back());
    m.loss_history = r.loss_history;
    m.accuracy_history = r.accuracy_history;
    m.mae_history = r.mae_history;
    m.rmse_history = r.rmse_history;
    m.val_loss_history = r.val_loss_history;
    m.val_accuracy_history = r.val_accuracy_history;
    m.val_mae_history = r.val_mae_history;
    m.val_rmse_history = r.val_rmse_history;
    m.measure_history = r.measure_history;
    m.val_measure_history = r.val_measure_history;
    m.randomness.model_seed = static_cast<int>(r.model_seed);
    m.randomness.dataloader_seed = static_cast<int>(r.dataloader_seed);
    m.randomness.model_seed_drawn = r.model_seed_drawn;
    m.randomness.dataloader_seed_drawn = r.dataloader_seed_drawn;
    m.timestamp = manifest.created_at;
    m.tokenizer_sha256 = state.tokenizer.Sha256();
    m.context = static_cast<int>(state.tokenizer.sequence_length);
    m.initialized_from = r.initialized_from;
    m.split = state.preparation.data_split;
    m.decision_json = decision_json;
    m.compute_path_json = r.compute_path_json;
    return m;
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
        state.completed_epochs = CheckpointInt(j, "completed_epochs");
        state.completed_optimizer_steps = CheckpointInt(j, "completed_optimizer_steps");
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
           {"data_split", DataSplitToJson(preparation.data_split)},
           {"audio", preparation.audio ? AudioPreparationToJson(*preparation.audio) : json(nullptr)},
           {"fitted_steps", FittedStepsToJson(preparation.fitted_steps)}};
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
        // Absent in a checkpoint written before audio runs recorded it: its
        // readers refuse an audio run without it (CheckpointAudioRefusal).
        if (j.contains("audio") && !j.at("audio").is_null())
            preparation.audio = AudioPreparationFromJson(j.at("audio"));
        // Absent before runs fitted steps on their Train rows: none.
        if (j.contains("fitted_steps")) preparation.fitted_steps = FittedStepsFromJson(j.at("fitted_steps"));
        return preparation;
    } catch (const std::exception& e) {
        error = std::string("the checkpoint's preparation manifest is incomplete: ") + e.what();
        return std::nullopt;
    }
}

std::uint64_t TrainingEpochSeed(std::uint64_t run_seed, int epoch) {
    std::uint64_t z = run_seed + 0x9E3779B97F4A7C15ull * (static_cast<std::uint64_t>(epoch) + 1);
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
        // A folder without a manifest is a save that was cut short (the
        // manifest is published last): it never opens, so it is cleared and
        // written again rather than refusing this position for ever.
        if (!fs::is_directory(directory, ec) || IsCheckpointFolder(directory)) {
            error = "the checkpoint already exists: " + directory.string();
            return false;
        }
        fs::remove_all(directory, ec);
        if (ec) {
            error = "cannot clear the unfinished checkpoint " + directory.string() + ": " + ec.message();
            return false;
        }
    }
    fs::create_directories(directory, ec);
    if (ec) {
        error = "cannot create " + directory.string() + ": " + ec.message();
        return false;
    }
    // A save that fails partway removes what it wrote.
    struct UnfinishedFolder {
        const fs::path& folder;
        bool published = false;
        ~UnfinishedFolder() {
            std::error_code ignored;
            if (!published) fs::remove_all(folder, ignored);
        }
    } unfinished{directory};
    const RunIdentity& identity = state.identity;
    const TrainingResumeRuntime& runtime = state.runtime;

    CheckpointManifestV2 manifest;
    manifest.kind = CheckpointKindName(kind);
    manifest.checkpoint_id = identity.run_id + "-" + directory.filename().string();
    manifest.run_id = identity.run_id;
    manifest.created_at = CheckpointUtcNow();
    manifest.engine_version = GetVersionString();
    manifest.backend_version = CheckpointBackendVersion();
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
            const auto bytes = fs::file_size(path, ec);
            if (ec) {
                error = "cannot determine tokenizer payload size for " + path.string() + ": " + ec.message();
                return false;
            }
            // Only a tokenizer without settings has a legitimate empty file.
            if (bytes == 0) {
                if (path.filename() == "config.json" && state.tokenizer.config_json.empty()) continue;
                error = "empty tokenizer payload: " + path.string();
                return false;
            }
            payload = {};
            payload.kind = CheckpointPayloadKind::Tokenizer;
            payload.relative_path = relative;
            payload.byte_size = static_cast<std::uint64_t>(bytes);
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
    unfinished.published = SaveCheckpointManifestV2Atomic(directory, manifest, error);
    return unfinished.published;
}

std::optional<CheckpointView> OpenCheckpoint(const fs::path& path, std::string& error) {
    error.clear();
    std::error_code ec;
    if (path.empty() || !fs::is_directory(path, ec)) {
        error = "checkpoint folder not found: " + path.string();
        return std::nullopt;
    }
    if (!fs::exists(path / "manifest.json", ec) && fs::exists(path / "metadata.json", ec)) {
        // Format 1.0: read only.
        CheckpointView view;
        view.path_ = path;
        if (!ReadFormatOneMetadata(path, view.record_, error)) return std::nullopt;
        auto& summary = view.summary_;
        summary.format = 1;
        summary.kind = CheckpointKind::Best;  // the only kind format 1.0 wrote
        summary.runtime_schema_version = 0;
        summary.run_id = path.parent_path().filename().string();
        summary.completed_epoch = view.record_.epoch;
        summary.val_loss = view.record_.val_loss;
        summary.val_loss_known = view.record_.val_loss != 0.0f;
        summary.saved_at = view.record_.timestamp;
        summary.resume_refusal =
            "it is a checkpoint of format 1.0, which holds the weights and a learning rate but not the optimizer, "
            "the schedule or the run's position; it opens for testing and warm start only";
        view.state_.preparation.data_split = view.record_.split;
        auto tokenizer = ReadCheckpointTokenizer(path, error);
        if (!error.empty()) return std::nullopt;
        if (tokenizer) view.state_.tokenizer = std::move(*tokenizer);
        return view;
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
            ? CheckpointInt(runtime_json, "runtime_schema_version")
            : 1;
    if (view.summary_.runtime_schema_version == kTrainingRuntimeSchemaVersion) {
        try {
            state.runtime = RuntimeFromJson(runtime_json);
        } catch (const std::exception& e) {
            error = std::string("the checkpoint's runtime state is incomplete: ") + e.what();
            return std::nullopt;
        }
        // Earlier preference checkpoints named the token helper. Pair statistics
        // distinguish those runs from ordinary cross-entropy, also mid-epoch.
        auto& runtime = state.runtime;
        if (runtime.plan.loss == "CrossEntropy" && runtime.plan.losses.empty() &&
            (!runtime.margin_history.empty() || (runtime.in_epoch && runtime.in_epoch->margins.pairs > 0))) {
            runtime.plan.loss = "PreferencePairLoss";
            if (state.identity.loss_type == "CrossEntropy") state.identity.loss_type = runtime.plan.loss;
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
        view.summary_.resume_refusal = OlderRuntimeRefusal(view.summary_.runtime_schema_version);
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
        state.identity.graph_fingerprint =
            SavedGraphFingerprint(state.identity.graph_fingerprint, state.identity.graph_json);
    }
    if (const auto* datasets = FindPayload(*manifest, CheckpointPayloadKind::DatasetManifest)) {
        if (!ReadTextPayload(path, *datasets, state.identity.dataset_manifest_json, error)) return std::nullopt;
    }
    view.record_ = RecordOf(*manifest, state, view.Decision());
    view.manifest_ = std::move(*manifest);
    return view;
}

std::string CheckpointView::ModelPayloadDigest() const {
    const auto* payload = FindPayload(manifest_, CheckpointPayloadKind::ModelParameters);
    return payload ? payload->sha256 : std::string{};
}

bool CheckpointView::LoadModel(IExecutableModel& model, std::string& error) const {
    if (summary_.format == 1) return LoadFormatOneModel(path_, model, error);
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

namespace {

// A sidecar beside checkpoint v2's immutable payloads; empty without one.
std::string ReadCheckpointSidecar(const fs::path& checkpoint, const char* name) {
    std::ifstream in(checkpoint / name, std::ios::binary);
    if (!in.is_open()) return {};
    const json content = json::parse(in, nullptr, false);
    return content.is_object() ? content.dump() : std::string{};
}

// Empty `content_json` removes it. Returns "" or what went wrong.
std::string WriteCheckpointSidecar(const fs::path& checkpoint, const char* name, const std::string& content_json) {
    try {
        const fs::path dir = fs::is_directory(checkpoint) ? checkpoint : checkpoint.parent_path();
        std::error_code ec;
        if (fs::exists(dir / "manifest.json", ec)) {
            const fs::path path = dir / name;
            if (content_json.empty()) {
                fs::remove(path, ec);
                return ec ? "could not remove " + path.string() + ": " + ec.message() : "";
            }
            const fs::path temporary = dir / (std::string(name) + ".tmp");
            {
                std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
                out << json::parse(content_json).dump(2);
                if (!out.good()) return "could not write " + temporary.string();
            }
            fs::rename(temporary, path);
            return "";
        }
        if (fs::exists(dir / "metadata.json", ec))
            return "a checkpoint from an older Engine (format 1.0) is read only";
        return "no checkpoint at " + dir.string();
    } catch (const std::exception& error) {
        return error.what();
    }
}

}  // namespace

std::string CheckpointView::Decision() const {
    return summary_.format == 1 ? record_.decision_json : ReadCheckpointSidecar(path_, kDecisionPath);
}

std::string WriteCheckpointDecision(const fs::path& checkpoint, const std::string& decision_json) {
    return WriteCheckpointSidecar(checkpoint, kDecisionPath, decision_json);
}

std::optional<PairScores> CheckpointView::TestPairScores(std::string& error) const {
    error.clear();
    const std::string text = summary_.format == 1 ? std::string() : ReadCheckpointSidecar(path_, kPairScoresPath);
    return text.empty() ? std::nullopt : PairScoresFromJson(text, error);
}

std::string WriteCheckpointPairScores(const fs::path& checkpoint, const PairScores& scores) {
    return WriteCheckpointSidecar(checkpoint, kPairScoresPath, PairScoresToJson(scores));
}

bool CheckpointView::MatchesReplayEnvironment(const CheckpointView& target, std::string& reason) const {
    const auto a = LoadCheckpointManifestV2(Path(), reason);
    const auto b = LoadCheckpointManifestV2(target.Path(), reason);
    if (!a || !b) return false;
    if (a->engine_version != GetVersionString() || b->engine_version != a->engine_version ||
        a->backend_version != CheckpointBackendVersion() || b->backend_version != a->backend_version ||
        Summary().runtime_schema_version != kTrainingRuntimeSchemaVersion ||
        target.Summary().runtime_schema_version != kTrainingRuntimeSchemaVersion) {
        reason = "The engine, backend or runtime version differs.";
        return false;
    }
    if (PlanToJson(Runtime().plan) != PlanToJson(target.Runtime().plan) ||
        PreparationManifestJson(Preparation()) != PreparationManifestJson(target.Preparation()) ||
        Identity().partition_fingerprint.empty() || Identity().partition_fingerprint == "unrecorded" ||
        Identity().partition_fingerprint != target.Identity().partition_fingerprint) {
        reason = "The run plan, preparation or partition is missing or changed.";
        return false;
    }
    return true;
}

std::string DataFilesManifestJson(const std::map<std::string, std::string>& files,
                                  const std::map<std::string, std::string>& sha256) {
    json out = json::object();
    for (const auto& [name, path] : files) {
        std::error_code size_error, time_error;
        const auto bytes = fs::file_size(PathFromText(path), size_error);
        const auto written = fs::last_write_time(PathFromText(path), time_error);
        std::int64_t modified_ns = -1;  // the file cannot be read: its size and time compare as unknown
        if (!time_error) {
            // The file clock's own count, in nanoseconds: it is only compared
            // with itself on the machine that wrote it (a fetched file
            // compares by its SHA-256), so no wall-clock conversion
            // (clock_cast is missing from libstdc++ and libc++ on the release
            // runners).
            modified_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(written.time_since_epoch()).count();
        }
        out[name] = {{"path", path}, {"bytes", size_error ? std::uint64_t{0} : static_cast<std::uint64_t>(bytes)}};
        if (const auto digest = sha256.find(name); digest != sha256.end()) out[name]["sha256"] = digest->second;
        else out[name]["modified_ns"] = modified_ns;
    }
    return out.dump(2);
}

std::string WithFolderFingerprints(const std::string& manifest_json,
                                   const std::map<std::string, std::string>& fingerprints) {
    if (manifest_json.empty() || fingerprints.empty()) return manifest_json;
    json manifest = json::parse(manifest_json);
    for (const auto& [name, fingerprint] : fingerprints)
        if (manifest.contains(name)) manifest[name]["folder_fingerprint"] = fingerprint;
    return manifest.dump(2);
}

ResumePlanCheck CheckResumePlan(const RunIdentity& saved_identity, const TrainingRunPlan& saved_plan,
                                const RunIdentity& run, const TrainingRunPlan& plan) {
    ResumePlanCheck out;
    const auto refuse = [&out](std::string why) {
        if (out.refusal.empty()) out.refusal = std::move(why);
    };
    const auto recorded = [](const std::string& value) { return !value.empty() && value != "unrecorded"; };
    const TrainingRunPlan& was = saved_plan;
    if (!run.dataset_manifest_json.empty()) {
        const std::string data = DataFilesDifference(saved_identity.dataset_manifest_json, run.dataset_manifest_json);
        if (!data.empty()) refuse(data);
    }
    if (recorded(run.partition_fingerprint) && recorded(saved_identity.partition_fingerprint) &&
        run.partition_fingerprint != saved_identity.partition_fingerprint)
        refuse("the Data Split's parts are not the checkpoint's run's (its rows fall in Train, Validation and Test "
               "otherwise)");
    if (plan.batch_size != was.batch_size)
        refuse("the batch size is " + std::to_string(plan.batch_size) + "; the checkpoint's run trained with " +
               std::to_string(was.batch_size));
    if (plan.grad_accum_steps != was.grad_accum_steps)
        refuse("gradient accumulation takes " + std::to_string(plan.grad_accum_steps) +
               " batches a step; the checkpoint's run took " + std::to_string(was.grad_accum_steps));
    if (plan.optimizer != was.optimizer) {
        refuse("the optimizer is " + plan.optimizer + "; the checkpoint's run trained with " + was.optimizer);
    } else {
        if (plan.learning_rate != was.learning_rate)
            refuse("the learning rate is " + Shown(plan.learning_rate) + "; the checkpoint's run trained with " +
                   Shown(was.learning_rate));
        std::set<std::string> names;
        for (const auto& [name, value] : plan.optimizer_hyperparameters) names.insert(name);
        for (const auto& [name, value] : was.optimizer_hyperparameters) names.insert(name);
        for (const auto& name : names) {
            const auto now_it = plan.optimizer_hyperparameters.find(name);
            const auto was_it = was.optimizer_hyperparameters.find(name);
            const std::string now_value = now_it == plan.optimizer_hyperparameters.end() ? "not set" : Shown(now_it->second);
            const std::string was_value = was_it == was.optimizer_hyperparameters.end() ? "not set" : Shown(was_it->second);
            if (now_value != was_value)
                refuse("the optimizer's " + name + " is " + now_value + "; the checkpoint's run trained with " +
                       was_value);
        }
    }
    // Every loss of a graph with several (TOFIX251 251.15), by its node.
    const size_t losses_now = std::max<size_t>(1, plan.losses.size());
    const size_t losses_was = std::max<size_t>(1, was.losses.size());
    const auto losses_words = [](size_t n) { return std::to_string(n) + (n == 1 ? " loss" : " losses"); };
    if (losses_now != losses_was) {
        refuse("this graph has " + losses_words(losses_now) + "; the checkpoint's run trained with " +
               losses_words(losses_was));
    } else if (losses_now > 1) {
        for (const auto& loss : plan.losses) {
            const auto saved = std::find_if(was.losses.begin(), was.losses.end(),
                                            [&loss](const auto& l) { return l.node_id == loss.node_id; });
            const std::string named = "the loss '" + loss.label + "'";
            if (saved == was.losses.end()) {
                refuse(named + " is not one of the checkpoint's run's losses");
                continue;
            }
            if (loss.name != saved->name)
                refuse(named + " is " + loss.name + "; the checkpoint's run trained with " + saved->name);
            if (loss.weight != saved->weight)
                refuse(named + " has weight " + Shown(loss.weight) + "; the checkpoint's run trained with " +
                       Shown(saved->weight));
            std::set<std::string> keys;
            for (const auto& [key, value] : loss.parameters) keys.insert(key);
            for (const auto& [key, value] : saved->parameters) keys.insert(key);
            keys.erase(kLossWeightParameter);  // named above
            for (const auto& key : keys) {
                const auto now_it = loss.parameters.find(key);
                const auto was_it = saved->parameters.find(key);
                const std::string now_value = now_it == loss.parameters.end() ? "not set" : "'" + now_it->second + "'";
                const std::string was_value =
                    was_it == saved->parameters.end() ? "not set" : "'" + was_it->second + "'";
                if (now_value != was_value)
                    refuse(named + " has " + key + " " + now_value + "; the checkpoint's run trained with " + was_value);
            }
        }
    } else if (plan.loss != was.loss) {
        refuse("the loss is " + plan.loss + "; the checkpoint's run trained with " + was.loss);
    } else {
        std::set<std::string> names;
        for (const auto& [name, value] : plan.loss_parameters) names.insert(name);
        for (const auto& [name, value] : was.loss_parameters) names.insert(name);
        if (plan.loss == "PreferencePairLoss") {
            // A relocated copy is valid only if the verified model payload matches.
            const auto old = was.loss_parameters.find("reference_model_sha256");
            const auto now = plan.loss_parameters.find("reference_model_sha256");
            if (old == was.loss_parameters.end()) {
                // Legacy runs still have to match the original explicit folder.
                names.erase("reference_model_sha256");
            } else if (now != plan.loss_parameters.end() && !old->second.empty() && now->second == old->second) {
                names.erase("reference_checkpoint");
            }
        }
        // The Weight as a number: unset and "1" are the same weight.
        names.erase(kLossWeightParameter);
        const float now_weight = LossWeightOf(plan.loss_parameters).value_or(1.0f);
        const float was_weight = LossWeightOf(was.loss_parameters).value_or(1.0f);
        if (now_weight != was_weight)
            refuse("the loss has weight " + Shown(now_weight) + "; the checkpoint's run trained with " +
                   Shown(was_weight));
        for (const auto& name : names) {
            const auto now_it = plan.loss_parameters.find(name);
            const auto was_it = was.loss_parameters.find(name);
            const std::string now_value = now_it == plan.loss_parameters.end() ? "not set" : "'" + now_it->second + "'";
            const std::string was_value = was_it == was.loss_parameters.end() ? "not set" : "'" + was_it->second + "'";
            if (now_value != was_value)
                refuse("the loss's " + name + " is " + now_value + "; the checkpoint's run trained with " + was_value);
        }
    }
    const auto schedule_name = [](const std::string& name) { return name.empty() ? std::string("none") : name; };
    if (plan.schedule_over_epochs != was.schedule_over_epochs) {
        refuse("the learning rate schedule is " + schedule_name(plan.schedule_over_epochs) +
               "; the checkpoint's run trained with " + schedule_name(was.schedule_over_epochs));
    } else if (plan.epochs != was.epochs) {
        if (!plan.schedule_over_epochs.empty())
            refuse("the learning rate schedule (" + plan.schedule_over_epochs + ") is laid over the run's epochs: this run "
                   "asks for " + std::to_string(plan.epochs) + ", the checkpoint's run planned " +
                   std::to_string(was.epochs));
        else
            out.notes.push_back("this run trains " + std::to_string(plan.epochs) + " epochs; the checkpoint's run planned " +
                                std::to_string(was.epochs));
    }
    // The Data Loader's Stop after: the run may go on past the old limit, but
    // a schedule laid over so many steps ends with them.
    const auto limit = [](int value) { return value > 0 ? std::to_string(value) : std::string("off"); };
    if (plan.stop_after_steps != was.stop_after_steps) {
        const std::string change = "Stop after steps is " + limit(plan.stop_after_steps) +
                                   "; the checkpoint's run trained with " + limit(was.stop_after_steps);
        if (!plan.schedule_over_epochs.empty())
            refuse(change + ", and the learning rate schedule (" + plan.schedule_over_epochs +
                   ") is laid over the run's steps");
        else
            out.notes.push_back(change);
    }
    if (plan.stop_after_minutes != was.stop_after_minutes)
        out.notes.push_back("Stop after minutes is " + limit(plan.stop_after_minutes) +
                            "; the checkpoint's run trained with " + limit(was.stop_after_minutes));
    if (plan.validation_batch_size != was.validation_batch_size)
        out.notes.push_back("the validation batch size changed: a loss that compares the rows of a batch scores its "
                            "validation otherwise than before");
    // The graph last (TOFIX251 251.15 Q11): its fingerprint holds every
    // node's settings, so a changed loss or optimizer setting is named above
    // before "a different graph" (refuse keeps the first reason).
    if (recorded(run.graph_fingerprint) && recorded(saved_identity.graph_fingerprint) &&
        run.graph_fingerprint != saved_identity.graph_fingerprint)
        refuse("the checkpoint belongs to a different graph");
    if (!plan.execution_device.empty() && !was.execution_device.empty() &&
        BackendOf(plan.execution_device) != BackendOf(was.execution_device))
        out.not_exact = "the checkpoint's run trained on " + was.execution_device + ", this run on " +
                        plan.execution_device + " (a device adds float sums in its own order)";
    return out;
}

std::string TrainingBestCheckpointName(int epoch) {
    char name[24];
    std::snprintf(name, sizeof(name), "best-%04d", epoch);
    return name;
}

std::string TrainingResumeCheckpointName(int epoch, int next_batch) {
    char name[40];
    std::snprintf(name, sizeof(name), "resume-%04d-%07d", epoch, next_batch);
    return name;
}

namespace {

constexpr const char* kResumePrefix = "resume-";
constexpr const char* kBestPrefix = "best-";

// A non-negative number of decimal digits, read whole (any width: the names
// pad to 4 and 7 digits, a longer run writes more).
bool ReadCount(const std::string& text, size_t& at, std::int64_t& value) {
    const size_t begin = at;
    value = 0;
    while (at < text.size() && text[at] >= '0' && text[at] <= '9' && at - begin < 18) {
        value = value * 10 + (text[at] - '0');
        ++at;
    }
    return at > begin;
}

// The position a checkpoint's name records: resume-E-B is (E, B), best-E is
// (E, 0). Nothing for any other name (older-..., a user's copy, ...).
std::optional<std::pair<std::int64_t, std::int64_t>> CheckpointNamePosition(const std::string& name,
                                                                            const char* prefix) {
    const std::string start(prefix);
    if (name.rfind(start, 0) != 0) return std::nullopt;
    size_t at = start.size();
    std::int64_t epoch = 0, batch = 0;
    if (!ReadCount(name, at, epoch)) return std::nullopt;
    if (start == kResumePrefix) {
        if (at >= name.size() || name[at] != '-') return std::nullopt;
        ++at;
        if (!ReadCount(name, at, batch)) return std::nullopt;
    }
    if (at != name.size()) return std::nullopt;
    return std::make_pair(epoch, batch);
}

// The run folder's complete checkpoints named `prefix` ("resume-", "best-")
// and a position, oldest first by the numbers in their names (not the text:
// epoch 10000 comes after 9999).
std::vector<fs::path> RunCheckpoints(const fs::path& run_folder, const char* prefix) {
    std::error_code ec;
    std::vector<std::pair<std::pair<std::int64_t, std::int64_t>, fs::path>> found;
    for (const auto& entry : fs::directory_iterator(run_folder, ec)) {
        if (!entry.is_directory()) continue;
        const auto position = CheckpointNamePosition(entry.path().filename().string(), prefix);
        if (position && fs::exists(entry.path() / "manifest.json", ec)) found.emplace_back(*position, entry.path());
    }
    std::sort(found.begin(), found.end());
    std::vector<fs::path> paths;
    paths.reserve(found.size());
    for (auto& [position, path] : found) paths.push_back(std::move(path));
    return paths;
}

}  // namespace

std::optional<fs::path> FindRunCheckpoint(const fs::path& run_folder, RunCheckpoint which) {
    if (which == RunCheckpoint::Best) {
        const auto bests = RunCheckpoints(run_folder, kBestPrefix);
        if (!bests.empty()) return bests.back();
        std::error_code ec;
        if (fs::exists(run_folder / "best" / "metadata.json", ec)) return run_folder / "best";
        return std::nullopt;
    }
    const auto found = RunCheckpoints(run_folder, kResumePrefix);
    if (found.empty()) return std::nullopt;
    return found.back();
}

std::string ReadCheckpointGraph(const fs::path& path, const std::string& run_id) {
    std::string error, graph;
    const auto manifest = LoadCheckpointManifestV2(path, error);
    if (run_id.empty() || !manifest || manifest->run_id != run_id) return {};
    const auto* payload = FindPayload(*manifest, CheckpointPayloadKind::GraphSnapshot);
    if (!payload || payload->byte_size > 64ull * 1024 * 1024 || !ReadTextPayload(path, *payload, graph, error))
        return {};
    return graph;
}

std::vector<fs::path> RunResumeCheckpoints(const fs::path& run_folder) { return RunCheckpoints(run_folder, kResumePrefix); }

fs::path ResolveCheckpointFolder(const fs::path& path) {
    const fs::path folder = path.lexically_normal();
    const fs::path trimmed = folder.filename().empty() ? folder.parent_path() : folder;
    if (IsCheckpointFolder(trimmed)) return trimmed;
    return FindRunCheckpoint(trimmed, RunCheckpoint::Best).value_or(fs::path{});
}

std::optional<CheckpointView> OpenChosenCheckpoint(const fs::path& path, std::string& error) {
    if (path.empty()) {
        error = "Checkpoint path is empty.";
        return std::nullopt;
    }
    std::error_code ec;
    const fs::path chosen = fs::absolute(path, ec);
    if (ec || !fs::is_directory(chosen, ec)) {
        error = "Checkpoint directory was not found: " + PathText(path);
        return std::nullopt;
    }
    const fs::path folder = ResolveCheckpointFolder(chosen);
    if (folder.empty()) {
        error = "Select a checkpoint folder (it holds manifest.json, or metadata.json from an older Engine), or a "
                "training-run folder that has a best checkpoint.";
        return std::nullopt;
    }
    return OpenCheckpoint(folder, error);
}

std::optional<CheckpointSummary> ReadCheckpointSummary(const fs::path& path, std::string& error) {
    error.clear();
    std::error_code ec;
    if (!fs::exists(path / "manifest.json", ec)) {
        // Format 1.0: its metadata.json is all there is to read.
        CheckpointMetadata record;
        if (!ReadFormatOneMetadata(path, record, error)) return std::nullopt;
        CheckpointSummary summary;
        summary.format = 1;
        summary.kind = CheckpointKind::Best;
        summary.run_id = path.parent_path().filename().string();
        summary.completed_epoch = record.epoch;
        summary.val_loss = record.val_loss;
        summary.val_loss_known = record.val_loss != 0.0f;
        summary.saved_at = record.timestamp;
        return summary;
    }
    const auto manifest = LoadCheckpointManifestV2(path, error);
    if (!manifest) return std::nullopt;
    CheckpointSummary summary;
    summary.kind = manifest->kind == "best" ? CheckpointKind::Best : CheckpointKind::Resume;
    summary.run_id = manifest->run_id;
    summary.completed_epoch = manifest->completed_epoch;
    summary.next_batch = manifest->next_batch;
    summary.saved_at = manifest->created_at;
    const auto* runtime_payload = FindPayload(*manifest, CheckpointPayloadKind::RuntimeState);
    std::string text;
    json runtime;
    if (!runtime_payload || !ReadTextPayload(path, *runtime_payload, text, error) ||
        !ParseJson(text, "runtime state", runtime, error)) {
        if (error.empty()) error = "the checkpoint has no runtime state: " + path.string();
        return std::nullopt;
    }
    summary.runtime_schema_version = runtime.contains("runtime_schema_version")
                                         ? CheckpointInt(runtime, "runtime_schema_version")
                                         : 1;
    summary.can_resume = summary.runtime_schema_version == kTrainingRuntimeSchemaVersion &&
                         summary.kind == CheckpointKind::Resume;
    if (summary.runtime_schema_version != kTrainingRuntimeSchemaVersion)
        summary.resume_refusal = OlderRuntimeRefusal(summary.runtime_schema_version);
    else if (summary.kind == CheckpointKind::Best)
        summary.resume_refusal = "a best checkpoint holds the run's best weights, not a place to continue from";
    if (summary.runtime_schema_version == kTrainingRuntimeSchemaVersion) {
        TrainingResumeRuntime record;
        try {
            record = RuntimeFromJson(runtime);
        } catch (const std::exception& e) {
            error = "the checkpoint's runtime state cannot be read: " + std::string(e.what());
            return std::nullopt;
        }
        if (record.best_val_loss_set && summary.kind == CheckpointKind::Best) {
            summary.val_loss = record.best_val_loss;
            summary.val_loss_known = true;
        } else if (!record.val_loss_history.empty()) {
            summary.val_loss = record.val_loss_history.back();
            summary.val_loss_known = std::isfinite(summary.val_loss);
        }
        summary.optimizer_step_count = record.optimizer_step_count;
        summary.training_seconds = record.training_seconds;
        summary.measure = record.measure;
        summary.best_val_measure = record.best_val_measure;
        if (!record.val_measure_history.empty() && std::isfinite(record.val_measure_history.back()))
            summary.last_val_measure = record.val_measure_history.back();
        summary.plan = record.plan;
        summary.graph_fingerprint = manifest->graph_fingerprint;
        // A checkpoint saved before a Data Input's Apply stopped changing
        // the graph's fingerprint: its own graph's, by today's rule.
        if (const auto* graph = FindPayload(*manifest, CheckpointPayloadKind::GraphSnapshot)) {
            std::string graph_json, graph_error;
            if (ReadTextPayload(path, *graph, graph_json, graph_error))
                summary.graph_fingerprint = SavedGraphFingerprint(summary.graph_fingerprint, graph_json);
        }
        summary.best = record.best;
        // The executor's words when it resumes such a checkpoint.
        if (record.model_seed < 0)
            summary.not_exact = "the checkpoint's run recorded no model seed";
        else if (!record.data_order_exact)
            summary.not_exact = "the checkpoint's run did not replay its data order (no DataLoader seed)";
    }
    return summary;
}

std::optional<CheckpointMetadata> LoadWarmStartCheckpoint(const fs::path& checkpoint, IExecutableModel& model,
                                                          const std::string& expected_tokenizer_sha256,
                                                          const TrainingConfiguration& run, std::string& error) {
    error.clear();
    const fs::path folder = ResolveCheckpointFolder(checkpoint);
    if (folder.empty()) {
        error = "checkpoint folder not found: " + checkpoint.string();
        return std::nullopt;
    }
    const auto view = OpenCheckpoint(folder, error);
    if (!view) return std::nullopt;
    return view->WarmStart(model, expected_tokenizer_sha256, run, error);
}

std::optional<CheckpointMetadata> CheckpointView::WarmStart(IExecutableModel& model,
                                                            const std::string& expected_tokenizer_sha256,
                                                            const TrainingConfiguration& run, std::string& error) const {
    error = CheckpointAudioRefusal(Preparation().audio, run);
    if (!error.empty()) return std::nullopt;
    if (!expected_tokenizer_sha256.empty()) {
        // Before the model is touched: a tokenizer mismatch leaves it as it is.
        std::string recorded = Record().tokenizer_sha256;
        std::string origin = Summary().format == 1 ? "metadata.json" : "the checkpoint's tokenizer";
        if (recorded.empty() && Summary().format == 1) {
            recorded = TokenizerFromRunPreviews(Path(), error);
            if (!error.empty()) return std::nullopt;
            origin = "the run's generation previews";
        }
        if (recorded.empty()) {
            error = "the checkpoint records no tokenizer identity, so its token IDs cannot be matched to this run's "
                    "vocabulary";
            return std::nullopt;
        }
        if (recorded != expected_tokenizer_sha256) {
            error = "tokenizer differs: checkpoint " + recorded.substr(0, 12) + "... (" + origin +
                    ") vs training windows " + expected_tokenizer_sha256.substr(0, 12) + "...";
            return std::nullopt;
        }
    }
    // The weights alone: the optimizer, schedule and data order start fresh.
    if (!LoadModel(model, error)) return std::nullopt;
    return Record();
}

void PruneRunCheckpoints(const fs::path& run_folder, int keep_resume) {
    std::error_code ec;
    const auto found = RunCheckpoints(run_folder, kResumePrefix);
    const size_t keep = std::min(found.size(), static_cast<size_t>(std::max(0, keep_resume)));
    for (size_t i = 0; i + keep < found.size(); ++i) fs::remove_all(found[i], ec);
    // The bests the kept resume checkpoints name stay, and the newest.
    std::set<std::string> named;
    for (size_t i = found.size() - keep; i < found.size(); ++i) {
        std::ifstream in(found[i] / kRuntimePath, std::ios::binary);
        const json runtime = json::parse(in, nullptr, false);
        if (runtime.is_object() && runtime.contains("best") && runtime["best"].is_object())
            named.insert(runtime["best"].value("folder", std::string()));
    }
    const auto bests = RunCheckpoints(run_folder, kBestPrefix);
    for (size_t i = 0; i + 1 < bests.size(); ++i) {
        if (!named.count(bests[i].filename().string())) fs::remove_all(bests[i], ec);
    }
}

bool SetCheckpointAside(const fs::path& checkpoint, fs::path& aside, std::string& error) {
    // The name stays a path, and the message takes UTF-8: a name's text in the code page may not exist
    const auto named = [&checkpoint](const std::string& before) {
        return checkpoint.parent_path() / (fs::path(before) += checkpoint.filename());
    };
    std::error_code ec;
    aside = named("older-");
    for (int n = 2; fs::exists(aside, ec); ++n) aside = named("older-" + std::to_string(n) + "-");
    fs::rename(checkpoint, aside, ec);
    if (ec) {
        error = "cannot set " + PathText(checkpoint) + " aside as " + PathText(aside.filename()) + ": " + ec.message();
        return false;
    }
    return true;
}

bool SetAsideLaterCheckpoints(const fs::path& run_folder, int resume_epoch, int resume_next_batch,
                              int completed_epoch, const std::string& named_best, std::vector<fs::path>& set_aside,
                              std::string& error) {
    set_aside.clear();
    std::vector<fs::path> later;
    const std::pair<std::int64_t, std::int64_t> resume_position{resume_epoch, resume_next_batch};
    for (const auto& path : RunCheckpoints(run_folder, kResumePrefix)) {
        if (*CheckpointNamePosition(path.filename().string(), kResumePrefix) > resume_position) later.push_back(path);
    }
    for (const auto& path : RunCheckpoints(run_folder, kBestPrefix)) {
        const std::string name = path.filename().string();
        if (name != named_best && CheckpointNamePosition(name, kBestPrefix)->first > completed_epoch)
            later.push_back(path);
    }
    for (const auto& path : later) {
        fs::path aside;
        if (!SetCheckpointAside(path, aside, error)) return false;
        set_aside.push_back(aside);
    }
    return true;
}

}  // namespace cyxwiz
