// Checkpoint v2 (TOFIX242 2.6b): one format, written by SaveTrainingCheckpoint
// and opened by OpenCheckpoint. Every field round trips: the label policy (a
// renumbered class column gives the same ClassOf, balanced weights), the role
// transform (a target transform), the data split, the plan, the position, the
// seeds, the scheduler and the tokenizer. A resume folder of runtime schema 1
// (written before this format) opens for testing and is refused for resume.
// The scheduler state's JSON keeps a schedule exact (the payload functions it
// replaces were only ever used by tests).

#include "../src/core/arrow_dataset.h"
#include "../src/core/checkpoint_manager.h"
#include "../src/core/checkpoint_manifest.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/executable_model.h"
#include "../src/core/model_builder.h"
#include "../src/core/sha256_digest.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"
#include "route_qualification_test_fixture.h"

#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/scheduler.h>

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << what << std::endl;
    }
}

std::string ReadText(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// A class column holding 1, 2 and 3 (renumbered to classes 0, 1, 2, the
// numbers kept as names), 6 : 3 : 3 rows; the Train part (the first 9) holds
// all three.
std::shared_ptr<cyxwiz::ArrowDataset> MakeDataset() {
    arrow::FloatBuilder x0, x1;
    arrow::Int32Builder label;
    const int32_t labels[] = {1, 2, 3, 1, 1, 2, 3, 1, 1, 2, 3, 1};
    for (int i = 0; i < 12; ++i) {
        (void)x0.Append(static_cast<float>(i % 4) * 0.25f);
        (void)x1.Append(static_cast<float>(labels[i]) * 0.3f);
        (void)label.Append(labels[i]);
    }
    std::shared_ptr<arrow::Array> a0, a1, al;
    (void)x0.Finish(&a0);
    (void)x1.Finish(&a1);
    (void)label.Finish(&al);
    auto schema = arrow::schema(
        {arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()), arrow::field("label", arrow::int32())});
    return std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(schema, {a0, a1, al}, 12), "checkpoint_v2");
}

cyxwiz::TrainingConfiguration MakeConfig(const fs::path& checkpoint_dir) {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.dataset_name = "checkpoint_v2";
    config.input_size = 2;
    config.input_shape = {2};
    config.output_size = 3;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.loss_params["class_weight"] = "balanced";
    config.optimizer_type = gui::NodeType::Adam;
    config.learning_rate = 0.01f;
    config.train_ratio = 0.75f;
    config.val_ratio = 0.25f;
    config.test_ratio = 0.0f;
    config.has_data_split = true;
    config.dataset_roles.policy.shuffle = false;
    config.shuffle = true;
    config.model_seed = 3;
    config.dataloader_seed = 5;
    config.num_workers = 0;
    config.prefetch_factor = 0;
    config.batch_size = 3;
    config.epochs = 2;
    config.log_interval = 0;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.checkpoint_dir = checkpoint_dir.string();
    config.target.required_by_objective = true;
    config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    config.target.primary_column = "label";
    config.dataset_roles.train = {"checkpoint_v2", "label", 1, true};
    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = 3;
    config.layers.push_back(dense);
    return config;
}

// The label policy and role transform alone: renumbered numbers, balanced
// weights, a fitted target transform and Normalize per channel.
void TestPreparationRoundTrip() {
    auto policy = std::make_shared<cyxwiz::LabelPolicy>();
    policy->mode = cyxwiz::LabelMode::ClassIndex;
    policy->column = "grade";
    policy->num_classes = 3;
    policy->classes = {"1", "2", "3"};
    policy->number_classes = {{1.0, 0}, {2.0, 1}, {3.0, 2}};
    policy->train_counts = {6, 3, 3};
    policy->train_missing = 2;
    policy->class_weights = {0.6666667f, 1.3333334f, 1.3333334f};
    cyxwiz::PreparationManifest preparation;
    preparation.label_policy = policy;
    cyxwiz::RoleTransform transform;
    transform.labels = policy;
    transform.form = cyxwiz::TargetForm::Float;
    transform.target_width = 2;
    transform.target_offsets = {10.5, -3.25};
    transform.target_scales = {2.0, 0.125};
    transform.normalize = true;
    transform.norm_mean = 0.5f;
    transform.norm_std = 0.25f;
    transform.channel_mean = {0.485f, 0.456f, 0.406f};
    transform.channel_std = {0.229f, 0.224f, 0.225f};
    transform.excluded_columns = {"id", "weight"};
    transform.token_padding = cyxwiz::TokenPadding{0};
    preparation.role_transform = transform;
    preparation.data_split.known = true;
    preparation.data_split.train = 0.7f;
    preparation.data_split.val = 0.2f;
    preparation.data_split.test = 0.1f;
    preparation.data_split.stratified = true;
    preparation.data_split.seed = 11;
    preparation.data_split.shuffle = false;
    preparation.data_split.excluded_files = {"cat_01.png"};

    std::string error;
    const auto read = cyxwiz::PreparationManifestFromJson(cyxwiz::PreparationManifestJson(preparation), error);
    Check(read.has_value(), "the preparation manifest reads back: " + error);
    if (!read) return;
    const auto& labels = read->label_policy;
    Check(labels && labels->mode == cyxwiz::LabelMode::ClassIndex && labels->column == "grade" &&
              labels->num_classes == 3 && labels->classes == policy->classes &&
              labels->train_counts == policy->train_counts && labels->train_missing == 2,
          "the label policy's mode, column, classes and counts round trip");
    if (labels) {
        Check(labels->ClassOf(1.0) == 0 && labels->ClassOf(2.0) == 1 && labels->ClassOf(3.0) == 2,
              "renumbered numbers 1..3 give the same classes after the round trip");
        bool refused = false;
        try {
            (void)labels->ClassOf(4.0);
        } catch (const std::exception&) {
            refused = true;
        }
        Check(refused, "a number the Train rows did not have is still no class");
        Check(labels->class_weights == policy->class_weights, "the balanced class weights round trip exactly");
    }
    Check(read->role_transform.has_value(), "the role transform reads back");
    if (read->role_transform) {
        const auto& t = *read->role_transform;
        Check(t.labels == labels, "the role transform's labels are the label policy read back");
        Check(t.form == cyxwiz::TargetForm::Float && t.target_width == 2 && t.target_offsets == transform.target_offsets &&
                  t.target_scales == transform.target_scales,
              "the target form, width and target transform round trip");
        Check(t.Target(14.5, 0) == transform.Target(14.5, 0) && t.Target(-3.0, 1) == transform.Target(-3.0, 1),
              "a target read through the round-tripped transform is the same");
        Check(t.normalize && t.norm_mean == 0.5f && t.norm_std == 0.25f && t.channel_mean == transform.channel_mean &&
                  t.channel_std == transform.channel_std,
              "Normalize's values round trip");
        Check(t.excluded_columns == transform.excluded_columns && t.token_padding && t.token_padding->pad_id == 0,
              "the excluded columns and the token pad id round trip");
    }
    const auto& split = read->data_split;
    Check(split.known && split.train == 0.7f && split.val == 0.2f && split.test == 0.1f && split.stratified &&
              split.seed == 11 && !split.shuffle && split.excluded_files == preparation.data_split.excluded_files,
          "the data split round trips");

    // Text classes and a run without a label policy.
    auto texts = std::make_shared<cyxwiz::LabelPolicy>();
    texts->mode = cyxwiz::LabelMode::Binary;
    texts->column = "sentiment";
    texts->num_classes = 2;
    texts->classes = {"negative", "positive"};
    texts->text_classes = {{"negative", 0}, {"positive", 1}};
    cyxwiz::PreparationManifest text_preparation;
    text_preparation.label_policy = texts;
    const auto text_read =
        cyxwiz::PreparationManifestFromJson(cyxwiz::PreparationManifestJson(text_preparation), error);
    Check(text_read && text_read->label_policy && text_read->label_policy->ClassOf(std::string_view("positive")) == 1 &&
              text_read->label_policy->mode == cyxwiz::LabelMode::Binary && !text_read->role_transform &&
              !text_read->data_split.known,
          "text classes round trip; no transform and no split stay absent");
    const auto none = cyxwiz::PreparationManifestFromJson(cyxwiz::PreparationManifestJson({}), error);
    Check(none && !none->label_policy && !none->role_transform, "a run without a class label keeps none");
    std::cout << "PASS: the preparation manifest round trips\n";
}

// scheduler.json keeps a schedule exact; a scheduler set up otherwise refuses it.
void TestSchedulerJson() {
    cyxwiz::SGDOptimizer source_optimizer(0.1);
    cyxwiz::ReduceLROnPlateau source(&source_optimizer, "max", 0.5, 1, 0.05, 0.01);
    source.Step(1, 0.50f);
    source.Step(2, 0.54f);
    source.Step(3, 0.56f);
    source.Step(4, 0.55f);
    source.Step(5, 0.54f);
    cyxwiz::TrainingSchedulerResumeState state;
    std::string error;
    Check(source.ExportState(state.scheduler_state, error), "the plateau scheduler exports: " + error);
    state.completed_epochs = 5;
    state.completed_optimizer_steps = 20;
    const auto read = cyxwiz::SchedulerResumeStateFromJson(cyxwiz::SchedulerResumeStateJson(state), error);
    Check(read && read->completed_epochs == 5 && read->completed_optimizer_steps == 20,
          "the scheduler's cursors round trip: " + error);
    if (!read) return;
    cyxwiz::SGDOptimizer resumed_optimizer(0.1);
    cyxwiz::ReduceLROnPlateau resumed(&resumed_optimizer, "max", 0.5, 1, 0.05, 0.01);
    Check(resumed.ImportState(read->scheduler_state, error), "the plateau scheduler imports its JSON state: " + error);
    Check(resumed.GetLR() == source.GetLR() && resumed.GetBadEpochs() == source.GetBadEpochs(),
          "the learning rate and the plateau counter are the source's");
    source.Step(6, 0.53f);
    resumed.Step(6, 0.53f);
    source.Step(7, 0.52f);
    resumed.Step(7, 0.52f);
    Check(resumed.GetLR() == source.GetLR(), "the schedule continues exactly");
    cyxwiz::SGDOptimizer other_optimizer(0.1);
    cyxwiz::ReduceLROnPlateau other(&other_optimizer, "max", 0.25, 1, 0.05, 0.01);
    Check(!other.ImportState(read->scheduler_state, error) && error.find("configuration does not match") != std::string::npos &&
              other.GetLR() == 0.1,
          "a scheduler set up otherwise refuses the state and stays as it was");
    std::cout << "PASS: scheduler.json keeps a schedule exact\n";
}

// Rewrites a checkpoint's runtime.json in the layout written before runtime
// schema 2 (no version, the scheduler inside it) and publishes its manifest
// again: the folder a resume checkpoint of an older Engine is.
void MakeSchemaOne(const fs::path& folder) {
    const json now = json::parse(ReadText(folder / "runtime.json"));
    json older{{"completed_epoch", now["position"]["completed_epoch"]},
               {"total_epochs", now["plan"]["epochs"]},
               {"optimizer_step_count", now["position"]["optimizer_step"]},
               {"scheduler_step_count", now["position"]["scheduler_step"]},
               {"best_val_loss_set", false},
               {"best_val_loss", 0.0},
               {"epochs_without_improvement", 0},
               {"model_seed", now["rng"]["model_seed"]},
               {"dataloader_seed", now["rng"]["dataloader_seed"]},
               {"data_order_exact", now["data_order_exact"]},
               {"loss_history", now["histories"]["loss"]},
               {"val_loss_history", now["histories"]["val_loss"]}};
    std::ofstream(folder / "runtime.json", std::ios::binary | std::ios::trunc) << older.dump(2);
    std::string error;
    auto manifest = cyxwiz::LoadCheckpointManifestV2(folder, error);
    if (!manifest) return;
    std::vector<cyxwiz::CheckpointPayloadDescriptor> kept;
    for (auto payload : manifest->payloads) {
        if (payload.kind == cyxwiz::CheckpointPayloadKind::PreparationManifest) continue;
        if (payload.kind == cyxwiz::CheckpointPayloadKind::RuntimeState) {
            payload.byte_size = fs::file_size(folder / payload.relative_path);
            (void)cyxwiz::Sha256File(folder / payload.relative_path, payload.sha256, error);
        }
        kept.push_back(payload);
    }
    manifest->payloads = kept;
    manifest->kind = "resume";
    fs::remove(folder / "manifest.json");
    fs::remove(folder / "preparation.json");
    (void)cyxwiz::SaveCheckpointManifestV2Atomic(folder, *manifest, error);
}

// A run's resume checkpoint holds its preparation, plan and position, and
// opens with every payload verified.
void TestRunCheckpoint(const fs::path& work) {
    const auto config = MakeConfig(work / "checkpoints");
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(MakeDataset(), "label"));
    cyxwiz::RunIdentity identity;
    identity.run_id = "checkpoint-v2";
    identity.graph_json = "{\"nodes\": []}";
    identity.dataset_manifest_json = "{}";
    executor.EnableResumeCheckpoints(work / "resume", identity, 5);
    cyxwiz::TrainingMetrics trained;
    executor.Train(2, config.batch_size, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) { trained = m; });
    Check(trained.terminal_status == "completed", "the run trains: " + trained.terminal_status + " " +
                                                      trained.terminal_reason);
    const auto latest = cyxwiz::FindRunCheckpoint(work / "resume", cyxwiz::RunCheckpoint::LatestResume);
    Check(latest.has_value() && latest->filename() == "resume-0003-0000000", "the newest checkpoint is after epoch 2");
    if (!latest) return;

    std::string error;
    const auto view = cyxwiz::OpenCheckpoint(*latest, error);
    Check(view.has_value(), "the checkpoint opens: " + error);
    if (!view) return;
    const auto& summary = view->Summary();
    Check(summary.kind == cyxwiz::CheckpointKind::Resume && summary.runtime_schema_version == 2 &&
              summary.can_resume && summary.completed_epoch == 2 && summary.run_id == "checkpoint-v2",
          "the summary: a resume checkpoint of runtime schema 2 after epoch 2");
    const auto& runtime = view->Runtime();
    Check(runtime.plan.epochs == 2 && runtime.plan.batch_size == 3 && runtime.plan.grad_accum_steps == 1 &&
              !runtime.plan.execution_device.empty(),
          "the plan: 2 epochs of batches of 3 on a named device (" + runtime.plan.execution_device + ")");
    Check(runtime.model_seed == 3 && runtime.dataloader_seed == 5 && !runtime.model_seed_drawn &&
              runtime.data_order_exact,
          "the seeds and the data order");
    Check(runtime.loss_history.size() == 2 && runtime.optimizer_step_count == trained.optimizer_step_count,
          "the histories and the position");
    const auto& preparation = view->Preparation();
    const auto& policy = preparation.label_policy;
    Check(policy && policy->classes == std::vector<std::string>({"1", "2", "3"}) && policy->ClassOf(2.0) == 1 &&
              policy->ClassOf(3.0) == 2,
          "the label policy: the column's 1, 2, 3 are classes 0, 1, 2");
    const auto run_policy = executor.GetLabelPolicy();
    Check(policy && run_policy && policy->class_weights == run_policy->class_weights && policy->class_weights.size() == 3,
          "the balanced class weights are the run's");
    Check(preparation.role_transform && preparation.role_transform->form == cyxwiz::TargetForm::ClassIndex &&
              preparation.role_transform->labels == policy,
          "the role transform: class indices through the run's label policy");
    Check(preparation.data_split.known && preparation.data_split.train == 0.75f && preparation.data_split.val == 0.25f,
          "the data split the run trained with");
    Check(view->Identity().graph_json == identity.graph_json && view->Tokenizer().empty(),
          "the graph snapshot; a table run keeps no tokenizer");

    std::string manifest_error;
    const auto manifest = cyxwiz::LoadCheckpointManifestV2(*latest, manifest_error);
    const auto validation = manifest ? cyxwiz::ValidateCheckpointManifestV2(*manifest) : cyxwiz::CheckpointManifestValidation{};
    std::string missing;
    for (const auto& item : validation.missing_exact_resume_state) missing += " " + item;
    Check(validation.declares_exact_resume_state, "the manifest declares an exact resume (missing:" + missing + ")");
    Check(manifest && manifest->kind == "resume" && manifest->engine_version != manifest->backend_version &&
              manifest->partition_fingerprint != "unrecorded" && !manifest->early_stopping_enabled,
          "the manifest says what is true: its kind, the Engine and backend versions, the partition, early stopping "
          "off");

    // The weights load into the graph's model; the training state into a
    // model and optimizer of the same run.
    auto built = cyxwiz::BuildExecutableFromConfig(config, run_policy.get());
    Check(built.ok() && view->LoadModel(*built.model, error), "the weights load into the graph's model: " + error);
    cyxwiz::TrainingCheckpointState state;
    auto again = cyxwiz::BuildExecutableFromConfig(config, run_policy.get());
    Check(again.ok() && again.optimizer && view->LoadTrainingState(*again.model, *again.optimizer, state, error) &&
              state.runtime.completed_epoch == 2,
          "the training state loads: " + error);

    // A schema-1 resume folder: opens for testing, refused for resume.
    const fs::path older = work / "older" / latest->filename();
    fs::create_directories(older.parent_path());
    fs::copy(*latest, older, fs::copy_options::recursive);
    MakeSchemaOne(older);
    const auto older_view = cyxwiz::OpenCheckpoint(older, error);
    Check(older_view.has_value(), "a schema-1 resume folder opens: " + error);
    if (older_view) {
        Check(!older_view->Summary().can_resume && older_view->Summary().runtime_schema_version == 1 &&
                  older_view->Summary().resume_refusal.find("older Engine") != std::string::npos,
              "a schema-1 resume folder cannot continue a run, and says why: " + older_view->Summary().resume_refusal);
        auto test_model = cyxwiz::BuildExecutableFromConfig(config, run_policy.get());
        Check(test_model.ok() && older_view->LoadModel(*test_model.model, error),
              "a schema-1 resume folder's weights load for testing: " + error);
        auto resume_model = cyxwiz::BuildExecutableFromConfig(config, run_policy.get());
        Check(resume_model.ok() &&
                  !older_view->LoadTrainingState(*resume_model.model, *resume_model.optimizer, state, error) &&
                  error.find("cannot continue a run") != std::string::npos,
              "a schema-1 resume folder is refused for resume: " + error);
    }

    // A changed payload (one byte, the same size) is refused when the folder
    // opens.
    const fs::path tampered = work / "tampered";
    fs::copy(*latest, tampered, fs::copy_options::recursive);
    {
        std::string text = ReadText(tampered / "preparation.json");
        text[text.size() / 2] = text[text.size() / 2] == ' ' ? '	' : ' ';
        std::ofstream(tampered / "preparation.json", std::ios::binary | std::ios::trunc) << text;
    }
    const bool tampered_opens = cyxwiz::OpenCheckpoint(tampered, error).has_value();
    Check(!tampered_opens && error.find("SHA-256") != std::string::npos, "a changed payload is refused: " + error);

    // The kept decision is a sidecar: written and removed beside the
    // immutable manifest.
    Check(cyxwiz::WriteCheckpointDecision(*latest, "{\"threshold\": 0.7}").empty(), "the decision is written");
    const auto with_decision = cyxwiz::OpenCheckpoint(*latest, error);
    Check(with_decision && json::parse(with_decision->Decision()).value("threshold", 0.0) == 0.7,
          "the decision reads back and the checkpoint still opens: " + error);
    Check(cyxwiz::WriteCheckpointDecision(*latest, "").empty() && !fs::exists(*latest / "decision.json"),
          "an empty decision removes the sidecar");
    std::cout << "PASS: a run's checkpoint holds its preparation, plan and position\n";
}

// A checkpoint of format 1.0 (metadata.json) opens read only: its weights
// load for testing, it never resumes, a run folder's best/ is found.
void TestFormatOne(const fs::path& work) {
    const auto config = MakeConfig(work / "format_one_checkpoints");
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    Check(built.ok(), "the model builds: " + built.error_message);
    if (!built.ok()) return;
    {
        cyxwiz::CheckpointManager older((work / "format_one").string());
        cyxwiz::TrainingMetrics metrics;
        metrics.current_epoch = 3;
        metrics.val_loss = 0.75f;
        Check(!older.SaveCheckpoint(*built.model, nullptr, metrics, "best").empty(), "a format 1.0 checkpoint saves");
    }
    const auto best = cyxwiz::FindRunCheckpoint(work / "format_one", cyxwiz::RunCheckpoint::Best);
    Check(best && *best == work / "format_one" / "best", "a run folder's format 1.0 best/ is its best");
    Check(cyxwiz::ResolveCheckpointFolder(work / "format_one") == work / "format_one" / "best",
          "a run folder resolves to its best");
    std::string error;
    const auto view = cyxwiz::OpenCheckpoint(work / "format_one" / "best", error);
    Check(view && view->Summary().format == 1 && view->Summary().kind == cyxwiz::CheckpointKind::Best &&
              view->Summary().completed_epoch == 3 && !view->Summary().can_resume && !view->Preparation().label_policy,
          "format 1.0 opens read only, without a label policy: " + error);
    if (!view) return;
    auto target = cyxwiz::BuildExecutableFromConfig(config);
    Check(target.ok() && view->LoadModel(*target.model, error), "its weights load for testing: " + error);
    const auto summary = cyxwiz::ReadCheckpointSummary(work / "format_one" / "best", error);
    Check(summary && summary->format == 1 && summary->completed_epoch == 3 && summary->val_loss == 0.75f,
          "its summary reads without loading: " + error);
    cyxwiz::TrainingCheckpointState state;
    Check(!view->LoadTrainingState(*target.model, *target.optimizer, state, error) &&
              error.find("format 1.0") != std::string::npos,
          "format 1.0 never continues a run: " + error);
    std::cout << "PASS: format 1.0 opens read only\n";
}

}  // namespace

int main() {
    const fs::path work = fs::temp_directory_path() / "cyxwiz_training_checkpoint";
    fs::remove_all(work);
    fs::create_directories(work);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(work / "debug_runs");
    cyxwiz::test::InstallQualifiedRouteSnapshot();

    TestPreparationRoundTrip();
    TestSchedulerJson();
    TestRunCheckpoint(work);
    TestFormatOne(work);

    fs::remove_all(work);
    if (g_failures > 0) {
        std::cout << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Checkpoint v2 passed\n";
    return 0;
}
