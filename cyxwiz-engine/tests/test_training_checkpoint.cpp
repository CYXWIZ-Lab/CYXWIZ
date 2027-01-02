// Checkpoint v2 (TOFIX242 2.6b): one format, written by SaveTrainingCheckpoint
// and opened by OpenCheckpoint. Every field round trips: the label policy (a
// renumbered class column gives the same ClassOf, balanced weights), the role
// transform (a target transform), the data split, the plan, the position, the
// seeds, the scheduler and the tokenizer. A resume folder of runtime schema 1
// (written before this format) opens for testing and is refused for resume.
// The scheduler state's JSON keeps a schedule exact (the payload functions it
// replaces were only ever used by tests).
//
// The resume checks the plan (2.6f, K4 / K5 / K12, D6-11): a changed batch
// size, data file, learning rate, optimizer, loss setting or (under a
// schedule laid over the epochs) epoch count refuses the resume, naming the
// difference; more epochs at a constant rate continue; another device type
// continues, not exactly.
//
// The best (2.6d, TRN-06 / TRN-20): a checkpoint v2 best-EEEE in the run
// folder, restored whole at the end (the optimizer's moments too); a run
// resumed after its best ends on the first part's best; one step from the
// restored best is PyTorch's after load_state_dict
// (fixtures/best_restore_pytorch.json, reference/generate_best_restore_fixtures.py).
//
// The run folder keeps one timeline: a run resumed from a checkpoint that is
// not the newest sets the later checkpoints aside (older-<name>), writes its
// own and ends on its own best; a best that cannot be saved is said loudly and
// the run keeps comparing with the best it kept. A stop with a checkpoint
// during a generation preview keeps the epoch; one inside a
// gradient-accumulation window finishes the window first. By the clock, a long
// epoch keeps a checkpoint inside it. A save cut short does not block its
// position; names order by their numbers; a run without the crash recorder's
// id still gets a folder of its own.

#include "../src/core/arrow_dataset.h"
#include "oracle/training_oracle_test.h"
#include "../src/core/checkpoint_manifest.h"
#include "../src/core/checkpoint_payload_io.h"
#include "../src/core/debug_run_paths.h"
#include "../src/core/executable_model.h"
#include "../src/core/model_builder.h"
#include "../src/core/fitted_step.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/part_reader.h"
#include "../src/core/sequence_batcher.h"
#include "../src/core/sha256_digest.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_trace_collector.h"
#include "../src/core/studio_live_debug.h"
#include "../src/core/studio_replay_scope.h"
#include "../src/core/crash_run_recorder.h"
#include "format_one_checkpoint_fixture.h"
#include "route_qualification_test_fixture.h"

#include <cyxwiz/optimizers/adam.h>
#include <cyxwiz/optimizers/sgd.h>
#include <cyxwiz/scheduler.h>
#include <cyxwiz/tokenizer.h>

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <utility>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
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
    // The group column the split kept whole: absent from the file without
    // one (the file every earlier run wrote), and read back when set.
    Check(split.group_column.empty() &&
              cyxwiz::PreparationManifestJson(preparation).find("group_column") == std::string::npos,
          "a split without a group column writes no group_column and reads as none");
    auto grouped = preparation;
    grouped.data_split.group_column = "speaker";
    grouped.data_split.stratified = false;
    const auto grouped_read = cyxwiz::PreparationManifestFromJson(cyxwiz::PreparationManifestJson(grouped), error);
    Check(grouped_read && grouped_read->data_split.group_column == "speaker" && !grouped_read->data_split.stratified,
          "a split's group column round trips");

    // Fitted steps with lists of text (a paired speech source's character
    // vocabulary and speakers): read back whole; a step without any writes
    // no "text" (the file every earlier run wrote), and such a file reads.
    cyxwiz::FittedStep characters;
    characters.kind = cyxwiz::kTextCharacters;
    characters.node = "Speech";
    characters.fitted_on = 3;
    characters.state = {{"version", {1.0}}, {"lowercase", {1.0}}};
    characters.text = {{"tokens", {"[PAD]", "[UNK]", "[BOS]", "[EOS]", "a", "\xC3\xA9", " ", "|"}}};
    cyxwiz::FittedStep speakers;
    speakers.kind = cyxwiz::kCategoryValues;
    speakers.node = "speaker";
    speakers.fitted_on = 3;
    speakers.text = {{"values", {"george", "lucas"}}};
    auto fitted = preparation;
    fitted.fitted_steps = {characters, speakers};
    const auto fitted_read = cyxwiz::PreparationManifestFromJson(cyxwiz::PreparationManifestJson(fitted), error);
    Check(fitted_read && fitted_read->fitted_steps.size() == 2 &&
              cyxwiz::CharacterVocabularyOf(fitted_read->fitted_steps[0]).tokens == characters.text.at("tokens") &&
              fitted_read->fitted_steps[1].text == speakers.text,
          "the character vocabulary and the speakers round trip " + error);
    cyxwiz::FittedStep numbers;
    numbers.kind = "audio_bin_statistics";
    numbers.state = {{"mean", {0.5}}};
    const nlohmann::json numbers_json = cyxwiz::FittedStepsToJson({numbers});
    Check(!numbers_json.at(0).contains("text") && cyxwiz::FittedStepsFromJson(numbers_json).at(0).text.empty(),
          "a step without text writes no text and reads as none");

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
    executor.SetRunFolder(work / "resume");
    executor.EnableResumeCheckpoints(identity, 5);
    cyxwiz::TrainingMetrics trained;
    executor.Train(2, config.batch_size, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) { trained = m; });
    Check(trained.terminal_status == "completed", "the run trains: " + trained.terminal_status + " " +
                                                      trained.terminal_reason);
    // Two resume saves: each writes Dense(2,3)'s 9 parameters and Adam's
    // two sets of 9 moments. These host reads belong to checkpoint output.
    const auto trace = cyxwiz::TrainingTraceCollector::Instance().Snapshot();
    uint64_t model_events = 0, model_bytes = 0, optimizer_events = 0, optimizer_bytes = 0;
    uint64_t grouped_events = 0, grouped_bytes = 0, unknown_events = 0;
    for (const auto& group : trace.arrayfire_host_sync_groups) {
        grouped_events += group.event_count;
        grouped_bytes += group.bytes;
        if (group.category == "unknown") unknown_events += group.event_count;
        if (group.operation == "SaveModelPayloadV2") {
            Check(group.category == "checkpoint_output", "model payload has checkpoint attribution");
            model_events += group.event_count;
            model_bytes += group.bytes;
        } else if (group.operation == "SaveOptimizerPayloadV2") {
            Check(group.category == "checkpoint_output", "optimizer payload has checkpoint attribution");
            optimizer_events += group.event_count;
            optimizer_bytes += group.bytes;
        }
    }
    Check(model_events == 4 && model_bytes == 72, "both model checkpoint payloads report exact reads/bytes");
    Check(optimizer_events == 8 && optimizer_bytes == 144,
          "both optimizer checkpoint payloads report exact reads/bytes");
    Check(unknown_events == 0, "checkpoint training has no unattributed host reads");
    Check(grouped_events == trace.arrayfire_host_sync_count && grouped_bytes == trace.arrayfire_host_sync_bytes,
          "checkpoint host-read groups reconcile with run totals");
    const auto latest = cyxwiz::FindRunCheckpoint(work / "resume", cyxwiz::RunCheckpoint::LatestResume);
    Check(latest.has_value() && latest->filename() == "resume-0003-0000000", "the newest checkpoint is after epoch 2");
    if (!latest) return;
    Check(cyxwiz::ReadCheckpointGraph(*latest, identity.run_id) == identity.graph_json &&
              cyxwiz::ReadCheckpointGraph(*latest, "unrelated").empty(),
          "graph-only lookup verifies the run ID");
    const auto graph_only = work / "graph-only";
    fs::create_directories(graph_only);
    for (const auto* file : {"manifest.json", "graph.cyxgraph"})
        fs::copy_file(*latest / file, graph_only / file, fs::copy_options::overwrite_existing);
    Check(cyxwiz::ReadCheckpointGraph(graph_only, identity.run_id) == identity.graph_json,
          "recording lookup skips model and optimizer payloads");
    std::ofstream(graph_only / "graph.cyxgraph", std::ios::app) << ' ';
    Check(cyxwiz::ReadCheckpointGraph(graph_only, identity.run_id).empty(), "damaged graph is rejected");

    std::string error;
    const auto view = cyxwiz::OpenCheckpoint(*latest, error);
    Check(view.has_value(), "the checkpoint opens: " + error);
    if (!view) return;
    const auto& summary = view->Summary();
    Check(summary.kind == cyxwiz::CheckpointKind::Resume && summary.runtime_schema_version == 2 &&
              summary.can_resume && summary.completed_epoch == 2 && summary.run_id == "checkpoint-v2",
          "the summary: a resume checkpoint of runtime schema 2 after epoch 2");
    const auto& runtime = view->Runtime();
    // One loss: runtime.json as before, without the several losses' fields.
    {
        const json written = json::parse(ReadText(*latest / "runtime.json"));
        Check(!written.at("plan").contains("losses") && runtime.plan.losses.empty(),
              "a one-loss runtime.json has no list of losses");
        Check(!written.at("histories").contains("losses") && runtime.loss_histories.empty(),
              "a one-loss runtime.json has no histories per loss");
    }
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
    if (manifest) {
        cyxwiz::CheckpointPreview preview;
        std::string problem;
        const bool inspected = cyxwiz::ReadCheckpointPreview(*latest, *manifest, preview, problem);
        Check(inspected && preview.step == view->Runtime().optimizer_step_count && !preview.model.empty(),
              "checkpoint inspection agrees with the saved runtime: " + problem);
        for (const auto& [key, slice] : preview.model)
            Check(!slice.values.empty() && slice.values.size() <= 8, "bounded model preview for " + key);
        for (const auto& [key, slice] : preview.state)
            Check(slice.values.size() <= 8, "bounded optimizer preview for " + key);
        for (const auto& [key, slice] : preview.model) {
            cyxwiz::CheckpointPreview page;
            Check(cyxwiz::ReadCheckpointPreview(*latest, *manifest, page, problem, key, slice.elements-1) &&
                  page.model.at(key).values.size() == 1 && page.model.at(key).start == slice.elements-1,
                  "read final parameter scalar");
            Check(!cyxwiz::ReadCheckpointPreview(*latest, *manifest, page, problem, key, slice.elements),
                  "reject one-past-end page");
        }
        auto wrong = *manifest;
        ++wrong.optimizer_step;
        Check(!cyxwiz::ReadCheckpointPreview(*latest, wrong, preview, problem),
              "reject optimizer step mismatch");
    }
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
    Check(cyxwiz::test::WriteFormatOneCheckpoint(work / "format_one" / "best", built.model->GetParameters(),
                                                 {{"epoch", 3}, {"val_loss", 0.75}}),
          "a format 1.0 checkpoint is written as an older Engine wrote it");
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

// Labels the features cannot predict (a fixed LCG): the validation loss is
// lowest early, and early stopping (patience 2) ends the run.
std::shared_ptr<cyxwiz::ArrowDataset> MakeNoiseDataset() {
    arrow::FloatBuilder x0, x1;
    arrow::Int32Builder label;
    uint32_t state = 12345u;
    const auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    for (int i = 0; i < 48; ++i) {
        (void)x0.Append(static_cast<float>(next() % 1000) / 1000.0f);
        (void)x1.Append(static_cast<float>(next() % 1000) / 1000.0f);
        (void)label.Append(static_cast<int32_t>(next() % 2));
    }
    std::shared_ptr<arrow::Array> a0, a1, al;
    (void)x0.Finish(&a0);
    (void)x1.Finish(&a1);
    (void)label.Finish(&al);
    auto schema = arrow::schema(
        {arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()), arrow::field("label", arrow::int32())});
    return std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(schema, {a0, a1, al}, 48), "checkpoint_noise");
}

cyxwiz::TrainingConfiguration MakeNoiseConfig() {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.dataset_name = "checkpoint_noise";
    config.input_size = 2;
    config.input_shape = {2};
    config.output_size = 2;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::Adam;
    config.learning_rate = 0.05f;
    config.train_ratio = 0.75f;
    config.val_ratio = 0.25f;
    config.test_ratio = 0.0f;
    config.has_data_split = true;
    config.dataset_roles.policy.shuffle = false;
    config.shuffle = true;
    config.model_seed = 9;
    config.dataloader_seed = 4;
    config.num_workers = 0;
    config.prefetch_factor = 0;
    config.batch_size = 6;
    config.epochs = 40;
    config.log_interval = 0;
    config.save_best_checkpoint = true;
    config.early_stopping_patience = 2;
    config.target.required_by_objective = true;
    config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    config.target.primary_column = "label";
    config.dataset_roles.train = {"checkpoint_noise", "label", 1, true};
    cyxwiz::CompiledLayer hidden;
    hidden.type = gui::NodeType::Dense;
    hidden.units = 16;
    config.layers.push_back(hidden);
    cyxwiz::CompiledLayer relu;
    relu.type = gui::NodeType::ReLU;
    config.layers.push_back(relu);
    cyxwiz::CompiledLayer out;
    out.type = gui::NodeType::Dense;
    out.units = 2;
    config.layers.push_back(out);
    return config;
}

// The same shape, type and bytes (the optimizer's step counts are not floats).
bool SameTensor(const cyxwiz::Tensor& a, const cyxwiz::Tensor& b) {
    if (a.Shape() != b.Shape() || a.GetDataType() != b.GetDataType()) return false;
    const auto type = a.GetDataType();
    const size_t width = type == cyxwiz::DataType::Float64 || type == cyxwiz::DataType::Int64 ? 8
                         : type == cyxwiz::DataType::UInt8                                     ? 1
                                                                                               : 4;
    return std::memcmp(a.ReadData(), b.ReadData(), a.NumElements() * width) == 0;
}

std::map<std::string, std::vector<float>> Values(const std::map<std::string, cyxwiz::Tensor>& tensors) {
    std::map<std::string, std::vector<float>> out;
    for (const auto& [name, tensor] : tensors) {
        const float* data = tensor.ReadData<float>();
        out[name] = std::vector<float>(data, data + tensor.NumElements());
    }
    return out;
}

// TRN-06 / TRN-20 (2.6d): the best epoch is a checkpoint v2 in the run folder.
// The run restores it whole at the end (the optimizer's moments too), and a
// run resumed after its best epoch ends on that best, as the run that was
// never interrupted does.
void TestBestAcrossResume(const fs::path& work) {
    const auto config = MakeNoiseConfig();
    const auto dataset = MakeNoiseDataset();
    // Never interrupted.
    cyxwiz::TrainingExecutor straight(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    straight.SetRunFolder(work / "straight");
    straight.EnableResumeCheckpoints({"straight"}, 100);
    cyxwiz::TrainingMetrics c;
    straight.Train(config.epochs, config.batch_size, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) { c = m; });
    const int best_epoch = c.restored_checkpoint_epoch;
    Check(c.terminal_status == "early_stopped" && best_epoch >= 1 && c.last_executed_epoch == best_epoch + 2,
          "the straight run stops early two epochs after its best (best " + std::to_string(best_epoch) + ", last " +
              std::to_string(c.last_executed_epoch) + ", " + c.terminal_status + ")");
    if (best_epoch < 1) return;
    const auto best_name = cyxwiz::TrainingBestCheckpointName(best_epoch);
    Check(fs::exists(work / "straight" / best_name / "manifest.json") &&
              c.checkpoint_used == (work / "straight" / best_name).string(),
          "the best is a checkpoint v2 in the run folder: " + c.checkpoint_used);
    const auto straight_weights = Values(straight.GetModel()->GetParameters());

    // After the restore the optimizer is the best epoch's (its moments and
    // steps), not the last epoch's.
    cyxwiz::OptimizerState restored_optimizer, saved_optimizer;
    std::string error;
    Check(straight.GetOptimizer()->ExportState(restored_optimizer, error), "the restored optimizer exports: " + error);
    const auto best = cyxwiz::OpenCheckpoint(work / "straight" / best_name, error);
    auto fresh = cyxwiz::BuildExecutableFromConfig(config, straight.GetLabelPolicy().get());
    cyxwiz::TrainingCheckpointState best_state;
    Check(best && fresh.ok() && best->LoadTrainingState(*fresh.model, *fresh.optimizer, best_state, error) &&
              fresh.optimizer->ExportState(saved_optimizer, error),
          "the best checkpoint's optimizer loads: " + error);
    bool same_moments = restored_optimizer.step_count == saved_optimizer.step_count &&
                        restored_optimizer.tensors.size() == saved_optimizer.tensors.size() &&
                        !saved_optimizer.tensors.empty();
    for (const auto& [name, tensor] : saved_optimizer.tensors) {
        const auto it = restored_optimizer.tensors.find(name);
        same_moments = same_moments && it != restored_optimizer.tensors.end() && SameTensor(it->second, tensor);
    }
    Check(same_moments, "after the restore the optimizer's moments and steps are those saved at the best epoch (" +
                            std::to_string(restored_optimizer.step_count) + " vs " +
                            std::to_string(saved_optimizer.step_count) + " steps)");

    // Interrupted after the epoch past the best, then resumed: the resumed
    // run finds the first part's best in its run folder and ends on it.
    {
        cyxwiz::TrainingExecutor first(config, cyxwiz::RunBatchers::Table(dataset, "label"));
        first.SetRunFolder(work / "split");
        first.EnableResumeCheckpoints({"split"}, 100);
        first.Train(best_epoch + 1, config.batch_size, nullptr, nullptr, nullptr);
    }
    cyxwiz::TrainingExecutor resumed(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    resumed.EnableResumeCheckpoints({"split"}, 100);
    resumed.SetResumeFrom(work / "split" / cyxwiz::TrainingResumeCheckpointName(best_epoch + 2, 0));
    cyxwiz::TrainingMetrics b;
    resumed.Train(config.epochs, config.batch_size, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) { b = m; });
    Check(b.terminal_status == "early_stopped" && b.restored_checkpoint_epoch == best_epoch,
          "the resumed run restores the first part's best, epoch " + std::to_string(best_epoch) + " (restored " +
              std::to_string(b.restored_checkpoint_epoch) + ", " + b.terminal_status + ": " + b.terminal_reason + ")");
    Check(resumed.GetModel() && Values(resumed.GetModel()->GetParameters()) == straight_weights,
          "the resumed run's final weights are the straight run's, bit for bit");

    // A resume checkpoint whose best is gone refuses to continue the run.
    fs::remove_all(work / "split" / best_name);
    cyxwiz::TrainingExecutor orphan(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    orphan.SetResumeFrom(work / "split" / cyxwiz::TrainingResumeCheckpointName(best_epoch + 2, 0));
    cyxwiz::TrainingMetrics o;
    orphan.Train(config.epochs, config.batch_size, nullptr, nullptr, nullptr);
    o = orphan.GetMetrics();
    Check(o.terminal_status == "failed" && o.terminal_reason.find(best_name + " is missing") != std::string::npos,
          "a resume checkpoint whose best is missing is refused, naming it: " + o.terminal_reason);
    std::cout << "PASS: the best is restored whole and survives a resume\n";
}

// PyTorch (2.6d): save the model's and the optimizer's state_dict at the best
// step, train on, load_state_dict both and take one more step. The Engine does
// the same through a best checkpoint (SaveTrainingCheckpoint, then
// OpenCheckpoint and LoadTrainingState into a new model and optimizer): the
// parameters after that step and the optimizer's state at the best step are
// torch's, within the optimizer fixture's float32 tolerance.
void TestBestRestoreAgainstPyTorch(const fs::path& work, const fs::path& fixture_path) {
    std::ifstream in(fixture_path);
    Check(in.good(), "best_restore_pytorch.json is readable: " + fixture_path.string());
    if (!in.good()) return;
    const json fixture = json::parse(in);
    const double atol = fixture.at("tolerance").at("atol").get<double>();
    const double rtol = fixture.at("tolerance").at("rtol").get<double>();
    const int steps = fixture.at("steps").get<int>();
    // A Linear(4, 3): its weight (12 values) and bias (3) are the fixture's
    // weight and bias, element for element (the optimizers are element-wise).
    const auto make_model = [] {
        auto layers = std::make_shared<cyxwiz::SequentialModel>();
        layers->Add<cyxwiz::LinearModule>(4, 3);
        return std::make_shared<cyxwiz::SequentialExecutableModel>(layers);
    };
    const auto fixture_name = [](const std::string& engine_name) {
        return engine_name.size() >= 4 && engine_name.compare(engine_name.size() - 4, 4, "bias") == 0 ? "bias"
                                                                                                    : "weight";
    };
    const auto tensors_of = [&](cyxwiz::IExecutableModel& model, const json& values) {
        std::map<std::string, cyxwiz::Tensor> out;
        for (const auto& [name, tensor] : model.GetParameters()) {
            const auto v = values.at(fixture_name(name)).get<std::vector<float>>();
            Check(v.size() == tensor.NumElements(), name + " has the fixture's size");
            out[name] = cyxwiz::Tensor(tensor.Shape(), v.data(), cyxwiz::DataType::Float32);
        }
        return out;
    };
    const auto excess = [&](const std::vector<float>& actual, const std::vector<float>& expected) {
        double worst = 0.0;
        for (size_t i = 0; i < expected.size() && i < actual.size(); ++i)
            worst = std::max(worst, std::abs(double(actual[i]) - expected[i]) / (atol + rtol * std::abs(expected[i])));
        return actual.size() == expected.size() ? worst : 1e300;
    };
    for (const auto& c : fixture.at("cases")) {
        const std::string name = c.at("name").get<std::string>();
        const auto& h = c.at("hyperparameters");
        const auto make_optimizer = [&]() -> std::unique_ptr<cyxwiz::Optimizer> {
            if (name == "adam")
                return std::make_unique<cyxwiz::AdamOptimizer>(h.at("learning_rate").get<double>(), h.at("beta1").get<double>(),
                                                               h.at("beta2").get<double>(), h.at("epsilon").get<double>());
            return std::make_unique<cyxwiz::SGDOptimizer>(h.at("learning_rate").get<double>(), h.at("momentum").get<double>());
        };
        auto model = make_model();
        model->SetParameters(tensors_of(*model, fixture.at("initial_parameters")));
        auto optimizer = make_optimizer();
        const fs::path best = work / ("pytorch_" + name) / cyxwiz::TrainingBestCheckpointName(c.at("best_step").get<int>());
        std::string error;
        for (int step = 1; step <= steps; ++step) {
            auto parameters = model->GetParameters();
            optimizer->ZeroGrad();
            optimizer->Step(parameters, tensors_of(*model, fixture.at("gradients").at(step - 1)));
            model->SetParameters(parameters);
            if (step == c.at("best_step").get<int>()) {
                cyxwiz::TrainingCheckpointState state;
                state.identity.run_id = "pytorch-" + name;
                state.runtime.completed_epoch = step;
                Check(cyxwiz::SaveTrainingCheckpoint(best, cyxwiz::CheckpointKind::Best, *model, *optimizer, state, error),
                      name + ": the best checkpoint saves: " + error);
            }
        }
        double last_worst = 0.0;
        for (const auto& [pname, tensor] : model->GetParameters())
            last_worst = std::max(last_worst, excess(Values({{pname, tensor}}).begin()->second,
                                                     c.at("last_parameters").at(fixture_name(pname)).get<std::vector<float>>()));
        Check(last_worst <= 1.0, name + ": the run to the last step is torch's (" + std::to_string(last_worst) + " tolerances)");

        // The restore into a new model and optimizer of the same run, then one more step.
        auto restored = make_model();
        auto restored_optimizer = make_optimizer();
        cyxwiz::TrainingCheckpointState state;
        const auto view = cyxwiz::OpenCheckpoint(best, error);
        Check(view && view->LoadTrainingState(*restored, *restored_optimizer, state, error),
              name + ": the best checkpoint restores: " + error);
        cyxwiz::OptimizerState exported;
        Check(restored_optimizer->ExportState(exported, error), name + ": the restored optimizer exports: " + error);
        double state_worst = 0.0;
        for (const auto& [pname, tensor] : restored->GetParameters()) {
            const auto& expected = c.at("best_state").at(fixture_name(pname));
            for (const auto& [torch_key, engine_key] :
                 std::vector<std::pair<std::string, std::string>>{{"exp_avg", "first_moment/"},
                                                                  {"exp_avg_sq", "second_moment/"},
                                                                  {"momentum_buffer", "velocity/"}}) {
                if (!expected.contains(torch_key)) continue;
                const auto it = exported.tensors.find(engine_key + pname);
                state_worst = std::max(state_worst, it == exported.tensors.end()
                                                        ? 1e300
                                                        : excess(Values({{pname, it->second}}).begin()->second,
                                                                 expected.at(torch_key).get<std::vector<float>>()));
            }
        }
        Check(state_worst <= 1.0, name + ": the restored optimizer state is torch's at the best step (" +
                                      std::to_string(state_worst) + " tolerances)");
        auto parameters = restored->GetParameters();
        restored_optimizer->ZeroGrad();
        restored_optimizer->Step(parameters, tensors_of(*restored, fixture.at("extra_gradients")));
        restored->SetParameters(parameters);
        double worst = 0.0;
        for (const auto& [pname, tensor] : restored->GetParameters())
            worst = std::max(worst, excess(Values({{pname, tensor}}).begin()->second,
                                           c.at("after_restore_step").at(fixture_name(pname)).get<std::vector<float>>()));
        Check(worst <= 1.0, name + ": one step from the restored best is torch's after load_state_dict (" +
                                std::to_string(worst) + " tolerances)");
        std::printf("  %-14s last %.3g, state at best %.3g, step after restore %.3g tolerances\n", name.c_str(),
                    last_worst, state_worst, worst);
    }
    std::cout << "PASS: a restored best continues as PyTorch's load_state_dict does\n";
}

// A paused run stopped with a checkpoint keeps the batch it paused on (the
// GUI's Pause, then Stop and keep a checkpoint): the stop ends the wait for
// the pause, and that end saves the checkpoint as a stop between batches
// does. Before, it ended the epoch with nothing saved. Paused inside a
// gradient-accumulation window, it finishes the window first.
void TestStopWhilePaused(const fs::path& work, int accumulation, int kept_at) {
    auto config = MakeNoiseConfig();
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.grad_accum_steps = accumulation;
    const auto dataset = MakeNoiseDataset();
    const fs::path folder = work / ("paused_" + std::to_string(accumulation));
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    executor.SetRunFolder(folder);
    executor.EnableResumeCheckpoints({"paused"}, 100);
    std::thread stopper;
    executor.Train(3, config.batch_size, [&](int epoch, int batch, int, float, float) {
        if (epoch != 2 || batch != 2 || stopper.joinable()) return;
        executor.Pause();
        stopper = std::thread([&executor] {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            executor.StopWithCheckpoint();
        });
    });
    if (stopper.joinable()) stopper.join();
    const auto m = executor.GetMetrics();
    const fs::path checkpoint = folder / cyxwiz::TrainingResumeCheckpointName(2, kept_at);
    Check(m.terminal_status == "cancelled" && fs::exists(checkpoint / "manifest.json"),
          "a run paused at epoch 2's batch 2 and stopped with a checkpoint keeps " + checkpoint.filename().string() +
              " (" + m.terminal_status + ", last checkpoint '" +
              fs::path(m.last_resume_checkpoint).filename().string() + "')");
}

// A run held inside a batch by a Studio Debugger breakpoint and stopped with
// a checkpoint trains that batch to its end and keeps it. Before, the stop
// dropped the batch and left the epoch with nothing saved (a plain Stop still
// drops it: test_training_executor_arrow_parquet).
void TestStopAtABreakpoint(const fs::path& work) {
    for (const bool backward : {false, true}) {
        auto config = MakeNoiseConfig();
        config.save_best_checkpoint = false;
        config.early_stopping_patience = 0;
        for (size_t i = 0; i < config.layers.size(); ++i) config.layers[i].node_id = 10 * (static_cast<int>(i) + 1);
        cyxwiz::LiveMarker marker;
        marker.watches = {{30, 2, backward, {0, 1.0f, true}}};  // the last layer, at its first call
        const auto live = std::make_shared<cyxwiz::StudioLiveDebug>(marker);
        const fs::path folder = work / (backward ? "breakpoint_backward" : "breakpoint_forward");
        cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(MakeNoiseDataset(), "label"));
        executor.SetRunFolder(folder);
        executor.EnableResumeCheckpoints({"breakpoint"}, 100);
        executor.SetStudioDebug({}, live);
        std::atomic<bool> done{false}, held{false};
        std::thread controls([&] {
            for (; !done; std::this_thread::sleep_for(std::chrono::milliseconds(1))) {
                if (!live->Read().paused) continue;
                held = true;
                executor.StopWithCheckpoint();
                return;
            }
        });
        try {
            executor.Train(3, config.batch_size, nullptr, nullptr, nullptr);
        } catch (...) {
            done = true;
            controls.join();
            throw;
        }
        done = true;
        controls.join();
        const auto m = executor.GetMetrics();
        const fs::path checkpoint = folder / cyxwiz::TrainingResumeCheckpointName(1, 1);
        Check(held && m.terminal_status == "cancelled" && m.optimizer_step_count == 1 &&
                  fs::exists(checkpoint / "manifest.json"),
              std::string("a run stopped with a checkpoint at a ") + (backward ? "backward" : "forward") +
                  " breakpoint keeps its batch (held " + (held ? "yes" : "no") + ", " + m.terminal_status + ", steps " +
                  std::to_string(m.optimizer_step_count) + ", last checkpoint '" +
                  fs::path(m.last_resume_checkpoint).filename().string() + "')");
    }
}

// The resume checks the plan (TOFIX242 2.6f). A first part trains 2 epochs of
// the noise run (its identity names a data file); each case resumes its
// epoch-end checkpoint with one thing changed.
void TestResumePlan(const fs::path& work) {
    auto config = MakeNoiseConfig();
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    const auto dataset = MakeNoiseDataset();
    const fs::path data_file = work / "plan_rows.csv";
    std::ofstream(data_file, std::ios::binary) << "x0,x1,label\n0.25,0.5,1\n";
    const auto identity = [&]() {
        cyxwiz::RunIdentity id;
        id.run_id = "plan";
        id.dataset_manifest_json = cyxwiz::DataFilesManifestJson({{"rows", data_file.string()}});
        return id;
    };
    const auto train = [&](const cyxwiz::TrainingConfiguration& c, int epochs, const fs::path& folder,
                           const fs::path& from) {
        cyxwiz::TrainingExecutor executor(c, cyxwiz::RunBatchers::Table(dataset, "label"));
        if (from.empty()) executor.SetRunFolder(folder);
        else executor.SetResumeFrom(from);
        executor.EnableResumeCheckpoints(identity(), 100);
        try {
            executor.Train(epochs, c.batch_size, nullptr, nullptr, nullptr);
        } catch (const std::exception&) {
            // A run that fails records why (GetMetrics)
        }
        return executor.GetMetrics();
    };
    const auto first = train(config, 2, work / "plan", {});
    const fs::path checkpoint = work / "plan" / cyxwiz::TrainingResumeCheckpointName(3, 0);
    Check(first.terminal_status == "completed" && fs::exists(checkpoint / "manifest.json"),
          "the plan run's first part completes with its epoch-end checkpoint");
    const auto refused = [&](const cyxwiz::TrainingConfiguration& c, int epochs, const std::string& phrase,
                             const std::string& what) {
        const auto m = train(c, epochs, {}, checkpoint);
        Check(m.terminal_status == "failed" && m.terminal_reason.find(phrase) != std::string::npos,
              what + " refuses the resume, naming it (" + m.terminal_status + ": " + m.terminal_reason + ")");
    };
    {
        auto changed = config;
        changed.batch_size = 12;
        refused(changed, 3, "the batch size is 12; the checkpoint's run trained with 6", "a changed batch size");
    }
    {
        auto changed = config;
        changed.learning_rate = 0.02f;
        refused(changed, 3, "the learning rate is 0.02; the checkpoint's run trained with 0.05",
                "a changed learning rate");
    }
    {
        auto changed = config;
        changed.optimizer_type = gui::NodeType::SGD;
        refused(changed, 3, "the optimizer is SGD; the checkpoint's run trained with Adam", "another optimizer");
    }
    {
        auto changed = config;
        changed.loss_params["class_weight"] = "balanced";
        refused(changed, 3, "the loss's class_weight is 'balanced'; the checkpoint's run trained with not set",
                "a changed loss setting");
    }
    {
        auto changed = config;
        changed.loss_params["loss_weight"] = "0.5";
        refused(changed, 3, "the loss has weight 0.5; the checkpoint's run trained with 1", "a changed loss weight");
    }
    // The weight left out and "1" are the same weight.
    {
        auto same = config;
        same.loss_params["loss_weight"] = "1";
        const auto m = train(same, 3, {}, checkpoint);
        Check(m.terminal_status == "completed" && m.resume_exact,
              "a loss weight of 1 continues a run that set none (" + m.terminal_status + ": " + m.terminal_reason + ")");
    }
    // More epochs at a constant learning rate: it continues, with a note.
    {
        const auto m = train(config, 3, {}, checkpoint);
        Check(m.terminal_status == "completed" && m.last_executed_epoch == 3 && m.resume_exact,
              "more epochs at a constant learning rate continue the run exactly (" + m.terminal_status + ", epoch " +
                  std::to_string(m.last_executed_epoch) + ")");
    }
    // A schedule laid over the epochs: a new epoch count would change it.
    {
        auto cycled = config;
        cycled.lr_schedule = "one_cycle";
        cycled.warmup_ratio = 0.3f;
        cyxwiz::TrainingExecutor part(cycled, cyxwiz::RunBatchers::Table(dataset, "label"));
        part.SetRunFolder(work / "plan_cycle");
        part.EnableResumeCheckpoints(identity(), 100);
        part.Train(2, cycled.batch_size, nullptr, nullptr, nullptr);
        cyxwiz::TrainingExecutor longer(cycled, cyxwiz::RunBatchers::Table(dataset, "label"));
        longer.SetResumeFrom(work / "plan_cycle" / cyxwiz::TrainingResumeCheckpointName(3, 0));
        longer.EnableResumeCheckpoints(identity(), 100);
        try {
            longer.Train(3, cycled.batch_size, nullptr, nullptr, nullptr);
        } catch (const std::exception&) {
            // A run that fails records why (GetMetrics)
        }
        const auto m = longer.GetMetrics();
        Check(m.terminal_status == "failed" &&
                  m.terminal_reason.find("the learning rate schedule (one_cycle) is laid over the run's epochs: this "
                                         "run asks for 3, the checkpoint's run planned 2") != std::string::npos,
              "more epochs under a one-cycle schedule refuse the resume, naming it (" + m.terminal_status + ": " +
                  m.terminal_reason + ")");
    }
    // The data file rewritten since the checkpoint.
    std::ofstream(data_file, std::ios::binary | std::ios::app) << "0.75,0.5,0\n";
    refused(config, 3, "plan_rows.csv changed since the checkpoint", "a data file rewritten since the checkpoint");

    // A file a node fetched is known by its verified SHA-256: fetched again
    // (a new modification time) with the same content it is the same file;
    // other content is not. A file known by its time alone is refused once
    // rewritten, even with the same bytes.
    {
        const std::string rows = data_file.string();
        cyxwiz::RunIdentity saved_by_content, saved_by_time, now;
        saved_by_content.dataset_manifest_json = cyxwiz::DataFilesManifestJson({{"rows", rows}}, {{"rows", "ab12"}});
        saved_by_time.dataset_manifest_json = cyxwiz::DataFilesManifestJson({{"rows", rows}});
        fs::last_write_time(data_file, fs::last_write_time(data_file) + std::chrono::seconds(2));
        const cyxwiz::TrainingRunPlan plan;
        now.dataset_manifest_json = cyxwiz::DataFilesManifestJson({{"rows", rows}}, {{"rows", "ab12"}});
        const auto fetched_again = cyxwiz::CheckResumePlan(saved_by_content, plan, now, plan);
        now.dataset_manifest_json = cyxwiz::DataFilesManifestJson({{"rows", rows}}, {{"rows", "cd34"}});
        const auto other_content = cyxwiz::CheckResumePlan(saved_by_content, plan, now, plan);
        now.dataset_manifest_json = cyxwiz::DataFilesManifestJson({{"rows", rows}});
        const auto touched = cyxwiz::CheckResumePlan(saved_by_time, plan, now, plan);
        Check(fetched_again.refusal.empty() &&
                  other_content.refusal.find("holds other content than the checkpoint's run read") != std::string::npos &&
                  touched.refusal.find("was rewritten since the checkpoint") != std::string::npos,
              "a fetched file is compared by its SHA-256, any other by its modification time (" +
                  fetched_again.refusal + " | " + other_content.refusal + " | " + touched.refusal + ")");
    }
    // A folder of recordings or images is known by the files read from it: its
    // own size and time do not tell that one was written again.
    {
        const std::string folder = data_file.parent_path().string();
        cyxwiz::RunIdentity saved, now;
        const std::string bare = cyxwiz::DataFilesManifestJson({{"clips", folder}});
        saved.dataset_manifest_json = cyxwiz::WithFolderFingerprints(bare, {{"clips", "ab12"}});
        const cyxwiz::TrainingRunPlan plan;
        now.dataset_manifest_json = saved.dataset_manifest_json;
        const auto same = cyxwiz::CheckResumePlan(saved, plan, now, plan);
        now.dataset_manifest_json = cyxwiz::WithFolderFingerprints(bare, {{"clips", "cd34"}});
        const auto other = cyxwiz::CheckResumePlan(saved, plan, now, plan);
        Check(same.refusal.empty() && other.refusal.find("are not those the checkpoint's run read") != std::string::npos,
              "a folder is compared by its files (" + same.refusal + " | " + other.refusal + ")");
        // A table that names them is compared as the file it is, too.
        const std::string table = data_file.string();
        const auto named = [&table] { return cyxwiz::WithFolderFingerprints(cyxwiz::DataFilesManifestJson({{"clips", table}}), {{"clips", "ab12"}}); };
        cyxwiz::RunIdentity saved_table, table_now;
        saved_table.dataset_manifest_json = table_now.dataset_manifest_json = named();
        const auto untouched = cyxwiz::CheckResumePlan(saved_table, plan, table_now, plan);
        fs::last_write_time(data_file, fs::last_write_time(data_file) + std::chrono::seconds(2));
        table_now.dataset_manifest_json = named();
        const auto rewritten = cyxwiz::CheckResumePlan(saved_table, plan, table_now, plan);
        Check(untouched.refusal.empty() && rewritten.refusal.find("was rewritten since the checkpoint") != std::string::npos,
              "a table whose cells name files is compared by both (" + untouched.refusal + " | " + rewritten.refusal + ")");
        // What an Engine before folder fingerprints saved: no record at all
        // (the folder was the run's only data), the other inputs' files
        // without the folder, or the Data Input's file path in its place.
        const std::string rows = data_file.string();
        now.dataset_manifest_json = cyxwiz::WithFolderFingerprints(
            cyxwiz::DataFilesManifestJson({{"clips", folder}, {"labels", rows}}), {{"clips", "cd34"}});
        for (const auto& [shape, older] : std::vector<std::pair<std::string, std::string>>{
                 {"no record", ""},
                 {"the other files only", cyxwiz::DataFilesManifestJson({{"labels", rows}})},
                 {"a file path for the folder", cyxwiz::DataFilesManifestJson({{"clips", rows}, {"labels", rows}})}}) {
            saved.dataset_manifest_json = older;
            const auto older_refusal = cyxwiz::CheckResumePlan(saved, plan, now, plan);
            Check(older_refusal.refusal.find("an older Engine saved the checkpoint and did not record which files its run "
                                             "read from the folder " + folder) != std::string::npos &&
                      older_refusal.refusal.find("start the run again") != std::string::npos,
                  "a checkpoint from before folder fingerprints (" + shape + ") says so: " + older_refusal.refusal);
        }
    }
    // Another device type continues, not exactly; another device of the same
    // type is the same arithmetic.
    cyxwiz::RunIdentity none;
    cyxwiz::TrainingRunPlan on_gpu, on_cpu, on_second_gpu;
    on_gpu.execution_device = "arrayfire_cuda:0";
    on_cpu.execution_device = "arrayfire_cpu:0";
    on_second_gpu.execution_device = "arrayfire_cuda:1";
    const auto moved = cyxwiz::CheckResumePlan(none, on_gpu, none, on_cpu);
    const auto same_type = cyxwiz::CheckResumePlan(none, on_gpu, none, on_second_gpu);
    Check(moved.refusal.empty() && moved.not_exact.find("trained on arrayfire_cuda:0, this run on arrayfire_cpu:0") !=
                                       std::string::npos &&
              same_type.refusal.empty() && same_type.not_exact.empty(),
          "another device type continues, not exactly, saying why (" + moved.not_exact + ")");
    // The graph's fingerprint holds every node's settings: a changed learning
    // rate changes it too. The named difference is the refusal, and "a
    // different graph" only when nothing named differs (Q11 of 251.15).
    {
        cyxwiz::RunIdentity saved, now;
        saved.graph_fingerprint = "graph-a";
        now.graph_fingerprint = "graph-b";
        cyxwiz::TrainingRunPlan was, is;
        was.learning_rate = 0.05;
        is.learning_rate = 0.02;
        const auto named = cyxwiz::CheckResumePlan(saved, was, now, is);
        const auto graph = cyxwiz::CheckResumePlan(saved, was, now, was);
        Check(named.refusal == "the learning rate is 0.02; the checkpoint's run trained with 0.05" &&
                  graph.refusal == "the checkpoint belongs to a different graph",
              "a named difference is refused before the graph's (" + named.refusal + " | " + graph.refusal + ")");
    }
    // A graph with several losses (251.15): its losses by node, each named.
    {
        cyxwiz::RunIdentity none_saved, none_now;
        cyxwiz::TrainingRunPlan two;
        two.losses = {{9, "MSE", "MSELoss", {{"loss_weight", "1"}}, 1.0},
                      {12, "L1", "L1Loss", {{"loss_weight", "0.1"}, {"reduction", "mean"}}, 0.1}};
        cyxwiz::TrainingRunPlan one;
        const auto count = cyxwiz::CheckResumePlan(none_saved, one, none_now, two);
        const auto fewer = cyxwiz::CheckResumePlan(none_saved, two, none_now, one);
        auto weighted = two;
        weighted.losses[1].weight = 0.2;
        weighted.losses[1].parameters["loss_weight"] = "0.2";
        const auto weight = cyxwiz::CheckResumePlan(none_saved, two, none_now, weighted);
        auto summed = two;
        summed.losses[1].parameters["reduction"] = "sum";
        const auto setting = cyxwiz::CheckResumePlan(none_saved, two, none_now, summed);
        auto other = two;
        other.losses[1].node_id = 13;
        const auto missing = cyxwiz::CheckResumePlan(none_saved, two, none_now, other);
        const auto same = cyxwiz::CheckResumePlan(none_saved, two, none_now, two);
        Check(count.refusal == "this graph has 2 losses; the checkpoint's run trained with 1 loss" &&
                  fewer.refusal == "this graph has 1 loss; the checkpoint's run trained with 2 losses",
              "another count of losses is refused, naming both (" + count.refusal + " | " + fewer.refusal + ")");
        Check(weight.refusal == "the loss 'L1' has weight 0.2; the checkpoint's run trained with 0.1",
              "a changed weight is named (" + weight.refusal + ")");
        Check(setting.refusal == "the loss 'L1' has reduction 'sum'; the checkpoint's run trained with 'mean'",
              "a changed loss setting is named (" + setting.refusal + ")");
        Check(missing.refusal == "the loss 'L1' is not one of the checkpoint's run's losses",
              "a loss of another node is named (" + missing.refusal + ")");
        Check(same.refusal.empty(), "the same losses resume (" + same.refusal + ")");
    }
    std::cout << "PASS: the resume checks the plan\n";
}

bool HasWarning(const std::string& text) {
    for (const auto& warning : cyxwiz::TrainingTraceCollector::Instance().Snapshot().warnings)
        if (warning.find(text) != std::string::npos) return true;
    return false;
}

// A resume from a kept checkpoint that is not the run folder's newest: the
// straight run's best epoch B is improved on again by the resumed run, whose
// checkpoints would meet the first timeline's names. Before, best-B was not
// saved (the folder existed), the run ended on an older best and its resume
// checkpoints were silently not written.
void TestResumeFromOlderCheckpoint(const fs::path& work) {
    const auto config = MakeNoiseConfig();
    const auto dataset = MakeNoiseDataset();
    const fs::path folder = work / "timeline";
    cyxwiz::TrainingExecutor straight(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    straight.SetRunFolder(folder);
    straight.EnableResumeCheckpoints({"timeline"}, 100);
    cyxwiz::TrainingMetrics c;
    straight.Train(config.epochs, config.batch_size, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) { c = m; });
    const int best_epoch = c.restored_checkpoint_epoch;
    Check(best_epoch >= 2, "the straight run's best is after epoch 1 (best " + std::to_string(best_epoch) + ")");
    if (best_epoch < 2) return;
    const auto straight_weights = Values(straight.GetModel()->GetParameters());
    const std::string best_name = cyxwiz::TrainingBestCheckpointName(best_epoch);
    const std::string later_resume = cyxwiz::TrainingResumeCheckpointName(best_epoch + 1, 0);

    cyxwiz::TrainingExecutor resumed(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    resumed.EnableResumeCheckpoints({"timeline"}, 100);
    resumed.SetResumeFrom(folder / cyxwiz::TrainingResumeCheckpointName(best_epoch, 0));
    cyxwiz::TrainingMetrics b;
    resumed.Train(config.epochs, config.batch_size, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& m) { b = m; });
    Check(b.terminal_status == "early_stopped" && b.restored_checkpoint_epoch == best_epoch,
          "a run resumed before its best ends on its own best, epoch " + std::to_string(best_epoch) + " (restored " +
              std::to_string(b.restored_checkpoint_epoch) + ", " + b.terminal_status + ": " + b.terminal_reason + ")");
    Check(resumed.GetModel() && Values(resumed.GetModel()->GetParameters()) == straight_weights,
          "a run resumed before its best ends with the straight run's weights, bit for bit");
    Check(fs::exists(folder / ("older-" + best_name) / "manifest.json") &&
              fs::exists(folder / ("older-" + later_resume) / "manifest.json"),
          "the first timeline's later best and resume checkpoints are kept aside as older-" + best_name + " and older-" +
              later_resume);
    std::string error;
    const auto newest = cyxwiz::FindRunCheckpoint(folder, cyxwiz::RunCheckpoint::LatestResume);
    const auto newest_view = newest ? cyxwiz::OpenCheckpoint(*newest, error) : std::nullopt;
    Check(newest_view && fs::path(b.last_resume_checkpoint) == *newest && newest_view->Runtime().best &&
              newest_view->Runtime().best->folder == best_name,
          "the resumed run wrote its own resume checkpoints, naming its own best (newest '" +
              (newest ? newest->filename().string() : std::string("none")) + "', the run's last '" +
              fs::path(b.last_resume_checkpoint).filename().string() + "') " + error);
    if (newest) {
        cyxwiz::TrainingExecutor again(config, cyxwiz::RunBatchers::Table(dataset, "label"));
        again.SetResumeFrom(*newest);
        again.Train(config.epochs + 1, config.batch_size, nullptr, nullptr, nullptr);
        const auto a = again.GetMetrics();
        Check(a.terminal_reason.find("resume_failed") == std::string::npos,
              "the resumed run's newest checkpoint resumes again: " + a.terminal_status + " " + a.terminal_reason);
    }
    std::cout << "PASS: a resume from an older checkpoint keeps one timeline in the run folder\n";
}

// A best that cannot be saved (a file holds its name) is an error the trace
// keeps, and the run ends on a best it really saved.
void TestBestSaveFailureIsLoud(const fs::path& work) {
    const auto config = MakeNoiseConfig();
    const fs::path folder = work / "best_blocked";
    fs::create_directories(folder);
    std::ofstream(folder / cyxwiz::TrainingBestCheckpointName(1)) << "not a checkpoint";
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(MakeNoiseDataset(), "label"));
    executor.SetRunFolder(folder);
    cyxwiz::TrainingMetrics m;
    executor.Train(config.epochs, config.batch_size, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& x) { m = x; });
    Check(HasWarning("BestCheckpoint.Failed: epoch 1"), "a best that cannot be saved is a warning in the run's trace");
    Check(m.restored_checkpoint_epoch != 1 &&
              (m.checkpoint_used.empty() || fs::exists(fs::path(m.checkpoint_used) / "manifest.json")),
          "the run ends on a best it saved, not on epoch 1 (restored " + std::to_string(m.restored_checkpoint_epoch) +
              ", '" + m.checkpoint_used + "')");
    std::cout << "PASS: a best that cannot be saved is said, and not restored\n";
}

// A stop with a checkpoint that lands during the epoch's generation preview
// keeps the whole epoch, as a stop after its validation does. Before, the
// preview's stop left the loop with nothing saved.
void TestStopDuringGenerationPreview(const fs::path& work) {
    const std::vector<std::string> vocabulary = {"[PAD]", "[UNK]", "[BOS]", "[EOS]", "one", "two"};
    const std::vector<cyxwiz::SequenceSample> samples = {
        {{2, 3, 4, 5}, {}, {}}, {{5, 4, 3, 2}, {}, {}}, {{3, 3, 4, 2}, {}, {}}, {{4, 2, 5, 3}, {}, {}}};
    cyxwiz::SequenceBatcherConfig builder;
    builder.batch_size = 2;
    builder.max_sequence_length = 4;
    builder.create_causal_lm_targets = true;
    cyxwiz::TrainingConfiguration config;
    config.model_seed = 3;
    config.dataloader_seed = 5;
    config.input_size = 4;
    config.input_shape = {4};
    config.output_size = static_cast<int>(vocabulary.size());
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.loss_params["ignore_index"] = "-100";
    config.optimizer_type = gui::NodeType::Adam;
    config.learning_rate = 0.003f;
    config.sequence_batch.enabled = true;
    config.sequence_batch.ignore_index = -100;
    config.sequence_batch.create_causal_lm_targets = true;
    config.sequence_batch.target_ignore_index = -100;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.log_interval = 0;
    cyxwiz::Vocabulary vocabulary_asset;
    vocabulary_asset.SetVocabulary(vocabulary);
    std::ostringstream artifact;
    Check(vocabulary_asset.SaveToStream(artifact), "the preview's vocabulary serializes");
    config.generation_preview.enabled = true;
    config.generation_preview.every = 1;
    config.generation_preview.max_new_tokens = 1;
    config.generation_preview.prompts = {{"one", {}}};
    config.generation_preview.tokenizer_type = 0;
    config.generation_preview.context = 4;
    config.generation_preview.vocabulary_artifact = artifact.str();
    cyxwiz::CompiledLayer embedding;
    embedding.type = gui::NodeType::Embedding;
    embedding.parameters = {{"num_embeddings", std::to_string(vocabulary.size())}, {"embedding_dim", "8"}};
    config.layers.push_back(embedding);
    cyxwiz::CompiledLayer head;
    head.type = gui::NodeType::TimeDistributed;
    head.units = static_cast<int>(vocabulary.size());
    config.layers.push_back(head);

    const fs::path folder = work / "preview_stop";
    cyxwiz::TrainingExecutor executor(
        config, cyxwiz::RunBatchers::Sequence(std::make_unique<cyxwiz::SequenceBatcher>(samples, builder), vocabulary));
    executor.SetRunFolder(folder);
    executor.EnableResumeCheckpoints({"preview_stop"}, 100);
    // The epoch's report comes after its validation and before its preview.
    executor.Train(3, 2, nullptr, [&](int epoch, float, float, float, float, float) {
        if (epoch == 1) executor.StopWithCheckpoint();
    });
    const auto m = executor.GetMetrics();
    const fs::path checkpoint = folder / cyxwiz::TrainingResumeCheckpointName(2, 0);
    Check(m.terminal_status == "cancelled" && fs::exists(checkpoint / "manifest.json"),
          "a stop with a checkpoint during epoch 1's generation preview keeps " + checkpoint.filename().string() +
              " (" + m.terminal_status + " " + m.terminal_reason + ", last checkpoint '" +
              fs::path(m.last_resume_checkpoint).filename().string() + "')");
    std::cout << "PASS: a stop during a generation preview keeps the epoch\n";
}

// A stop with a checkpoint inside a gradient-accumulation window trains the
// window's other batches first (no checkpoint can hold gradients that are in
// no weights yet) and keeps the checkpoint at its end; the run continued from
// it ends on the weights of the run that was never stopped. A plain Stop after
// it ends the run at once, and the run says that nothing holds that batch.
void TestStopInsideAccumulationWindow(const fs::path& work) {
    auto config = MakeNoiseConfig();  // 6 batches an epoch: a window of 4 and one of 2
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.grad_accum_steps = 4;
    const auto dataset = MakeNoiseDataset();
    cyxwiz::TrainingExecutor straight(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    straight.Train(3, config.batch_size, nullptr, nullptr, nullptr);
    const auto straight_weights = Values(straight.GetModel()->GetParameters());

    struct Case {
        int stop_at;  // the batch of epoch 2 the stop lands on
        int kept_at;  // the batch the checkpoint holds: its window's last
    };
    for (const Case c : {Case{1, 4}, Case{3, 4}, Case{4, 4}, Case{5, 6}}) {
        const std::string name = "a stop with a checkpoint at batch " + std::to_string(c.stop_at) + " of windows of 4";
        const fs::path folder = work / ("accumulation_stop_" + std::to_string(c.stop_at));
        const fs::path checkpoint = folder / cyxwiz::TrainingResumeCheckpointName(2, c.kept_at);
        cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
        executor.SetRunFolder(folder);
        executor.EnableResumeCheckpoints({"accumulation_stop"}, 100);
        int last_batch = 0;
        executor.Train(3, config.batch_size, [&](int epoch, int batch, int, float, float) {
            if (epoch != 2) return;
            last_batch = batch;
            if (batch == c.stop_at) executor.StopWithCheckpoint();
        });
        const auto m = executor.GetMetrics();
        Check(m.terminal_status == "cancelled" && last_batch == c.kept_at && fs::exists(checkpoint / "manifest.json") &&
                  !HasWarning("ResumeCheckpoint.Skipped"),
              name + " trains to batch " + std::to_string(c.kept_at) + " and keeps it (" + m.terminal_status +
                  ", last batch " + std::to_string(last_batch) + ", last checkpoint '" +
                  fs::path(m.last_resume_checkpoint).filename().string() + "')");
        cyxwiz::TrainingExecutor resumed(config, cyxwiz::RunBatchers::Table(dataset, "label"));
        resumed.EnableResumeCheckpoints({"accumulation_stop"}, 100);
        resumed.SetResumeFrom(checkpoint);
        resumed.Train(3, config.batch_size, nullptr, nullptr, nullptr);
        const auto r = resumed.GetMetrics();
        Check(r.terminal_status == "completed" && resumed.GetModel() &&
                  Values(resumed.GetModel()->GetParameters()) == straight_weights,
              name + ": the run continued from it ends on the unstopped run's weights, bit for bit (" +
                  r.terminal_status + " " + r.terminal_reason + ")");
    }

    const fs::path folder = work / "accumulation_stop_now";
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    executor.SetRunFolder(folder);
    executor.EnableResumeCheckpoints({"accumulation_stop"}, 100);
    int last_batch = 0;
    executor.Train(3, config.batch_size, [&](int epoch, int batch, int, float, float) {
        if (epoch != 2) return;
        last_batch = batch;
        if (batch == 1) executor.StopWithCheckpoint();
        if (batch == 2) executor.Stop();
    });
    const auto m = executor.GetMetrics();
    const auto newest = cyxwiz::FindRunCheckpoint(folder, cyxwiz::RunCheckpoint::LatestResume);
    Check(m.terminal_status == "cancelled" && last_batch == 2 && newest &&
              newest->filename().string() == cyxwiz::TrainingResumeCheckpointName(2, 0),
          "a Stop after it ends the run at once, with the epoch end before it kept (last batch " +
              std::to_string(last_batch) + ", newest '" + (newest ? newest->filename().string() : std::string()) + "')");
    Check(HasWarning("ResumeCheckpoint.Skipped: stopped inside a gradient-accumulation window"),
          "a stop that cuts an accumulation window short says no checkpoint holds that batch");
    std::cout << "PASS: a stop inside an accumulation window finishes it, a second one does not\n";
}

// With an interval, a finished step inside an epoch keeps a resume checkpoint
// once the interval has passed since the last one. It comes on top of the
// epoch ends the run keeps and the next checkpoint replaces it; a run
// continued from one, as after a crash, ends on the weights of the run that
// was never cut.
void TestClockResumeCheckpoints(const fs::path& work) {
    auto config = MakeNoiseConfig();  // 6 batches an epoch
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    const auto dataset = MakeNoiseDataset();
    const auto kept = [](const fs::path& folder) {
        std::set<std::string> names;
        for (const auto& entry : fs::directory_iterator(folder)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind("resume-", 0) == 0) names.insert(name);
        }
        return names;
    };
    const auto at = [](int epoch, int batch) { return cyxwiz::TrainingResumeCheckpointName(epoch, batch); };
    using Saved = std::vector<std::pair<int, int>>;  // {epoch, batch}; batch 0: the epoch's end

    // Each step takes longer than the interval.
    const auto slow = [](int, int, int, float, float) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); };
    const fs::path folder = work / "clock", cut = work / "clock_cut";
    Saved saved;
    std::set<std::string> inside;
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    executor.SetRunFolder(folder);
    executor.EnableResumeCheckpoints({"clock"}, 2);
    executor.SetResumeCheckpointInterval(std::chrono::milliseconds(1));
    executor.SetResumeCheckpointCallback([&](const fs::path& checkpoint, int epoch, int batch) {
        saved.emplace_back(epoch, batch);
        if (epoch != 3 || batch != 4) return;
        inside = kept(folder);
        fs::create_directories(cut);
        fs::copy(checkpoint, cut / checkpoint.filename(), fs::copy_options::recursive);
    });
    executor.Train(3, config.batch_size, slow);
    Saved every_step;
    for (int epoch = 1; epoch <= 3; ++epoch)
        for (const int batch : {1, 2, 3, 4, 5, 0}) every_step.emplace_back(epoch, batch);
    Check(saved == every_step, "an interval shorter than a step keeps a checkpoint after every step (" +
                                   std::to_string(saved.size()) + " of " + std::to_string(every_step.size()) + ")");
    Check(inside == std::set<std::string>{at(2, 0), at(3, 0), at(3, 4)},
          "inside epoch 3 the run holds its two epoch ends and the clock's newest (" + std::to_string(inside.size()) + ")");
    Check(kept(folder) == std::set<std::string>{at(3, 0), at(4, 0)},
          "at its end the run holds its two newest epoch ends (" + std::to_string(kept(folder).size()) + ")");

    cyxwiz::TrainingExecutor resumed(config, cyxwiz::RunBatchers::Table(dataset, "label"));
    resumed.EnableResumeCheckpoints({"clock"}, 2);
    resumed.SetResumeFrom(cut / at(3, 4));
    resumed.Train(3, config.batch_size, nullptr, nullptr, nullptr);
    const auto r = resumed.GetMetrics();
    Check(r.terminal_status == "completed" && resumed.GetModel() && executor.GetModel() &&
              Values(resumed.GetModel()->GetParameters()) == Values(executor.GetModel()->GetParameters()),
          "a run cut inside epoch 3 and continued from the clock's checkpoint ends on the uncut run's weights, bit for "
          "bit (" + r.terminal_status + " " + r.terminal_reason + ")");

    // A stop that comes while the clock's checkpoint is being written: the
    // same batch is kept once, and it counts as the stop's.
    {
        cyxwiz::TrainingExecutor stopped(config, cyxwiz::RunBatchers::Table(dataset, "label"));
        stopped.SetRunFolder(work / "clock_stop");
        stopped.EnableResumeCheckpoints({"clock"}, 1);
        stopped.SetResumeCheckpointInterval(std::chrono::milliseconds(1));
        Saved written;
        stopped.SetResumeCheckpointCallback([&](const fs::path&, int epoch, int batch) {
            written.emplace_back(epoch, batch);
            if (epoch == 2 && batch == 3) stopped.StopWithCheckpoint();
        });
        stopped.Train(3, config.batch_size, slow);
        const auto s = stopped.GetMetrics();
        Check(s.terminal_status == "cancelled" && written.back() == std::pair<int, int>{2, 3} &&
                  fs::path(s.last_resume_checkpoint).filename().string() == at(2, 3) &&
                  fs::exists(work / "clock_stop" / at(2, 3) / "manifest.json"),
              "a stop while the clock's checkpoint is written keeps that one (" + s.terminal_status + ", last '" +
                  fs::path(s.last_resume_checkpoint).filename().string() + "')");
        for (const auto& event : cyxwiz::TrainingTraceCollector::Instance().Snapshot().recent_events)
            Check(event.stage != "ResumeCheckpoint.Failed", "no save fails: " + event.message);
    }

    // No interval, one longer than the run, and one inside accumulation
    // windows of 4 (only a finished step is kept).
    struct Case {
        std::string name;
        std::chrono::milliseconds interval;
        int accumulation;
        Saved saved;
    };
    const std::vector<Case> cases = {{"none", std::chrono::milliseconds(0), 1, {{1, 0}, {2, 0}}},
                                     {"an hour", std::chrono::hours(1), 1, {{1, 0}, {2, 0}}},
                                     {"windows", std::chrono::milliseconds(1), 4, {{1, 4}, {1, 0}, {2, 4}, {2, 0}}}};
    for (const Case& c : cases) {
        config.grad_accum_steps = c.accumulation;
        Saved found;
        cyxwiz::TrainingExecutor run(config, cyxwiz::RunBatchers::Table(dataset, "label"));
        run.SetRunFolder(work / ("clock_" + std::to_string(c.interval.count()) + "_" + std::to_string(c.accumulation)));
        run.EnableResumeCheckpoints({"clock"}, 2);
        run.SetResumeCheckpointInterval(c.interval);
        run.SetResumeCheckpointCallback([&](const fs::path&, int epoch, int batch) { found.emplace_back(epoch, batch); });
        run.Train(2, config.batch_size, slow);
        Check(found == c.saved, "interval '" + c.name + "': " + std::to_string(found.size()) + " checkpoints, expected " +
                                    std::to_string(c.saved.size()));
    }
    std::cout << "PASS: a long epoch keeps a checkpoint by the clock\n";
}

// A save cut short (a folder without its manifest) does not refuse that
// position for ever; a failed save leaves no folder behind; checkpoint names
// order by their numbers (epoch 10000 after 9999).
void TestCheckpointFolderNames(const fs::path& work) {
    const auto config = MakeConfig(work / "names_unused");
    const fs::path folder = work / "names";
    fs::create_directories(folder / cyxwiz::TrainingResumeCheckpointName(2, 0) / "model");
    std::ofstream(folder / cyxwiz::TrainingResumeCheckpointName(2, 0) / "model" / "parameters.bin") << "cut short";
    cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(MakeDataset(), "label"));
    executor.SetRunFolder(folder);
    executor.EnableResumeCheckpoints({"names"}, 100);
    executor.Train(2, config.batch_size, nullptr, nullptr, nullptr);
    Check(fs::exists(folder / cyxwiz::TrainingResumeCheckpointName(2, 0) / "manifest.json"),
          "a save cut short before (no manifest) is written again at its position");

    const fs::path saved = folder / cyxwiz::TrainingResumeCheckpointName(3, 0);
    for (const auto& [epoch, batch] : std::vector<std::pair<int, int>>{{9999, 0}, {10000, 0}, {9999, 9999999}}) {
        fs::copy(saved, folder / cyxwiz::TrainingResumeCheckpointName(epoch, batch), fs::copy_options::recursive);
    }
    fs::copy(saved, folder / "best-9999", fs::copy_options::recursive);
    fs::copy(saved, folder / "best-10000", fs::copy_options::recursive);
    const auto latest = cyxwiz::FindRunCheckpoint(folder, cyxwiz::RunCheckpoint::LatestResume);
    const auto best = cyxwiz::FindRunCheckpoint(folder, cyxwiz::RunCheckpoint::Best);
    Check(latest && latest->filename() == "resume-10000-0000000" && best && best->filename() == "best-10000",
          "names order by their numbers: the newest is epoch 10000 (" +
              (latest ? latest->filename().string() : std::string("none")) + ", " +
              (best ? best->filename().string() : std::string("none")) + ")");

    // Set aside: older-<name>, then older-2-<name>; a later list skips both.
    fs::path aside, aside_again;
    std::string error;
    Check(cyxwiz::SetCheckpointAside(folder / "resume-10000-0000000", aside, error) &&
              aside.filename() == "older-resume-10000-0000000",
          "a checkpoint is set aside as older-<name>: " + error);
    fs::copy(saved, folder / "resume-10000-0000000", fs::copy_options::recursive);
    Check(cyxwiz::SetCheckpointAside(folder / "resume-10000-0000000", aside_again, error) &&
              aside_again.filename() == "older-2-resume-10000-0000000",
          "a second one of that name is older-2-<name>: " + error);
    const auto after = cyxwiz::FindRunCheckpoint(folder, cyxwiz::RunCheckpoint::LatestResume);
    Check(after && after->filename() == "resume-9999-9999999", "the lists skip what is set aside");
    std::cout << "PASS: checkpoint folders: a save cut short, number order, set aside\n";
}

// Without the crash recorder's run id (its folder cannot be written) each
// run still gets a run folder of its own: two such runs both keep a best.
void TestRunIdFallback(const fs::path& work) {
    std::ofstream(work / "not_a_folder") << "the debug folder cannot be made here";
    const cyxwiz::ScopedDebugRunRootOverrideForTesting unwritable(work / "not_a_folder" / "debug_runs");
    auto config = MakeNoiseConfig();
    config.checkpoint_dir = (work / "fallback").string();
    std::vector<std::string> used;
    for (int run = 0; run < 2; ++run) {
        cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(MakeNoiseDataset(), "label"));
        cyxwiz::TrainingMetrics m;
        executor.Train(3, config.batch_size, nullptr, nullptr, [&](const cyxwiz::TrainingMetrics& x) { m = x; });
        used.push_back(m.checkpoint_used);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    Check(used.size() == 2 && !used[0].empty() && !used[1].empty() &&
              fs::path(used[0]).parent_path() != fs::path(used[1]).parent_path(),
          "two runs without the recorder's id keep their bests in their own run folders ('" + used[0] + "', '" +
              used[1] + "')");
    std::cout << "PASS: a run without the recorder's id has its own run folder\n";
}

std::filesystem::path FixturePath(const char* argv0) {
    const auto beside = std::filesystem::path(argv0).parent_path() / "computation_truth_fixtures" /
                        "best_restore_pytorch.json";
    if (std::filesystem::exists(beside)) return beside;
    return CYXWIZ_BEST_RESTORE_FIXTURE;
}

}  // namespace

int main(int, char** argv) {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_training_checkpoint")) return 1;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_training_checkpoint";
    fs::remove_all(work);
    fs::create_directories(work);
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(work / "debug_runs");
    TestPreparationRoundTrip();
    TestSchedulerJson();
    TestRunCheckpoint(work);
    {
        auto& trace = cyxwiz::TrainingTraceCollector::Instance();
        auto& crash = cyxwiz::CrashRunRecorder::Instance();
        trace.FlushPersistedTrace();
        const auto id = trace.Snapshot().run_id;
        const auto before = cyxwiz::CrashRunRecorder::LoadLastRun();
        const auto folder = work / "private_replay";
        {
            cyxwiz::StudioReplayScope scope(folder);
            Check(&trace != &cyxwiz::TrainingTraceCollector::Instance() &&
                      &crash != &cyxwiz::CrashRunRecorder::Instance(), "private replay recorders");
            cyxwiz::TrainingTraceCollector::Instance().StartRun("verification");
            cyxwiz::CrashRunRecorder::Instance().StartTrainingRun(cyxwiz::TrainingConfiguration{}, 1, 1, 1);
            Check(fs::exists(folder / "current_run.json"), "private replay diagnostics");
        }
        const auto after = cyxwiz::CrashRunRecorder::LoadLastRun();
        Check(cyxwiz::TrainingTraceCollector::Instance().Snapshot().run_id == id &&
                  before && after && before->run_id == after->run_id, "verification preserves the previous run");
    }
    TestFormatOne(work);
    TestBestAcrossResume(work);
    TestResumePlan(work);
    TestStopWhilePaused(work, 1, 2);
    TestStopWhilePaused(work, 4, 4);
    TestStopAtABreakpoint(work);
    TestResumeFromOlderCheckpoint(work);
    TestBestSaveFailureIsLoud(work);
    TestStopDuringGenerationPreview(work);
    TestStopInsideAccumulationWindow(work);
    TestClockResumeCheckpoints(work);
    TestCheckpointFolderNames(work);
    TestRunIdFallback(work);
    TestBestRestoreAgainstPyTorch(work, FixturePath(argv[0]));

    fs::remove_all(work);
    const std::string device_problem = cyxwiz::test::TrainingDeviceProblem();
    Check(device_problem.empty(), "every run on the requested device: " + device_problem);
    if (g_failures > 0) {
        std::cout << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Checkpoint v2 passed\n";
    return 0;
}
