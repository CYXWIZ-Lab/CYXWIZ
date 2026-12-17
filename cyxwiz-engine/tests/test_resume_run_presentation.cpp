// Train > Resume a run (TOFIX242 2.6h): the presentation model lists the
// runs of a graph's checkpoint folder that kept a resume checkpoint, one row
// a run (its newest), with where it continues and whether it is exact; a
// graph that changed since, or a Data Loader that changed the batch size or
// does not train past the checkpoint, shows CheckResumePlan's refusal. The
// graph identity ignores positions, the data a node loaded and the Data
// Loader's run controls. A resumed run's restored epochs go back onto the
// Dashboard with validation on the epochs that validated.

#include "computation_truth/test_device_selection.h"
#include "../src/core/executable_model.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/model_builder.h"
#include "../src/core/resume_run_presentation.h"
#include "../src/core/training_checkpoint.h"

#include <cyxwiz/optimizers/sgd.h>

#include <chrono>
#include <cmath>
#include <map>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << what << std::endl;
    }
}

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

gui::MLNode Node(int id, gui::NodeType type, const std::string& name, std::map<std::string, std::string> parameters) {
    gui::MLNode node{};
    node.id = id;
    node.type = type;
    node.name = name;
    node.parameters = std::move(parameters);
    return node;
}

// Data Input -> Data Loader -> Dense: the graph of the checkpoints below.
std::vector<gui::MLNode> Graph(const std::string& units, const std::string& epochs, const std::string& batch) {
    return {Node(1, gui::NodeType::DataInput, "Data Input", {{"file_path", "missing.csv"}, {"dataset_name", "rows"}}),
            Node(2, gui::NodeType::DataLoader, "DataLoader", {{"epochs", epochs}, {"batch_size", batch}}),
            Node(3, gui::NodeType::Dense, "Dense", {{"units", units}})};
}

std::vector<gui::NodeLink> Links() {
    gui::NodeLink a{}, b{};
    a.id = 1, a.from_node = 1, a.from_pin = 10, a.to_node = 2, a.to_pin = 20;
    b.id = 2, b.from_node = 2, b.from_pin = 21, b.to_node = 3, b.to_pin = 30;
    return {a, b};
}

// A checkpoint of a run trained on the graph with `fingerprint`: 4 epochs
// planned, batch 8, SGD, seeded and order-exact.
void Save(const fs::path& folder, cyxwiz::CheckpointKind kind, int completed_epoch, int next_batch,
          const std::string& fingerprint, std::vector<cyxwiz::TrainingRunPlan::Loss> losses = {}) {
    auto layers = std::make_shared<cyxwiz::SequentialModel>();
    layers->Add<cyxwiz::LinearModule>(4, 3);
    cyxwiz::SequentialExecutableModel model(layers);
    cyxwiz::SGDOptimizer optimizer(0.1, 0.9);
    cyxwiz::TrainingCheckpointState state;
    state.identity.run_id = folder.parent_path().filename().string();
    state.identity.graph_fingerprint = fingerprint;
    auto& runtime = state.runtime;
    runtime.plan.epochs = 4;
    runtime.plan.batch_size = 8;
    runtime.plan.optimizer = "SGD";
    runtime.plan.learning_rate = 0.1;
    runtime.plan.execution_device = "arrayfire_cpu:0";
    runtime.plan.losses = std::move(losses);
    runtime.completed_epoch = completed_epoch;
    runtime.model_seed = 7;
    runtime.dataloader_seed = 42;
    runtime.data_order_exact = true;
    for (int e = 0; e < completed_epoch; ++e) {
        runtime.loss_history.push_back(1.0f - 0.1f * e);
        runtime.val_loss_history.push_back(1.1f - 0.1f * e);
    }
    // A resume checkpoint names the run's best (a resume adopts it).
    if (kind == cyxwiz::CheckpointKind::Resume) runtime.best = cyxwiz::TrainingBestRecord{"best-0002", "id", "", 2, 0.9f};
    if (next_batch > 0) {
        cyxwiz::TrainingEpochProgress progress;
        progress.epoch = completed_epoch + 1;
        progress.next_batch = next_batch;
        runtime.in_epoch = progress;
    }
    std::string error;
    Check(cyxwiz::SaveTrainingCheckpoint(folder, kind, model, optimizer, state, error),
          folder.filename().string() + " saves: " + error);
}

}  // namespace

int main() {
    if (!cyxwiz::test::SelectTestDeviceFromEnvironment()) return 1;  // CYXWIZ_TEST_ARRAYFIRE_BACKEND, else the default device
    const fs::path work = fs::temp_directory_path() / "cyxwiz_resume_run_presentation";
    fs::remove_all(work);
    fs::create_directories(work);

    const auto links = Links();
    const std::string graph_a = cyxwiz::TrainingGraphFingerprint(Graph("3", "4", "8"), links);
    const std::string graph_b = cyxwiz::TrainingGraphFingerprint(Graph("5", "4", "8"), links);

    // The graph identity.
    {
        Check(!graph_a.empty() && graph_a != graph_b, "another layer width is another graph");
        Check(cyxwiz::TrainingGraphFingerprint(Graph("3", "9", "32"), links) == graph_a,
              "the Data Loader's epochs and batch size are not the graph (the plan check names them)");
        auto loaded = Graph("3", "4", "8");
        loaded[0].parameters["data_loaded"] = "true";
        loaded[0].parameters["loaded_rows"] = "1000";
        loaded[1].parameters["keep_resume_checkpoints"] = "3";
        loaded[2].description = "units=3";
        Check(cyxwiz::TrainingGraphFingerprint(loaded, links) == graph_a,
              "the data a node loaded, a description and the checkpoint settings are not the graph");
        auto head = Graph("3", "4", "8"), whole = head;
        head[0].parameters["audio_clip_mode"] = "head";
        whole[0].parameters["audio_clip_mode"] = "whole";
        Check(cyxwiz::TrainingGraphFingerprint(head, links) == graph_a &&
                  cyxwiz::TrainingGraphFingerprint(whole, links) != graph_a,
              "an audio clip mode at its default is the graph without it; another clip mode is another graph");
        auto ungrouped = Graph("3", "4", "8"), grouped = ungrouped;
        ungrouped[0].parameters["audio_group_col"] = "";
        grouped[0].parameters["audio_group_col"] = "speaker";
        Check(cyxwiz::TrainingGraphFingerprint(ungrouped, links) == graph_a &&
                  cyxwiz::TrainingGraphFingerprint(grouped, links) != graph_a,
              "no group column is the graph saved before the setting; a group column is another graph");
        auto reordered = Graph("3", "4", "8");
        std::swap(reordered[0], reordered[2]);
        auto reversed_links = links;
        std::swap(reversed_links[0], reversed_links[1]);
        Check(cyxwiz::TrainingGraphFingerprint(reordered, reversed_links) == graph_a,
              "the order nodes and links are held in is not the graph");
        const auto identity = cyxwiz::GraphRunIdentity("{}", Graph("3", "4", "8"), links, work.string());
        Check(identity.graph_fingerprint == graph_a && Contains(identity.dataset_manifest_json, "missing.csv") &&
                  Contains(identity.dataset_manifest_json, "\"rows\""),
              "the run's identity names the graph and each Data Input's file under the project");
    }

    const fs::path folder = work / "checkpoints";
    // A run that kept its best at epoch 2 and a resume checkpoint after
    // epoch 3.
    Save(folder / "train-1" / "best-0002", cyxwiz::CheckpointKind::Best, 2, 0, graph_a);
    Save(folder / "train-1" / cyxwiz::TrainingResumeCheckpointName(4, 0), cyxwiz::CheckpointKind::Resume, 3, 0, graph_a);

    cyxwiz::ResumeRunRequest now;
    now.graph_fingerprint = graph_a;
    now.epochs = 6;
    now.batch_size = 8;
    {
        const auto list = cyxwiz::BuildResumeRunList(folder, now);
        Check(list.rows.size() == 1, "a run folder with best-0002 and resume-0004-0000000 lists one row (got " +
                                         std::to_string(list.rows.size()) + ")");
        if (!list.rows.empty()) {
            const auto& row = list.rows.front();
            Check(row.run == "train-1" && row.checkpoint == "resume-0004-0000000",
                  "the row is the run's resume checkpoint (" + row.run + " " + row.checkpoint + ")");
            Check(row.completed_epoch == 3 && row.continues_at == "start of epoch 4",
                  "the row continues at the start of epoch 4 (" + row.continues_at + ")");
            Check(row.can_resume && row.refusal.empty(), "the same graph resumes it (" + row.refusal + ")");
            Check(row.exact && row.status == "Exact", "a seeded, order-exact run resumes exactly (" + row.status + ")");
            Check(Contains(row.note, "6 epochs") && Contains(row.line, "trains to epoch 6"),
                  "more epochs continue with a note (" + row.line + ")");
            Check(!row.saved.empty(), "the row says when it was saved");
            bool best_named = false;
            for (const auto& [label, value] : row.details) best_named = best_named || Contains(value, "best-0002");
            Check(best_named, "Details name the run's best so far");
        }
    }

    // The graph changed since: the refusal is the executor's own words.
    {
        cyxwiz::ResumeRunRequest changed = now;
        changed.graph_fingerprint = graph_b;
        const auto list = cyxwiz::BuildResumeRunList(folder, changed);
        Check(list.rows.size() == 1 && !list.rows.front().can_resume &&
                  list.rows.front().refusal == "the checkpoint belongs to a different graph" &&
                  list.rows.front().status == "Can't resume" &&
                  Contains(list.rows.front().line, "the checkpoint belongs to a different graph") &&
                  Contains(list.rows.front().status_tooltip, "The checkpoint belongs to a different graph."),
              "Resume of a changed graph shows the refusal text (" +
                  (list.rows.empty() ? std::string("no row") : list.rows.front().refusal) + ")");
    }
    // A run with two losses, and the graph's second loss weighted 0.2 since
    // (251.15): the weight is named, not "a different graph".
    {
        const fs::path two = work / "two_losses";
        auto saved_graph = Graph("3", "4", "8");
        saved_graph.push_back(Node(9, gui::NodeType::MSELoss, "MSE", {{"loss_weight", "1"}}));
        saved_graph.push_back(Node(12, gui::NodeType::L1Loss, "L1", {{"loss_weight", "0.1"}}));
        const auto saved_request = cyxwiz::ResumeRequestFromGraph(saved_graph, links);
        Check(saved_request.loss_weights.size() == 2 && saved_request.loss_weights.at(12) == 0.1f &&
                  saved_request.loss_weights.at(9) == 1.0f,
              "the request holds every loss's weight by its node");
        Save(two / "train-1" / cyxwiz::TrainingResumeCheckpointName(4, 0), cyxwiz::CheckpointKind::Resume, 3, 0,
             saved_request.graph_fingerprint,
             {{9, "MSE", "MSELoss", {{"loss_weight", "1"}}, 1.0},
              {12, "L1", "L1Loss", {{"loss_weight", "0.1"}}, static_cast<double>(0.1f)}});
        Save(two / "train-1" / "best-0002", cyxwiz::CheckpointKind::Best, 2, 0, saved_request.graph_fingerprint);
        Check(cyxwiz::BuildResumeRunList(two, saved_request).rows.size() == 1 &&
                  cyxwiz::BuildResumeRunList(two, saved_request).rows.front().refusal.empty(),
              "the same two losses resume");
        auto heavier = saved_graph;
        heavier.back().parameters["loss_weight"] = "0.2";
        const auto list = cyxwiz::BuildResumeRunList(two, cyxwiz::ResumeRequestFromGraph(heavier, links));
        Check(list.rows.size() == 1 && !list.rows.front().can_resume &&
                  list.rows.front().refusal == "the loss 'L1' has weight 0.2; the checkpoint's run trained with 0.1",
              "a changed weight is named (" + (list.rows.empty() ? std::string("no row") : list.rows.front().refusal) +
                  ")");
    }
    // Another batch size; fewer epochs than the checkpoint's.
    {
        cyxwiz::ResumeRunRequest batch = now;
        batch.batch_size = 16;
        const auto list = cyxwiz::BuildResumeRunList(folder, batch);
        Check(list.rows.size() == 1 && Contains(list.rows.front().refusal, "the batch size is 16"),
              "another batch size refuses it, naming it");
        cyxwiz::ResumeRunRequest done = now;
        done.epochs = 3;
        const auto finished = cyxwiz::BuildResumeRunList(folder, done);
        Check(finished.rows.size() == 1 && Contains(finished.rows.front().refusal, "raise Epochs"),
              "a Data Loader that does not train past the checkpoint refuses it");
    }
    // A second run stopped inside epoch 3: listed first (newest).
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        Save(folder / "train-2" / cyxwiz::TrainingResumeCheckpointName(3, 412), cyxwiz::CheckpointKind::Resume, 2, 412,
             graph_a);
        const auto list = cyxwiz::BuildResumeRunList(folder, now);
        Check(list.rows.size() == 2 && list.rows.front().run == "train-2" &&
                  list.rows.front().continues_at == "epoch 3, after batch 412",
              "a checkpoint inside an epoch continues after its batch, newest first");
    }
    // Keep resume checkpoints 2: a run's older kept checkpoint is a row of
    // its own, after its newest.
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        Save(folder / "train-3" / cyxwiz::TrainingResumeCheckpointName(2, 0), cyxwiz::CheckpointKind::Resume, 1, 0,
             graph_a);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        Save(folder / "train-3" / cyxwiz::TrainingResumeCheckpointName(3, 0), cyxwiz::CheckpointKind::Resume, 2, 0,
             graph_a);
        const auto list = cyxwiz::BuildResumeRunList(folder, now);
        std::vector<std::string> kept;
        for (const auto& row : list.rows)
            if (row.run == "train-3") kept.push_back(row.checkpoint);
        Check(list.rows.size() == 4 && kept.size() == 2 && kept[0] == "resume-0003-0000000" &&
                  kept[1] == "resume-0002-0000000" && list.rows.front().checkpoint == "resume-0003-0000000",
              "a run that keeps two resume checkpoints lists both, newest first (" + std::to_string(list.rows.size()) +
                  " rows)");
    }
    // No checkpoint folder.
    {
        const auto list = cyxwiz::BuildResumeRunList(work / "none", now);
        Check(list.rows.empty() && Contains(list.empty_text, "Keep resume checkpoints"),
              "an empty folder lists no row and says how a run keeps one");
        // Resume's reason: no run, not "Pick a run first."
        Check(cyxwiz::ResumeRunBlockedReason(list, nullptr, "") == "No run to resume.",
              "with no run, Resume says there is none to resume");
    }
    // Resume (button and double-click) is refused while anything trains, and
    // for a row this graph cannot continue.
    {
        const auto list = cyxwiz::BuildResumeRunList(folder, now);
        const cyxwiz::ResumeRunRow* resumable = nullptr;
        for (const auto& row : list.rows)
            if (row.can_resume && !resumable) resumable = &row;
        Check(resumable && cyxwiz::ResumeRunBlockedReason(list, resumable, "").empty(),
              "a resumable row resumes when nothing trains");
        Check(resumable && cyxwiz::ResumeRunBlockedReason(list, resumable, "A PPO run is training. Stop it first.") ==
                               "A PPO run is training. Stop it first.",
              "a busy Engine refuses Resume with its reason");
        Check(cyxwiz::ResumeRunBlockedReason(list, nullptr, "") == "Pick a run first.",
              "rows but none picked: pick one first");
        cyxwiz::ResumeRunRow refused;
        refused.can_resume = false;
        refused.status_tooltip = "the batch size is 16";
        Check(cyxwiz::ResumeRunBlockedReason(list, &refused, "") == "the batch size is 16",
              "a row this graph cannot continue gives its own reason");
    }
    // The Dashboard's restored epochs: validation every 2nd epoch.
    {
        cyxwiz::TrainingResumeRuntime restored;
        restored.completed_epoch = 4;
        restored.plan.validation_freq = 2;
        restored.loss_history = {1.0f, 0.8f, 0.6f, 0.5f};
        restored.accuracy_history = {0.5f, 0.6f, 0.7f, 0.8f};
        restored.val_loss_history = {0.9f, 0.55f};
        restored.val_accuracy_history = {0.65f, 0.75f};
        const auto epochs = cyxwiz::ResumedEpochs(restored);
        Check(epochs.size() == 4 && epochs[0].val_loss < 0.0 && std::abs(epochs[1].val_loss - 0.9) < 1e-6 &&
                  epochs[2].val_loss < 0.0 && std::abs(epochs[3].val_loss - 0.55) < 1e-6 &&
                  std::abs(epochs[3].train_accuracy - 0.8) < 1e-6,
              "the restored epochs draw validation on the epochs that validated");
        restored.plan.validation_freq = 1;
        restored.val_loss_history = {0.9f, 0.7f, 0.6f, 0.55f};
        const auto every = cyxwiz::ResumedEpochs(restored);
        Check(every.size() == 4 && std::abs(every[0].val_loss - 0.9) < 1e-6, "every epoch validated: one each");
        Check(every[0].train_losses.empty() && every[0].val_losses.empty(), "one loss: no values per loss");
        // A graph with two losses (TOFIX251 251.15): each loss's earlier
        // epochs go back onto the Dashboard, validation where it ran.
        restored.plan.validation_freq = 2;
        restored.val_loss_history = {0.9f, 0.55f};
        restored.loss_histories = {{{0.7f, 0.6f, 0.5f, 0.4f}, {0.65f, 0.45f}}, {{3.0f, 2.0f, 1.0f, 1.0f}, {2.5f, 1.0f}}};
        const auto parts = cyxwiz::ResumedEpochs(restored);
        Check(parts.size() == 4 && parts[2].train_losses == std::vector<float>{0.5f, 1.0f} &&
                  parts[2].val_losses.empty() && parts[3].val_losses == std::vector<float>{0.45f, 1.0f},
              "two losses: each loss's training per epoch, its validation on the epochs that validated");
        Check(!every[0].has_margin && !every[0].has_val_margin, "no margin for a run without the preference loss");
        // A preference (DPO) run's margin and reward accuracy, a margin below 0 included
        restored.plan.validation_freq = 2;
        restored.val_loss_history = {0.9f, 0.55f};
        restored.margin_history = {0.0f, -0.5f, 0.25f, 1.0f};
        restored.reward_accuracy_history = {0.0f, 0.25f, 0.5f, 0.75f};
        restored.val_margin_history = {-0.25f, 1.5f};
        restored.val_reward_accuracy_history = {0.5f, 1.0f};
        const auto pairs = cyxwiz::ResumedEpochs(restored);
        Check(pairs.size() == 4 && pairs[1].has_margin && pairs[1].train_margin == -0.5 &&
                  pairs[1].has_val_margin && pairs[1].val_margin == -0.25 && !pairs[2].has_val_margin &&
                  pairs[3].val_reward_accuracy == 1.0 && pairs[3].train_reward_accuracy == 0.75,
              "the restored epochs draw the margin and reward accuracy on the epochs that measured them");
        // Two epochs predate preference metrics. Only the last validation had them.
        restored.margin_history = {-1.0f, 0.25f};
        restored.reward_accuracy_history = {0.25f, 0.75f};
        restored.val_margin_history = {-0.5f};
        restored.val_reward_accuracy_history = {0.5f};
        const auto continued = cyxwiz::ResumedEpochs(restored);
        Check(continued.size() == 4 && !continued[0].has_margin && !continued[1].has_margin &&
                  !continued[1].has_val_margin && continued[2].has_margin && continued[2].train_margin == -1.0 &&
                  continued[3].train_reward_accuracy == 0.75 && continued[3].has_val_margin &&
                  continued[3].val_margin == -0.5 && continued[3].val_reward_accuracy == 0.5,
              "short preference histories cover the latest training and validation epochs");
        restored.val_reward_accuracy_history.clear();
        const auto incomplete = cyxwiz::ResumedEpochs(restored);
        Check(incomplete.size() == 4 && incomplete[3].has_margin && !incomplete[3].has_val_margin,
              "an incomplete validation pair cannot plot a missing reward as negative accuracy");
    }

    fs::remove_all(work);
    if (g_failures > 0) {
        std::cout << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "Resume a run: presentation passed\n";
    return 0;
}
