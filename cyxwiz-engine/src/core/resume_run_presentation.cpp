#include "resume_run_presentation.h"

#include "graph_compiler.h"
#include "graph_run_identity.h"
#include "loss_node_types.h"
#include "language_model_checkpoints.h"
#include "run_limit.h"
#include "run_measure.h"
#include "training_parameter_contract.h"
#include "validated_epochs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <charconv>
#include <limits>

namespace cyxwiz {
namespace {

constexpr const char* kDot = " \xC2\xB7 ";

int IntParameter(const gui::MLNode& node, const char* key, int fallback, std::string& error) {
    const auto it = node.parameters.find(key);
    if (it == node.parameters.end() || it->second.empty()) return fallback;
    const auto& text = it->second;
    const char* end = text.data() + text.size();
    int value = 0;
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < 1) {
        if (error.empty()) error = std::string("Data Loader ") + key + " must be a positive integer";
        return fallback;
    }
    return value;
}

std::string ContinuesAt(int completed_epoch, int next_batch) {
    const auto next_epoch = std::to_string(static_cast<long long>(completed_epoch) + 1);
    if (next_batch > 0)
        return "epoch " + next_epoch + ", after batch " + std::to_string(next_batch);
    return "start of epoch " + next_epoch;
}

std::string LossText(float value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.4f", static_cast<double>(value));
    return text;
}

std::string Capitalised(std::string text) {
    if (!text.empty() && text[0] >= 'a' && text[0] <= 'z') text[0] = static_cast<char>(text[0] - 'a' + 'A');
    return text;
}

std::string DeviceType(const std::string& device) { return device.substr(0, device.find(':')); }

}  // namespace

ResumeRunRequest ResumeRequestFromGraph(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    const TrainingConfiguration defaults;
    ResumeRunRequest request;
    request.graph_fingerprint = TrainingGraphFingerprint(nodes, links);
    request.epochs = defaults.epochs;
    request.batch_size = defaults.batch_size;
    request.grad_accum_steps = defaults.grad_accum_steps;
    for (const auto& node : nodes) {
        if (node.type != gui::NodeType::DataLoader) continue;
        request.epochs = IntParameter(node, "epochs", defaults.epochs, request.invalid_setting);
        request.batch_size = IntParameter(node, "batch_size", defaults.batch_size, request.invalid_setting);
        request.grad_accum_steps = training_contract::ClampGradientAccumulationSteps(
            IntParameter(node, training_contract::kGradientAccumulationStepsKey, defaults.grad_accum_steps,
                         request.invalid_setting));
        std::string refusal;
        request.loader = ReadLoaderSettings(node.parameters, refusal);
        if (request.invalid_setting.empty() && !refusal.empty()) request.invalid_setting = "Data Loader: " + refusal;
        break;
    }
    for (const auto& node : nodes)
        if (IsBuiltInLossNodeType(node.type))
            request.loss_weights[node.id] = LossWeightOf(node.parameters).value_or(1.0f);
    return request;
}

ResumeRunList BuildResumeRunList(const std::filesystem::path& folder, const ResumeRunRequest& now) {
    ResumeRunList list;
    list.folder = folder;
    list.heading = "Resume checkpoints the runs of this graph kept, in " + folder.string();
    list.empty_text = "No run in " + folder.string() +
                      " kept a resume checkpoint. Train keeps one at each epoch end (Data Loader > Checkpoints > "
                      "Keep resume checkpoints), and Stop and keep a checkpoint keeps one where the run stops.";
    for (const CheckpointRunRow& found : ListCheckpointRuns(folder, /*every_resume=*/true)) {
        const CheckpointSummary& summary = found.summary;
        if (summary.format != 2 || summary.kind != CheckpointKind::Resume) continue;
        ResumeRunRow row;
        row.run = found.run;
        row.checkpoint = found.weights;
        row.path = found.folder;
        row.completed_epoch = summary.completed_epoch;
        row.next_batch = summary.next_batch;
        const bool position_ok = row.completed_epoch >= 0 && row.completed_epoch < std::numeric_limits<int>::max() &&
                                 row.next_batch >= 0;
        row.continues_at = position_ok ? ContinuesAt(row.completed_epoch, row.next_batch) : "Invalid position";
        row.saved = found.saved;

        if (!position_ok) {
            row.refusal = "the checkpoint has an invalid epoch or batch position";
        } else if (!now.invalid_setting.empty()) {
            row.refusal = now.invalid_setting;
        } else if (!summary.can_resume) {
            row.refusal = summary.resume_refusal.empty() ? std::string("the checkpoint cannot continue a run")
                                                         : summary.resume_refusal;
        } else {
            // The executor's own check, with what the graph says before its
            // data loads; the rest of the plan is taken as the checkpoint's
            // (it is checked again when the run starts).
            RunIdentity saved_identity;
            saved_identity.graph_fingerprint = summary.graph_fingerprint;
            RunIdentity run_identity;
            run_identity.graph_fingerprint = now.graph_fingerprint;
            TrainingRunPlan plan = summary.plan;
            plan.epochs = now.epochs;
            plan.batch_size = now.batch_size;
            plan.grad_accum_steps = now.grad_accum_steps;
            plan.stop_after_steps = now.loader.stop_after_steps;
            plan.stop_after_minutes = now.loader.stop_after_minutes;
            plan.validation_batch_size = now.loader.validation_batch_size;
            plan.execution_device.clear();
            for (auto& loss : plan.losses) {
                const auto weight = now.loss_weights.find(loss.node_id);
                if (weight != now.loss_weights.end()) loss.weight = static_cast<double>(weight->second);
            }
            const ResumePlanCheck check = CheckResumePlan(saved_identity, summary.plan, run_identity, plan);
            row.refusal = check.refusal;
            if (!check.notes.empty()) row.note = check.notes.front();
            // Where the run is against the epochs the graph trains now.
            if (row.refusal.empty() && now.epochs <= row.completed_epoch)
                row.refusal = "the Data Loader trains " + std::to_string(now.epochs) + " epochs and this run has " +
                              "completed " + std::to_string(row.completed_epoch) + ": raise Epochs to continue it";
            const RunLimit limit = ReachedRunLimit(now.loader, summary.optimizer_step_count, summary.training_seconds);
            if (row.refusal.empty() && limit != RunLimit::None)
                row.refusal = "the run is complete (" + RunLimitWords(RunLimitCode(limit, now.loader)) +
                              "): raise it to continue the run";
        }
        row.can_resume = row.refusal.empty();
        row.exact = row.can_resume && summary.not_exact.empty();
        const std::string device = DeviceType(summary.plan.execution_device);
        if (!row.can_resume) {
            row.status = "Can't resume";
            row.status_tooltip = Capitalised(row.refusal) + ".";
        } else if (row.exact) {
            row.status = "Exact";
            row.status_tooltip = device.empty()
                ? std::string("It continues as if it had never stopped.")
                : "It continues as if it had never stopped, on " + device +
                      " (the device type it trained on); on another device type it continues, not exactly.";
        } else {
            row.status = "Not exact";
            row.status_tooltip = "It continues, but not exactly: " + summary.not_exact + ".";
        }

        row.line = row.run + kDot + "continues at " + row.continues_at;
        if (row.can_resume) {
            row.line += kDot + std::string("trains to epoch ") + std::to_string(now.epochs);
            if (!row.note.empty()) row.line += " (" + row.note + ")";
        } else {
            row.line += kDot + std::string("can't resume: ") + row.refusal;
        }

        const auto add = [&row](const char* label, const std::string& value) {
            if (!value.empty()) row.details.push_back({label, value});
        };
        add("Checkpoint", row.checkpoint);
        add("Folder", row.path.string());
        add("Saved (UTC)", row.saved);
        add("Trained on", summary.plan.execution_device);
        if (summary.plan.epochs > 0) add("Planned", std::to_string(summary.plan.epochs) + " epochs");
        // A run with a measure of its own is judged by it, and may have no
        // validation loss.
        const auto measure = RunMeasureByKey(summary.measure);
        if (summary.best) {
            std::string judged;
            if (measure && summary.best_val_measure)
                judged = " (validation " + MeasureMidName(*measure) + " " + MeasureText(*measure, *summary.best_val_measure) + ")";
            else if (std::isfinite(summary.best->val_loss))
                judged = " (validation loss " + LossText(summary.best->val_loss) + ")";
            add("Best so far", summary.best->folder + judged);
        }
        if (summary.val_loss_known) add("Last validation loss", LossText(summary.val_loss));
        if (measure && summary.last_val_measure)
            add(("Last validation " + MeasureMidName(*measure)).c_str(), MeasureText(*measure, *summary.last_val_measure));
        add("Optimizer", summary.plan.optimizer);
        if (summary.plan.batch_size > 0) add("Batch size", std::to_string(summary.plan.batch_size));
        if (!summary.not_exact.empty()) add("Not exact", summary.not_exact);
        list.rows.push_back(std::move(row));
    }
    return list;
}

std::string ResumeRunBlockedReason(const ResumeRunList& list, const ResumeRunRow* chosen, const std::string& busy) {
    if (!busy.empty()) return busy;
    if (list.rows.empty()) return "No run to resume.";
    if (!chosen) return "Pick a run first.";
    if (!chosen->can_resume) return chosen->status_tooltip;
    return {};
}

std::vector<ResumedEpoch> ResumedEpochs(const TrainingResumeRuntime& restored) {
    std::vector<ResumedEpoch> out;
    const int completed = std::max(0, restored.completed_epoch);
    const auto at = [](const std::vector<float>& series, size_t index) {
        return index < series.size() ? static_cast<double>(series[index]) : -1.0;
    };
    // Earlier checkpoints have losses but no preference series. Continuing
    // appends one metric pair per new loss, so a short series covers the tail.
    const auto preference_at = [](size_t i, size_t losses, const std::vector<float>& margins,
                                  const std::vector<float>& rewards, double& margin, double& reward) {
        if (margins.size() != rewards.size() || margins.size() > losses || i >= losses) return false;
        const size_t first = losses - margins.size();
        if (i < first) return false;
        margin = margins[i - first];
        reward = rewards[i - first];
        return true;
    };
    // The measure's value of entry `i` of a loss history of `losses` entries;
    // a shorter series covers the latest ones, as above.
    const auto measure_at = [](size_t i, size_t losses, const std::vector<float>& values) -> std::optional<double> {
        if (values.empty() || values.size() > losses || i >= losses) return std::nullopt;
        const size_t first = losses - values.size();
        if (i < first || !std::isfinite(values[i - first])) return std::nullopt;
        return static_cast<double>(values[i - first]);
    };
    const auto count = std::min(static_cast<size_t>(completed), restored.loss_history.size());
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        ResumedEpoch e;
        e.epoch = static_cast<int>(i + 1);
        e.train_loss = at(restored.loss_history, i);
        e.train_accuracy = at(restored.accuracy_history, i);
        e.train_mae = at(restored.mae_history, i);
        e.train_rmse = at(restored.rmse_history, i);
        for (const LossPartHistory& loss : restored.loss_histories)
            if (i < loss.train.size()) e.train_losses.push_back(loss.train[i]);
        if (e.train_losses.size() != restored.loss_histories.size()) e.train_losses.clear();
        e.has_margin = preference_at(i, restored.loss_history.size(), restored.margin_history,
                                     restored.reward_accuracy_history, e.train_margin, e.train_reward_accuracy);
        e.train_measure = measure_at(i, restored.loss_history.size(), restored.measure_history);
        out.push_back(std::move(e));
    }
    // The validation series: one entry for each epoch that validated. A run
    // whose Validation classes are not in Train has its measure and no loss.
    const size_t validations =
        restored.val_loss_history.empty() ? restored.val_measure_history.size() : restored.val_loss_history.size();
    for (size_t v = 0; v < validations; ++v) {
        const int epoch = ValidatedEpochOf(restored.validated_epochs, validations, v);
        if (epoch < 1 || static_cast<size_t>(epoch) > out.size()) continue;
        ResumedEpoch& e = out[static_cast<size_t>(epoch - 1)];
        if (restored.val_loss_history.empty()) {
            e.val_measure = measure_at(v, validations, restored.val_measure_history);
            continue;
        }
        e.val_loss = static_cast<double>(restored.val_loss_history[v]);
        e.val_accuracy = at(restored.val_accuracy_history, v);
        e.val_mae = at(restored.val_mae_history, v);
        e.val_rmse = at(restored.val_rmse_history, v);
        for (const LossPartHistory& loss : restored.loss_histories)
            if (v < loss.val.size()) e.val_losses.push_back(loss.val[v]);
        if (e.val_losses.size() != restored.loss_histories.size()) e.val_losses.clear();
        e.has_val_margin = preference_at(v, restored.val_loss_history.size(), restored.val_margin_history,
                                         restored.val_reward_accuracy_history, e.val_margin, e.val_reward_accuracy);
        e.val_measure = measure_at(v, restored.val_loss_history.size(), restored.val_measure_history);
    }
    return out;
}

}  // namespace cyxwiz
