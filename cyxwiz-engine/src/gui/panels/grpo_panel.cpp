#include "grpo_panel.h"
#include "rollout_panel_ui.h"
#include "../ui_buttons.h"
#include "../ui_widgets.h"
#include "../../core/grpo_trainer.h"
#include "../../core/language_model_chat.h"
#include "../../core/rollout_presentation.h"
#include "../../core/active_model_use.h"
#include "../../core/async_task_manager.h"
#include "../../core/file_dialogs.h"
#include "../../core/test_manager.h"
#include "../../core/training_manager.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <mutex>
#include <thread>

namespace cyxwiz {
namespace {
using namespace rollout_ui;
struct TrainingJob {
    uint64_t id = 0;
    std::shared_ptr<ActiveModelUse> claim;
    std::atomic<bool> paused{false}, done{false};
    std::mutex mutex;
    size_t count = 0, total = 0;
    std::string status, error;
    grpo::Trace latest;
    std::vector<grpo::Metrics> pending;
    grpo::Result result;
};
void Cell(const char* text) {
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(text);
}
void Value(double v) {
    ImGui::TableNextColumn();
    ImGui::Text("%+.5f", v);
}
void Header(std::initializer_list<const char*> names) {

    for (auto name : names)
        ImGui::TableSetupColumn(name, ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 5.2f);
    ImGui::TableHeadersRow();
}
constexpr auto flags =
    ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY | ImGuiTableFlags_BordersInnerV;
} // namespace
struct GrpoPanel::State {
    rollout::Request request;
    rollout::Result first;
    grpo::Plan plan;
    grpo::Trace last;
    std::shared_ptr<TrainingJob> job;
    std::vector<grpo::Metrics> history;
    size_t group = 0, slot = 0;
    int tab = 0;
    bool failed = false;
    std::string message, candidate;

    const rollout::Batch& Batch() const { return last ? *last->batch : *first; }
    std::string Problem() const {
        if (!request.policy.package.empty() || request.policy.checkpoint.empty())
            return "Choose a policy graph and checkpoint. Packages can serve as frozen decoders.";
        return grpo::Problem(plan, *first);
    }
    void Start(const std::string& parent) {
        if (job || !Problem().empty()) return;
        auto w = std::make_shared<TrainingJob>();
        w->claim = ActiveModelUse::TryClaim("GRPO training", TrainingManager::Instance().IsTrainingActive(),
                                            TestManager::Instance().IsTestingActive(), &message);
        if (!w->claim) {
            failed = true;
            return;
        }
        std::weak_ptr<const void> owner = w;
        w->id = AsyncTaskManager::Instance().RunAsync(
            "GRPO policy training",
            [w, parent, q = request, data = first, p = plan](LambdaTask& task) {
                rollout::Hooks hooks;
                hooks.cancelled = [&] {
                    while (w->paused && !task.IsCancelRequested())
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    return task.IsCancelRequested();
                };
                hooks.progress = [&](const std::string& text, size_t n, size_t total) {
                    std::lock_guard lock(w->mutex);
                    w->status = text;
                    w->count = n;
                    w->total = total;
                };
                w->result = grpo::Train(q, data, p, parent, hooks, [&](grpo::Trace t) {
                    std::lock_guard lock(w->mutex);
                    w->latest = t;
                    if (w->pending.size() == 256) w->pending.erase(w->pending.begin());
                    w->pending.push_back(t->metrics);
                });
            },
            nullptr,
            [w](bool ok, const std::string& error) {
                w->claim.reset();
                if (!ok) w->error = error.empty() ? "Stopped. Candidate discarded." : error;
                w->done = true;
            },
            owner);
        job = w;
        last.reset();
        candidate.clear();
        history.clear();
        message.clear();
        failed = false;
        tab = 1;
    }
    void Poll() {
        if (!job) return;
        auto w = job;
        bool done = w->done.load();
        {
            std::lock_guard lock(w->mutex);
            if (w->latest) last = w->latest;
            history.insert(history.end(), w->pending.begin(), w->pending.end());
            w->pending.clear();
            if (history.size() > 256) history.erase(history.begin(), history.end() - 256);
        }
        if (done) {
            candidate = w->result.candidate;
            failed = candidate.empty();
            message =
                failed ? w->error : "Candidate saved. Compare held-out answers before using this policy.";
            job.reset();
        }
    }
    void Stop() {
        if (job) {
            AsyncTaskManager::Instance().Cancel(job->id);
            job->paused = false;
        }
    }
    void Controls() {
        Card("##training", [&] {
            Text("Training settings");
            const bool locked = job || last;
            ImGui::BeginDisabled(locked);
            Text("Passes per batch");
            ui::NumberField("##passes", &plan.passes, 1, 12, 0, 115);
            Text("Answers per microbatch");
            ui::NumberField("##split", &plan.microbatch, 1, 64, 0, 115);
            Text("Ratio clip");
            ui::NumberField("##clip", &plan.clip, {.000001, .999999, 0, "%.5g", 115});
            Text("KL weight");
            ui::NumberField("##kl", &plan.beta, {0, 10, 0, "%.5g", 115});
            Text("Loss weighting");
            int weight = plan.per_token ? 1 : 0;
            ImGui::SetNextItemWidth(-1);
            if (ImGui::Combo("##weight", &weight, "Per answer\0Per sampled token\0"))
                plan.per_token = weight != 0;
            Text("Adam learning rate");
            ui::NumberField("##lr", &plan.rate, {1e-8, 1, 0, "%.7g", 115});
            Text("Rollout batches");
            ui::NumberField("##batches", &plan.batches, 1, 1000, 0, 115);
            ImGui::EndDisabled();
            auto reason = Problem();
            if (!reason.empty()) Text(reason);
            if (job) {
                std::string status;
                size_t n, total;
                {
                    std::lock_guard lock(job->mutex);
                    status = job->status;
                    n = job->count;
                    total = job->total;
                }
                ImGui::TextWrapped("%s   %zu / %zu", job->paused ? "Pause requested" : status.c_str(), n,
                                   total);
                ImGui::ProgressBar(total ? float(n) / float(total) : 0, ImVec2(-1, 6), "");
                if (ui::SecondaryButton(job->paused ? "Resume" : "Pause")) job->paused = !job->paused;
                Next(70);
                if (ui::DangerButton("Stop")) Stop();
            } else if (last) {
                if (ui::SecondaryButton("Original batch")) {
                    last.reset();
                    history.clear();
                    message.clear();
                    candidate.clear();
                    tab = 0;
                }
                Hint("Return to the original weights for a new experiment. Saved checkpoints stay on disk.");
            } else {
                if (ui::PrimaryButton("Start training", reason.empty(), reason.c_str()))
                    if (auto folder =
                            FileDialogs::SelectFolder("Choose parent folder for the new GRPO candidate"))
                        Start(*folder);
                Hint("Creates a separate candidate checkpoint. Stop discards unfinished updates.");
            }
        });
    }
    void Groups() {
        const auto& b = Batch();
        const auto& g = b.groups[group];
        if (ImGui::BeginCombo("##groups", g.id.c_str())) {
            ImGuiListClipper clipper;
            clipper.Begin(int(b.groups.size()));
            while (clipper.Step())
                for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; i++) {
                    ImGui::PushID(i);
                    if (ImGui::Selectable(b.groups[i].id.c_str(), group == size_t(i))) {
                        group = i;
                        slot = 0;
                    }
                    ImGui::PopID();
                }
            ImGui::EndCombo();
        }
        Text(rollout::presentation::Preview(g.prompt, 600));
        double sum = 0, squares = 0;
        for (auto& a : g.answers)
            sum += a.reward;
        const double mean = sum / g.answers.size();
        for (auto& a : g.answers)
            squares += (a.reward - mean) * (a.reward - mean);
        const double sd = std::sqrt(squares / g.answers.size());
        ImGui::TextWrapped("Mean %+.4f    Spread %.5f    %zu answers", mean, sd, g.answers.size());
        if (sd <= 1e-8) Hint("Tied group. Only the KL term can contribute.");
        const float line = ImGui::GetTextLineHeightWithSpacing();
        if (ImGui::BeginTable("##answers", 4, flags,
                              {0, line * std::min(10.f, float(g.answers.size() + 2))})) {
            ImGui::TableSetupColumn("Answer", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 15);
            for (auto s : {"Reward", "Advantage", "Stop"})
                ImGui::TableSetupColumn(s, ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 6);
            ImGui::TableSetupScrollFreeze(0, 1);
            ImGui::TableHeadersRow();
            for (size_t i = 0; i < g.answers.size(); ++i) {
                auto& a = g.answers[i];
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::PushID(int(i));
                if (ImGui::Selectable("##row", slot == i, ImGuiSelectableFlags_SpanAllColumns)) slot = i;
                if (slot == i) {
                    auto active = ui::CurrentTokens().success;
                    active.w = .20f;
                    ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1, ImGui::GetColorU32(active));
                }
                ImGui::SameLine();
                ImGui::TextUnformatted(rollout::presentation::Preview(a.text, 96).c_str());
                ImGui::PopID();
                Value(a.reward);
                Value(last ? last->advantages[group * g.answers.size() + i]
                           : (sd > 1e-8 ? (a.reward - mean) / sd : 0));
                Cell(rollout::Label(a.stop));
            }
            ImGui::EndTable();
        }
        auto& a = g.answers[slot];
        Text(rollout::presentation::Preview(a.text, 700));
        Hint("Sampled actions only. Prompt, padding and scoring-only EOS are excluded.");
        if (ImGui::BeginTable("##actions", 5, flags,
                              {0, line * std::min(10.f, float(a.actions.size() + 2))})) {
            ImGui::TableSetupScrollFreeze(0, 1);
            Header({"Token", "Old log P", "Now log P", "Ref. log P", "Ratio"});
            ImGuiListClipper clipper;
            clipper.Begin(int(a.actions.size()));
            while (clipper.Step())
                for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                    auto& t = a.actions[i];
                    float now =
                        last ? last->logp[last->offsets[group * g.answers.size() + slot] + i] : t.replay_logp;
                    ImGui::TableNextRow();
                    Cell(b.tokenizer ? b.tokenizer->TokenText(t.id).c_str() : std::to_string(t.id).c_str());
                    Value(t.old_logp);
                    Value(now);
                    Value(t.reference_logp);
                    Value(std::exp(now - t.old_logp));
                }
            ImGui::EndTable();
        }
    }
    void Trace() {
        if (history.empty()) {
            Hint("Start training to see replay and policy measurements after each update.");
            return;
        }
        const auto& m = history.back();
        ImGui::TextWrapped("Batch %d   Pass %d   Loss %+.6f", m.batch, m.pass, m.loss);
        ImGui::TextWrapped("Sampled KL %.6f    Weighted %.6f    Mean reward %+.4f", m.kl, plan.beta * m.kl,
                           m.reward);
        ImGui::TextWrapped("Ratio %.5f to %.5f    Clipped %zu / %zu", m.low, m.high, m.clipped, m.actions);
        if (history.size() > 1) {
            ImGui::PlotLines("##loss",
                             [](void* data, int i) { return static_cast<State*>(data)->history[i].loss; },
                             this, int(history.size()), 0, "Loss", FLT_MAX, FLT_MAX, {-1, 90});
        }
        Hint("Latest 256 measurements. Pass zero checks a new batch. Rewards stay fixed until resampling.");
        if (ImGui::BeginTable("##history", 7, flags, {0, ImGui::GetTextLineHeightWithSpacing() * 10})) {
            ImGui::TableSetupScrollFreeze(0, 1);
            Header({"Batch", "Pass", "Loss", "KL", "Min ratio", "Max ratio", "Clipped"});
            ImGuiListClipper clipper;
            clipper.Begin(int(history.size()));
            while (clipper.Step())
                for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; i++) {
                    const auto& r = history[history.size() - 1 - i];
                    ImGui::TableNextRow();
                    Cell(std::to_string(r.batch).c_str());
                    Cell(std::to_string(r.pass).c_str());
                    Value(r.loss);
                    Value(r.kl);
                    Value(r.low);
                    Value(r.high);
                    Cell(std::to_string(r.clipped).c_str());
                }
            ImGui::EndTable();
        }
    }
    void Checks() {
        auto& b = Batch();
        ImGui::TextWrapped("Replay ratio error %.3g / 1e-5    Replay KL %.3g / 1e-6", b.metrics.ratio_error,
                           b.metrics.replay_kl);
        ImGui::TextWrapped("%zu tied groups   %zu sampled EOS   %zu context stops", b.metrics.constant_groups,
                           b.metrics.eos, b.metrics.context);
        Hint("Every group is normalized before splitting. Population spread at or below 1e-8 gives zero "
             "advantage. An entirely flat batch blocks training.");
        Text("Frozen inputs");
        for (auto pair : {std::pair{"Behavior", &b.snapshot.policy},
                          {"Reference", &b.snapshot.reference},
                          {"Scorer", &b.snapshot.scorer},
                          {"Reward decoder", &b.snapshot.reward_decoder},
                          {"Tokenizer", &b.snapshot.tokenizer},
                          {"Prompts", &b.snapshot.prompt_set}}) {
            ImGui::Text("%s    %.12s", pair.first, pair.second->c_str());
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", pair.second->c_str());
        }
        Hint("Source files are verified again at admission and before saving. A changed device, source or "
             "initial ratio stops the run.");
    }
    void Plan() {
        Text("One private policy copy");
        SourceLabel(request.policy.checkpoint);
        Text(first->snapshot.route);
        ImGui::TextWrapped("%d Adam updates   %d fresh collections", plan.batches * plan.passes,
                           plan.batches - 1);
        ImGui::TextWrapped("%zu answers per batch    Up to %d per microbatch", first->metrics.responses,
                           plan.microbatch);
        Hint("Lengths are bucketed without padding. Every pass accumulates all microbatches before one "
             "optimizer step. The final replay measures the updated model.");
        Hint("A positive advantage means the scorer preferred this answer over its siblings. Check "
             "correctness separately on unseen prompts.");
        if (last)
            ImGui::TextWrapped("%zu microbatches    Largest logits tensor %.3f MiB", last->metrics.chunks,
                               last->metrics.peak_logits * 4. / 1048576.);
    }
    bool Render() {
        Poll();
        if (ui::SecondaryButton("Back to rollouts", !job, "Stop or finish training first")) return false;
        Next(205);
        Text("GRPO policy training");
        if (!message.empty()) {
            auto& t = ui::CurrentTokens();
            ImGui::PushStyleColor(ImGuiCol_Text, failed ? t.error : t.success);
            Text(message);
            ImGui::PopStyleColor();
        }
        if (!candidate.empty()) {
            Text(candidate);
            if (ui::SecondaryButton("Copy checkpoint path")) ImGui::SetClipboardText(candidate.c_str());
        }
        auto& b = Batch();
        ImGui::TextWrapped("%zu prompts    %zu answers    %zu actions    %zu varying groups", b.groups.size(),
                           b.metrics.responses, b.metrics.actions,
                           b.groups.size() - b.metrics.constant_groups);
        Columns(
            "##grpo", [&] { Controls(); },
            [&] {
                const char* names[] = {"Prompt groups", "Update trace", "Checks", "Training plan"};
                for (int i = 0; i < 4; ++i) {
                    if (i) Next(ImGui::CalcTextSize(names[i]).x + 35);
                    const bool selected = i == tab;
                    if (selected) ImGui::PushID("selected");
                    if (ui::SecondaryButton(names[i])) tab = i;
                    if (selected) {
                        const auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
                        ImGui::GetWindowDrawList()->AddLine({lo.x + 3, hi.y - 1}, {hi.x - 3, hi.y - 1},
                                                            ImGui::GetColorU32(ui::CurrentTokens().success),
                                                            2);
                        ImGui::PopID();
                    }
                }
                Card("##detail", [&] {
                    switch (tab) {
                    case 0:
                        Groups();
                        break;
                    case 1:
                        Trace();
                        break;
                    case 2:
                        Checks();
                        break;
                    default:
                        Plan();
                    }
                });
            });
        return true;
    }
};
GrpoPanel::GrpoPanel(rollout::Request request, rollout::Result batch) : state_(std::make_unique<State>()) {
    state_->request = std::move(request);
    state_->first = std::move(batch);
}
GrpoPanel::~GrpoPanel() {
    state_->Stop();
}
bool GrpoPanel::Render() {
    return state_->Render();
}
} // namespace cyxwiz