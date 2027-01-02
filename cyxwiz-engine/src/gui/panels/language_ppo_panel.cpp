#include "language_ppo_panel.h"
#include "rollout_panel_ui.h"
#include "../ui_buttons.h"
#include "../ui_widgets.h"
#include "../../core/language_ppo_presentation.h"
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
    std::atomic<bool> paused{false}, saving{false}, done{false};
    std::mutex mutex;
    size_t count = 0, total = 0;
    std::string status, error;
    lmppo::Trace latest;
    std::vector<lmppo::Metrics> pending;
    lmppo::Result result;
};
void Cell(const char *text) {
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(text);
}
void Value(double v) {
    ImGui::TableNextColumn();
    ImGui::Text("%+.5f", v);
}
void Header(std::initializer_list<const char *> names) {

    for (auto name : names)
        ImGui::TableSetupColumn(name, ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 4.55f);
    ImGui::TableHeadersRow();
}
constexpr auto flags =
    ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY | ImGuiTableFlags_BordersInnerV;
} // namespace
struct LanguagePpoPanel::State {
    rollout::Request request;
    rollout::Result first;
    lmppo::Plan plan;
    lmppo::Trace last;
    std::shared_ptr<TrainingJob> job;
    std::vector<lmppo::Metrics> history;
    size_t group = 0, slot = 0;
    int tab = 0;
    bool failed = false;
    std::string message, candidate, restart;
    bool ratios = false;

    const rollout::Batch &Batch() const { return *first; }
    std::string Problem() const {
        if (!request.policy.package.empty() || request.policy.checkpoint.empty())
            return "Choose a policy graph and checkpoint. Packages can serve as frozen decoders.";
        return lmppo::Problem(plan, *first);
    }
    void Start(const std::string &parent, const std::string &resume = {}) {
        if (job || !Problem().empty()) return;
        auto w = std::make_shared<TrainingJob>();
        w->claim = ActiveModelUse::TryClaim("PPO training", TrainingManager::Instance().IsTrainingActive(),
                                            TestManager::Instance().IsTestingActive(), &message);
        if (!w->claim) {
            failed = true;
            return;
        }
        std::weak_ptr<const void> owner = w;
        w->id = AsyncTaskManager::Instance().RunAsync(
            "PPO policy training",
            [w, parent, resume, q = request, data = first, p = plan](LambdaTask &task) {
                lmppo::Hooks hooks;
                hooks.worker.cancelled = [&] {
                    while (w->paused && !w->saving && !task.IsCancelRequested())
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    return task.IsCancelRequested();
                };
                hooks.worker.progress = [&](const std::string &text, size_t n, size_t total) {
                    std::lock_guard lock(w->mutex);
                    w->status = text;
                    w->count = n;
                    w->total = total;
                };
                hooks.save = [w] { return w->saving.load(); };
                hooks.report = [&](lmppo::Trace t) {
                    std::lock_guard lock(w->mutex);
                    w->latest = t;
                    if (w->pending.size() == 256) w->pending.erase(w->pending.begin());
                    w->pending.push_back(t->metrics);
                };
                w->result = lmppo::Train(q, data, p, parent, hooks, resume);
            },
            nullptr,
            [w](bool ok, const std::string &error) {
                w->claim.reset();
                if (!ok) w->error = error.empty() ? "Stopped. Candidate discarded." : error;
                w->done = true;
            },
            owner);
        job = w;
        last.reset();
        candidate.clear();
        restart.clear();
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
            restart = w->result.restart;
            failed = candidate.empty() && restart.empty();
            message = failed ? w->error
                      : !restart.empty()
                          ? "Restart saved. Restore with this verified batch and settings."
                          : "Candidate saved. Compare held-out answers before using this policy.";
            job.reset();
        }
    }
    void Stop() {
        if (job) {
            AsyncTaskManager::Instance().Cancel(job->id);
            job->paused = false;
        }
    }
    void Controls(bool narrow) {
        if (narrow && !ImGui::CollapsingHeader("Rollout sources and training settings")) return;
        Card("##training", [&] {
            ImGui::TextColored(ui::CurrentTokens().accent_text, "Rollout sources");
            auto source = [](const char *label, const std::string &path) {
                ImGui::TextDisabled("%s", label);
                Next(135);
                SourceLabel(path);
            };
            source("Policy", request.policy.checkpoint);
            source("Reference", request.reference.package.empty() ? request.reference.checkpoint
                                                                  : request.reference.package);
            source("Scorer", request.scorer);
            source("Device", first->snapshot.route);
            ImGui::Separator();
            ImGui::TextColored(ui::CurrentTokens().accent_text, "Training settings");
            const bool locked = job || last;
            ImGui::BeginDisabled(locked);
            const int cols = ImGui::GetContentRegionAvail().x >= ImGui::GetFontSize() * 15.f ? 2 : 1;
            if (ImGui::BeginTable("##knobs", cols, ImGuiTableFlags_SizingStretchSame)) {
                auto label = [](const char *name) {
                    ImGui::TableNextColumn();
                    Text(name);
                    return std::min(135.f, ImGui::GetContentRegionAvail().x);
                };
                ui::NumberField("##passes", &plan.passes, 1, 12, 0, label("Passes"));
                ui::NumberField("##split", &plan.microbatch, 1, 64, 0, label("Microbatch"));
                auto field = [&](const char *title, const char *id, float &v, double low, double high) {
                    ui::NumberField(id, &v, {low, high, 0, "%.6g", label(title)});
                };
                field("Policy clip", "##clip", plan.clip, .000001, .999999);
                field("Value clip", "##value", plan.value_clip, 0, 1);
                field("Discount", "##gamma", plan.gamma, .000001, 1);
                field("GAE lambda", "##gae", plan.lambda, 0, 1);
                field("KL weight", "##kl", plan.beta, 0, 10);
                field("Value weight", "##vf", plan.value_weight, .000001, 10);
                field("Adam rate", "##lr", plan.rate, 1e-8, 1);
                ImGui::EndTable();
            }
            ImGui::Checkbox("Normalize advantages", &plan.normalize);
            ImGui::Checkbox("Bootstrap token limits", &plan.bootstrap_limit);
            if (first->metrics.context) ImGui::Checkbox("Context ends task", &plan.context_terminal);
            ImGui::EndDisabled();
            Hint(plan.bootstrap_limit
                     ? "A token limit uses the final value and excludes the answer score. Requires remaining "
                       "context."
                     : "EOS and the answer cap complete the task. Only the last action receives the score.");
        });
    }
    void Actions() {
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
            if (!job->saving) {
                if (ui::SecondaryButton(job->paused ? "Resume" : "Pause")) job->paused = !job->paused;
                if (job->paused) {
                    Next(150);
                    if (ui::SecondaryButton("Save and exit")) {
                        job->saving = true;
                        job->paused = false;
                    }
                }
                Next(70);
            }
            if (ui::DangerButton("Stop")) Stop();
            ImGui::TextWrapped("%s   %zu / %zu",
                               job->saving   ? "Saving at step boundary"
                               : job->paused ? "Pause requested"
                                             : status.c_str(),
                               n, total);
        } else {
            if (!last) {
                if (ui::PrimaryButton("Start training", reason.empty(), reason.c_str()))
                    if (auto dir = FileDialogs::SelectFolder("Choose parent folder for the PPO run"))
                        Start(*dir);
                Next(185);
                if (ui::SecondaryButton("Restore restart", reason.empty(), reason.c_str())) {
                    auto path = FileDialogs::SelectFolder("Select the restart/checkpoint folder");
                    if (path)
                        if (auto dir =
                                FileDialogs::SelectFolder("Choose a parent folder for the resumed run"))
                            Start(*dir, *path);
                }
            } else {
                if (!restart.empty()) {
                    if (ui::PrimaryButton("Restore and resume"))
                        if (auto dir =
                                FileDialogs::SelectFolder("Choose a parent folder for the resumed run"))
                            Start(*dir, restart);
                    Next(160);
                }
                if (!job && ui::SecondaryButton("Original batch")) {
                    last.reset();
                    history.clear();
                    message.clear();
                    candidate.clear();
                    restart.clear();
                    tab = 0;
                }
            }
        }
    }
    void Groups() {
        const auto &b = Batch();
        const auto &g = b.groups[group];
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
        Hint(last ? "Select an answer to inspect each sampled action. First adv. refers to the first token."
                  : "Start training to compute frozen returns and advantages.");
        const float line = ImGui::GetTextLineHeightWithSpacing();
        if (ImGui::BeginTable("##answers", 4, flags,
                              {0, line * std::min(10.f, float(g.answers.size() + 2))})) {
            ImGui::TableSetupColumn("Answer", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 15);
            for (auto s : {"Score", "First adv.", "Stop"})
                ImGui::TableSetupColumn(s, ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 6);
            ImGui::TableSetupScrollFreeze(0, 1);
            ImGui::TableHeadersRow();
            for (size_t i = 0; i < g.answers.size(); ++i) {
                auto &a = g.answers[i];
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
                if (lmppo::UsesBootstrap(a, plan))
                    Cell("Excluded");
                else
                    Value(a.reward);
                if (last)
                    Value(last->targets->advantage[last->targets->offsets.at(group * g.answers.size() + i)]);
                else
                    Cell("Pending");
                Cell(rollout::Label(a.stop));
            }
            ImGui::EndTable();
        }
        auto &a = g.answers[slot];
        Text(rollout::presentation::Preview(a.text, 700));
        Hint("Sampled actions only. Prompt, padding and scoring-only EOS are excluded.");
        if (ui::SecondaryButton("Rewards")) ratios = false;
        Next(150);
        if (ui::SecondaryButton("Policy ratios")) ratios = true;
        if (ImGui::BeginTable("##actions", ratios ? 5 : 8, flags,
                              {0, line * std::min(10.f, float(a.actions.size() + 2))})) {
            ImGui::TableSetupScrollFreeze(0, 1);
            if (ratios)
                Header({"Token", "Old log P", "Now log P", "Ref. log P", "Ratio"});
            else
                Header(
                    {"Token", "Score", "KL adjust", "Reward", "Old value", "Value", "Return", "Advantage"});
            ImGuiListClipper clipper;
            clipper.Begin(int(a.actions.size()));
            while (clipper.Step())
                for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                    auto &t = a.actions[i];
                    const auto k = last ? last->targets->offsets.at(group * g.answers.size() + slot) + i : 0;
                    ImGui::TableNextRow();
                    Cell(b.tokenizer ? b.tokenizer->TokenText(t.id).c_str() : std::to_string(t.id).c_str());
                    if (!ratios) {
                        auto entry = lmppo::Credit(a, i, plan);
                        Value(entry.score);
                        Value(entry.adjustment);
                        Value(last ? last->targets->reward[k] : entry.score + entry.adjustment);
                        if (last) {
                            Value(last->targets->old_value[k]);
                            Value(last->value[k]);
                            Value(last->targets->returns[k]);
                            Value(last->targets->advantage[k]);
                        } else
                            for (int col = 0; col < 4; ++col)
                                Cell("Pending");
                        continue;
                    }
                    float now = last ? last->logp[k] : t.replay_logp;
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
            Hint("Start training to inspect policy loss, critic error and update drift.");
            return;
        }
        auto &m = history.back();
        ImGui::TextWrapped("Pass %d / %d    %zu actions    Loss %+.6f", m.pass, plan.passes, m.actions,
                           m.loss);
        ImGui::TextWrapped("Policy clips %zu    Outside range %zu    Value clips %zu", m.clipped, m.outside,
                           m.value_clipped);
        auto chart = [&](const char *label, float lmppo::Metrics::*key) {
            std::vector<float> data;
            for (auto &h : history)
                data.push_back(h.*key);
            ImGui::TextWrapped("%s    %+.6f", label, m.*key);
            if (data.size() > 1) {
                ImGui::PushID(label);
                ImGui::PlotLines("##series", data.data(), int(data.size()), 0, nullptr, FLT_MAX, FLT_MAX,
                                 {-1, 70});
                ImGui::PopID();
            }
        };
        if (ImGui::BeginTable("##plots", ImGui::GetContentRegionAvail().x > ImGui::GetFontSize() * 27 ? 2 : 1,
                              ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableNextColumn();
            ImGui::PushStyleColor(ImGuiCol_PlotLines, ui::CurrentTokens().accent_text);
            chart("Policy loss", &lmppo::Metrics::policy);
            ImGui::PopStyleColor();
            ImGui::TableNextColumn();
            ImGui::PushStyleColor(ImGuiCol_PlotLines, ui::CurrentTokens().success);
            chart("Value loss", &lmppo::Metrics::value);
            ImGui::PopStyleColor();
            ImGui::EndTable();
        }
        if (ImGui::BeginTable(
                "##history", 8, flags,
                {0, ImGui::GetTextLineHeightWithSpacing() * std::min(9.f, float(history.size() + 2))})) {
            ImGui::TableSetupScrollFreeze(0, 1);
            Header({"Pass", "Policy", "Value", "Old-new KL", "Min ratio", "Max ratio", "Clipped", "V clips"});
            for (auto it = history.rbegin(); it != history.rend(); ++it) {
                ImGui::TableNextRow();
                Cell(std::to_string(it->pass).c_str());
                Value(it->policy);
                Value(it->value);
                Value(it->drift);
                Value(it->low);
                Value(it->high);
                Cell(std::to_string(it->clipped).c_str());
                Cell(std::to_string(it->value_clipped).c_str());
            }
            ImGui::EndTable();
        }
        Hint("Clips count actions whose loss changes. Rewards and targets stay fixed for this batch.");
    }
    void Checks() {
        auto &b = Batch();
        ImGui::TextWrapped("Replay ratio error %.3g / 1e-5    Replay KL %.3g / 1e-6", b.metrics.ratio_error,
                           b.metrics.replay_kl);
        ImGui::TextWrapped("%zu tied groups   %zu sampled EOS   %zu context stops", b.metrics.constant_groups,
                           b.metrics.eos, b.metrics.context);
        Hint("The critic reads the prefix before each sampled token. Returns stop at answer boundaries. "
             "Advantages are computed before microbatching.");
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
        Text("Shared decoder and scalar value head");
        ImGui::TextWrapped("One fixed batch    %d Adam steps    Up to %d answers per microbatch", plan.passes,
                           plan.microbatch);
        Hint("A new head starts at zero. A PPO candidate restores its trained head. Recollect fresh answers "
             "before the next training cycle.");
        if (last)
            ImGui::TextWrapped("%zu chunks per pass    Peak logits %.3f MiB", last->metrics.chunks,
                               last->metrics.peak_logits * 4. / 1048576.);
        Text("Checkpoint and resume");
        Hint("Pause holds the job in memory. Save and exit finishes the current step and writes a private "
             "restart with reversible tokens. Restore with the same verified batch, settings and device.");
        Text("Evaluation before promotion");
        Hint("Compare SFT, DPO, GRPO and PPO on unseen prompts. Check blinded votes, task accuracy, "
             "repetition, length bias, latency and memory separately.");
    }
    bool Render() {
        Poll();
        if (ui::SecondaryButton("Back to rollouts", !job, "Stop or finish training first")) return false;
        Next(205);
        ImGui::TextColored(ui::CurrentTokens().accent_text, "PPO training");
        Next(180);
        Actions();
        if (!message.empty()) {
            auto &t = ui::CurrentTokens();
            ImGui::PushStyleColor(ImGuiCol_Text, failed ? t.error : t.success);
            Text(message);
            ImGui::PopStyleColor();
        }
        if (!job && (!candidate.empty() || !restart.empty())) {
            const auto &path = restart.empty() ? candidate : restart;
            if (ui::SecondaryButton("Copy checkpoint path")) ImGui::SetClipboardText(path.c_str());
            Next(135);
            if (ImGui::TreeNode("Location")) {
                Text(path);
                ImGui::TreePop();
            }
        }
        auto &b = Batch();
        const bool narrow = ImGui::GetContentRegionAvail().x < ImGui::GetFontSize() * 55;
        if (ImGui::BeginTable("##stats", narrow ? 2 : 4,
                              ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_RowBg)) {
            auto stat = [](const char *name, const std::string &value) {
                ImGui::TableNextColumn();
                ImGui::TextDisabled("%s", name);
                ImGui::TextUnformatted(value.c_str());
            };
            stat("Responses",
                 std::to_string(b.metrics.responses) + " / " + std::to_string(b.groups.size()) + " prompts");
            stat("Sampled actions",
                 std::to_string(b.metrics.actions) + " / " + std::to_string(b.metrics.eos) + " EOS");
            stat("Update pass",
                 std::to_string(last ? last->metrics.pass : 0) + " / " + std::to_string(plan.passes));
            stat("Policy clips", std::to_string(last ? last->metrics.clipped : 0) + " / " +
                                     std::to_string(b.metrics.actions));
            ImGui::EndTable();
        }
        Columns(
            "##ppo", [&] { Controls(narrow); },
            [&] {
                const char *names[] = {"Token credit", "Update trace", "Checks", "Training plan"};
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
LanguagePpoPanel::LanguagePpoPanel(rollout::Request request, rollout::Result batch)
    : state_(std::make_unique<State>()) {
    state_->request = std::move(request);
    state_->first = std::move(batch);
}
LanguagePpoPanel::~LanguagePpoPanel() {
    state_->Stop();
}
bool LanguagePpoPanel::Render() {
    return state_->Render();
}
} // namespace cyxwiz
