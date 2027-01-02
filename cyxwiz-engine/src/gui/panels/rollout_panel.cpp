#include "grpo_panel.h"
#include "language_ppo_panel.h"
#include "rollout_panel_ui.h"
#include "rollout_panel.h"
#include "../../core/language_model_chat.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/active_model_use.h"
#include "../../core/async_task_manager.h"
#include "../../core/file_dialogs.h"
#include "../../core/project_manager.h"
#include "../../core/rollout_presentation.h"
#include "../../core/test_manager.h"
#include "../../core/training_manager.h"

#include <imgui.h>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <string_view>

namespace cyxwiz {
namespace {
namespace ro = rollout;
namespace view = rollout::presentation;
using namespace rollout_ui;
struct Work {
    uint64_t id = 0;
    std::shared_ptr<ActiveModelUse> claim;
    std::atomic<bool> paused{false}, done{false};
    bool ok = false, exporting = false;
    std::mutex mutex;
    size_t count = 0, total = 0;
    std::string status, error;
    ro::Result result;
};
void Spread(const ro::Group& g, const ro::Metrics& m) {
    const auto a = ImGui::GetCursorScreenPos();
    const float length = std::max(12.f, ImGui::GetContentRegionAvail().x);
    const float y = a.y + ImGui::GetTextLineHeight() * .53f;
    auto* list = ImGui::GetWindowDrawList();
    list->AddLine({a.x + 4, y}, {a.x + length - 4, y}, ImGui::GetColorU32(ImGuiCol_Border), 2);
    for (const auto& answer : g.answers)
        list->AddCircleFilled({a.x + 4 + (length - 8) * view::Coordinate(answer.reward, m), y}, 3.5f,
                              ImGui::GetColorU32(ImGuiCol_CheckMark));
    ImGui::Dummy({length, ImGui::GetTextLineHeight()});
}
} // namespace

struct RolloutPanel::State {
    std::unique_ptr<GrpoPanel> grpo_panel;
    std::unique_ptr<LanguagePpoPanel> ppo_panel;
    ro::Request inputs;
    bool same = true;
    int reward_source = 0, tab = 0, group = 0, slot = 0;
    ro::Result batch;
    std::shared_ptr<Work> work;
    std::string message;
    bool error = false;
    int scenario = 0;
    std::string diagnosis;

    ro::Request Resolve() const {
        auto q = inputs;
        if (same) q.reference = q.policy;
        if (reward_source != 2) q.reward = reward_source == 0 ? q.reference : q.policy;
        for (auto model : {&q.policy, &q.reference, &q.reward})
            model->project_root = ProjectManager::Instance().GetProjectRoot();
        return q;
    }
    void Invalidate() {
        batch.reset();
        scenario = tab = group = slot = 0;
        diagnosis.clear();
        message.clear();
        error = false;
    }
    void Start(const std::string& path = {}) {
        if (work) return;
        auto w = std::make_shared<Work>();
        w->exporting = !path.empty();
        if (w->exporting && !batch) return;
        auto request = Resolve();
        if (!w->exporting) {
            w->claim =
                ActiveModelUse::TryClaim("Policy rollouts", TrainingManager::Instance().IsTrainingActive(),
                                         TestManager::Instance().IsTestingActive(), &message);
            if (!w->claim) {
                error = true;
                return;
            }
        }
        std::weak_ptr<const void> owner = w;
        w->id = AsyncTaskManager::Instance().RunAsync(
            w->exporting ? "Export rollouts" : "Collect policy rollouts",
            [w, request, path, data = w->exporting ? batch : ro::Result{}](LambdaTask& task) {
                if (w->exporting) {
                    ro::ExportFile(*data, request, path);
                    return;
                }
                ro::Hooks h;
                h.cancelled = [&] {
                    while (w->paused && !task.IsCancelRequested())
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    return task.IsCancelRequested();
                };
                h.progress = [&](const std::string& text, size_t n, size_t total) {
                    std::lock_guard<std::mutex> lock(w->mutex);
                    w->count = n;
                    w->total = total;
                    w->status = text;
                };
                w->result = ro::Collect(request, h);
            },
            nullptr,
            [w](bool ok, const std::string& err) {
                w->claim.reset();
                w->ok = ok;
                w->error = err;
                w->done.store(true);
            },
            owner);
        if (!w->exporting) Invalidate();
        work = std::move(w);
        message.clear();
        error = false;
    }
    void Poll() {
        if (!work || !work->done.load()) return;
        auto w = std::move(work);
        error = !w->ok;
        if (error) {
            message = w->error.empty() ? "Stopped. Partial batch discarded." : w->error;
            return;
        }
        if (w->exporting) {
            message = "Batch exported. Token IDs can reveal prompt and answer text.";
            return;
        }
        batch = std::move(w->result);
        message = "Collection complete. Inspect an answer or verify the batch.";
    }
    void Progress() {
        if (work->exporting) {
            Hint("Checking source identities and writing the batch...");
            return;
        }
        size_t n, total;
        std::string status;
        {
            std::lock_guard<std::mutex> lock(work->mutex);
            n = work->count;
            total = work->total;
            status = work->status;
        }
        ImGui::TextWrapped("%s   %zu / %zu   %s", work->paused ? "Paused" : "Collecting", n, total,
                           status.c_str());
        ImGui::ProgressBar(total ? float(n) / float(total) : 0, ImVec2(-1, 6), "");
        if (ui::SecondaryButton(work->paused ? "Resume" : "Pause")) work->paused = !work->paused;
        Next();
        if (ui::DangerButton("Stop")) {
            AsyncTaskManager::Instance().Cancel(work->id);
            work->paused = false;
        }
    }
    // Each loader resolves an explicit graph/checkpoint pair or one model package.
    void Source(const char* name, feedback::Decoder& d) {
        Card(name, [&] {
            Text(name);
            if (ui::SecondaryButton("Graph")) {
                if (auto p = FileDialogs::OpenFile("Select decoder graph", {{"Graph", "cyxgraph"}})) {
                    d = {};
                    d.graph = *p;
                    Invalidate();
                }
            }
            Next(120);
            if (ui::SecondaryButton("Checkpoint", !d.graph.empty(), "Choose a graph first")) {
                if (auto p = FileDialogs::SelectFolder("Select individual checkpoint")) {
                    d.checkpoint = *p;
                    Invalidate();
                }
            }
            Next(100);
            if (ui::SecondaryButton("Package")) {
                if (auto p = FileDialogs::OpenFile("Open decoder package", {{"Model", "cyxmodel"}})) {
                    d = {};
                    d.package = *p;
                    Invalidate();
                }
            }
            if (!d.graph.empty()) SourceLabel(d.graph);
            if (!d.checkpoint.empty()) SourceLabel(d.checkpoint);
            if (!d.package.empty()) SourceLabel(d.package);
        });
    }
    void Setup() {
        Source("Sampling policy", inputs.policy);
        if (ImGui::Checkbox("Same frozen reference", &same)) Invalidate();
        if (!same) Source("Frozen reference", inputs.reference);
        Card("reward", [&] {
            if (ui::SecondaryButton("Reward scorer")) {
                if (auto p = FileDialogs::OpenFile("Frozen reward scorer", {{"Reward", "json"}})) {
                    inputs.scorer = *p;
                    Invalidate();
                }
            }
            if (!inputs.scorer.empty()) SourceLabel(inputs.scorer);
            Hint("Decoder used to train the scorer");
            ImGui::SetNextItemWidth(-1);
            if (ImGui::Combo("##reward_decoder", &reward_source, "Reference\0Policy\0Separate decoder\0"))
                Invalidate();
        });
        if (reward_source == 2) Source("Reward decoder", inputs.reward);
        Card("prompts", [&] {
            if (ui::SecondaryButton("Open prompts")) {
                if (auto p = FileDialogs::OpenFile("Choose prompt dataset", {{"Prompt set", "jsonl"}})) {
                    inputs.prompts = *p;
                    Invalidate();
                }
            }
            if (!inputs.prompts.empty())
                SourceLabel(inputs.prompts);
            else
                Hint("One JSONL row per prompt with id, prompt and template.");
            if (ui::LinkButton("Copy example row"))
                ImGui::SetClipboardText(R"({"id":"p1","prompt":"What is 2 + 2?","template":"raw-v1"})");
            auto number = [&](const char* label, int& value, int hi) {
                Hint(label);
                const int prev = value;
                ImGui::PushID(label);
                ui::NumberField("##number", &value, 1, hi, 0, 112);
                ImGui::PopID();
                if (value != prev) Invalidate();
            };
            number("Answers per prompt", inputs.per_group, 64);
            number("Token limit", inputs.max_tokens, 8192);
            Hint("Random seed");
            ImGui::SetNextItemWidth(-1);
            if (ImGui::InputScalar("##seed", ImGuiDataType_U32, &inputs.seed)) Invalidate();
            if (ImGui::CollapsingHeader("Sampling and limits")) {
                Hint("Categorical sampling at temperature 1. No ranking filters or penalties. Block PAD, UNK "
                     "and BOS. Allow EOS after one content token.");
                Hint("At most 10,000 prompts, 65,536 answers and 1,048,576 actions. Reserve one final token "
                     "for the scorer.");
            }
        });
    }
    void Groups() {
        if (!batch) {
            Card("intro", [&] {
                Text("Prompt groups");
                Hint("Choose a policy and a frozen reward scorer, then open prompts. The same rollout batch "
                     "can supply future GRPO and PPO updates.");
                Hint("For a baseline, use the same policy and reference. For a trained policy, choose a "
                     "separate frozen reference.");
                if (!work) Text(view::Blocker(Resolve()));
            });
            return;
        }
        const auto& m = batch->metrics;
        Card("totals", [&] {
            ImGui::TextWrapped("%zu responses     %zu action tokens     Mean reward %+.5f", m.responses,
                               m.actions, m.reward);
            ImGui::TextWrapped("%zu EOS     %zu token limit     %zu context limit", m.eos,
                               m.responses - m.eos - m.context, m.context);
        });
        Card("groups", [&] {
            Text("Prompt groups");
            const bool wide = ImGui::GetContentRegionAvail().x > ImGui::GetFontSize() * 32;
            if (ImGui::BeginTable("##promptTable", wide ? 4 : 2,
                                  ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg,
                                  ImVec2(0, ImGui::GetTextLineHeightWithSpacing() * 8))) {
                ImGui::TableSetupScrollFreeze(0, 1);
                ImGui::TableSetupColumn("Prompt", ImGuiTableColumnFlags_WidthStretch, 2);
                if (wide) {
                    ImGui::TableSetupColumn("Answers", ImGuiTableColumnFlags_WidthFixed, 68);
                    ImGui::TableSetupColumn("Reward spread", ImGuiTableColumnFlags_WidthStretch, 1);
                }
                ImGui::TableSetupColumn("Mean", ImGuiTableColumnFlags_WidthFixed, 83);
                ImGui::TableHeadersRow();
                ImGuiListClipper clip;
                clip.Begin(static_cast<int>(batch->groups.size()));
                while (clip.Step())
                    for (int i = clip.DisplayStart; i < clip.DisplayEnd; ++i) {
                        const auto& g = batch->groups[i];
                        const auto s = view::Summary(g);
                        ImGui::PushID(i);
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        std::string label = view::Preview(g.id, 100) + "    " + view::Preview(g.prompt);
                        std::replace(label.begin(), label.end(), '\n', ' ');
                        const auto cell = ImGui::GetCursorScreenPos();
                        if (ImGui::Selectable("##group", i == group, ImGuiSelectableFlags_SpanAllColumns,
                                              ImVec2(0, ImGui::GetTextLineHeight()))) {
                            group = i;
                            slot = 0;
                        }
                        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", label.c_str());
                        ImGui::GetWindowDrawList()->AddText(cell, ImGui::GetColorU32(ImGuiCol_Text),
                                                            label.c_str());
                        if (wide) {
                            ImGui::TableNextColumn();
                            ImGui::Text("%zu / %d", g.answers.size(), batch->snapshot.per_group);
                            ImGui::TableNextColumn();
                            Spread(g, m);
                        }
                        ImGui::TableNextColumn();
                        ImGui::Text("%+.5f", s.mean);
                        ImGui::PopID();
                    }
                ImGui::EndTable();
            }
        });
        const auto& g = batch->groups[group];
        Card("responses", [&] {
            Text("Responses · " + view::Preview(g.id));
            Text(view::Preview(g.prompt, 2048));
            Hint("Select a response to inspect its tokens. Higher rewards reflect the scorer's preference "
                 "within a prompt.");
            for (int i = 0; i < int(g.answers.size()); i++) {
                ImGui::PushID(i);
                const auto& a = g.answers[i];
                if (ui::LinkButton("Inspect")) {
                    slot = i;
                    tab = 1;
                }
                Next(190);
                ImGui::TextWrapped("%d    %+.5f    %s", i + 1, a.reward, ro::Label(a.stop));
                Text(view::Preview(a.text, 4096));
                ImGui::PopID();
            }
        });
    }
    void Identity() {
        if (!ImGui::CollapsingHeader("Model and tokenizer identities")) return;
        const auto& s = batch->snapshot;
        Hint("Policy");
        Text(s.policy);
        Hint("Frozen reference");
        Text(s.reference);
        Hint("Scorer");
        Text(s.scorer);
        Hint("Reward decoder");
        Text(s.reward_decoder);
        Hint("Tokenizer");
        Text(s.tokenizer);
        Hint("Prompt set");
        Text(s.prompt_set);
    }
    void Inspect() {
        const auto& g = batch->groups[group];
        const auto selected = slot;
        const auto& a = g.answers[selected];
        const auto& s = batch->snapshot;
        Card("inspect", [&] {
            Text(view::Preview(g.id) + "   /   " + view::Preview(g.prompt, 4096));
            if (ui::SecondaryButton("Previous", slot > 0, "First answer")) --slot;
            Next();
            if (ui::SecondaryButton("Next", slot + 1 < int(g.answers.size()), "Last answer")) ++slot;
            Next(180);
            ImGui::TextWrapped("Response %d of %zu", selected + 1, g.answers.size());
            Text(view::Preview(a.text, 4096));
            ImGui::TextWrapped("Reward %+.5f    %s    Seed %u    Stream seed %u    %zu draws", a.reward,
                               ro::Label(a.stop), s.seed, a.seed, a.actions.size());
            Hint(a.stop == ro::Stop::Eos ? "EOS was sampled and counts once."
                                         : "The scorer appends EOS. It is excluded from the policy loss.");
        });
        Card("trace", [&] {
            Text("Token trace");
            Hint("Prompt and padding have mask 0. Sampled actions have mask 1. Padding is omitted from "
                 "storage.");
            const bool wide = ImGui::GetContentRegionAvail().x > 530;
            if (ImGui::BeginTable("##tokens", 8,
                                  ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg |
                                      ImGuiTableFlags_SizingFixedFit,
                                  ImVec2(0, ImGui::GetTextLineHeightWithSpacing() * 12))) {
                ImGui::TableSetupScrollFreeze(wide ? 2 : 1, 1);

                for (auto h :
                     {"ID", "Token", "Kind", "Mask", "Old log P", "Replay log P", "Ref. log P", "Ratio"}) {
                    float width = ImGui::CalcTextSize(h).x;
                    if (std::string_view(h) == "ID")
                        width = ImGui::CalcTextSize("0000000").x;
                    else if (std::string_view(h) != "Mask")
                        width = std::max(width, ImGui::CalcTextSize("-00.000000").x);
                    ImGui::TableSetupColumn(h, ImGuiTableColumnFlags_WidthFixed, width + 4);
                }
                ImGui::TableHeadersRow();
                const auto count = g.prompt_ids.size() + a.actions.size();
                auto pad = s.pad >= 0 ? std::min<size_t>(s.context + 1 - count, 1) : 0;
                ImGuiListClipper clip;
                clip.Begin(int(count + pad));
                while (clip.Step())
                    for (int i = clip.DisplayStart; i < clip.DisplayEnd; ++i) {
                        const bool active = g.Mask(i, a);
                        const auto* x = active ? &a.actions[i - g.prompt_ids.size()] : nullptr;
                        const auto id = x ? int64_t(x->id) : size_t(i) == count ? s.pad : g.prompt_ids[i];
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::Text("%lld", static_cast<long long>(id));
                        ImGui::TableNextColumn();
                        auto piece = size_t(i) == count ? "<pad>"
                                                        : view::Preview(batch->tokenizer->TokenText(id), 128);
                        std::replace(piece.begin(), piece.end(), '\n', ' ');
                        ImGui::TextUnformatted(piece.c_str());
                        ImGui::TableNextColumn();
                        ImGui::TextUnformatted(x                    ? (id == s.eos ? "EOS" : "Sampled")
                                               : size_t(i) == count ? "Pad (view)"
                                                                    : "Prompt");
                        ImGui::TableNextColumn();
                        ImGui::Text("%d", int(active));
                        if (x)
                            for (double v : {double(x->old_logp), double(x->replay_logp),
                                             double(x->reference_logp), view::Ratio(*x)}) {
                                ImGui::TableNextColumn();
                                ImGui::Text("%.6f", v);
                            }
                    }
                ImGui::EndTable();
            }
            Hint("Ratio = exp(replay log P - old log P). The frozen reference is separate.");
            Identity();
            if (ui::PrimaryButton("Verify batch##trace", true, "")) tab = 2;
        });
    }
    void Verify() {
        const auto& m = batch->metrics;
        const auto& s = batch->snapshot;
        Columns(
            "##verify",
            [&] {
                Card("snapshot", [&] {
                    Text("Snapshot");
                    Text(s.route);
                    Text("Template · " + s.format);
                    ImGui::TextWrapped("%zu groups without reward spread", m.constant_groups);
                    Hint("Constant rewards give zero relative advantage in GRPO.");
                    Identity();
                    Text("Test a failure");
                    ImGui::SetNextItemWidth(-1);
                    if (ImGui::Combo(
                            "##fault", &scenario,
                            "Original batch\0Stale policy\0Missing answer\0Masked token\0Changed behavior "
                            "log P\0Invalid reference log P\0Non-finite reward\0Changed stream\0"))
                        diagnosis = view::FailurePreview(*batch, scenario);
                    if (scenario) {
                        ImGui::PushStyleColor(ImGuiCol_Text, ui::CurrentTokens().error);
                        Text("Preview blocked · " + diagnosis);
                        ImGui::PopStyleColor();
                        Hint("The original batch is intact. Select Original batch to enable export.");
                    }
                    if (ui::PrimaryButton("Export batch JSON", !work && !scenario,
                                          scenario ? "Return to Original batch" : "Wait for export")) {
                        if (auto file =
                                FileDialogs::SaveFile("Export rollout batch", {{"Rollout batch", "json"}},
                                                      nullptr, "rollouts.json"))
                            Start(*file);
                    }
                    Hint("Exports contain reversible token IDs. Keep the file private.");
                    ImGui::Separator();
                    if (ui::PrimaryButton("Train with GRPO", !work && !scenario,
                                          scenario ? "Return to Original batch" : "Wait for export"))
                        grpo_panel = std::make_unique<GrpoPanel>(Resolve(), batch);
                    Next(155);
                    if (ui::PrimaryButton("Train with PPO", !work && !scenario,
                                          scenario ? "Return to Original batch" : "Wait for export"))
                        ppo_panel = std::make_unique<LanguagePpoPanel>(Resolve(), batch);
                });
            },
            [&] {
                Card("checks", [&] {
                    Text("Batch checks");
                    ImGui::TextColored(ui::CurrentTokens().success, "Verified    %zu actions", m.actions);
                    ImGui::TextWrapped("Maximum |ratio - 1|   %.3g", m.ratio_error);
                    ImGui::TextWrapped("Maximum replay KL   %.3g", m.replay_kl);
                    ImGui::TextWrapped("Mean reference KL   %.6f", m.reference_kl);
                    Hint("Before any update, ratio error must be at most 1e-5 and replay KL at most 1e-6. "
                         "Reference KL can be positive.");
                    ImGui::Separator();
                    ImGui::TextWrapped("%zu complete groups with %d answers each", batch->groups.size(),
                                       s.per_group);
                    Text("Policy identity and random stream seeds checked");
                    Text("Response masks, terminal reasons and rewards checked");
                    Hint("Export verifies the source files again. This collection does not update the "
                         "policy.");
                });
            });
    }
    void Render() {
        Poll();
        if (ppo_panel) {
            if (!ppo_panel->Render()) ppo_panel.reset();
            return;
        }
        if (grpo_panel) {
            if (!grpo_panel->Render()) grpo_panel.reset();
            return;
        }
        Text("Policy rollouts");
        for (int i = 0; i < 3; i++) {
            const char* title = i == 0 ? "Collect" : i == 1 ? "Inspect tokens" : "Verify batch";
            if (i) Next(130);
            if (i == tab) {
                ImGui::PushStyleColor(ImGuiCol_Text, ui::CurrentTokens().success);
                ui::SecondaryButton(title);
                ImGui::PopStyleColor();
            } else if (ui::SecondaryButton(title, i == 0 || bool(batch), "Collect a batch first"))
                tab = i;
        }
        if (!work) {
            Next(145);
            const auto reason = view::Blocker(Resolve());
            if (ui::PrimaryButton("Collect batch", !*reason, reason)) Start();
            if (!work) {
                Next(80);
                if (ui::SecondaryButton("Reset")) {
                    inputs = {};
                    reward_source = 0;
                    same = true;
                    Invalidate();
                }
            }
        }
        if (work) Progress();
        if (!message.empty()) {
            const auto& t = ui::CurrentTokens();
            ImGui::PushStyleColor(ImGuiCol_Text, error ? t.error : t.success);
            Text(message);
            ImGui::PopStyleColor();
        }
        if (tab == 0)
            Columns(
                "##collect",
                [&] {
                    if (!work)
                        Setup();
                    else
                        Hint("Inputs are locked while the worker runs.");
                },
                [&] { Groups(); });
        else if (batch && tab == 1)
            Inspect();
        else if (batch)
            Verify();
    }
};

RolloutPanel::RolloutPanel() : state_(std::make_unique<State>()) {}
RolloutPanel::~RolloutPanel() {
    if (state_->work) {
        AsyncTaskManager::Instance().Cancel(state_->work->id);
        state_->work->paused = false;
    }
}
bool RolloutPanel::InTrainer() const {
    return state_->ppo_panel || state_->grpo_panel;
}
void RolloutPanel::Render() {
    try {
        state_->Render();
    } catch (const std::exception& e) {
        state_->message = e.what();
        state_->error = true;
    }
}
} // namespace cyxwiz
