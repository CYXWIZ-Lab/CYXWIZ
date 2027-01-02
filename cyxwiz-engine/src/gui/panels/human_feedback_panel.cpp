#include "human_feedback_panel.h"

#include "../../core/active_model_use.h"
#include "../../core/async_task_manager.h"
#include "../../core/file_dialogs.h"
#include "../../core/human_feedback.h"
#include "../../core/project_manager.h"
#include "../../core/test_manager.h"
#include "../../core/training_manager.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <imgui.h>
#include <imgui_stdlib.h>
#include <implot.h>
#include <mutex>
#include <random>
#include <thread>
#include <utility>

namespace cyxwiz {
namespace {
namespace fb = feedback;

void Text(const std::string& text) {
    ImGui::TextWrapped("%s", text.c_str());
}
void Hint(const std::string& text) {
    ImGui::PushStyleColor(ImGuiCol_Text, ui::CurrentTokens().text_dim);
    Text(text);
    ImGui::PopStyleColor();
}
std::string Fixed(double v, int digits = 4) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.*f", digits, v);
    return buffer;
}
std::string Fraction(int n, int count) {
    return count
               ? Fixed(100.0 * n / count, 1) + "%  (" + std::to_string(n) + "/" + std::to_string(count) + ")"
               : "No comparable pairs";
}
void Next(const char* label, float padding = 34.f) {
    if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + ImGui::CalcTextSize(label).x +
            padding <=
        ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x)
        ImGui::SameLine();
}
template <class Draw> void Card(const char* id, Draw draw) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui::CurrentTokens().bg_panel);
    if (ImGui::BeginChild(id, ImVec2(0, 0),
                          ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding))
        try {
            draw();
        } catch (...) {
            ImGui::EndChild();
            ImGui::PopStyleColor();
            throw;
        }
    ImGui::EndChild();
    ImGui::PopStyleColor();
}
template <class Left, class Right> void Columns(const char* id, float left, Left first, Right second) {
    if (ImGui::GetContentRegionAvail().x < ImGui::GetFontSize() * (left < 0.4f ? 46.f : 34.f)) {
        first();
        second();
    } else if (ImGui::BeginTable(id, 2, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("left", ImGuiTableColumnFlags_WidthStretch, left);
        ImGui::TableSetupColumn("right", ImGuiTableColumnFlags_WidthStretch, 1.f - left);
        try {
            ImGui::TableNextColumn();
            first();
            ImGui::TableNextColumn();
            second();
        } catch (...) {
            ImGui::EndTable();
            throw;
        }
        ImGui::EndTable();
    }
}
struct Worker {
    uint64_t task = 0;
    std::atomic<bool> paused{false}, done{false};
    std::mutex mutex;
    std::string status;
    std::vector<float> train, validation;
    fb::Scorer scorer;
    bool evaluating = false, success = false;
    std::string error;
    std::shared_ptr<ActiveModelUse> claim;
};
} // namespace

struct HumanFeedbackPanel::State {
    int tab = 0, split = 1;
    std::shared_ptr<fb::Pairs> pairs = std::make_shared<fb::Pairs>();
    fb::Summary summary;
    size_t current = 0, remaining = 0;
    fb::Choice vote = fb::Choice::Pending;
    std::string reviewer = "Reviewer 01", note, message;
    fb::Decoder source;
    fb::Options options;
    fb::Scorer scorer;
    std::shared_ptr<Worker> work;
    std::vector<float> training, validation;
    bool dirty = false, failure = false, reveal = false, adding = false;
    std::string draft;

    void Select(size_t i) {
        current = i;
        reveal = true;
        vote = fb::Choice::Pending;
        note.clear();
    }
    void Invalidate() {
        scorer = {};
        training.clear();
        validation.clear();
        split = 1;
    }
    void Notify(std::string text, bool error = false) {
        message = std::move(text);
        failure = error;
    }
    void Import() {
        const auto path = FileDialogs::OpenFile("Open comparison queue", {{"JSON lines", "jsonl"}});
        if (!path) return;
        size_t available;
        auto data = fb::Import(fb::Read(*path), std::random_device{}(), &available);
        pairs = std::make_shared<fb::Pairs>(std::move(data));
        remaining = available;
        summary = fb::Describe(*pairs);
        Invalidate();
        Select(0);
        for (size_t i = 0; i < pairs->size(); ++i) {
            if (pairs->at(i).history.empty()) {
                Select(i);
                break;
            }
        }
        adding = false;
        dirty = false;
        Notify("Loaded " + std::to_string(pairs->size()) + " comparisons.");
    }
    void Review() {
        const bool busy = bool(work);
        const bool empty = pairs->empty();
        Columns(
            "review", .31f,
            [&] {
                Card("queue", [&] {
                    Text("Review queue");
                    ImGui::ProgressBar(empty ? 0.f : float(summary.saved) / float(pairs->size()),
                                       ImVec2(-1, 5), "");
                    Hint(std::to_string(summary.saved) + " / " + std::to_string(pairs->size()) + " reviewed");
                    if (ui::SecondaryButton("Open pairs", !busy, "Finish training first")) {
                        if (dirty)
                            ImGui::OpenPopup("Replace queue");
                        else
                            Import();
                    }
                    if (ImGui::BeginPopup("Replace queue")) {
                        ImGui::TextUnformatted("Unsaved reviews will be lost.");
                        if (ui::DangerButton("Replace queue")) {
                            ImGui::CloseCurrentPopup();
                            ImGui::EndPopup();
                            Import();
                            return;
                        }
                        if (ui::SecondaryButton("Cancel")) ImGui::CloseCurrentPopup();
                        ImGui::EndPopup();
                    }
                    if (!empty) {
                        Next("Add pairs");
                        if (ui::SecondaryButton("Add pairs", !busy, "Finish training first")) adding = true;
                    }
                    Next("Export log");
                    if (ui::SecondaryButton("Export log", !empty, "Open pairs first")) {
                        auto path = FileDialogs::SaveFile("Export reviews", {{"JSON lines", "jsonl"}},
                                                          nullptr, "reviews.jsonl");
                        if (path) {
                            fb::Write(*path, fb::Export(*pairs));
                            dirty = false;
                            Notify("Review log saved.");
                        }
                    }
                    if (empty) return;
                    if (ImGui::BeginChild("items", ImVec2(0, ImGui::GetFontSize() * 13))) {
                        if (reveal) {
                            ImGui::SetScrollY(std::max(0.f, (float(current) - 4.f) *
                                                                ImGui::GetTextLineHeightWithSpacing()));
                            reveal = false;
                        }
                        ImGuiListClipper clip;
                        clip.Begin(static_cast<int>(pairs->size()));
                        while (clip.Step())
                            for (int i = clip.DisplayStart; i < clip.DisplayEnd; ++i) {
                                const auto& item = (*pairs)[i];
                                ImGui::PushID(i);
                                const std::string title =
                                    std::to_string(i + 1) + "   " +
                                    (item.history.empty() ? "Pending" : fb::Label(fb::Decision(item))) +
                                    "   " + item.id.substr(0, item.id.find_first_of("\r\n"));
                                const ImVec2 at = ImGui::GetCursorScreenPos();
                                if (ImGui::Selectable("##pair", current == size_t(i))) Select(i);
                                const auto& colors = ui::CurrentTokens();
                                ImGui::GetWindowDrawList()->AddText(
                                    at,
                                    ImGui::GetColorU32(current == size_t(i) ? colors.accent_text
                                                                            : colors.text),
                                    title.c_str());
                                if (ImGui::IsItemHovered()) {
                                    ImGui::BeginTooltip();
                                    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 25.f);
                                    ImGui::TextUnformatted(item.id.c_str());
                                    ImGui::TextUnformatted(item.prompt.c_str());
                                    ImGui::PopTextWrapPos();
                                    ImGui::EndTooltip();
                                }
                                ImGui::PopID();
                            }
                    }
                    ImGui::EndChild();
                });
                Card("counts", [&] {
                    Text("Training data");
                    for (int i = 0; i < 3; ++i)
                        ImGui::TextWrapped("%s   %zu ranked", fb::Label(static_cast<fb::Split>(i)),
                                           summary.ranked[i]);
                    ImGui::TextWrapped("Ties %zu    Abstentions %zu    Disagreements %zu", summary.ties,
                                       summary.abstentions, summary.conflicts);
                    Hint("Only agreed preferences enter training.");
                });
            },
            [&] {
                if (empty || adding) {
                    Card("start", [&] {
                        Text("Review two anonymous answers per prompt");
                        Hint("Open a JSONL file or paste rows below. Each row needs id, prompt, source, "
                             "template and split "
                             "(train, validation or test). Supply a and b for blind "
                             "review or chosen and rejected "
                             "for ranked pairs.");
                        Text("The model receives the prompt as written. Use one template "
                             "version throughout.");
                        const char* example =
                            R"({"id":"p1","prompt":"What is 2 + 2?","a":"4","b":"5","source":"practice","template":"raw-v1","split":"train"})";
                        if (ui::LinkButton("Copy example row")) ImGui::SetClipboardText(example);
                        ImGui::InputTextMultiline("##rows", &draft, ImVec2(-1, ImGui::GetFontSize() * 8));
                        if (ui::PrimaryButton("Append to queue", !busy && !draft.empty(),
                                              busy ? "Finish training first"
                                                   : "Paste one comparison per line")) {
                            const auto first = pairs->size();
                            fb::Append(*pairs, draft, std::random_device{}(), &remaining);
                            summary = fb::Describe(*pairs);
                            Select(first);
                            Invalidate();
                            draft.clear();
                            adding = false;
                            dirty = true;
                            Notify("Comparisons added. Export the log before closing.");
                        }
                        if (!empty) {
                            Next("Cancel");
                            if (ui::SecondaryButton("Cancel")) adding = false;
                        }
                    });
                    return;
                }
                auto& p = pairs->at(current);
                Card("comparison", [&] {
                    ImGui::TextWrapped("Blind review    Pair %zu of %zu", current + 1, pairs->size());
                    Hint("Prompt");
                    Text(p.prompt);
                    ImGui::Spacing();
                    Text("Which response is better?");
                    Hint("Compare accuracy, relevance and clarity. The order is "
                         "randomized.");
                    ImGui::BeginDisabled(busy);
                    const auto& colors = ui::CurrentTokens();
                    ImGui::PushStyleColor(ImGuiCol_FrameBg, colors.bg_raised);
                    auto answer = [&](const char* name, bool reverse) {
                        const auto v = reverse ? fb::Choice::Second : fb::Choice::First;
                        ImGui::PushStyleColor(ImGuiCol_ChildBg,
                                              vote == v ? colors.bg_raised : colors.bg_window);
                        if (ImGui::BeginChild(name, ImVec2(0, 0),
                                              ImGuiChildFlags_AutoResizeY |
                                                  ImGuiChildFlags_AlwaysUseWindowPadding)) {
                            if (ImGui::RadioButton(name, vote == v)) vote = v;
                            Text(reverse ? p.second : p.first);
                            if (!busy && ImGui::IsWindowHovered() &&
                                ImGui::IsMouseClicked(ImGuiMouseButton_Left))
                                vote = v;
                        }
                        ImGui::EndChild();
                        ImGui::PopStyleColor();
                    };
                    Columns(
                        "answers", .5f, [&] { answer("Response A", p.swapped); },
                        [&] { answer("Response B", !p.swapped); });
                    if (ImGui::RadioButton("Tie", vote == fb::Choice::Tie)) vote = fb::Choice::Tie;
                    Next("Abstain");
                    if (ImGui::RadioButton("Abstain", vote == fb::Choice::Abstain))
                        vote = fb::Choice::Abstain;
                    Hint("Review note (optional)");
                    ImGui::InputTextMultiline("##note", &note, ImVec2(-1, ImGui::GetFontSize() * 3));
                    Hint("Reviewer alias");
                    ImGui::SetNextItemWidth(-1);
                    ImGui::InputText("##alias", &reviewer);
                    ImGui::PopStyleColor();
                    ImGui::EndDisabled();
                    if (ui::SecondaryButton("Next pair")) Select((current + 1) % pairs->size());
                    Next("Save and next", 48.f);
                    const bool ready = !busy && vote != fb::Choice::Pending && !reviewer.empty();
                    if (ui::PrimaryButton("Save and next", ready,
                                          busy ? "Finish training first"
                                               : "Choose a response and enter an alias")) {
                        const auto before = fb::Decision(p);
                        fb::Record(p, reviewer, vote, note, &remaining);
                        summary.Replace(p.split, before, fb::Decision(p));
                        dirty = true;
                        Invalidate();
                        Notify("Review saved in memory. Export the log before closing.");
                        size_t next = (current + 1) % pairs->size();
                        if (summary.saved != pairs->size()) {
                            while (!pairs->at(next).history.empty())
                                next = (next + 1) % pairs->size();
                        } else
                            tab = 1;
                        Select(next);
                    }
                });
                if (ImGui::CollapsingHeader("Reviewer and provenance")) {
                    Text("Pair " + p.id + " / prompt " + p.prompt_id);
                    Text(p.source + " / " + p.format + " / " + fb::Label(p.split));
                    Text(fb::Label(fb::Decision(p)));
                    Hint("The latest decision per alias counts. Disagreements are held "
                         "for review.");
                    for (const auto& r : p.history)
                        Text(r.reviewer + " / " + fb::Label(r.choice) + " / " + r.time + "  " + r.note);
                }
            });
    }

    void Start(bool test) {
        if (work) return;
        auto w = std::make_shared<Worker>();
        std::string why;
        w->claim = ActiveModelUse::TryClaim("Reward training", TrainingManager::Instance().IsTrainingActive(),
                                            TestManager::Instance().IsTestingActive(), &why);
        if (!w->claim) {
            Notify(why, true);
            return;
        }
        w->evaluating = test;
        if (test) w->scorer = scorer;
        source.project_root = ProjectManager::Instance().GetProjectRoot();
        std::weak_ptr<const void> owner = w;
        w->task = AsyncTaskManager::Instance().RunAsync(
            test ? "Evaluate reward scorer" : "Train reward scorer",
            [w, data = std::shared_ptr<const fb::Pairs>(pairs), model = source,
             config = options](LambdaTask& task) {
                fb::Hooks hooks;
                hooks.cancelled = [&] {
                    while (w->paused && !task.IsCancelRequested())
                        std::this_thread::sleep_for(std::chrono::milliseconds(80));
                    return task.IsCancelRequested();
                };
                hooks.status = [&](const std::string& text) {
                    std::lock_guard<std::mutex> lock(w->mutex);
                    w->status = text;
                };
                hooks.epoch = [&](const fb::Epoch& e) {
                    std::lock_guard<std::mutex> lock(w->mutex);
                    w->train.push_back(static_cast<float>(e.train.loss));
                    w->validation.push_back(static_cast<float>(e.validation.loss));
                };
                if (w->evaluating)
                    w->scorer.test = fb::Evaluate(model, *data, w->scorer, hooks);
                else
                    w->scorer = fb::Train(model, *data, config, hooks);
            },
            nullptr,
            [w](bool success, const std::string& error) {
                w->success = success;
                w->error = error;
                w->claim.reset();
                w->done.store(true);
            },
            owner);
        work = std::move(w);
        Notify("");
    }
    void Poll() {
        if (!work || !work->done.load()) return;
        auto finished = std::move(work);
        if (!finished->success) {
            Notify(finished->error.empty() ? "Run stopped." : finished->error, true);
            return;
        }
        scorer = std::move(finished->scorer);
        if (!finished->evaluating) {
            training = std::move(finished->train);
            validation = std::move(finished->validation);
        }
        split = finished->evaluating ? 2 : 1;
        Notify(finished->evaluating ? "Held-out evaluation complete."
                                    : "Training complete. Best validation epoch selected.");
    }
    void Charts(const std::vector<float>& t, const std::vector<float>& v) const {
        if (t.empty()) return;
        ImGui::TextWrapped("Epoch %zu    Training %.5f    Validation %.5f", t.size(), t.back(), v.back());
        if (ImPlot::BeginPlot("Pair loss", ImVec2(-1, 235))) {
            ImPlot::SetupAxes("Epoch", "Mean loss", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            ImPlot::PlotLine("Training", t.data(), int(t.size()), 1.0, 1.0);
            ImPlot::PlotLine("Validation", v.data(), int(v.size()), 1.0, 1.0);
            ImPlot::EndPlot();
        }
    }
    void Progress() {
        const auto& w = *work;
        if (w.paused) Text("Paused");
        {
            std::lock_guard<std::mutex> lock(work->mutex);
            Hint(w.status);
            if (!w.evaluating) {
                ImGui::ProgressBar(float(w.train.size()) / float(options.epochs), ImVec2(-1, 6), "");
                Charts(w.train, w.validation);
            }
        }
        if (ui::SecondaryButton(w.paused ? "Resume" : "Pause")) work->paused = !work->paused;
        Next("Stop");
        if (ui::DangerButton("Stop")) {
            work->paused = false;
            AsyncTaskManager::Instance().Cancel(work->task);
        }
    }
    void Train() {
        Columns(
            "setup", .34f,
            [&] {
                Card("decoder", [&] {
                    Text("Frozen decoder + scalar head");
                    Hint("Use a model package or a graph and its exact SFT checkpoint "
                         "folder.");
                    if (ui::SecondaryButton("Open package", !work, "Wait for the active run")) {
                        if (auto file =
                                FileDialogs::OpenFile("Open decoder", {{"CyxWiz model", "cyxmodel"}})) {
                            source = {};
                            source.package = *file;
                            Invalidate();
                        }
                    }
                    if (!source.package.empty()) Hint(source.package);
                    if (ui::SecondaryButton("Choose graph", !work, "Wait for the active run")) {
                        if (auto file =
                                FileDialogs::OpenFile("Choose training graph", {{"Graph", "cyxgraph"}})) {
                            source = {};
                            source.graph = *file;
                            Invalidate();
                        }
                    }
                    if (!source.graph.empty()) {
                        Hint(source.graph);
                        if (ui::SecondaryButton("Checkpoint folder", !work, "Wait for the active run")) {
                            if (auto folder = FileDialogs::SelectFolder("Choose the individual checkpoint")) {
                                source.checkpoint = *folder;
                                Invalidate();
                            }
                        }
                        Hint(source.checkpoint);
                    }
                    ImGui::Spacing();
                    ImGui::BeginDisabled(bool(work));
                    Hint("Epochs");
                    ui::NumberField("##epochs", &options.epochs, 1, 10000, 0, 115);
                    Hint("Learning rate");
                    ui::NumberField("##rate", &options.rate, {1e-7, 1.0, 0.0, "%.7g", 115});
                    ImGui::EndDisabled();
                    Hint("Final EOS state / pairwise logistic loss / full batch");
                    std::string reason = summary.Blocker();
                    if (reason.empty() && source.package.empty() && source.checkpoint.empty())
                        reason = "Choose a frozen model.";
                    if (!work) {
                        if (ui::PrimaryButton("Train scorer", reason.empty(), reason.c_str())) Start(false);
                        if (!reason.empty()) Hint(reason);
                    }
                });
                Card("data", [&] {
                    Text("Ranked pairs");
                    ImGui::TextWrapped("Train %zu    Validation %zu    Test %zu", summary.ranked[0],
                                       summary.ranked[1], summary.ranked[2]);
                    Hint("Prompt groups are checked for overlap after tokenization.");
                });
            },
            [&] {
                Card("fit", [&] {
                    Text("Training dashboard");
                    if (work)
                        Progress();
                    else if (!scorer.epoch) {
                        Hint("The frozen decoder encodes each answer once. A linear head "
                             "learns to score the "
                             "preferred answer higher. Validation selects the "
                             "lowest-loss checkpoint. "
                             "The test set stays separate until you request evaluation.");
                    } else {
                        ImGui::TextWrapped("Selected epoch %d    Validation loss %.5f", scorer.epoch,
                                           scorer.best.validation.loss);
                        Charts(training, validation);
                        if (ui::SecondaryButton("Evaluate")) tab = 2;
                    }
                });
                if (scorer.epoch && ImGui::CollapsingHeader("Checkpoint and compute details")) {
                    Text(scorer.device);
                    ImGui::TextWrapped("%zu trainable weights, learning rate %.7g", scorer.weights.size(),
                                       scorer.options.rate);
                    Text("Template " + scorer.format);
                    Text("Decoder " + scorer.decoder_id);
                    Text("Tokenizer " + scorer.tokenizer_id);
                    Text("Comparisons " + scorer.dataset_id);
                }
            });
    }
    void Evaluate() {
        if (work) {
            Progress();
            return;
        }
        if (!scorer.epoch) {
            Hint("Train a scorer to unlock evaluation.");
            if (ui::SecondaryButton("Go to training")) tab = 1;
            return;
        }
        Columns(
            "report", .32f,
            [&] {
                Card("selected", [&] {
                    Text("Selected scorer");
                    ImGui::TextWrapped("Epoch %d    %zu weights", scorer.epoch, scorer.weights.size());
                    Hint(scorer.device);
                    if (ui::PrimaryButton("Export frozen scorer", scorer.test.count > 0,
                                          "Run the held-out test first")) {
                        if (auto file =
                                FileDialogs::SaveFile("Export reward scorer", {{"Reward scorer", "json"}},
                                                      nullptr, "reward.json")) {
                            const auto bytes = fb::Freeze(scorer);
                            (void)fb::Restore(bytes);
                            fb::Write(*file, bytes);
                            Notify("Frozen scorer saved. Keep its source decoder and "
                                   "tokenizer.");
                        }
                    }
                    if (ui::LinkButton("Back to training")) tab = 1;
                });
            },
            [&] {
                Card("metrics", [&] {
                    Text("Ranking quality");
                    ImGui::PushStyleColor(ImGuiCol_FrameBg, ui::CurrentTokens().bg_raised);
                    for (int i = 0; i < 3; ++i) {
                        const char* label = i == 0 ? "Training" : i == 1 ? "Validation" : "Held-out test";
                        if (i) Next(label);
                        if (ImGui::RadioButton(label, split == i)) split = i;
                    }
                    ImGui::PopStyleColor();
                    const auto& m = split == 0   ? scorer.best.train
                                    : split == 1 ? scorer.best.validation
                                                 : scorer.test;
                    if (m.count == 0) {
                        Hint("Evaluate the selected epoch on previously unseen prompts. "
                             "Repeated tuning on test "
                             "results can bias estimates.");
                        if (ui::PrimaryButton("Run held-out test")) Start(true);
                        return;
                    }
                    Text("Human agreement   " + Fraction(m.wins, m.count));
                    ImGui::ProgressBar(float(m.wins) / float(m.count), ImVec2(-1, 7), "");
                    ImGui::TextWrapped("Pair loss %.5f    Mean margin %+.5f    Score ties %d", m.loss,
                                       m.margin, m.ties);
                    ImGui::Spacing();
                    Text("Length bias check");
                    Text(m.unequal ? "Longer answer ranked higher   " + Fraction(m.longer, m.unequal)
                                   : "All responses have equal token lengths.");
                    Hint("Length comparisons exclude equal token counts. Check matched "
                         "examples before using this "
                         "as a policy reward.");
                    if (ImGui::CollapsingHeader("How to read scores"))
                        Text("Agreement counts strict wins only. Positive margins mean "
                             "the preferred answer scored "
                             "higher. This differs from DPO gains against the reference "
                             "policy.");
                });
            });
    }
    void Render() {
        Poll();
        for (int i = 0; i < 3; ++i) {
            const char* name = i == 0 ? "Review pairs" : i == 1 ? "Train scorer" : "Evaluate";
            if (i) Next(name);
            if (i == tab) {
                if (ui::SecondaryButton(name)) tab = i;
            } else if (ui::LinkButton(name))
                tab = i;
        }
        if (dirty) Hint("Unsaved reviews. Export the log to keep them.");
        if (!message.empty()) {
            const auto& t = ui::CurrentTokens();
            ImGui::PushStyleColor(ImGuiCol_Text, failure ? t.error : t.success);
            Text(message);
            ImGui::PopStyleColor();
        }
        ImGui::Spacing();
        if (tab == 0)
            Review();
        else if (tab == 1)
            Train();
        else
            Evaluate();
    }
};

HumanFeedbackPanel::HumanFeedbackPanel() : state_(std::make_unique<State>()) {}
HumanFeedbackPanel::~HumanFeedbackPanel() {
    if (state_->work) {
        state_->work->paused = false;
        AsyncTaskManager::Instance().Cancel(state_->work->task);
    }
}
void HumanFeedbackPanel::Render() {
    try {
        state_->Render();
    } catch (const std::exception& e) {
        state_->Notify(e.what(), true);
    }
}

} // namespace cyxwiz
