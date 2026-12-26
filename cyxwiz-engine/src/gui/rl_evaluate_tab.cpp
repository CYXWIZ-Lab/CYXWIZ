#include "rl_evaluate_tab.h"

#include "../core/async_task_manager.h"
#include "../core/file_dialogs.h"
#include "../core/path_text.h"
#include "../core/project_manager.h"
#include "../core/rl_graph_compile.h"
#include "../core/rl_playback_presentation.h"
#include "../core/sha256_digest.h"
#include "../core/training_activity.h"
#include "../plugin/engine_plugin_context.h"
#include "icons.h"
#include "rl_setting_field.h"
#include "ui_buttons.h"
#include "ui_fonts.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <imgui.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <mutex>
#include <stop_token>
#include <thread>
#include <utility>

namespace gui {

namespace ev = cyxwiz::rl_evaluate;
namespace rl = cyxwiz::rl;
namespace ui = cyxwiz::ui;
using cyxwiz::TaskState;
using cyxwiz::plugin::PluginEnvironmentRegistry;
using cyxwiz::rl::EvaluationPlayer;
using cyxwiz::rl::EvaluationUse;

struct RLEvaluateTab::Job {
    rl::EvaluationRecord record;  // `results`, `complete` and the hashes under the mutex while it runs
    std::vector<Choice> choices;  // by player; a baseline's is empty
    cyxwiz::plugin::PluginEnvironmentInfo info;  // the environment's
    std::shared_ptr<cyxwiz::AsyncTask> task;  // set before it is submitted
    std::mutex mutex;
    size_t done = 0;
    std::string failed;  // why

    size_t Parts() const { return record.spec.players.size() * record.spec.conditions.size(); }
    bool Running() const {
        const TaskState state = task->GetState();
        return state == TaskState::Pending || state == TaskState::Running;
    }
};

namespace {

constexpr float kLabelWidth = 120.0f;
constexpr float kBarWidth = 140.0f;  // how the episodes ended
constexpr float kNarrow = 460.0f;

ImVec4 Colour(ev::Tone tone) {
    const ui::Tokens& t = ui::CurrentTokens();
    switch (tone) {
        case ev::Tone::Good: return t.success;
        case ev::Tone::Caution: return t.warning;
        case ev::Tone::Other: return t.caution;
        case ev::Tone::Plain: break;
    }
    return t.text_faint;
}

std::string Name(const RLEvaluateTab::Choice& choice) {
    const auto name = choice.file.filename().u8string();
    return cyxwiz::rl_playback::PolicyName({name.begin(), name.end()});
}

void Label(const char* text) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", text);
    if (ImGui::GetContentRegionAvail().x > kNarrow - kLabelWidth) ImGui::SameLine(kLabelWidth + ImGui::GetCursorStartPos().x);
}

void Heading(const char* text) {
    ui::FontScope medium(ui::Font::Medium);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(text);
}

void UseChip(EvaluationUse use) {
    const ui::Tokens& t = ui::CurrentTokens();
    ui::Chip(ev::UseText(use), use == EvaluationUse::HeldOut ? t.accent_text : t.text_dim);
}

// How a part's episodes ended, as one bar
void EndingBar(const ev::Cell& cell, const std::vector<ev::Ending>& endings) {
    const ImVec2 size(std::max(60.0f, std::min(kBarWidth, ImGui::GetContentRegionAvail().x)), 9.0f);
    const float line = ImGui::GetTextLineHeight();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(size.x, line));
    ui::Tooltip(cell.hover.c_str());
    int all = 0;
    for (const int n : cell.counts) all += n;
    if (!all) return;
    float x = at.x;
    const float y = at.y + (line - size.y) * 0.5f;
    for (size_t e = 0; e < cell.counts.size() && e < endings.size(); ++e) {
        const float w = size.x * static_cast<float>(cell.counts[e]) / static_cast<float>(all);
        if (w <= 0.0f) continue;
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(x, y), ImVec2(x + w, y + size.y),
                                                  ImGui::GetColorU32(Colour(endings[e].tone)));
        x += w;
    }
}

void Legend(const std::vector<ev::Ending>& endings) {
    const ui::Tokens& t = ui::CurrentTokens();
    const float mark = 9.0f;
    ui::FlowRow row;
    for (const auto& ending : endings) {
        row.Next(mark + t.space_sm + ImGui::CalcTextSize(ending.text.c_str()).x);
        ImGui::BeginGroup();
        const ImVec2 at = ImGui::GetCursorScreenPos();
        const float y = at.y + (ImGui::GetTextLineHeight() - mark) * 0.5f;
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(at.x, y), ImVec2(at.x + mark, y + mark),
                                                  ImGui::GetColorU32(Colour(ending.tone)), 2.0f);
        ImGui::Dummy(ImVec2(mark, ImGui::GetTextLineHeight()));
        ImGui::SameLine(0.0f, t.space_sm);
        ImGui::TextColored(t.text_dim, "%s", ending.text.c_str());
        ImGui::EndGroup();
    }
}

// A table that scrolls sideways in a narrow window, as high as its rows
bool BeginWideTable(const char* id, int columns, size_t rows, float min_width) {
    const float room = ImGui::GetContentRegionAvail().x;
    ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_NoPadOuterX;
    if (room >= min_width) return ImGui::BeginTable(id, columns, flags | ImGuiTableFlags_SizingStretchProp);
    const float row = std::max(ImGui::GetFrameHeight(), ImGui::GetTextLineHeight()) + ImGui::GetStyle().CellPadding.y * 2.0f;
    const float height = row * static_cast<float>(rows + 2) + ImGui::GetStyle().ScrollbarSize;
    return ImGui::BeginTable(id, columns, flags | ImGuiTableFlags_ScrollX | ImGuiTableFlags_SizingFixedFit, ImVec2(0.0f, height));
}

// A column of right-aligned numbers under `heading`. Its width is set: measured
// from what is drawn, text at its right edge would keep the column wide.
void NumberColumn(const std::string& heading, const std::string& id) {
    const float width = std::max(ImGui::CalcTextSize(heading.c_str()).x, ImGui::CalcTextSize("-00000.0").x);
    ImGui::TableSetupColumn((heading + "###" + id).c_str(), ImGuiTableColumnFlags_WidthFixed, width);
}

void RightText(const std::string& text, const ImVec4& colour) {
    const float gap = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(text.c_str()).x;
    if (gap > 0.0f) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + gap);
    ImGui::TextColored(colour, "%s", text.c_str());
}

}  // namespace

RLEvaluateTab::RLEvaluateTab() = default;
RLEvaluateTab::~RLEvaluateTab() { Stop(); }

void RLEvaluateTab::Stop() {
    if (job_ && job_->Running()) job_->task->RequestCancel();
}

void RLEvaluateTab::StopIfUses(const std::function<bool(const std::string& environment_key)>& uses) {
    if (!job_ || !uses(job_->record.spec.environment_key)) return;
    Stop();
    // One still queued never reaches the environment: it is cancelled before its first copy is made
    while (job_->task->GetState() == TaskState::Running) std::this_thread::sleep_for(std::chrono::milliseconds(5));
}

RLEvaluateTab::Choice RLEvaluateTab::First() const {
    if (chosen_) return *chosen_;
    return host_.policy ? host_.policy() : Choice{};
}

void RLEvaluateTab::TakePolicy() {
    const auto policy = First().policy;
    const uint64_t changes = PluginEnvironmentRegistry::Instance().Changes();
    if (environment_of_.lock() == policy && environment_at_ == changes) return;
    const bool another = !policy || policy->config.environment_key != environment_key_;
    environment_of_ = policy;
    environment_at_ = changes;
    checked_ = {};
    environment_error_.clear();
    info_ = {};
    suggested_ = {};
    if (another) {  // the conditions were the other environment's
        drafts_.clear();
        editing_.reset();
        environment_key_ = policy ? policy->config.environment_key : std::string();
        no_action_ = false;
        if (compare_.policy && compare_.policy->config.environment_key != environment_key_) compare_ = {};
    }
    if (!policy) return;
    if (drafts_.empty()) drafts_.push_back({"As trained", {}, EvaluationUse::SeenInTraining});
    const auto& settings = policy->config.environment_settings;
    PluginEnvironmentRegistry::Environment environment;
    auto& registry = PluginEnvironmentRegistry::Instance();
    if (!registry.Describe(environment_key_, settings, environment, environment_error_)) return;
    info_ = std::move(environment.info);
    std::string ignored;  // Describe has just said yes
    registry.DescribeEvaluation(environment_key_, settings, suggested_, ignored);
}

rl::EvaluationSpec RLEvaluateTab::Spec() const {
    rl::EvaluationSpec spec;
    const Choice first = First();
    spec.environment_key = environment_key_;
    if (first.policy) spec.environment_settings = first.policy->config.environment_settings;
    spec.players.push_back({Name(first), EvaluationPlayer::Kind::Policy, first.policy});
    if (compare_.policy) {
        std::string name = Name(compare_);
        if (name == spec.players[0].name) name += " (2)";
        spec.players.push_back({name, EvaluationPlayer::Kind::Policy, compare_.policy});
    }
    if (no_action_) spec.players.push_back({"No action", EvaluationPlayer::Kind::NoAction, nullptr});
    if (random_actions_) spec.players.push_back({"Random actions", EvaluationPlayer::Kind::RandomActions, nullptr});
    for (size_t c = 0; c < drafts_.size(); ++c)
        spec.conditions.push_back(
            {drafts_[c].name, drafts_[c].settings, ev::ConditionSeed(static_cast<uint64_t>(first_seed_), c), drafts_[c].use});
    spec.episodes = episodes_;
    return spec;
}

void RLEvaluateTab::Check() {
    auto& registry = PluginEnvironmentRegistry::Instance();
    if (checked_.environments == registry.Changes()) return;
    checked_ = {};
    checked_.environments = registry.Changes();
    const auto spec = Spec();
    checked_.problem = rl::EvaluationProblem(spec);
    if (!checked_.problem.empty()) return;
    checked_.own_settings = ev::OwnSettingsNote(info_, spec);
    for (const auto& condition : spec.conditions) {
        if (condition.use != EvaluationUse::HeldOut) continue;
        for (const auto& player : spec.players) {
            if (!player.policy) continue;
            const auto& trained = player.policy->config.environment_settings;
            auto played = trained;
            for (const auto& [key, value] : condition.settings) played[key] = value;
            const auto told = registry.CompareWithTraining(spec.environment_key, trained, played);
            if (told.known) continue;
            checked_.note = (told.problem.empty() ? info_.name + " does not say what a training covered." : told.problem) +
                            " Only a held-out condition equal to the training is refused, so check the others yourself.";
            return;
        }
    }
}

void RLEvaluateTab::Load(Choice& into) {
    const auto path = cyxwiz::FileDialogs::OpenFile("Load policy", {{"CyxWiz Models", "cyxmodel"}});
    if (!path) return;  // cancelled
    load_error_.clear();
    std::string error;
    const auto file = cyxwiz::PathFromText(*path);
    std::shared_ptr<rl::TrainedPolicy> loaded = rl::LoadTrainedPolicy(file, error);
    if (!loaded) {
        load_error_ = error;
    } else if (&into == &compare_ && loaded->config.environment_key != environment_key_) {
        load_error_ = "It plays " + loaded->config.environment.id + ", not " + info_.id + ".";
    } else {
        into = {std::move(loaded), file};
        checked_ = {};
    }
}

void RLEvaluateTab::Start() {
    if (host_.starting) host_.starting();
    auto job = std::make_shared<Job>();
    job->record.spec = Spec();
    job->record.goals = suggested_.described ? suggested_.evaluation.goals : std::vector<std::string>{};
    job->record.complete = false;
    job->info = info_;
    job->choices.push_back(First());
    if (compare_.policy) job->choices.push_back(compare_);
    job->choices.resize(job->record.spec.players.size());
    job->record.sources.resize(job->choices.size());
    for (size_t p = 0; p < job->choices.size(); ++p) {
        const auto name = job->choices[p].file.filename().u8string();
        job->record.sources[p].file = {name.begin(), name.end()};
    }
    std::weak_ptr<Job> weak = job;  // the job holds its task: no circle
    job->task = std::make_shared<cyxwiz::LambdaTask>("Evaluate: " + info_.name, [weak](cyxwiz::LambdaTask& task) {
        const auto mine = weak.lock();
        if (!mine) return task.MarkCancelled();
        std::stop_source stop;
        task.SetCancellationCallback([stop]() mutable { stop.request_stop(); });
        rl::EvaluationOutcome outcome;
        try {
            for (size_t p = 0; p < mine->choices.size(); ++p) {
                if (mine->choices[p].file.empty()) continue;
                std::string digest, error;
                if (!cyxwiz::Sha256File(mine->choices[p].file, digest, error)) {
                    spdlog::warn("Evaluate: the report will not name the bytes of a policy file: {}", error);
                    continue;
                }
                std::lock_guard lock(mine->mutex);
                mine->record.sources[p].sha256 = digest;
            }
            outcome = rl::RunPolicyEvaluation(
                mine->record.spec, stop.get_token(), [&](size_t player, size_t, const rl::EvaluatedCondition& result) {
                    size_t done = 0;
                    {
                        std::lock_guard lock(mine->mutex);
                        auto& results = mine->record.results;
                        results.resize(mine->record.spec.players.size());
                        results[player].push_back(result);
                        done = ++mine->done;
                    }
                    task.ReportProgress(static_cast<float>(done) / static_cast<float>(mine->Parts()));
                });
        } catch (const std::exception& e) {
            outcome.state = rl::EvaluationOutcome::State::Failed;
            outcome.message = e.what();
        }
        {
            std::lock_guard lock(mine->mutex);
            mine->record.complete = outcome.state == rl::EvaluationOutcome::State::Finished;
            if (outcome.state == rl::EvaluationOutcome::State::Failed) mine->failed = outcome.message;
        }
        if (outcome.state == rl::EvaluationOutcome::State::Finished) task.MarkCompleted();
        else if (outcome.state == rl::EvaluationOutcome::State::Stopped) task.MarkCancelled();
        else task.MarkFailed(outcome.message);
    });
    job_ = std::move(job);
    show_job_ = true;
    opened_.reset();
    shown_parts_ = ~size_t{0};
    note_.clear();
    cyxwiz::AsyncTaskManager::Instance().Submit(job_->task);
}

void RLEvaluateTab::Draw(bool training) {
    const ui::Tokens& t = ui::CurrentTokens();
    TakePolicy();
    ImGui::Spacing();
    const bool job = show_job_ && job_;
    if (!job && !First().policy) {
        ui::EmptyState(ICON_FA_CHART_LINE, "No policy to evaluate",
                       "Train the graph, or load a saved policy. It is then played on conditions you choose.");
        const float width = ui::ButtonWidth("Load policy...", ui::ButtonSize::Regular);
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (ImGui::GetContentRegionAvail().x - width) * 0.5f));
        if (ui::PrimaryButton("Load policy...")) {
            Choice choice;
            Load(choice);
            if (choice.policy) chosen_ = std::move(choice);
        }
        ui::Tooltip("Opens a saved policy (.cyxmodel). Its environment's plugin must be loaded");
        if (!load_error_.empty()) ui::TextWrapAnywhere(load_error_, t.error);
        return;
    }
    {
        ui::FontScope medium(ui::Font::Medium);
        ui::TextWrapAnywhere(job ? job_->info.name : info_.name.empty() ? environment_key_ : info_.name, t.text_bright);
    }
    ui::TextWrapAnywhere("Plays trained policies on conditions you choose, each on the same starts.", t.text_dim);
    ImGui::Spacing();
    if (!job) return DrawSetUp(training);

    const bool running = job_->Running();
    {
        std::lock_guard lock(job_->mutex);
        if (shown_parts_ != job_->done) {
            shown_parts_ = job_->done;
            parts_ = job_->record.results;
            results_ = ev::BuildResults(job_->record.spec, job_->record.goals, parts_);
        }
    }
    if (opened_) DrawOpened();
    else if (running) DrawRunning();
    else DrawResults();
}

void RLEvaluateTab::DrawSetUp(bool training) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (!environment_error_.empty()) ui::NoticeLine(environment_error_, t.error);
    DrawPolicies();
    DrawConditions();
    const bool busy = training || cyxwiz::TrainingActivity::Busy();
    const std::string why = busy ? "A training is running. Evaluate when it has ended." : checked_.problem;
    if (ui::PrimaryButton("Evaluate", why.empty(), why.c_str())) Start();
    if (why.empty()) ui::Tooltip("Plays every condition with each player. It runs in the background and can be stopped");
    const std::string size = ev::SizeText(drafts_.size(), episodes_, compare_.policy ? 2 : 1,
                                          static_cast<size_t>(no_action_) + static_cast<size_t>(random_actions_));
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ui::TextWrapAnywhere(size, t.text_dim);
    if (job_) {
        if (ui::LinkButton("Show the last results")) show_job_ = true;
        ui::Tooltip("Goes back to the last evaluation. Your changes here stay");
    }
}

void RLEvaluateTab::DrawPolicies() {
    const ui::Tokens& t = ui::CurrentTokens();
    ui::BeginCard("##evaluate_policies");
    Heading("Policies");
    const auto source = [](const Choice& choice) {
        const auto name = choice.file.filename().u8string();
        return cyxwiz::rl_playback::PolicySource({name.begin(), name.end()}, choice.policy->steps);
    };

    Label("Policy");
    ui::TextWrapAnywhere(source(First()), t.text);
    ui::NextInRow("Load...");
    ImGui::PushID("policy");
    if (ui::SecondaryButton("Load...")) {
        Choice choice;
        Load(choice);
        if (choice.policy) chosen_ = std::move(choice);
    }
    ui::Tooltip("Evaluates a saved policy (.cyxmodel) instead of the Engine's current one");
    const Choice engine = host_.policy ? host_.policy() : Choice{};
    if (chosen_ && engine.policy) {
        ImGui::SameLine();
        if (ui::LinkButton("Use the current policy")) {
            chosen_.reset();
            checked_ = {};
        }
        ui::Tooltip("Goes back to the policy of this session's run, or the one loaded for the graph");
    }
    ImGui::PopID();

    Label("Compare with");
    ImGui::PushID("compare");
    if (compare_.policy) {
        ui::TextWrapAnywhere(source(compare_), t.text);
        ui::NextInRow("Clear", ui::ButtonSize::Small, true);
        if (ui::LinkButton("Clear")) {
            compare_ = {};
            checked_ = {};
        }
        ui::Tooltip("Evaluates the first policy alone");
    } else {
        if (ui::SecondaryButton("Load...")) Load(compare_);
        ui::Tooltip("A second saved policy of the same environment, played on the same conditions and seeds");
    }
    ImGui::PopID();
    if (!load_error_.empty()) ui::TextWrapAnywhere(load_error_, t.error);

    Label("Baselines");
    ui::FlowRow row;
    const auto box = [&](const char* label, bool* on, bool enabled, const char* help) {
        row.Next(ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x + ImGui::CalcTextSize(label).x);
        ImGui::BeginDisabled(!enabled);
        if (ImGui::Checkbox(label, on)) checked_ = {};
        ImGui::EndDisabled();
        ui::Tooltip(help);
    };
    box("No action", &no_action_, !info_.discrete_actions,
        info_.discrete_actions ? "This environment always takes one of its actions, so there is nothing to leave out"
                               : "Plays with every action at zero, or as near to it as its bounds allow");
    box("Random actions", &random_actions_, true, "Plays with random actions. A trained policy should do far better");
    ui::EndCard();
}

void RLEvaluateTab::DrawConditions() {
    const ui::Tokens& t = ui::CurrentTokens();
    Check();
    ui::BeginCard("##evaluate_conditions");
    Heading("Conditions");
    const char* suggest = "Suggested by the task " ICON_FA_CHEVRON_DOWN;
    const float buttons = ui::ButtonWidth("Add", ui::ButtonSize::Small) + ui::ButtonWidth(suggest, ui::ButtonSize::Small) +
                          ImGui::GetStyle().ItemSpacing.x;
    ui::SameLineRight(buttons);
    if (ui::SecondaryButton("Add", !info_.id.empty(), "The environment is not available.")) {
        drafts_.push_back({ev::UniqueName(drafts_, "New condition"), {}, EvaluationUse::SeenInTraining});
        editing_ = drafts_.size() - 1;
        open_editor_ = true;
        checked_ = {};
    }
    ui::Tooltip("Adds a condition of your own: a name, the settings that differ and whether training saw it");
    ImGui::SameLine();
    const auto& offered = suggested_.evaluation.conditions;
    const std::string none = !suggested_.problem.empty() ? suggested_.problem : "This environment suggests no conditions. Add your own.";
    if (ui::SecondaryButton(suggest, !offered.empty(), none.c_str())) ImGui::OpenPopup("##evaluate_suggested");
    if (!offered.empty()) ui::Tooltip("Conditions the environment's plugin finds worth testing");
    if (ImGui::BeginPopup("##evaluate_suggested")) {
        const auto add = [&](const cyxwiz::plugin::PluginEvaluationCondition& condition) {
            const bool there = std::any_of(drafts_.begin(), drafts_.end(), [&](const auto& d) {
                return d.name == condition.name && d.settings == condition.settings;
            });
            if (there) return;
            // Held out only when no policy here can have met it
            auto use = rl::SuggestedUse(environment_key_, First().policy->config.environment_settings, condition.settings);
            if (use == EvaluationUse::HeldOut && compare_.policy)
                use = rl::SuggestedUse(environment_key_, compare_.policy->config.environment_settings, condition.settings);
            drafts_.push_back({ev::UniqueName(drafts_, condition.name), condition.settings, use});
            checked_ = {};
        };
        if (ImGui::MenuItem("Add all")) {
            for (const auto& condition : offered) add(condition);
        }
        ui::Tooltip("Adds every condition below that is not in the list yet");
        ImGui::Separator();
        for (const auto& condition : offered) {
            if (ImGui::MenuItem(condition.name.c_str())) add(condition);
            ui::Tooltip(condition.text.empty() ? ev::SettingsText(info_, condition.settings).c_str() : condition.text.c_str());
        }
        ImGui::EndPopup();
    }

    std::optional<size_t> remove;
    if (!drafts_.empty() && BeginWideTable("##evaluate_drafts", 4, drafts_.size(), 420.0f)) {
        ImGui::TableSetupColumn("Name");
        ImGui::TableSetupColumn("Settings that differ");
        ImGui::TableSetupColumn("Use", ImGuiTableColumnFlags_WidthFixed, ui::ChipWidth("Seen in training"));
        ImGui::TableSetupColumn("##remove", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight());
        ImGui::TableHeadersRow();
        for (size_t c = 0; c < drafts_.size(); ++c) {
            ImGui::PushID(static_cast<int>(c));
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            if (ui::InlineLink(drafts_[c].name.c_str())) {
                editing_ = c;
                open_editor_ = true;
            }
            ui::Tooltip("Edit this condition");
            ImGui::TableNextColumn();
            ui::TextWrapAnywhere(ev::SettingsText(info_, drafts_[c].settings), t.text_dim);
            ImGui::TableNextColumn();
            UseChip(drafts_[c].use);
            ImGui::TableNextColumn();
            if (ui::InlineLink(ICON_FA_XMARK)) remove = c;
            ui::Tooltip("Remove this condition");
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (remove) {
        drafts_.erase(drafts_.begin() + static_cast<std::ptrdiff_t>(*remove));
        editing_.reset();
        checked_ = {};
    }
    if (!checked_.problem.empty()) ui::TextWrapAnywhere(ICON_FA_XMARK " " + checked_.problem, t.error);
    else if (!checked_.note.empty()) ui::TextWrapAnywhere(checked_.note, t.warning);
    if (!checked_.own_settings.empty()) ui::TextWrapAnywhere(checked_.own_settings, t.text_dim);

    Label("Episodes each");
    if (ui::NumberField("##evaluate_episodes", &episodes_, 1, rl::kMaxEvaluationEpisodes, 1, 60.0f,
                        "Episodes of each condition, played side by side from different starts"))
        checked_ = {};
    Label("First seed");
    if (ui::NumberField("##evaluate_seed", &first_seed_, 0, 2000000000, 0, 110.0f,
                        "Where the starts come from. The same seed gives the same starts again"))
        checked_ = {};
    if (const auto policy = First().policy) {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ui::TextWrapAnywhere("not the training seed (" + std::to_string(cyxwiz::RLSeed(policy->config)) + ")", t.text_dim);
    }
    if (std::exchange(open_editor_, false)) ImGui::OpenPopup("Condition");
    DrawEditor();
    ui::EndCard();
}

void RLEvaluateTab::DrawEditor() {
    if (!editing_ || *editing_ >= drafts_.size()) return;
    const ui::Tokens& t = ui::CurrentTokens();
    ui::DialogOptions options;
    options.size = ImVec2(620.0f, 460.0f);
    if (!ui::BeginDialog("Condition", options)) return;
    auto& draft = drafts_[*editing_];

    Label("Name");
    std::string name = draft.name;
    if (ui::TextField("##condition_name", &name, 0.0f, "What the results call it") && !name.empty() && name != draft.name) {
        draft.name = ev::UniqueName(drafts_, name);
        checked_ = {};
    }
    Label("Use");
    static constexpr const char* kUses[] = {"Seen in training", "Held out"};
    int use = draft.use == EvaluationUse::HeldOut ? 1 : 0;
    if (ui::SegmentedControl("##condition_use", kUses, 2, &use)) {
        draft.use = use ? EvaluationUse::HeldOut : EvaluationUse::SeenInTraining;
        checked_ = {};
    }
    ui::Tooltip("Held out: training never met it, so it shows whether the policy copes with something new");

    ui::SettingsSection("Settings that differ");
    std::string reset;
    for (const auto& setting : info_.settings) {
        const auto it = draft.settings.find(setting.key);
        if (it == draft.settings.end()) continue;
        ImGui::PushID(setting.key.c_str());
        Label(setting.label.c_str());
        ui::Tooltip(setting.description.c_str());
        if (EnvironmentSettingField(setting, it->second)) checked_ = {};
        ui::NextInRow("As trained", ui::ButtonSize::Small, true);
        if (ui::LinkButton("As trained")) reset = setting.key;
        ui::Tooltip("Takes this setting out of the condition: the policy's own value is used");
        ImGui::PopID();
    }
    if (!reset.empty()) {
        draft.settings.erase(reset);
        checked_ = {};
    }
    if (draft.settings.empty()) ui::TextWrapAnywhere("None yet: the condition is the policy's own environment.", t.text_dim);
    if (ui::SecondaryButton("Change a setting " ICON_FA_CHEVRON_DOWN, draft.settings.size() < info_.settings.size(),
                            "Every setting is in the list."))
        ImGui::OpenPopup("##condition_settings");
    if (draft.settings.size() < info_.settings.size()) ui::Tooltip("Adds a setting that differs from the policy's own");
    const char* remove_label = "Remove condition";
    ui::NextInRow(remove_label);
    const bool remove = ui::DangerButton(remove_label);
    ui::Tooltip("Takes this condition out of the list");
    if (ImGui::BeginPopup("##condition_settings")) {
        const auto policy = First().policy;
        std::string section;
        for (const auto& setting : info_.settings) {
            if (draft.settings.count(setting.key)) continue;
            if (setting.section != section) {
                section = setting.section;
                ImGui::TextColored(t.text_dim, "%s", section.c_str());
            }
            if (ImGui::MenuItem(setting.label.c_str())) {
                // It starts at the value the policy was trained with
                std::string value = setting.default_value;
                if (policy)
                    if (const auto own = policy->config.environment_settings.find(setting.key);
                        own != policy->config.environment_settings.end())
                        value = own->second;
                draft.settings[setting.key] = value;
                checked_ = {};
            }
            ui::Tooltip(setting.description.c_str());
        }
        ImGui::EndPopup();
    }
    Check();
    if (!checked_.problem.empty()) ui::TextWrapAnywhere(checked_.problem, t.error);
    // Each change is in the condition already, so there is nothing to cancel; Escape closes as Done does
    if (remove) ImGui::CloseCurrentPopup();
    const bool closed = ui::EndDialog("Done", nullptr) != ui::DialogResult::None;
    if (remove) {
        drafts_.erase(drafts_.begin() + static_cast<std::ptrdiff_t>(*editing_));
        checked_ = {};
    }
    if (remove || closed) editing_.reset();
}

void RLEvaluateTab::DrawTable(bool can_open) {
    const ui::Tokens& t = ui::CurrentTokens();
    if (results_.rows.empty()) return;
    Legend(results_.endings);
    ui::BeginCard("##evaluate_results");
    const int columns = 2 + 2 * static_cast<int>(results_.players.size());
    if (BeginWideTable("##evaluate_table", columns, results_.rows.size(), 260.0f + 260.0f * static_cast<float>(results_.players.size()))) {
        ImGui::TableSetupColumn("Condition");
        ImGui::TableSetupColumn("Use", ImGuiTableColumnFlags_WidthFixed, ui::ChipWidth("Seen in training"));
        for (size_t p = 0; p < results_.players.size(); ++p) {
            NumberColumn(results_.players[p] + "\nmean return", "mean" + std::to_string(p));
            ImGui::TableSetupColumn(("How it ended###ended" + std::to_string(p)).c_str(), ImGuiTableColumnFlags_WidthFixed, kBarWidth);
        }
        ImGui::TableHeadersRow();
        const auto& conditions = job_->record.spec.conditions;
        for (const auto& row : results_.rows) {
            ImGui::PushID(row.condition.c_str());
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            if (can_open) {
                if (ui::InlineLink(row.condition.c_str())) {
                    for (size_t c = 0; c < conditions.size(); ++c)
                        if (conditions[c].name == row.condition) Open(c);
                    note_.clear();  // where a report went belongs to the results
                }
                ui::Tooltip("Shows its episodes, start by start");
            } else {
                ImGui::TextUnformatted(row.condition.c_str());
            }
            ImGui::TableNextColumn();
            UseChip(row.use);
            for (const auto& cell : row.cells) {
                ImGui::TableNextColumn();
                if (cell.done) RightText(cell.mean_return, t.text);
                ImGui::TableNextColumn();
                if (cell.done) EndingBar(cell, results_.endings);
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    ui::EndCard();
}

void RLEvaluateTab::DrawRunning() {
    const ui::Tokens& t = ui::CurrentTokens();
    ui::BeginCard("##evaluate_running");
    const bool stopping = job_->task->IsCancelRequested();
    Heading(stopping ? "Stopping..." : "Evaluating...");
    ui::SameLineRight(ui::ButtonWidth("Stop", ui::ButtonSize::Small));
    if (ui::SecondaryButton("Stop", !stopping, "It stops after the step in progress.")) Stop();
    if (!stopping) ui::Tooltip("Stops the evaluation. Finished conditions stay, marked as part of one");
    ui::TextWrapAnywhere(ev::ProgressText(job_->record.spec, shown_parts_), t.text_dim);
    ui::ProgressLine(static_cast<float>(shown_parts_) / static_cast<float>(std::max<size_t>(1, job_->Parts())), t.accent);
    ui::EndCard();
    cyxwiz::plugin::EnginePluginContext::KeepFullFrameRate();
    DrawTable(false);
}

void RLEvaluateTab::DrawResults() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (!job_->failed.empty()) ui::NoticeLine("The evaluation failed: " + job_->failed, t.error);
    else if (!job_->record.complete)
        ui::NoticeLine("Stopped: " + std::to_string(shown_parts_) + " of " + std::to_string(job_->Parts()) +
                           " parts were played. The figures cover only what every player finished.",
                       t.warning);
    if (!results_.tiles.empty()) {
        const float gap = ImGui::GetStyle().ItemSpacing.x;
        const float room = ImGui::GetContentRegionAvail().x;
        const auto count = static_cast<float>(results_.tiles.size());
        const bool narrow = room < kNarrow;
        const float width = narrow ? room : (room - gap * (count - 1.0f)) / count;
        for (size_t i = 0; i < results_.tiles.size(); ++i) {
            const auto& tile = results_.tiles[i];
            if (i && !narrow) ImGui::SameLine();
            const ImGuiID id = ImGui::GetID(tile.label.c_str());
            ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_panel);
            const float height = ImGui::GetTextLineHeightWithSpacing() * static_cast<float>(2 + tile.others.size()) +
                                 ImGui::GetTextLineHeight() * 0.6f + ImGui::GetStyle().WindowPadding.y * 2.0f;
            ImGui::BeginChild(id, ImVec2(width, height), ImGuiChildFlags_AlwaysUseWindowPadding);
            ui::TextWrapAnywhere(tile.label, t.text_dim);
            {
                ui::FontScope large(ui::Font::Heading);
                ImGui::TextUnformatted(tile.value.c_str());
            }
            for (const auto& other : tile.others) ui::TextWrapAnywhere(other, t.text_dim);
            ImGui::EndChild();
            ImGui::PopStyleColor();
        }
    }
    if (!results_.caution.empty()) ui::NoticeLine(results_.caution, t.warning);
    DrawTable(true);
    if (ui::SecondaryButton("Export report...", !results_.rows.empty(), "No condition was finished.", ui::ButtonSize::Regular)) Export();
    if (!results_.rows.empty())
        ui::Tooltip("Writes the policies, settings, seeds and every episode: JSON for the whole record, CSV for a spreadsheet");
    ui::NextInRow("Change and run again");
    if (ui::SecondaryButton("Change and run again", true, nullptr, ui::ButtonSize::Regular)) show_job_ = false;
    ui::Tooltip("Goes back to the policies and conditions. These results stay until the next evaluation");
    if (!note_.empty()) ui::TextWrapAnywhere(note_, note_failed_ ? t.error : t.success);
}

// The evaluation has ended, so what is made here stays as it is until another condition is opened
void RLEvaluateTab::Open(size_t condition) {
    opened_ = condition;
    open_ = ev::OpenCondition(job_->info, job_->record.spec, job_->record.goals, parts_, condition);
    widest_ended_.assign(job_->record.spec.players.size(), "Ended");
    for (size_t p = 0; p < widest_ended_.size(); ++p) {
        float width = ImGui::CalcTextSize(widest_ended_[p].c_str()).x;
        for (const auto& start : open_.starts)
            if (const float w = ImGui::CalcTextSize(start[p].ended.c_str()).x; w > width) {
                width = w;
                widest_ended_[p] = start[p].ended;
            }
    }
}

void RLEvaluateTab::DrawOpened() {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto& spec = job_->record.spec;
    const auto& open = open_;
    bool back = false;
    std::optional<int> watch;
    ui::BeginCard("##evaluate_opened");
    Heading(open.title.c_str());
    ImGui::SameLine();
    UseChip(open.use);
    ui::SameLineRight(ui::ButtonWidth("Back", ui::ButtonSize::Small));
    if (ui::SecondaryButton("Back")) back = true;
    ui::Tooltip("Back to every condition");
    ui::TextWrapAnywhere(open.subtitle, t.text_dim);
    if (!open.difference.empty()) {
        ui::TextWrapAnywhere(open.difference, t.text_dim);
        ui::Tooltip("The two players compared on each start, so how hard a start is does not count");
    }
    // A baseline is no policy, so it plays no ghost
    const char* watch_tip = job_->choices.size() > 1 && job_->choices[1].policy
                                ? "Plays this exact start again and again, with the policy it is compared with as a ghost"
                                : "Plays this exact start again and again";
    const int columns = 1 + 2 * static_cast<int>(spec.players.size());
    if (BeginWideTable("##evaluate_starts", columns, open.starts.size(), 110.0f + 190.0f * static_cast<float>(spec.players.size()))) {
        // Only the rows in sight are drawn, so the widths come from the widest text of all of them
        const auto watch_label = [](size_t start) { return ICON_FA_PLAY " Watch " + std::to_string(start); };
        ImGui::TableSetupColumn("Start", 0, ImGui::CalcTextSize(watch_label(open.starts.size()).c_str()).x);
        for (size_t p = 0; p < spec.players.size(); ++p) {
            NumberColumn(spec.players[p].name, "return" + std::to_string(p));
            ImGui::TableSetupColumn(("Ended###how" + std::to_string(p)).c_str(), 0,
                                    ImGui::CalcTextSize(widest_ended_[p].c_str()).x);
        }
        ImGui::TableHeadersRow();
        ImGuiListClipper rows;
        rows.Begin(static_cast<int>(open.starts.size()));
        while (rows.Step())
            for (int i = rows.DisplayStart; i < rows.DisplayEnd; ++i) {
                ImGui::PushID(i);
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                if (ui::InlineLink(watch_label(static_cast<size_t>(i) + 1).c_str())) watch = i;
                ui::Tooltip(watch_tip);
                for (const auto& cell : open.starts[static_cast<size_t>(i)]) {
                    ImGui::TableNextColumn();
                    if (cell.done) RightText(cell.total_return, t.text);
                    ImGui::TableNextColumn();
                    if (cell.done) ImGui::TextColored(cell.tone == ev::Tone::Plain ? t.text : Colour(cell.tone), "%s", cell.ended.c_str());
                }
                ImGui::PopID();
            }
        ImGui::EndTable();
    }
    if (!note_.empty()) ui::TextWrapAnywhere(note_, note_failed_ ? t.error : t.success);
    ui::EndCard();
    if (back) {
        opened_.reset();
        note_.clear();
    }
    if (watch && host_.watch) {
        const auto& condition = spec.conditions[*opened_];
        Watched watched;
        watched.policy = job_->choices[0];
        if (job_->choices.size() > 1) watched.ghost = job_->choices[1];  // empty for a baseline
        const auto under = [&condition](const Choice& choice) {
            auto settings = choice.policy ? choice.policy->config.environment_settings : std::map<std::string, std::string>{};
            for (const auto& [key, value] : condition.settings) settings[key] = value;
            return settings;
        };
        watched.start = {under(watched.policy), under(watched.ghost), condition.seed, *watch, spec.episodes};
        std::string error;
        note_failed_ = !host_.watch(watched, error);
        note_ = error;
    }
}

void RLEvaluateTab::Export() {
    std::string root = cyxwiz::ProjectManager::Instance().GetProjectRoot();
    const auto path = cyxwiz::FileDialogs::SaveFile("Export report", {{"JSON", "json"}, {"CSV", "csv"}},
                                                    root.empty() ? nullptr : root.c_str(), "evaluation.json");
    if (!path) return;  // cancelled
    const auto file = cyxwiz::PathFromText(*path);
    std::string extension = cyxwiz::PathText(file.extension());
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::ofstream out(file, std::ios::binary);
    out << (extension == ".csv" ? rl::EvaluationCsv(job_->record) : rl::EvaluationJson(job_->record));
    out.close();
    note_failed_ = !out;
    note_ = (note_failed_ ? "The report could not be written to " : "Saved to ") + *path;
}

}  // namespace gui
