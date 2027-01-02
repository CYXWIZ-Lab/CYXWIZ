#include "training_dashboard.h"

#include "../../core/engine_config.h"
#include "../../core/file_dialogs.h"
#include "../../core/plot/plot_prepare.h"
#include "../../core/project_manager.h"
#include "../../core/rl_playback_presentation.h"
#include "../editor_fonts.h"
#include "../icons.h"
#include "../rl_check_card.h"
#include "../rl_evaluate_tab.h"
#include "../rl_python_view.h"
#include "../rl_rules_view.h"
#include "../ui_buttons.h"
#include "../ui_fonts.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <utility>

namespace cyxwiz {

namespace {

namespace rd = rl_dashboard;

constexpr const char* kReferenceColumn = "SB3 reference";
constexpr const char* kClearTitle = "Clear the dashboard?";

ImVec4 ToneColour(rd::Tone tone) {
    const ui::Tokens& t = ui::CurrentTokens();
    switch (tone) {
    case rd::Tone::Good: return t.success;
    case rd::Tone::Caution: return t.caution;
    case rd::Tone::Error: return t.error;
    case rd::Tone::Info: return t.info;
    case rd::Tone::Plain: return t.text;
    case rd::Tone::Faint: break;
    }
    return t.text_dim;
}

void Wrapped(const ImVec4& colour, const std::string& text) {
    if (text.empty()) return;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

// The Watch progress card's label and value rows
void FactRow(const char* label, const std::string& value) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::TableNextColumn();
    ImGui::TextColored(t.text_dim, "%s", label);
    ImGui::TableNextColumn();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(value.c_str());
    ImGui::PopTextWrapPos();
}

ImVec4 KeepTone(rl_keeping::Tone tone) {
    const ui::Tokens& t = ui::CurrentTokens();
    switch (tone) {
    case rl_keeping::Tone::Good: return t.success;
    case rl_keeping::Tone::Caution: return t.caution;
    case rl_keeping::Tone::Error: return t.error;
    case rl_keeping::Tone::Plain: return t.text;
    case rl_keeping::Tone::Faint: break;
    }
    return t.text_dim;
}

// Where the middle half of a policy's episodes lies, and their median, on the
// bar the two rows of the choice share: the caller gives both the same place
// and width, so the two are read against each other
void RangeBar(const rl_keeping::Candidate& row, float width) {
    const ui::Tokens& t = ui::CurrentTokens();
    const float height = ImGui::GetFrameHeight();
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const float y = pos.y + height * 0.5f;
    const float track = 2.0f, band = 6.0f, mark = 3.0f;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(ImVec2(pos.x, y - track * 0.5f), ImVec2(pos.x + width, y + track * 0.5f),
                        ImGui::GetColorU32(t.bg_raised), track * 0.5f);
    // The middle half: never thinner than the line is high, and inside the bar
    float from = pos.x + width * static_cast<float>(row.from);
    float to = pos.x + width * static_cast<float>(row.to);
    if (to - from < band) {
        const float middle = (from + to) * 0.5f;
        from = middle - band * 0.5f;
        to = middle + band * 0.5f;
    }
    const float shift = from < pos.x ? pos.x - from : to > pos.x + width ? pos.x + width - to : 0.0f;
    draw->AddRectFilled(ImVec2(from + shift, y - band * 0.5f), ImVec2(to + shift, y + band * 0.5f),
                        ImGui::GetColorU32(t.text_dim), band * 0.5f);
    const float at = std::clamp(pos.x + width * static_cast<float>(row.mark), pos.x + mark * 0.5f,
                                std::max(pos.x + mark * 0.5f, pos.x + width - mark * 0.5f));
    draw->AddRectFilled(ImVec2(at - mark * 0.5f, y - band), ImVec2(at + mark * 0.5f, y + band),
                        ImGui::GetColorU32(t.text_bright), mark * 0.5f);
    ImGui::Dummy(ImVec2(width, height));
    ui::Tooltip(row.range_tooltip.c_str());
}

// "target 475"
std::string TargetLabel(float target) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "target %g", static_cast<double>(target));
    return buf;
}

}  // namespace

TrainingDashboardPanel::~TrainingDashboardPanel() = default;

TrainingDashboardPanel::TrainingDashboardPanel()
    : Panel("RL Training Dashboard", true), check_card_(std::make_unique<::gui::RLCheckCard>()),
      evaluate_(std::make_unique<::gui::RLEvaluateTab>()) {
    // Registered up front: values that arrive before the first frame are
    // kept, not dropped as unknown metrics (TOFIX134 P0 item 7). The order
    // gives each its theme series colour.
    RegisterCustomPlot("episode_reward", "Episode reward");
    RegisterCustomPlot("episode_length", "Episode length");
    RegisterCustomPlot("policy_loss", "Policy loss");
    RegisterCustomPlot("value_loss", "Value loss");
    RegisterCustomPlot("explained_variance", "Explained variance");
    RegisterCustomPlot("entropy", "Entropy");
    RegisterCustomPlot("approx_kl", "Approx KL");
    RegisterCustomPlot("clip_fraction", "Clip fraction");
    RegisterCustomPlot("action_std", "Action std");
    // A SAC or TD3 run's (TOFIX216 S4, TD3 U4); the entropy weight is SAC's;
    // DQN's loss and exploration rate (DQN V4). The cards' dots follow this
    // order (rl_dashboard::Card::series).
    RegisterCustomPlot("critic_loss", "Critic loss");
    RegisterCustomPlot("actor_loss", "Actor loss");
    RegisterCustomPlot("ent_coef", "Entropy weight");
    RegisterCustomPlot("mean_q", "Mean Q");
    RegisterCustomPlot("loss", "Loss");
    RegisterCustomPlot("exploration_rate", "Exploration rate");
    term_view_ = std::make_unique<plot::PlotView>("rl_reward_terms");
}

void TrainingDashboardPanel::RegisterCustomPlot(const std::string& name, const std::string& display_name) {
    if (metrics_.count(name)) return;
    Metric m;
    m.display_name = display_name;
    m.view = std::make_unique<plot::PlotView>("rl_" + name);
    metrics_[name] = std::move(m);
    order_.push_back(name);
}

void TrainingDashboardPanel::Push(const std::string& name, double value, double steps) {
    auto it = metrics_.find(name);
    if (it == metrics_.end()) return;
    auto& m = it->second;
    // a script's value after an Engine run's starts the series by report again
    if (std::isnan(steps) && !m.steps.empty()) {
        m.history.clear();
        m.steps.clear();
    }
    // and an Engine run's value after a script's starts a series by steps: the two
    // lists stay the same length
    if (!std::isnan(steps) && m.steps.size() != m.history.size()) {
        m.history.clear();
        m.steps.clear();
    }
    m.history.push_back(value);
    if (!std::isnan(steps)) m.steps.push_back(steps);
    if (m.history.size() > kMaxHistory + kMaxHistory / 10) {
        const size_t drop = m.history.size() - kMaxHistory;
        m.history.erase(m.history.begin(), m.history.begin() + static_cast<long long>(drop));
        const size_t step_drop = (std::min)(drop, m.steps.size());
        m.steps.erase(m.steps.begin(), m.steps.begin() + static_cast<long long>(step_drop));
    }
    m.dirty = true;
}

void TrainingDashboardPanel::UpdateCustomMetric(const std::string& name, float value) {
    // A script's values: an Engine run's figures give way to them
    if (run_ && !Running()) ResetRLMetrics();
    Push(name, static_cast<double>(value), std::nan(""));
    last_script_value_ = std::chrono::steady_clock::now();
}

void TrainingDashboardPanel::ResetRLMetrics() {
    for (auto& [name, m] : metrics_) {
        m.history.clear();
        m.steps.clear();
        m.dirty = true;
    }
    run_.reset();
    controls_ = {};
    device_ = {};
    waiting_.clear();
    device_note_.clear();
    compute_path_.clear();
    compute_record_.clear();
    memory_place_.clear();
    updates_.clear();
    last_update_.reset();
    last_report_.reset();
    reward_terms_.clear();
    endings_.clear();
    term_chart_dirty_ = true;
    if (chart_tab_ == 2) chart_tab_ = 0;  // the reward terms were the run's
    if (term_view_) term_view_->own_window = false;  // and so was their chart in a window of its own
    end_ = rd::End::None;
    end_message_.clear();
    export_note_.clear();
    last_script_value_ = {};
}

void TrainingDashboardPanel::StopIfUses(const std::function<bool(const std::string& environment_key)>& uses) {
    check_card_->StopIfUses(uses);
    evaluate_->StopIfUses(uses);
}

void TrainingDashboardPanel::BeginRun(RunInfo info, RunControls controls) {
    ResetRLMetrics();
    run_ = std::move(info);
    controls_ = std::move(controls);
    visible_ = true;
    select_tab_ = Tab::Train;
    rules_of_graph_ = false;
    check_card_->Stop();
    evaluate_->Stop();
    const auto& config = core::EngineConfig::Instance();
    watch_ = config.WatchTrainingMode();
    watch_every_ = config.WatchTrainingEvery();
}

void TrainingDashboardPanel::SetRunDevice(const rl_device::RunDevice& device, std::string note) {
    device_ = device;
    device_note_ = std::move(note);
    waiting_.clear();
}

void TrainingDashboardPanel::TakeReturnParts(const std::vector<rl::RewardTermPart>& terms,
                                             const std::vector<rl::EpisodeEnding>& endings, rd::Update& row) {
    if (!terms.empty()) {
        reward_terms_.clear();
        for (const auto& term : terms) {
            reward_terms_.push_back({term.name, term.note});
            row.reward_terms.push_back(static_cast<double>(term.per_episode));
        }
        term_chart_dirty_ = true;
    }
    endings_.clear();
    for (const auto& ending : endings) endings_.push_back({ending.name, static_cast<double>(ending.share)});
}

void TrainingDashboardPanel::AddPpoUpdate(const rl::PpoUpdateMetrics& m) {
    const double steps = static_cast<double>(m.timesteps);
    if (!std::isnan(m.mean_episode_return)) {
        Push("episode_reward", m.mean_episode_return, steps);
        Push("episode_length", m.mean_episode_length, steps);
    }
    Push("policy_loss", m.policy_loss, steps);
    Push("value_loss", m.value_loss, steps);
    if (!std::isnan(m.explained_variance)) Push("explained_variance", m.explained_variance, steps);
    Push("entropy", -m.entropy_loss, steps);
    Push("approx_kl", m.approx_kl, steps);
    Push("clip_fraction", m.clip_fraction, steps);
    const bool continuous = run_ && run_->continuous;
    if (continuous) Push("action_std", m.std, steps);

    rd::Update u;
    u.update = m.update;
    u.steps = steps;
    u.mean_return = m.mean_episode_return;
    u.mean_length = m.mean_episode_length;
    u.learning_rate = m.learning_rate;
    u.policy_loss = m.policy_loss;
    u.value_loss = m.value_loss;
    u.entropy = -m.entropy_loss;
    u.approx_kl = m.approx_kl;
    u.clip_fraction = m.clip_fraction;
    u.explained_variance = m.explained_variance;
    u.action_std = continuous ? static_cast<double>(m.std) : std::nan("");
    u.steps_per_second = m.steps_per_second;
    u.reached_target = m.reached_target;
    TakeReturnParts(m.reward_terms, m.endings, u);
    updates_.push_back(std::move(u));
    last_update_ = m;
}

void TrainingDashboardPanel::AddOffPolicyReport(const rl::OffPolicyUpdateMetrics& m) {
    const double steps = static_cast<double>(m.timesteps);
    if (!std::isnan(m.mean_episode_return)) {
        Push("episode_reward", m.mean_episode_return, steps);
        Push("episode_length", m.mean_episode_length, steps);
    }
    // The losses average the gradient steps since the last report (none
    // before learning starts); the loss cards say how many the last loss averaged
    const long long since = m.updates - (last_report_ ? last_report_->updates : 0);
    const bool dqn = run_ && run_->dqn;
    const bool td3 = run_ && run_->td3;
    if (since > 0) {
        Push(dqn ? "loss" : "critic_loss", m.critic_loss, steps);
        if (!dqn) Push("actor_loss", m.actor_loss, steps);
        Push("mean_q", m.mean_q, steps);
    }
    if (dqn) Push("exploration_rate", m.exploration_rate, steps);
    else if (!td3) Push("ent_coef", m.ent_coef, steps);

    rd::Update u;
    u.update = m.report;
    u.steps = steps;
    u.mean_return = m.mean_episode_return;
    u.mean_length = m.mean_episode_length;
    u.learning_rate = m.learning_rate;
    u.steps_per_second = m.steps_per_second;
    u.reached_target = m.reached_target;
    u.gradient_steps = static_cast<long long>(m.updates);
    u.averaged = since > 0 ? since : 0;
    u.policy_health = m.policy_health;
    if (since > 0) {
        u.critic_loss = m.critic_loss;
        if (!dqn) u.actor_loss = m.actor_loss;
        u.mean_q = m.mean_q;
    }
    if (dqn) u.exploration_rate = m.exploration_rate;
    else if (!td3) u.ent_coef = m.ent_coef;
    u.buffer_size = static_cast<long long>(m.buffer_size);
    u.buffer_capacity = static_cast<long long>(m.buffer_capacity);
    u.buffer_bytes = static_cast<unsigned long long>(m.buffer_bytes);
    TakeReturnParts(m.reward_terms, m.endings, u);
    updates_.push_back(std::move(u));
    last_report_ = m;
}

void TrainingDashboardPanel::EndRun(rd::End end, const std::string& message) {
    end_ = end;
    end_message_ = message;
    waiting_.clear();
    // The run's own controls go with it; Play and Save of its policy stay
    controls_.pause = nullptr;
    controls_.resume = nullptr;
    controls_.stop = nullptr;
    controls_.paused = nullptr;
    controls_.waiting = nullptr;
}

rd::RunFacts TrainingDashboardPanel::Facts() const {
    rd::RunFacts f;
    if (run_) {
        f.ppo = true;
        f.learner = run_->learner;
        if (run_->off_policy) {
            rd::OffPolicySettings o;
            o.td3 = run_->td3;
            o.dqn = run_->dqn;
            o.learning_starts = run_->learning_starts;
            o.updates_per_step = run_->updates_per_step;
            o.ent_coef_auto = run_->ent_coef_auto;
            o.ent_coef_start = run_->ent_coef_start;
            o.target_entropy = run_->target_entropy;
            o.action_noise = run_->action_noise;
            o.action_noise_std = run_->action_noise_std;
            o.target_policy_noise = run_->target_policy_noise;
            o.target_noise_clip = run_->target_noise_clip;
            o.policy_delay = run_->policy_delay;
            o.exploration_initial_eps = run_->exploration_initial_eps;
            o.exploration_final_eps = run_->exploration_final_eps;
            o.exploration_fraction = run_->exploration_fraction;
            o.memory_place = memory_place_;
            f.off_policy = o;
        }
        f.environment = run_->environment;
        f.copies = run_->copies;
        f.total_steps = run_->total_timesteps;
        f.target = static_cast<double>(run_->target_return);
        f.continuous = run_->continuous;
        f.running = Running();
        f.paused = f.running && controls_.paused && controls_.paused();
        if (f.running && controls_.waiting && controls_.waiting())
            f.waiting = waiting_.empty() ? std::string("Waiting for the GPU: another training run is using it") : waiting_;
        f.end = end_;
        f.end_message = end_message_;
        f.resumed = run_->resumed;
        f.has_policy = !f.running && controls_.has_policy && controls_.has_policy();
        f.device = device_;
        f.compute_path = compute_path_;
        f.compute_record = compute_record_;
        f.device_note = device_note_;
        if (run_->reference) {
            f.reference_label = run_->reference->label;
            if (!updates_.empty()) f.reference_now = run_->reference->At(updates_.back().steps);
        }
        f.updates = updates_;
        f.reward_terms = reward_terms_;
        f.endings = endings_;
        return f;
    }
    const auto history = [this](const char* name) {
        const auto it = metrics_.find(name);
        return it == metrics_.end() ? std::span<const double>{} : std::span<const double>(it->second.history);
    };
    f.script_rewards = history("episode_reward");
    f.script_lengths = history("episode_length");
    f.script_policy_losses = history("policy_loss");
    f.script_recent = last_script_value_ != std::chrono::steady_clock::time_point{} &&
                      std::chrono::steady_clock::now() - last_script_value_ < std::chrono::seconds(5);
    return f;
}

void TrainingDashboardPanel::ShowRules() {
    visible_ = true;
    select_tab_ = Tab::Rules;
    rules_of_graph_ = true;
    ImGui::SetWindowFocus(GetName());  // it may be behind another dock tab
}

void TrainingDashboardPanel::ShowTrain() {
    visible_ = true;
    select_tab_ = Tab::Train;
    focus_next_ = true;  // it may be behind another dock tab, or not exist yet
}

void TrainingDashboardPanel::RenderRulesTab() {
    const int frame = ImGui::GetFrameCount();
    const bool opened = frame != rules_frame_ + 1;
    rules_frame_ = frame;
    bool train = false;
    if (Running() && !rules_of_graph_) train = ::gui::RenderRules(run_->rules, *check_card_, true);
    else if (graph_rules_) train = ::gui::RenderRules(graph_rules_(opened), *check_card_, Running());
    if (train) select_tab_ = Tab::Train;
}

void TrainingDashboardPanel::RenderTrain() {
    const rd::RunFacts facts = Facts();
    const rd::Header header = rd::BuildHeader(facts);
    // What the run keeps of itself, asked once a frame, also after the run
    std::optional<rl_keeping::RunFacts> kept;
    if (run_ && controls_.keeping) kept = controls_.keeping();
    RenderCutOff();  // above whatever the dashboard shows: the graph's last run did not end
    RenderHeader(facts, header, kept ? rl_keeping::BuildKeptLine(*kept) : rl_keeping::KeptLine{});
    if (kept) {
        RenderComparison(rl_keeping::BuildComparison(*kept));
        RenderChoice(rl_keeping::BuildChoice(*kept));
    }
    if (header.state != rd::State::NoRun) {
        RenderCards(rd::BuildCards(facts));
        RenderReturnParts(rd::BuildReturnParts(facts));
        if (Running()) RenderWatch();
        RenderCharts();
    }
}

void TrainingDashboardPanel::Render() {
    if (!visible_) return;
    ImGui::SetNextWindowSize(ImVec2(760, 820), ImGuiCond_FirstUseEver);
    if (std::exchange(focus_next_, false)) ImGui::SetNextWindowFocus();
    // Collapsed or behind another dock tab: skip the body (TOFIX129 0.6).
    if (!ImGui::Begin(GetName(), &visible_)) {
        ImGui::End();
        return;
    }
    if (ImGui::BeginTabBar("##rl_dashboard_tabs", ImGuiTabBarFlags_DrawSelectedOverline)) {
        const auto wanted = std::exchange(select_tab_, std::nullopt);
        const auto flags = [&wanted](Tab tab) {
            return wanted == tab ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
        };
        const auto tab_item = [&flags](const char* name, const char* help, Tab tab) {
            const bool shown = ImGui::BeginTabItem(name, nullptr, flags(tab));
            ui::Tooltip(help);
            return shown;
        };
        if (tab_item("Task rules", "What the environment does and what the policy learns, before you train", Tab::Rules)) {
            RenderRulesTab();
            ImGui::EndTabItem();
        }
        if (tab_item("Train", "The run: its figures, charts and policy", Tab::Train)) {
            RenderTrain();
            ImGui::EndTabItem();
        }
        if (python_page_ && tab_item("Python SDK", "Scripts that train this graph or step its environment from Python", Tab::Python)) {
            ::gui::RenderPython(python_page_());
            ImGui::EndTabItem();
        }
        if (tab_item("Evaluate", "Plays trained policies on conditions you choose, seen in training and held out", Tab::Evaluate)) {
            evaluate_->Draw(Running());
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::End();

    // Charts opened in their own windows keep the wheel zoom.
    for (const auto& name : order_) metrics_[name].view->DrawOwnWindow(MetricOptions(name));
    term_view_->DrawOwnWindow(TermChartOptions());
    RunPendingExport();
    if (std::exchange(clear_confirmed_, false)) ResetRLMetrics();
    if (const auto action = std::exchange(after_frame_, nullptr)) action();
}

void TrainingDashboardPanel::RenderHeader(const rd::RunFacts& facts, const rd::Header& header,
                                          const rl_keeping::KeptLine& kept) {
    const ui::Tokens& t = ui::CurrentTokens();
    const bool running = facts.running;
    const bool ended = header.state == rd::State::ReachedTarget || header.state == rd::State::RanAllSteps ||
                       header.state == rd::State::Stopped || header.state == rd::State::Failed;
    ui::BeginCard("##rl_header");

    // Row 1: the state and the update, then the run's actions at the right;
    // each part moves to the next line when the window is narrow.
    ui::FlowRow row;
    row.Next(0.0f);
    ui::Chip(header.pill.c_str(), ToneColour(header.pill_tone));
    if (!header.beside.empty()) {
        row.Next(ImGui::CalcTextSize(header.beside.c_str()).x);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text, "%s", header.beside.c_str());
    }
    const char* pause_label = facts.paused ? ICON_FA_PLAY " Resume" : ICON_FA_PAUSE " Pause";
    const char* stop_label = ICON_FA_STOP " Stop";
    const char* play_label = ICON_FA_PLAY " Play policy";
    const char* save_label = "Save policy...";
    const char* more_label = "More " ICON_FA_CHEVRON_DOWN;
    const bool policy = ended && facts.has_policy;
    const bool show_pause = running && header.pause_offered;
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    float actions_width = ui::ButtonWidth(more_label, ui::ButtonSize::Small);
    if (running) actions_width += ui::ButtonWidth(stop_label, ui::ButtonSize::Small) + spacing;
    if (show_pause) actions_width += ui::ButtonWidth(pause_label, ui::ButtonSize::Small) + spacing;
    if (policy)
        actions_width += ui::ButtonWidth(play_label, ui::ButtonSize::Small) +
                         ui::ButtonWidth(save_label, ui::ButtonSize::Small) + spacing * 2.0f;
    ui::SameLineRight(actions_width);
    ui::FlowRow buttons;
    if (show_pause) {
        buttons.Next(ui::ButtonWidth(pause_label, ui::ButtonSize::Small));
        if (ui::SecondaryButton(pause_label)) {
            if (facts.paused && controls_.resume) controls_.resume();
            else if (!facts.paused && controls_.pause) controls_.pause();
        }
    }
    if (running) {
        buttons.Next(ui::ButtonWidth(stop_label, ui::ButtonSize::Small));
        if (ui::DangerButton(stop_label) && controls_.stop) controls_.stop();
        // (Save now is offered while the run trains and writes checkpoints)
        ui::Tooltip(rd::StopHelp(run_ && run_->off_policy, kept.save_now).c_str());
    }
    if (policy) {
        buttons.Next(ui::ButtonWidth(play_label, ui::ButtonSize::Small));
        if (ui::PrimaryButton(play_label, true, nullptr, ui::ButtonSize::Small) && controls_.play) controls_.play();
        buttons.Next(ui::ButtonWidth(save_label, ui::ButtonSize::Small));
        if (ui::SecondaryButton(save_label) && controls_.save) controls_.save();
    }
    buttons.Next(ui::ButtonWidth(more_label, ui::ButtonSize::Small));
    if (ui::SecondaryButton(more_label)) ImGui::OpenPopup("##rl_actions");
    if (ImGui::BeginPopup("##rl_actions")) {
        if (ImGui::MenuItem(ICON_FA_FILE_EXPORT " Export updates (CSV)...", nullptr, false, !updates_.empty()))
            pending_export_ = true;
        const bool off_policy = run_ && run_->off_policy;
        ui::Tooltip(updates_.empty() ? "No update or report yet. A script's values are in each chart's Export."
                    : off_policy     ? "Every report's figures: steps, gradient steps, returns, losses, mean Q, "
                                       "entropy weight or exploration, replay buffer, speed. Asks where to save."
                                     : "Every update's figures: steps, returns, losses, entropy, KL, clip fraction, "
                                       "speed. Asks where to save.");
        ImGui::Separator();
        const bool can_clear = !running && header.state != rd::State::NoRun && kept.clear_blocked.empty();
        ImGui::PushStyleColor(ImGuiCol_Text, can_clear ? t.error : t.text_dim);
        if (ImGui::MenuItem(ICON_FA_TRASH " Clear all...", nullptr, false, can_clear)) open_clear_all_ = true;
        ImGui::PopStyleColor();
        ui::Tooltip(running                       ? "Stop the run first."
                    : !kept.clear_blocked.empty() ? kept.clear_blocked.c_str()
                                                  : "Clears the figures and charts from the dashboard. Asks first.");
        ImGui::EndPopup();
    }
    if (open_clear_all_) {
        ImGui::OpenPopup(kClearTitle);
        open_clear_all_ = false;
    }
    std::vector<std::string> bullets;
    if (facts.has_policy)
        bullets.push_back("Play policy and Save policy... of this run go with it: save the policy first to keep it.");
    if (ui::ConfirmDialog(kClearTitle, "This clears the run's figures and charts from the dashboard.", "Clear all", true,
                          bullets) == ui::DialogResult::Primary) {
        // After this frame: the cards and charts still to draw read the lists a reset frees
        clear_confirmed_ = true;
    }
    Wrapped(export_failed_ ? t.error : t.success, export_note_);

    // Progress, the run and where it runs
    if (header.show_progress) ui::ProgressLine(static_cast<float>(header.progress), ended ? ToneColour(header.progress_tone) : t.accent);
    Wrapped(t.text_dim, header.run_line);
    Wrapped(ToneColour(header.where_tone), header.where_line);
    Wrapped(ToneColour(header.note_tone), header.note);
    Wrapped(ToneColour(header.result_tone), header.result);
    if (!header.failed_term.name.empty()) {
        if (controls_.show_term) {
            if (ui::LinkButton("Show the term")) controls_.show_term(header.failed_term);
            if (controls_.view_code) ImGui::SameLine(0.0f, t.space_md);
        }
        if (controls_.view_code && ui::LinkButton("View code")) controls_.view_code(header.failed_term);
        if (!header.code_words.empty()) {
            ImGui::SetNextItemOpen(code_words_open_);
            code_words_open_ = ImGui::TreeNodeEx("Python's own words##rl_code_words",
                                                 ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanLabelWidth);
            if (code_words_open_) {
                ImFont* code = cyxwiz::gui::GetCodeFont();
                if (code) ImGui::PushFont(code);
                Wrapped(t.text, header.code_words);
                if (code) ImGui::PopFont();
            }
        }
    }
    RenderKeptLine(kept);
    Wrapped(t.text, header.policy_line);
    Wrapped(t.text_dim, header.hint);

    // Run details: the route, how it computes, the reference
    if (!header.details.empty()) {
        ImGui::Spacing();
        ImGui::SetNextItemOpen(run_details_open_);
        run_details_open_ = ImGui::TreeNodeEx("Run details##rl_run_details",
                                              ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanLabelWidth);
        ImGui::SameLine();
        Wrapped(t.text_faint, "device route, how it computes, the reference");
        if (run_details_open_) {
            std::vector<ui::KeyValue> rows;
            for (const auto& r : header.details) rows.push_back({r.key, r.value});
            ui::FactsTable("##rl_details", rows);
        }
    }
    ui::EndCard();
}

// What the run keeps on disk, as one line that flows: where it was resumed,
// its last checkpoint, its best so far, Save now. A part that does not fit
// beside the one before starts the next line; one wider than the card wraps.
void TrainingDashboardPanel::RenderKeptLine(const rl_keeping::KeptLine& line) {
    if (!line.Shown()) return;
    const ui::Tokens& t = ui::CurrentTokens();
    ui::FlowRow row;
    // A part wider than the card takes more than one line. The part after it starts a line of its
    // own: beside it, it would stand next to the paragraph's first line.
    bool wrapped = false;
    const auto next = [&row, &wrapped](float width) {
        if (wrapped) row.first = true;
        row.Next(width);
        wrapped = false;
    };
    const auto part = [&](const ImVec4& colour, const std::string& text, const std::string& tooltip) {
        if (text.empty()) return;
        next(ImGui::CalcTextSize(text.c_str()).x);
        Wrapped(colour, text);
        wrapped = ImGui::GetItemRectSize().y > ImGui::GetTextLineHeight() * 1.5f;
        ui::Tooltip(tooltip.c_str());
    };
    part(t.text_dim, line.resumed, line.resumed_tooltip);
    part(KeepTone(line.saved_tone), line.saved, line.saved_tooltip);
    part(t.text_dim, line.best, {});
    if (line.save_now) {
        next(ImGui::CalcTextSize(line.save_now_label.c_str()).x);
        if (!line.save_now_enabled) ImGui::TextColored(t.text_faint, "%s", line.save_now_label.c_str());
        else if (ui::InlineLink(line.save_now_label.c_str()) && controls_.save_now) controls_.save_now();
        ui::Tooltip(line.save_now_tooltip.c_str());
    }
    Wrapped(t.caution, line.resumed_note);
}

// The run's end, while its best policy and its last one play the same starts
void TrainingDashboardPanel::RenderComparison(const rl_keeping::Comparison& state) {
    if (!state.shown) return;
    const ui::Tokens& t = ui::CurrentTokens();
    ui::BeginCard("##rl_comparison");
    ui::CardTitle(state.title.c_str());
    Wrapped(t.text, state.text);
    ui::ProgressLine(static_cast<float>(state.progress), t.accent);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "%s", state.count.c_str());
    ui::SameLineRight(ui::ButtonWidth(state.skip.c_str(), ui::ButtonSize::Small));
    if (ui::SecondaryButton(state.skip.c_str()) && controls_.skip_comparison) controls_.skip_comparison();
    ui::Tooltip(state.skip_tooltip.c_str());
    ui::EndCard();
}

// After the run: its best policy and its last one, and the one Play policy,
// Save policy... and Evaluate use
void TrainingDashboardPanel::RenderChoice(const rl_keeping::Choice& choice) {
    if (!choice.shown) return;
    const ui::Tokens& t = ui::CurrentTokens();
    ui::BeginCard("##rl_choice");
    Wrapped(t.text, choice.title);
    // Each part of a row is as wide as the wider of the two rows', so both
    // bars begin at the same place and are as long: they share one scale
    const float gap = t.space_lg;
    const auto value_width = [&t](const rl_keeping::Candidate& row) {
        return ImGui::CalcTextSize(row.value.c_str()).x + t.space_sm + ImGui::CalcTextSize(row.value_label.c_str()).x;
    };
    float name = 0.0f, where = 0.0f, value = 0.0f;
    for (const auto& row : choice.rows) {
        name = std::max(name, ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x +
                                  ImGui::CalcTextSize(row.name.c_str()).x);
        where = std::max(where, ImGui::CalcTextSize(row.where.c_str()).x);
        value = std::max(value, value_width(row));
    }
    const float left = ImGui::GetCursorPosX();
    const float room = ImGui::GetContentRegionAvail().x;
    const float texts = name + gap + where + gap + value;
    const bool columns = texts <= room;                           // else the parts flow: a narrow dashboard
    const bool beside = columns && room - texts - gap >= 140.0f;  // the bar beside the words, else under them
    for (const auto& row : choice.rows) {
        ImGui::PushID(row.best ? "best" : "last");
        ui::FlowRow flow;
        flow.Next(name);
        if (ImGui::RadioButton(row.name.c_str(), row.chosen) && !row.chosen && controls_.keep) controls_.keep(row.best);
        ui::Tooltip(row.tooltip.c_str());
        if (columns) ImGui::SameLine(left + name + gap);
        else flow.Next(ImGui::CalcTextSize(row.where.c_str()).x);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "%s", row.where.c_str());
        if (columns) ImGui::SameLine(left + name + gap + where + gap);
        else flow.Next(value_width(row));
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text, "%s", row.value.c_str());
        ImGui::SameLine(0.0f, t.space_sm);
        ImGui::TextColored(t.text_dim, "%s", row.value_label.c_str());
        if (row.has_range) {
            if (beside) ImGui::SameLine(left + texts + gap);
            RangeBar(row, beside ? room - texts - gap : room);
        }
        ImGui::PopID();
    }
    Wrapped(KeepTone(choice.difference_tone), choice.difference);
    Wrapped(KeepTone(choice.note_tone), choice.note);
    ui::EndCard();
}

// The graph's last run, when it did not end (a crash, a power cut): go on
// with it, play its policy, or see the other runs. The actions run after the
// frame: Resume starts a run, which clears what this frame still draws.
void TrainingDashboardPanel::RenderCutOff() {
    if (!cut_off_.card) return;
    const rl_keeping::CutOff& card = cut_off_.card();
    if (!card.shown) return;
    const ui::Tokens& t = ui::CurrentTokens();
    ui::BeginCard("##rl_cut_off");
    ui::FlowRow top;
    top.Next(0.0f);
    ui::Chip(card.pill.c_str(), t.caution);
    top.Next(ImGui::CalcTextSize(card.title.c_str()).x);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text, "%s", card.title.c_str());
    Wrapped(t.text, card.line);
    const std::string resume = std::string(ICON_FA_ROTATE_RIGHT " ") + card.resume;
    const std::string play = std::string(ICON_FA_PLAY " ") + card.play;
    // Another training, a test or a search holds Train: Resume says which instead of doing nothing
    const std::string busy = cut_off_.busy ? cut_off_.busy() : std::string();
    ui::FlowRow buttons;
    buttons.Next(ui::ButtonWidth(resume.c_str(), ui::ButtonSize::Small));
    if (ui::PrimaryButton(resume.c_str(), busy.empty(), busy.c_str(), ui::ButtonSize::Small)) after_frame_ = cut_off_.resume;
    if (busy.empty()) ui::Tooltip(card.resume_tooltip.c_str());
    buttons.Next(ui::ButtonWidth(play.c_str(), ui::ButtonSize::Small));
    if (ui::SecondaryButton(play.c_str())) after_frame_ = cut_off_.play;
    ui::Tooltip(card.play_tooltip.c_str());
    buttons.Next(ui::ButtonWidth(card.others.c_str(), ui::ButtonSize::Small));
    if (ui::SecondaryButton(card.others.c_str())) after_frame_ = cut_off_.others;
    ui::Tooltip(card.others_tooltip.c_str());
    buttons.Next(ImGui::CalcTextSize(card.not_now.c_str()).x + 4.0f);
    if (ui::LinkButton(card.not_now.c_str())) after_frame_ = cut_off_.not_now;
    ui::Tooltip(card.not_now_tooltip.c_str());
    if (cut_off_.message) Wrapped(t.error, cut_off_.message());
    ui::EndCard();
}

void TrainingDashboardPanel::RenderCards(const std::vector<rd::Card>& cards) {
    if (cards.empty()) return;
    const ui::Tokens& t = ui::CurrentTokens();
    const auto dot = [&](int series) { return series < 0 ? t.info : ui::SeriesColour(t, static_cast<size_t>(series)); };
    struct Shown {
        std::string id, label, value, tooltip, change, line2, line3;
        ImVec4 dot, change_colour, line2_colour, line3_colour;
    };
    std::vector<Shown> shown;
    for (const auto& c : cards) {
        std::string change = c.change;
        if (c.direction != 0 && !change.empty())
            change = std::string(c.direction < 0 ? ICON_FA_CARET_DOWN : ICON_FA_CARET_UP) + " " + change;
        shown.push_back({c.id, c.label, c.value, c.tooltip, change, c.line2, c.line3, dot(c.series),
                         ToneColour(c.change_tone), t.text_dim, t.text});
    }
    // The environment's own figures (a curriculum's difficulty, falls) on a row of their own
    std::vector<Shown> environment;
    if (Running() || end_ != rd::End::None) {
        const auto* stats = last_report_ && run_ && run_->off_policy ? &last_report_->environment_stats
                            : last_update_                           ? &last_update_->environment_stats
                                                                     : nullptr;
        if (stats) {
            for (size_t i = 0; i < stats->size(); ++i) {
                const auto& s = (*stats)[i];
                environment.push_back({"##rl_env_" + std::to_string(i), s.label, s.value, {}, {}, s.note, {}, t.info,
                                       t.text_dim, t.text_dim, t.text});
            }
        }
    }

    // As many columns as cards of at least 150 px fit
    const auto draw = [&](const char* id, const std::vector<Shown>& list) {
        if (list.empty()) return;
        const float available = ImGui::GetContentRegionAvail().x;
        const int columns = std::clamp(static_cast<int>(available / 150.0f), 1, static_cast<int>(list.size()));
        ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(4.0f, 4.0f));
        if (ImGui::BeginTable(id, columns, ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_NoPadOuterX)) {
            for (const auto& c : list) {
                ImGui::TableNextColumn();
                ui::KpiCard(c.id.c_str(), c.label.c_str(), c.dot, c.value.c_str(), c.tooltip.c_str(), c.change.c_str(),
                            c.change_colour, c.line2.c_str(), c.line2_colour, c.line3.empty() ? nullptr : c.line3.c_str(),
                            c.line3_colour);
            }
            ImGui::EndTable();
        }
        ImGui::PopStyleVar();
    };
    draw("##rl_kpis", shown);
    draw("##rl_env_kpis", environment);
}

void TrainingDashboardPanel::RenderReturnParts(const rd::ReturnParts& parts) {
    if (!parts.Shown()) return;
    const ui::Tokens& t = ui::CurrentTokens();
    const ImGuiStyle& style = ImGui::GetStyle();
    const float line = ImGui::GetTextLineHeight();
    ui::BeginCard("##rl_return_parts");
    // The title, and its words beside it when they fit (under it when they do not)
    if (!parts.title.empty()) {
        {
            ui::FontScope medium(ui::Font::Medium);
            ImGui::TextUnformatted(parts.title.c_str());
        }
        if (ImGui::GetItemRectSize().x + t.space_md + ImGui::CalcTextSize(parts.subtitle.c_str()).x <=
            ImGui::GetContentRegionAvail().x)
            ImGui::SameLine(0.0f, t.space_md);
        Wrapped(t.text_dim, parts.subtitle);
    }

    const auto right = [](const ImVec4& colour, const std::string& text) {
        const float room = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(text.c_str()).x;
        if (room > 0.0f) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + room);
        ImGui::TextColored(colour, "%s", text.c_str());
    };
    if (!parts.rows.empty()) {
        constexpr const char* kPerEpisode = "Per episode";
        constexpr const char* kShare = "Share";
        const float dot = 8.0f, dot_room = dot + style.ItemInnerSpacing.x + 4.0f;
        float name_width = ImGui::CalcTextSize("Term").x, value_width = ImGui::CalcTextSize(kPerEpisode).x,
              share_width = ImGui::CalcTextSize(kShare).x;
        {
            ui::FontScope medium(ui::Font::Medium);
            for (const auto& row : parts.rows) name_width = (std::max)(name_width, dot_room + ImGui::CalcTextSize(row.name.c_str()).x);
            value_width = (std::max)(value_width, ImGui::CalcTextSize(parts.total.c_str()).x);
        }
        // The sum row's label stands in the name column too
        name_width = (std::max)(name_width, dot_room + ImGui::CalcTextSize(parts.total_label.c_str()).x);
        for (const auto& row : parts.rows) {
            name_width = (std::max)(name_width, dot_room + ImGui::CalcTextSize(row.note.c_str()).x);
            value_width = (std::max)(value_width, ImGui::CalcTextSize(row.value.c_str()).x);
            share_width = (std::max)(share_width, ImGui::CalcTextSize(row.share.c_str()).x);
        }
        // A long name wraps inside its column: the bars keep at least a third of the card
        name_width = (std::min)(name_width, ImGui::GetContentRegionAvail().x * 0.4f);
        ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(6.0f, 3.0f));
        if (ImGui::BeginTable("##rl_terms", 4, ImGuiTableFlags_NoPadOuterX)) {
            ImGui::TableSetupColumn("##term", ImGuiTableColumnFlags_WidthFixed, name_width);
            ImGui::TableSetupColumn("##bar", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("##value", ImGuiTableColumnFlags_WidthFixed, value_width);
            ImGui::TableSetupColumn("##share", ImGuiTableColumnFlags_WidthFixed, share_width);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextColored(t.text_dim, "Term");
            ImGui::TableNextColumn();
            ImGui::TableNextColumn();
            right(t.text_dim, kPerEpisode);
            ImGui::TableNextColumn();
            right(t.text_dim, kShare);

            ImDrawList* draw = ImGui::GetWindowDrawList();
            float table_left = 0.0f, table_right = 0.0f;
            for (size_t i = 0; i < parts.rows.size(); ++i) {
                const auto& row = parts.rows[i];
                const ImVec4 colour = row.series < 0 ? t.text_dim : ui::SeriesColour(t, static_cast<size_t>(row.series));
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                const ImVec2 at = ImGui::GetCursorScreenPos();
                table_left = at.x;
                draw->AddCircleFilled(ImVec2(at.x + dot * 0.5f, at.y + line * 0.5f), dot * 0.5f, ImGui::GetColorU32(colour));
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + dot_room);
                ImGui::PushTextWrapPos(0.0f);
                {
                    ui::FontScope medium(ui::Font::Medium);
                    ImGui::TextUnformatted(row.name.c_str());
                }
                if (!row.note.empty()) {
                    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + dot_room);
                    ImGui::TextColored(t.text_dim, "%s", row.note.c_str());
                }
                ImGui::PopTextWrapPos();
                const float row_height = (std::max)(line, ImGui::GetCursorScreenPos().y - style.ItemSpacing.y - at.y);
                const float centre = (row_height - line) * 0.5f;

                // The bar: gains to the right of zero, losses to its left
                ImGui::TableNextColumn();
                const ImVec2 bar_at = ImGui::GetCursorScreenPos();
                const float width = ImGui::GetContentRegionAvail().x;
                const float bar_height = 14.0f, edge = (std::min)(24.0f, width * 0.25f);
                float zero = width * static_cast<float>(parts.zero);
                if (parts.zero > 0.0) zero = (std::max)(zero, edge);  // room for the smallest loss
                if (parts.zero < 1.0) zero = (std::min)(zero, width - edge);
                const float zero_x = bar_at.x + zero, top = bar_at.y + (row_height - bar_height) * 0.5f;
                draw->AddLine(ImVec2(zero_x, bar_at.y), ImVec2(zero_x, bar_at.y + row_height),
                              ImGui::GetColorU32(t.text_faint));
                if (row.bar > 0.0) {
                    const float length = (std::max)(3.0f, (width - zero - 1.0f) * static_cast<float>(row.bar));
                    draw->AddRectFilled(ImVec2(zero_x + 1.0f, top), ImVec2(zero_x + 1.0f + length, top + bar_height),
                                        ImGui::GetColorU32(colour), 2.0f, ImDrawFlags_RoundCornersRight);
                } else if (row.bar < 0.0) {
                    const float length = (std::max)(3.0f, zero * static_cast<float>(-row.bar));
                    draw->AddRectFilled(ImVec2(zero_x - length, top), ImVec2(zero_x, top + bar_height),
                                        ImGui::GetColorU32(colour), 2.0f, ImDrawFlags_RoundCornersLeft);
                }
                ImGui::Dummy(ImVec2(width, row_height));

                ImGui::TableNextColumn();
                ImGui::SetCursorPosY(ImGui::GetCursorPosY() + centre);
                right(t.text, row.value);
                table_right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
                ImGui::TableNextColumn();
                ImGui::SetCursorPosY(ImGui::GetCursorPosY() + centre);
                right(t.text_dim, row.share);
                table_right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
            }
            // The sum row under a thin line: the parts add up to the mean return
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            const float sum_y = ImGui::GetCursorScreenPos().y - 1.0f;
            draw->AddLine(ImVec2(table_left, sum_y), ImVec2(table_right, sum_y), ImGui::GetColorU32(t.border_soft));
            ImGui::Dummy(ImVec2(0.0f, 2.0f));
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + dot_room);
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(parts.total_label.c_str());
            ImGui::PopTextWrapPos();
            ImGui::TableNextColumn();
            ImGui::TableNextColumn();
            ImGui::Dummy(ImVec2(0.0f, 2.0f));
            {
                ui::FontScope medium(ui::Font::Medium);
                right(t.text, parts.total);
            }
            ImGui::EndTable();
        }
        ImGui::PopStyleVar();
    }

    // How episodes ended: the label, then each ending and its share, wrapping as words do
    if (!parts.endings.empty()) {
        if (!parts.rows.empty()) ImGui::Dummy(ImVec2(0.0f, t.space_sm));
        const float gap = 18.0f, right_edge = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;
        ImGui::TextColored(t.text_dim, "%s", parts.endings_label.c_str());
        for (const auto& ending : parts.endings) {
            ImGui::SameLine(0.0f, gap);
            if (ImGui::GetCursorPosX() + ImGui::CalcTextSize(ending.c_str()).x > right_edge) ImGui::NewLine();
            ImGui::TextUnformatted(ending.c_str());
        }
    }
    ui::EndCard();
}

void TrainingDashboardPanel::RenderWatch() {
    if (!controls_.watch || !controls_.watch_view) return;
    const ui::Tokens& t = ui::CurrentTokens();
    namespace pb = rl_playback;
    const auto view = controls_.watch_view();
    ui::BeginCard("##rl_watch");
    ui::CardTitle("Watch progress");
    if (!view.unavailable.empty()) {
        Wrapped(t.text_dim, view.unavailable);
        controls_.watch(0, watch_every_);
        ui::EndCard();
        return;
    }
    ui::SegmentedControl("##watch_progress", pb::kWatchChoices, pb::kWatchChoiceCount, &watch_);
    if (watch_ == 1) {
        // An off-policy run (SAC, TD3, DQN) copies its policy network at a report (every report_every steps)
        const bool off_policy = run_ && run_->off_policy;
        const std::string every_tip =
            off_policy ? "Reports between two copies of the " + std::string(run_->dqn ? "Q network" : "actor") +
                             " (a report every " + plot::Thousands(static_cast<long long>(run_->report_every)) +
                             " steps)"
                       : std::string("Updates between two copies of the networks");
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "Take the networks every");
        ImGui::SameLine();
        ui::NumberField("##watch_every", &watch_every_, 1, 1000, 1, 60.0f, every_tip.c_str());
        ImGui::SameLine();
        ImGui::TextColored(t.text_dim, "%s", off_policy ? "reports" : "updates");
        ImGui::SameLine();
        if (ui::SecondaryButton("Now") && controls_.watch_now) controls_.watch_now();
        ui::Tooltip(off_policy ? "Take the networks at the next report" : "Take the networks at the next update");
        // What the preview plays: which networks, its episodes, how it plays
        if (ImGui::BeginTable("##watch_facts", 2, ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("##l", ImGuiTableColumnFlags_WidthFixed);
            ImGui::TableSetupColumn("##v", ImGuiTableColumnFlags_WidthStretch);
            FactRow("Preview of", view.preview_of);
            FactRow("Its episodes", view.episodes);
            FactRow("Plays", "best actions, real time, the run's own ground and settings");
            ImGui::EndTable();
        }
        Wrapped(t.error, view.message);
    }
    controls_.watch(watch_, watch_every_);
    Wrapped(t.text_dim, std::string(pb::kWatchHint) + " Preferences > Simulation keeps the default.");
    if (watch_ != 0 && controls_.show_view && ui::SecondaryButton(view.view_label.c_str())) controls_.show_view();
    ui::EndCard();
}

void TrainingDashboardPanel::RenderCharts() {
    ui::BeginCard("##rl_charts");
    ui::CardTitle("Charts");
    ImGui::SameLine();
    // Reward terms: only for a run whose environment names them
    static const char* const kTabs[] = {"Episodes", "Policy diagnostics", "Reward terms"};
    const bool terms = !reward_terms_.empty();
    if (!terms && chart_tab_ == 2) chart_tab_ = 0;
    ui::SegmentedControl("##rl_chart_tab", kTabs, terms ? 3 : 2, &chart_tab_);

    std::vector<std::string> names;
    if (chart_tab_ == 0) {
        names = {"episode_reward", "episode_length"};
    } else if (chart_tab_ == 2) {
        names = {"episode_reward"};  // under the terms: what they add up to
    } else {
        // Every diagnostic with values, the learner's main loss first (even
        // before its first value), the rest in registration order
        const char* main_loss = run_ && run_->dqn          ? "loss"
                                : run_ && run_->off_policy ? "critic_loss"
                                                           : "policy_loss";
        names = {main_loss};
        for (const auto& name : order_)
            if (name != "episode_reward" && name != "episode_length" && name != main_loss &&
                !metrics_[name].history.empty())
                names.push_back(name);
    }
    const bool wide = ImGui::GetContentRegionAvail().x >= 900.0f;
    const float height = chart_tab_ != 1 ? (wide ? 300.0f : 240.0f) : (wide ? 190.0f : 170.0f);
    if (wide && ImGui::BeginTable("##rl_chart_grid", 2, ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_NoPadOuterX)) {
        if (chart_tab_ == 2) {
            ImGui::TableNextColumn();
            RenderTermChart(height);
        }
        for (const auto& name : names) {
            ImGui::TableNextColumn();
            RenderMetric(name, height);
        }
        ImGui::EndTable();
    } else {
        if (chart_tab_ == 2) RenderTermChart(height);
        for (const auto& name : names) RenderMetric(name, height);
    }
    ui::EndCard();
}

void TrainingDashboardPanel::RenderTermChart(float height) {
    if (term_chart_dirty_) {
        // Each term's part of the mean return by environment step: a line each, in the card's colours
        const rd::RunFacts facts = Facts();
        const rd::TermSeries series = rd::BuildTermSeries(facts);
        plot::PlotSpec spec;
        spec.kind = plot::Kind::Line;
        spec.title = "Return by term";
        spec.x_label = "environment steps";
        spec.legend = true;
        plot::Source src;
        plot::SourceColumn x;
        x.name = "steps";  // never a term's own name
        while (std::find(series.names.begin(), series.names.end(), x.name) != series.names.end()) x.name += '_';
        spec.x_column = x.name;
        x.numbers = series.steps;
        src.columns.push_back(std::move(x));
        for (size_t i = 0; i < series.names.size(); ++i) {
            plot::SourceColumn y;
            y.name = series.names[i];
            y.numbers = series.values[i];
            spec.y_columns.push_back(y.name);
            src.columns.push_back(std::move(y));
        }
        plot::Prepared p = plot::Prepare(spec, src);
        if (series.steps.empty()) p.problem = "No episode has finished yet.";
        term_view_->SetData(std::move(p));
        term_chart_dirty_ = false;
    }
    {
        ui::FontScope medium(ui::Font::Medium);
        ImGui::TextUnformatted("Return by term");
    }
    plot::PlotView::Options o = TermChartOptions();
    o.zoom_with_ctrl = true;
    term_view_->Draw(ImVec2(0, height), o);
}

plot::PlotView::Options TrainingDashboardPanel::TermChartOptions() const {
    plot::PlotView::Options o;
    o.export_name = "reward_terms";
    return o;  // series colours from the first: the card's dots
}

void TrainingDashboardPanel::RenderMetric(const std::string& name, float height) {
    auto& m = metrics_[name];
    const bool by_steps = !m.steps.empty() && m.steps.size() == m.history.size();
    const bool reference = by_steps && name == "episode_reward" && run_ && run_->reference;
    // An Engine run reports the mean return of the last 100 episodes; a script, each episode's reward
    const std::string label = name == "episode_reward" && run_ ? std::string("Mean return") : m.display_name;
    if (m.dirty) {
        // The value by report number, or by environment step for an Engine run
        // (with the SB3 reference of the same settings under the return).
        plot::PlotSpec spec;
        spec.kind = plot::Kind::Line;
        spec.x_column = "report";
        spec.y_columns = {label};
        spec.title = label;
        spec.x_label = by_steps ? "environment steps"
                                : (name == "episode_reward" || name == "episode_length" ? "episode" : "update");
        spec.legend = reference;
        plot::Source src;
        plot::SourceColumn x, y;
        x.name = "report";
        if (by_steps) {
            x.numbers = m.steps;
        } else {
            x.numbers.resize(m.history.size());
            std::iota(x.numbers.begin(), x.numbers.end(), 1.0);
        }
        y.name = label;
        y.numbers = m.history;
        src.columns = {std::move(x), std::move(y)};
        if (reference) {
            plot::SourceColumn ref;
            ref.name = std::string(kReferenceColumn) + " (" + run_->reference->label + ")";
            for (const double s : m.steps) ref.numbers.push_back(run_->reference->At(s).value_or(std::nan("")));
            spec.y_columns.push_back(ref.name);
            src.columns.push_back(std::move(ref));
        }
        plot::Prepared p = plot::Prepare(spec, src);
        if (m.history.empty()) p.problem = "No values yet.";
        // The count is the run's own values, not the reference's beside them
        if (reference && p.label.state == plot::DataLabel::State::Exact) p.label.shown = p.label.total = m.history.size();
        m.view->SetData(std::move(p));
        m.dirty = false;
    }
    {
        ui::FontScope medium(ui::Font::Medium);
        ImGui::TextUnformatted(label.c_str());
    }
    plot::PlotView::Options o = MetricOptions(name);
    // The wheel scrolls the dashboard; Ctrl + wheel zooms the chart (B4-10)
    o.zoom_with_ctrl = true;
    m.view->Draw(ImVec2(0, height), o);
}

plot::PlotView::Options TrainingDashboardPanel::MetricOptions(const std::string& name) const {
    plot::PlotView::Options o;
    o.export_name = name;
    // The series colour by registration order (return violet, length sky...).
    o.colour_offset = static_cast<size_t>(std::find(order_.begin(), order_.end(), name) - order_.begin());
    const auto it = metrics_.find(name);
    const bool by_steps = it != metrics_.end() && !it->second.steps.empty() &&
                          it->second.steps.size() == it->second.history.size();
    if (name == "episode_reward" && run_ && by_steps && std::isfinite(run_->target_return))
        o.y_lines.push_back({static_cast<double>(run_->target_return), TargetLabel(run_->target_return)});
    return o;
}

void TrainingDashboardPanel::RunPendingExport() {
    if (!pending_export_) return;
    pending_export_ = false;
    if (updates_.empty()) return;
    const std::string csv = rd::UpdatesCsv(updates_, run_ && run_->off_policy, reward_terms_);
    const std::string root = ProjectManager::Instance().GetProjectRoot();
    const std::string folder = root.empty() ? std::string() : (std::filesystem::path(root) / "exports").string();
    const auto path = FileDialogs::SaveFile("Export updates", {{"CSV Files", "csv"}, {"All Files", "*"}},
                                            folder.empty() ? nullptr : folder.c_str(), "rl_updates.csv");
    if (!path) return;  // cancelled
    std::ofstream file(*path, std::ios::binary | std::ios::trunc);
    const bool ok = file && (file << csv) && file.flush();
    export_failed_ = !ok;
    export_note_ = ok ? "Saved the updates to " + *path : "Could not save the updates: could not write " + *path;
}

}  // namespace cyxwiz
