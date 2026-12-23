#include "rl_check_card.h"

#include "../core/async_task_manager.h"
#include "../core/rl_check_presentation.h"
#include "../core/training_activity.h"
#include "icons.h"
#include "ui_buttons.h"
#include "ui_fonts.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <imgui.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>

namespace gui {

namespace check = cyxwiz::rl_check;
namespace ui = cyxwiz::ui;
using cyxwiz::TaskState;

struct RLCheckCard::Job {
    cyxwiz::rl_rules::Target target;
    std::string name;
    std::shared_ptr<cyxwiz::AsyncTask> task;  // set before it is submitted
    std::atomic<int> steps{0};
    std::optional<cyxwiz::rl::TaskCheckResult> result;  // the worker's until the task has ended

    bool Running() const {
        const TaskState state = task->GetState();
        return state == TaskState::Pending || state == TaskState::Running;
    }
};

namespace {

ImVec4 Colour(check::Tone tone) {
    const ui::Tokens& t = ui::CurrentTokens();
    switch (tone) {
        case check::Tone::Good: return t.success;
        case check::Tone::Caution: return t.warning;
        case check::Tone::Bad: return t.error;
        case check::Tone::Plain: break;
    }
    return t.text;
}

const char* Mark(check::Tone tone) {
    return tone == check::Tone::Good ? ICON_FA_CHECK : tone == check::Tone::Bad ? ICON_FA_XMARK : ICON_FA_MINUS;
}

// Each check with its mark, and what it found beside it, or under it in a narrow window
void DrawRows(const std::vector<check::Row>& rows) {
    const ui::Tokens& t = ui::CurrentTokens();
    const bool narrow = ImGui::GetContentRegionAvail().x < 420.0f;
    float name_width = 0.0f;
    for (const auto& row : rows) name_width = std::max(name_width, ImGui::CalcTextSize(row.checked.c_str()).x);
    if (!ImGui::BeginTable("##rl_check_rows", narrow ? 2 : 3, ImGuiTableFlags_NoPadOuterX)) return;
    ImGui::TableSetupColumn("##mark", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize(ICON_FA_CHECK).x + t.space_xs);
    if (!narrow) ImGui::TableSetupColumn("##checked", ImGuiTableColumnFlags_WidthFixed, name_width + t.space_md);
    ImGui::TableSetupColumn("##found", ImGuiTableColumnFlags_WidthStretch);
    for (const auto& row : rows) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextColored(row.tone == check::Tone::Plain ? t.text_dim : Colour(row.tone), "%s", Mark(row.tone));
        ImGui::TableNextColumn();
        ui::TextWrapAnywhere(row.checked, t.text);
        if (!narrow) ImGui::TableNextColumn();
        ui::TextWrapAnywhere(row.text, t.text_dim);
    }
    ImGui::EndTable();
}

}  // namespace

RLCheckCard::RLCheckCard() = default;
RLCheckCard::~RLCheckCard() { Stop(); }

void RLCheckCard::Stop() {
    if (job_ && job_->Running()) job_->task->RequestCancel();
}

void RLCheckCard::StopIfUses(const std::function<bool(const std::string& environment_key)>& uses) {
    if (!job_ || !uses(job_->target.key)) return;
    Stop();
    // One still queued never reaches the environment: it is cancelled before its first copy is made
    while (job_->task->GetState() == TaskState::Running) std::this_thread::sleep_for(std::chrono::milliseconds(5));
}

void RLCheckCard::Start(const cyxwiz::rl_rules::Page& page) {
    auto job = std::make_shared<Job>();
    job->target = page.target;
    job->name = page.title;
    std::weak_ptr<Job> weak = job;  // the job holds its task: no circle
    job->task = std::make_shared<cyxwiz::LambdaTask>("Check task: " + page.title, [weak](cyxwiz::LambdaTask& task) {
        const auto mine = weak.lock();
        if (!mine) return task.MarkCancelled();
        std::stop_source stop;
        task.SetCancellationCallback([stop]() mutable { stop.request_stop(); });
        cyxwiz::rl::TaskCheckSpec spec;
        spec.environment_key = mine->target.key;
        spec.settings = mine->target.settings;
        int told = 0;
        auto result = cyxwiz::rl::RunTaskCheck(spec, stop.get_token(), [&](int steps) {
            mine->steps.store(steps);
            // In twentieths: each report is an event of a training that is traced meanwhile
            if (const int part = steps * 20 / spec.steps; part != std::exchange(told, part))
                task.ReportProgress(static_cast<float>(part) / 20.0f);
        });
        const bool cancelled = result.stopped == cyxwiz::rl::TaskCheckStop::Cancelled;
        mine->result = std::move(result);  // before the task ends: the card reads it from then on
        if (cancelled) task.MarkCancelled();
        else task.MarkCompleted();
    });
    job_ = std::move(job);
    show_result_ = true;
    cyxwiz::AsyncTaskManager::Instance().Submit(job_->task);
}

void RLCheckCard::Draw(const cyxwiz::rl_rules::Page& page, bool training) {
    const bool running = job_ && job_->Running();
    if (page.target.key.empty() && !training && !running) return;

    check::Facts facts;
    facts.training = training || cyxwiz::TrainingActivity::Busy();  // of any kind: it needs the processor
    facts.shown = page.target;
    facts.running = running;
    if (job_) {
        facts.checked = job_->target;
        facts.checked_name = job_->name;
        facts.stopping = running && job_->task->IsCancelRequested();
        facts.steps = job_->steps.load();
        if (!running) facts.result = job_->result;
    }
    const check::Card card = check::BuildCard(facts);
    const ui::Tokens& t = ui::CurrentTokens();

    ui::BeginCard("##rl_check");
    // The words, and the button at their right, or under them in a narrow window
    const float button_width = ui::ButtonWidth(card.button.c_str(), ui::ButtonSize::Small);
    const bool narrow = ImGui::GetContentRegionAvail().x < 420.0f;
    const auto words = [&] {
        {
            ui::FontScope medium(ui::Font::Medium);
            const std::string mark = card.tone == check::Tone::Good  ? ICON_FA_CHECK " "
                                     : card.tone == check::Tone::Bad ? ICON_FA_XMARK " "
                                                                     : "";
            ui::TextWrapAnywhere(mark + card.headline, Colour(card.tone));
        }
        ui::TextWrapAnywhere(card.text, t.text_dim);
    };
    const auto button = [&] {
        const bool clicked = ui::SecondaryButton(card.button.c_str(), card.disabled_reason.empty(),
                                                 card.disabled_reason.c_str());
        if (card.disabled_reason.empty())
            ui::Tooltip(card.action == check::Action::Cancel
                            ? "Stops the check. Nothing of your graph or its training changes"
                            : "Steps two pairs of copies of this task with the same fixed actions and compares them: valid "
                              "numbers, the same run for the same seed, the whole range of actions, episode ends and reward "
                              "terms. It uses copies of its own, and you can train without it");
        return clicked;
    };
    bool clicked = false;
    if (narrow) {
        words();
        clicked = button();
    } else if (ImGui::BeginTable("##rl_check_head", 2, ImGuiTableFlags_NoPadOuterX)) {
        ImGui::TableSetupColumn("##words", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("##button", ImGuiTableColumnFlags_WidthFixed, button_width);
        ImGui::TableNextColumn();
        words();
        ImGui::TableNextColumn();
        clicked = button();
        ImGui::EndTable();
    }
    if (card.progress >= 0.0f) ui::ProgressLine(card.progress, t.accent);
    if (!card.rows.empty()) {
        if (std::exchange(show_result_, false)) ImGui::SetNextItemOpen(card.open);
        const bool open = ImGui::TreeNodeEx("What was checked", ImGuiTreeNodeFlags_NoTreePushOnOpen |
                                                                    ImGuiTreeNodeFlags_SpanLabelWidth);
        ui::Tooltip("Every check with what it found, problems first");
        if (open) DrawRows(card.rows);
    }
    ui::EndCard();

    if (!clicked) return;
    if (card.action == check::Action::Cancel) Stop();
    else Start(page);
}

}  // namespace gui
