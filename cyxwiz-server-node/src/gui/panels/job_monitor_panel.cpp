#include "gui/panels/job_monitor_panel.h"

#include "core/node_questions.h"
#include "gui/job_views.h"
#include "gui/look.h"
#include "gui/ui_buttons.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"

#include <chrono>
#include <ctime>
#include <vector>

namespace cyxwiz::servernode::gui {

namespace pb = cyxwiz::daemon;
namespace ui = cyxwiz::ui;

namespace {
constexpr const char* kStopDialog = "Stop this job?";
}  // namespace

void JobMonitorPanel::Render() {
    const auto& t = ui::CurrentTokens();
    const auto& answers = node_.Answers();
    const auto now = core::TimeOf(answers, std::time(nullptr));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0f, 0.0f});
    Say(Face::Page, t.text_bright, "Jobs");
    SayOfList(answers.jobs_problem, answers.jobs.has_value());
    if (!answers.jobs) {
        ImGui::PopStyleVar();
        return;
    }
    if (!problem_.empty()) {
        Gap(12.0f);
        ui::NoticeLine(problem_, t.error);
    }
    int running = 0;
    bool stop = false;
    std::vector<const core::NodeJob*> ended;
    for (const auto& job : *answers.jobs) {
        if (core::HasEnded(job.phase)) {
            const bool finished = job.phase == core::JobPhase::Finished;
            if (shown_ == 0 || (shown_ == 1) == finished) ended.push_back(&job);
            continue;
        }
        Gap(18.0f);
        const auto shown = core::ShowJob(job, answers.status.node().reserved_until(), now);
        BeginJobCard(shown, running++);
        Gap(14.0f);
        if (ui::SecondaryButton("Stop this job", true, nullptr, ui::ButtonSize::Regular)) {
            stop_id_ = shown.id;
            stop_name_ = shown.name;
            problem_.clear();
            stop = true;
        }
        EndCard();
    }
    if (running == 0) {
        Gap(12.0f);
        Paragraph(Face::Body, t.text_dim, "No job is running. The node takes the next one by itself.");
    }
    if (stop) ImGui::OpenPopup(kStopDialog);
    StopDialog();

    Gap(18.0f);
    BeginCard("##ended", ImGui::GetContentRegionAvail().x);
    static constexpr const char* kShown[] = {"All", "Finished", "Not finished"};
    TitleBeside("Ended", ui::SegmentedControlWidth(kShown, 3));
    ui::SegmentedControl("##shown", kShown, 3, &shown_);
    Gap(8.0f);
    if (ended.empty()) Paragraph(Face::Body, t.text_dim, shown_ == 0 ? "No job has ended here yet." : "None of them.");
    else EndedJobRows(static_cast<int>(ended.size()), [&](int i) { return core::ShowEndedJob(*ended[static_cast<size_t>(i)], now); }, false);
    EndCard();
    ImGui::PopStyleVar();
}

void JobMonitorPanel::StopDialog() {
    if (!Agreed(kStopDialog, core::AskBeforeStopJob(stop_name_), "Stop the job")) return;
    pb::CancelJobRequest request;
    request.set_job_id(stop_id_);
    node_.Ask(&ipc::NodeWatch::Methods::CancelJob, request, std::chrono::seconds(30),
              [this](const grpc::Status& status, const pb::CancelJobResponse& answer) {
                  problem_ = !status.ok() ? ipc::NodeWatch::WhyNot(status) : answer.success() ? "" : answer.error_message();
                  node_.AskAll();
              });
}

}  // namespace cyxwiz::servernode::gui
