#include "model_window.h"

#include "../core/async_task_manager.h"
#include "../core/audio_formats.h"
#include "../core/file_dialogs.h"
#include "../core/path_text.h"
#include "../core/project_manager.h"
#include "../core/training_manager.h"
#include "icons.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <algorithm>
#include <utility>

namespace cyxwiz {

using Job = ModelWindowSession::Job;

namespace {

constexpr const char* kDot = " \xC2\xB7 ";

}  // namespace

void ModelWindow::BeginBlock(const char* id, ImVec2 size) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui::CurrentTokens().bg_window);
    ImGui::BeginChild(id, size,
                      size.y > 0.0f ? ImGuiChildFlags_AlwaysUseWindowPadding
                                    : ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PopStyleColor();
}

void ModelWindow::Wrapped(const ImVec4& colour, const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

ModelWindow::ModelWindow(const char* name, Words words, ImVec2 first_size)
    : Panel(name, false), words_(std::move(words)), first_size_(first_size) {}

void ModelWindow::Open() {
    visible_ = true;
    if (state_.loaded || state_.job == Job::Loading) return;
    TakeSessionModel();
    if (wanted_.empty()) wanted_ = last_;
}

void ModelWindow::TakeSessionModel() {
    const auto model = TrainingManager::Instance().GetActiveModelSnapshot().info;
    if (model && model->serial != seen_serial_) {
        seen_serial_ = model->serial;
        // After a Stop, the best checkpoint the run kept.
        const std::string& kept =
            model->checkpoint_path.empty() ? model->best_checkpoint_kept : model->checkpoint_path;
        if (!kept.empty()) {
            wanted_ = PathFromText(kept);
            origin_ = model->origin == ActiveModelOrigin::TrainedInSession ? "trained in this session"
                                                                           : "loaded in this session";
        }
    }
}

void ModelWindow::ChooseModel() {
    std::string folder;
    if (ProjectManager::Instance().HasActiveProject()) folder = ProjectManager::Instance().GetCheckpointsPath();
    if (const auto chosen =
            FileDialogs::SelectFolder(words_.folder.c_str(), folder.empty() ? nullptr : folder.c_str())) {
        wanted_ = PathFromText(*chosen);
        origin_.clear();
    }
}

void ModelWindow::ShowModel(model_window::Description model) {
    model_ = std::move(model);
    name_ = model_window::NameOf(model_.checkpoint);
    line_ = model_window::LoadedLine(model_);
}

void ModelWindow::FollowModel() {
    // Left open and empty, it takes the model a training makes meanwhile.
    if (!state_.loaded && wanted_.empty() && state_.job == Job::None) TakeSessionModel();
    // Refused while Train or another job runs; then it is asked again.
    if (!wanted_.empty() && state_.job == Job::None && Session().Load(wanted_).empty()) wanted_.clear();
    state_ = Follow();
    if (state_.loaded) last_ = state_.path;
}

void ModelWindow::Render() {
    if (!visible_) {
        if (std::exchange(open_, false)) {
            wanted_.clear();
            Session().Close();
            state_ = {};
            Closed();
        }
        return;
    }
    if (!std::exchange(open_, true) && wanted_.empty() && !state_.loaded) Open();  // shown by a saved layout
    ImGui::SetNextWindowSize(first_size_, ImGuiCond_FirstUseEver);
    if (ImGui::Begin(GetName(), &visible_)) {
        FollowModel();
        if (!state_.loaded) {
            RenderEmpty();
        } else {
            RenderModelBar();
            if (details_open_) RenderDetails();
            // The settings beside the rest; under it in a narrow window.
            const ImVec2 room = ImGui::GetContentRegionAvail();
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float rail = std::clamp(room.x * 0.32f, 260.0f, 340.0f);
            const bool beside = room.x >= 620.0f;
            if (beside) ImGui::BeginChild("##main", ImVec2(room.x - rail - gap, room.y));
            RenderMain();
            if (beside) {
                ImGui::EndChild();
                ImGui::SameLine();
            }
            BeginBlock("##settings", beside ? ImVec2(0.0f, room.y) : ImVec2(0.0f, 0.0f));
            RenderSide();
            ImGui::EndChild();
        }
    }
    ImGui::End();
}

void ModelWindow::RenderEmpty() {
    const auto& t = ui::CurrentTokens();
    const bool loading = state_.job == Job::Loading;
    const float width = std::min(520.0f, ImGui::GetContentRegionAvail().x);
    ImGui::Dummy(ImVec2(0.0f, ImGui::GetContentRegionAvail().y * 0.25f));
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (ImGui::GetContentRegionAvail().x - width) * 0.5f));
    BeginBlock("##empty", ImVec2(width, 0.0f));
    if (loading) {
        const auto stage = model_window::StageOf(state_);
        ImGui::TextColored(t.text_bright, "Loading %s", model_window::NameOf(state_.path).name.c_str());
        Wrapped(t.text_dim, stage.text);
        ui::ProgressLine(stage.fraction, t.running);
        ImGui::Spacing();
        if (ui::SecondaryButton("Cancel", !state_.stopping, "Stopping")) Session().Cancel();
    } else {
        ImGui::TextColored(t.text_bright, "%s", words_.none.c_str());
        if (!wanted_.empty()) {
            Wrapped(t.text_dim, model_window::WaitingLine(wanted_, ModelWindowSession::DeviceBusy()));
        } else if (!state_.load_error.empty()) {
            Wrapped(t.warning, model_window::NameOf(state_.path).name + ": " + state_.load_error);
        }
        Wrapped(t.text_dim, words_.which);
        ImGui::Spacing();
        if (ui::PrimaryButton("Choose a model...")) ChooseModel();
    }
    ImGui::EndChild();
}

void ModelWindow::RenderModelBar() {
    const auto& t = ui::CurrentTokens();
    BeginBlock("##bar");
    ImGui::TextColored(t.text_bright, "%s", name_.name.c_str());
    std::string from = origin_;
    if (!name_.kind.empty()) from += (from.empty() ? "" : kDot) + name_.kind;
    if (!from.empty()) {
        ui::FlowRow row;
        row.first = false;
        row.Next(ImGui::CalcTextSize(from.c_str()).x);
        ImGui::TextColored(t.text_dim, "%s", from.c_str());
    }
    const bool busy = state_.job != Job::None;
    const std::string status =
        busy ? (state_.stopping ? std::string("Stopping") : words_.working) : "Ready on " + state_.device;
    const char* change = "Change model...";
    const char* details = details_open_ ? "Hide details" : "Details";
    // Together at the right; in a window too narrow for that, from the left on
    // as many lines as they take.
    const float change_width = ui::ButtonWidth(change, ui::ButtonSize::Small);
    const float details_width = ImGui::CalcTextSize(details).x;
    const float together = ui::ChipWidth(status.c_str()) + change_width + details_width + 24.0f;
    const bool fits = together <= ImGui::GetContentRegionAvail().x;
    ui::FlowRow narrow;
    narrow.first = false;
    const auto next = [&](float width) {
        if (fits) ImGui::SameLine(0.0f, 12.0f);
        else narrow.Next(width);
    };
    if (fits) ui::SameLineRight(together);
    ui::Chip(status.c_str(), busy ? t.running : t.success);
    next(change_width);
    const std::string cancel_first = words_.working + "; Cancel first";
    if (ui::SecondaryButton(change, !busy, cancel_first.c_str())) ChooseModel();
    next(details_width);
    if (ui::LinkButton(details)) details_open_ = !details_open_;
    Wrapped(t.text_dim, line_);
    if (!wanted_.empty())
        Wrapped(t.warning, model_window::WaitingLine(wanted_, ModelWindowSession::DeviceBusy()));
    ImGui::EndChild();
    ImGui::Spacing();
}

void ModelWindow::RenderDetails() {
    const auto& t = ui::CurrentTokens();
    BeginBlock("##details");
    std::vector<ui::KeyValue> rows;
    for (const auto& fact : model_.details) rows.push_back({fact.key, fact.value});
    ui::KeyValueTable("##facts", rows, 2, true);
    for (const std::string& check : model_.checks) {
        ImGui::TextColored(t.success, ICON_FA_CIRCLE_CHECK);
        ImGui::SameLine();
        ImGui::TextUnformatted(check.c_str());
    }
    const std::string folder = PathText(model_.checkpoint);
    ui::TextWrapAnywhere(folder, t.text_dim);
    if (ui::LinkButton("Copy path")) ImGui::SetClipboardText(folder.c_str());
    RenderMoreDetails();
    ImGui::EndChild();
    ImGui::Spacing();
}

float ModelWindow::RunButtonWidth(const char* label) {
    return std::max(ui::ButtonWidth(label, ui::ButtonSize::Regular),
                    ui::ButtonWidth("Cancel", ui::ButtonSize::Regular));
}

bool ModelWindow::RunButton(const char* label, const std::string& blocker) {
    const float width = RunButtonWidth(label);
    if (state_.job != Job::Running)
        return ui::PrimaryButton(label, blocker.empty(), blocker.c_str(), ui::ButtonSize::Regular, width);
    if (ui::SecondaryButton("Cancel", !state_.stopping, "Stopping", ui::ButtonSize::Regular, width)) Session().Cancel();
    return false;
}

void ModelWindow::RenderRun() {
    const auto& t = ui::CurrentTokens();
    if (state_.job != Job::Running) {
        if (!state_.run_error.empty()) Wrapped(t.error, state_.run_error);
        return;
    }
    const auto stage = model_window::StageOf(state_);
    BeginBlock("##run");
    ImGui::TextUnformatted(stage.text.c_str());
    ui::ProgressLine(stage.fraction, t.running);
    Wrapped(t.text_faint, "The Engine stays usable meanwhile; Cancel stops it.");
    ImGui::EndChild();
    ImGui::Spacing();
}

namespace {

FileDialogs::FilterList RecordingFilters() {
    return {{"Recordings", audio_formats::ReadExtensions()}, {"All Files", "*"}};
}

}  // namespace

std::optional<clip::Recording> ChooseRecording(const char* title) {
    const auto chosen = FileDialogs::OpenFile(title, RecordingFilters());
    if (!chosen) return std::nullopt;
    return clip::ReadRecording(PathFromText(*chosen));
}

std::vector<std::filesystem::path> ChooseRecordings(const char* title) {
    std::vector<std::filesystem::path> files;
    for (const std::string& chosen : FileDialogs::OpenMultiple(title, RecordingFilters()))
        files.push_back(PathFromText(chosen));
    return files;
}

void WavSaver::Button(const char* title, const std::string& suggested,
                      const std::shared_ptr<const std::vector<float>>& samples, int sample_rate,
                      const std::function<std::string(const std::filesystem::path&)>& question) {
    const char* save = "Save WAV...";
    const char* replace = "Replace the recording?###replace_wav";
    ui::SameLineRight(ui::ButtonWidth(save, ui::ButtonSize::Regular));
    if (ui::SecondaryButton(save, !saving_, "Saving", ui::ButtonSize::Regular)) {
        // The system's dialog asks before a file that exists is chosen.
        if (const auto chosen = FileDialogs::SaveFile(title, {{"WAV audio", "wav"}}, nullptr, suggested.c_str())) {
            const std::filesystem::path file = PathFromText(*chosen);
            question_ = question ? question(file) : std::string();
            if (question_.empty()) {
                Save(file, samples, sample_rate);
            } else {
                asked_ = file;
                asked_samples_ = samples;
                asked_rate_ = sample_rate;
                ImGui::OpenPopup(replace);
            }
        }
    }
    const auto answer = ui::ConfirmDialog(replace, question_.c_str(), "Replace", true);
    if (answer == ui::DialogResult::None) return;
    if (answer == ui::DialogResult::Primary) Save(asked_, std::move(asked_samples_), asked_rate_);
    asked_samples_.reset();
}

void WavSaver::Save(const std::filesystem::path& file, std::shared_ptr<const std::vector<float>> samples,
                    int sample_rate) {
    saving_ = true;
    auto written = std::make_shared<AudioWriteResult>();
    AsyncTaskManager::Instance().RunAsync(
        "Saving a WAV file",
        [written, file, samples = std::move(samples), sample_rate](LambdaTask& task) {
            *written = AudioProcessing::WriteAudioFile(file, *samples, sample_rate);
            if (!written->valid) task.MarkFailed(written->error_message);
        },
        nullptr,
        [this, written, file](bool, const std::string&) {
            saving_ = false;
            wrong_ = !written->valid;
            saved_ = model_window::SavedText(*written, file);
        },
        alive_);
}

void WavSaver::RenderResult() const {
    const auto& t = ui::CurrentTokens();
    if (saved_.empty()) return;
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(wrong_ ? t.error : t.text_dim, "%s", saved_.c_str());
    ImGui::PopTextWrapPos();
}

}  // namespace cyxwiz
