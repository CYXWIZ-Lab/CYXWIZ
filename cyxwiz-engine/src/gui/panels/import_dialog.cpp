#include "import_dialog.h"
#include "../icons.h"
#include "../../core/async_task_manager.h"
#include "../../core/compiled_node_presentation.h"
#include "../../core/file_dialogs.h"
#include "../../core/model_importer.h"
#include "../../core/model_open_presentation.h"
#include "../../core/project_manager.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include <imgui.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cstdio>
#include <filesystem>

namespace cyxwiz {

ImportDialog::ImportDialog()
    : Panel("Open Model File", false) {
}

ImportDialog::~ImportDialog() {
    if (import_ && !import_->done.load()) AsyncTaskManager::Instance().Cancel(import_->task_id);
    for (auto& [thread, job] : workers_) {
        if (thread.joinable()) thread.join();
    }
}

void ImportDialog::Open() {
    is_open_ = true;
    // Reopened while a file is being read or imported: that stays on screen.
    if (job_ || (import_ && !import_->done.load())) return;
    import_.reset();
    input_path_[0] = '\0';
    probed_path_.clear();
    probe_ = ProbeResult{};
    published_ = PublishedModel{};
    error_.clear();
}

void ImportDialog::Close() {
    is_open_ = false;
}

void ImportDialog::StartJob(const std::string& path, bool extract) {
    auto job = std::make_shared<Job>();
    job->path = path;
    job->extract = extract;
    error_.clear();
    job_ = job;
    workers_.emplace_back(std::thread([job]() {
        ModelImporter importer;
        job->probe = importer.ProbeFile(job->path, job->extract ? &job->graph_json : nullptr);
        if (!job->extract && job->probe.valid && !job->probe.has_graph) job->published = LookAtPublishedModel(job->path);
        job->done = true;
    }), job);
}

void ImportDialog::CollectJob() {
    // Join the workers that finished (the current one and any replaced one).
    for (auto it = workers_.begin(); it != workers_.end();) {
        if (it->second->done.load()) {
            it->first.join();
            it = workers_.erase(it);
        } else {
            ++it;
        }
    }
    if (!job_ || !job_->done.load()) return;
    const std::shared_ptr<Job> job = std::move(job_);
    job_.reset();
    if (!job->extract) {
        const bool again = probed_path_ == job->path && !save_as_.empty();
        probed_path_ = job->path;
        probe_ = job->probe;
        published_ = std::move(job->published);
        if (published_.found && !again) {
            const std::filesystem::path folder = published_.weights.parent_path();
            const std::string name = (folder.has_filename() ? folder.filename().string() : "model") + ".cyxmodel";
            // Beside the project's other exports, or beside the model without a project
            save_as_ = ((ProjectManager::Instance().GetProjectRoot().empty() ? folder : "exports") / std::filesystem::path(name)).string();
            context_ = (std::min)(size_t{4096}, published_.longest_context);
        }
        if (context_ == 0) context_ = published_.longest_context;
        return;
    }
    if (job->graph_json.empty()) {
        error_ = "The graph in this file could not be read.";
        spdlog::error("Open Model File: no graph could be extracted from {}", job->path);
        return;
    }
    const bool opened = open_graph_callback_ && open_graph_callback_(job->probe, job->graph_json, job->path);
    if (opened) {
        Close();
    } else {
        error_ = "Studio could not open the graph in this file; the log has the details.";
    }
}

void ImportDialog::Render() {
    CollectJob();
    if (!is_open_) return;

    ImGui::SetNextWindowSize(ImVec2(600, 500), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    if (ImGui::Begin("Open a model file###open_model_file", &is_open_, ImGuiWindowFlags_NoCollapse)) {
        const float footer_h = ui::ButtonHeight(ui::ButtonSize::Regular) + ImGui::GetStyle().ItemSpacing.y * 2.0f;
        ImGui::BeginChild("##open_model_body", ImVec2(0.0f, -footer_h));
        if (import_) {
            RenderImport();
        } else {
            RenderFileField();
            if (Published()) RenderPublished();
            else RenderFile();
        }
        ImGui::EndChild();
        if (import_) RenderImportButtons();
        else if (Published()) RenderPublishedButtons();
        else RenderButtons();
    }
    ImGui::End();
}

void ImportDialog::RenderFileField() {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::TextColored(t.text_dim, "File");
    const float browse = ui::ButtonWidth("Browse...", ui::ButtonSize::Small);
    const float field = ImGui::GetContentRegionAvail().x - browse - ImGui::GetStyle().ItemSpacing.x;
    ImGui::SetNextItemWidth((std::max)(120.0f, field));
    ImGui::InputTextWithHint("##input_path", "A .cyxmodel, .safetensors, .onnx or .gguf file", input_path_,
                             sizeof(input_path_));
    // A typed path is read when the field is left or Enter is pressed, not at every keystroke.
    const bool typed = ImGui::IsItemDeactivatedAfterEdit();
    ImGui::SameLine();
    if (ui::SecondaryButton("Browse...", true, nullptr, ui::ButtonSize::Small)) {
        const std::string root = ProjectManager::Instance().GetProjectRoot();
        const std::string exports = root.empty() ? std::string() : (std::filesystem::path(root) / "exports").string();
        const std::string folder = std::filesystem::is_directory(exports) ? exports : root;
        const auto path = FileDialogs::OpenFile("Open a model file",
                                                {{"Model files", "cyxmodel,safetensors,onnx,gguf"},
                                                 {"CyxWiz package", "cyxmodel"},
                                                 {"Safetensors", "safetensors"},
                                                 {"ONNX", "onnx"},
                                                 {"GGUF", "gguf"},
                                                 {"All Files", "*"}},
                                                folder.empty() ? nullptr : folder.c_str());
        if (path) {
            std::snprintf(input_path_, sizeof(input_path_), "%s", path->c_str());
            StartJob(*path, false);
        }
    } else if (typed && input_path_[0] != '\0' && !job_) {
        StartJob(input_path_, false);
    }
    ImGui::Spacing();
}

void ImportDialog::RenderFile() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (job_) {
        ImGui::TextColored(t.text_dim, job_->extract ? ICON_FA_SPINNER " Opening the graph"
                                                     : ICON_FA_SPINNER " Reading the file");
        return;
    }
    if (probed_path_.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "Choose a model file to see what it holds and open its graph, or the .safetensors "
                                       "file of a published language model to import it.");
        ImGui::PopTextWrapPos();
        return;
    }
    const model_open::View v = model_open::BuildView(probe_);
    ImGui::PushTextWrapPos(0.0f);
    if (!v.readable) {
        ImGui::TextColored(t.error, ICON_FA_CIRCLE_XMARK " This file could not be read");
        ImGui::TextUnformatted(v.error.c_str());
        ImGui::PopTextWrapPos();
        return;
    }
    ImGui::TextColored(t.text, "%s", v.format_line.c_str());
    ImGui::PopTextWrapPos();
    ImGui::Spacing();
    std::vector<ui::KeyValue> rows;
    for (const auto& [key, value] : v.rows) rows.push_back({key, value});
    ui::FactsTable("##open_model_rows", rows);
    if (!v.layers.empty()) {
        ImGui::Spacing();
        ImGui::TextColored(t.text_dim, "Layers and shapes");
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(v.layers.c_str());
        ImGui::PopTextWrapPos();
    }
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "%s", v.note.c_str());
    if (!error_.empty()) ImGui::TextColored(t.error, ICON_FA_TRIANGLE_EXCLAMATION " %s", error_.c_str());
    ImGui::PopTextWrapPos();
}

void ImportDialog::RenderButtons() {
    const model_open::View v = model_open::BuildView(probe_);
    const bool ready = !job_ && !probed_path_.empty();
    const bool can_open = ready && v.can_open_graph;
    const char* reason = job_ ? "The file is being read"
                         : probed_path_.empty() ? "Choose a model file"
                                                : v.open_disabled_reason.c_str();
    // A trained RL policy plays first; its graph opens second
    const bool policy = ready && v.can_play_policy && play_policy_callback_;
    const char* play = ICON_FA_PLAY " Play policy";
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float right = ui::ButtonWidth("Cancel", ui::ButtonSize::Regular) + gap +
                        ui::ButtonWidth("Open its graph", ui::ButtonSize::Regular) +
                        (policy ? gap + ui::ButtonWidth(play, ui::ButtonSize::Regular) : 0.0f);
    ImGui::SetCursorPosX((std::max)(ImGui::GetCursorPosX(), ImGui::GetContentRegionMax().x - right));
    if (ui::SecondaryButton("Cancel", true, nullptr, ui::ButtonSize::Regular)) Close();
    ImGui::SameLine();
    if (policy) {
        if (ui::SecondaryButton("Open its graph", can_open, reason, ui::ButtonSize::Regular))
            StartJob(probed_path_, true);
        ImGui::SameLine();
        if (ui::PrimaryButton(play, true, nullptr, ui::ButtonSize::Regular)) {
            std::string why;
            if (play_policy_callback_(probed_path_, why)) Close();
            else error_ = why;
        }
        return;
    }
    if (ui::PrimaryButton("Open its graph", can_open, reason, ui::ButtonSize::Regular)) StartJob(probed_path_, true);
}

const PublishedModel* ImportDialog::Published() const {
    return !job_ && published_.found ? &published_ : nullptr;
}

std::filesystem::path ImportDialog::PackagePath() const {
    std::filesystem::path path(save_as_);
    if (path.is_absolute()) return path;
    const std::string root = ProjectManager::Instance().GetProjectRoot();
    return (root.empty() ? published_.weights.parent_path() : std::filesystem::path(root)) / path;
}

void ImportDialog::RenderPublished() {
    const ui::Tokens& t = ui::CurrentTokens();
    // The file it waits for may have arrived
    if (!published_.missing.empty() && ImGui::GetTime() >= next_look_) {
        next_look_ = ImGui::GetTime() + 1.0;
        std::error_code ec;
        if (std::filesystem::is_regular_file(published_.missing, ec)) {
            StartJob(probed_path_, false);
            return;
        }
    }
    // Only a layout tells that it is a language model
    ImGui::TextColored(t.text, "%s", published_.longest_context > 0 ? "Published language model (safetensors)"
                                                                    : "Published model (safetensors)");
    ImGui::Spacing();
    std::vector<ui::KeyValue> rows;
    for (const auto& [key, value] : published_.facts) rows.push_back({key, value});
    ui::FactsTable("##published_rows", rows);
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    if (!published_.problem.empty()) {
        ImGui::TextColored(t.error, ICON_FA_CIRCLE_XMARK " %s", published_.problem.c_str());
        ImGui::TextUnformatted(published_.remedy.c_str());
        ImGui::PopTextWrapPos();
        return;
    }
    ui::FieldLabel("Save as");
    ui::TextField("##save_as", &save_as_, -1.0f);
    ui::FieldLabel("Context (tokens)");
    ImGui::SetNextItemWidth(160.0f);
    if (ImGui::BeginCombo("##context", FormatCompiledCount(static_cast<long long>(context_)).c_str())) {
        for (const size_t choice : ContextChoices(published_.longest_context))
            if (ImGui::Selectable(FormatCompiledCount(static_cast<long long>(choice)).c_str(), choice == context_))
                context_ = choice;
        ImGui::EndCombo();
    }
    ImGui::Spacing();
    const std::string weights = FormatCompiledBytes(published_.WeightBytes());
    ImGui::TextColored(t.text_dim, "Memory when loaded: %s for the weights, up to %s for a full chat. The package is about %s on disk.",
                       weights.c_str(), FormatCompiledBytes(published_.cache_bytes_per_token * context_).c_str(),
                       FormatCompiledBytes(published_.PackageBytes()).c_str());
    for (const auto& line : MemoryLines(published_, context_)) {
        ImGui::TextColored(line.fits ? t.success : t.warning, "%s", line.fits ? ICON_FA_CHECK : ICON_FA_TRIANGLE_EXCLAMATION);
        ImGui::SameLine();
        ImGui::TextColored(t.text, "%s: %s", line.what.c_str(), line.text.c_str());
    }
    for (const auto& note : published_.notes) ImGui::TextColored(t.warning, "%s", note.c_str());
    std::error_code ec;
    if (std::filesystem::exists(PackagePath(), ec))
        ImGui::TextColored(t.warning, ICON_FA_TRIANGLE_EXCLAMATION " This package exists. Import replaces it.");
    if (!error_.empty()) ImGui::TextColored(t.error, ICON_FA_TRIANGLE_EXCLAMATION " %s", error_.c_str());
    ImGui::PopTextWrapPos();
}

void ImportDialog::RenderPublishedButtons() {
    const char* reason = !published_.problem.empty()                                      ? published_.problem.c_str()
                         : std::filesystem::path(save_as_).extension() != ".cyxmodel" ? "The name must end in .cyxmodel"
                                                                                       : nullptr;
    const float right = ui::ButtonWidth("Cancel", ui::ButtonSize::Regular) + ImGui::GetStyle().ItemSpacing.x +
                        ui::ButtonWidth("Import", ui::ButtonSize::Regular);
    ImGui::SetCursorPosX((std::max)(ImGui::GetCursorPosX(), ImGui::GetContentRegionMax().x - right));
    if (ui::SecondaryButton("Cancel", true, nullptr, ui::ButtonSize::Regular)) Close();
    ImGui::SameLine();
    if (ui::PrimaryButton("Import", reason == nullptr, reason, ui::ButtonSize::Regular)) StartImport();
}

void ImportDialog::StartImport() {
    auto import = std::make_shared<Import>();
    import->name = published_.weights.parent_path().filename().string();
    import->steps = ImportSteps(published_);
    import->package = PackagePath();
    error_.clear();
    import_ = import;
    std::weak_ptr<const void> owner = import;
    import->task_id = AsyncTaskManager::Instance().RunAsync(
        "Import a language model",
        [import, model = published_, context = context_](LambdaTask& task) {
            auto facts = ImportPublishedModel(model, {context, import->package}, [&task] { return task.IsCancelRequested(); },
                                              [&import](size_t step) { import->step.store(step); });
            std::lock_guard<std::mutex> lock(import->mutex);
            import->facts = std::move(facts);
        },
        nullptr,
        [import](bool success, const std::string& error) {
            {
                std::lock_guard<std::mutex> lock(import->mutex);
                if (!success || import->facts.empty()) import->error = error.empty() ? "The import was cancelled." : error;
            }
            import->done.store(true);
        },
        owner);
}

void ImportDialog::RenderImport() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (!import_->done.load()) {
        const size_t now = import_->step.load();
        ImGui::TextColored(t.text, "Importing %s", import_->name.c_str());
        ImGui::Spacing();
        ui::ProgressLine((static_cast<float>(now) + 0.5f) / static_cast<float>(import_->steps.size()), t.running);
        ImGui::Spacing();
        for (size_t i = 0; i < import_->steps.size(); ++i) {
            const bool past = i < now;
            ImGui::TextColored(past ? t.success : i == now ? t.running : t.text_faint, "%s",
                               past ? ICON_FA_CHECK : i == now ? ICON_FA_SPINNER : " ");
            ImGui::SameLine(28.0f);
            ImGui::TextColored(i > now ? t.text_faint : t.text, "%s", import_->steps[i].c_str());
        }
        if (import_->cancelled) {
            ImGui::Spacing();
            ImGui::TextColored(t.text_dim, "Cancelling after this step");
        }
        return;
    }
    std::lock_guard<std::mutex> lock(import_->mutex);
    ImGui::PushTextWrapPos(0.0f);
    if (!import_->error.empty()) {
        ImGui::TextColored(t.error, ICON_FA_CIRCLE_XMARK " Not imported, nothing was saved");
        ImGui::TextUnformatted(import_->error.c_str());
        ImGui::PopTextWrapPos();
        return;
    }
    ImGui::TextColored(t.success, ICON_FA_CHECK " Imported");
    ImGui::Spacing();
    std::vector<ui::KeyValue> rows;
    for (const auto& [key, value] : import_->facts) rows.push_back({key, value});
    ui::FactsTable("##imported_rows", rows);
    if (job_) ImGui::TextColored(t.text_dim, ICON_FA_SPINNER " Opening the graph");
    if (!error_.empty()) ImGui::TextColored(t.error, ICON_FA_TRIANGLE_EXCLAMATION " %s", error_.c_str());
    ImGui::PopTextWrapPos();
}

void ImportDialog::RenderImportButtons() {
    const bool done = import_->done.load();
    bool imported = false;
    if (done) {
        std::lock_guard<std::mutex> lock(import_->mutex);
        imported = import_->error.empty();
    }
    const auto size = ui::ButtonSize::Regular;
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const char* first = !done ? "Cancel" : imported ? "Close" : "Back";
    const float right = ui::ButtonWidth(first, size) +
                        (imported ? 2.0f * gap + ui::ButtonWidth("Open its graph", size) + ui::ButtonWidth("Chat with it", size) : 0.0f);
    ImGui::SetCursorPosX((std::max)(ImGui::GetCursorPosX(), ImGui::GetContentRegionMax().x - right));
    const std::string package = import_->package.string();
    if (ui::SecondaryButton(first, done || !import_->cancelled, "The import is being cancelled", size)) {
        if (!done) {
            import_->cancelled = true;
            AsyncTaskManager::Instance().Cancel(import_->task_id);
        } else {
            import_.reset();
            if (imported) Close();
        }
        return;
    }
    if (!imported) return;
    ImGui::SameLine();
    if (ui::SecondaryButton("Open its graph", !job_, "The graph is being opened", size)) StartJob(package, true);
    ImGui::SameLine();
    if (ui::PrimaryButton("Chat with it", chat_callback_ != nullptr, "The chat is not available", size)) {
        import_.reset();
        Close();
        chat_callback_(package);
    }
}

} // namespace cyxwiz
