// The Data Input dialog's Kaggle and Hugging Face sources (TOFIX268 slice
// 268.3, approved mockup), and the source switch: the address, the file list,
// the download, and where a file on this computer was downloaded from. Words
// and rules come from core/hub_source_presentation, the work runs in
// hub_source_session; this file draws and hands the files to the dialog.
#include "node_config_dialog.h"
#include "data_input_capabilities.h"
#include "hub_source_session.h"
#include "node_editor.h"
#include "ui_buttons.h"
#include "ui_platform.h"
#include "ui_tokens.h"
#include "ui_widgets.h"
#include "../core/credential_store.h"
#include "../core/data_input_parameters.h"
#include "../core/data_sources_presentation.h"
#include "../core/engine_config.h"
#include "../core/hub_origin.h"
#include "../core/hub_source_presentation.h"
#include "../core/path_text.h"
#include "../core/project_data_path.h"
#include "../core/project_manager.h"

#include <imgui.h>
#include <imgui_stdlib.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <utility>

namespace gui {

namespace fs = std::filesystem;
namespace hub = cyxwiz::hub;
namespace origin_keys = cyxwiz::data_input_origin;
namespace ui = cyxwiz::ui;
namespace view = cyxwiz::hub_source_view;
using cyxwiz::ProjectManager;
using cyxwiz::data_sources_view::Token;

struct DataInputDialog::HubState {
    // Null until one of the providers is chosen, or a file that came from one is
    // downloaded again; always there while such a source is the chosen one
    std::shared_ptr<HubSourceSession> session;
    HubSourceSession& Session(NodeEditor* editor, const MLNode* node) {
        if (!session) session = editor && node ? editor->HubSourceOf(node->id) : std::make_shared<HubSourceSession>();
        return *session;
    }
    bool focused = false;  // the dialog's window, last frame

    // The provider's saved token as the page may show it
    std::optional<hub::Provider> token_of;
    Token token;

    // What the source on this computer was downloaded as
    std::optional<std::string> origin_of;  // the path this is about
    std::map<std::string, std::string> origin;  // data_input_origin's settings; empty: from elsewhere
    // By its source.json, when there is one: when, and the folder that has it
    int64_t at = 0;
    fs::path note;
    bool there = false;

    std::string done_of;  // the path that a download gave this dialog
    view::DoneView done;
};

namespace {

constexpr float kLabelWidth = 150.0f;
constexpr float kLeastFieldWidth = 200.0f;
constexpr size_t kRowsShown = 10;

void Label(const char* label) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", label);
    ImGui::SameLine(kLabelWidth);
}

void Wrapped(const std::string& text, const ImVec4& colour) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

ImVec4 ToneColour(view::Tone tone) {
    const auto& t = ui::CurrentTokens();
    switch (tone) {
        case view::Tone::Dim: return t.text_dim;
        case view::Tone::Success: return t.success;
        case view::Tone::Warning: return t.warning;
        case view::Tone::Error: return t.error;
        case view::Tone::Normal: break;
    }
    return t.text;
}

void Act(const view::Notice& notice, const NodeEditor* editor) {
    switch (notice.action) {
        case view::Action::OpenProject:
            if (editor) editor->OpenProject();
            break;
        case view::Action::OpenPreferences:
            if (editor) editor->OpenPreferences(view::kPreferencesPage);
            break;
        case view::Action::OpenPage: ui::OpenUrl(notice.url); break;
        case view::Action::None: break;
    }
}

void DrawRefusal(const view::Notice& notice, const NodeEditor* editor) {
    if (!notice.Any()) return;
    ui::NoticeLine(notice.text, ToneColour(notice.tone));
    if (notice.action == view::Action::None) return;
    const char* label = notice.action_label.c_str();
    ImGui::PushID("refusal");  // the Token line can have the same link
    const bool pressed = notice.action == view::Action::OpenProject ? ui::SecondaryButton(label) : ui::LinkButton(label);
    ImGui::PopID();
    if (pressed) Act(notice, editor);
}

// One line in the room there is; the whole text on hover when it is cut
void Cell(const std::string& text, const ImVec4& colour) {
    const auto shown = ui::FitInMiddle(text, ImGui::GetContentRegionAvail().x);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(colour, "%s", shown.c_str());
    if (shown != text) ui::Tooltip(text.c_str());
}

void RenderAddress(HubSourceSession& session, const Token& token, const NodeEditor* editor) {
    const auto& t = ui::CurrentTokens();
    view::AskInput in;
    in.provider = session.Provider();
    in.project_open = ProjectManager::Instance().HasActiveProject();
    in.typed = session.Typed();
    in.token = token;
    in.listing = session.Now() == HubSourceSession::Phase::Listing;
    in.progress = session.Progress();
    in.failure = session.Failure();
    const auto v = view::BuildAsk(in);
    if (!v.can_ask) {
        DrawRefusal(v.refusal, editor);
        return;
    }

    Label(view::kAddressLabel);
    const float button = ui::ButtonWidth(view::kShowFiles, ui::ButtonSize::Regular) + ImGui::GetStyle().ItemSpacing.x;
    const float room = ImGui::GetContentRegionAvail().x;
    // A narrow dialog gives the address its own line and the button the next one
    const bool one_line = room - button >= kLeastFieldWidth;
    ImGui::SetNextItemWidth(one_line ? room - button : -FLT_MIN);
    ImGui::BeginDisabled(in.listing);
    ImGui::PushID(hub::ProviderId(in.provider));  // each provider's field has a text of its own
    bool show = ImGui::InputTextWithHint("##hub_address", v.placeholder.c_str(), &session.Typed(),
                                         ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::PopID();
    ImGui::EndDisabled();
    ui::Tooltip(view::kAddressTip);
    if (one_line) ImGui::SameLine();
    show = ui::PrimaryButton(view::kShowFiles, v.can_show, v.show_reason.c_str()) || show;

    Label(view::kReadAsLabel);
    Wrapped(v.read_as, ToneColour(v.read_as_tone));
    if (!v.read_as_hint.empty()) {
        ImGui::SameLine();
        Wrapped(v.read_as_hint, t.text_faint);
    }

    Label(view::kTokenLabel);
    Wrapped(v.token.text, ToneColour(v.token.tone));
    if (v.token.action != view::Action::None) {
        ui::NextInRow(v.token.action_label.c_str(), ui::ButtonSize::Small, true);
        if (ui::LinkButton(v.token.action_label.c_str())) Act(v.token, editor);
    }

    if (in.listing) {
        Wrapped(v.status, t.text_dim);
        ui::NextInRow(view::kStopListing, ui::ButtonSize::Small);
        if (ui::SecondaryButton(view::kStopListing, !session.Cancelling())) session.Cancel();
    }
    DrawRefusal(v.refusal, editor);
    ImGui::Spacing();
    Wrapped(view::kAskNote, t.text_faint);

    if (!show) return;
    in.typed = session.Typed();  // what this frame typed counts as well
    const auto now = view::BuildAsk(in);
    if (now.can_show && now.source) session.ShowFiles(*now.source);
}

void RenderFileTable(HubSourceSession& session) {
    const auto& t = ui::CurrentTokens();
    const auto& rows = session.Rows();
    const auto& files = session.List()->listing.files;  // one for each row
    const float line = ImGui::GetFrameHeight() + ImGui::GetStyle().CellPadding.y * 2.0f;
    const float height = line * static_cast<float>((std::min)(rows.size(), kRowsShown) + 1);
    if (!ImGui::BeginTable("##hub_files", 4, ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg | ImGuiTableFlags_NoSavedSettings,
                           ImVec2(0.0f, height)))
        return;
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("##tick", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight());
    ImGui::TableSetupColumn(view::kFileColumn, ImGuiTableColumnFlags_WidthStretch, 1.0f);
    ImGui::TableSetupColumn(view::kSizeColumn, ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("1,023.9 MB").x);
    ImGui::TableSetupColumn(view::kReadingColumn, ImGuiTableColumnFlags_WidthStretch, 1.0f);

    ImGui::TableNextRow(ImGuiTableRowFlags_Headers);
    ImGui::TableNextColumn();
    bool all = session.AllTicked();
    if (ImGui::Checkbox("##all", &all)) session.TickAll(all);
    ui::Tooltip(view::kTickAllTip);
    for (const char* title : {view::kFileColumn, view::kSizeColumn, view::kReadingColumn}) {
        ImGui::TableNextColumn();
        Cell(title, t.text_dim);
    }

    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(rows.size()), line);
    while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            const auto place = static_cast<size_t>(i);
            const auto& row = rows[place];
            const bool readable = row.as != view::Reading::None;
            ImGui::PushID(i);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            bool ticked = session.IsTicked(place);
            ImGui::BeginDisabled(!readable);
            if (ImGui::Checkbox("##one", &ticked)) session.Tick(place, ticked);
            ImGui::EndDisabled();
            ImGui::TableNextColumn();
            Cell(files[place].path, readable ? t.text : t.text_dim);
            ImGui::TableNextColumn();
            Cell(view::SizeText(files[place]), t.text_dim);
            ImGui::TableNextColumn();
            Cell(row.words, readable ? t.text_dim : t.warning);
            ImGui::PopID();
        }
    }
    ImGui::EndTable();
}

void RenderFiles(HubSourceSession& session, const NodeEditor* editor) {
    const auto& t = ui::CurrentTokens();
    const auto v = view::BuildFiles(session.FilesInput());
    const std::string id = session.List()->source.id;

    ui::FlowRow heading;
    heading.Next(ImGui::CalcTextSize(id.c_str()).x);
    Cell(id, t.text);
    heading.Next(ImGui::CalcTextSize(v.facts.c_str()).x);
    ImGui::AlignTextToFramePadding();
    Wrapped(v.facts, t.text_dim);
    ui::NextInRow(v.rules_label.c_str(), ui::ButtonSize::Small, true);
    if (ui::LinkButton(v.rules_label.c_str())) ui::OpenUrl(v.rules_url);
    ui::SameLineRight(ui::ButtonWidth(view::kChangeAddress, ui::ButtonSize::Small));
    const bool change_address = ui::SecondaryButton(view::kChangeAddress);

    for (const auto& note : v.notes) Wrapped(note, t.text_dim);
    RenderFileTable(session);

    Wrapped(v.chosen, t.text);
    Wrapped(v.target, t.text_dim);
    if (v.question.empty() && !v.over_limit.empty()) Wrapped(v.over_limit, t.caution);
    DrawRefusal(v.refusal, editor);

    // Drawn last and done last: each of them changes what is shown above
    if (!v.question.empty()) {
        ui::NoticeLine(v.question, t.caution);
        const bool yes = ui::PrimaryButton(view::kDownload);
        ImGui::SameLine();
        if (ui::SecondaryButton(view::kNotNow, true, nullptr, ui::ButtonSize::Regular)) session.NotNow();
        if (yes) session.Download(true);
    } else if (ui::PrimaryButton(view::kDownload, v.can_download, v.download_reason.c_str())) {
        session.Download(false);
    }
    if (change_address) session.ChangeAddress();
}

void RenderDownload(HubSourceSession& session) {
    const auto& t = ui::CurrentTokens();
    view::DownloadInput in;
    in.source = session.List()->source;
    in.progress = session.Progress();
    in.bytes_per_second = session.BytesPerSecond();
    in.cancelling = session.Cancelling();
    const auto v = view::BuildDownload(in);
    Wrapped(v.title, t.text);
    ui::ProgressLine(v.fraction, t.accent);
    Wrapped(v.line, t.text_dim);
    if (!v.wait.empty()) Wrapped(v.wait, t.caution);
    if (ui::SecondaryButton(view::kCancelDownload, v.can_cancel, nullptr, ui::ButtonSize::Regular)) session.Cancel();
    ImGui::Spacing();
    Wrapped(view::kDownloadNote, t.text_faint);
}

// The file or folder that a node's or this dialog's path names
fs::path PlaceOf(const std::string& path) {
    return cyxwiz::PathFromText(cyxwiz::ResolveProjectDataPath(path, ProjectManager::Instance().GetProjectRoot()));
}

bool IsSame(const fs::path& a, const fs::path& b) {
    std::error_code error;
    return a == b || (fs::equivalent(a, b, error) && !error);
}

// The place as every path to it is written, to compare many of them
fs::path Resolved(const fs::path& place) {
    std::error_code error;
    auto resolved = fs::weakly_canonical(place, error);
    return error ? place : resolved;
}

// What the node reads as it is saved, to see later whether that is another source
std::string SavedSourceOf(const MLNode* node) {
    std::string source;
    if (!node) return source;
    for (const char* key : {"file_path", "folder_path", "cloud_file_id"}) {
        const auto found = node->parameters.find(key);
        if (found != node->parameters.end()) source += found->second;
        source += '\n';
    }
    return source;
}

// What the Data Inputs of the graph read, but for the node of this dialog: its
// saved source may be about to change
std::set<fs::path> ReadByOthers(const NodeEditor& editor, const MLNode* own) {
    std::set<fs::path> places;
    for (const auto& node : editor.GetNodes()) {
        if (node.type != NodeType::DataInput || (own && node.id == own->id)) continue;
        for (const char* key : {"file_path", "folder_path"}) {
            const auto path = node.parameters.find(key);
            if (path != node.parameters.end() && !path->second.empty()) places.insert(Resolved(PlaceOf(path->second)));
        }
    }
    return places;
}

data_input::FolderKind KindOf(view::Reading holds) {
    switch (holds) {
        case view::Reading::Image: return data_input::FolderKind::Images;
        case view::Reading::Audio: return data_input::FolderKind::Audio;
        case view::Reading::Text: return data_input::FolderKind::Text;
        case view::Reading::None:
        case view::Reading::Table:
        case view::Reading::Zip:
        case view::Reading::About:
        case view::Reading::Unknown: break;
    }
    return data_input::FolderKind::Unknown;
}

// A Data Input of its own for a downloaded file or folder, not loaded yet. The
// dialog that is open keeps the selection. `from` is the dataset.
void AddInput(NodeEditor& editor, const view::HandedInput& input, hub::Downloaded from) {
    const auto path = cyxwiz::MakeProjectRelativePath(cyxwiz::PathText(input.place), ProjectManager::Instance().GetProjectRoot());
    from.file = input.file;
    auto settings = view::OriginSettings(from);
    if (input.folder) {
        settings.emplace_back("file_path", "");
        settings.emplace_back("folder_path", path);
        // As DataInputDialog::SetSource reads it
        if (const auto use = data_input::UseOfFolder(KindOf(input.holds), input.flat)) {
            settings.emplace_back("file_category", data_input::FileCategoryParam(use->category));
            settings.emplace_back(use->layout_key, std::to_string(use->layout));
        }
    }
    editor.AddDataInputFromAsset(path, settings, false);
}

}  // namespace

const char* DataInputDialog::HubApplyBlocked() { return view::kApplyBlocked; }

const char* DataInputDialog::ApplyTip() const {
    if (CloudSourceChosen() || !hub_ || !hub_->session || hub_->session->Busy()) return nullptr;
    return hub_->session->HasParts() || hub_->session->Offered() ? view::kApplyTip : nullptr;
}

std::string DataInputDialog::HubProviderName() const {
    return HubSourceChosen() && hub_ && hub_->session ? hub::ProviderName(hub_->session->Provider()) : "";
}

bool DataInputDialog::HubDownloading() const {
    return HubSourceChosen() && hub_ && hub_->session && hub_->session->Now() == HubSourceSession::Phase::Downloading;
}

void DataInputDialog::PollHubSource() {
    const bool first = !hub_;
    if (first) {
        hub_ = std::make_shared<HubState>();
        if (node_editor_ && node_) hub_->session = node_editor_->FindHubSource(node_->id);
    }
    if (hub_->session) hub_->session->Poll();
    if (first) {
        // Where it stands, or for a new Data Input the provider used last. The
        // node can have got another source while no dialog was open, such as
        // from an Undo: that one stays, and finished files are only offered.
        const bool no_source = !CloudSourceChosen() && file_path_[0] == '\0' && folder_path_[0] == '\0';
        const auto saved = SavedSourceOf(node_);
        if (hub_->session) {
            const bool stands = hub_->session->Chosen() && hub_->session->ChosenOver() == saved;
            if (stands && (no_source || hub_->session->NeedsTheUser())) source_kind_ = SourceKind::Hub;
        } else if (no_source && ProjectManager::Instance().HasActiveProject()) {
            const auto last = cyxwiz::core::EngineConfig::Instance().LastDownloadProvider();
            for (const auto& provider : cyxwiz::data_sources_view::Providers()) {
                if (last != provider.id) continue;
                hub_->Session(node_editor_, node_).LookAt(provider.source);
                source_kind_ = SourceKind::Hub;
            }
        }
        if (hub_->session) hub_->session->Choose(HubSourceChosen(), saved);
    }

    // Preferences, a file manager or a browser may have changed what is shown
    const bool focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
    const bool back = focused && !hub_->focused;
    hub_->focused = focused;
    if (back) hub_->token_of.reset();
    RefreshHubOrigin(back);

    // By themselves only while this source is the chosen one: another one, with
    // the choices made on it, stays until RenderHubOffer's button is pressed
    const auto& session = hub_->session;
    if (session && session->Now() == HubSourceSession::Phase::Done && !session->Offered() && !IsBusy()) TakeHubFiles();
}

void DataInputDialog::RenderSourceChoice() {
    int kind = CloudSourceChosen() ? 1 : 0;
    if (HubSourceChosen()) kind = hub_->Session(node_editor_, node_).Provider() == hub::Provider::Kaggle ? 2 : 3;
    const bool chosen =
        ui::SegmentedControl("##source_kind", view::kSourceNames, static_cast<int>(std::size(view::kSourceNames)), &kind);
    ui::Tooltip(view::kSourceTip);
    if (!chosen) return;
    const bool was_cloud = CloudSourceChosen();
    if (kind >= 2) {
        auto& session = hub_->Session(node_editor_, node_);
        session.LookAt(kind == 2 ? hub::Provider::Kaggle : hub::Provider::HuggingFace);
        session.Choose(true, SavedSourceOf(node_));
        source_kind_ = SourceKind::Hub;
    } else {
        source_kind_ = kind == 1 ? SourceKind::CyxCloud : SourceKind::ThisComputer;
        HubSourceSession::StartNextOn("");
        if (hub_->session) hub_->session->Choose(false, SavedSourceOf(node_));
    }
    if (CloudSourceChosen() != was_cloud) has_changes_ = true;
}

void DataInputDialog::RenderHubOffer() {
    const auto& session = hub_->session;
    if (!session || !session->Offered()) return;
    Wrapped(view::BuildOffer(session->List()->source, session->Result().files.size()), ui::CurrentTokens().text);
    const bool can_take = !IsBusy();
    const bool use = ui::SecondaryButton(view::kUseDownloaded, can_take, view::kUseDownloadedBlocked);
    if (can_take) ui::Tooltip(view::kUseDownloadedTip);
    if (use) TakeHubFiles();
}

void DataInputDialog::RenderHubSource() {
    auto& session = hub_->Session(node_editor_, node_);
    if (hub_->token_of != session.Provider()) {
        // The system's store of passwords, on this thread: one short read when
        // the provider changes and when the dialog gets the focus, not each frame
        hub_->token_of = session.Provider();
        hub_->token = {};
        for (const auto& provider : cyxwiz::data_sources_view::Providers()) {
            if (provider.source != session.Provider()) continue;
            const auto read = cyxwiz::core::SystemCredentialStore().Read(provider.credential);
            hub_->token = cyxwiz::data_sources_view::DescribeToken(read.secret.View());
            if (read.state == cyxwiz::core::CredentialRead::State::Failed) hub_->token.state = Token::State::Unreadable;
        }
    }
    switch (session.Now()) {
        case HubSourceSession::Phase::Ask:
        case HubSourceSession::Phase::Listing: RenderAddress(session, hub_->token, node_editor_); break;
        case HubSourceSession::Phase::Files: RenderFiles(session, node_editor_); break;
        case HubSourceSession::Phase::Downloading: RenderDownload(session); break;
        case HubSourceSession::Phase::Done:
            if (!session.Offered()) Wrapped(view::kDoneNote, ui::CurrentTokens().text_dim);
            break;
    }
}

// The finished files: the first one, or the folder, is this dialog's source,
// each other one gets a Data Input
void DataInputDialog::TakeHubFiles() {
    auto& session = *hub_->session;
    const auto& result = session.Result();
    if (CloudSourceChosen()) has_changes_ = true;
    source_kind_ = SourceKind::ThisComputer;

    // Download again: the same source, when it is in the folder just filled
    bool same = false;
    std::error_code error;
    const auto source = PlaceOf(CurrentSourcePath());
    if (session.Again() && fs::exists(source, error))
        for (auto folder = source; !same && folder.has_relative_path(); folder = folder.parent_path())
            same = IsSame(folder, result.folder);

    static const view::HandedFiles kNothing{};
    const auto& handed = same ? kNothing : session.Handed();
    const auto& inputs = handed.inputs;
    hub_->done = view::BuildDone(result, handed);
    if (same && std::any_of(result.files.begin(), result.files.end(), [](const auto& file) { return !file.was_here; }))
        ReadSourceAgain();
    if (!inputs.empty()) SetSource(cyxwiz::PathText(inputs.front().place));
    if (inputs.size() > 1 && node_editor_) {
        const auto& list = *session.List();
        hub::Downloaded from;
        from.provider = hub::ProviderId(list.source.From());
        from.id = list.source.id;
        from.version = list.Version();
        auto read = ReadByOthers(*node_editor_, node_);
        for (size_t i = 1; i < inputs.size() && i <= view::kMostNewInputs; ++i)
            if (read.insert(Resolved(inputs[i].place)).second) AddInput(*node_editor_, inputs[i], from);
    }
    hub_->done_of = CurrentSourcePath();
    spdlog::info("Data Input: {} downloaded files taken from {}", result.files.size(), cyxwiz::PathText(result.folder));
    session.Taken();
    hub_->origin_of.reset();  // source.json is new
    RefreshHubOrigin(true);
}

void DataInputDialog::ReadSourceAgain() {
    has_changes_ = true;
    preview_loaded_ = false;
    if (file_path_[0] == '\0') {
        RescanFolder();
        return;
    }
    std::error_code error;
    const auto size = fs::file_size(PlaceOf(file_path_), error);
    file_size_ = error ? 0 : static_cast<size_t>(size);
    zip_files_of_.clear();
    paired_head_for_ = kFactsNotWorkedOut;

    // The columns as they are chosen now, applied or not, by name: the new
    // content may have others. RefreshColumnList keeps the label's.
    const auto columns = available_columns_;
    const auto selected = selected_columns_;
    const int label = label_column_idx_;
    RefreshColumnList();
    if (available_columns_.empty()) {
        // They are known only from a preview: as they were, until the next one
        available_columns_ = columns;
        selected_columns_ = selected;
        label_column_idx_ = label;
    } else if (columns.empty()) {
        // The file was not here, such as in a graph from another computer, so
        // nothing was chosen in the dialog: the node's own choices, by name
        RestoreColumnChoices();
    } else {
        std::set<std::string> left_out;
        for (size_t i = 0; i < columns.size() && i < selected.size(); ++i)
            if (!selected[i]) left_out.insert(columns[i]);
        for (size_t i = 0; i < available_columns_.size() && i < selected_columns_.size(); ++i)
            selected_columns_[i] = !left_out.contains(available_columns_[i]);
    }
    if (IsHdf5Source()) {
        const auto selection = hdf5_inspector_.Selection();
        hdf5_inspector_.Reset();
        hdf5_source_path_.clear();
        SyncHdf5InspectorSource();
        hdf5_inspector_.SetSelection(selection);
    }
}

void DataInputDialog::RefreshHubOrigin(bool look_again) {
    const auto path = CurrentSourcePath();
    const bool other = hub_->origin_of != path;
    if (!other && !look_again) return;
    const auto place = PlaceOf(path);
    std::error_code error;
    hub_->there = !path.empty() && fs::exists(place, error);
    if (!other) return;

    hub_->origin_of = path;
    hub_->origin.clear();
    hub_->at = 0;
    hub_->note.clear();
    if (path.empty()) return;
    // A file that only lies in a download's folder may be the user's own, and
    // Download again could not bring it back
    if (const auto downloaded = hub::OriginOf(place); downloaded && downloaded->listed) {
        for (auto& [key, value] : view::OriginSettings(*downloaded)) hub_->origin[key] = std::move(value);
        hub_->at = downloaded->at;
        hub_->note = downloaded->folder;
        return;
    }
    // Not in this project, or without its source.json: what the graph says of
    // the node's own source
    if (!node_) return;
    const auto setting = [this](const char* key) {
        const auto found = node_->parameters.find(key);
        return found == node_->parameters.end() ? std::string() : found->second;
    };
    const auto file = setting("file_path"), folder = setting("folder_path");
    if ((file.empty() || !IsSame(PlaceOf(file), place)) && (folder.empty() || !IsSame(PlaceOf(folder), place))) return;
    for (const char* key : origin_keys::kKeys)
        if (node_->parameters.contains(key)) hub_->origin[key] = setting(key);
}

void DataInputDialog::RenderHubOrigin() {
    const auto& t = ui::CurrentTokens();
    const auto& origin = hub_->origin;
    const auto setting = [&origin](const char* key) {
        const auto found = origin.find(key);
        return found == origin.end() ? std::string() : found->second;
    };
    view::OriginInput in;
    in.provider = setting(origin_keys::kProviderKey);
    in.id = setting(origin_keys::kIdKey);
    in.version = setting(origin_keys::kVersionKey);
    in.downloaded_at = hub_->at;
    in.there = hub_->there;
    in.busy = (hub_->session && hub_->session->Busy()) || IsBusy();
    const auto v = view::BuildOrigin(in);
    if (!v.from.empty()) {
        Label(view::kFromLabel);
        Wrapped(v.from, t.success);
        ui::NextInRow(view::kDownloadAgain, ui::ButtonSize::Small);
        const bool again = ui::SecondaryButton(view::kDownloadAgain, v.can_download_again, v.again_tip.c_str());
        if (v.can_download_again) ui::Tooltip(v.again_tip.c_str());
        if (!v.missing.empty()) Wrapped(v.missing, t.warning);
        const auto source = again ? hub::SavedSource(in.provider, in.id, in.version) : std::nullopt;
        if (source) {
            auto& session = hub_->Session(node_editor_, node_);
            session.DownloadAgain(*source, setting(origin_keys::kFileKey), hub_->note);
            session.Choose(true, SavedSourceOf(node_));
            source_kind_ = SourceKind::Hub;
        }
    }
    if (hub_->done_of != CurrentSourcePath()) return;
    for (const auto& line : hub_->done.lines) Wrapped(line, t.text_dim);
    for (const auto& warning : hub_->done.warnings) ui::NoticeLine(warning, t.warning);
}

void DataInputDialog::WriteHubOrigin() {
    if (!hub_ || !node_) return;  // Train's unseen dialog keeps what the node says
    RefreshHubOrigin(false);
    for (const char* key : origin_keys::kKeys) node_->parameters.erase(key);
    for (const auto& [key, value] : hub_->origin) node_->parameters[key] = value;
    // The source is decided: the list and what a stopped download left go. A
    // download that runs goes on, and its files are offered.
    if (hub_->session) hub_->session->ChangeAddress();
}

}  // namespace gui
