// DataInputDialog Source tab: 1. the file or folder, 2. how its rows are used
// (TOFIX129 B-10), and the preprocessing nodes (B-8, B-9).

#include "node_config_dialog.h"
#include "../core/file_dialogs.h"
#include "node_editor.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"
#include "../core/audio_clip_policy.h"
#include "../core/audio_features.h"
#include "../core/audio_formats.h"
#include "../core/audio_manifest.h"
#include "../core/audio_input_presentation.h"
#include "../core/data_input_formats.h"
#include "../core/data_input_presentation.h"
#include "../core/arrow_dataset.h"
#include "../core/data_registry.h"
#include "../core/graph_topology_utils.h"
#include "../core/image_index.h"
#include "../core/label_column_resolver.h"
#include "../core/normalize_statistics.h"
#include "../core/path_text.h"
#include "../core/time_to_event_target.h"

#include <arrow/api.h>
#include <imgui_stdlib.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>

#include <spdlog/spdlog.h>

namespace fs = std::filesystem;

namespace gui {

namespace {

constexpr float kLabelWidth = 150.0f;

// A muted label in the left column, the control after it.
void FieldLabel(const char* label) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(cyxwiz::ui::CurrentTokens().text_dim, "%s", label);
    ImGui::SameLine(kLabelWidth);
}

void SectionTitle(const char* title) {
    ImGui::Spacing();
    ImGui::TextUnformatted(title);
    ImGui::Spacing();
}

// One column picked by name from the file's columns (free text until they
// are known). Returns true when it changed.
bool ColumnPicker(const char* id, char* value, size_t size, const std::vector<std::string>& columns,
                  const char* none_label) {
    ImGui::SetNextItemWidth(260.0f);
    if (columns.empty()) return ImGui::InputText(id, value, size);
    bool changed = false;
    if (ImGui::BeginCombo(id, value[0] ? value : none_label)) {
        if (none_label && ImGui::Selectable(none_label, value[0] == '\0')) {
            value[0] = '\0';
            changed = true;
        }
        for (const auto& column : columns) {
            if (ImGui::Selectable(column.c_str(), column == value)) {
                std::strncpy(value, column.c_str(), size - 1);
                value[size - 1] = '\0';
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    return changed;
}

std::string JoinFirst(const std::vector<std::string>& names, size_t limit) {
    std::string out;
    for (size_t i = 0; i < names.size() && i < limit; ++i)
        out += (i ? ", " : "") + (names[i].empty() ? std::string("(unnamed)") : names[i]);
    if (names.size() > limit) out += ", and " + std::to_string(names.size() - limit) + " more";
    return out;
}

}  // namespace

void DataInputDialog::SetSource(const std::string& path) {
    std::strncpy(source_buf_, path.c_str(), sizeof(source_buf_) - 1);
    source_buf_[sizeof(source_buf_) - 1] = '\0';
    std::error_code ec;
    if (!path.empty() && fs::is_directory(cyxwiz::PathFromText(path), ec)) {
        // A folder: its files say what it is (images, audio, text).
        std::strncpy(folder_path_, path.c_str(), sizeof(folder_path_) - 1);
        folder_path_[sizeof(folder_path_) - 1] = '\0';
        file_path_[0] = '\0';
        file_size_ = 0;
        RescanFolder();
        sequence_tagging_ = false;
        paired_speech_ = false;
        switch (folder_scan_.kind) {
            case data_input::FolderKind::Images:
                file_category_ = FileCategory::Image;
                if (folder_scan_.class_names.empty()) image_layout_ = ImageLayout::FlatWithCSV;
                break;
            case data_input::FolderKind::Audio:
                file_category_ = FileCategory::Audio;
                // A flat folder: noises or rooms have no labels to ask for.
                if (folder_scan_.class_names.empty())
                    audio_layout_ = node_editor_ && node_ &&
                                            cyxwiz::RecordingsInputIds(node_editor_->GetNodes(), node_editor_->GetLinks())
                                                .count(node_->id)
                                        ? AudioLayout::NoLabels
                                        : AudioLayout::FlatWithCSV;
                break;
            case data_input::FolderKind::Text:
                file_category_ = FileCategory::Text;
                text_layout_ = TextLayout::CorpusSubdirs;
                break;
            case data_input::FolderKind::Unknown: break;
        }
    } else {
        // A file is a table (or a text document set): its rows get a use.
        std::strncpy(file_path_, path.c_str(), sizeof(file_path_) - 1);
        file_path_[sizeof(file_path_) - 1] = '\0';
        folder_path_[0] = '\0';
        folder_scan_ = {};
        folder_scan_path_.clear();
        DetectFileType();
        if (file_category_ == FileCategory::Image || file_category_ == FileCategory::Audio)
            file_category_ = FileCategory::Tabular;
        // Another table file keeps paired speech, read by the audio loader.
        if (paired_speech_ && file_category_ == FileCategory::Tabular) file_category_ = FileCategory::Audio;
        if (file_category_ == FileCategory::Text) text_layout_ = TextLayout::SingleFile;
        if (data_input::FileTypeParam(detected_type_) == std::string("zip_text")) format_options_open_ = true;
        if (IsTextFileSource()) {
            archive_member_[0] = '\0';  // a member chosen for another file does not carry over
            UseAsTextFile();
        }
        RefreshColumnList();
    }
    SyncHdf5InspectorSource();
    has_changes_ = true;
    preview_loaded_ = false;
}

void DataInputDialog::RescanFolder() {
    folder_scan_path_ = folder_path_;
    folder_scan_ = data_input::ScanFolder(folder_path_);
}

void DataInputDialog::RenderFileSource() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    if (source_buf_[0] == '\0' && (file_path_[0] || folder_path_[0])) {
        const bool folder = data_input::UsesFolderPath(file_category_, text_layout_) && folder_path_[0];
        std::snprintf(source_buf_, sizeof(source_buf_), "%s", folder ? folder_path_ : file_path_);
        if (folder && folder_scan_path_ != folder_path_) RescanFolder();
    }

    // === 1. Source =========================================================
    SectionTitle("1. Source");
    RenderSourceChoice();
    if (CloudSourceChosen()) {
        RenderCloudSource();
        return;
    }
    FieldLabel("File or folder");
    const float browse_w = cyxwiz::ui::ButtonWidth("Browse file...", cyxwiz::ui::ButtonSize::Small) +
                           cyxwiz::ui::ButtonWidth("Browse folder...", cyxwiz::ui::ButtonSize::Small) +
                           ImGui::GetStyle().ItemSpacing.x * 2.0f;
    // A narrow dialog gives the path its own line and the buttons the next one.
    const float field_x = ImGui::GetCursorPosX();
    const float field_w = ImGui::GetContentRegionAvail().x;
    const bool one_line = field_w - browse_w >= 200.0f;
    ImGui::SetNextItemWidth(one_line ? field_w - browse_w : field_w);
    if (ImGui::InputText("##source", source_buf_, sizeof(source_buf_), ImGuiInputTextFlags_EnterReturnsTrue) ||
        ImGui::IsItemDeactivatedAfterEdit())
        SetSource(source_buf_);
    if (one_line) ImGui::SameLine();
    else ImGui::SetCursorPosX(field_x);
    if (cyxwiz::ui::SecondaryButton("Browse file...", true, nullptr, cyxwiz::ui::ButtonSize::Small)) BrowseFile();
    ImGui::SameLine();
    if (cyxwiz::ui::SecondaryButton("Browse folder...", true, nullptr, cyxwiz::ui::ButtonSize::Small))
        BrowseFolder();

    const bool is_folder = folder_path_[0] != '\0' && file_path_[0] == '\0';
    const bool is_file = file_path_[0] != '\0';
    FieldLabel("Detected");
    if (is_file && IsTextFileSource()) {
        // One text, not a table: where it is, and its size on disk.
        ImGui::TextUnformatted("Text file");
        RefreshZipFiles();
        std::string facts = zip_files_.empty() ? std::string() : "in a ZIP";
        if (file_size_ > 0) facts += (facts.empty() ? "" : " \xC2\xB7 ") + FormatBytes(file_size_);
        if (zip_files_.size() == 1) facts += " \xC2\xB7 " + zip_files_.front();
        if (!facts.empty()) {
            ImGui::SameLine();
            ImGui::TextColored(t.text_dim, "%s", facts.c_str());
        }
        ImGui::SameLine();
        if (cyxwiz::ui::LinkButton(format_options_open_ ? "Hide format options" : "Format options"))
            format_options_open_ = !format_options_open_;
    } else if (is_file && paired_speech_) {
        // Its delimiter, header and quotes are set under Paired speech.
        ImGui::Text("%s table", GetFileTypeName());
        const auto& head = PairedHead();
        std::string facts = file_size_ > 0 ? FormatBytes(file_size_) : std::string();
        if (!head.columns.empty())
            facts += (facts.empty() ? "" : " \xC2\xB7 ") + std::to_string(head.columns.size()) + " columns: " +
                     JoinFirst(head.columns, 6);
        if (!facts.empty()) {
            ImGui::SameLine();
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(t.text_dim, "%s", facts.c_str());
            ImGui::PopTextWrapPos();
        }
    } else if (is_file) {
        ImGui::Text("%s table", GetFileTypeName());
        std::string facts = file_size_ > 0 ? FormatBytes(file_size_) : std::string();
        if (!available_columns_.empty())
            facts += (facts.empty() ? "" : " \xC2\xB7 ") + std::to_string(available_columns_.size()) + " columns: " +
                     JoinFirst(available_columns_, 6);
        if (!facts.empty()) {
            ImGui::SameLine();
            ImGui::TextColored(t.text_dim, "%s", facts.c_str());
        }
        ImGui::SameLine();
        if (cyxwiz::ui::LinkButton(format_options_open_ ? "Hide format options" : "Format options"))
            format_options_open_ = !format_options_open_;
    } else if (is_folder) {
        const auto& scan = folder_scan_;
        const char* kind = scan.kind == data_input::FolderKind::Images ? "Image folder"
                           : scan.kind == data_input::FolderKind::Audio ? "Audio folder"
                           : scan.kind == data_input::FolderKind::Text  ? "Text folder"
                                                                         : "No images, audio or text files found";
        ImGui::TextUnformatted(kind);
        if (scan.kind != data_input::FolderKind::Unknown) {
            const char* noun = scan.kind == data_input::FolderKind::Images ? "images"
                               : scan.kind == data_input::FolderKind::Audio ? "audio files"
                                                                             : "text files";
            std::string facts = scan.class_names.empty()
                ? "flat folder, " + cyxwiz::data_input_view::FormatCount(scan.files) + " " + noun
                : std::to_string(scan.class_names.size()) + " class folders (" + JoinFirst(scan.class_names, 4) +
                      "), " + cyxwiz::data_input_view::FormatCount(scan.files) + " " + noun;
            if (scan.truncated) facts += " (counted up to " + cyxwiz::data_input_view::FormatCount(scan.files) + ")";
            ImGui::SameLine();
            ImGui::TextColored(t.text_dim, "%s", facts.c_str());
        }
        ImGui::SameLine();
        if (cyxwiz::ui::LinkButton("Scan again")) RescanFolder();
    } else {
        ImGui::TextColored(t.text_faint, "Choose a file (a table) or a folder (images, audio or text).");
    }
    if (is_file && format_options_open_ && !paired_speech_) RenderFormatOptions();
    if (is_file && IsHdf5Source()) {
        SyncHdf5InspectorSource();
        hdf5_inspector_.RenderSettings();
        return;
    }

    // === 2. Use the rows as ================================================
    ImGui::Spacing();
    ImGui::Separator();
    if (is_file && IsTextFileSource()) {
        RenderTextCut();
    } else if (is_file) {
        SectionTitle("2. Use the rows as");
        static const char* kUses[] = {"Table", "Text", "Token tagging", "Time series", "Paired speech"};
        int use = paired_speech_ ? 4
                  : sequence_tagging_ ? 2
                  : file_category_ == FileCategory::Text ? 1
                  : file_category_ == FileCategory::TimeSeries ? 3
                                                               : 0;
        if (cyxwiz::ui::SegmentedControl("##use_rows_as", kUses, 5, &use)) {
            sequence_tagging_ = use == 2;
            paired_speech_ = use == 4;
            // Paired speech is read by the audio loader: recordings with their text.
            file_category_ = use == 1   ? FileCategory::Text
                             : use == 3 ? FileCategory::TimeSeries
                             : use == 4 ? FileCategory::Audio
                                        : FileCategory::Tabular;
            if (use == 1) text_layout_ = TextLayout::SingleFile;
            if (!paired_speech_) RefreshColumnList();
            SyncHdf5InspectorSource();
            has_changes_ = true;
        }
        cyxwiz::ui::Tooltip(paired_speech_ ? cyxwiz::audio_input_view::PairedHover(
                                                 cyxwiz::audio_input_view::PairedField::Use)
                                           : nullptr);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_faint, "A table file can be used these five ways; a folder of images, audio or "
                                         "text gives its one use.");
        ImGui::PopTextWrapPos();
        ImGui::Spacing();
        if (paired_speech_) RenderPairedSpeech();
        else if (sequence_tagging_) RenderSequenceColumns();
        else if (file_category_ == FileCategory::Text) RenderTextColumns();
        else RenderLabelColumn();
        if (file_category_ == FileCategory::TimeSeries) RenderTimeColumn();
    } else if (is_folder && folder_scan_.kind != data_input::FolderKind::Unknown) {
        SectionTitle(folder_scan_.kind == data_input::FolderKind::Images  ? "2. Use as Images"
                     : folder_scan_.kind == data_input::FolderKind::Audio ? "2. Use as Audio"
                                                                          : "2. Use as Text");
        if (folder_scan_.kind == data_input::FolderKind::Images) {
            RenderImageLabels();
            RenderImageClassNames();
        }
        else if (folder_scan_.kind == data_input::FolderKind::Audio) RenderAudioLoading();
        else ImGui::TextColored(t.text_dim, "Each class folder's name is the label; each file is one sample.");
    }
    if (is_file || (is_folder && folder_scan_.kind != data_input::FolderKind::Unknown)) {
        ImGui::Spacing();
        // Paired speech shows its Mel targets in its own section.
        if (file_category_ == FileCategory::Text || file_category_ == FileCategory::Image ||
            (file_category_ == FileCategory::Audio && !paired_speech_))
            RenderPreprocessingNodes();
        RenderDatasetRoleNote();
    }
}

void DataInputDialog::RenderFormatOptions() {
    FieldLabel("Format");
    ImGui::SetNextItemWidth(200.0f);
    if (ImGui::BeginCombo("##format", GetFileTypeName())) {
        for (const auto& option : cyxwiz::data_input::kSourceFormats) {
            if (!option.executable) continue;
            const bool selected = detected_type_ == option.id;
            if (ImGui::Selectable(option.label, selected)) {
                detected_type_ = option.id;
                if (IsTextFileSource()) UseAsTextFile();
                RefreshColumnList();
                has_changes_ = true;
            }
            if (selected) ImGui::SetItemDefaultFocus();
        }
        // Formats added by plugins (IDataProvider).
        for (const auto& external : cyxwiz::data_input::ExternalFormats()) {
            const int id = cyxwiz::data_input::ExternalFormatId(external.name);
            const bool selected = detected_type_ == id;
            const std::string label = external.label + " (plugin)##" + external.name;
            if (ImGui::Selectable(label.c_str(), selected)) {
                detected_type_ = id;
                RefreshColumnList();
                has_changes_ = true;
            }
            if (selected) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    ImGui::SameLine();
    ImGui::TextDisabled("detected from the file; change it only when the extension is wrong");

    const auto file_type = data_input::FileTypeParam(detected_type_);
    if (!cyxwiz::data_input::IsExecutable(file_type)) {
        ImGui::TextDisabled("%s", cyxwiz::data_input::UnsupportedReason(
            file_type, cyxwiz::data_input::kHdf5BuildAvailable));
    }

    if (IsTextFileSource()) RenderTextFileOptions();

    if (detected_type_ == 11) {
        FieldLabel("Members to read");
        if (ImGui::InputTextMultiline("##members", archive_member_, sizeof(archive_member_), ImVec2(-1, 100))) {
            has_changes_ = true;
            RefreshColumnList();
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled("One exact, case-sensitive path inside the ZIP per line, read in this order; no "
                            "wildcards. Each document keeps its original UTF-8 text and a source hash. Limits: "
                            "archive 64 MiB, member 16 MiB, selected text 64 MiB, 4,096 members, 10,000 archive "
                            "entries.");
        ImGui::PopTextWrapPos();
    }

    // CSV / TSV options (delimiter-based)
    if (detected_type_ <= 2) {
        FieldLabel("Delimiter");
        ImGui::SetNextItemWidth(50);
        if (ImGui::InputText("##delim", custom_delimiter_, sizeof(custom_delimiter_))) {
            RefreshColumnList();
            has_changes_ = true;
        }
        ImGui::SameLine(0.0f, 24.0f);
        if (ImGui::Checkbox("First row is the header", &has_header_)) {
            RefreshColumnList();
            has_changes_ = true;
        }

        FieldLabel("Decimal separator");
        ImGui::SetNextItemWidth(110);
        const char* decimal_label = decimal_point_ == ',' ? "Comma (,)" : "Dot (.)";
        if (ImGui::BeginCombo("##decimalpoint", decimal_label)) {
            if (ImGui::Selectable("Dot (.)", decimal_point_ == '.')) {
                decimal_point_ = '.';
                has_changes_ = true;
            }
            if (ImGui::Selectable("Comma (,)", decimal_point_ == ',')) {
                decimal_point_ = ',';
                has_changes_ = true;
            }
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Controls numeric parsing only. It is separate from the field delimiter.");

        FieldLabel("Quote character");
        ImGui::SetNextItemWidth(30);
        // One character; empty reads quotes as ordinary text.
        if (ImGui::InputText("##quote", quote_char_, 2)) {
            has_changes_ = true;
            preview_loaded_ = false;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Values in this character may hold the delimiter and line breaks. "
                              "Leave it empty to read quotes as ordinary text.");
        }

        FieldLabel("Missing values");
        ImGui::SetNextItemWidth(220);
        if (ImGui::InputText("##missingtokens", missing_value_tokens_, sizeof(missing_value_tokens_))) {
            has_changes_ = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Comma-separated values treated as null before type inference.\n"
                              "Example: na,?,missing. Arrow standard null spellings remain enabled.");
        }
        ImGui::TextDisabled("Reads UTF-8 (a byte order mark is skipped).");
    }
}

void DataInputDialog::RenderTimeColumn() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    FieldLabel("Time column");
    if (available_columns_.empty()) {
        ImGui::TextColored(t.text_faint, "The columns show once the file is read (Preview or Apply).");
        return;
    }
    if (ColumnPicker("##timecol", time_column_, sizeof(time_column_), available_columns_, "(none: the file's order)")) {
        for (size_t i = 0; i < available_columns_.size() && i < selected_columns_.size(); ++i)
            if (available_columns_[i] == time_column_) selected_columns_[i] = true;
        has_changes_ = true;
    }
    if (time_column_[0] == '\0') {
        // A column named like a time: offer it.
        for (const auto& name : available_columns_) {
            std::string lower = name;
            std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
            if (lower == "date" || lower == "time" || lower == "timestamp" || lower == "datetime" || lower == "ds") {
                ImGui::SameLine();
                ImGui::TextColored(t.text_dim, "'%s' looks like the time", name.c_str());
                ImGui::SameLine();
                if (cyxwiz::ui::LinkButton("Use it")) {
                    std::strncpy(time_column_, name.c_str(), sizeof(time_column_) - 1);
                    has_changes_ = true;
                }
                break;
            }
        }
    }
    ImGui::TextColored(t.text_dim, time_column_[0] != '\0'
                                       ? "Rows are kept in time order, for windowing and a chronological split."
                                       : "Rows are used in the file's order (windows and the split follow it).");
}

void DataInputDialog::RenderLabelColumn() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    FieldLabel("Label column");
    char label[256] = {};
    if (label_column_idx_ >= 0 && label_column_idx_ < static_cast<int>(available_columns_.size()))
        std::strncpy(label, available_columns_[static_cast<size_t>(label_column_idx_)].c_str(), sizeof(label) - 1);
    if (available_columns_.empty()) {
        ImGui::TextColored(t.text_faint, "The columns show once the file is read (Preview or Apply).");
        return;
    }
    const bool picked = ColumnPicker("##labelcol", label, sizeof(label), available_columns_, "(none)");
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip(
            "How training reads a class label: from the Train rows, whole numbers 0 to K-1 (K: the model's class\n"
            "outputs) as they are; other whole numbers (1..3, -1 / +1) numbered in number order; texts in sorted\n"
            "order (texts that are all numbers as numbers: 1, 2, 10). A fraction, more different values than the K\n"
            "outputs, or a Validation / Test class the Train rows lack stops the run, naming the value and its rows.\n"
            "A regression loss reads the values as they are, one per row: its last layer has one output.\n"
            "When the table is loaded in memory and no step runs before the Data Split, compiling the graph\n"
            "already checks every row (a fraction, more different values than outputs) and says so on this node.");
    }
    if (picked) {
        label_column_idx_ = -1;
        for (int i = 0; i < static_cast<int>(available_columns_.size()); ++i) {
            if (available_columns_[static_cast<size_t>(i)] == label) {
                label_column_idx_ = i;
                if (static_cast<size_t>(i) < selected_columns_.size()) selected_columns_[static_cast<size_t>(i)] = true;
            }
        }
        has_changes_ = true;
    }
    if (label_column_idx_ < 0) {
        // A column named like a label: offer it. Only an offer: "(none)" is
        // no label, and nothing else picks a column by its name.
        for (int i = 0; i < static_cast<int>(available_columns_.size()); ++i) {
            if (cyxwiz::LooksLikeLabelColumnName(available_columns_[static_cast<size_t>(i)])) {
                ImGui::SameLine();
                const std::string& name = available_columns_[static_cast<size_t>(i)];
                ImGui::TextColored(t.text_dim, "'%s' looks like the label", name.c_str());
                ImGui::SameLine();
                if (cyxwiz::ui::LinkButton("Use it")) {
                    label_column_idx_ = i;
                    if (static_cast<size_t>(i) < selected_columns_.size())
                        selected_columns_[static_cast<size_t>(i)] = true;
                    has_changes_ = true;
                }
                break;
            }
        }
    }
    ImGui::TextColored(t.text_dim, "%s",
                       label_column_idx_ < 0
                           ? "No label: every column is an input feature. A graph with a loss needs a label column."
                           : "Every other column is an input feature.");
    if (label_column_idx_ >= 0) RenderEventColumn();
}

void DataInputDialog::RenderEventColumn() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    FieldLabel("Event column");
    if (ColumnPicker("##eventcol", event_column_, sizeof(event_column_), available_columns_, "(none)")) {
        for (size_t i = 0; i < available_columns_.size() && i < selected_columns_.size(); ++i)
            if (available_columns_[i] == event_column_) selected_columns_[i] = true;
        has_changes_ = true;
    }
    cyxwiz::ui::Tooltip(
        "Optional. 1 = the event happened, 0 = censored (followed up to this time, no event yet).\n"
        "With an event column the Label column is the time (a number above 0): a time-to-event target\n"
        "(also called survival analysis), used when the graph's loss is a time-to-event loss (Cox Loss).\n"
        "Every row needs both a time and an event: rows with either missing are refused (fill or drop them first).\n"
        "It is not an input feature. The graph's Data Split can override both columns, as it does the label.");
    const std::string time = available_columns_[static_cast<size_t>(label_column_idx_)];
    ImGui::PushTextWrapPos(0.0f);
    if (event_column_[0] == '\0') {
        ImGui::TextColored(t.text_dim, "No event column: %s is a plain regression label.", time.c_str());
        ImGui::TextColored(t.text_faint,
                           "A Cox loss in the graph needs an event column: Compile says so and names this field.");
        ImGui::PopTextWrapPos();
        return;
    }
    const std::string event = event_column_;
    // The loaded table's two columns, checked once per choice.
    const std::string key = loaded_dataset_name_ + '\n' + time + '\n' + event;
    if (event_summary_.key != key) {
        event_summary_ = {};
        event_summary_.key = key;
        if (time == event) {
            event_summary_.checked = true;
            event_summary_.problem = "The event column must differ from the Label column (the time).";
        } else if (const auto dataset = cyxwiz::DataRegistry::Instance().GetArrowDataset(loaded_dataset_name_)) {
            if (const auto table = dataset->GetArrowTable()) {
                cyxwiz::TimeToEventCounts counts;
                std::string error;
                event_summary_.checked = true;
                if (!cyxwiz::CheckTimeToEventTable(*table, time, event, counts, error)) {
                    event_summary_.problem = error;
                } else {
                    event_summary_.problem = cyxwiz::TimeToEventCheck(time, event).Problem(counts, "the table");
                    event_summary_.missing = counts.missing > 0;
                    event_summary_.summary = cyxwiz::TimeToEventCheck::Summary(counts);
                }
                if (!event_summary_.problem.empty())
                    event_summary_.problem[0] = static_cast<char>(
                        std::toupper(static_cast<unsigned char>(event_summary_.problem[0])));
            }
        }
    }
    if (!event_summary_.problem.empty()) {
        ImGui::TextColored(t.warning, "%s", event_summary_.problem.c_str());
        ImGui::TextColored(t.text_dim, "%s",
                           event_summary_.missing
                               ? "Every row needs a time and an event: fill or drop the rows without one in Data "
                                 "Studio before this column is used. Training refuses until then."
                               : "An event column takes 1 (event) and 0 (censored). Map the codes with a Map Values or "
                                 "SQL step before this column is used. Training refuses until then.");
    } else {
        ImGui::TextColored(t.success, "Time-to-event target: %s is the time, %s marks whether the event happened.",
                           time.c_str(), event.c_str());
        if (event_summary_.checked) {
            ImGui::TextColored(t.text_dim, "%s", event_summary_.summary.c_str());
        } else {
            ImGui::TextColored(t.text_dim, "The values are checked when the table is read (Preview or Apply), and "
                                           "again when training starts.");
        }
        ImGui::TextColored(t.text_faint, "Used when the graph's loss is a time-to-event loss (Cox). The graph's Data "
                                         "Split can override both columns, as it does the label.");
    }
    ImGui::PopTextWrapPos();
}

void DataInputDialog::RenderTextColumns() {
    FieldLabel("Text column");
    if (ColumnPicker("##textcol", text_column_, sizeof(text_column_), available_columns_, nullptr)) has_changes_ = true;
    FieldLabel("Label column");
    if (ColumnPicker("##textlabelcol", text_label_column_, sizeof(text_label_column_), available_columns_,
                     "(none: unlabeled)"))
        has_changes_ = true;
    ImGui::TextDisabled("CSV / TSV: a text column and a label column; JSON Lines: fields.");
}

void DataInputDialog::RenderImageLabels() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    FieldLabel("Labels from");
    static const char* kFrom[] = {"Class folders", "Flat folder + labels CSV"};
    int from = image_layout_ == ImageLayout::FlatWithCSV ? 1 : 0;
    if (cyxwiz::ui::SegmentedControl("##image_labels_from", kFrom, 2, &from)) {
        image_layout_ = from == 1 ? ImageLayout::FlatWithCSV : ImageLayout::ClassSubdirs;
        has_changes_ = true;
    }
    ImGui::TextColored(t.text_dim, "Class folders: root/cat/*.jpg, root/dog/*.jpg. Flat: one folder and a CSV "
                                   "mapping each file name to its label.");
    if (image_layout_ == ImageLayout::FlatWithCSV) {
        FieldLabel("Labels CSV");
        const float browse = cyxwiz::ui::ButtonWidth("Browse...", cyxwiz::ui::ButtonSize::Small) + 8.0f;
        ImGui::SetNextItemWidth((std::max)(200.0f, ImGui::GetContentRegionAvail().x - browse));
        if (ImGui::InputText("##labelscsv", labels_csv_, sizeof(labels_csv_))) has_changes_ = true;
        ImGui::SameLine();
        if (cyxwiz::ui::SecondaryButton("Browse...##imagecsv", true, nullptr, cyxwiz::ui::ButtonSize::Small)) {
            if (auto selected = cyxwiz::FileDialogs::OpenFile(
                    "Select Labels CSV", {{"CSV Files", "csv"}, {"All Files", "*"}},
                    labels_csv_[0] == '\0' ? nullptr : labels_csv_)) {
                std::strncpy(labels_csv_, selected->c_str(), sizeof(labels_csv_) - 1);
                labels_csv_[sizeof(labels_csv_) - 1] = '\0';
                has_changes_ = true;
            }
        }
    }
}

void DataInputDialog::RenderImageClassNames() {
    namespace ui = cyxwiz::ui;
    const auto& t = ui::CurrentTokens();
    FieldLabel("Class names");
    auto& registry = cyxwiz::DataRegistry::Instance();
    const auto* entry = data_load_state_ == DataLoadState::InMemory && !loaded_dataset_name_.empty()
                            ? registry.GetImageDatasetEntry(loaded_dataset_name_)
                            : nullptr;
    if (!entry) {
        ImGui::TextColored(t.text_dim, "Apply to load the folder; then each class can be named here.");
        return;
    }
    const size_t classes = entry->class_names.size();
    class_names_edit_.resize(classes);
    // Suggestions from the files' names, read from the index table once it is built.
    const auto index = registry.GetArrowDataset(cyxwiz::DataRegistry::ImageIndexName(loaded_dataset_name_));
    const auto table = index ? index->GetArrowTable() : nullptr;
    if (table && table.get() != class_suggestions_from_) {
        class_suggestions_from_ = table.get();
        const auto combined = table->CombineChunks().ValueOrDie();
        const auto files = std::static_pointer_cast<arrow::StringArray>(combined->GetColumnByName("file")->chunk(0));
        const auto labels = std::static_pointer_cast<arrow::Int32Array>(combined->GetColumnByName("label")->chunk(0));
        std::vector<std::string> file_names;
        std::vector<int> label_values;
        for (int64_t i = 0; i < files->length(); ++i) {
            file_names.push_back(files->GetString(i));
            label_values.push_back(labels->IsNull(i) ? -1 : labels->Value(i));
        }
        class_name_suggestions_ = cyxwiz::SuggestClassNames(file_names, label_values, entry->class_names);
    }
    class_name_suggestions_.resize(classes);

    if (ImGui::BeginTable("##class_names", 3, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn(image_layout_ == ImageLayout::FlatWithCSV ? "label in the CSV" : "folder",
                                ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("suggested", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableHeadersRow();
        for (size_t c = 0; c < classes; ++c) {
            ImGui::PushID(static_cast<int>(c));
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(entry->class_names[c].c_str());
            ImGui::TableNextColumn();
            ImGui::SetNextItemWidth(-1.0f);
            if (ImGui::InputTextWithHint("##name", entry->class_names[c].c_str(), &class_names_edit_[c]))
                class_names_changed_ = true;
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            if (class_name_suggestions_[c].empty()) ImGui::TextColored(t.text_faint, "-");
            else ImGui::TextColored(t.text_dim, "%s", class_name_suggestions_[c].c_str());
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    const bool any_suggestion = std::any_of(class_name_suggestions_.begin(), class_name_suggestions_.end(),
                                            [](const std::string& s) { return !s.empty(); });
    if (ui::SecondaryButton("Use suggested", any_suggestion, "No common file-name prefix per class")) {
        for (size_t c = 0; c < classes; ++c)
            if (!class_name_suggestions_[c].empty()) class_names_edit_[c] = class_name_suggestions_[c];
        class_names_changed_ = true;
    }
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "Apply saves them; every screen and the index's label_name use them. "
                                   "Empty keeps the label. The images are not loaded again.");
}

void DataInputDialog::RenderAudioLoading() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    FieldLabel("Labels from");
    static const char* kFrom[] = {"Class folders", "Flat folder + labels CSV", "No labels"};  // AudioLayout's order
    int from = static_cast<int>(audio_layout_);
    if (cyxwiz::ui::SegmentedControl("##audio_labels_from", kFrom, 3, &from)) {
        audio_layout_ = static_cast<AudioLayout>(from);
        has_changes_ = true;
    }
    if (audio_layout_ == AudioLayout::NoLabels) {
        ImGui::SetCursorPosX(kLabelWidth);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "Every recording in the folder and the folders inside it: for the Noise and Rooms "
                                       "pins of an Audio Augmentation.");
        ImGui::PopTextWrapPos();
    }
    if (audio_layout_ == AudioLayout::FlatWithCSV) {
        FieldLabel("Labels CSV");
        const float browse = cyxwiz::ui::ButtonWidth("Browse...", cyxwiz::ui::ButtonSize::Small) + 8.0f;
        ImGui::SetNextItemWidth((std::max)(200.0f, ImGui::GetContentRegionAvail().x - browse));
        if (ImGui::InputText("##audiocsv", audio_labels_csv_, sizeof(audio_labels_csv_))) has_changes_ = true;
        ImGui::SameLine();
        if (cyxwiz::ui::SecondaryButton("Browse...##audiocsv", true, nullptr, cyxwiz::ui::ButtonSize::Small)) {
            if (auto selected = cyxwiz::FileDialogs::OpenFile(
                    "Select Labels CSV", {{"CSV Files", "csv"}, {"All Files", "*"}},
                    audio_labels_csv_[0] == '\0' ? nullptr : audio_labels_csv_)) {
                std::strncpy(audio_labels_csv_, selected->c_str(), sizeof(audio_labels_csv_) - 1);
                audio_labels_csv_[sizeof(audio_labels_csv_) - 1] = '\0';
                has_changes_ = true;
            }
        }
        FieldLabel("File name column");
        ImGui::SetNextItemWidth(180);
        if (ImGui::InputText("##audiofnamecol", audio_filename_col_, sizeof(audio_filename_col_))) has_changes_ = true;
        ImGui::SameLine(0.0f, 24.0f);
        ImGui::TextColored(t.text_dim, "Label column");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(180);
        if (ImGui::InputText("##audiolabelcol", audio_label_col_, sizeof(audio_label_col_))) has_changes_ = true;
        ImGui::TextDisabled("Left empty, they are found by name: filename / file / id / call_id and "
                            "label / class / category.");
        FieldLabel("Group column");
        ImGui::SetNextItemWidth(180);
        if (ImGui::InputText("##audiogroupcol", audio_group_col_, sizeof(audio_group_col_))) has_changes_ = true;
        cyxwiz::ui::Tooltip("Optional: a column such as speaker or session. The Data Split keeps every row of a "
                            "value in one part, so the model is tested on voices (or sessions) it never trained on; "
                            "the split is then not by class. A row with this cell empty cannot be used. Left "
                            "empty: no groups (never guessed from the header).");
    }

    // The set as loaded (its clips' lengths, its files' types), worked out
    // again only when another set is loaded.
    namespace audio_view = cyxwiz::audio_input_view;
    const std::string loaded = node_ && node_->parameters.count("data_loaded") &&
                                       node_->parameters.at("data_loaded") == "true"
                                   ? loaded_dataset_name_
                                   : std::string();
    if (loaded != audio_facts_for_) {
        audio_facts_for_ = loaded;
        audio_facts_.reset();
        std::vector<std::string> paths;
        if (const auto entry = loaded.empty() ? std::nullopt
                                              : cyxwiz::DataRegistry::Instance().CopyAudioDatasetEntry(loaded);
            entry && entry->manifest) {
            audio_view::SetFacts facts;
            facts.classes = entry->manifest->class_names.size();
            facts.sample_rate = entry->target_sr;
            for (const auto& row : entry->manifest->rows) {
                paths.push_back(row.path);
                if (row.Usable()) facts.seconds.push_back(row.Seconds());
            }
            audio_facts_ = std::move(facts);
        }
        audio_format_chips_ = audio_view::FormatChips(paths);
    }
    const audio_view::SetFacts* facts = audio_facts_ ? &*audio_facts_ : nullptr;

    FieldLabel("Formats");
    for (size_t i = 0; i < audio_format_chips_.size(); ++i) {
        const auto& chip = audio_format_chips_[i];
        if (i) ImGui::SameLine();
        cyxwiz::ui::Chip(chip.text.c_str(), chip.read ? t.success : t.error);
    }
    ImGui::SetCursorPosX(kLabelWidth);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "One table for the scan, the labels CSV and this list. A file of a type that is not "
                                   "read is counted under Audit, never loaded half way.");
    ImGui::PopTextWrapPos();

    FieldLabel("Sample rate");
    if (cyxwiz::ui::NumberField("##samplerate", &sample_rate_, 1, 384000, 1000, 70.0f,
                                "Every clip is read at this rate"))
        has_changes_ = true;
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "Hz \xC2\xB7 every clip is %d Hz now", sample_rate_);
    ImGui::SetCursorPosX(kLabelWidth);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "A clip at another rate is resampled on the training device, band-limited as "
                                   "torchaudio does. Several channels are averaged to mono.");
    ImGui::PopTextWrapPos();

    // The clip mode, its length and what it gives (mockup M1).
    FieldLabel("Clip length");
    int mode = static_cast<int>(clip_mode_);
    if (cyxwiz::ui::SegmentedControl("##audio_clip_mode", audio_view::kClipModeLabels, 4, &mode)) {
        clip_mode_ = static_cast<cyxwiz::AudioClipMode>(mode);
        has_changes_ = true;
    }
    cyxwiz::ui::Tooltip((std::string("Which part of each recording the model reads.\n"
                                     "Head: from its start, cut at the length or padded with silence after its end.\n"
                                     "Centre: around its middle, cut at the length; a shorter one padded after its "
                                     "end.\n"
                                     "Random (Train): a window at a place drawn each epoch from the run's seed, the "
                                     "epoch and the clip's row (a resume draws the same); Validation and Test take the "
                                     "middle.\n"
                                     "Whole clip: every recording whole; a batch is padded to its longest clip and "
                                     "carries each clip's length, which ") +
                         cyxwiz::kWholeClipLengthReaders + " read.")
                            .c_str());
    // No feature node: the model reads the raw waveform, and the card says so;
    // a feature node whose settings are wrong gives no frame line, and neither
    // do the recordings of an Audio Augmentation's pin.
    cyxwiz::AudioPreprocessingConfig feature;
    int feature_id = -1;
    const audio_view::FeatureAfterInput after =
        node_editor_ && node_ ? audio_view::FindFeatureAfterInput(node_editor_->GetNodes(), node_editor_->GetLinks(),
                                                                  node_->id, feature, &feature_id)
                              : audio_view::FeatureAfterInput::Invalid;
    const std::string clip_key =
        audio_facts_for_ + (facts ? "|set|" : "|none|") + std::to_string(static_cast<int>(clip_mode_)) + '|' +
        std::to_string(duration_sec_) + '|' + std::to_string(sample_rate_) + '|' +
        (node_editor_ ? audio_view::FeatureNodeKey(node_editor_->GetNodes(), after, feature_id)
                      : std::to_string(static_cast<int>(after)));
    if (clip_key != audio_clip_view_for_) {
        audio_clip_view_for_ = clip_key;
        audio_clip_view_ = audio_view::MakeClipView(clip_mode_, duration_sec_, sample_rate_, facts,
                                                    after == audio_view::FeatureAfterInput::Invalid ||
                                                            after == audio_view::FeatureAfterInput::Recordings
                                                        ? nullptr
                                                        : &feature);
    }
    const audio_view::ClipView& clip = audio_clip_view_;
    if (clip.shows_length) {
        ImGui::SetCursorPosX(kLabelWidth);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "Length");
        ImGui::SameLine();
        cyxwiz::ui::NumberFieldOptions length;
        length.min = 0.1;
        length.max = 600.0;
        length.step = 0.5;
        length.format = "%.2f";
        length.width = 60.0f;
        length.hint = "Head, Centre and Random cut or pad every clip to this length";
        if (cyxwiz::ui::NumberField("##duration", &duration_sec_, length)) has_changes_ = true;
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "%s", clip.length_note.c_str());
    }
    ImGui::SetCursorPosX(kLabelWidth);
    ImGui::BeginGroup();
    cyxwiz::ui::BeginCard("##audio_clip_mode_text");
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(clip.mode_text.c_str());
    if (!clip.frame_text.empty()) ImGui::TextColored(t.info, "%s", clip.frame_text.c_str());
    ImGui::PopTextWrapPos();
    cyxwiz::ui::EndCard();
    ImGui::EndGroup();
    ImGui::TextColored(t.text_faint, "The mode and length start from Preferences > Training > Audio clips.");
}

void DataInputDialog::RenderDatasetRoleNote() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_faint, "Training, validation and test roles come from the graph's Data Split, not from "
                                     "this node.");
    if (node_) {
        const auto role = node_->parameters.find("dataset_role");
        if (role != node_->parameters.end() && !role->second.empty()) {
            ImGui::TextColored(t.warning, "The old role hint '%s' is ignored; Apply removes it. Connect this input "
                                          "to the Data Split input it is for.", role->second.c_str());
        }
    }
    ImGui::PopTextWrapPos();
}

void DataInputDialog::RenderPreprocessingNodes() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::TextColored(ImGui::GetStyle().Colors[ImGuiCol_HeaderActive], "Preprocessing (done by nodes)");
    ImGui::Spacing();
    const bool text = file_category_ == FileCategory::Text;
    const bool image = file_category_ == FileCategory::Image;
    if (!node_editor_ || !node_) {
        ImGui::TextDisabled(text ? "A Text Tokenizer node after this input tokenizes the text."
                            : image ? "A Resize node after the Data Loader sets the image size."
                                    : "A feature node (Mel Spectrogram, MFCC, ...) makes the audio features.");
        return;
    }
    // Recordings for an Audio Augmentation's pins: no other node prepares them.
    if (!text && !image) {
        const auto links = cyxwiz::RecordingsLinks(node_editor_->GetNodes(), node_editor_->GetLinks());
        const auto link = std::find_if(links.begin(), links.end(), [&](const auto& l) { return l.from->id == node_->id; });
        if (link != links.end() &&
            cyxwiz::RecordingsInputIds(node_editor_->GetNodes(), node_editor_->GetLinks()).count(node_->id)) {
            const int reader = link->to->id;
            ImGui::TextColored(t.text_dim, "%s", link->pin->name == cyxwiz::kRoomsPin ? "Rooms for" : "Noise for");
            ImGui::SameLine();
            ImGui::TextUnformatted(link->to->name.c_str());
            ImGui::SameLine();
            const bool focus = cyxwiz::ui::LinkButton("Show on canvas");
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextDisabled("It reads every recording whole, at the sample rate of the clips it changes. The sample "
                                "rate and the clip length set here do not change that.");
            ImGui::PopTextWrapPos();
            if (focus) node_editor_->FocusNode(reader);
            return;
        }
    }
    // What this kind of data needs from its nodes (TOFIX129 B-8, B-9).
    const auto wanted = [&](NodeType type) {
        if (text)
            return type == NodeType::TextTokenizer || type == NodeType::TFIDFVectorizer ||
                   type == NodeType::CountVectorizer || type == NodeType::WordEmbeddings;
        if (image) return type == NodeType::Resize || type == NodeType::Normalize;
        return cyxwiz::IsAudioFeatureNode(type) || type == NodeType::Normalize;
    };
    const auto& nodes = node_editor_->GetNodes();
    const auto& links = node_editor_->GetLinks();
    const auto find = [&](int id) {
        const auto it = std::find_if(nodes.begin(), nodes.end(), [id](const MLNode& n) { return n.id == id; });
        return it == nodes.end() ? nullptr : &*it;
    };
    // The wanted nodes after this input, nearest first.
    std::vector<const MLNode*> found;
    std::set<int> seen{node_->id};
    std::vector<int> frontier{node_->id};
    for (size_t i = 0; i < frontier.size(); ++i) {
        for (const auto& link : links) {
            if (link.from_node != frontier[i] || !seen.insert(link.to_node).second) continue;
            const MLNode* next = find(link.to_node);
            if (!next) continue;
            if (wanted(next->type)) found.push_back(next);
            // Text stops at the node that tokenizes it; images and audio go on.
            if (!text || !wanted(next->type)) frontier.push_back(next->id);
        }
    }
    const auto param = [](const MLNode& n, const char* key) {
        const auto it = n.parameters.find(key);
        return it == n.parameters.end() ? std::string() : it->second;
    };
    const auto& factory = NodeConfigDialogFactory::Instance();
    int open_id = -1, focus_id = -1;
    const MLNode* resize = nullptr;
    bool normalized = false;
    for (const MLNode* n : found) {
        ImGui::PushID(n->id);
        std::string role, facts;
        switch (n->type) {
            case NodeType::TextTokenizer: {
                role = "Tokenized by";
                if (const auto vocab = param(*n, "vocab_file"); !vocab.empty())
                    facts = "vocabulary " + fs::path(vocab).filename().string();
                if (const auto length = param(*n, "max_length"); !length.empty())
                    facts += (facts.empty() ? "" : ", ") + length + " ids per row";
                break;
            }
            case NodeType::WordEmbeddings: role = "Word vectors by"; break;
            case NodeType::TFIDFVectorizer:
            case NodeType::CountVectorizer: role = "Vectorized by"; break;
            case NodeType::Resize:
                role = "Resized by";
                if (!resize) resize = n;
                facts = param(*n, "width") + " x " + param(*n, "height");
                break;
            case NodeType::Normalize:
                role = image ? "Normalized by" : "Scaling";
                normalized = true;
                if (!image) {
                    facts = cyxwiz::audio_input_view::ScalingFacts(param(*n, "statistics").empty() ? "same"
                                                                                                   : param(*n, "statistics"));
                } else if (const std::string statistics = param(*n, "statistics"); statistics == "training") {
                    facts = "from the training images, measured at each run's start";
                } else if (statistics == "imagenet") {
                    facts = cyxwiz::ChannelSummary("ImageNet", cyxwiz::ImageNetChannelMean(),
                                                   cyxwiz::ImageNetChannelStd());
                } else if (std::vector<float> mean, std_dev; statistics == "per_channel" &&
                           cyxwiz::ParseChannelValues(param(*n, "channel_mean"), mean) &&
                           cyxwiz::ParseChannelValues(param(*n, "channel_std"), std_dev)) {
                    facts = cyxwiz::ChannelSummary("per channel", mean, std_dev);
                } else {
                    facts = "mean " + param(*n, "mean") + ", std " + param(*n, "std");
                }
                break;
            default: {  // an audio feature node
                role = "Features";
                cyxwiz::AudioPreprocessingConfig feature;
                if (cyxwiz::ReadAudioFeatureNode(*n, feature).empty())
                    facts = cyxwiz::audio_input_view::FeatureFacts(feature);
                break;
            }
        }
        ImGui::TextColored(t.text_dim, "%s", role.c_str());
        ImGui::SameLine();
        ImGui::TextUnformatted(n->name.c_str());
        if (!facts.empty()) {
            ImGui::SameLine();
            ImGui::TextColored(t.text_dim, "%s", facts.c_str());
        }
        // Nodes without a dialog are set in Properties: Show on canvas selects them.
        if (factory.HasDialog(n->type)) {
            ImGui::SameLine();
            if (cyxwiz::ui::LinkButton("Open it")) open_id = n->id;
        }
        ImGui::SameLine();
        if (cyxwiz::ui::LinkButton("Show on canvas")) focus_id = n->id;
        ImGui::PopID();
    }
    if (text && found.empty()) {
        ImGui::TextColored(t.warning, "Nothing after this input tokenizes the text yet.");
        if (cyxwiz::ui::LinkButton("Add a Text Tokenizer"))
            node_editor_->AddTextTokenizerAfter(node_->id, text_column_, text_label_column_);
    } else if (image && !resize) {
        ImGui::TextColored(t.warning, "No Resize yet: images of different sizes cannot share a batch.");
        if (cyxwiz::ui::LinkButton("Add a Resize")) node_editor_->AddModelInputStepAfter(node_->id, NodeType::Resize);
    } else if (!text && !image && found.empty()) {
        ImGui::TextColored(t.text_dim, "No feature node: the model reads the raw waveform.");
        if (cyxwiz::ui::LinkButton("Add Mel Spectrogram"))
            node_editor_->AddModelInputStepAfter(node_->id, NodeType::MelSpectrogram);
        ImGui::SameLine();
        if (cyxwiz::ui::LinkButton("Add Spectrogram"))
            node_editor_->AddModelInputStepAfter(node_->id, NodeType::Spectrogram);
        ImGui::SameLine();
        if (cyxwiz::ui::LinkButton("Add MFCC")) node_editor_->AddModelInputStepAfter(node_->id, NodeType::MFCC);
    }
    if (image && resize && !normalized) {
        ImGui::TextColored(t.text_dim, "Normalized by");
        ImGui::SameLine();
        ImGui::TextDisabled("no Normalize node (pixels are read as 0 to 1)");
        ImGui::SameLine();
        if (cyxwiz::ui::LinkButton("Add Normalize")) node_editor_->RequestStepAfter(resize->id, NodeType::Normalize);
    }
    // Audio: nothing scales the features but a Normalize (mockup M1).
    const MLNode* feature_node = nullptr;
    for (const MLNode* n : found)
        if (n->type != NodeType::Normalize && !feature_node) feature_node = n;
    if (!text && !image && feature_node && !normalized) {
        ImGui::TextColored(t.text_dim, "Scaling");
        ImGui::SameLine();
        ImGui::TextDisabled("none: the model reads the features as the node gives them");
        ImGui::SameLine();
        if (cyxwiz::ui::LinkButton("Add Normalize (per bin)"))
            node_editor_->RequestStepAfter(feature_node->id, NodeType::Normalize, {}, {{"statistics", "per_bin"}});
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled(text    ? "The tokenizer's settings live in its node only."
                        : image ? "These settings live in their nodes only; this dialog only loads the files."
                                : "This dialog loads, cuts and pads the clips; nothing else. There is no hidden "
                                  "scaling: what the model reads is what the nodes say.");
    ImGui::PopTextWrapPos();
    if (open_id >= 0) node_editor_->RequestOpenNode(open_id);
    if (focus_id >= 0) node_editor_->FocusNode(focus_id);
}

} // namespace gui
