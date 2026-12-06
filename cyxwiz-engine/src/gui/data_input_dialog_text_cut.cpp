// DataInputDialog for a Text file (TOFIX248): one UTF-8 text, or the one
// file in a ZIP, cut into document_id, split, text rows, the table the
// Tokenizer's causal windows read. The settings sit in Format options (the
// file in the ZIP, bytes that are not UTF-8) and in "2. Cut the text into
// rows"; the Result line reads the file on a worker with the reader Train
// uses (core/plain_text_source.h), so it shows the rows a run gets.

#include "node_config_dialog.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "../core/archive_text_source.h"
#include "../core/async_task_manager.h"
#include "../core/data_input_presentation.h"

#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <string>

namespace gui {

namespace {

constexpr float kLabelWidth = 150.0f;

void FieldLabel(const char* label) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(cyxwiz::ui::CurrentTokens().text_dim, "%s", label);
    ImGui::SameLine(kLabelWidth);
}

// A quiet note after a control: on the same line when it fits, otherwise
// wrapped on the next line under the controls.
void Hint(const std::string& text) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::SameLine();
    if (ImGui::CalcTextSize(text.c_str()).x <= ImGui::GetContentRegionAvail().x) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_faint, "%s", text.c_str());
        return;
    }
    ImGui::NewLine();
    ImGui::Indent(kLabelWidth);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_faint, "%s", text.c_str());
    ImGui::PopTextWrapPos();
    ImGui::Unindent(kLabelWidth);
}

// A row's text on one line: each run of spaces, tabs and line ends as one space.
std::string OneLine(const std::string& text) {
    std::string line;
    line.reserve(text.size());
    bool space = false;
    for (char c : text) {
        const bool blank = c == ' ' || c == '\n' || c == '\r' || c == '\t';
        if (blank && space) continue;
        line += blank ? ' ' : c;
        space = blank;
    }
    return line;
}

std::string WithoutPrefix(const std::string& error) {
    const std::string prefix = "Text file: ";
    return error.rfind(prefix, 0) == 0 ? error.substr(prefix.size()) : error;
}

}  // namespace

void DataInputDialog::UseAsTextFile() {
    file_category_ = FileCategory::Text;
    text_layout_ = TextLayout::SingleFile;
    sequence_tagging_ = false;
    std::snprintf(text_column_, sizeof(text_column_), "%s", "text");
    text_label_column_[0] = '\0';
    format_options_open_ = true;
    RefreshZipFiles();
    // A ZIP: its one file by name. A member chosen for another file does not carry over.
    const bool known = std::find(zip_files_.begin(), zip_files_.end(), std::string(archive_member_)) != zip_files_.end();
    if (!known)
        std::snprintf(archive_member_, sizeof(archive_member_), "%s",
                      zip_files_.size() == 1 ? zip_files_.front().c_str() : "");
}

void DataInputDialog::RefreshZipFiles() {
    if (zip_files_of_ == file_path_) return;
    zip_files_of_ = file_path_;
    zip_files_.clear();
    zip_files_error_.clear();
    if (file_path_[0] == '\0' || !cyxwiz::IsZipFile(file_path_)) return;
    try {
        zip_files_ = cyxwiz::ListZipFileMembers(file_path_);
        if (zip_files_.empty()) zip_files_error_ = "The ZIP holds no files";
    } catch (const std::exception& e) {
        zip_files_error_ = e.what();
    }
}

cyxwiz::PlainTextOptions DataInputDialog::TextCutOptions() const {
    cyxwiz::PlainTextOptions options;
    options.max_chars = (std::max)(int64_t{0}, text_max_chars_);
    options.piece_chars = (std::max)(int64_t{0}, text_piece_chars_);
    const auto& labels = cyxwiz::PlainTextSplitLabels();
    options.split = labels[static_cast<size_t>(std::clamp(text_split_idx_, 0, static_cast<int>(labels.size()) - 1))];
    options.replace_invalid = text_replace_invalid_;
    const bool zip = !zip_files_.empty() || !zip_files_error_.empty();
    options.zip_member = zip ? std::string(archive_member_) : std::string();
    return options;
}

std::string DataInputDialog::TextSummaryKey() const {
    const auto options = TextCutOptions();
    return std::string(file_path_) + "\n" + options.zip_member + "\n" + std::to_string(options.max_chars) + "\n" +
           std::to_string(options.piece_chars) + "\n" + (options.replace_invalid ? "replace" : "stop");
}

void DataInputDialog::CancelTextSummary() {
    if (text_summary_state_) text_summary_state_->stop.store(true);
}

void DataInputDialog::PollTextSummary() {
    if (auto state = text_summary_state_; state && state->done.load()) {
        text_summary_state_.reset();
        text_summary_task_id_ = 0;
        text_summary_key_ = state->key;
        text_summary_ = std::move(state->summary);
        text_summary_error_ = state->error;
    }
    if (!IsTextFileSource() || file_path_[0] == '\0') return;
    const auto key = TextSummaryKey();
    if (text_summary_state_) {
        // Settings changed while it read: stop it; the next frame starts again.
        if (text_summary_state_->key != key) text_summary_state_->stop.store(true);
        return;
    }
    if (key == text_summary_key_) return;
    auto state = std::make_shared<TextSummaryState>();
    state->key = key;
    const std::string path = file_path_;
    const auto options = TextCutOptions();
    text_summary_state_ = state;
    text_summary_task_id_ = cyxwiz::AsyncTaskManager::Instance().RunAsync(
        "Reading the text", [state, path, options](cyxwiz::LambdaTask& task) {
            try {
                state->summary = cyxwiz::SummarizePlainText(
                    path, options, 3, [&task, &state] { return task.ShouldStop() || state->stop.load(); });
            } catch (const std::exception& e) {
                state->error = e.what();
            }
            state->done.store(true);
        });
}

void DataInputDialog::RenderTextFileOptions() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    RefreshZipFiles();
    if (!zip_files_error_.empty()) {
        FieldLabel("File in the ZIP");
        ImGui::TextColored(t.error, "%s", zip_files_error_.c_str());
    } else if (!zip_files_.empty()) {
        FieldLabel("File in the ZIP");
        ImGui::SetNextItemWidth(260.0f);
        if (ImGui::BeginCombo("##zip_file", archive_member_[0] ? archive_member_ : "(choose a file)")) {
            for (const auto& name : zip_files_) {
                if (ImGui::Selectable(name.c_str(), name == archive_member_)) {
                    std::snprintf(archive_member_, sizeof(archive_member_), "%s", name.c_str());
                    has_changes_ = true;
                }
            }
            ImGui::EndCombo();
        }
        Hint(zip_files_.size() == 1
                 ? "the ZIP holds one file; it is read in place, not unpacked to disk"
                 : "the ZIP holds " + cyxwiz::data_input_view::FormatCount(static_cast<int64_t>(zip_files_.size())) +
                       " files; the one chosen is read in place, not unpacked to disk");
    }

    FieldLabel("Bytes that are not UTF-8");
    static const char* kChoices[] = {"Stop with an error", "Replace them"};
    int choice = text_replace_invalid_ ? 1 : 0;
    if (cyxwiz::ui::SegmentedControl("##invalid_utf8", kChoices, 2, &choice)) {
        text_replace_invalid_ = choice == 1;
        has_changes_ = true;
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_faint,
                       "Stop: a file with bytes that are not UTF-8 is not loaded, and the error says where the first "
                       "one is. Replace: each such byte sequence becomes the Unicode replacement character (U+FFFD), "
                       "and the load says how many.");
    if (text_summary_key_ == TextSummaryKey() && text_summary_error_.empty()) {
        if (text_summary_.replaced == 0)
            ImGui::TextColored(t.text_dim, "This text is valid UTF-8, so nothing is replaced.");
        else
            ImGui::TextColored(t.warning, "%s byte sequences in this text are not UTF-8 and are replaced.",
                               cyxwiz::data_input_view::FormatCount(text_summary_.replaced).c_str());
    }
    ImGui::TextColored(t.text_faint, "Reads UTF-8 (a byte order mark is skipped).");
    ImGui::PopTextWrapPos();
}

void DataInputDialog::RenderTextCut() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    PollTextSummary();
    ImGui::Spacing();
    ImGui::TextUnformatted("2. Cut the text into rows");
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_faint,
                       "A text file is one long text. The Engine cuts it into pieces, one row each, with a document "
                       "ID and a split label: what the Tokenizer's causal windows read.");
    ImGui::PopTextWrapPos();

    const bool current = text_summary_key_ == TextSummaryKey();
    const bool known = current && text_summary_error_.empty();

    FieldLabel("Use the first");
    ImGui::SetNextItemWidth(130.0f);
    int64_t max_chars = text_max_chars_;
    if (ImGui::InputScalar("##text_max_chars", ImGuiDataType_S64, &max_chars)) {
        text_max_chars_ = (std::max)(int64_t{0}, max_chars);
        has_changes_ = true;
    }
    ImGui::SameLine();
    ImGui::TextColored(t.text_dim, "characters");
    Hint(known ? "of " + cyxwiz::data_input_view::FormatCount(text_summary_.characters_total) + "; 0 = all of it"
               : std::string("0 = all of it"));

    FieldLabel("Piece length");
    ImGui::SetNextItemWidth(130.0f);
    int64_t piece = text_piece_chars_;
    if (ImGui::InputScalar("##text_piece_chars", ImGuiDataType_S64, &piece)) {
        text_piece_chars_ = (std::max)(int64_t{0}, piece);
        has_changes_ = true;
    }
    ImGui::SameLine();
    ImGui::TextColored(t.text_dim, "characters");
    Hint("each piece ends at a line end in its second half; 0 = one row");

    FieldLabel("Split label");
    const auto& labels = cyxwiz::PlainTextSplitLabels();
    text_split_idx_ = std::clamp(text_split_idx_, 0, static_cast<int>(labels.size()) - 1);
    ImGui::SetNextItemWidth(130.0f);
    if (ImGui::BeginCombo("##text_split", labels[static_cast<size_t>(text_split_idx_)])) {
        for (int i = 0; i < static_cast<int>(labels.size()); ++i) {
            if (ImGui::Selectable(labels[static_cast<size_t>(i)], i == text_split_idx_)) {
                text_split_idx_ = i;
                has_changes_ = true;
            }
        }
        ImGui::EndCombo();
    }
    Hint("every row; the Tokenizer fits its vocabulary on train rows, and the graph's Data Split makes "
         "validation and test");

    FieldLabel("Result");
    if (!current) {
        ImGui::TextColored(t.text_dim, "Reading the text...");
    } else if (!text_summary_error_.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.error, "%s", WithoutPrefix(text_summary_error_).c_str());
        ImGui::PopTextWrapPos();
    } else {
        const auto& s = text_summary_;
        ImGui::Text("%s rows", cyxwiz::data_input_view::FormatCount(s.rows).c_str());
        const int64_t each = s.rows > 0 ? s.characters_used / s.rows : 0;
        Hint("\xC2\xB7 about " + cyxwiz::data_input_view::FormatCount(each) +
             " characters each \xC2\xB7 3 columns: document_id, split, text");
        if (!s.first_texts.empty() &&
            ImGui::BeginTable("##text_first_rows", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit)) {
            ImGui::TableSetupColumn("document_id", ImGuiTableColumnFlags_WidthFixed,
                                    ImGui::CalcTextSize("document_id  ").x);
            ImGui::TableSetupColumn("split", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("validation  ").x);
            ImGui::TableSetupColumn("text", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableHeadersRow();
            for (size_t i = 0; i < s.first_texts.size(); ++i) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(cyxwiz::PlainTextDocumentId(static_cast<int64_t>(i) + 1).c_str());
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(labels[static_cast<size_t>(text_split_idx_)]);
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(OneLine(s.first_texts[i]).c_str());
            }
            ImGui::EndTable();
        }
    }
    ImGui::TextColored(t.text_faint, "The same table at Apply and at Train: both read the file through one reader.");
}

}  // namespace gui
