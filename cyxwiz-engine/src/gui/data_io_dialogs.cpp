// Data output, loader, and split node dialog implementations.

#include "node_config_dialog.h"
#include "data_convert_format_controls.h"
#include "node_editor.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"
#include "../core/async_task_manager.h"
#include "../core/data_convert_formats.h"
#include "../core/file_dialogs.h"
#include "../core/arrow_dataset.h"
#include "../core/data_input_presentation.h"
#include "../core/data_registry.h"
#include "../core/data_studio_publish.h"
#include "../core/project_manager.h"
#include "../core/graph_compiler.h"
#include "../core/parquet_backed_dataset.h"
#include "../core/training_parameter_contract.h"
#include "../core/live_graph_compile.h"
#include "../core/weight_file.h"
#include "../core/weight_match.h"
#include "icons.h"
#include <atomic>
#include <thread>
#include "../core/worker_defaults.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <spdlog/spdlog.h>
#include <sstream>
#include <string>

namespace gui {

namespace {

void CopyToBuffer(char* destination,
                  std::size_t destination_size,
                  const std::string& value) {
    if (destination_size == 0) return;
    std::strncpy(destination, value.c_str(), destination_size - 1);
    destination[destination_size - 1] = '\0';
}

std::string LowerAscii(std::string value) {
    for (char& c : value) {
        c = static_cast<char>(
            std::tolower(static_cast<unsigned char>(c)));
    }
    return value;
}

bool ReadBoolParamValue(const std::map<std::string, std::string>& params,
                        const char* key,
                        bool fallback) {
    auto it = params.find(key);
    if (it == params.end()) return fallback;
    return it->second == "true" || it->second == "1" || it->second == "yes";
}

int ReadIntParamValue(const std::map<std::string, std::string>& params,
                      const char* key,
                      int fallback) {
    auto it = params.find(key);
    if (it == params.end() || it->second.empty()) return fallback;
    try {
        return std::stoi(it->second);
    } catch (...) {
        return fallback;
    }
}

std::string ReadStringParamValue(
    const std::map<std::string, std::string>& params,
    const char* key,
    const std::string& fallback = "") {
    auto it = params.find(key);
    return it == params.end() ? fallback : it->second;
}

int CompressionIndexFromName(const std::string& value) {
    const std::string normalized = LowerAscii(value);
    if (normalized == "none" || normalized == "uncompressed") return 0;
    if (normalized == "gzip") return 2;
    if (normalized == "zstd") return 3;
    if (normalized == "brotli") return 4;
    return 1;
}

const char* CompressionNameFromIndex(int index) {
    static const char* kCompressions[] = {
        "none", "snappy", "gzip", "zstd", "brotli"
    };
    if (index < 0 || index >= 5) return "snappy";
    return kCompressions[index];
}

namespace dc = cyxwiz::data_convert;

bool IsDelimitedDataInput(const std::string& format, const char* path) {
    const auto effective = dc::Resolve(format, std::filesystem::path(path).extension().string());
    return effective == dc::Format::Csv || effective == dc::Format::Tsv;
}
const char* DataFormatExtension(const std::string& name) {
    const auto* info = dc::Find(name);
    return info ? info->default_extension : ".parquet";
}

bool DataFormatExtensionMatches(const std::filesystem::path& path, const std::string& name) {
    if (dc::Normalize(name) == "auto" || name.empty() || path.empty()) return true;
    return dc::ExtensionMatches(path.extension().string(), dc::FromName(name));
}

std::string DelimiterLabel(char delimiter) {
    switch (delimiter) {
        case ',': return "comma (,)";
        case '\t': return "tab";
        case ';': return "semicolon (;)";
        case '|': return "pipe (|)";
        default: return std::string("'") + delimiter + "'";
    }
}

bool BrowseDataInput(char* destination, std::size_t destination_size) {
    const auto filters = cyxwiz::FileDialogs::FilterList{
        {"Supported Data Files", dc::ExtensionFilter(dc::Direction::Input, dc::kBuildFeatures)},
        {"All Files", "*"}};
    if (auto selected = cyxwiz::FileDialogs::OpenFile(
            "Select Data File", filters, destination[0] == '\0' ? nullptr : destination)) {
        CopyToBuffer(destination, destination_size, *selected);
        return true;
    }
    return false;
}

bool BrowseDataOutput(char* destination,
                      std::size_t destination_size,
                      const std::string& output_format) {
    const auto filters = cyxwiz::FileDialogs::FilterList{
        {"Supported Data Files", dc::ExtensionFilter(dc::Direction::Output, dc::kBuildFeatures)},
        {"All Files", "*"}};
    const std::filesystem::path existing_path(destination);
    const std::string default_path = existing_path.has_parent_path()
        ? existing_path.parent_path().string()
        : std::string{};
    const std::string default_name = existing_path.filename().empty()
        ? "output" + std::string(DataFormatExtension(output_format))
        : existing_path.filename().string();
    if (auto selected = cyxwiz::FileDialogs::SaveFile(
            "Save Data File", filters, default_path.empty() ? nullptr : default_path.c_str(), default_name.c_str())) {
        CopyToBuffer(destination, destination_size, *selected);
        return true;
    }
    return false;
}

constexpr float kFieldLabel = 170.0f;

void Field(const char* label) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(cyxwiz::ui::CurrentTokens().text_dim, "%s", label);
    ImGui::SameLine(kFieldLabel);
}

} // namespace

// ==================== DataOutputDialog ====================

DataOutputDialog::DataOutputDialog(MLNode* node)
    : NodeConfigDialog("Data Output", node)
{
    LoadFromNode();
}

void DataOutputDialog::LoadFromNode() {
    file_path_[0] = '\0';
    output_type_ = 0;
    path_base_ = 0;
    if (!node_) return;
    const auto& params = node_->parameters;
    std::string path = ReadStringParamValue(params, "file_path");
    if (path.empty()) path = ReadStringParamValue(params, "path");
    CopyToBuffer(file_path_, sizeof(file_path_), path);
    std::string type = LowerAscii(ReadStringParamValue(params, "file_type"));
    if (type.empty()) type = LowerAscii(ReadStringParamValue(params, "format"));
    output_type_ = type == "parquet" ? 1 : 0;
    path_base_ = ReadStringParamValue(params, "path_base", "project") == "exports" ? 1 : 0;
}

void DataOutputDialog::Apply() {
    if (!node_) return;

    node_->parameters["file_path"] = file_path_;
    const char* types[] = {"csv", "parquet"};
    node_->parameters["file_type"] = types[output_type_];
    node_->parameters["path_base"] = path_base_ == 1 ? "exports" : "project";
    node_->parameters["configured"] = "true";

    if (strlen(file_path_) > 0) {
        std::filesystem::path p(file_path_);
        node_->description = "Writing to " + p.filename().string();
    }

    has_changes_ = false;
}

void DataOutputDialog::Reset() {
    if (!node_) return;
    node_->parameters = original_params_;
    LoadFromNode();
    has_changes_ = false;
}

void DataOutputDialog::RenderContent() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    namespace ui = cyxwiz::ui;
    ImGui::Spacing();

    // File, full width with Browse.
    ImGui::TextUnformatted("File");
    const float browse = ui::ButtonWidth("Browse...", ui::ButtonSize::Regular);
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - browse - ImGui::GetStyle().ItemSpacing.x);
    if (ImGui::InputTextWithHint("##outpath", "empty: the exports folder, named after the table it reads",
                                 file_path_, sizeof(file_path_)))
        has_changes_ = true;
    ImGui::SameLine();
    if (ui::SecondaryButton("Browse...", true, nullptr, ui::ButtonSize::Regular)) {
        if (BrowseDataOutput(file_path_, sizeof(file_path_), output_type_ == 1 ? "parquet" : "csv"))
            has_changes_ = true;
    }
    ImGui::Spacing();

    // Format: switching it switches the file's extension too.
    Field("Format");
    static const char* const kFormats[] = {"CSV", "Parquet"};
    const int previous = output_type_;
    if (ui::SegmentedControl("##format", kFormats, 2, &output_type_)) {
        std::filesystem::path path(file_path_);
        const char* old_ext = previous == 1 ? ".parquet" : ".csv";
        if (LowerAscii(path.extension().string()) == old_ext) {
            path.replace_extension(output_type_ == 1 ? ".parquet" : ".csv");
            CopyToBuffer(file_path_, sizeof(file_path_), path.string());
        }
        has_changes_ = true;
    }

    // Where a relative path goes.
    const std::filesystem::path path(file_path_);
    if (file_path_[0] != '\0' && path.is_relative()) {
        Field("Relative to");
        static const char* const kBases[] = {"Project folder", "Exports folder"};
        if (ui::SegmentedControl("##path_base", kBases, 2, &path_base_)) has_changes_ = true;
    }

    // The file it writes, as the run resolves it.
    ImGui::Spacing();
    Field("Writes to");
    auto& pm = cyxwiz::ProjectManager::Instance();
    const std::map<std::string, std::string> params{
        {"file_path", file_path_},
        {"file_type", output_type_ == 1 ? "parquet" : "csv"},
        {"path_base", path_base_ == 1 ? "exports" : "project"}};
    const std::string writes = cyxwiz::studio::OutputPath(NodeType::DataOutput, params, pm.GetProjectRoot(),
                                                          pm.GetExportsPath());
    ImGui::PushTextWrapPos(0.0f);
    if (!writes.empty()) {
        ImGui::TextUnformatted(writes.c_str());
    } else {
        ImGui::TextColored(t.text_dim, "the exports folder, as <table name>%s (named when it runs)",
                           output_type_ == 1 ? ".parquet" : ".csv");
    }
    // What the last run wrote.
    if (node_editor_ && node_) {
        const auto& facts = node_editor_->GetNodeRunFacts();
        const auto fact = facts.find(node_->id);
        if (fact != facts.end()) {
            Field("Last run");
            if (!fact->second.error.empty())
                ImGui::TextColored(t.error, "failed: %s", fact->second.error.c_str());
            else if (!fact->second.written_path.empty())
                ImGui::TextColored(t.text_dim, "wrote %s at %s", fact->second.written_path.c_str(),
                                   fact->second.finished_at.c_str());
        }
    }
    ImGui::PopTextWrapPos();
}

// ==================== DataConvertDialog ====================

DataConvertDialog::DataConvertDialog(MLNode* node)
    : NodeConfigDialog("Data Convert", node)
{
    LoadFromNode();
}

DataConvertDialog::~DataConvertDialog() {
    CancelPreview();
}

void DataConvertDialog::LoadFromNode() {
    if (!node_) return;
    CopyToBuffer(input_path_, sizeof(input_path_),
                 ReadStringParamValue(node_->parameters, "input_path"));
    CopyToBuffer(output_path_, sizeof(output_path_),
                 ReadStringParamValue(node_->parameters, "output_path"));
    input_format_ = ReadStringParamValue(node_->parameters, "input_format", "auto");
    output_format_ = ReadStringParamValue(node_->parameters, "output_format", "auto");
    CopyToBuffer(excel_sheet_, sizeof(excel_sheet_),
                 ReadStringParamValue(node_->parameters, "excel_sheet"));
    CopyToBuffer(excel_start_column_, sizeof(excel_start_column_),
                 ReadStringParamValue(node_->parameters, "excel_start_column", "A"));
    const std::string delimiter =
        ReadStringParamValue(node_->parameters, "delimiter", "auto");
    auto_detect_delimiter_ = LowerAscii(delimiter) == "auto";
    CopyToBuffer(delimiter_, sizeof(delimiter_),
                 auto_detect_delimiter_ ? "," : delimiter);
    const std::string decimal_point =
        ReadStringParamValue(node_->parameters, "decimal_point", ".");
    decimal_point_ = !decimal_point.empty() && decimal_point.front() == ','
        ? ',' : '.';
    has_header_ = ReadBoolParamValue(node_->parameters, "header", true);
    allow_newlines_in_values_ =
        ReadBoolParamValue(node_->parameters, "allow_newlines_in_values", true);
    skip_rows_ = ReadIntParamValue(node_->parameters, "skip_rows", 0);
    compression_ = CompressionIndexFromName(
        ReadStringParamValue(node_->parameters, "compression", "snappy"));
    row_group_size_ = ReadIntParamValue(
        node_->parameters, "row_group_size", 1048576);
    overwrite_ = ReadBoolParamValue(node_->parameters, "overwrite", false);
    create_parent_dirs_ = ReadBoolParamValue(
        node_->parameters, "create_parent_dirs", true);
    write_manifest_ = ReadBoolParamValue(
        node_->parameters, "write_manifest", true);
    status_message_ = ReadStringParamValue(
        node_->parameters, "status", "Not run");
    status_is_error_ = false;
    log_lines_.clear();
    if (!status_message_.empty() && status_message_ != "Not run") {
        log_lines_.push_back(status_message_);
    }
}

void DataConvertDialog::Apply() {
    if (!node_ || IsBusy()) return;

    node_->parameters["input_path"] = input_path_;
    node_->parameters["input_format"] = input_format_;
    node_->parameters["excel_sheet"] = excel_sheet_;
    node_->parameters["excel_start_column"] = excel_start_column_;
    node_->parameters["output_path"] = output_path_;
    node_->parameters["output_format"] = output_format_;
    node_->parameters["delimiter"] =
        auto_detect_delimiter_ ? "auto" : std::string(delimiter_);
    node_->parameters["decimal_point"] = std::string(1, decimal_point_);
    node_->parameters["header"] = has_header_ ? "true" : "false";
    node_->parameters["allow_newlines_in_values"] =
        allow_newlines_in_values_ ? "true" : "false";
    node_->parameters["skip_rows"] = std::to_string(skip_rows_);
    node_->parameters["compression"] = CompressionNameFromIndex(compression_);
    node_->parameters["row_group_size"] = std::to_string(row_group_size_);
    node_->parameters["overwrite"] = overwrite_ ? "true" : "false";
    node_->parameters["create_parent_dirs"] =
        create_parent_dirs_ ? "true" : "false";
    node_->parameters["write_manifest"] = write_manifest_ ? "true" : "false";
    node_->parameters["configured"] =
        (output_path_[0] != '\0') ? "true" : "false";
    node_->parameters["status"] = status_message_;
    if (last_result_.ok) {
        node_->parameters["rows_written"] =
            std::to_string(last_result_.rows_written);
        node_->parameters["converted_output_path"] = last_result_.output_path;
        node_->parameters["parquet_output_path"] = last_result_.output_path;
        node_->parameters["manifest_path"] = last_result_.manifest_path;
        node_->description = "Converted " + cyxwiz::data_input_view::FormatCount(last_result_.rows_written) + " rows";
    } else if (output_path_[0] != '\0') {
        node_->description = std::filesystem::path(output_path_).filename().string();
    }

    has_changes_ = false;
}

void DataConvertDialog::Reset() {
    if (!node_) return;
    CancelPreview();
    // The task manager owns any active file write. Closing/resetting only
    // detaches its UI result; it must not falsely report that output was cancelled.
    conversion_state_.reset();
    last_result_ = {};
    node_->parameters = original_params_;
    LoadFromNode();
    has_changes_ = false;
}

void DataConvertDialog::RenderContent() {
    PollPreviewResult();
    PollConversionResult();
    const auto& t = cyxwiz::ui::CurrentTokens();

    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim,
                       "Converts a table file to another format once, with an optional sidecar manifest.");
    if (conversion_state_) {
        ImGui::TextColored(t.text_dim, "The conversion runs in the background: closing or cancelling this dialog "
                                       "does not cancel the file write (see Tasks).");
    }
    if (!status_message_.empty()) {
        ImGui::TextColored(status_is_error_ ? t.error : t.text, "%s", status_message_.c_str());
    }
    ImGui::PopTextWrapPos();
    ImGui::Spacing();

    if (ImGui::BeginTabBar("DataConvertTabs")) {
        if (ImGui::BeginTabItem("Source")) {
            ImGui::BeginDisabled(IsBusy());
            RenderSourceTab();
            ImGui::EndDisabled();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Output")) {
            ImGui::BeginDisabled(IsBusy());
            RenderOutputTab();
            ImGui::EndDisabled();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Options")) {
            ImGui::BeginDisabled(IsBusy());
            RenderOptionsTab();
            ImGui::EndDisabled();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Preview")) {
            RenderPreviewTab();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Run")) {
            RenderRunTab();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Log")) {
            RenderLogsTab();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}

namespace {

// A file row: the label, then the path across the width with its button.
bool PathRow(const char* label, const char* id, char* path, std::size_t size, const char* button,
             bool& browse) {
    namespace ui = cyxwiz::ui;
    ImGui::TextUnformatted(label);
    const float width = ui::ButtonWidth(button, ui::ButtonSize::Regular);
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - width - ImGui::GetStyle().ItemSpacing.x);
    const bool edited = ImGui::InputText(id, path, size);
    ImGui::SameLine();
    browse = ui::SecondaryButton(button, true, nullptr, ui::ButtonSize::Regular);
    return edited;
}

void Hint(const char* text) {
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(cyxwiz::ui::CurrentTokens().text_dim, "%s", text);
}

void Section(const char* title) {
    ImGui::Spacing();
    ImGui::Spacing();
    ImGui::TextUnformatted(title);
    ImGui::Spacing();
}

}  // namespace

void DataConvertDialog::RenderSourceTab() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::Spacing();
    bool browse = false;
    if (PathRow("Input", "##input_path", input_path_, sizeof(input_path_), "Browse...", browse)) has_changes_ = true;
    if (browse && BrowseDataInput(input_path_, sizeof(input_path_))) has_changes_ = true;

    ImGui::Spacing();
    Field("Format");
    ImGui::SetNextItemWidth(200.0f);
    if (RenderDataConvertFormatCombo("##input_format", input_format_, dc::Direction::Input, dc::kBuildFeatures))
        has_changes_ = true;
    Hint("Auto detects it from the extension.");

    const auto effective_format = dc::Resolve(input_format_,
        std::filesystem::path(input_path_).extension().string());
    ImGui::PushTextWrapPos(0.0f);
    if (effective_format == dc::Format::Excel) {
        Section("Worksheet");
        if (!dc::Available(effective_format, dc::Direction::Input, dc::kBuildFeatures))
            ImGui::TextColored(t.warning, "XLSX is unavailable in this build (OpenXLSX is required).");
        ImGui::TextColored(t.text_dim, "%s", dc::kXlsxRestrictions);
        ImGui::BeginDisabled(!dc::kBuildFeatures.xlsx);
        Field("Worksheet");
        ImGui::SetNextItemWidth(200.0f);
        if (ImGui::InputTextWithHint("##worksheet", "the first one", excel_sheet_, sizeof(excel_sheet_)))
            has_changes_ = true;
        Field("Start column");
        ImGui::SetNextItemWidth(80.0f);
        if (ImGui::InputText("##start_column", excel_start_column_, sizeof(excel_start_column_))) has_changes_ = true;
        Hint("A to XFD, for example B or AA");
        ImGui::TextColored(t.text_dim, "Reads from this column to the worksheet's last column. Skip rows is under "
                                       "Options; the first remaining row is the header when that is on.");
        ImGui::EndDisabled();
    }
    if (effective_format == dc::Format::Text) {
        ImGui::Spacing();
        ImGui::TextColored(t.warning, "Plain Text produces one column named 'text'.");
        ImGui::TextColored(t.text_dim, "For a semicolon-delimited .txt table, pick CSV here and set the delimiter "
                                       "to semicolon under Options; the extension does not need to change.");
    }
    ImGui::PopTextWrapPos();
}

void DataConvertDialog::RenderOptionsTab() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const auto input = dc::Resolve(input_format_, std::filesystem::path(input_path_).extension().string());
    const bool delimited_input = input == dc::Format::Csv || input == dc::Format::Tsv;
    const bool excel_input = input == dc::Format::Excel;

    Section("Reading the input");
    if (!delimited_input) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "Delimiter settings apply only to CSV and TSV; the header also applies to "
                                       "XLSX. Pick CSV for comma-, semicolon- or pipe-delimited data, including a "
                                       ".txt file.");
        ImGui::PopTextWrapPos();
        ImGui::Spacing();
    }

    ImGui::BeginDisabled(!delimited_input);
    Field("Delimiter");
    if (ImGui::Checkbox("Detect it##auto_delimiter", &auto_detect_delimiter_)) has_changes_ = true;
    ImGui::SameLine();
    ImGui::BeginDisabled(auto_detect_delimiter_);
    ImGui::SetNextItemWidth(60.0f);
    if (ImGui::InputText("##delimiter", delimiter_, sizeof(delimiter_))) has_changes_ = true;
    ImGui::EndDisabled();
    Hint(auto_detect_delimiter_ ? "comma, tab, semicolon or pipe, when the preview or conversion runs"
                                : "comma for CSV, tab for TSV");

    Field("Decimal separator");
    ImGui::SetNextItemWidth(120.0f);
    const char* decimal_separators[] = {"Dot (.)", "Comma (,)"};
    int decimal_index = decimal_point_ == ',' ? 1 : 0;
    if (ImGui::Combo("##data_convert_decimal", &decimal_index, decimal_separators, 2)) {
        decimal_point_ = decimal_index == 1 ? ',' : '.';
        has_changes_ = true;
    }
    Hint("in numbers");
    ImGui::EndDisabled();

    ImGui::BeginDisabled(!delimited_input && !excel_input);
    Field("Header");
    if (ImGui::Checkbox("The first row read holds the column names", &has_header_)) has_changes_ = true;
    ImGui::EndDisabled();
    ImGui::BeginDisabled(!delimited_input);
    Field("Line breaks");
    if (ImGui::Checkbox("Allow them inside quoted values", &allow_newlines_in_values_)) has_changes_ = true;
    Hint("for text columns with line breaks");
    ImGui::EndDisabled();

    ImGui::BeginDisabled(!delimited_input && !excel_input && input != dc::Format::Text);
    Field("Skip rows");
    ImGui::SetNextItemWidth(120.0f);
    if (ImGui::InputInt("##skip_rows", &skip_rows_)) {
        if (skip_rows_ < 0) skip_rows_ = 0;
        has_changes_ = true;
    }
    ImGui::EndDisabled();

    Section("Writing Parquet");
    const auto output = dc::Resolve(output_format_, std::filesystem::path(output_path_).extension().string());
    if (output != dc::Format::Parquet)
        ImGui::TextColored(t.text_dim, "Applies when the output is Parquet.");
    ImGui::BeginDisabled(output != dc::Format::Parquet);
    const char* compressions[] = {"None", "Snappy", "Gzip", "Zstd", "Brotli"};
    Field("Compression");
    ImGui::SetNextItemWidth(140.0f);
    if (ImGui::Combo("##compression", &compression_, compressions, 5)) has_changes_ = true;
    Field("Row group size");
    ImGui::SetNextItemWidth(140.0f);
    if (ImGui::InputInt("##row_group_size", &row_group_size_)) {
        if (row_group_size_ < 1) row_group_size_ = 1;
        has_changes_ = true;
    }
    Hint("rows");
    ImGui::EndDisabled();
}

void DataConvertDialog::RenderOutputTab() {
    ImGui::Spacing();
    bool browse = false;
    if (PathRow("Output", "##output_path", output_path_, sizeof(output_path_), "Save as...", browse))
        has_changes_ = true;
    if (browse && BrowseDataOutput(output_path_, sizeof(output_path_), output_format_)) has_changes_ = true;
    if (cyxwiz::ui::LinkButton("Use the input's name with this format's extension", input_path_[0] != '\0')) {
        std::filesystem::path in(input_path_);
        in.replace_extension(DataFormatExtension(output_format_));
        CopyToBuffer(output_path_, sizeof(output_path_), in.string());
        has_changes_ = true;
    }

    ImGui::Spacing();
    Field("Format");
    ImGui::SetNextItemWidth(200.0f);
    if (RenderDataConvertFormatCombo("##output_format", output_format_, dc::Direction::Output, dc::kBuildFeatures)) {
        if (!output_format_.empty() && output_format_ != "auto" && output_path_[0] != '\0') {
            std::filesystem::path out(output_path_);
            out.replace_extension(DataFormatExtension(output_format_));
            CopyToBuffer(output_path_, sizeof(output_path_), out.string());
        }
        has_changes_ = true;
    }
    if (!output_format_.empty() && output_format_ != "auto" && output_path_[0] != '\0' &&
        !DataFormatExtensionMatches(std::filesystem::path(output_path_), output_format_)) {
        ImGui::TextColored(cyxwiz::ui::CurrentTokens().warning,
                           "The file's extension does not match the format: expected %s.",
                           DataFormatExtension(output_format_));
    }

    ImGui::Spacing();
    Field("When writing");
    if (ImGui::Checkbox("Overwrite an existing file", &overwrite_)) has_changes_ = true;
    ImGui::SetCursorPosX(kFieldLabel);
    if (ImGui::Checkbox("Create missing folders", &create_parent_dirs_)) has_changes_ = true;
    ImGui::SetCursorPosX(kFieldLabel);
    if (ImGui::Checkbox("Write a conversion manifest beside it", &write_manifest_)) has_changes_ = true;
}

void DataConvertDialog::RenderPreviewTab() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::Spacing();
    if (cyxwiz::ui::SecondaryButton("Preview schema", !IsBusy(), "Wait for it to finish", cyxwiz::ui::ButtonSize::Regular))
        PreviewInput();
    if (preview_loading_) {
        Hint("reading the input in the background");
        float progress = 0.0f;
        if (const auto task = cyxwiz::AsyncTaskManager::Instance().GetTask(preview_task_id_))
            progress = task->GetProgress();
        ImGui::ProgressBar(progress, ImVec2(-1.0f, 0.0f), "Reading the input");
    } else {
        Hint("reads the input with the types Arrow infers");
    }

    ImGui::Spacing();
    if (!preview_.ok) {
        if (!preview_.error.empty()) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(t.error, "%s", preview_.error.c_str());
            ImGui::PopTextWrapPos();
        }
        return;
    }

    ImGui::TextColored(t.text_dim, "%s rows, %s columns",
                       cyxwiz::data_input_view::FormatCount(preview_.rows).c_str(),
                       cyxwiz::data_input_view::FormatCount(preview_.columns).c_str());
    if (ImGui::BeginTable("DataConvertSchema", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_Resizable)) {
        ImGui::TableSetupColumn("Column");
        ImGui::TableSetupColumn("Type");
        ImGui::TableSetupColumn("Can be missing");
        ImGui::TableHeadersRow();
        for (const auto& column : preview_.schema) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            if (column.name.empty()) ImGui::TextColored(t.text_dim, "(unnamed)");
            else ImGui::TextUnformatted(column.name.c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::TextUnformatted(column.type.c_str());
            ImGui::TableSetColumnIndex(2);
            ImGui::TextUnformatted(column.nullable ? "yes" : "no");
        }
        ImGui::EndTable();
    }

    if (!preview_.sample_rows.empty() && !preview_.schema.empty()) {
        Section("Sample rows");
        if (ImGui::BeginTable("DataConvertSampleRows", static_cast<int>(preview_.schema.size()),
                              ImGuiTableFlags_RowBg | ImGuiTableFlags_Resizable | ImGuiTableFlags_ScrollX)) {
            for (const auto& column : preview_.schema)
                ImGui::TableSetupColumn(column.name.empty() ? "(unnamed)" : column.name.c_str());
            ImGui::TableHeadersRow();
            for (const auto& row : preview_.sample_rows) {
                ImGui::TableNextRow();
                for (int column = 0; column < static_cast<int>(preview_.schema.size()); ++column) {
                    ImGui::TableSetColumnIndex(column);
                    ImGui::TextUnformatted(column < static_cast<int>(row.size()) ? row[static_cast<size_t>(column)].c_str()
                                                                                 : "");
                }
            }
            ImGui::EndTable();
        }
    }
}

void DataConvertDialog::RenderRunTab() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "Runs once the source and output are set. Nodes after this one read the file "
                                   "it writes. Once queued, the write finishes even if this dialog closes.");
    ImGui::PopTextWrapPos();
    ImGui::Spacing();

    const bool ready = input_path_[0] != '\0' && output_path_[0] != '\0';
    if (cyxwiz::ui::PrimaryButton("Run conversion", !IsBusy() && ready,
                                  IsBusy() ? "A preview or conversion is running" : "Set the input and output files"))
        RunConversion();
    if (conversion_state_) {
        float progress = 0.0f;
        if (const auto task = cyxwiz::AsyncTaskManager::Instance().GetTask(conversion_task_id_))
            progress = task->GetProgress();
        ImGui::ProgressBar(progress, ImVec2(-1.0f, 0.0f), "Converting");
    }

    if (!last_result_.ok) return;
    ImGui::Spacing();
    const std::string output_path = last_result_.output_path.empty() ? std::string(output_path_)
                                                                     : last_result_.output_path;
    ImGui::PushTextWrapPos(0.0f);
    Field("Output");
    ImGui::TextUnformatted(output_path.c_str());
    Field("Rows written");
    ImGui::TextUnformatted(cyxwiz::data_input_view::FormatCount(last_result_.rows_written).c_str());
    Field("Columns");
    ImGui::TextUnformatted(cyxwiz::data_input_view::FormatCount(last_result_.columns).c_str());
    Field("Size");
    ImGui::TextUnformatted(
        cyxwiz::data_input_view::FormatSize(static_cast<uint64_t>(last_result_.bytes_written)).c_str());
    if (!last_result_.manifest_path.empty()) {
        Field("Manifest");
        ImGui::TextUnformatted(last_result_.manifest_path.c_str());
    }
    ImGui::PopTextWrapPos();
}

void DataConvertDialog::RenderLogsTab() {
    ImGui::Spacing();
    if (cyxwiz::ui::SecondaryButton("Clear", !log_lines_.empty(), "Nothing to clear")) log_lines_.clear();
    Hint("messages from this dialog session");

    ImGui::Spacing();
    if (ImGui::BeginChild("DataConvertLogs", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None,
                          ImGuiWindowFlags_HorizontalScrollbar)) {
        if (log_lines_.empty()) {
            ImGui::TextColored(cyxwiz::ui::CurrentTokens().text_dim, "No conversion messages yet.");
        } else {
            for (const auto& line : log_lines_) ImGui::TextWrapped("%s", line.c_str());
            if (ImGui::GetScrollY() >= ImGui::GetScrollMaxY()) ImGui::SetScrollHereY(1.0f);
        }
    }
    ImGui::EndChild();
}

cyxwiz::DataConvertOptions DataConvertDialog::BuildOptions() const {
    cyxwiz::DataConvertOptions options;
    options.input_path = input_path_;
    options.output_path = output_path_;
    options.input_format = input_format_;
    options.excel_sheet = excel_sheet_;
    options.excel_start_column = excel_start_column_;
    options.output_format = output_format_;
    options.delimiter = delimiter_[0] == '\0' ? ',' : delimiter_[0];
    options.decimal_point = decimal_point_;
    options.auto_detect_delimiter = auto_detect_delimiter_;
    options.has_header = has_header_;
    options.allow_newlines_in_values = allow_newlines_in_values_;
    options.skip_rows = skip_rows_;
    options.parquet_compression = CompressionNameFromIndex(compression_);
    options.row_group_size = row_group_size_;
    options.overwrite = overwrite_;
    options.create_parent_dirs = create_parent_dirs_;
    options.write_manifest = write_manifest_;
    return options;
}

void DataConvertDialog::PreviewInput() {
    if (IsBusy()) return;

    auto state = std::make_shared<PreviewLoadState>();
    const auto options = BuildOptions();
    preview_load_state_ = state;
    preview_loading_ = true;
    preview_ = {};
    SetStatus("Preview queued in the background.", false);

    try {
        preview_task_id_ = cyxwiz::AsyncTaskManager::Instance().Submit(
            cyxwiz::MakeDataConvertPreviewTask(options, state));
    } catch (const std::exception& error) {
        preview_load_state_.reset();
        preview_loading_ = false;
        preview_task_id_ = 0;
        SetStatus(std::string("Could not queue preview: ") + error.what(), true);
        return;
    }
    spdlog::info("DataConvertDialog: queued async preview task {} for '{}'",
                 preview_task_id_, options.input_path);
}

void DataConvertDialog::PollPreviewResult() {
    auto state = preview_load_state_;
    if (!state || !state->done.load()) return;

    preview_ = std::move(state->result);
    preview_load_state_.reset();
    preview_task_id_ = 0;
    preview_loading_ = false;

    if (preview_.ok) {
        std::ostringstream msg;
        msg << "Preview loaded: " << cyxwiz::data_input_view::FormatCount(preview_.rows) << " rows, "
            << cyxwiz::data_input_view::FormatCount(preview_.columns) << " columns.";
        if (auto_detect_delimiter_ && IsDelimitedDataInput(input_format_, input_path_)) {
            msg << " Detected delimiter: "
                << DelimiterLabel(preview_.detected_delimiter) << ".";
        }
        SetStatus(msg.str(), false);
    } else {
        SetStatus(preview_.error.empty()
                      ? "Data Convert preview failed."
                      : preview_.error,
                  true);
    }
}

void DataConvertDialog::CancelPreview() {
    if (preview_task_id_ != 0) {
        cyxwiz::AsyncTaskManager::Instance().Cancel(preview_task_id_);
    }
    preview_load_state_.reset();
    preview_task_id_ = 0;
    preview_loading_ = false;
}

void DataConvertDialog::RunConversion() {
    if (IsBusy()) return;
    const auto options = BuildOptions();
    auto state = std::make_shared<cyxwiz::DataConvertTaskResult>();
    auto task = cyxwiz::MakeDataConvertTask(options, state);
    try {
        conversion_task_id_ = cyxwiz::AsyncTaskManager::Instance().Submit(task);
        last_result_ = {};
        conversion_state_ = state;
        SetStatus("Conversion queued in the background; file writes cannot be cancelled.", false);
    } catch (const std::exception& error) {
        SetStatus(std::string("Could not queue conversion: ") + error.what(), true);
    }
}

void DataConvertDialog::PollConversionResult() {
    auto state = conversion_state_;
    if (!state || !state->done.load()) return;
    last_result_ = std::move(state->result);
    conversion_state_.reset();
    if (last_result_.ok) {
        std::ostringstream msg;
        if (last_result_.skipped_fresh_output) {
            msg << "Conversion skipped: existing output is fresh at "
                << last_result_.output_path << ".";
        } else {
            msg << "Conversion complete: " << cyxwiz::data_input_view::FormatCount(last_result_.rows_written)
                << " rows written to " << last_result_.output_path << ".";
        }
        if (auto_detect_delimiter_ && IsDelimitedDataInput(input_format_, input_path_)) {
            msg << " Detected delimiter: "
                << DelimiterLabel(last_result_.detected_delimiter) << ".";
        }
        SetStatus(msg.str(), false);
        Apply();
    } else {
        SetStatus(last_result_.error, true);
    }
}

void DataConvertDialog::SetStatus(std::string message, bool is_error) {
    status_message_ = std::move(message);
    status_is_error_ = is_error;
    AddLogLine((is_error ? "Error: " : "Info: ") + status_message_);
    has_changes_ = true;
}

void DataConvertDialog::AddLogLine(const std::string& message) {
    if (message.empty()) return;
    log_lines_.push_back(message);
    constexpr size_t kMaxLogLines = 200;
    if (log_lines_.size() > kMaxLogLines) {
        log_lines_.erase(log_lines_.begin(),
                         log_lines_.begin() +
                             static_cast<std::ptrdiff_t>(log_lines_.size() -
                                                         kMaxLogLines));
    }
}

// ==================== DataLoaderDialog ====================

namespace {
void ReadIntParam(const std::map<std::string, std::string>& params,
                  const char* key, int& out) {
    auto it = params.find(key);
    if (it != params.end() && !it->second.empty()) {
        try { out = std::stoi(it->second); } catch (...) {}
    }
}

void ReadFloatParam(const std::map<std::string, std::string>& params,
                    const char* key, float& out) {
    auto it = params.find(key);
    if (it != params.end() && !it->second.empty()) {
        try { out = std::stof(it->second); } catch (...) {}
    }
}

void ReadBoolParam(const std::map<std::string, std::string>& params,
                   const char* key, bool& out) {
    auto it = params.find(key);
    if (it != params.end()) out = (it->second == "true");
}

int BalanceModeIndexFromName(const std::string& value) {
    std::string normalized = LowerAscii(value);
    if (normalized == "weighted sampler") normalized = "weighted_sampler";
    if (normalized == "oversample") return 1;
    if (normalized == "undersample") return 2;
    if (normalized == "weighted_sampler") return 3;
    return 0;
}

const char* BalanceModeName(int index) {
    switch (index) {
        case 1: return "oversample";
        case 2: return "undersample";
        case 3: return "weighted_sampler";
        default: return "none";
    }
}

bool IsPositiveIntegerText(const char* text) {
    if (!text || text[0] == '\0') return false;
    for (const char* c = text; *c != '\0'; ++c) {
        if (!std::isdigit(static_cast<unsigned char>(*c))) return false;
    }
    return true;
}
}

namespace {

std::string GroupDigits(int64_t value) {
    std::string digits = std::to_string(value < 0 ? -value : value);
    for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<size_t>(i), ",");
    return value < 0 ? "-" + digits : digits;
}

// Upstream of `node_id`: the loaded row count of the Data Input and the
// Data Split's train ratio (each -1 when not found).
struct UpstreamData {
    int64_t rows = -1;
    float train_ratio = -1.0f;
    std::string input_name;
};

UpstreamData FindUpstreamData(NodeEditor* editor, int node_id) {
    UpstreamData found;
    if (!editor) return found;
    const auto& nodes = editor->GetNodes();
    const auto& links = editor->GetLinks();
    std::set<int> seen{node_id};
    std::vector<int> frontier{node_id};
    for (size_t i = 0; i < frontier.size(); ++i) {
        for (const auto& link : links) {
            if (link.to_node != frontier[i] || !seen.insert(link.from_node).second) continue;
            const auto it = std::find_if(nodes.begin(), nodes.end(),
                                         [&](const MLNode& n) { return n.id == link.from_node; });
            if (it == nodes.end()) continue;
            const auto param = [&](const char* key) {
                const auto p = it->parameters.find(key);
                return p == it->parameters.end() ? std::string() : p->second;
            };
            if (it->type == NodeType::DataSplit && found.train_ratio < 0.0f) {
                try { found.train_ratio = std::stof(param("train_ratio")); } catch (...) {}
            }
            if (it->type == NodeType::DataInput && found.rows < 0) {
                // The rows of the dataset it loaded, from the registry.
                auto& registry = cyxwiz::DataRegistry::Instance();
                const std::string name = param("dataset_name");
                if (const auto* text = registry.GetTextDatasetEntry(name))
                    found.rows = static_cast<int64_t>(text->num_samples);
                else if (auto arrow = registry.GetArrowDataset(name)) found.rows = arrow->GetNumRows();
                else if (auto parquet = registry.GetParquetBackedDataset(name)) found.rows = parquet->GetNumRows();
                else if (const auto* image = registry.GetImageDatasetEntry(name))
                    found.rows = static_cast<int64_t>(image->num_images);
                else if (const auto audio = registry.CopyAudioDatasetEntry(name))
                    found.rows = static_cast<int64_t>(audio->num_samples);
                found.input_name = it->name;
            }
            frontier.push_back(it->id);
        }
    }
    return found;
}

}  // namespace

DataLoaderDialog::DataLoaderDialog(MLNode* node)
    : NodeConfigDialog("Data Loader", node)
{
    if (node_) {
        ReadIntParam(node_->parameters, "epochs", epochs_);
        ReadIntParam(node_->parameters, "batch_size", batch_size_);
        ReadBoolParam(node_->parameters, "shuffle", shuffle_);
        ReadBoolParam(node_->parameters, "drop_last", drop_last_);
        num_workers_ = cyxwiz::GetDefaultNumWorkers();
        ReadIntParam(node_->parameters, "num_workers", num_workers_);
        ReadIntParam(node_->parameters, "prefetch_factor", prefetch_factor_);
        if (prefetch_factor_ < 0) prefetch_factor_ = 0;
        ReadIntParam(node_->parameters, "log_interval", log_interval_);
        if (log_interval_ < 0) log_interval_ = 0;
        ReadIntParam(node_->parameters, "validation_freq", validation_freq_);
        if (validation_freq_ < 1) validation_freq_ = 1;
        ReadIntParam(node_->parameters, "seed", seed_);
        if (seed_ < 0) seed_ = 0;
        ReadIntParam(node_->parameters, "model_seed", model_seed_);
        ReadIntParam(node_->parameters,
                     cyxwiz::training_contract::kGradientAccumulationStepsKey,
                     grad_accum_steps_);
        grad_accum_steps_ =
            cyxwiz::training_contract::ClampGradientAccumulationSteps(
                grad_accum_steps_);
        ReadBoolParam(node_->parameters, "balance_classes", balance_classes_);
        balance_mode_index_ = BalanceModeIndexFromName(
            ReadStringParamValue(node_->parameters, "balance_mode", "none"));
        if (balance_classes_ && balance_mode_index_ == 0) {
            balance_mode_index_ = 1;
        }
        CopyToBuffer(balance_target_, sizeof(balance_target_),
                     ReadStringParamValue(node_->parameters, "balance_target", "max"));
        if (balance_target_[0] == '\0') {
            CopyToBuffer(balance_target_, sizeof(balance_target_), "max");
        }
        ReadIntParam(node_->parameters, "balance_seed", balance_seed_);
        if (balance_seed_ < 0) balance_seed_ = 0;
        ReadBoolParam(node_->parameters, "pin_memory", pin_memory_requested_);
        ReadBoolParam(node_->parameters, "save_best_checkpoint", save_best_checkpoint_);
        ReadIntParam(node_->parameters, "early_stopping_patience", early_stopping_patience_);
        ReadIntParam(node_->parameters, "keep_resume_checkpoints", keep_resume_checkpoints_);
        keep_resume_checkpoints_ = std::clamp(keep_resume_checkpoints_, 0, 100);
        ReadIntParam(node_->parameters, "resume_checkpoint_every_minutes", resume_checkpoint_every_minutes_);
        resume_checkpoint_every_minutes_ = std::clamp(resume_checkpoint_every_minutes_, 0, 1440);
        CopyToBuffer(checkpoint_dir_, sizeof(checkpoint_dir_),
                     ReadStringParamValue(node_->parameters, "checkpoint_dir"));
        LoadStartFrom(node_->parameters);
    }
    if (node_) generation_tab_.Load(node_->parameters);
}

void DataLoaderDialog::Apply() {
    if (!node_) return;
    node_->parameters["epochs"] = std::to_string(epochs_);
    node_->parameters["batch_size"] = std::to_string(batch_size_);
    node_->parameters["shuffle"] = shuffle_ ? "true" : "false";
    node_->parameters["drop_last"] = drop_last_ ? "true" : "false";
    node_->parameters["num_workers"] = std::to_string(num_workers_);
    node_->parameters["prefetch_factor"] = std::to_string(prefetch_factor_);
    node_->parameters["log_interval"] = std::to_string(log_interval_);
    node_->parameters["validation_freq"] = std::to_string(validation_freq_);
    node_->parameters["seed"] = std::to_string(seed_);
    node_->parameters["model_seed"] = std::to_string(model_seed_);
    node_->parameters[cyxwiz::training_contract::kGradientAccumulationStepsKey] =
        std::to_string(
            cyxwiz::training_contract::ClampGradientAccumulationSteps(
                grad_accum_steps_));
    node_->parameters["balance_classes"] = balance_classes_ ? "true" : "false";
    node_->parameters["balance_mode"] = BalanceModeName(
        balance_classes_ ? balance_mode_index_ : 0);
    node_->parameters["balance_target"] = balance_target_;
    node_->parameters["balance_seed"] = std::to_string(balance_seed_);
    node_->parameters["save_best_checkpoint"] = save_best_checkpoint_ ? "true" : "false";
    node_->parameters["early_stopping_patience"] = std::to_string(early_stopping_patience_);
    node_->parameters["keep_resume_checkpoints"] = std::to_string(keep_resume_checkpoints_);
    node_->parameters["resume_checkpoint_every_minutes"] = std::to_string(resume_checkpoint_every_minutes_);
    node_->parameters["checkpoint_dir"] = checkpoint_dir_;
    // One starting point: the choice keeps its own setting and clears the other.
    if (start_from_ == 1 && initialize_from_checkpoint_[0] != '\0')
        node_->parameters["initialize_from_checkpoint"] = initialize_from_checkpoint_;
    else
        node_->parameters.erase("initialize_from_checkpoint");
    if (start_from_ == 2 && initialize_from_weights_file_[0] != '\0')
        node_->parameters["initialize_from_weights_file"] = initialize_from_weights_file_;
    else
        node_->parameters.erase("initialize_from_weights_file");
    generation_tab_.Store(node_->parameters);
    node_->description = "epochs=" + std::to_string(epochs_) +
                          ", batch=" + std::to_string(batch_size_) +
                          (shuffle_ ? ", shuffled" : ", ordered") +
                          (balance_classes_
                               ? ", balanced=" + std::string(BalanceModeName(balance_mode_index_))
                               : "");
    has_changes_ = false;
}

void DataLoaderDialog::Reset() {
    if (!node_) return;
    node_->parameters = original_params_;
    // Re-initialize local UI state from the restored params so sliders match.
    epochs_ = 10;
    batch_size_ = 32;
    shuffle_ = true;
    drop_last_ = false;
    num_workers_ = cyxwiz::GetDefaultNumWorkers();
    prefetch_factor_ = 2;
    log_interval_ = 10;
    validation_freq_ = 1;
    seed_ = 42;
    model_seed_ = -1;
    grad_accum_steps_ =
        cyxwiz::training_contract::kGradientAccumulationStepsDefault;
    balance_classes_ = false;
    balance_mode_index_ = 0;
    CopyToBuffer(balance_target_, sizeof(balance_target_), "max");
    balance_seed_ = 42;
    pin_memory_requested_ = false;
    save_best_checkpoint_ = true;
    early_stopping_patience_ = 5;
    keep_resume_checkpoints_ = 1;
    resume_checkpoint_every_minutes_ = 15;
    checkpoint_dir_[0] = '\0';
    initialize_from_checkpoint_[0] = '\0';
    initialize_from_weights_file_[0] = '\0';
    start_from_ = 0;
    ReadIntParam(original_params_, "epochs", epochs_);
    ReadIntParam(original_params_, "batch_size", batch_size_);
    ReadBoolParam(original_params_, "shuffle", shuffle_);
    ReadBoolParam(original_params_, "drop_last", drop_last_);
    ReadIntParam(original_params_, "num_workers", num_workers_);
    ReadIntParam(original_params_, "prefetch_factor", prefetch_factor_);
    if (prefetch_factor_ < 0) prefetch_factor_ = 0;
    ReadIntParam(original_params_, "log_interval", log_interval_);
    if (log_interval_ < 0) log_interval_ = 0;
    ReadIntParam(original_params_, "validation_freq", validation_freq_);
    if (validation_freq_ < 1) validation_freq_ = 1;
    ReadIntParam(original_params_, "seed", seed_);
    if (seed_ < 0) seed_ = 0;
    ReadIntParam(original_params_, "model_seed", model_seed_);
    ReadIntParam(original_params_,
                 cyxwiz::training_contract::kGradientAccumulationStepsKey,
                 grad_accum_steps_);
    grad_accum_steps_ =
        cyxwiz::training_contract::ClampGradientAccumulationSteps(
            grad_accum_steps_);
    ReadBoolParam(original_params_, "balance_classes", balance_classes_);
    balance_mode_index_ = BalanceModeIndexFromName(
        ReadStringParamValue(original_params_, "balance_mode", "none"));
    if (balance_classes_ && balance_mode_index_ == 0) {
        balance_mode_index_ = 1;
    }
    CopyToBuffer(balance_target_, sizeof(balance_target_),
                 ReadStringParamValue(original_params_, "balance_target", "max"));
    if (balance_target_[0] == '\0') {
        CopyToBuffer(balance_target_, sizeof(balance_target_), "max");
    }
    ReadIntParam(original_params_, "balance_seed", balance_seed_);
    if (balance_seed_ < 0) balance_seed_ = 0;
    ReadBoolParam(original_params_, "pin_memory", pin_memory_requested_);
    ReadBoolParam(original_params_, "save_best_checkpoint", save_best_checkpoint_);
    ReadIntParam(original_params_, "early_stopping_patience", early_stopping_patience_);
    ReadIntParam(original_params_, "keep_resume_checkpoints", keep_resume_checkpoints_);
    keep_resume_checkpoints_ = std::clamp(keep_resume_checkpoints_, 0, 100);
    ReadIntParam(original_params_, "resume_checkpoint_every_minutes", resume_checkpoint_every_minutes_);
    resume_checkpoint_every_minutes_ = std::clamp(resume_checkpoint_every_minutes_, 0, 1440);
    CopyToBuffer(checkpoint_dir_, sizeof(checkpoint_dir_),
                 ReadStringParamValue(original_params_, "checkpoint_dir"));
    LoadStartFrom(original_params_);
    has_changes_ = false;
    generation_tab_.Load(original_params_);
}

// What the worker fills: the weights file read and matched to the graph.
struct DataLoaderDialog::WeightsProbe {
    std::atomic<bool> done{false};
    bool ok = false;
    std::string error;
    std::string file_name;
    cyxwiz::weight_match::Report report;
};

void DataLoaderDialog::LoadStartFrom(const std::map<std::string, std::string>& parameters) {
    CopyToBuffer(initialize_from_checkpoint_, sizeof(initialize_from_checkpoint_),
                 ReadStringParamValue(parameters, "initialize_from_checkpoint"));
    CopyToBuffer(initialize_from_weights_file_, sizeof(initialize_from_weights_file_),
                 ReadStringParamValue(parameters, "initialize_from_weights_file"));
    start_from_ = initialize_from_weights_file_[0] != '\0' ? 2 : initialize_from_checkpoint_[0] != '\0' ? 1 : 0;
    weights_probe_key_.clear();
    weights_view_ready_ = false;
    weights_error_.clear();
}

// Start from: one choice, so a run cannot ask for a checkpoint and a file at once.
void DataLoaderDialog::RenderStartFrom() {
    static const char* const kChoices[] = {"Random weights", "A checkpoint of an earlier run", "A weights file"};
    Field("Start from");
    ImGui::SetNextItemWidth(320);
    if (ImGui::Combo("##start_from", &start_from_, kChoices, 3)) has_changes_ = true;
    const float browse = cyxwiz::ui::ButtonWidth("Browse...", cyxwiz::ui::ButtonSize::Regular);
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const char* hint = "Every layer starts from random weights.";
    bool committed = false;
    if (start_from_ == 1) {
        Field("Checkpoint");
        ImGui::SetNextItemWidth(-(browse + spacing));
        if (ImGui::InputText("##initialize_from_checkpoint", initialize_from_checkpoint_,
                             sizeof(initialize_from_checkpoint_)))
            has_changes_ = true;
        ImGui::SameLine();
        if (cyxwiz::ui::SecondaryButton("Browse...##checkpoint", true, nullptr, cyxwiz::ui::ButtonSize::Regular)) {
            // Start in the project's checkpoints folder when nothing is chosen yet.
            std::string start = initialize_from_checkpoint_;
            if (start.empty()) {
                const std::string& root = cyxwiz::ProjectManager::Instance().GetProjectRoot();
                if (!root.empty()) start = (std::filesystem::path(root) / "checkpoints").string();
            }
            if (auto picked = cyxwiz::FileDialogs::SelectFolder("Choose a checkpoint or run folder (.../train-<id>)",
                                                                start.empty() ? nullptr : start.c_str())) {
                CopyToBuffer(initialize_from_checkpoint_, sizeof(initialize_from_checkpoint_), *picked);
                has_changes_ = true;
            }
        }
        hint = "A checkpoint folder from an earlier run (e.g. .../train-<id>/best-0007), or the run's folder (its best). Its weights are this model's "
               "starting point and every layer keeps training on this data. Optimizer, schedule, epochs and seed "
               "start fresh. Layer names, shapes and the tokenizer must match.";
    } else if (start_from_ == 2) {
        Field("Weights file");
        ImGui::SetNextItemWidth(-(browse + spacing));
        if (ImGui::InputText("##initialize_from_weights_file", initialize_from_weights_file_,
                             sizeof(initialize_from_weights_file_)))
            has_changes_ = true;
        committed = ImGui::IsItemDeactivatedAfterEdit();
        ImGui::SameLine();
        if (cyxwiz::ui::SecondaryButton("Browse...", true, nullptr, cyxwiz::ui::ButtonSize::Regular)) {
            if (auto picked = cyxwiz::FileDialogs::OpenFile(
                    "Choose a weights file", {{"Weight files", "pth,pt,safetensors"}, {"All Files", "*"}},
                    initialize_from_weights_file_[0] == '\0' ? nullptr : initialize_from_weights_file_)) {
                CopyToBuffer(initialize_from_weights_file_, sizeof(initialize_from_weights_file_), *picked);
                has_changes_ = true;
                committed = true;
            }
        }
        hint = "A PyTorch state-dict (.pth, .pt) or a .safetensors file. A layer takes the entries named after its "
               "node (node conv1 takes conv1.weight). The file is only read, never run. Optimizer, schedule, epochs "
               "and seed start fresh.";
        RenderWeightsCard(committed);
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("%s", hint);
    ImGui::PopTextWrapPos();
    if (start_from_ == 2 && weights_report_open_ && weights_view_ready_) RenderWeightsReport();
}

// "What the file gives this graph": read and matched off the UI thread
// whenever the file or the compiled graph changes.
void DataLoaderDialog::RenderWeightsCard(bool path_committed) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    namespace fs = std::filesystem;
    const cyxwiz::LiveGraphCompile* live = node_editor_ ? node_editor_->GetLiveCompile() : nullptr;
    const bool has_path = initialize_from_weights_file_[0] != '\0';
    const bool compiled = live && live->ParametersCounted() && !live->WeightSlots().empty();

    // The path as the run resolves it (relative to the project).
    std::string resolved = initialize_from_weights_file_;
    if (has_path && !fs::path(resolved).is_absolute()) {
        const std::string& root = cyxwiz::ProjectManager::Instance().GetProjectRoot();
        if (!root.empty()) resolved = (fs::path(root) / resolved).lexically_normal().string();
    }
    // The file as it is now (size and write time) and the compile it is matched to.
    std::string key = resolved + "|" + std::to_string(live ? live->ResultSerial() : 0);
    if (has_path) {
        std::error_code ec;
        const auto size = fs::file_size(resolved, ec);
        const auto written = ec ? fs::file_time_type{} : fs::last_write_time(resolved, ec);
        if (!ec) key += "|" + std::to_string(size) + "|" + std::to_string(static_cast<long long>(written.time_since_epoch().count()));
    }
    const bool typing = ImGui::IsAnyItemActive() && !path_committed;
    if (has_path && compiled && key != weights_probe_key_ && !typing && (!weights_probe_ || weights_probe_->done)) {
        weights_probe_key_ = key;
        weights_view_ready_ = false;
        weights_error_.clear();
        auto probe = std::make_shared<WeightsProbe>();
        probe->file_name = fs::path(resolved).filename().string();
        weights_probe_ = probe;
        std::thread([probe, resolved, slots = live->WeightSlots()] {
            cyxwiz::weight_file::WeightFile file;
            // Names, shapes and types only: the card needs the words, not the values.
            probe->ok = cyxwiz::weight_file::Read(resolved, file, probe->error, false);
            if (probe->ok) {
                probe->report = cyxwiz::weight_match::Match(file, slots);
                probe->report.tensors.clear();
            }
            probe->done = true;
        }).detach();
    }
    if (weights_probe_ && weights_probe_->done && !weights_view_ready_ && weights_error_.empty()) {
        if (weights_probe_->ok) {
            weights_view_ = cyxwiz::BuildWeightReportView(weights_probe_->report, weights_probe_->file_name);
            weights_view_ready_ = true;
            if (weights_view_.loaded == 0)
                weights_error_ = "No layer of this graph matches the file, so a run would stop. A layer takes the "
                                 "entries named after its node.";
        } else {
            weights_error_ = weights_probe_->error;
        }
    }

    ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_panel);
    if (ImGui::BeginChild("##weights_card", ImVec2(0, 0),
                          ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding)) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "What the file gives this graph");
        if (!has_path) {
            ImGui::TextColored(t.text_dim, "Choose a file to see which layers take their weights.");
        } else if (!compiled) {
            ImGui::TextColored(t.text_dim, "The match is shown once the graph compiles (it is still compiling, has an "
                                           "error, or has no layer with weights).");
        } else if (weights_probe_ && !weights_probe_->done) {
            ImGui::TextColored(t.running, "Reading the file...");
        } else {
            if (weights_view_ready_) {
                ImGui::TextColored(t.text_dim, "%s", weights_view_.file_line.c_str());
                if (weights_view_.loaded > 0) {
                    ImGui::TextColored(t.success, ICON_FA_CIRCLE_CHECK);
                    ImGui::SameLine();
                    ImGui::TextUnformatted(weights_view_.loaded_line.c_str());
                }
                for (const auto& line : weights_view_.fresh_lines) {
                    ImGui::TextColored(t.warning, ICON_FA_TRIANGLE_EXCLAMATION);
                    ImGui::SameLine();
                    ImGui::TextUnformatted(line.c_str());
                }
                if (!weights_view_.unused_line.empty())
                    ImGui::TextColored(t.text_dim, "%s", weights_view_.unused_line.c_str());
            }
            if (!weights_error_.empty()) {
                ImGui::TextColored(t.caution, ICON_FA_TRIANGLE_EXCLAMATION);
                ImGui::SameLine();
                ImGui::TextUnformatted(weights_error_.c_str());
            }
            if (weights_view_ready_ &&
                cyxwiz::ui::LinkButton(weights_report_open_ ? "Hide the match report" : "Match report"))
                weights_report_open_ = !weights_report_open_;
        }
        ImGui::PopTextWrapPos();
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();
}

// One row per layer of the graph, and the file's entries no layer took.
void DataLoaderDialog::RenderWeightsReport() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::Spacing();
    const struct { const char* label; size_t count; } chips[] = {
        {"All layers", weights_view_.layers}, {"Loaded", weights_view_.loaded},
        {"Starts fresh", weights_view_.fresh}, {"In the file only", weights_view_.file_only}};
    for (int i = 0; i < 4; ++i) {
        if (i) ImGui::SameLine();
        const std::string count = std::to_string(chips[i].count);
        const std::string id = std::string("##weights_filter_") + std::to_string(i);
        if (cyxwiz::ui::FilterChip(id.c_str(), chips[i].label, count.c_str(), weights_report_filter_ == i))
            weights_report_filter_ = i;
    }
    const ImGuiTableFlags flags = ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg;
    const float height = std::max(160.0f, ImGui::GetContentRegionAvail().y - ImGui::GetTextLineHeightWithSpacing() * 3.0f);
    if (ImGui::BeginTable("##weights_report", 5, flags, ImVec2(0, height))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Node", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("Layer", ImGuiTableColumnFlags_WidthStretch, 1.3f);
        ImGui::TableSetupColumn("Entries in the file", ImGuiTableColumnFlags_WidthStretch, 3.0f);
        ImGui::TableSetupColumn("Shape in the graph", ImGuiTableColumnFlags_WidthStretch, 1.4f);
        ImGui::TableSetupColumn("Result", ImGuiTableColumnFlags_WidthStretch, 2.6f);
        ImGui::TableHeadersRow();
        for (const auto& row : weights_view_.rows) {
            if (!cyxwiz::WeightReportRowShown(row, weights_report_filter_)) continue;
            ImGui::TableNextRow();
            const auto cell = [](const std::string& text) {
                ImGui::TableNextColumn();
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextUnformatted(text.c_str());
                ImGui::PopTextWrapPos();
            };
            cell(row.node);
            cell(row.layer);
            cell(row.entries);
            cell(row.shapes);
            ImGui::TableNextColumn();
            const ImVec4 colour = row.kind == cyxwiz::WeightReportRow::Kind::Loaded
                                      ? t.success
                                      : row.kind == cyxwiz::WeightReportRow::Kind::Fresh ? t.warning : t.text_dim;
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(colour, "%s", row.result.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::EndTable();
    }
    ImGui::TextColored(t.text_dim, "Convolution kernels are stored [out, in, h, w] in a PyTorch file and [h, w, in, out] "
                                   "here; the loader turns them.");
}

void DataLoaderDialog::RenderContent() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    // Six headed sections in one scroll became five tabs (board 5); every
    // field stays.
    if (!ImGui::BeginTabBar("##data_loader_tabs")) return;
    if (ImGui::BeginTabItem("Training")) {
        ImGui::Spacing();
        Field("Epochs");
        ImGui::SetNextItemWidth(120);
        if (ImGui::InputInt("##epochs", &epochs_)) {
            epochs_ = std::clamp(epochs_, 1, 100000);
            has_changes_ = true;
        }
        Field("Validate every");
        ImGui::SetNextItemWidth(120);
        if (ImGui::InputInt("##validation_freq", &validation_freq_)) {
            validation_freq_ = std::clamp(validation_freq_, 1, 100000);
            has_changes_ = true;
        }
        ImGui::SameLine();
        ImGui::TextDisabled("epoch (the last one always validates)");
        Field("Batch size");
        ImGui::SetNextItemWidth(120);
        if (ImGui::InputInt("##batch_size", &batch_size_)) {
            batch_size_ = std::clamp(batch_size_, 1, 100000);
            has_changes_ = true;
        }
        // Batches per epoch from the graph's data: the Data Input's rows times
        // the Data Split's train share.
        const auto upstream = node_ ? FindUpstreamData(node_editor_, node_->id) : UpstreamData{};
        if (upstream.rows > 0) {
            const double train = static_cast<double>(upstream.rows) *
                                 (upstream.train_ratio > 0.0f ? upstream.train_ratio : 0.8);
            const double batches = drop_last_ ? std::floor(train / batch_size_) : std::ceil(train / batch_size_);
            ImGui::SameLine();
            ImGui::TextColored(t.text_dim, "about %s batches per epoch",
                               GroupDigits(static_cast<int64_t>(batches)).c_str());
        }
        Field("Seed");
        ImGui::SetNextItemWidth(120);
        if (ImGui::InputInt("##dataloader_seed", &seed_)) {
            if (seed_ < 0) seed_ = 0;
            has_changes_ = true;
        }
        ImGui::SameLine();
        ImGui::TextDisabled("batch order, balancing, augmentation");
        Field("Model seed");
        ImGui::SetNextItemWidth(120);
        if (ImGui::InputInt("##model_rng_seed", &model_seed_)) has_changes_ = true;
        ImGui::SameLine();
        ImGui::TextDisabled("weights and dropout; -1 draws one and records it");
        if (model_seed_ < -1) ImGui::TextColored(t.error, "The model seed must be -1 or nonnegative.");
        if (ImGui::Checkbox("Shuffle every epoch", &shuffle_)) has_changes_ = true;
        if (ImGui::Checkbox("Drop the last short batch", &drop_last_)) has_changes_ = true;
        ImGui::Spacing();
        ImGui::TextColored(t.text_faint, "Generation previews have their own tab; logging, workers and pin memory are under Advanced.");
        ImGui::EndTabItem();
    }
    if (ImGui::BeginTabItem("Batches")) {
        ImGui::Spacing();
        Field("Accumulate gradients");
        ImGui::SetNextItemWidth(120);
        if (ImGui::InputInt("##grad_accum_steps", &grad_accum_steps_)) {
            grad_accum_steps_ = cyxwiz::training_contract::ClampGradientAccumulationSteps(grad_accum_steps_);
            has_changes_ = true;
        }
        ImGui::SameLine();
        ImGui::TextDisabled("batches per optimizer step (one more at each epoch's end)");
        Field("Prefetch");
        ImGui::SetNextItemWidth(120);
        if (ImGui::InputInt("##prefetch_factor", &prefetch_factor_)) {
            prefetch_factor_ = std::clamp(prefetch_factor_, 0, 64);
            has_changes_ = true;
        }
        ImGui::SameLine();
        ImGui::TextDisabled(prefetch_factor_ > 0 ? "batches queued ahead (Arrow / Parquet batchers)"
                                                 : "0 = no queue ahead");
        ImGui::EndTabItem();
    }
    if (ImGui::BeginTabItem("Balance")) {
        ImGui::Spacing();
        if (ImGui::Checkbox("Balance training classes", &balance_classes_)) {
            if (balance_classes_ && balance_mode_index_ == 0) balance_mode_index_ = 1;
            if (!balance_classes_) balance_mode_index_ = 0;
            has_changes_ = true;
        }
        ImGui::TextDisabled("Training batches only; validation and test keep their distribution.");
        const char* balance_modes[] = {"None", "Oversample minority", "Undersample majority", "Weighted sampler"};
        ImGui::BeginDisabled(!balance_classes_);
        Field("Mode");
        ImGui::SetNextItemWidth(200);
        if (ImGui::Combo("##balance_mode", &balance_mode_index_, balance_modes, IM_ARRAYSIZE(balance_modes))) {
            if (balance_mode_index_ == 0) balance_classes_ = false;
            has_changes_ = true;
        }
        const char* balance_targets[] = {"max", "median", "min", "custom number"};
        int target_index = 0;
        if (std::strcmp(balance_target_, "median") == 0) target_index = 1;
        else if (std::strcmp(balance_target_, "min") == 0) target_index = 2;
        else if (IsPositiveIntegerText(balance_target_)) target_index = 3;
        Field("Target per class");
        ImGui::SetNextItemWidth(200);
        if (ImGui::Combo("##balance_target_mode", &target_index, balance_targets, IM_ARRAYSIZE(balance_targets))) {
            if (target_index == 0) CopyToBuffer(balance_target_, sizeof(balance_target_), "max");
            else if (target_index == 1) CopyToBuffer(balance_target_, sizeof(balance_target_), "median");
            else if (target_index == 2) CopyToBuffer(balance_target_, sizeof(balance_target_), "min");
            else if (!IsPositiveIntegerText(balance_target_))
                CopyToBuffer(balance_target_, sizeof(balance_target_), "1");
            has_changes_ = true;
        }
        if (target_index == 3) {
            int target_count = 1;
            try { target_count = std::max(1, std::stoi(balance_target_)); } catch (...) { target_count = 1; }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(110);
            if (ImGui::InputInt("##balance_target_count", &target_count)) {
                if (target_count < 1) target_count = 1;
                CopyToBuffer(balance_target_, sizeof(balance_target_), std::to_string(target_count));
                has_changes_ = true;
            }
        }
        Field("Balance seed");
        ImGui::SetNextItemWidth(120);
        if (ImGui::InputInt("##balance_seed", &balance_seed_)) {
            if (balance_seed_ < 0) balance_seed_ = 0;
            has_changes_ = true;
        }
        ImGui::EndDisabled();
        ImGui::EndTabItem();
    }
    if (ImGui::BeginTabItem("Checkpoints")) {
        ImGui::Spacing();
        if (ImGui::Checkbox("Save the best validation checkpoint", &save_best_checkpoint_)) has_changes_ = true;
        ImGui::TextDisabled("Saved whenever the validation loss improves.");
        Field("Early stop patience");
        ImGui::SetNextItemWidth(120);
        if (ImGui::InputInt("##early_stopping_patience", &early_stopping_patience_)) {
            early_stopping_patience_ = std::clamp(early_stopping_patience_, 0, 100000);
            has_changes_ = true;
        }
        ImGui::SameLine();
        ImGui::TextDisabled("validation checks without improvement; 0 = off");
        Field("Keep resume checkpoints");
        if (cyxwiz::ui::NumberField("##keep_resume_checkpoints", &keep_resume_checkpoints_, 0, 100, 1, 60.0f,
                            "Resume checkpoints the run keeps in its folder"))
            has_changes_ = true;
        ImGui::SameLine();
        ImGui::TextDisabled("saved at each epoch end; Train > Resume a run... continues one; 0 = none");
        Field("Checkpoint every (minutes)");
        ImGui::BeginDisabled(keep_resume_checkpoints_ == 0);
        if (cyxwiz::ui::NumberField("##resume_checkpoint_every_minutes", &resume_checkpoint_every_minutes_, 0, 1440, 5, 60.0f,
                            "Minutes between two resume checkpoints inside an epoch"))
            has_changes_ = true;
        ImGui::SameLine();
        ImGui::TextDisabled("inside a long epoch, so a crash costs minutes; 0 = only at epoch ends");
        ImGui::EndDisabled();
        Field("Checkpoint folder");
        ImGui::SetNextItemWidth(-1);
        if (ImGui::InputText("##checkpoint_dir", checkpoint_dir_, sizeof(checkpoint_dir_))) has_changes_ = true;
        ImGui::TextDisabled("Empty uses the project's checkpoints folder (.cyxwiz/checkpoints without a project).");
        RenderStartFrom();
        ImGui::EndTabItem();
    }
    if (ImGui::BeginTabItem("Generation")) {
        ImGui::Spacing();
        // The dataset is read once per dialog: Properties sets the editor after construction.
        if (!generation_dataset_resolved_ && node_editor_ && node_) {
            generation_dataset_ = ResolveGenerationTabDataset(node_editor_, node_->id);
            generation_dataset_resolved_ = true;
        }
        if (generation_tab_.Render(generation_dataset_, node_editor_, node_)) has_changes_ = true;
        ImGui::EndTabItem();
    }
    if (ImGui::BeginTabItem("Advanced")) {
        ImGui::Spacing();
        Field("Worker threads");
        ImGui::SetNextItemWidth(120);
        if (ImGui::InputInt("##num_workers", &num_workers_)) {
            num_workers_ = std::clamp(num_workers_, 0, 64);
            has_changes_ = true;
        }
        ImGui::SameLine();
        ImGui::TextDisabled(num_workers_ > 1 ? "CPU column conversion" : "Inline conversion");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Arrow and Parquet split numeric feature columns across CPU threads.\n"
                              "0 or 1 converts inline. Prefetch can still run in the background.");
        Field("Pin memory");
        ImGui::TextColored(pin_memory_requested_ ? t.warning : t.text_dim, "%s",
                           pin_memory_requested_ ? "not supported on this device (this graph asks for it; ignored)"
                                                 : "not supported on this device");
        Field("Report every");
        ImGui::SetNextItemWidth(120);
        if (ImGui::InputInt("##log_interval", &log_interval_)) {
            log_interval_ = std::clamp(log_interval_, 0, 100000);
            has_changes_ = true;
        }
        ImGui::SameLine();
        ImGui::TextDisabled("batches between loss and metric reads (a NaN loss stops at the next); 0 = first and last");
        ImGui::EndTabItem();
    }
    ImGui::EndTabBar();
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_faint, "This node reads the Data Split's partitions and is the one place batching is "
                                     "set: a batch size on the optimizer is ignored (a warning says so at training "
                                     "start).");
    ImGui::PopTextWrapPos();
}

// ==================== DataSplitDialog ====================

DataSplitDialog::DataSplitDialog(MLNode* node)
    : NodeConfigDialog("Data Split", node)
{
    if (node_) {
        ReadFloatParam(node_->parameters, "train_ratio", train_ratio_);
        ReadFloatParam(node_->parameters, "val_ratio", val_ratio_);
        ReadFloatParam(node_->parameters, "test_ratio", test_ratio_);
        ReadIntParam(node_->parameters, "seed", seed_);
        ReadBoolParam(node_->parameters, "stratified", stratified_);
        ReadBoolParam(node_->parameters, "shuffle", shuffle_);
    }
}

void DataSplitDialog::Apply() {
    if (!node_) return;
    // Guard against all-zero sliders, then normalize to 1.0 if the user drifted.
    float sum = train_ratio_ + val_ratio_ + test_ratio_;
    if (sum <= 0.001f) {
        train_ratio_ = 0.8f;
        val_ratio_ = 0.1f;
        test_ratio_ = 0.1f;
    } else if (std::abs(sum - 1.0f) > 0.01f) {
        train_ratio_ /= sum;
        val_ratio_ /= sum;
        test_ratio_ /= sum;
    }
    node_->parameters["train_ratio"] = std::to_string(train_ratio_);
    node_->parameters["val_ratio"] = std::to_string(val_ratio_);
    node_->parameters["test_ratio"] = std::to_string(test_ratio_);
    node_->parameters["seed"] = std::to_string(seed_);
    node_->parameters["stratified"] = stratified_ ? "true" : "false";
    node_->parameters["shuffle"] = shuffle_ ? "true" : "false";
    char buf[128];
    snprintf(buf, sizeof(buf), "%.0f/%.0f/%.0f",
             train_ratio_ * 100.0f, val_ratio_ * 100.0f, test_ratio_ * 100.0f);
    node_->description = buf;
    resolution_attempted_ = false;
    has_changes_ = false;
}

void DataSplitDialog::Reset() {
    if (!node_) return;
    node_->parameters = original_params_;
    // Re-initialize local UI state from the restored params so sliders match.
    train_ratio_ = 0.8f;
    val_ratio_ = 0.1f;
    test_ratio_ = 0.1f;
    seed_ = 42;
    stratified_ = true;
    shuffle_ = true;
    ReadFloatParam(original_params_, "train_ratio", train_ratio_);
    ReadFloatParam(original_params_, "val_ratio", val_ratio_);
    ReadFloatParam(original_params_, "test_ratio", test_ratio_);
    ReadIntParam(original_params_, "seed", seed_);
    ReadBoolParam(original_params_, "stratified", stratified_);
    ReadBoolParam(original_params_, "shuffle", shuffle_);
    resolution_attempted_ = false;
    has_changes_ = false;
}

void DataSplitDialog::RefreshResolvedManifest() {
    resolution_attempted_ = true;
    resolved_partitions_ = cyxwiz::ResolvedDatasetPartitions{};
    resolution_status_.clear();
    if (!node_editor_) {
        resolution_status_ =
            "Graph context is unavailable. Reopen this dialog from the node Properties panel.";
        return;
    }

    cyxwiz::GraphCompiler compiler;
    auto config = compiler.Compile(
        node_editor_->GetNodes(), node_editor_->GetLinks(), true);
    resolved_partitions_ = std::move(config.dataset_roles);
    if (!resolved_partitions_.train.IsSupplied()) {
        resolution_status_ =
            "No Training Dataset is resolved on the active training path.";
        return;
    }
    resolution_status_ = config.is_valid
        ? "Resolved from the active graph topology."
        : "Partition facts are shown, but the complete graph still has validation errors.";
}

void DataSplitDialog::RenderContent() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const bool legacy_contract = node_ && node_->parameters.count("data_boundary_pin_contract") > 0 &&
                                 node_->parameters.at("data_boundary_pin_contract") == "legacy.v1";
    if (legacy_contract) {
        // Only an old graph shows this.
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.caution, "This graph uses the old Data Boundary v1: its two tensor inputs and six "
                                      "Train / Val / Test outputs stay connected as saved.");
        ImGui::TextDisabled("Migrating turns Data Input -> Data Split -> Data Loader into Dataset v2: duplicate "
                            "label links go and label targets read Data Loader.Labels. It is refused when Val / Test "
                            "canvas branches or an ambiguous boundary would lose meaning.");
        ImGui::PopTextWrapPos();
        if (cyxwiz::ui::SecondaryButton("Migrate graph to Dataset v2", node_editor_ != nullptr,
                                        "Open the dialog from the canvas", cyxwiz::ui::ButtonSize::Small)) {
            const auto result = node_editor_->MigrateLegacyDataBoundary();
            migration_status_ = result.message;
            if (result.success) resolution_attempted_ = false;
        }
        if (!migration_status_.empty()) ImGui::TextWrapped("%s", migration_status_.c_str());
        ImGui::Spacing();
    }

    // The three parts as one bar, with their rows from the graph's data.
    const auto upstream = node_ ? FindUpstreamData(node_editor_, node_->id) : UpstreamData{};
    const float sum = train_ratio_ + val_ratio_ + test_ratio_;
    const float norm = sum > 0.001f ? sum : 1.0f;
    const float parts[3] = {train_ratio_ / norm, val_ratio_ / norm, test_ratio_ / norm};
    const char* names[3] = {"train", "val", "test"};
    const float width = ImGui::GetContentRegionAvail().x;
    const float height = ImGui::GetFrameHeight();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    float x = at.x;
    auto* draw = ImGui::GetWindowDrawList();
    std::string unfitted;  // parts too narrow for their label: listed under the bar
    for (int k = 0; k < 3; ++k) {
        const float w = width * parts[k];
        if (w <= 0.5f) continue;
        draw->AddRectFilled(ImVec2(x, at.y), ImVec2(x + w - 2.0f, at.y + height),
                            ImGui::GetColorU32(cyxwiz::ui::WithAlpha(t.series[k], 0.55f)), 4.0f);
        std::string label = names[k];
        if (k == 0) label += " " + std::to_string(static_cast<int>(std::lround(parts[k] * 100.0f))) + "%";
        if (upstream.rows > 0)
            label += (k == 0 ? " \xC2\xB7 about " : " ") +
                     GroupDigits(static_cast<int64_t>(std::llround(upstream.rows * parts[k])));
        const ImVec2 size = ImGui::CalcTextSize(label.c_str());
        if (size.x + 12.0f < w)
            draw->AddText(ImVec2(x + 6.0f, at.y + (height - size.y) * 0.5f), ImGui::GetColorU32(t.text_bright),
                          label.c_str());
        else
            unfitted += (unfitted.empty() ? "" : "   ") + label;
        x += w;
    }
    ImGui::Dummy(ImVec2(width, height));
    if (!unfitted.empty()) ImGui::TextColored(t.text_dim, "%s", unfitted.c_str());
    ImGui::Spacing();

    bool changed = false;
    Field("Train");
    ImGui::SetNextItemWidth(220);
    if (ImGui::SliderFloat("##train", &train_ratio_, 0.0f, 1.0f, "%.2f")) changed = true;
    Field("Validation");
    ImGui::SetNextItemWidth(220);
    if (ImGui::SliderFloat("##val", &val_ratio_, 0.0f, 1.0f, "%.2f")) changed = true;
    Field("Test");
    ImGui::SetNextItemWidth(220);
    if (ImGui::SliderFloat("##test", &test_ratio_, 0.0f, 1.0f, "%.2f")) changed = true;
    if (changed) has_changes_ = true;
    if (std::abs(sum - 1.0f) > 0.01f)
        ImGui::TextColored(t.warning, "Sum %.2f (Apply scales the three to 1.00)", sum);
    else
        ImGui::TextColored(t.text_dim, "Sum %.2f", sum);

    Field("Seed");
    ImGui::SetNextItemWidth(120);
    if (ImGui::InputInt("##seed", &seed_)) has_changes_ = true;
    ImGui::SameLine();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextDisabled("Sets the shuffle order before splitting.");
    ImGui::PopTextWrapPos();
    if (ImGui::Checkbox("Shuffle the rows before splitting them (seeded)", &shuffle_)) has_changes_ = true;
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Shuffle the rows before splitting them into training, validation and test (seeded).\n"
                          "Off: the rows are cut in file order. Time series are always cut in time order.\n"
                          "The Data Loader's Shuffle orders the batches; it does not change the split.");
    if (ImGui::Checkbox("Stratified: keep each class's share in every part (not for text sequences)", &stratified_)) has_changes_ = true;

    ImGui::Spacing();
    if (!resolution_attempted_) RefreshResolvedManifest();
    const auto& partitions = resolved_partitions_;
    if (partitions.train.IsSupplied()) {
        ImGui::TextColored(t.text_dim, "From the graph:");
        ImGui::SameLine();
        std::string from = partitions.train.dataset_name;
        if (upstream.rows > 0) from += ", " + GroupDigits(upstream.rows) + " samples";
        ImGui::TextUnformatted(from.c_str());
    } else {
        ImGui::TextColored(t.warning, "%s", resolution_status_.c_str());
    }
    ImGui::SameLine();
    if (cyxwiz::ui::LinkButton("Refresh from graph")) RefreshResolvedManifest();

    if (partitions.train.IsSupplied() && ImGui::TreeNodeEx("Details (the resolved manifest)")) {
        const auto& manifest = partitions.manifest;
        const auto rows_text = [](int64_t rows) {
            return rows >= 0 ? GroupDigits(rows) : std::string("resolved at batching");
        };
        const auto short_id = [](const std::string& value) {
            return value.empty() ? std::string("unavailable") : value.substr(0, std::min<size_t>(12, value.size()));
        };
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextDisabled("%s", resolution_status_.c_str());
        ImGui::Text("Train: %s, external, %s rows", partitions.train.dataset_name.c_str(),
                    rows_text(manifest.train_rows).c_str());
        ImGui::Text("Validation: %s, %s, %s rows, schema %s",
                    (partitions.dev.IsSupplied() ? partitions.dev.dataset_name
                                                   : partitions.train.dataset_name).c_str(),
                    cyxwiz::PartitionOriginName(manifest.dev_origin), rows_text(manifest.dev_rows).c_str(),
                    cyxwiz::PartitionCompatibilityName(manifest.dev_compatibility));
        ImGui::Text("Test: %s, %s, %s rows, schema %s",
                    (partitions.test.IsSupplied() ? partitions.test.dataset_name
                                                   : partitions.train.dataset_name).c_str(),
                    cyxwiz::PartitionOriginName(manifest.test_origin), rows_text(manifest.test_rows).c_str(),
                    cyxwiz::PartitionCompatibilityName(manifest.test_compatibility));
        ImGui::TextDisabled("Validation: %s", manifest.dev_resolution_reason.c_str());
        ImGui::TextDisabled("Test: %s", manifest.test_resolution_reason.c_str());
        ImGui::Text("Policy: %s, seed %d, shuffled %s, stratified %s, manifest %s",
                    cyxwiz::PartitionSplitMethodName(manifest.split_method), manifest.seed,
                    manifest.shuffle ? "yes" : "no", manifest.stratified ? "yes" : "no",
                    short_id(manifest.manifest_fingerprint).c_str());
        ImGui::Text("Source ids: train %s, validation %s, test %s, feature schema %s",
                    short_id(manifest.training_source_fingerprint).c_str(),
                    short_id(manifest.validation_source_fingerprint).c_str(),
                    short_id(manifest.test_source_fingerprint).c_str(),
                    short_id(manifest.feature_schema_fingerprint).c_str());
        ImGui::TextDisabled("Leakage: validation %s, test %s. Overlap with external roles is checked again before "
                            "training.",
                            cyxwiz::PartitionLeakageStatusName(manifest.dev_leakage),
                            cyxwiz::PartitionLeakageStatusName(manifest.test_leakage));
        ImGui::PopTextWrapPos();
        ImGui::TreePop();
    }

    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_faint, "Without a Data Split node training uses 80/10/10. This node sets how the data "
                                     "is partitioned; validation and test come from these partitions, not from canvas "
                                     "branches (old graphs may still show Train / Val / Test output pins).");
    ImGui::PopTextWrapPos();
}

} // namespace gui
