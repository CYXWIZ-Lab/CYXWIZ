// DataInputDialog source, preview-loading, and browse helpers.

#ifdef CreateDialog
#undef CreateDialog
#endif

#include "node_config_dialog.h"
#include "node_editor.h"
#include "data_input_preview.h"
#include "../core/async_task_manager.h"
#include "../core/data_preview_service.h"
#include "../core/data_registry.h"
#include "../core/dataset_catalog.h"
#include "../core/file_dialogs.h"
#include "../core/data_input_formats.h"
#include "../core/project_data_path.h"
#include "../core/project_manager.h"
#include "../core/archive_text_source.h"
#include "../core/plain_text_source.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>

#include <spdlog/spdlog.h>

namespace gui {

const char* DataInputDialog::GetFileTypeName() const {
    return data_input::FileTypeName(detected_type_);
}

void DataInputDialog::DetectFileType() {
    detected_type_ = data_input::DetectFileTypeForPath(file_path_, &file_size_);
    // A Text file (TOFIX248) by content where the name does not say: a ZIP
    // holding one file, or a file of plain UTF-8 text with an unknown
    // extension or none (enwik8). A ZIP of several files stays ZIP text.
    if (file_path_[0] == '\0') return;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file_path_, ec)) return;
    try {
        if (detected_type_ == 11 && cyxwiz::IsZipFile(file_path_)) {
            if (cyxwiz::ListZipFileMembers(file_path_).size() == 1) detected_type_ = 9;
        } else if (detected_type_ == 0 && cyxwiz::LooksLikePlainText(file_path_)) {
            detected_type_ = 9;
        }
    } catch (const std::exception&) {
        // A broken ZIP keeps the format its name gives; loading it says why.
    }
}

void DataInputDialog::DetectFileCategory() {
    file_category_ = data_input::DetectFileCategoryForPath(file_path_, file_category_);
}

void DataInputDialog::LoadPreview() {
    if (IsHdf5Source()) {
        SyncHdf5InspectorSource();
        hdf5_inspector_.Preview();
        return;
    }
    ResetPreviewPaging();
    preview_view_ = {};
    preview_error_.clear();
    preview_columns_.clear();
    preview_data_.clear();
    preview_total_rows_ = 0;
    preview_next_offset_ = 0;
    preview_has_next_ = false;
    preview_backend_.clear();
    label_distribution_.clear();
    label_distribution_column_.clear();
    label_distribution_total_ = 0;
    label_distribution_error_.clear();

    if (!IsPreviewSupported()) {
        preview_error_ = PreviewUnavailableMessage();
        preview_loaded_ = true;
        UpdateRAMEstimate();
        return;
    }

    if (CanPageRegisteredPreview()) {
        preview_is_paged_ = true;
        preview_loaded_ = true;
        RequestPreviewPage(0);
        UpdateRAMEstimate();
        return;
    }

    if ((file_category_ == FileCategory::Tabular ||
         file_category_ == FileCategory::Text ||
         file_category_ == FileCategory::TimeSeries)) {
        if (file_category_ == FileCategory::Text &&
            (text_layout_ == TextLayout::CorpusSubdirs || detected_type_ > 2)) {
            preview_error_ = "Apply this text source first, then refresh Preview to browse its registered raw text table. "
                             "Only CSV/TSV has a pre-load source sample.";
            preview_loaded_ = true;
            return;
        }
        LoadColumnList();
    }
    preview_loaded_ = true;
    UpdateRAMEstimate();
}

void DataInputDialog::LoadColumnList() {
    if (strlen(file_path_) == 0) {
        return;
    }

    auto table = data_input::LoadDelimitedPreview(
        file_path_,
        has_header_,
        custom_delimiter_[0],
        detected_type_,
        skip_rows_,
        file_category_ == FileCategory::Text
            ? preview_sample_rows_ + (has_header_ ? 1 : 0) : 25,
        quote_char_[0]);
    if (!table.error.empty()) {
        preview_error_ = std::move(table.error);
        return;
    }

    preview_columns_ = table.columns;
    if (available_columns_ != table.columns || selected_columns_.size() != table.columns.size()) {
        selected_columns_.assign(table.columns.size(), true);
    }
    available_columns_ = std::move(table.columns);
    preview_data_ = std::move(table.rows);
    preview_total_rows_ = static_cast<int64_t>(preview_data_.size());
    preview_next_offset_ = preview_total_rows_;
    preview_has_next_ = false;
    preview_backend_ = "Source";

    UpdateTextLabelDistribution();
}

void DataInputDialog::RefreshColumnList() {
    SyncHdf5InspectorSource();
    ResetPreviewPaging();
    std::string selected_label;
    if (label_column_idx_ >= 0 &&
        label_column_idx_ < static_cast<int>(available_columns_.size())) {
        selected_label = available_columns_[label_column_idx_];
    }

    preview_error_.clear();
    preview_columns_.clear();
    preview_data_.clear();
    available_columns_.clear();
    selected_columns_.clear();
    label_column_idx_ = -1;

    // A Text file's table has these columns whatever the text holds.
    if (IsTextFileSource() && strlen(file_path_) > 0) {
        available_columns_ = {"document_id", "split", "text"};
        selected_columns_.assign(available_columns_.size(), true);
    }
    const bool is_delimited = data_input::IsDelimitedPreviewSource(file_path_, detected_type_);
    const bool is_tabular_source =
        (file_category_ == FileCategory::Tabular ||
         file_category_ == FileCategory::Text ||
         file_category_ == FileCategory::TimeSeries);
    if (strlen(file_path_) > 0 && is_delimited && is_tabular_source) {
        LoadColumnList();
    }

    if (!selected_label.empty()) {
        for (int i = 0; i < static_cast<int>(available_columns_.size()); ++i) {
            if (available_columns_[i] == selected_label) {
                label_column_idx_ = i;
                break;
            }
        }
    }
    preview_loaded_ = false;
}

bool DataInputDialog::CanPageRegisteredPreview() const {
    if (IsHdf5Source()) return false;
    if (!node_) return false;
    const auto parameter_matches = [this](const char* key, const std::string& value) {
        const auto it = node_->parameters.find(key);
        return it != node_->parameters.end() && it->second == value;
    };
    // A Text file is applied as a table: its rows page once the applied
    // settings are still the dialog's.
    if (IsTextFileSource()) {
        if (loaded_dataset_name_.empty() || data_load_state_ != DataLoadState::InMemory || loaded_backend_ != 1)
            return false;
        if (!data_input::MatchesAppliedTabularPreview(node_->parameters, {
                file_path_, detected_type_, has_header_, custom_delimiter_,
                decimal_point_, missing_value_tokens_, skip_rows_, max_rows_, quote_char_[0]},
                cyxwiz::ProjectManager::Instance().GetProjectRoot()))
            return false;
        std::map<std::string, std::string> settings;
        cyxwiz::WritePlainTextOptions(TextCutOptions(), settings);
        for (const auto& [key, value] : settings)
            if (!parameter_matches(key.c_str(), value)) return false;
        return cyxwiz::DataRegistry::Instance().IsArrowDataset(loaded_dataset_name_);
    }
    if (file_category_ == FileCategory::Text &&
        data_load_state_ == DataLoadState::InMemory && loaded_backend_ == 5) {
        auto& registry = cyxwiz::DataRegistry::Instance();
        // Compare against the dialog's applied source contract; do not retain
        // registry entry pointers after the registry mutex is released.
        return parameter_matches(text_layout_ == TextLayout::CorpusSubdirs ? "folder_path" : "file_path",
                                 CurrentSourcePath()) &&
            parameter_matches("text_column", text_column_) &&
            parameter_matches("text_label_column", text_label_column_) &&
            registry.IsTextDataset(loaded_dataset_name_) &&
            registry.IsArrowDataset(loaded_dataset_name_);
    }
    if ((file_category_ != FileCategory::Tabular &&
         file_category_ != FileCategory::TimeSeries) ||
        loaded_dataset_name_.empty() ||
        data_load_state_ != DataLoadState::InMemory ||
        (loaded_backend_ != 1 && loaded_backend_ != 2) ||
        !node_) {
        return false;
    }

    if (!data_input::MatchesAppliedTabularPreview(node_->parameters, {
            file_path_, detected_type_, has_header_, custom_delimiter_,
            decimal_point_, missing_value_tokens_, skip_rows_, max_rows_, quote_char_[0]},
            cyxwiz::ProjectManager::Instance().GetProjectRoot())) {
        return false;
    }

    if (detected_type_ == 11) {
        return parameter_matches("archive_member", archive_member_) &&
            cyxwiz::DataRegistry::Instance().IsArrowDataset(loaded_dataset_name_);
    }
    const auto source_dataset =
        cyxwiz::DataRegistry::Instance().FindTabularDatasetBySourcePath(file_path_);
    return source_dataset && *source_dataset == loaded_dataset_name_;
}

void DataInputDialog::ResetPreviewPaging() {
    if (preview_page_task_id_ != 0) {
        cyxwiz::AsyncTaskManager::Instance().Cancel(preview_page_task_id_);
    }
    ++preview_generation_;
    preview_page_cache_.Clear();
    preview_page_state_.reset();
    preview_page_task_id_ = 0;
    preview_loading_offset_ = -1;
    preview_failed_offset_ = -1;
    preview_is_paged_ = false;
    preview_page_loading_ = false;
    preview_page_error_.clear();
}

void DataInputDialog::RequestPreviewPage(int64_t row_index) {
    if (!preview_is_paged_ || preview_page_loading_ ||
        loaded_dataset_name_.empty()) {
        return;
    }

    const int64_t offset = preview_page_cache_.AlignOffset(row_index);
    if (offset >= preview_total_rows_ && preview_total_rows_ > 0) return;
    if (preview_page_cache_.ContainsPage(offset)) return;
    if (preview_failed_offset_ == offset) return;

    cyxwiz::DataPreviewRequest request;
    request.dataset_name = loaded_dataset_name_;
    request.offset = offset;
    request.row_limit = preview_page_cache_.PageSize();
    if (file_category_ == FileCategory::Text && offset == 0) {
        request.summarize_label_column = text_label_column_;
    }
    // The dialog renders the complete registered schema. Leave the column
    // selection empty so each page is resolved by stable column position.
    // Round-tripping names here can change the result for legal schemas that
    // contain duplicate or empty field names.

    auto state = std::make_shared<PreviewPageLoadState>();
    state->generation = preview_generation_;
    state->offset = offset;
    preview_page_state_ = state;
    preview_page_loading_ = true;
    preview_loading_offset_ = offset;
    preview_page_error_.clear();

    preview_page_task_id_ = cyxwiz::AsyncTaskManager::Instance().RunAsync(
        "Loading preview page",
        [state, request](cyxwiz::LambdaTask& task) {
            try {
                auto cancellable_request = request;
                cancellable_request.cancel_requested = [&task]() {
                    return task.ShouldStop();
                };
                state->page = cyxwiz::DataPreviewService::PreviewRegisteredTabular(
                    cyxwiz::DataRegistry::Instance(), cancellable_request);
            } catch (const std::exception& e) {
                state->page.dataset_name = request.dataset_name;
                state->page.reason = std::string("Preview page failed: ") + e.what();
            } catch (...) {
                state->page.dataset_name = request.dataset_name;
                state->page.reason = "Preview page failed with an unknown error";
            }
            state->done.store(true);
        });
}

void DataInputDialog::PollPreviewPageResult() {
    if (!preview_is_paged_) return;
    auto state = preview_page_state_;
    const bool ready = state && state->done.load() && state->generation == preview_generation_;
    const auto generation = cyxwiz::DatasetCatalog::Instance().GenerationOf(loaded_dataset_name_);
    if (ready || preview_page_cache_.NeedsSourceCheck(generation)) {
        const auto current = cyxwiz::DataPreviewService::RegisteredSource(
            cyxwiz::DataRegistry::Instance(), loaded_dataset_name_);
        const auto* incoming = ready && state->page.ok ? &state->page.source : nullptr;
        if (!preview_page_cache_.CheckSource(current, generation, incoming)) {
            // The same name and schema can now represent entirely different rows.
            // Re-evaluate the applied source and rebuild the summary from page zero.
            ResetPreviewPaging();
            preview_loaded_ = false;
            preview_total_rows_ = 0;
            preview_columns_.clear();
            label_distribution_.clear();
            label_distribution_column_.clear();
            label_distribution_error_.clear();
            label_distribution_total_ = 0;
            return;
        }
    }
    if (!ready) return;

    preview_page_state_.reset();
    preview_page_task_id_ = 0;
    preview_page_loading_ = false;
    preview_loading_offset_ = -1;

    auto& page = state->page;
    if (!page.ok) {
        preview_failed_offset_ = state->offset;
        if (preview_page_cache_.PageCount() == 0) {
            preview_error_ = page.reason.empty()
                ? "Preview page could not be loaded"
                : page.reason;
        } else {
            preview_page_error_ = page.reason.empty()
                ? "Additional preview rows could not be loaded"
                : page.reason;
        }
        return;
    }

    // Names are already owned by the dialog after the first page. Compare
    // directly against the worker's descriptors on subsequent pages.
    const bool same_columns = std::equal(
        preview_columns_.begin(), preview_columns_.end(), page.schema.begin(), page.schema.end(),
        [](const std::string& name, const auto& column) { return name == column.name; });
    if (!same_columns) {
        if (!preview_columns_.empty()) {
            // Defensive fallback for a source whose schema changes in place.
            ResetPreviewPaging();
            preview_loaded_ = false;
            return;
        }
        preview_columns_.reserve(page.schema.size());
        for (auto& column : page.schema) preview_columns_.push_back(std::move(column.name));
        if (available_columns_ != preview_columns_) {
            available_columns_ = preview_columns_;
            selected_columns_.assign(preview_columns_.size(), true);
            label_column_idx_ = -1;
        } else if (selected_columns_.size() != preview_columns_.size()) {
            selected_columns_.assign(preview_columns_.size(), true);
        }
    }

    preview_backend_ = page.backend;
    if (!page.label_summary_column.empty()) {
        label_distribution_column_ = page.label_summary_column;
        label_distribution_error_ = page.label_summary_error;
        label_distribution_ = std::move(page.label_counts);
        label_distribution_total_ = page.label_summary_complete
            ? static_cast<size_t>(page.total_rows) : 0;
    }
    preview_total_rows_ = page.total_rows;
    preview_next_offset_ = page.next_offset;
    preview_has_next_ = page.has_next;
    preview_page_cache_.PutPage(page.offset, std::move(page.rows));
    if (preview_failed_offset_ == page.offset) preview_failed_offset_ = -1;
    preview_page_error_.clear();
}

void DataInputDialog::UpdateRAMEstimate() {
    if (file_size_ <= 0) {
        estimated_ram_mb_ = 0;
        return;
    }
    estimated_ram_mb_ = static_cast<float>(file_size_ / (1024.0 * 1024.0));
}

void DataInputDialog::BrowseFile() {
    // A file is a table, a text document set or a ZIP of documents.
    // Plugin formats (IDataProvider) join the supported list and get their own filter.
    std::string supported = cyxwiz::data_input::ExtensionFilter();
    const auto external_formats = cyxwiz::data_input::ExternalFormats();
    for (const auto& external : external_formats)
        for (const auto& extension : external.extensions) supported += "," + extension;
    cyxwiz::FileDialogs::FilterList filters = {{"Supported Table and Document Data", supported}};
    for (const auto& format : cyxwiz::data_input::kSourceFormats) {
        if (!format.executable) continue;
        const auto extensions = cyxwiz::data_input::ExtensionFilter(format);
        if (!extensions.empty()) filters.emplace_back(format.label, extensions);
    }
    for (const auto& external : external_formats) {
        std::string extensions;
        for (const auto& extension : external.extensions) extensions += (extensions.empty() ? "" : ",") + extension;
        filters.emplace_back(external.label + " (plugin)", extensions);
    }
    filters.emplace_back("Text (JSON, TXT)", "json,jsonl,txt");
    if (cyxwiz::data_input::kHdf5BuildAvailable) {
        const auto* hdf5 = cyxwiz::data_input::FindFormat("hdf5");
        filters.emplace_back("HDF5 (inspection only)", cyxwiz::data_input::ExtensionFilter(*hdf5));
    }
    filters.emplace_back("All Files", "*");
    if (auto selected = cyxwiz::FileDialogs::OpenFile(
            "Select Data File", filters, file_path_[0] == '\0' ? nullptr : file_path_)) {
        SetSource(*selected);
    }
}

void DataInputDialog::BrowseFolder() {
    // A folder of images, audio or text files (in class subfolders or flat).
    if (auto selected = cyxwiz::FileDialogs::SelectFolder(
            "Select Data Folder", folder_path_[0] == '\0' ? nullptr : folder_path_)) {
        SetSource(*selected);
    }
}

std::string DataInputDialog::CurrentSourcePath() const {
    // Paired speech is audio read from a table file, not a folder.
    const bool uses_folder = data_input::UsesFolderPath(file_category_, text_layout_) && !paired_speech_;
    return uses_folder ? std::string(folder_path_) : std::string(file_path_);
}

std::string DataInputDialog::CurrentSourceLabel() const {
    if (paired_speech_) return "Paired speech file";
    return data_input::CurrentSourceLabel(file_category_, text_layout_);
}

const char* DataInputDialog::BackendSummary() const {
    return data_input::BackendSummary(loaded_backend_);
}

bool DataInputDialog::IsHdf5Source() const {
    if ((file_category_ != FileCategory::Tabular && file_category_ != FileCategory::TimeSeries)) return false;
    const auto format_name = cyxwiz::data_input::ResolveFormat(data_input::FileTypeParam(detected_type_), file_path_);
    const auto* format = cyxwiz::data_input::FindFormat(format_name);
    return format && format->preview == cyxwiz::data_input::SourcePreview::Hdf5Inspection;
}

void DataInputDialog::SyncHdf5InspectorSource() {
    if (!IsHdf5Source() || file_path_[0] == '\0') {
        hdf5_inspector_.SetSource("");
        hdf5_source_path_.clear();
        return;
    }

    const auto& project_root = cyxwiz::ProjectManager::Instance().GetProjectRoot();
    const auto& graph_directory = cyxwiz::GraphDataSearchDirectory();
    const auto launch_directory = cyxwiz::EngineLaunchDirectory();
    // Avoid repeating the resolver's filesystem probes on every render pass.
    if (hdf5_source_path_ != file_path_ ||
        hdf5_source_project_root_ != project_root ||
        hdf5_source_graph_directory_ != graph_directory ||
        hdf5_source_launch_directory_ != launch_directory) {
        hdf5_source_resolved_path_ = cyxwiz::ResolveProjectDataPath(file_path_, project_root);
        hdf5_source_path_ = file_path_;
        hdf5_source_project_root_ = project_root;
        hdf5_source_graph_directory_ = graph_directory;
        hdf5_source_launch_directory_ = launch_directory;
    }
    hdf5_inspector_.SetSource(hdf5_source_resolved_path_);
}

void DataInputDialog::RestoreOriginalHdf5Source() {
    const auto original = [this](const char* key) {
        const auto it = original_params_.find(key);
        return it == original_params_.end() ? std::string{} : it->second;
    };
    const auto path = original("file_path");
    const auto category = data_input::FileCategoryFromParam(original("file_category"),
        data_input::DetectFileCategoryForPath(path, FileCategory::Tabular));
    int type = data_input::DetectFileTypeForPath(path, nullptr);
    const auto canonical_type = original("file_type");
    const auto saved_type = !canonical_type.empty() && canonical_type != "auto"
        ? canonical_type : original("type");
    if (!saved_type.empty()) type = data_input::FileTypeFromParam(saved_type, type);
    const auto* format = cyxwiz::data_input::FindFormat(
        cyxwiz::data_input::ResolveFormat(data_input::FileTypeParam(type), path));
    const bool original_hdf5 =
        (category == FileCategory::Tabular || category == FileCategory::TimeSeries) &&
        format && format->preview == cyxwiz::data_input::SourcePreview::Hdf5Inspection;
    if (!original_hdf5 && !IsHdf5Source()) return;

    // Restore the source before its selection, including when the user edited
    // the file path or switched away from the original HDF5 category.
    file_category_ = category;
    std::strncpy(file_path_, path.c_str(), sizeof(file_path_) - 1);
    file_path_[sizeof(file_path_) - 1] = '\0';
    const auto folder = original("folder_path");
    std::strncpy(folder_path_, folder.c_str(), sizeof(folder_path_) - 1);
    folder_path_[sizeof(folder_path_) - 1] = '\0';
    detected_type_ = type;
    file_size_ = 0;
    LoadSequenceSettings();
    RefreshColumnList();
    if (original_hdf5) hdf5_inspector_.RestoreSettings(original_params_);
}

void DataInputDialog::OnClose() {
    hdf5_loaded_source_.Cancel();
    hdf5_apply_.Cancel();
    hdf5_restore_parameters_.clear();
    hdf5_inspector_.Reset();
    hdf5_source_path_.clear();
    ResetPreviewPaging();
    CancelTextSummary();
}

bool DataInputDialog::IsPreviewSupported() const {
    return data_input::IsPreviewSupported(file_category_);
}

const char* DataInputDialog::PreviewUnavailableMessage() const {
    return data_input::PreviewUnavailableMessage(file_category_);
}

std::string DataInputDialog::FormatBytes(size_t bytes) {
    return data_input::FormatBytes(bytes);
}

std::string DataInputDialog::GenerateDatasetName() const {
    // Unique among the graph's other Data Inputs: two files with the same
    // name in different folders gave one name, so the second Apply replaced
    // the first and deleting either node removed both.
    std::vector<std::string> taken;
    if (node_editor_) {
        for (const auto& other : node_editor_->GetNodes()) {
            if (other.type != NodeType::DataInput || (node_ && other.id == node_->id)) continue;
            const auto it = other.parameters.find("dataset_name");
            if (it != other.parameters.end() && !it->second.empty()) taken.push_back(it->second);
        }
    }
    return data_input::UniqueDatasetName(data_input::GenerateDatasetName(file_path_, folder_path_), taken);
}

} // namespace gui
