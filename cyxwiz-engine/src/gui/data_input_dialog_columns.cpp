// DataInputDialog and its Columns page (data_input_columns_page.h): what the
// page looks at, and what its choices write.

#include "data_input_columns_page.h"
#include "node_config_dialog.h"
#include "node_editor.h"
#include "ui_tokens.h"
#include "ui_widgets.h"
#include "data_studio/image_gallery_view.h"
#include "data_studio/profile_view.h"
#include "../core/column_role_store.h"
#include "../core/count_text.h"
#include "../core/data_input_formats.h"
#include "../core/dataset_catalog.h"
#include "../core/graph_node_factory.h"
#include "../core/hdf5_input_settings.h"
#include "../core/path_text.h"
#include "../core/project_data_path.h"
#include "../core/project_manager.h"
#include "../core/speaker_layers.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <string>
#include <utility>

namespace gui {

namespace {

constexpr const char* kChosenOnSource = "The columns it reads are chosen on the Source tab.";

std::string FirstNames(const std::vector<std::string>& names, size_t limit) {
    std::string text;
    for (size_t i = 0; i < names.size() && i < limit; ++i) text += (i ? ", " : "") + names[i];
    if (names.size() > limit) text += ", and " + std::to_string(names.size() - limit) + " more";
    return text;
}

}  // namespace

bool DataInputDialog::LoadedAsSet() const {
    if (!node_ || data_load_state_ != DataLoadState::InMemory || loaded_dataset_name_.empty()) return false;
    const auto is = [this](const char* key, const std::string& value) {
        const auto it = node_->parameters.find(key);
        return (it == node_->parameters.end() ? std::string() : it->second) == value;
    };
    if (IsHdf5Source()) {
        const auto saved = cyxwiz::ReadHdf5InputSettings(node_->parameters);
        const auto chosen = hdf5_inspector_.Selection();
        return saved.ok && saved.settings.selection.data_path == chosen.data_path && saved.settings.selection.label_path == chosen.label_path &&
               is("file_path", cyxwiz::MakeProjectRelativePath(file_path_, cyxwiz::ProjectManager::Instance().GetProjectRoot()));
    }
    if (detected_type_ == 3 && (!is("json_lines", json_lines_ ? "true" : "false") || !is("json_path", json_path_))) return false;
    return CanPageRegisteredPreview();
}

std::vector<std::string> DataInputDialog::ColumnsOfUse() const {
    std::vector<std::string> columns;
    if (sequence_tagging_) columns = {sequence_token_column_, sequence_pos_column_, sequence_tag_column_, sequence_sentence_column_};
    else if (file_category_ == FileCategory::TimeSeries) columns = {time_column_};
    std::erase(columns, std::string());
    return columns;
}

void DataInputDialog::FollowColumns() {
    if (auto names = columns_page_->TakeNames(); !names.empty()) available_columns_ = std::move(names);
    if (!node_ || !columns_page_->Due()) return;
    // Undo puts the old form back, Redo takes it away again.
    if (cyxwiz::audio_input_view::IsPairedSpeech(node_->parameters) != old_recordings_.has_value()) ReadOldRecordings();

    using cyxwiz::SetColumn;
    DataInputColumnsPage::Source source;
    const auto reads = [&](const std::string& name, const char* type, bool label = false) {
        if (!name.empty()) source.fixed->push_back({name, type, SetColumn::Known::Chosen, true, label});
    };
    const bool folder = data_input::UsesFolderPath(file_category_, text_layout_);
    if (CloudSourceChosen()) {
        source.unread = "A file in CyxCloud is read when a node trains from it.";
    } else if (folder && folder_path_[0]) {
        if (folder_scan_path_ != folder_path_) RescanFolder();
        const bool pictures = file_category_ == FileCategory::Image;
        const bool sounds = file_category_ == FileCategory::Audio;
        const bool listed = pictures ? image_layout_ == ImageLayout::FlatWithCSV : sounds && audio_layout_ == AudioLayout::FlatWithCSV;
        const bool classes = !sounds || audio_layout_ != AudioLayout::NoLabels;
        source.fixed = cyxwiz::FolderColumns(pictures ? cyxwiz::kPictureType : sounds ? cyxwiz::kSoundType : cyxwiz::kTextType, classes);
        source.fixed_note = "A folder of files has these columns. Where the labels come from is chosen on the Source tab.";
        source.folder.emplace_back(cyxwiz::kFilesColumn, cyxwiz::CountText(folder_scan_.files) + (folder_scan_.truncated ? " or more" : "") +
                                                             (pictures ? " picture files" : sounds ? " sound files" : " text files"));
        const std::string list = pictures ? labels_csv_ : audio_labels_csv_;
        if (classes)
            source.folder.emplace_back(cyxwiz::kFolderColumn, listed ? list.empty() ? "from the labels CSV, not chosen yet"
                                                                                    : "from " + cyxwiz::PathText(cyxwiz::PathFromText(list).filename())
                                                                     : "the folders' names: " + FirstNames(folder_scan_.class_names, 6));
        source.can_leave = false;
    } else if (folder || !file_path_[0]) {
        source.unread = "Choose a file or a folder on the Source tab.";
    } else {
        const std::string path = cyxwiz::ResolveProjectDataPath(file_path_, cyxwiz::ProjectManager::Instance().GetProjectRoot());
        const std::string format = cyxwiz::data_input::ResolveFormat(data_input::FileTypeParam(detected_type_), path);
        if (cyxwiz::HasTableHead(format)) {
            source.file.path = path;
            source.file.format = format;
            source.file.has_header = has_header_;
            source.file.json_lines = json_lines_;
            source.file.delimiter = custom_delimiter_[0];
            source.file.decimal_point = decimal_point_;
            source.file.quote_char = quote_char_[0];
            source.file.missing_value_tokens = missing_value_tokens_;
            source.file.skip_rows = skip_rows_;
            source.file.max_rows = std::max(0, max_rows_);
        }
        const bool words = file_category_ == FileCategory::Text && !IsTextFileSource();
        // A use that reads two columns loads no others: its file has them all.
        if (!(words && !source.file.path.empty()) && LoadedAsSet()) source.dataset = loaded_dataset_name_;
        if (!source.dataset.empty() && profile_view_ && profile_dataset_ == source.dataset) source.profile = profile_view_->Current();
        source.unread = is_loading_async_ || hdf5_apply_.Busy() ? "The data is being loaded."
                                                                : "This file has no columns to show before it is loaded: Apply loads it.";
        if (sequence_tagging_) {
            source.fixed.emplace();
            reads(sequence_token_column_, "");
            reads(sequence_pos_column_, "");
            reads(sequence_tag_column_, "", true);
        } else if (words) {
            source.fixed.emplace();
            reads(text_column_, cyxwiz::kTextType);
            reads(text_label_column_, cyxwiz::kCategoryType, true);
        }
        if (source.fixed) source.fixed_note = kChosenOnSource;
        if (IsHdf5Source()) source.label_note = "The label is chosen in the HDF5 hierarchy on the Source tab.";
        if (file_category_ == FileCategory::TimeSeries) source.time_column = time_column_;
        source.can_leave = !words && !IsHdf5Source();
    }
    columns_page_->Follow(source, *node_, node_editor_);
}

void DataInputDialog::ReadOldRecordings() {
    old_recordings_.reset();
    if (!node_ || !cyxwiz::audio_input_view::IsPairedSpeech(node_->parameters)) return;
    namespace old_form = cyxwiz::audio_input_view;
    old_recordings_ = old_form::ReadRecordingsAsTable(
        node_->parameters, cyxwiz::PathFromText(cyxwiz::ResolveProjectDataPath(file_path_, cyxwiz::ProjectManager::Instance().GetProjectRoot())));
    file_category_ = FileCategory::Tabular;
    if (IsTextFileSource()) detected_type_ = data_input::FileTypeFromParam("csv", detected_type_);  // a list in a .txt file
    if (!old_recordings_->problem.empty()) return;
    detected_type_ = data_input::FileTypeFromParam(old_recordings_->Format(), detected_type_);
    custom_delimiter_[0] = old_recordings_->delimiter;
    custom_delimiter_[1] = '\0';
    has_header_ = old_recordings_->has_header;
    quote_char_[0] = old_recordings_->quote;
    quote_char_[1] = '\0';
    // It read every row, and no word of it was a missing value.
    skip_rows_ = max_rows_ = 0;
    missing_value_tokens_[0] = '\0';
    columns_page_->Show(node_->parameters, old_recordings_->columns);
}

void DataInputDialog::ForgetOldRecordings() {
    old_recordings_.emplace();
    columns_page_->Restore(node_->parameters);
}

std::string DataInputDialog::OldRecordingsProblem() const {
    std::string why = old_recordings_->problem;
    if (!why.empty() && why.back() == '.') why.pop_back();
    return "'" + cyxwiz::PathText(cyxwiz::PathFromText(file_path_).filename()) + "' cannot be read: " + why + ". Choose the file again on the Source tab.";
}

void DataInputDialog::RenderOldRecordings() {
    if (!old_recordings_ || !file_path_[0]) return;
    const auto& t = cyxwiz::ui::CurrentTokens();
    if (old_recordings_->problem.empty() && old_recordings_->renamed.empty()) return;  // another file was chosen
    if (!old_recordings_->problem.empty()) {
        cyxwiz::ui::NoticeLine(OldRecordingsProblem(), t.warning);
        return;
    }
    cyxwiz::ui::NoticeLine("This graph was saved by an older version, with recordings and their texts as one use of a file. They are columns of a table now, "
                           "shown here as they were read. Apply saves them so; until then the graph cannot train.", t.accent);
    if (!old_recordings_->group.empty() && node_ && node_editor_ && SplitsOfRows().empty())
        cyxwiz::ui::NoticeLine("The rows of one '" + old_recordings_->group + "' were kept in one part of the split. That needs a Data Split now: put one after "
                               "this node and choose the column under its Keep together.", t.warning);
}

std::vector<int> DataInputDialog::SplitsOfRows() const {
    const auto& nodes = node_editor_->GetNodes();
    const auto& links = node_editor_->GetLinks();
    std::vector<int> splits;
    for (const MLNode& node : nodes)
        if (node.type == NodeType::DataSplit && DataInputUpstreamOf(node, nodes, links) == node_) splits.push_back(node.id);
    return splits;
}

void DataInputDialog::FollowOldRecordings(const cyxwiz::audio_input_view::RecordingsAsTable& old) {
    const auto& nodes = node_editor_->GetNodes();
    const auto& links = node_editor_->GetLinks();
    std::vector<std::pair<int, std::string>> changed;
    const std::vector<int> splits = old.group.empty() ? std::vector<int>() : SplitsOfRows();
    for (const MLNode* loader : DataLoadersOf(*node_, nodes, links)) {
        if (!HasSavedPins(*loader)) continue;
        const std::string& saved = loader->parameters.at(cyxwiz::kPinsParameter);
        if (const std::string pins = old.PinsOf(saved, WiredOutputs(*loader, links)); pins != saved) changed.emplace_back(loader->id, pins);
    }
    for (const auto& [id, pins] : changed)
        if (MLNode* loader = node_editor_->GetNodeForConfiguration(id)) loader->parameters[cyxwiz::kPinsParameter] = pins;
    for (const int id : splits)
        if (MLNode* split = node_editor_->GetNodeForConfiguration(id)) split->parameters[cyxwiz::kSplitGroupColumnParameter] = old.group;
}

void DataInputDialog::WriteColumns() {
    if (!columns_page_->Changed()) return;
    const auto roles = columns_page_->Saved().roles;
    std::vector<std::string> ignored;
    const auto before = cyxwiz::data_columns_view::ReadSavedColumns(node_->parameters, ignored).roles;
    if (roles != before) {
        if (!roles_changed_) roles_before_ = before;
        roles_changed_ = true;
    }
    columns_page_->Write(node_->parameters);
}

void DataInputDialog::KeepRolesInProject() {
    if (!roles_changed_ || !node_) return;
    const auto entry = cyxwiz::DatasetCatalog::Instance().Resolve(loaded_dataset_name_);
    if (!entry) return;
    auto& store = cyxwiz::ProjectColumnRoles();
    const std::string source = cyxwiz::RoleSourceKey(entry->source_path, entry->Shown());
    std::vector<std::string> ignored;
    const auto roles = cyxwiz::data_columns_view::ReadSavedColumns(node_->parameters, ignored).roles;
    for (const auto& [column, role] : roles_before_)
        if (!roles.count(column)) store.ClearRole(source, column);
    // All of them: the record may lack those a graph brought with it.
    for (const auto& [column, role] : roles)
        if (const auto known = cyxwiz::RoleFromId(role)) store.SetRole(source, column, *known);
    std::string error;
    if (!store.Save(&error)) spdlog::warn("Column roles: {}", error);
    roles_changed_ = false;
}

}  // namespace gui
