#pragma once

#include "../dialogs/new_file_dialog.h"
#include <chrono>
#include <future>
#include "../panel.h"
#include "../../core/data_registry.h"
#include "../../core/asset_preview.h"
#include "../../core/asset_preview_task.h"
#include "../../core/asset_tree.h"
#include <imgui.h>
#include "../../core/data_preview_service.h"
#include "../../core/async_task_manager.h"
#include "../clip_view.h"
#include "../preview/preview_renderer.h"
#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <optional>
#include <set>

namespace cyxwiz {

/**
 * Asset Browser Panel - Directory-based filesystem browser
 * Shows actual filesystem structure of the project
 */
class AssetBrowserPanel : public Panel {
public:
    using AssetType = assets::AssetType;
    using SortMode = assets::SortMode;
    using AssetItem = assets::AssetItem;

    // Callback types
    using AssetCallback = std::function<void(const AssetItem&)>;

    AssetBrowserPanel();
    ~AssetBrowserPanel() override = default;

    void Render() override;

    // Project integration
    void SetProjectRoot(const std::string& root);
    void Refresh();                 // Rescan filesystem
    void Clear();                   // Clear all assets

    // Callbacks for asset operations
    void SetOnAssetDoubleClick(AssetCallback callback) { on_double_click_ = std::move(callback); }
    void SetOnAssetDeleted(AssetCallback callback) { on_deleted_ = std::move(callback); }

    // Dataset callback - called when a dataset is double-clicked
    using DataInputSourceCallback = std::function<void(const std::string& path)>;
    void SetOnCreateDataInput(DataInputSourceCallback callback) { on_create_data_input_ = std::move(callback); }

    // Graph file callback - called when user opens a .cyxgraph file
    using GraphCallback = std::function<void(const std::string& path)>;
    void SetOnOpenInNodeEditor(GraphCallback callback) { on_open_in_node_editor_ = std::move(callback); }

    // Enable/disable the file preview pane
    void SetShowDatasetPreview(bool show) { show_dataset_preview_ = show; }

    // A data file's "Open in Table Viewer" (and its double-click): the path.
    void SetOnOpenInTableViewer(DataInputSourceCallback callback) { on_open_in_table_viewer_ = std::move(callback); }

    // A loaded dataset's "Open in Data Studio" (its registry name).
    using DatasetNameCallback = std::function<void(const std::string& dataset_name)>;
    void SetOnOpenInDataStudio(DatasetNameCallback callback) { on_open_in_data_studio_ = std::move(callback); }

    // What plays a recording (it outlives the panel), and the open graph's Mel.
    void SetClipPreview(AudioPlayer* player, const ClipView::GraphMelSource& graph_mel) {
        clip_view_.Connect(player, graph_mel);
        quick_clip_view_.Connect(player, graph_mel);
    }

private:
    enum class AssetActionStatus { None, Success, Error };

    // UI Rendering
    void RenderToolbar();
    void RenderDirectoryView();
    void RenderAssetNode(AssetItem& item, int depth = 0);
    void RenderStatusBar();
    // The selected file's light preview (TOFIX140): beside the tree in a wide
    // panel, below it in a narrow one. A bounded peek only; data enters the
    // Engine through a Data Input.
    void RenderFilePreview(const AssetItem& item, const ImVec2& size);
    void StartScan(bool reload_previews);
    void ClearPreviews();
    void RefreshFilePreview(const AssetItem& item);
    void RenderPreviewTable();
    void RenderPreviewLines();
    void RenderPreviewActions(const AssetItem& item);
    void PreviewSplitter(bool beside);

    // Dataset helpers
    bool IsDatasetFile(const AssetItem& item) const;
    bool OpensInTableViewer(const AssetItem& item) const;  // a table file the Table Viewer reads
    void CreateDataInputFromItem(const AssetItem& item);
    void RefreshQuickPreview();

    // Dialogs
    void RenderNewFileDialog();
    void RenderNewFolderDialog();
    void RenderRenameDialog();
    void RenderDeleteConfirmDialog();

    // Helper to format file size
    std::string FormatFileSize(std::uintmax_t size) const;

    // Expand/collapse all helpers
    void ExpandAll();
    void CollapseAll();
    void SetExpandedRecursive(AssetItem* item, bool expanded);


    // Selection helpers
    bool IsSelected(AssetItem* item) const;
    void SelectItem(AssetItem* item, bool ctrl_held, bool shift_held);
    void ClearSelection();
    void SelectRange(AssetItem* from, AssetItem* to);

    // Context menu actions
    void CreateNewFolder();
    void DeleteSelectedAsset();
    void RenameSelectedAsset();
    void OpenInExplorer();
    void ShowInFileBrowser(const AssetItem& item);
    void OpenInTerminal();

    // Clipboard operations
    void CopySelectedAsset();
    void CutSelectedAsset();
    void PasteAsset();

    // Search/Filter
    void FilterAssets(const std::string& query);
    // State
    std::string project_root_;
    char search_buffer_[256];
    std::string current_search_query_;

    // Asset tree
    std::unique_ptr<AssetItem> directory_root_;

    // Selection (multi-select support)
    std::set<AssetItem*> selected_items_;  // Set of selected items
    AssetItem* last_clicked_item_ = nullptr;  // For shift-click range selection
    AssetItem* context_menu_item_;

    // Dialogs
    bool show_rename_dialog_;
    bool show_delete_confirm_;
    std::optional<NewFileDialog::Mode> new_file_request_;  // New > Script / New > File, opened next frame
    bool show_new_folder_dialog_;
    char rename_buffer_[256];
    NewFileDialog new_file_dialog_;  // New > Script and New > File (shared dialog)
    char new_folder_name_[256];

    // Callbacks
    AssetCallback on_double_click_;
    AssetCallback on_deleted_;
    DataInputSourceCallback on_create_data_input_;
    DataInputSourceCallback on_open_in_table_viewer_;

    GraphCallback on_open_in_node_editor_;

    DatasetNameCallback on_open_in_data_studio_;

    // File preview state: the peek (a loaded dataset's page is shown through
    // it too), its column type labels, and the pane's size per placement.
    bool show_dataset_preview_ = true;
    AssetItem* preview_item_ = nullptr;
    assets::PreviewTask preview_task_;
    assets::PreviewKey preview_key_;
    std::weak_ptr<const void> preview_source_;
    std::chrono::steady_clock::time_point next_registry_check_{};
    std::vector<float> preview_widths_;
    ImFont* preview_font_ = nullptr;
    float preview_font_size_ = 0.0f;
    float preview_spacing_ = 0.0f;
    std::size_t preview_column_start_ = 0;
    std::string preview_dataset_name_;
    std::string preview_registry_name_;  // the registry's name for the file when last read
    assets::FilePeek file_peek_;
    ClipView clip_view_;  // a recording's preview
    std::vector<std::string> preview_column_types_;
    float preview_side_width_ = 400.0f;
    float preview_below_height_ = 320.0f;
    AssetActionStatus asset_action_status_ = AssetActionStatus::None;
    std::string asset_action_message_;

    // Clipboard state
    std::string clipboard_path_;      // Path of copied/cut file
    bool clipboard_is_cut_ = false;   // True if cut, false if copy

    // View options
    SortMode sort_mode_ = SortMode::Name;
    bool show_hidden_files_ = false;  // Show files starting with .

    // Deferred operations (to avoid invalidating iterators)
    bool needs_refresh_ = false;

    // Rescans keep the user's view: open folders, selection and the context
    // item are carried over by path when a new tree replaces the old one.
    void ApplyRescannedTree(std::unique_ptr<AssetItem> new_root);

    // Changes made outside the browser (exports, scripts, other tools) are
    // picked up by a cheap background fingerprint of the project every few
    // seconds; a rescan runs only when the fingerprint changes.
    void PollForExternalChanges();
    std::future<std::uint64_t> change_probe_;
    std::weak_ptr<assets::ProjectTree> change_probe_owner_;
    std::uint64_t last_disk_signature_ = 0;
    bool have_disk_signature_ = false;
    std::chrono::steady_clock::time_point next_change_probe_{};

    // Force tree state update (for expand/collapse all)
    bool force_tree_state_ = false;

    // Only the current request owns its completion. The worker never needs
    // the panel, and task history holds only weak references to its tree.
    std::shared_ptr<assets::ProjectTree> scan_;
    uint64_t scanning_task_id_ = 0;
    std::size_t file_count_ = 0;

    // Quick Preview popup state
    bool show_quick_preview_ = false;
    assets::PreviewKey quick_preview_key_;
    gui::PreviewRenderer quick_preview_renderer_;
    ClipView quick_clip_view_;  // shows quick_preview_key_'s file when it is a recording
    // The pane and popup can both queue images for the same ImGui frame.
    std::unique_ptr<gui::PreviewRenderer> embedded_image_renderer_;

    // Helper methods
    void RenderQuickPreviewPopup();
    bool IsPreviewableFile(const AssetItem& item) const;
};

} // namespace cyxwiz
