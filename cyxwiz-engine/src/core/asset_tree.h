#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz::assets {

// Asset types for icon display
enum class AssetType {
    Script,         // .py, .cyx
    Model,          // .h5, .onnx, .pt, .safetensors, .bin
    Dataset,        // .csv, .json, .parquet, .h5, .arrow, .txt
    Checkpoint,     // .ckpt, .pt, .checkpoint
    Export,         // .onnx, .gguf, .lora
    Plugin,         // .dll, .so, .dylib
    Graph,          // .cyxgraph - Node editor graphs
    Folder,         // Directory
    Unknown         // Unrecognized file
};

// Sort options
enum class SortMode {
    Name,           // Alphabetical by name
    Date,           // By modified date (newest first)
    Size,           // By file size (largest first)
    Type            // By file type
};

// Asset item in tree
struct AssetItem {
    std::string name;               // Display name
    std::string relative_path;      // Path relative to project root
    std::string absolute_path;      // Full filesystem path
    AssetType type = AssetType::Unknown;
    bool is_directory = false;
    bool is_expanded = false;
    bool matches_filter = true;  // Visible by name or because a descendant matched.
    bool name_matches = true;
    std::vector<std::unique_ptr<AssetItem>> children;

    // File metadata
    std::uintmax_t file_size = 0;   // Size in bytes
    std::string modified_time;       // Last modified timestamp
};

struct ProjectTree {
    std::unique_ptr<AssetItem> root;
    std::uint64_t signature = 0;
    std::size_t files = 0;
    SortMode sort = SortMode::Name;
};

struct ProjectScan {
    std::string root;
    bool show_hidden = false;
    bool setting_up_python = false;
};

using CancelScan = std::function<bool(std::size_t)>;

ProjectTree ReadProjectTree(const ProjectScan& scan, SortMode sort, const CancelScan& stop = {});
std::uint64_t ProjectDiskSignature(const ProjectScan& scan, const CancelScan& stop = {});
AssetType DetermineAssetType(const std::string& path);
void SortChildren(AssetItem& item, SortMode mode);
void FilterTree(AssetItem& root, std::string query);

// A search shows parent folders for context. Bulk selection skips those
// folders unless the user explicitly clicked one as a range endpoint.
std::vector<AssetItem*> SelectionRows(AssetItem& root, bool searching,
                                     AssetItem* from = nullptr, AssetItem* to = nullptr);

}  // namespace cyxwiz::assets
