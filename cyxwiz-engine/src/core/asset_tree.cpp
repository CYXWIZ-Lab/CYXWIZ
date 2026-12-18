#include "asset_tree.h"

#include "data_input_formats.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <system_error>
#include <utility>

namespace cyxwiz::assets {
// Resolve only on selection changes. Pointer order can change on every scan.
AssetItem* PreviewSelection(const std::set<AssetItem*>& selected, AssetItem* preferred) {
    if (preferred && selected.count(preferred) && !preferred->is_directory) return preferred;
    AssetItem* first = nullptr;
    for (auto* item : selected) {
        if (!item || item->is_directory) continue;
        if (!first || item->absolute_path < first->absolute_path) first = item;
    }
    return first;
}

namespace {
namespace fs = std::filesystem;

AssetType Classify(const std::string& path, const std::vector<data_input::ExternalFormat>& formats) {
    std::string ext = fs::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    // Scripts
    if (ext == ".py" || ext == ".pyw" || ext == ".cyx" || ext == ".ipynb") return AssetType::Script;

    // Models (note: .h5 can be Keras models OR HDF5 datasets - we prioritize datasets)
    if (ext == ".onnx" || ext == ".pt" || ext == ".safetensors" || ext == ".bin")
        return AssetType::Model;

    // Datasets: every format Data Input recognises, so each gets "Create Data Input"
    if (data_input::DetectFormat(path)) return AssetType::Dataset;
    const auto extension = ext.empty() ? std::string{} : ext.substr(1);
    for (const auto& external : formats) {
        if (std::find(external.extensions.begin(), external.extensions.end(), extension) != external.extensions.end())
            return AssetType::Dataset;
    }

    // Checkpoints
    if (ext == ".ckpt" || ext == ".checkpoint")
        return AssetType::Checkpoint;

    // Exports
    if (ext == ".gguf" || ext == ".lora")
        return AssetType::Export;

    // Graphs
    if (ext == ".cyxgraph") return AssetType::Graph;

    // Plugins
    if (ext == ".dll" || ext == ".so" || ext == ".dylib")
        return AssetType::Plugin;

    return AssetType::Unknown;
}

std::string ModifiedTime(fs::file_time_type stamp) {
    using namespace std::chrono;
    const auto time = system_clock::to_time_t(time_point_cast<system_clock::duration>(
        stamp - fs::file_time_type::clock::now() + system_clock::now()));
    std::tm local{};
#ifdef _WIN32
    if (localtime_s(&local, &time) != 0) return "Unknown";
#else
    if (!localtime_r(&time, &local)) return "Unknown";
#endif
    char buf[32];
    return std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M", &local) ? buf : "Unknown";
}

// One traversal defines the baseline and subsequent probes. A probe only
// reads metadata. A full refresh also shows generated files, including cache.
std::uint64_t Walk(const ProjectScan& scan, ProjectTree* tree, const CancelScan& stop) {
    const fs::path root(scan.root);
    const auto formats = tree ? data_input::ExternalFormats() : std::vector<data_input::ExternalFormat>{};
    std::vector<AssetItem*> parents;
    if (tree) parents.push_back(tree->root.get());
    std::uint64_t hash = 14695981039346656037ULL;
    auto mix = [&hash](std::uint64_t value) {
        hash ^= value;
        hash *= 1099511628211ULL;
    };
    int ignored_depth = -1;
    std::size_t visited = 0;
    std::error_code ec;
    fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end;
    for (; !ec && it != end; it.increment(ec)) {
        if (stop && stop(visited++)) return 0;
        const auto& path = it->path();
        const auto name = path.filename();
        if ((!scan.show_hidden && !name.empty() && name.native().front() == '.') ||
            name.extension() == ".cyxwiz") {
            it.disable_recursion_pending();
            continue;
        }
        const int depth = it.depth();
        if (depth <= ignored_depth) ignored_depth = -1;
        // Python setup writes hundreds of dependencies. Other project files
        // still trigger a refresh. The next probe after setup sees python/.
        if (ignored_depth < 0 && (name.extension() == ".tmp" ||
            (depth == 0 && (name == "cache" || (scan.setting_up_python && name == "python"))))) {
            ignored_depth = depth;
        }
        if (!tree && ignored_depth >= 0) {
            it.disable_recursion_pending();
            continue;
        }

        std::error_code error;
        const bool directory = it->is_directory(error);
        const auto bytes = directory ? 0 : it->file_size(error);
        const auto size = error ? 0 : bytes;
        // A directory timestamp may settle after its children were written.
        // Track membership by path and use the stamp only for display.
        const auto stamp = (tree || !directory) ? it->last_write_time(error) : fs::file_time_type{};
        if (ignored_depth < 0) {
            mix(path.native().size());
            for (auto ch : path.native()) mix(static_cast<std::uint64_t>(ch));
            mix(directory);
            mix(size);
            if (!directory) mix(error ? 0 : static_cast<std::uint64_t>(stamp.time_since_epoch().count()));
        }
        if (!tree) continue;

        parents.resize(static_cast<std::size_t>(depth) + 1);
        auto item = std::make_unique<AssetItem>();
        item->name = name.string();
        item->absolute_path = path.string();
        item->relative_path = path.lexically_relative(root).string();
        item->is_directory = directory;
        item->file_size = size;
        item->modified_ticks = error ? 0 : stamp.time_since_epoch().count();
        item->modified_time = error ? "Unknown" : ModifiedTime(stamp);
        item->type = directory ? AssetType::Folder : Classify(item->absolute_path, formats);
        auto* child = item.get();
        parents.back()->children.push_back(std::move(item));
        if (directory) parents.push_back(child);
        else ++tree->files;
    }
    if (ec) throw fs::filesystem_error("Scanning project files", root, ec);
    return hash ? hash : 1;  // Zero means cancelled.
}

void SortTree(AssetItem& parent, SortMode mode) {
    SortFolder(parent, mode);
    for (auto& child : parent.children)
        if (child->is_directory) SortTree(*child, mode);
}

bool ApplyFilter(AssetItem& item, const std::string& lower) {
    const bool match = lower.empty() || std::search(item.name.begin(), item.name.end(),
        lower.begin(), lower.end(), [](unsigned char a, unsigned char b) {
            return std::tolower(a) == b;
        }) != item.name.end();
    item.name_matches = match;
    item.matches_filter = match;
    for (auto& child : item.children)
        if (ApplyFilter(*child, lower)) item.matches_filter = true;
    return item.matches_filter;
}

}  // namespace

void PreviewKey::Capture(const AssetItem& item) {
    path = item.absolute_path;
    bytes = item.file_size;
    ticks = item.modified_ticks;
    type = item.type;
}

bool PreviewKey::Matches(const AssetItem& item) const {
    return ticks == item.modified_ticks && bytes == item.file_size &&
           type == item.type && path == item.absolute_path;
}

const AssetItem* FindAsset(const AssetItem& root, const std::string& path) {
    if (root.absolute_path == path) return &root;
    for (const auto& child : root.children)
        if (const auto* item = FindAsset(*child, path)) return item;
    return nullptr;
}

AssetType DetermineAssetType(const std::string& path) {
    return Classify(path, data_input::ExternalFormats());
}

ProjectTree ReadProjectTree(const ProjectScan& scan, SortMode sort, const CancelScan& stop) {
    ProjectTree tree;
    tree.root = std::make_unique<AssetItem>();
    tree.root->name = "Project";
    tree.root->absolute_path = scan.root;
    tree.root->type = AssetType::Folder;
    tree.root->is_directory = true;
    tree.root->is_expanded = true;
    tree.signature = Walk(scan, &tree, stop);
    if (!tree.signature) return {};
    SortTree(*tree.root, sort);
    return tree;
}

std::uint64_t ProjectDiskSignature(const ProjectScan& scan, const CancelScan& stop) {
    return Walk(scan, nullptr, stop);
}

void FilterTree(AssetItem& root, std::string query) {
    std::transform(query.begin(), query.end(), query.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    ApplyFilter(root, query);
}

std::vector<AssetItem*> SelectionRows(AssetItem& root, bool searching, AssetItem* from, AssetItem* to) {
    std::vector<AssetItem*> rows;
    const auto visit = [&](const auto& self, AssetItem& parent) -> void {
        for (const auto& child : parent.children) {
            if (!child->matches_filter) continue;
            if (child->name_matches || child.get() == from || child.get() == to)
                rows.push_back(child.get());
            if (child->is_directory && (searching || child->is_expanded)) self(self, *child);
        }
    };
    visit(visit, root);
    if (!from && !to) return rows;
    auto first = std::find(rows.begin(), rows.end(), from);
    auto last = std::find(rows.begin(), rows.end(), to);
    if (first == rows.end() || last == rows.end()) return {};
    if (last < first) std::swap(first, last);
    rows.erase(last + 1, rows.end());
    rows.erase(rows.begin(), first);
    return rows;
}

bool SortFolder(AssetItem& parent, SortMode mode) {
    if (parent.child_order == mode) return false;
    std::sort(parent.children.begin(), parent.children.end(), [mode](const auto& a, const auto& b) {
        if (a->is_directory != b->is_directory) return a->is_directory;
        if (mode == SortMode::Date && a->modified_ticks != b->modified_ticks)
            return a->modified_ticks > b->modified_ticks;
        if (mode == SortMode::Size && a->file_size != b->file_size)
            return a->file_size > b->file_size;
        if (mode == SortMode::Type && a->type != b->type) return a->type < b->type;
        return a->name < b->name;
    });
    parent.child_order = mode;
    return true;
}

}  // namespace cyxwiz::assets
