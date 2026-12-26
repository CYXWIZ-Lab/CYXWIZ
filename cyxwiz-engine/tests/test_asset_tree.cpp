#include "core/asset_tree.h"
#include "core/data_input_external_formats.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {
namespace fs = std::filesystem;
using namespace cyxwiz::assets;

void Check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void Write(const fs::path& path, const char* content = "fixture") {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    out << content;
    out.close();
    Check(bool(out), "fixture write");
}

AssetItem& Child(AssetItem& parent, std::string_view name) {
    for (const auto& child : parent.children)
        if (child->name == name) return *child;
    throw std::runtime_error("missing " + std::string(name));
}

std::size_t Recount(const AssetItem& item) {
    std::size_t count = item.is_directory ? 0 : 1;
    for (const auto& child : item.children) count += Recount(*child);
    return count;
}
}  // namespace

int main() try {
    using namespace cyxwiz::assets;
    {
        AssetItem a, z, folder;
        a.absolute_path = "a";
        z.absolute_path = "z";
        folder.is_directory = true;
        Check(PreviewSelection({&a, &z}, &z) == &z, "prefer the selected click target");
        Check(PreviewSelection({&folder, &z, &a}, &folder) == &a, "deterministic file when a folder is clicked");
        Check(PreviewSelection({&folder, &z}, &a) == &z, "do not preview a deselected file");
        Check(!PreviewSelection({&folder}, nullptr), "folders alone have no file preview");
    }

    using Clock = std::chrono::steady_clock;
    const auto root = fs::temp_directory_path() /
        ("asset_tree_" + std::to_string(Clock::now().time_since_epoch().count()));
    Check(fs::create_directory(root), "unique project root");
    struct Cleanup {
        fs::path root;
        ~Cleanup() {
            cyxwiz::data_input::SetExternalFormatSource({});
            std::error_code ignored;
            fs::remove_all(root, ignored);
        }
    } cleanup{root};

    Write(root / "project.cyxwiz");
    Write(root / "data" / "Batch.CSV");
    Write(root / ".hidden" / "hidden.txt");
    Write(root / "cache" / "internal.txt");
    Write(root / "python" / "Lib" / "env.py");
    Write(root / "first.tmp");
    Write(root / "sample.ext25");
    Write(root / "other.xyz");
    int lists = 0;
    cyxwiz::data_input::SetExternalFormatSource({[&] {
        ++lists;
        return std::vector<cyxwiz::data_input::ExternalFormat>{{"plugin:example", "Example", {"ext25"}, "1"}};
    }, {}});

    ProjectScan scan{root.string(), false, true};
    auto tree = ReadProjectTree(scan, SortMode::Name);
    Check(tree.root && tree.files == 6 && Recount(*tree.root) == tree.files, "filtered file count");
    Check(tree.root->children.front()->name == "cache", "folders first, sorted by name");
    Check(Child(*tree.root, "sample.ext25").type == AssetType::Dataset, "external format");
    auto& folder = Child(*tree.root, "data");
    const auto& csv = Child(folder, "Batch.CSV");
    Check(csv.type == AssetType::Dataset && csv.file_size == 7 &&
          csv.relative_path == (fs::path("data") / "Batch.CSV").string(), "dataset metadata");
    Check(ProjectDiskSignature(scan) == tree.signature && lists == 1, "scan baseline and one format list");

    FilterTree(*tree.root, "AtCh");
    Check(folder.matches_filter && csv.matches_filter &&
          !Child(*tree.root, "python").matches_filter, "matching ancestor and sibling");
    const auto matches = SelectionRows(*tree.root, true);
    Check(matches.size() == 1 && matches.front() == &csv, "filtered selection omits context folders");
    FilterTree(*tree.root, "e");
    const auto results = SelectionRows(*tree.root, true);
    Check(results.size() >= 3, "multiple results");
    const auto range = SelectionRows(*tree.root, true, results.back(), results[1]);
    Check(range.size() == results.size() - 1 && range.front() == results[1] &&
          range.back() == results.back(), "reverse range excludes nonmatching siblings");
    Check(SelectionRows(*tree.root, true, results.front(), matches.front()).empty(),
          "a hidden anchor does not select other rows");
    FilterTree(*tree.root, "");
    Check(Child(*tree.root, "python").matches_filter, "clear filter");
    Check(SelectionRows(*tree.root, false).size() == tree.root->children.size(),
          "clearing a filter restores collapsed folders");
    PreviewKey key;
    key.Capture(csv);
    Check(key.Matches(csv) && FindAsset(*tree.root, csv.absolute_path) == &csv, "preview identity");
    const auto csv_path = csv.absolute_path;
    const auto folder_stamp = fs::last_write_time(root / "data");
    fs::last_write_time(root / "data", folder_stamp - std::chrono::seconds(10));
    Check(ProjectDiskSignature(scan) == tree.signature, "directory timestamp settling after writes");
    const auto file_stamp = fs::last_write_time(root / "data" / "Batch.CSV");
    fs::last_write_time(root / "data" / "Batch.CSV", file_stamp - std::chrono::seconds(10));
    Check(ProjectDiskSignature(scan) != tree.signature, "timestamp changes on same-size files still count");
    tree = ReadProjectTree(scan, SortMode::Name);
    const auto* edited = FindAsset(*tree.root, csv_path);
    Check(edited && !key.Matches(*edited), "same-size edit invalidates preview");
    key.Capture(*edited);
    ++key.bytes;
    Check(!key.Matches(*edited), "size change with preserved timestamp");
    key.Capture(*edited);
    ++key.ticks;
    Check(!key.Matches(*edited), "single tick change under the same display minute");
    Write(root / "cache" / "new.bin");
    Write(root / "python" / "Lib" / "installed.py");
    Write(root / ".hidden" / "new.txt");
    Write(root / "second.tmp");
    Check(ProjectDiskSignature(scan) == tree.signature, "setup and generated files do not trigger scans");
    Write(root / "data" / "new.py");
    Check(ProjectDiskSignature(scan) != tree.signature, "ordinary edits during setup");
    tree = ReadProjectTree(scan, SortMode::Type);
    Check(tree.files == 10 && tree.signature == ProjectDiskSignature(scan), "manual refresh during setup");
    scan.setting_up_python = false;
    Check(ProjectDiskSignature(scan) != tree.signature, "completed environment detected");
    tree = ReadProjectTree(scan, SortMode::Size);
    Write(root / "python" / "Lib" / "installed.py", "changed size");
    Check(ProjectDiskSignature(scan) != tree.signature, "python folder watched after setup");
    scan.show_hidden = true;
    tree = ReadProjectTree(scan, SortMode::Date);
    Check(tree.files == 12 && tree.signature == ProjectDiskSignature(scan), "toggle hidden and refresh");
    fs::rename(root / "other.xyz", root / "renamed.xyz");
    Check(ProjectDiskSignature(scan) != tree.signature, "rename since scan before first probe");
    tree = ReadProjectTree(scan, SortMode::Name);
    fs::remove(root / "renamed.xyz");
    Check(ProjectDiskSignature(scan) != tree.signature, "deleted file");
    Check(!ReadProjectTree(scan, SortMode::Name, [](std::size_t n) { return n == 2; }).root,
          "cancelled work must not publish a partial tree");

    // Measure deterministic work counts. Avoid elapsed time thresholds on busy hosts.
    for (int i = 0; i < 1000; ++i)
        Write(root / "python" / "Lib" / ("module" + std::to_string(i) + ".py"));
    const auto start = Clock::now();
    tree = ReadProjectTree(scan, SortMode::Name);
    const auto loaded = Clock::now();
    Check(tree.files == 1011, "large tree count");
    std::size_t watched = 0, pending = 0;
    Check(ProjectDiskSignature(scan, [&](std::size_t) { ++watched; return false; }) == tree.signature,
          "large baseline");
    const auto probed = Clock::now();
    scan.setting_up_python = true;
    ProjectDiskSignature(scan, [&](std::size_t) { ++pending; return false; });
    const auto skipped = Clock::now();
    Check(watched >= pending + 1000, "pending setup avoids walking environment dependencies");
    auto ms = [](auto duration) { return std::chrono::duration<double, std::milli>(duration).count(); };
    std::cout << "Files " << tree.files << ", scan ms " << ms(loaded - start)
              << ", normal probe entries " << watched << " ms " << ms(probed - loaded)
              << ", setup probe entries " << pending << " ms " << ms(skipped - probed) << '\n';
    auto& library = Child(Child(*tree.root, "python"), "Lib");
    const auto switch_start = Clock::now();
    Check(SortFolder(*tree.root, SortMode::Size), "new sort order applied to open folder");
    const auto switch_end = Clock::now();
    Check(library.child_order == SortMode::Name, "closed folder retains previous order until opened");
    Check(!SortFolder(*tree.root, SortMode::Size), "unchanged order skips sorting");
    Check(SortFolder(library, SortMode::Size), "newly opened folder gets requested order");
    Check(library.children.front()->name == "installed.py", "largest file first");
    auto& first = *library.children[0];
    auto& second = *library.children[1];
    first.modified_time = second.modified_time = "2026-12-17 10:30";
    first.modified_ticks = 41;
    second.modified_ticks = 42;
    for (std::size_t i = 2; i < library.children.size(); ++i)
        library.children[i]->modified_ticks = 40;
    SortFolder(library, SortMode::Date);
    Check(library.children.front().get() == &second, "date sort uses sub-minute timestamps");
    std::cout << "Root sort entries " << tree.root->children.size()
              << ", deferred folder entries " << library.children.size()
              << ", root sort ms " << ms(switch_end - switch_start) << '\n';
    std::cout << "Asset tree checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
