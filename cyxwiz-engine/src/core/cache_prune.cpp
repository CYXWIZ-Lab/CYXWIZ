#include "cache_prune.h"

#include "parquet_backed_dataset.h"
#include "path_text.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cwctype>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace cyxwiz {

namespace fs = std::filesystem;

namespace {

struct CacheFile {
    fs::path path;
    uint64_t size = 0;
    fs::file_time_type written{};
};

bool IsTemp(const fs::path& p) {
    return p.filename().native().find(fs::path(".tmp.").native()) != fs::path::string_type::npos;
}

// The files the rule covers, with their size and time; a day-old temp file
// is removed on the way (it was left by a crash).
std::vector<CacheFile> ListFiles(const CacheFolder& folder, bool drop_stale_temps) {
    std::vector<CacheFile> files;
    std::error_code ec;
    if (folder.path.empty() || !fs::is_directory(folder.path, ec)) return files;
    for (fs::directory_iterator it(folder.path, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code entry_ec;
        if (!it->is_regular_file(entry_ec)) continue;
        const fs::path& p = it->path();
        if (IsTemp(p)) {
            const auto written = fs::last_write_time(p, entry_ec);
            if (drop_stale_temps && !entry_ec && fs::file_time_type::clock::now() - written > std::chrono::hours(24))
                fs::remove(p, entry_ec);
            continue;
        }
        if (!folder.extension.empty() && p.extension() != folder.extension) continue;
        CacheFile f;
        f.path = p;
        f.size = it->file_size(entry_ec);
        if (entry_ec) f.size = 0;
        f.written = fs::last_write_time(p, entry_ec);
        if (entry_ec) continue;
        files.push_back(std::move(f));
    }
    return files;
}

std::mutex held_mutex;
std::multiset<fs::path::string_type>& Held() {
    static auto* held = new std::multiset<fs::path::string_type>();  // never destroyed: sets may outlive statics
    return *held;
}

// One spelling per file, lossless (the native string, never string(), which
// throws on Windows outside the code page): the absolute, normal form, its
// existing part resolved; on Windows, whose file names ignore case, lower
// case. A set opened from ProjectCacheDir and the prune's walk of
// <project>/cache/audio then name the file the same.
fs::path::string_type HeldName(const fs::path& p) {
    std::error_code ec;
    fs::path full = fs::weakly_canonical(p, ec);
    if (ec) full = fs::absolute(p, ec);
    if (ec) full = p;
    fs::path::string_type name = full.lexically_normal().native();
#ifdef _WIN32
    std::transform(name.begin(), name.end(), name.begin(), [](wchar_t c) { return static_cast<wchar_t>(std::towlower(c)); });
#endif
    return name;
}

bool InUse(const CacheFolder& folder, const fs::path& p) {
    return (folder.in_use && folder.in_use(p)) || CacheFileHeld(p);
}

}  // namespace

void HoldCacheFile(const fs::path& path) {
    auto name = HeldName(path);  // file system calls outside the lock
    const std::lock_guard<std::mutex> lock(held_mutex);
    Held().insert(std::move(name));
}

void ReleaseCacheFile(const fs::path& path) {
    const auto name = HeldName(path);
    const std::lock_guard<std::mutex> lock(held_mutex);
    auto& held = Held();
    const auto it = held.find(name);
    if (it != held.end()) held.erase(it);
}

bool CacheFileHeld(const fs::path& path) {
    const auto name = HeldName(path);
    const std::lock_guard<std::mutex> lock(held_mutex);
    return Held().count(name) > 0;
}

CacheFolderUsage MeasureCacheFolder(const CacheFolder& folder) {
    CacheFolderUsage usage;
    for (const auto& f : ListFiles(folder, false)) {
        ++usage.files;
        usage.bytes += f.size;
    }
    return usage;
}

CachePruneResult PruneCacheFolder(const CacheFolder& folder, uint64_t max_bytes, int max_age_days) {
    // Loads on other threads prune too; one walk at a time.
    static std::mutex prune_mutex;
    std::lock_guard<std::mutex> lock(prune_mutex);
    CachePruneResult result;
    auto files = ListFiles(folder, true);
    if (files.empty()) return result;

    // Oldest first: the age pass removes from the front, the size pass then
    // continues there.
    std::sort(files.begin(), files.end(), [](const CacheFile& a, const CacheFile& b) { return a.written < b.written; });
    uint64_t total = 0;
    for (const auto& f : files) total += f.size;
    const auto cutoff = fs::file_time_type::clock::now() - std::chrono::hours(24) * max_age_days;
    for (const auto& f : files) {
        const bool expired = f.written < cutoff;
        const bool newest_kept = folder.keep_newest && &f == &files.back();
        if (!expired && (total <= max_bytes || newest_kept)) {
            ++result.kept;
            result.kept_bytes += f.size;
            continue;
        }
        std::error_code ec;
        if (InUse(folder, f.path)) {
            ++result.in_use;
        } else if (fs::remove(f.path, ec) && !ec) {
            ++result.removed;
            result.freed_bytes += f.size;
            total -= std::min(total, f.size);
            continue;
        }
        ++result.kept;
        result.kept_bytes += f.size;
    }
    if (result.removed > 0)
        spdlog::info("Cache {}: removed {} file(s) ({:.1f} MB), {} kept ({:.1f} MB)", PathText(folder.path),
                     result.removed, result.freed_bytes / (1024.0 * 1024.0), result.kept,
                     result.kept_bytes / (1024.0 * 1024.0));
    return result;
}

CachePruneResult ClearCacheFolder(const CacheFolder& folder) {
    CachePruneResult result;
    for (const auto& f : ListFiles(folder, true)) {
        std::error_code ec;
        if (!InUse(folder, f.path) && fs::remove(f.path, ec) && !ec) {
            ++result.removed;
            result.freed_bytes += f.size;
        } else {
            if (InUse(folder, f.path)) ++result.in_use;
            ++result.kept;
            result.kept_bytes += f.size;
        }
    }
    return result;
}

std::vector<NamedCacheFolder> PreparedDataCacheFolders(
    const fs::path& project_root, const std::function<bool(const fs::path&)>& in_use) {
    std::vector<NamedCacheFolder> folders;
    const auto add = [&](std::string label, std::string detail, fs::path path) {
        NamedCacheFolder f;
        f.label = std::move(label);
        f.detail = std::move(detail);
        f.folder.path = std::move(path);
        f.folder.in_use = in_use;
        folders.push_back(std::move(f));
    };
    add("Temporary (this PC)", "Parquet copies of files too large for memory", ParquetBackedDataset::GetCacheDir());
    if (!project_root.empty()) {
        add("Prepared inputs (this project)", "Data Input copies, reused the next time a file loads",
            project_root / "cache" / "ingestion");
        add("Streamed preparations (this project)", "the output of preparing data kept on disk, written again each run",
            project_root / "cache" / "materialized" / "streamed");
        add("Prepared audio (this project)",
            "what each recording of an audio Data Input holds and the features computed from it once, reused while the "
            "recordings and the settings are the same",
            project_root / "cache" / "audio");
        folders.back().folder.extension.clear();  // measured and cleared whole
        folders.back().rules = AudioCacheRules(folders.back().folder.path, in_use);
    }
    return folders;
}

std::vector<CacheFolder> AudioCacheRules(const fs::path& folder, const std::function<bool(const fs::path&)>& in_use) {
    CacheFolder manifests;
    manifests.path = folder;
    manifests.extension = ".cyxaudio";  // audio_manifest.cpp
    manifests.in_use = in_use;
    CacheFolder sets = manifests;
    sets.extension = ".arrow";  // prepared_audio_set.cpp
    sets.keep_newest = true;
    return {manifests, sets};
}

CachePruneResult PruneNamedCacheFolder(const NamedCacheFolder& cache, uint64_t max_bytes, int max_age_days) {
    if (cache.rules.empty()) return PruneCacheFolder(cache.folder, max_bytes, max_age_days);
    CachePruneResult total;
    for (const CacheFolder& rule : cache.rules) {
        const CachePruneResult r = PruneCacheFolder(rule, max_bytes, max_age_days);
        total.removed += r.removed;
        total.freed_bytes += r.freed_bytes;
        total.kept += r.kept;
        total.kept_bytes += r.kept_bytes;
        total.in_use += r.in_use;
    }
    return total;
}

}  // namespace cyxwiz
