#include "archive_extract.h"

#include "atomic_json_file.h"
#include "backend_pack_path.h"
#include "data_input_presentation.h"
#include "portable_name.h"

#include <archive.h>
#include <archive_entry.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string_view>
#include <system_error>
#include <utility>

#ifndef _WIN32
#include <locale.h>  // newlocale, uselocale
#endif
#ifdef __APPLE__
#include <xlocale.h>  // where they are on macOS
#endif

namespace cyxwiz {

namespace {

namespace fs = std::filesystem;
using data_input_view::FormatSize;

constexpr size_t kReadBlockBytes = 1024 * 1024;
// The free space is asked for before a file of at least this size
constexpr uint64_t kLargeFileBytes = 16 * 1024 * 1024;

constexpr char kNotZip[] = "This is not a ZIP file, or it could not be opened.";
constexpr char kDamaged[] = "The ZIP file is damaged and could not be read to its end.";
constexpr char kWriteFailed[] =
    "A file could not be written. Check the free space on the disk and that the folder can be written to.";

struct ReaderCloser {
    void operator()(archive* reader) const { archive_read_free(reader); }
};

#ifndef _WIN32
// libarchive turns a name into the letters of the locale before it gives it
// out, and a program that never set one has "C", with ASCII alone. While this
// lives, the letters of this thread, and of no other, are UTF-8. On a system
// with neither locale a name outside ASCII stays unreadable.
class Utf8Letters {
public:
    Utf8Letters() {
        for (const char* name : {"C.UTF-8", "en_US.UTF-8"}) {
            ours_ = newlocale(LC_CTYPE_MASK, name, nullptr);
            if (ours_) break;
        }
        if (ours_) before_ = uselocale(ours_);
    }
    ~Utf8Letters() {
        if (!ours_) return;
        uselocale(before_);
        freelocale(ours_);
    }
    Utf8Letters(const Utf8Letters&) = delete;
    Utf8Letters& operator=(const Utf8Letters&) = delete;

private:
    locale_t ours_ = nullptr;
    locale_t before_ = nullptr;
};
#endif

// The folder the files go to first; gone again unless it took its final name
class Workplace {
public:
    explicit Workplace(fs::path path) : path_(std::move(path)) {}
    ~Workplace() { Clear(); }
    Workplace(const Workplace&) = delete;
    Workplace& operator=(const Workplace&) = delete;

    // Also clears away what a stopped Engine left there
    bool Make() {
        Clear();
        std::error_code error;
        return fs::create_directory(path_, error) && !error;
    }
    bool RenameTo(const fs::path& folder) { return ReplaceFileWithRetry(path_, folder); }
    const fs::path& Path() const { return path_; }

private:
    void Clear() {
        std::error_code ignored;
        fs::remove_all(path_, ignored);
    }
    fs::path path_;
};

class Extraction {
public:
    Extraction(const fs::path& zip, const fs::path& folder, const ExtractLimits& limits,
               const ExtractProgress& progress, const ExtractFilter& wanted, ExtractAnswer& answer)
        : zip_(zip), folder_(folder), limits_(limits), progress_(progress), wanted_(wanted), answer_(answer),
          work_(fs::path(folder) += kUnpackEnding) {}

    void Run() {
        std::error_code error;
        if (fs::exists(folder_, error) || error) {
            Stop(ExtractOutcome::FileError, "There is a file or folder of that name already.");
            return;
        }
        fs::create_directories(folder_.parent_path(), error);
        if (error || !work_.Make()) {
            Stop(ExtractOutcome::FileError, "The folder for the unpacked files could not be made.");
            return;
        }
        if (!Open() || !TakeAll()) return;
        reader_.reset();
        if (!work_.RenameTo(folder_)) {
            Stop(ExtractOutcome::FileError, "The unpacked folder could not take its place. One of its files may be in use.");
            return;
        }
        answer_.outcome = ExtractOutcome::Ok;
    }

private:
    // Sets why it ended; false, for the callers to return
    bool Stop(ExtractOutcome outcome, std::string message) {
        answer_.outcome = outcome;
        answer_.message = std::move(message);
        return false;
    }

    bool GoOn() {
        return !progress_ || progress_(answer_.files.size(), answer_.bytes) ||
               Stop(ExtractOutcome::Cancelled, "Unpacking was cancelled.");
    }

    bool Open() {
        reader_.reset(archive_read_new());
        if (!reader_ || archive_read_support_filter_none(reader_.get()) != ARCHIVE_OK ||
            archive_read_support_format_zip(reader_.get()) != ARCHIVE_OK)
            return Stop(ExtractOutcome::NotReadable, kNotZip);
        // The names are UTF-8, also in a ZIP that does not say so. One that does
        // is read without this too, so going on is right when it is refused.
        archive_read_set_format_option(reader_.get(), "zip", "hdrcharset", "UTF-8");
#ifdef _WIN32
        const int opened = archive_read_open_filename_w(reader_.get(), zip_.c_str(), kReadBlockBytes);
#else
        const int opened = archive_read_open_filename(reader_.get(), zip_.c_str(), kReadBlockBytes);
#endif
        return opened == ARCHIVE_OK || Stop(ExtractOutcome::NotReadable, kNotZip);
    }

    // The entry's name in UTF-8; nullptr when it is no readable text.
    // libarchive gives none then, or U+FFFD in place of what it cannot read.
    static const char* NameOf(archive_entry* entry) {
        const char* name = archive_entry_pathname_utf8(entry);
        return name && std::string_view(name).find("\xef\xbf\xbd") == std::string_view::npos ? name : nullptr;
    }

    bool TakeAll() {
        for (bool first = true;; first = false) {
            if (!GoOn()) return false;
            archive_entry* entry = nullptr;
            const int next = archive_read_next_header(reader_.get(), &entry);
            if (next == ARCHIVE_EOF) return true;
            // A name it cannot read is a warning; Take says so
            const bool unreadable_name = next == ARCHIVE_WARN && !NameOf(entry);
            if (next != ARCHIVE_OK && !unreadable_name)
                return Stop(ExtractOutcome::NotReadable, first ? kNotZip : kDamaged);
            if (!Take(entry)) return false;
        }
    }

    bool Take(archive_entry* entry) {
        const char* text = NameOf(entry);
        if (!text) return Stop(ExtractOutcome::Refused, "The ZIP file holds a name that is not readable text.");
        std::string given = text;
        if (archive_entry_is_encrypted(entry))
            return Stop(ExtractOutcome::Refused, "The ZIP file is locked with a password, which the Engine does not open.");
        const auto type = archive_entry_filetype(entry);
        if (archive_entry_symlink(entry) || archive_entry_hardlink(entry) || (type != AE_IFREG && type != AE_IFDIR))
            return Stop(ExtractOutcome::Refused,
                        "The ZIP file holds a link or another special file, which the Engine does not unpack: " +
                            NameForMessage(given));
        if (type == AE_IFDIR && given.ends_with('/')) given.pop_back();
        auto [name, problem] = MakeSafePath(given);
        if (problem == PathProblem::Unsafe)
            return Stop(ExtractOutcome::Refused,
                        "The ZIP file holds a name that is not safe on this computer: " + NameForMessage(given));
        if (problem == PathProblem::TooLong)
            return Stop(ExtractOutcome::Refused, "The ZIP file holds a name that is too long to save on this computer.");
        if (static_cast<size_t>(std::count(name.begin(), name.end(), '/')) >= kMaxArchiveDepth)
            return Stop(ExtractOutcome::Refused, "The ZIP file holds too many folders inside each other: the Engine unpacks "
                                                 "paths of at most " + std::to_string(kMaxArchiveDepth) + " parts.");

        const bool file = type == AE_IFREG;
        if (!MakeFolders(name, !file)) return false;
        if (!file) return true;
        const auto folded = AsciiLower(name);
        if (folders_.contains(folded) || !files_.insert(folded).second) return StopAtDoubledName(name);
        if (!IsWithinEntries()) return false;
        if (wanted_ && !wanted_(name)) return true;
        // Two names here can still be one to the disk: only it knows how it
        // compares letters outside ASCII
        std::error_code error;
        if (fs::exists(PlaceOf(name), error)) return StopAtDoubledName(name);
        if (!Write(entry, name)) return false;
        answer_.files.push_back(std::move(name));
        return true;
    }

    bool StopAtDoubledName(const std::string& name) {
        return Stop(ExtractOutcome::Refused, "The ZIP file holds the same name twice: " + name);
    }

    bool IsWithinEntries() {
        return files_.size() + folders_.size() <= limits_.entries ||
               Stop(ExtractOutcome::TooManyEntries,
                    "The ZIP file holds more than " + std::to_string(limits_.entries) + " files and folders.");
    }

    // The folders above `name`, and `name` itself when it is one
    bool MakeFolders(const std::string& name, bool itself) {
        for (size_t end = name.find('/');; end = name.find('/', end + 1)) {
            if (end == std::string::npos && !itself) return true;
            const auto folder = name.substr(0, end);
            const auto folded = AsciiLower(folder);
            if (files_.contains(folded)) return StopAtDoubledName(folder);
            const auto [known, added] = folders_.try_emplace(folded, folder);
            // Another spelling: one folder on Windows, two on Linux
            if (known->second != folder) return StopAtDoubledName(folder);
            if (added) {
                if (!IsWithinEntries()) return false;
                std::error_code error;
                const bool made = fs::create_directory(PlaceOf(folder), error);
                // To the disk it is a file or a folder that is there already
                if (error == std::errc::file_exists || (!error && !made)) return StopAtDoubledName(folder);
                if (error) return Stop(ExtractOutcome::FileError, kWriteFailed);
            }
            if (end == std::string::npos) return true;
        }
    }

    fs::path PlaceOf(const std::string& name) const {
        return runtime::BackendPackIoPath(work_.Path() / runtime::BackendPackNativeRelativePath(name));
    }

    bool StopTooLarge() {
        return Stop(ExtractOutcome::TooLarge,
                    "Unpacked, the ZIP file is larger than the limit of " + FormatSize(limits_.total_bytes) + ".");
    }

    // What the ZIP says about a file stops it early; what arrives decides
    bool FitsAsAnnounced(archive_entry* entry) {
        if (!archive_entry_size_is_set(entry) || archive_entry_size(entry) < 0) return true;
        const auto size = static_cast<uint64_t>(archive_entry_size(entry));
        if (size > limits_.total_bytes - answer_.bytes) return StopTooLarge();
        if (size < kLargeFileBytes) return true;
        std::error_code error;
        const auto disk = fs::space(work_.Path(), error);
        if (!error && disk.available < size)
            return Stop(ExtractOutcome::NoDiskSpace, "The next file needs " + FormatSize(size) + " and the disk has " +
                                                         FormatSize(disk.available) + " free.");
        return true;
    }

    bool Write(archive_entry* entry, const std::string& name) {
        if (!FitsAsAnnounced(entry)) return false;
        std::ofstream file(PlaceOf(name), std::ios::binary | std::ios::trunc);
        if (!file) return Stop(ExtractOutcome::FileError, kWriteFailed);
        uint64_t written = 0;
        for (;;) {
            const void* block = nullptr;
            size_t size = 0;
            la_int64_t offset = 0;
            const int read = archive_read_data_block(reader_.get(), &block, &size, &offset);
            if (read == ARCHIVE_EOF) break;
            // A wrong checksum also ends here, as a warning
            if (read != ARCHIVE_OK || offset < 0 || static_cast<uint64_t>(offset) != written)
                return Stop(ExtractOutcome::NotReadable, kDamaged);
            if (size > limits_.total_bytes - answer_.bytes) return StopTooLarge();
            file.write(static_cast<const char*>(block), static_cast<std::streamsize>(size));
            if (!file) return Stop(ExtractOutcome::FileError, kWriteFailed);
            written += size;
            answer_.bytes += size;
            if (!GoOn()) return false;
        }
        file.close();
        return !file.fail() || Stop(ExtractOutcome::FileError, kWriteFailed);
    }

    const fs::path zip_;
    const fs::path folder_;
    const ExtractLimits limits_;
    const ExtractProgress& progress_;
    const ExtractFilter& wanted_;
    ExtractAnswer& answer_;
    Workplace work_;
    std::unique_ptr<archive, ReaderCloser> reader_;
    // As compared: two names that differ only in case are one file on Windows
    std::set<std::string> files_;
    std::map<std::string, std::string> folders_;  // and each as the ZIP spells it
};

}  // namespace

ExtractAnswer ExtractZip(const fs::path& zip, const fs::path& folder, const ExtractLimits& limits,
                         const ExtractProgress& progress, const ExtractFilter& wanted) {
    ExtractAnswer answer;
    try {
#ifndef _WIN32
        const Utf8Letters for_the_names;
#endif
        // "data/" and "data" are the same folder
        const auto place = fs::absolute(folder.has_filename() ? folder : folder.parent_path());
        Extraction(runtime::BackendPackIoPath(fs::absolute(zip)), runtime::BackendPackIoPath(place), limits, progress,
                   wanted, answer)
            .Run();
    } catch (...) {
        answer.outcome = ExtractOutcome::FileError;
        answer.message = "Unpacking stopped because of an unexpected fault.";
    }
    if (!answer.Ok()) {
        answer.files.clear();
        answer.bytes = 0;
    }
    return answer;
}

}  // namespace cyxwiz
