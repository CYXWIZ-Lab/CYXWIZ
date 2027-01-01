#pragma once
// A downloaded ZIP file unpacked into a folder of its own (TOFIX268 slice
// 268.4). A ZIP is somebody else's data: names that lead out of the folder,
// links and passwords are refused, and the limits count what is really
// written, not what the ZIP says about itself. A name that only this computer
// cannot hold is changed instead (MakeSafePath in portable_name.h): "what?.txt"
// is saved as "what_.txt". Two files that end up with one name refuse the ZIP,
// and so do two spellings of one folder ("Data" and "data"), on every system,
// and a name that is not UTF-8.
//
// Whether a file is a ZIP at all: IsZipFile (plain_text_source.h).

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace cyxwiz {

struct ExtractLimits {
    uint64_t entries = 0;      // files and folders, also a folder that only the name of a file in it tells of
    uint64_t total_bytes = 0;  // of all files together, unpacked
};

// The most parts of one path: folders inside each other, and the file
inline constexpr size_t kMaxArchiveDepth = 64;

// Files finished and bytes written so far; false cancels.
using ExtractProgress = std::function<bool(uint64_t files, uint64_t bytes)>;

enum class ExtractOutcome {
    Ok,
    NotReadable,  // no ZIP file, or a damaged one
    Refused,      // an unreadable, unsafe, too long, too deep or doubled name, a link or a password
    TooManyEntries,
    TooLarge,
    NoDiskSpace,
    Cancelled,
    FileError,
};

struct ExtractAnswer {
    ExtractOutcome outcome = ExtractOutcome::FileError;
    std::string message;             // what went wrong, in plain words
    std::vector<std::string> files;  // paths inside the folder as they are on the disk, UTF-8 with "/"
    uint64_t bytes = 0;              // of all of them

    bool Ok() const { return outcome == ExtractOutcome::Ok; }
};

// Whether a file is wanted, by its path as in ExtractAnswer::files
using ExtractFilter = std::function<bool(const std::string& name)>;

inline constexpr char kUnpackEnding[] = ".cyxunpack";

// Unpacks `zip` into `folder`, which must not exist yet. The files are written
// to "<folder>.cyxunpack" and that folder takes the name when all are there,
// so `folder` is either whole or absent. With `wanted` only the files it says
// yes to are unpacked, and named in the answer; the names and folders of the
// others are looked at all the same. Blocks; does not throw.
ExtractAnswer ExtractZip(const std::filesystem::path& zip, const std::filesystem::path& folder,
                         const ExtractLimits& limits, const ExtractProgress& progress = {},
                         const ExtractFilter& wanted = {});

}  // namespace cyxwiz
