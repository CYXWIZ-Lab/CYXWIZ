#pragma once
// Where downloaded files came from (TOFIX268 slice 268.3): source.json in the
// folder of one version of a dataset. It says the provider, the dataset, its
// version and licence, and of each file its size and SHA-256, so that a second
// download fetches only what is missing or changed. It never holds a token or
// a web address.

#include "hub_datasets.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>

namespace cyxwiz::hub {

inline constexpr char kOriginFileName[] = "source.json";

struct OriginFile {
    uint64_t bytes = 0;
    std::string sha256;
    // The size the provider's list gave, when it gave one. Kaggle can send a
    // file packed, so it need not be `bytes`.
    std::optional<uint64_t> listed_bytes;
    int64_t downloaded_at = 0;  // Unix time
    // The file's own write time, in the system's count; 0 when it is not known.
    // With it and the size as they were, the file is taken as unchanged; else
    // its SHA-256 decides.
    int64_t written_at = 0;
    // It still is the ZIP that the provider sent it in: the download ended
    // before it was out of it. As the note says: the file itself may be no such
    // ZIP.
    bool packed = false;
    std::string unpacked;  // a ZIP's folder of files, beside it; "" when there is none
    // Of the names in that folder when it held all of the ZIP's files
    std::string unpacked_digest;
    // Why a ZIP has no such folder and will never get one; "" when it was not
    // tried or can be tried again. Read back it is one short line, whoever wrote
    // the note (kMostNotUnpackedBytes).
    std::string not_unpacked;
};
// The Engine's own reasons are shorter, also one that names a path of kMaxSafePathBytes
inline constexpr size_t kMostNotUnpackedBytes = 500;
struct Origin {
    std::string provider;  // ProviderId
    std::string id;
    std::string version;  // FileList::Version
    std::string license;  // "" when the provider names none (TakeLicense)
    std::map<std::string, OriginFile> files;  // by the provider's path
};

// A note of kMaxFiles files is smaller, also when each has the longest path
inline constexpr uint64_t kMostNoteBytes = 128 * 1024 * 1024;
// Nothing when there is no note in `folder`, it is larger than that or it
// cannot be read. It does not ask who wrote it: OriginOf does.
std::optional<Origin> ReadOrigin(const std::filesystem::path& folder, uint64_t most_bytes = kMostNoteBytes);
bool WriteOrigin(const std::filesystem::path& folder, const Origin& origin);

// What a file or folder on this computer was downloaded as
struct Downloaded {
    std::string provider;  // these four as in Origin
    std::string id;
    std::string version;
    std::string license;
    // The provider's path: a file's; the ZIP's for what was unpacked from it; a
    // folder's with "/" at its end, "" for the dataset's own folder
    std::string file;
    int64_t at = 0;  // Unix time; the last file's of a folder
    std::filesystem::path folder;  // that has the note
    std::string local;  // where it lies in that folder, UTF-8 with "/"; "" for that folder itself
    // False: the note does not name it. It lies in a download's folder all the
    // same, so it may be of that dataset; `file` is then where it lies.
    bool listed = true;
};
// By one note, NoteFolderOf's; nothing when it came from elsewhere. The note
// counts only in the DownloadFolder of what it names. Any thread; the notes
// read last stay in memory.
std::optional<Downloaded> OriginOf(const std::filesystem::path& place);
// The one folder whose note decides where `place`, a whole path, came from: of
// the folders on the way to it that lie as a version's does and have a
// source.json, the highest. One below it came with the dataset, which can hold
// a source.json of its own, so it is not even opened. "" when there is none.
std::filesystem::path NoteFolderOf(const std::filesystem::path& place);

// The source that a Data Input's settings or a note name. They come from a file
// that anybody can have written: nothing when no request could be made of them.
std::optional<Source> SavedSource(const std::string& provider, const std::string& id, const std::string& version);
// The other way round: the short name that ParseSource reads as this source
std::string TypedName(const Source& source);

}  // namespace cyxwiz::hub
