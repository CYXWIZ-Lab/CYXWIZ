#pragma once
// A dataset's files listed, and the chosen ones downloaded into the project
// (TOFIX268 slice 268.3). hub_datasets.h says what to ask for, https_download.h
// sends it and archive_extract.h unpacks a ZIP; this puts them in order. Both
// calls block and do not throw: run them off the GUI thread. The user's token
// is read from the store for one call and wiped when it returns.

#include "credential_store.h"
#include "hub_datasets.h"
#include "https_download.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace cyxwiz::hub {

struct Origin;  // hub_origin.h

// How a request is sent and how time passes; tests put their own here.
struct Sender {
    std::function<HttpsTextAnswer(const HttpsRequest&, const HttpsAccess&, const HttpsProgress&)> text;
    std::function<HttpsFileAnswer(const HttpsRequest&, const std::filesystem::path& target, const HttpsAccess&,
                                  uint64_t max_bytes, const HttpsProgress&)>
        file;
    std::function<void(std::chrono::milliseconds)> pause;
};
// FetchText and DownloadToFile, over connections that stay open between the
// requests: one of these serves one call at a time, on one thread
Sender NetworkSender();

// The longest wait a provider may ask for that is waited out, once in a call
inline constexpr int kLongestWaitSeconds = 300;

enum class Step { List, Download, Check, Unpack };
struct JobProgress {
    Step step = Step::List;
    uint64_t files_listed = 0;  // List
    std::string file;           // the one at hand, as the provider names it
    size_t file_number = 0;     // from 1
    size_t file_count = 0;
    uint64_t bytes_done = 0;   // of all files
    uint64_t bytes_total = 0;  // 0: not known
    uint64_t unpacked = 0;     // Unpack: files so far
    int wait_seconds = 0;      // over 0: the provider asked to wait, and this much is left
    int wait_asked = 0;        // of so many
};
// Called on the calling thread; false cancels.
using JobCallback = std::function<bool(const JobProgress&)>;

struct FileList {
    Source source;  // with the version that was found: the list and the files are of one version
    Details details;
    Listing listing;
    bool parquet_copy = false;  // the Parquet copy of a dataset that a Python script makes
    Failure failure;            // why there is no list
    bool cancelled = false;

    bool Ok() const { return !cancelled && !failure.Failed(); }
    // What its files are of: the version, or the newest file's date where a
    // source has no versions
    std::string Version() const { return source.version.empty() ? listing.newest : source.version; }
};
FileList ListFiles(const Source& source, core::CredentialStore& tokens, const Sender& sender,
                   const JobCallback& progress);
// A list of the one file `path`, from the note on an earlier download, so that
// nobody has to be asked for the whole list. Only for a version that never
// changes; nothing when the note is of another one or does not name the file.
std::optional<FileList> NotedFile(const Source& source, const Origin& note, const std::string& path);

// What DownloadFiles has beside a file for a while: the ZIP that one file came
// in, the folder it is taken out into, and the one that gets what is missing
// from a ZIP's folder
inline constexpr char kWrapEnding[] = ".cyxzip";
inline constexpr char kUnwrapEnding[] = ".cyxone";
inline constexpr char kAgainEnding[] = ".cyxagain";

// Where the files of this list go
std::filesystem::path VersionFolder(const FileList& list, const std::filesystem::path& datasets_folder);
// Whether a Data Input on this computer can open a file of this whole path.
// What is saved can be deeper than that: the downloads take longer paths.
bool CanBeRead(const std::filesystem::path& place);

struct DownloadOrder {
    std::shared_ptr<const FileList> list;
    std::vector<size_t> chosen;             // places in list->listing.files
    std::filesystem::path datasets_folder;  // the project's
    // A download that turns out larger stops there, for the user to be asked
    // (DownloadResult::over_limit); 0 when they said yes.
    uint64_t ask_above_bytes = 0;
};
struct SavedFile {
    std::string path;             // the provider's name for it
    std::filesystem::path place;  // the file
    // Nothing was downloaded or unpacked: it was here as source.json says, and
    // so were all files of a ZIP
    bool was_here = false;
    // A ZIP's own folder; "" for any other file, and for a ZIP that cannot be unpacked
    std::filesystem::path folder;
    std::vector<std::string> members;  // the files in it, UTF-8 with "/"
    // Why a ZIP has no folder of files, or with a folder why what is missing in
    // it did not come back; "" for an unpacked ZIP and for any other file
    std::string not_unpacked;
};
struct DownloadResult {
    std::filesystem::path folder;  // of this version, with source.json
    std::vector<SavedFile> files;  // the finished ones, also when a later one failed
    std::string over_limit;        // the file at which ask_above_bytes was passed
    // Its place in the list when it stopped at a file: a part of it may be here
    std::optional<size_t> stopped_at;
    Failure failure;
    bool cancelled = false;

    bool Ok() const { return !cancelled && !failure.Failed() && over_limit.empty(); }
};
// Each file goes to <VersionFolder>/<File::Local>, a ZIP's files also to a
// folder beside it. A file that is there already, as source.json describes it,
// is not downloaded again, and a file that is gone from a ZIP's folder comes
// back from the ZIP; other files in that folder are nobody's business. A ZIP
// that can never be unpacked, such as one with a password or one over the
// limits for what it holds, is a finished file without a folder: it stays,
// source.json and SavedFile::not_unpacked say why,
// and the files after it are still fetched. It is tried again only when it is
// downloaded again. A full disk or a cancel while a ZIP is unpacked ends the
// call; the ZIP stays, and the next call goes on with the unpacking. A
// cancelled file keeps its part for the next time (DownloadToFile). Refused
// before anything is asked for: a file whose path is too long (CanBeRead), and
// more than the disk has room for. One call at a time for one version: a second
// one says so and does nothing.
DownloadResult DownloadFiles(const DownloadOrder& order, core::CredentialStore& tokens, const Sender& sender,
                             const JobCallback& progress);
// The files of the list that have a part of them on this disk, by their places
// in it: what a download left that was stopped, also before the Engine was
// started anew. It asks the disk about each file, so not on the GUI thread.
std::set<size_t> PartsOf(const FileList& list, const std::filesystem::path& datasets_folder);
// Deletes the parts that unfinished downloads of these files left, when the
// user goes on without them. Deletes nothing while a download of that version
// runs: PartsOf finds what is left after it.
void GiveUp(const DownloadOrder& order);

}  // namespace cyxwiz::hub
