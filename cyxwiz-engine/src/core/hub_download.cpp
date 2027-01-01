#include "hub_download.h"

#include "archive_extract.h"
#include "archive_text_source.h"
#include "atomic_json_file.h"
#include "backend_pack_path.h"
#include "data_input_presentation.h"
#include "hub_origin.h"
#include "path_claim.h"
#include "path_text.h"
#include "plain_text_source.h"
#include "portable_name.h"
#include "sha256_digest.h"

#include <algorithm>
#include <ctime>
#include <exception>
#include <set>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

namespace cyxwiz::hub {

namespace {

namespace fs = std::filesystem;
using data_input_view::FormatSize;
using Clock = std::chrono::steady_clock;

constexpr std::string_view kZipEnding = ".zip";
// A ZIP that grows more than this, over the first bytes, is made to fill a disk
constexpr uint64_t kMostUnpackedTimes = 200;
constexpr uint64_t kAlwaysUnpackedBytes = 1024ull * 1024 * 1024;
constexpr uint64_t kMostUnpackedFiles = 2'000'000;
// The note is written whole each time: a long one less often, so that writing
// it takes at most one part in so many of the time
constexpr auto kNoteEvery = std::chrono::seconds(2);
constexpr int kNoteShare = 20;
#ifdef _WIN32
// Windows opens no longer path without the prefix that Disk gives it, and the
// readers of the Data Input use none
constexpr size_t kMostPathLetters = 259;
#endif
// What the Data Input dialog's path fields hold (node_config_dialog.h)
constexpr size_t kMostPathBytes = 511;

constexpr char kFault[] = "The download stopped because of an unexpected fault.";
constexpr char kWriteFailed[] =
    "A file could not be written. Check the free space on the disk and that the folder can be written to.";

const char* TokenName(Provider provider) {
    return provider == Provider::Kaggle ? core::kKaggleTokenName : core::kHuggingFaceTokenName;
}

// For the calls that open, move or delete: Windows takes long paths only so
fs::path Disk(const fs::path& path) { return runtime::BackendPackIoPath(fs::absolute(path)); }

fs::path PlaceOf(const fs::path& version_folder, const std::string& local) {
    return (version_folder / PathFromText(local)).make_preferred();
}
fs::path Beside(const fs::path& place, const char* ending) { return fs::path(place) += ending; }

// 0 when it cannot be read
int64_t WrittenAt(const fs::path& place) {
    std::error_code error;
    const auto time = fs::last_write_time(Disk(place), error);
    return error ? 0 : static_cast<int64_t>(time.time_since_epoch().count());
}

bool IsZipName(const std::string& path) { return AsciiLower(path).ends_with(kZipEnding); }

// Kaggle can send a file as a ZIP that holds just that file. Any other ZIP is
// the file itself: some formats, such as .xlsx, are ZIPs.
bool CameInZip(const fs::path& sent, const File& file) {
    if (IsZipName(file.Local()) || !IsZipFile(sent)) return false;
    try {
        const auto members = ListZipFileMembers(sent, 1);
        return members.size() == 1 && LastPathPart(members.front()) == LastPathPart(file.path);
    } catch (const std::exception&) {
        return false;  // it holds more, or is no whole ZIP
    }
}

// Such a ZIP will never be unpacked, however often it is tried. One that the
// user chose stays as it is (TakeOut); one that a file only came in goes, for
// the file to be downloaded again (Unwrap).
bool IsUseless(const ExtractAnswer& answer) {
    return answer.outcome == ExtractOutcome::Refused || answer.outcome == ExtractOutcome::NotReadable;
}

// A ZIP of the list that stays without a folder of files: one that is of no
// use, and one that holds more than the Engine unpacks. The limits are of the
// ZIP itself (Extract), so it would end the same way every time.
bool StaysPacked(const ExtractAnswer& answer) {
    return IsUseless(answer) || answer.outcome == ExtractOutcome::TooManyEntries ||
           answer.outcome == ExtractOutcome::TooLarge;
}

// Names that differ in the list can be one name to the disk only through
// letters outside ASCII or a short name of Windows, such as LONGNA~1.CSV
bool MayBeAnotherName(const std::string& local) {
    return std::any_of(local.begin(), local.end(), [](char c) { return c == '~' || static_cast<unsigned char>(c) > 127; });
}

std::vector<std::string> FilesIn(const fs::path& folder) {
    std::vector<std::string> files;
    std::error_code error;
    for (fs::recursive_directory_iterator entry(folder, error), end; !error && entry != end; entry.increment(error)) {
        std::error_code ignored;
        if (entry->is_regular_file(ignored)) files.push_back(GenericPathText(entry->path().lexically_relative(folder)));
    }
    std::sort(files.begin(), files.end());
    return files;
}

// Of the names of a folder's files, in order
std::string DigestOf(const std::vector<std::string>& names) {
    Sha256Hasher hasher;
    std::string digest;
    std::string error;
    for (const auto& name : names)
        if (!hasher.Update(name, error) || !hasher.Update("\n", error)) return {};
    return hasher.Finish(digest, error) ? digest : std::string();
}

// What both calls need: the token, the way to the network, and the wait
class Job {
public:
    Job(Provider provider, core::CredentialStore& tokens, const Sender& sender, const JobCallback& progress)
        : sender_(sender), progress_(progress), token_(tokens.Read(TokenName(provider))) {
        access_.token = token_.secret.View();
        access_.token_hosts = ProviderHosts(provider);
    }
    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;

protected:
    bool GoOn() const { return !progress_ || progress_(now_); }
    bool WithToken() const { return !access_.token.empty(); }

    Failure Explain(const Source& source, const HttpsAnswer& answer) const {
        auto failure = ExplainFailure(source, answer, WithToken());
        const bool access = failure.problem == Problem::Token || failure.problem == Problem::AccessNotGranted ||
                            failure.problem == Problem::NotFound;
        if (access && token_.state == core::CredentialRead::State::Failed)
            failure.message += " Your saved token could not be read, so none was sent.";
        return failure;
    }

    // Sends, and once more after the wait when the provider asks for one. It
    // is waited out once in a whole call; the next refusal is final.
    template <typename Send>
    auto AskTwice(const Send& send) {
        auto answer = send();
        if (answer.outcome != HttpsOutcome::TooManyRequests || waited_ || answer.retry_after_seconds <= 0 ||
            answer.retry_after_seconds > kLongestWaitSeconds)
            return answer;
        waited_ = true;
        if (Wait(answer.retry_after_seconds)) return send();
        answer.outcome = HttpsOutcome::Cancelled;
        return answer;
    }

    const Sender& sender_;
    const JobCallback& progress_;
    const core::CredentialRead token_;
    HttpsAccess access_;  // its token points into token_
    JobProgress now_;

private:
    bool Wait(int seconds) {
        constexpr int kLooksPerSecond = 4;  // for a cancel
        now_.wait_asked = seconds;
        for (now_.wait_seconds = seconds; now_.wait_seconds > 0; --now_.wait_seconds) {
            for (int look = 0; look < kLooksPerSecond; ++look) {
                if (!GoOn()) {
                    now_.wait_seconds = 0;
                    return false;
                }
                sender_.pause(std::chrono::milliseconds(1000 / kLooksPerSecond));
            }
        }
        return GoOn();
    }

    bool waited_ = false;
};

class ListJob : public Job {
public:
    using Job::Job;

    FileList Run(const Source& source) {
        FileList list;
        list.source = source;
        list.details = KnownDetails(source);
        if (!Read(list)) return list;
        list.failure = CheckListing(list.source, list.listing);
        if (list.failure.problem != Problem::LoadingScript) return list;

        // The Engine runs no downloaded code; the provider's Parquet files of
        // the same rows need none
        FileList copy;
        copy.source = ParquetCopy(source);
        copy.details = list.details;
        copy.details.version = copy.source.version;
        copy.parquet_copy = true;
        if (Read(copy)) copy.failure = CheckListing(copy.source, copy.listing);
        if (copy.failure.Failed())
            copy.failure.message = "A Python script puts this dataset together, and the Engine does not run it. " +
                                   copy.failure.message;
        return copy;
    }

private:
    HttpsTextAnswer Ask(const HttpsRequest& request) {
        return AskTwice([&] { return sender_.text(request, access_, [this](uint64_t, uint64_t) { return GoOn(); }); });
    }

    // The details, then every page of the list. False: `list` says why not.
    bool Read(FileList& list) {
        const auto requests = DetailsRequests(list.source);
        for (size_t i = 0; i < requests.size(); ++i) {
            const auto answer = Ask(requests[i]);
            if (Cancelled(answer, list)) return false;
            list.failure = answer.Ok() ? ReadDetails(list.source, answer.text, WithToken(), list.details)
                                       : Explain(list.source, answer);
            // Only the first answer is needed: without a later one the licence is not known
            if (list.failure.Failed() && (i == 0 || list.failure.problem == Problem::TooManyRequests)) return false;
            list.failure = {};
        }
        if (list.source.kind != Kind::KaggleCompetition) list.source.version = list.details.version;

        auto& listing = list.listing;
        do {
            const auto answer = Ask(FilesRequest(list.source, listing.next_page));
            if (Cancelled(answer, list)) return false;
            list.failure = answer.Ok() ? AppendPage(list.source, answer.text, answer.link, WithToken(), listing)
                                       : Explain(list.source, answer);
            if (list.failure.Failed()) return false;
            now_.files_listed = listing.files.size();
        } while (!listing.next_page.empty());
        // The list stays in memory for as long as the user looks at it
        listing.taken.clear();
        listing.pages.clear();
        return true;
    }

    static bool Cancelled(const HttpsAnswer& answer, FileList& list) {
        list.cancelled = answer.outcome == HttpsOutcome::Cancelled;
        return list.cancelled;
    }
};

class DownloadJob : public Job {
public:
    using Job::Job;

    DownloadResult Run(const DownloadOrder& order) {
        const FileList& list = *order.list;
        result_.folder = VersionFolder(list, order.datasets_folder);
        // Two downloads into one folder would write its source.json, and the
        // same files, over each other
        const PathClaim claim(Disk(result_.folder));
        if (!claim.Taken()) {
            Fail("Files of this dataset are being downloaded already. Background Tasks shows it. Wait until that is done, "
                 "then try again.");
            return std::move(result_);
        }
        origin_ = ReadOrigin(result_.folder).value_or(Origin{});
        origin_.provider = ProviderId(list.source.From());
        origin_.id = list.source.id;
        origin_.version = list.Version();
        if (!list.details.license.empty()) origin_.license = list.details.license;

        now_.step = Step::Download;
        now_.file_count = order.chosen.size();
        try {
            if (CanAllBeRead(order) && HasRoom(order)) TakeAll(order);
        } catch (const std::exception&) {
            Fail(kFault);  // the files finished before it, and where it stopped, stay in the result
        }
        SaveNote();
        return std::move(result_);
    }

private:
    // The Stop calls return false, for their callers to return
    bool Stop(Failure failure) {
        result_.failure = std::move(failure);
        return false;
    }
    bool Fail(std::string message) { return Stop({Problem::Other, std::move(message), {}}); }
    bool StopAsCancelled() {
        result_.cancelled = true;
        return false;
    }

    // Before anything is asked for: what no Data Input could open is of no use
    bool CanAllBeRead(const DownloadOrder& order) {
        for (const size_t place : order.chosen) {
            const auto& file = order.list->listing.files.at(place);
            if (!CanBeRead(PlaceOf(result_.folder, file.Local())))
                return Fail("The path to " + file.path +
                            " would be too long for a Data Input to open on this computer. Move the project to a folder with "
                            "a shorter path, then try again.");
        }
        return true;
    }

    // Adds up what the list says of the chosen files, and stops in words what
    // the disk has no room for, before anything is asked for. A file that is
    // here as noted needs none, and one with a kept part needs less.
    bool HasRoom(const DownloadOrder& order) {
        const auto& files = order.list->listing.files;
        uint64_t all = 0;
        bool known = true;
        for (const size_t place : order.chosen) {
            const auto& bytes = files.at(place).bytes;
            known = known && bytes.has_value();
            all = AddBytes(all, bytes.value_or(0));
        }
        now_.bytes_total = known ? all : 0;

        std::error_code error;
        auto folder = result_.folder;
        while (!fs::exists(Disk(folder), error) && folder.has_relative_path()) folder = folder.parent_path();
        const auto disk = fs::space(Disk(folder), error);
        if (error || all <= disk.available) return true;
        uint64_t missing = 0;
        for (const size_t at : order.chosen) {
            if (!GoOn()) return StopAsCancelled();
            const auto& file = files.at(at);
            const auto place = PlaceOf(result_.folder, file.Local());
            if (!file.bytes || NotedAt(file, place)) continue;
            missing = AddBytes(missing, *file.bytes - (std::min)(*file.bytes, PartBytes(place)));
        }
        return missing <= disk.available ||
               Fail("The download needs " + FormatSize(missing) + " and this disk has " + FormatSize(disk.available) +
                    " free. Untick files or free some space.");
    }

    void TakeAll(const DownloadOrder& order) {
        for (const size_t place : order.chosen) {
            ++now_.file_number;
            result_.stopped_at = place;
            if (!TakeFile(order, order.list->listing.files.at(place))) break;
            result_.stopped_at.reset();
            if (!SaveNoteNowAndThen()) break;
        }
    }

    // While the work goes on: as often as kNoteEvery and kNoteShare allow
    bool SaveNoteNowAndThen() {
        const auto start = Clock::now();
        if (start - noted_at_ < note_wait_) return true;
        if (!SaveNote()) return false;
        noted_at_ = Clock::now();
        note_wait_ = (std::max<Clock::duration>)(kNoteEvery, (noted_at_ - start) * kNoteShare);
        return true;
    }

    bool SaveNote() {
        if (!changed_) return true;
        changed_ = !WriteOrigin(result_.folder, origin_);
        // An earlier failure says more
        return !changed_ || (result_.failure.Failed() ? false : Fail(kWriteFailed));
    }

    bool TakeFile(const DownloadOrder& order, const File& file) {
        SavedFile saved;
        saved.path = file.path;
        saved.place = PlaceOf(result_.folder, file.Local());
        now_.file = file.path;
        const uint64_t before = now_.bytes_done;

        if (!IsAsNoted(file, saved.place, saved.was_here)) return StopAsCancelled();
        if (!saved.was_here && !Fetch(order, file, saved.place)) return false;
        OriginFile& noted = origin_.files.at(file.path);
        // Anybody can have written the note, so the file is asked too: any other
        // ZIP, or no ZIP, is the file itself, as it is after Fetch
        if (noted.packed && CameInZip(Disk(saved.place), file)) {
            if (!Unwrap(file, saved.place, noted)) return false;
            saved.was_here = false;
        }
        now_.bytes_done = AddBytes(before, file.bytes.value_or(noted.bytes));
        if (IsZipName(file.Local())) {
            // Unpacking a large one takes long. When the Engine is stopped
            // meanwhile, the next run finds the ZIP in the note and goes on here.
            if (!SaveNoteNowAndThen()) return false;
            if (!Unpack(file, order.list->listing, noted, saved)) return false;
        }
        result_.files.push_back(std::move(saved));
        return true;
    }

    // What the note says of this file, when its size is still that one and the
    // list has not changed; null when it has to be downloaded
    OriginFile* NotedAt(const File& file, const fs::path& place) {
        const auto noted = origin_.files.find(file.path);
        if (noted == origin_.files.end() || noted->second.listed_bytes != file.bytes) return nullptr;
        std::error_code error;
        const auto bytes = fs::file_size(Disk(place), error);
        return !error && bytes == noted->second.bytes ? &noted->second : nullptr;
    }

    // Whether the file is there as source.json says. False: cancelled.
    bool IsAsNoted(const File& file, const fs::path& place, bool& same) {
        same = false;
        auto* noted = NotedAt(file, place);
        if (!noted) return true;
        const auto written = WrittenAt(place);
        if (written != 0 && written == noted->written_at) {
            same = true;
            return true;
        }
        now_.step = Step::Check;
        std::string digest;
        if (!Hash(place, digest)) return false;
        same = !digest.empty() && digest == noted->sha256;
        if (same) {  // copied or moved: no need to read it all the next time
            noted->written_at = written;
            changed_ = true;
        }
        return true;
    }

    // `digest` is "" when the file cannot be read. False: cancelled.
    bool Hash(const fs::path& place, std::string& digest) {
        const uint64_t before = now_.bytes_done;
        bool cancelled = false;
        std::string error;
        const bool read = Sha256File(Disk(place), digest, error, [&](uint64_t done) {
            now_.bytes_done = AddBytes(before, done);
            cancelled = !GoOn();
            return !cancelled;
        });
        if (!read) digest.clear();
        now_.bytes_done = before;
        return !cancelled;
    }

    bool Fetch(const DownloadOrder& order, const File& file, const fs::path& place) {
        if (!IsOwnName(file, place)) return false;
        uint64_t limit = 0;
        if (order.ask_above_bytes > 0) {
            const uint64_t left = order.ask_above_bytes - (std::min)(order.ask_above_bytes, fetched_bytes_);
            limit = (std::max)(left, uint64_t{1});  // 0 is no limit
        }
        now_.step = Step::Download;
        const auto progress = [this, before = now_.bytes_done](uint64_t done, uint64_t) {
            now_.bytes_done = AddBytes(before, done);
            return GoOn();
        };
        auto request = FileRequest(order.list->source, file.path);
        if (file.bytes)
            request.is_whole = [&file](const fs::path& part, uint64_t bytes) {
                return bytes >= *file.bytes || CameInZip(part, file);
            };
        const auto answer = AskTwice([&] { return sender_.file(request, place, access_, limit, progress); });
        if (answer.outcome == HttpsOutcome::Cancelled) return StopAsCancelled();
        if (answer.outcome == HttpsOutcome::TooLarge) {
            result_.over_limit = file.path;
            return false;
        }
        if (!answer.Ok()) return Stop(Explain(order.list->source, answer));
        fetched_bytes_ = AddBytes(fetched_bytes_, answer.bytes);

        OriginFile fetched;
        fetched.bytes = answer.bytes;
        fetched.sha256 = answer.sha256;
        fetched.listed_bytes = file.bytes;
        fetched.downloaded_at = static_cast<int64_t>(std::time(nullptr));
        fetched.written_at = WrittenAt(place);
        fetched.packed = CameInZip(Disk(place), file);
        const auto noted = origin_.files.find(file.path);
        if (noted != origin_.files.end() && noted->second.sha256 == fetched.sha256) {
            // The same ZIP once more: its folder is still the right one
            fetched.unpacked = noted->second.unpacked;
            fetched.unpacked_digest = noted->second.unpacked_digest;
        }
        origin_.files.insert_or_assign(file.path, std::move(fetched));
        changed_ = true;
        // Of an Engine that was stopped while it unwrapped this file
        std::error_code ignored;
        fs::remove(Disk(Beside(place, kWrapEnding)), ignored);
        fs::remove_all(Disk(Beside(place, kUnwrapEnding)), ignored);
        return true;
    }

    // Two files of the list can have one place on the disk (Listing::left_out),
    // and so can a file and our note. What is there of the other one, now or
    // from an earlier time, stays.
    bool IsOwnName(const File& file, const fs::path& place) {
        if (!MayBeAnotherName(file.Local())) return true;
        std::error_code error;
        const auto bytes = fs::file_size(Disk(place), error);
        if (error) return true;  // nothing is there
        if (fs::equivalent(Disk(place), Disk(result_.folder / kOriginFileName), error) && !error)
            return Fail("On this disk " + file.path + " is another name of " + kOriginFileName +
                        ", in which the Engine keeps its own note. Untick " + file.path + ".");
        const auto own = origin_.files.find(file.path);
        if (own != origin_.files.end() && own->second.written_at == WrittenAt(place)) return true;
        for (const auto& [path, noted] : origin_.files) {
            if (path == file.path || noted.bytes != bytes) continue;
            const auto other = PlaceOf(result_.folder, MakeSafePath(path).path);
            if (fs::equivalent(Disk(place), Disk(other), error) && !error)
                return Fail("The files " + path + " and " + file.path +
                            " have the same name on this disk, so only one of them can be here. Untick " + file.path +
                            ", or delete " + PathText(place) + " first.");
        }
        return true;
    }

    // Takes the one file out of the ZIP that it came in and into the ZIP's
    // place. When that does not end well the ZIP is put back, and the next try
    // begins here, unless it is of no use: it is not the file that the user
    // chose, so it is not kept as Unpack keeps one. Only for what CameInZip says
    // yes to.
    bool Unwrap(const File& file, const fs::path& place, OriginFile& noted) {
        const auto zip = Beside(place, kWrapEnding);
        const auto folder = Beside(place, kUnwrapEnding);
        if (!ReplaceFileWithRetry(Disk(place), Disk(zip))) return Fail(kWriteFailed);
        now_.step = Step::Unpack;
        const auto answer = Extract(zip, folder);
        std::string digest;
        bool done = false;
        if (answer.outcome == ExtractOutcome::Cancelled) {
            StopAsCancelled();
        } else if (!answer.Ok()) {
            FailToUnpack(file, answer);
        } else if (answer.files.size() != 1) {
            Fail(kFault);  // CameInZip saw one: the ZIP is another one now
        } else {
            const auto one = folder / PathFromText(answer.files.front());
            if (!Hash(one, digest)) StopAsCancelled();
            else if (digest.empty() || !ReplaceFileWithRetry(Disk(one), Disk(place))) Fail(kWriteFailed);
            else done = true;
        }
        std::error_code ignored;
        fs::remove_all(Disk(folder), ignored);
        if (!done && !IsUseless(answer) && ReplaceFileWithRetry(Disk(zip), Disk(place))) return false;

        fs::remove(Disk(zip), ignored);
        changed_ = true;
        if (!done) {
            origin_.files.erase(file.path);
            return false;
        }
        noted.packed = false;
        noted.bytes = answer.bytes;
        noted.sha256 = std::move(digest);
        noted.written_at = WrittenAt(place);
        return true;
    }

    // The files of a ZIP in a folder beside it. One that can never be unpacked
    // gets none, and is not tried again for as long as it is the same download.
    bool Unpack(const File& file, const Listing& listing, OriginFile& noted, SavedFile& saved) {
        if (!noted.not_unpacked.empty()) {
            saved.not_unpacked = noted.not_unpacked;
            return true;
        }
        std::error_code error;
        const auto parent = saved.place.parent_path();
        auto name = noted.unpacked;
        if (!name.empty()) {
            saved.folder = parent / PathFromText(name);
            if (fs::is_directory(Disk(saved.folder), error)) {
                saved.members = FilesIn(Disk(saved.folder));
                return DigestOf(saved.members) == noted.unpacked_digest || Restore(file, noted, saved);
            }
        }
        if (name.empty() || fs::exists(Disk(saved.folder), error)) name = FreeFolderName(file.Local(), listing, parent);
        saved.folder = parent / PathFromText(name);
        now_.step = Step::Unpack;
        if (!TakeOut(file, saved.place, saved.folder, {}, saved.members, saved.not_unpacked)) return false;
        changed_ = true;
        if (!saved.not_unpacked.empty()) {  // ExtractZip left no folder
            saved.folder.clear();
            noted.unpacked.clear();
            noted.unpacked_digest.clear();
            noted.not_unpacked = saved.not_unpacked;
            return true;
        }
        saved.was_here = false;
        noted.unpacked = name;
        noted.unpacked_digest = DigestOf(saved.members);
        return true;
    }

    // The folder holds other files than it did: one of the ZIP's is gone, or
    // the user or the system has put one there. Only what is missing is taken
    // out of the ZIP; everything else in the folder stays as it is. So does all
    // of it when the ZIP cannot be unpacked; that is not noted, and the next
    // call tries again.
    bool Restore(const File& file, OriginFile& noted, SavedFile& saved) {
        const auto again = Beside(saved.folder, kAgainEnding);
        std::error_code error;
        fs::remove_all(Disk(again), error);  // of an Engine that was stopped
        const auto is_missing = [&](const std::string& member) {
            std::error_code ignored;
            const bool missing = !std::binary_search(saved.members.begin(), saved.members.end(), member) &&
                                 !fs::exists(Disk(saved.folder / PathFromText(member)), ignored);
            if (missing) now_.step = Step::Unpack;
            return missing;
        };
        now_.step = Step::Check;
        std::vector<std::string> members;
        if (!TakeOut(file, saved.place, again, is_missing, members, saved.not_unpacked)) return false;
        if (!saved.not_unpacked.empty()) return true;
        std::string failed;
        for (const auto& member : members) {
            const auto place = PlaceOf(saved.folder, member);
            saved.was_here = false;
            fs::create_directories(Disk(place.parent_path()), error);
            if (ReplaceFileWithRetry(Disk(again / PathFromText(member)), Disk(place))) continue;
            failed = PathText(place);
            break;
        }
        fs::remove_all(Disk(again), error);
        if (!failed.empty())
            return Fail("From " + file.path + " this file could not be put back: " + failed +
                        ". Check the free space on the disk, that the folder can be written to, and that no file has the name "
                        "of a folder on the way to it.");
        saved.members = FilesIn(Disk(saved.folder));
        noted.unpacked_digest = DigestOf(saved.members);
        changed_ = true;
        return true;
    }

    // Unpacks the files that are `wanted`, or all, into `folder`, which is not
    // there, and names what came, in order. Of a ZIP that can never be unpacked
    // nothing comes, `not_unpacked` says why, and the order goes on.
    bool TakeOut(const File& file, const fs::path& zip, const fs::path& folder, const ExtractFilter& wanted,
                 std::vector<std::string>& members, std::string& not_unpacked) {
        auto answer = Extract(zip, folder, wanted);
        if (answer.outcome == ExtractOutcome::Cancelled) return StopAsCancelled();
        if (StaysPacked(answer)) {
            not_unpacked = std::move(answer.message);
            return true;
        }
        if (!answer.Ok()) return FailToUnpack(file, answer);
        members = std::move(answer.files);
        std::sort(members.begin(), members.end());
        return true;
    }

    bool FailToUnpack(const File& file, const ExtractAnswer& answer) {
        return Fail("Nothing was unpacked from " + file.path + ". " + answer.message);
    }

    ExtractAnswer Extract(const fs::path& zip, const fs::path& folder, const ExtractFilter& wanted = {}) {
        std::error_code error;
        const auto packed = fs::file_size(Disk(zip), error);
        ExtractLimits limits;
        limits.entries = kMostUnpackedFiles;
        limits.total_bytes = kAlwaysUnpackedBytes;
        if (!error) limits.total_bytes = (std::max)(limits.total_bytes, static_cast<uint64_t>(packed) * kMostUnpackedTimes);
        now_.unpacked = 0;
        const auto progress = [this](uint64_t files, uint64_t) {
            now_.unpacked = files;
            return GoOn();
        };
        return ExtractZip(Disk(zip), Disk(folder), limits, progress, wanted);
    }

    // "photos" for "photos.zip", unless something of that name is there, in the
    // list or in the note
    std::string FreeFolderName(const std::string& local, const Listing& listing, const fs::path& parent) {
        if (names_.empty()) {
            for (const auto& file : listing.files) names_.insert(AsciiLower(file.Local()));
            // The list can be of this ZIP alone (NotedFile): the note knows more
            for (const auto& noted : origin_.files) names_.insert(AsciiLower(MakeSafePath(noted.first).path));
        }
        const std::string last(LastPathPart(local));
        const auto above = local.substr(0, local.size() - last.size());
        const auto stem = PortableName(last.substr(0, last.size() - kZipEnding.size()));
        for (int number = 1;; ++number) {
            const auto name = number == 1 ? stem : stem + "_" + std::to_string(number);
            const auto listed = AsciiLower(above + name);
            const auto below = names_.lower_bound(listed + "/");
            const bool taken = names_.contains(listed) || (below != names_.end() && below->starts_with(listed + "/"));
            std::error_code error;
            if (!taken && !fs::exists(Disk(parent / PathFromText(name)), error)) return name;
        }
    }

    DownloadResult result_;
    Origin origin_;
    bool changed_ = false;  // origin_ is not on the disk yet
    Clock::time_point noted_at_ = Clock::now();  // SaveNoteNowAndThen's own, and the next
    Clock::duration note_wait_ = kNoteEvery;
    uint64_t fetched_bytes_ = 0;
    std::set<std::string> names_;  // the list's and the note's, in lower case, once FreeFolderName needs them
};

}  // namespace

Sender NetworkSender() {
    Sender sender;
    const auto connections = std::make_shared<HttpsConnections>();
    sender.text = [connections](const HttpsRequest& request, const HttpsAccess& access, const HttpsProgress& progress) {
        return FetchText(request, access, kMaxAnswerBytes, progress, connections.get());
    };
    sender.file = [connections](const HttpsRequest& request, const fs::path& target, const HttpsAccess& access,
                                uint64_t max_bytes, const HttpsProgress& progress) {
        return DownloadToFile(request, target, access, max_bytes, progress, connections.get());
    };
    sender.pause = [](std::chrono::milliseconds time) { std::this_thread::sleep_for(time); };
    return sender;
}

FileList ListFiles(const Source& source, core::CredentialStore& tokens, const Sender& sender,
                   const JobCallback& progress) {
    try {
        return ListJob(source.From(), tokens, sender, progress).Run(source);
    } catch (const std::exception&) {
        FileList list;
        list.source = source;
        list.failure = {Problem::Other, kFault, {}};
        return list;
    }
}

std::optional<FileList> NotedFile(const Source& source, const Origin& note, const std::string& path) {
    const auto noted = note.files.find(path);
    if (!HasFixedVersion(source) || noted == note.files.end() || note.provider != ProviderId(source.From()) ||
        note.id != source.id || note.version != source.version)
        return std::nullopt;
    auto file = MakeFile(path, noted->second.listed_bytes);
    if (!file) return std::nullopt;
    FileList list;
    list.source = source;
    list.details.version = note.version;
    list.details.license = note.license;
    list.listing.files.push_back(std::move(*file));
    return list;
}

fs::path VersionFolder(const FileList& list, const fs::path& datasets_folder) {
    return fs::absolute(datasets_folder / DownloadFolder(list.source, list.listing));
}

bool CanBeRead(const fs::path& place) {
#ifdef _WIN32
    if (place.native().size() > kMostPathLetters) return false;
#endif
    return PathText(place).size() <= kMostPathBytes;
}

DownloadResult DownloadFiles(const DownloadOrder& order, core::CredentialStore& tokens, const Sender& sender,
                             const JobCallback& progress) {
    try {
        return DownloadJob(order.list->source.From(), tokens, sender, progress).Run(order);
    } catch (const std::exception&) {
        DownloadResult result;
        result.failure = {Problem::Other, kFault, {}};
        return result;
    }
}

std::set<size_t> PartsOf(const FileList& list, const fs::path& datasets_folder) {
    std::set<size_t> places;
    try {
        const auto folder = VersionFolder(list, datasets_folder);
        std::error_code error;
        if (!fs::is_directory(Disk(folder), error)) return places;  // nothing was downloaded of it
        const auto& files = list.listing.files;
        for (size_t i = 0; i < files.size(); ++i)
            if (PartBytes(PlaceOf(folder, files[i].Local())) > 0) places.insert(i);
    } catch (const std::exception&) {
        // A part that nobody knows of is replaced by the next download of its file
    }
    return places;
}

void GiveUp(const DownloadOrder& order) {
    if (order.chosen.empty()) return;
    try {
        const auto folder = VersionFolder(*order.list, order.datasets_folder);
        // The one DownloadJob holds from its start to its end, also while it
        // waits: it may go on from one of these parts yet
        const PathClaim claim(Disk(folder));
        if (!claim.Taken()) return;
        for (const size_t place : order.chosen) DiscardPart(PlaceOf(folder, order.list->listing.files.at(place).Local()));
    } catch (const std::exception&) {
        // A part that stays is replaced by the next download of its file
    }
}

}  // namespace cyxwiz::hub
