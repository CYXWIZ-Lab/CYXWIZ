#include "hub_origin.h"

#include "atomic_json_file.h"
#include "backend_pack_path.h"
#include "path_text.h"
#include "portable_name.h"
#include "sha256_digest.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <iterator>
#include <memory>
#include <mutex>
#include <system_error>
#include <utility>
#include <vector>

namespace cyxwiz::hub {

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

// A dialog asks about one folder again and again, a job about those of its few
// Data Inputs
constexpr size_t kNotesKept = 4;

fs::path NoteIn(const fs::path& folder) { return runtime::BackendPackIoPath(fs::absolute(folder) / kOriginFileName); }

// "a/b/" for "a/b/c.png" and two folders
std::string FirstFolders(const std::string& path, std::ptrdiff_t count) {
    size_t end = 0;
    for (; count > 0; --count) {
        const auto slash = path.find('/', end);
        if (slash == std::string::npos) break;
        end = slash + 1;
    }
    return path.substr(0, end);
}

// Whether `folder` lies as a version's does, two below its provider's
// (DownloadFolder). Its path alone says it.
bool LiesAsVersion(const fs::path& folder) {
    const auto provider = AsciiLower(PathText(folder.parent_path().parent_path().filename()));
    return provider == ProviderId(Provider::Kaggle) || provider == ProviderId(Provider::HuggingFace);
}

// Whether the Engine itself writes this note into this folder. A dataset can
// bring a source.json of its own, a folder further down or in a ZIP: that one
// is a file like any other, and nothing it says of a dataset or a licence counts.
bool IsInItsPlace(const Origin& note, const fs::path& folder) {
    const auto source = SavedSource(note.provider, note.id, note.version);
    if (!source) return false;
    Listing listing;
    listing.newest = note.version;  // it names the folder where a source has no versions
    const auto place = GenericPathText(DownloadFolder(*source, listing));
    return AsciiLower(GenericPathText(folder)).ends_with("/" + AsciiLower(place));
}

// Which entry `below`, a path in the note's folder, is or came from. The disk
// has the files under the safe names that the list gave them (File::Local).
bool Find(const Origin& origin, const std::string& below, bool is_folder, Downloaded& found) {
    const auto wanted = below.empty() ? std::string() : AsciiLower(below) + (is_folder ? "/" : "");
    const auto name = LastPathPart(wanted);
    const auto folders = std::count(wanted.begin(), wanted.end(), '/');
    bool any = false;
    for (const auto& [path, file] : origin.files) {
        // The last part first: a list can be long, and a whole path costs more
        const bool may_be = is_folder || AsciiLower(PortableName(LastPathPart(path))) == name;
        if (!may_be && file.unpacked.empty()) continue;
        const auto local = wanted.empty() ? std::string() : AsciiLower(MakeSafePath(path).path);
        if (is_folder ? local.starts_with(wanted) : local == wanted) {
            found.file = is_folder ? FirstFolders(path, folders) : path;
            found.at = (std::max)(found.at, file.downloaded_at);
            any = true;
        } else if (!file.unpacked.empty() &&
                   wanted.starts_with(local.substr(0, local.size() - LastPathPart(local).size()) + AsciiLower(file.unpacked) + "/")) {
            found.file = path;
            found.at = file.downloaded_at;
            return true;
        }
    }
    return any;
}

// The Engine's own note in `folder`, read once for as long as its file stays as
// it is. Null when there is none.
std::shared_ptr<const Origin> KnownNote(const fs::path& folder) {
    struct Known {
        std::string stamp;
        std::shared_ptr<const Origin> note;
    };
    static std::mutex mutex;
    static std::vector<Known> known;  // the one used last comes first

    auto stamp = FileStamp(NoteIn(folder));
    if (stamp.empty()) return nullptr;  // no such file
    {
        const std::lock_guard<std::mutex> lock(mutex);
        const auto found = std::find_if(known.begin(), known.end(), [&stamp](const Known& one) { return one.stamp == stamp; });
        if (found != known.end()) {
            std::rotate(known.begin(), found, std::next(found));
            return known.front().note;
        }
    }
    std::shared_ptr<const Origin> note;
    if (auto read = ReadOrigin(folder); read && IsInItsPlace(*read, folder))
        note = std::make_shared<const Origin>(std::move(*read));
    const std::lock_guard<std::mutex> lock(mutex);
    if (known.size() == kNotesKept) known.pop_back();
    known.insert(known.begin(), Known{std::move(stamp), note});
    return note;
}

}  // namespace

std::optional<Origin> ReadOrigin(const fs::path& folder, uint64_t most_bytes) {
    try {
        const auto path = NoteIn(folder);
        std::error_code error;
        if (const auto bytes = fs::file_size(path, error); error || bytes > most_bytes) return std::nullopt;
        const auto note = ReadJsonFileWithRetry(path);
        if (!note) return std::nullopt;
        Origin origin;
        origin.provider = note->at("provider").get<std::string>();
        origin.id = note->at("id").get<std::string>();
        origin.version = note->at("version").get<std::string>();
        TakeLicense(note->at("license").get<std::string>(), origin.license);
        for (const auto& entry : note->at("files")) {
            OriginFile file;
            file.bytes = entry.at("bytes").get<uint64_t>();
            file.sha256 = entry.at("sha256").get<std::string>();
            file.downloaded_at = entry.at("downloaded_at").get<int64_t>();
            file.written_at = entry.value("written_at", int64_t{0});
            if (const auto listed = entry.find("listed_bytes"); listed != entry.end()) file.listed_bytes = listed->get<uint64_t>();
            file.packed = entry.value("packed", false);
            if (const auto unpacked = entry.find("unpacked"); unpacked != entry.end()) {
                auto name = unpacked->get<std::string>();
                // One name beside the ZIP, whoever wrote this file
                if (name.find('/') == std::string::npos && MakeSafePath(name).path == name) file.unpacked = std::move(name);
                file.unpacked_digest = entry.value("unpacked_digest", std::string());
            }
            file.not_unpacked = NameForMessage(entry.value("not_unpacked", std::string()), kMostNotUnpackedBytes);
            origin.files.emplace(entry.at("path").get<std::string>(), std::move(file));
        }
        return origin;
    } catch (const std::exception&) {
        return std::nullopt;  // damaged, or another program's source.json
    }
}

bool WriteOrigin(const fs::path& folder, const Origin& origin) {
    try {
        json files = json::array();
        for (const auto& [path, file] : origin.files) {
            json entry = {{"path", path},
                          {"bytes", file.bytes},
                          {"sha256", file.sha256},
                          {"downloaded_at", file.downloaded_at},
                          {"written_at", file.written_at}};
            if (file.listed_bytes) entry["listed_bytes"] = *file.listed_bytes;
            if (file.packed) entry["packed"] = true;
            if (!file.unpacked.empty()) {
                entry["unpacked"] = file.unpacked;
                entry["unpacked_digest"] = file.unpacked_digest;
            }
            if (!file.not_unpacked.empty()) entry["not_unpacked"] = file.not_unpacked;
            files.push_back(std::move(entry));
        }
        const json note = {{"provider", origin.provider},
                           {"id", origin.id},
                           {"version", origin.version},
                           {"license", origin.license},
                           {"files", std::move(files)}};
        return WriteJsonFileAtomically(NoteIn(folder), note);
    } catch (const std::exception&) {
        return false;
    }
}

fs::path NoteFolderOf(const fs::path& place) {
    std::error_code error;
    fs::path highest;
    for (auto folder = fs::is_directory(place, error) ? place : place.parent_path(); folder.has_relative_path();
         folder = folder.parent_path())
        if (LiesAsVersion(folder) && !FileStamp(NoteIn(folder)).empty()) highest = folder;
    return highest;
}

std::optional<Downloaded> OriginOf(const fs::path& place) {
    std::error_code error;
    auto full = fs::absolute(place, error).lexically_normal();
    if (error || full.empty()) return std::nullopt;
    if (!full.has_filename()) full = full.parent_path();  // "photos/"
    auto folder = NoteFolderOf(full);
    if (folder.empty()) {
        // A link, or a short name of Windows, can lead into a download's folder
        full = fs::weakly_canonical(full, error);
        if (error) return std::nullopt;
        folder = NoteFolderOf(full);
        if (folder.empty()) return std::nullopt;
    }
    const auto note = KnownNote(folder);
    if (!note) return std::nullopt;

    const bool is_folder = fs::is_directory(full, error);
    Downloaded found;
    if (folder != full) found.local = GenericPathText(full.lexically_relative(folder));
    found.listed = Find(*note, found.local, is_folder, found);
    if (!found.listed) found.file = is_folder && !found.local.empty() ? found.local + "/" : found.local;
    found.provider = note->provider;
    found.id = note->id;
    found.version = note->version;
    found.license = note->license;
    found.folder = std::move(folder);
    return found;
}

std::optional<Source> SavedSource(const std::string& provider, const std::string& id, const std::string& version) {
    // The long forms of ParseSource, which checks every part
    ParsedSource parsed;
    if (provider == ProviderId(Provider::HuggingFace)) {
        parsed = ParseSource("datasets/" + id + (version.empty() ? "" : "@" + version), Provider::HuggingFace);
    } else if (provider != ProviderId(Provider::Kaggle)) {
        return std::nullopt;
    } else if (id.find('/') == std::string::npos) {
        parsed = ParseSource("competitions/" + id, Provider::Kaggle);
    } else {
        // A date stands there when Kaggle named no version: then it is the newest
        const bool number = !version.empty() && version.find_first_not_of("0123456789") == std::string::npos;
        parsed = ParseSource("datasets/" + id + (number ? "/versions/" + version : ""), Provider::Kaggle);
    }
    if (!parsed.Ok() || parsed.source.id != id) return std::nullopt;
    return parsed.source;
}

std::string TypedName(const Source& source) {
    if (source.version.empty()) return source.id;
    return source.id + (source.kind == Kind::HuggingFaceDataset ? "@" : "/versions/") + source.version;
}

}  // namespace cyxwiz::hub
