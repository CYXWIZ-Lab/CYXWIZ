#pragma once
// Datasets on Kaggle and Hugging Face (TOFIX268 slice 268.2): what the user
// pasted, the requests to send, and the providers' answers turned into one
// file list and into plain words. Text in, data out: https_download.h does the
// sending, with ProviderHosts as the only hosts that get the token.
//
// In order: ParseSource; each of DetailsRequests into ReadDetails; the
// version it found into Source::version, so that the list and the files are of
// one version; FilesRequest into AppendPage until next_page is empty;
// CheckListing; FileRequest for each chosen file, into DownloadFolder. A
// request that failed goes through ExplainFailure.

#include "https_download.h"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz::hub {

enum class Provider { Kaggle, HuggingFace };
enum class Kind { KaggleDataset, KaggleCompetition, HuggingFaceDataset };

const char* ProviderId(Provider provider);    // "kaggle", as in data_sources_view
const char* ProviderName(Provider provider);  // "Kaggle", for the user
// The provider's own hosts, for HttpsAccess::token_hosts
std::vector<std::string> ProviderHosts(Provider provider);

// Where a token is made. Kaggle's is on that page under API.
inline constexpr char kKaggleTokenPage[] = "https://www.kaggle.com/settings";
inline constexpr char kHuggingFaceTokenPage[] = "https://huggingface.co/settings/tokens";

// A question only a token can answer, to test one with
HttpsRequest TokenCheckRequest(Provider provider);
struct TokenCheck {
    bool works = false;
    std::string message;  // plain words; "" before a test
};
// Only an answer in the provider's own shape counts as a yes
TokenCheck ReadTokenCheck(Provider provider, const HttpsTextAnswer& answer);

struct Source {
    Kind kind = Kind::KaggleDataset;
    std::string id;  // "owner/name"; a competition's name
    // A Kaggle dataset's version number; a Hugging Face branch, tag or commit.
    // "" is the newest. A competition has none.
    std::string version;

    Provider From() const { return kind == Kind::HuggingFaceDataset ? Provider::HuggingFace : Provider::Kaggle; }
};
// Whether its version stands for the same files for ever: a Kaggle number or a
// commit, not a branch, a tag or the newest
bool HasFixedVersion(const Source& source);

struct ParsedSource {
    Source source;
    std::string error;  // why the text names no source, in plain words

    bool Ok() const { return error.empty(); }
};
// A web address of either provider, or a short name: "owner/name", or a Kaggle
// competition's name. `provider` says whose short names are meant; a web
// address says it itself.
ParsedSource ParseSource(std::string_view typed, Provider provider);

// Where the user reads the competition's rules or the dataset's licence, and
// asks for access
std::string RulesUrl(const Source& source);

enum class Problem {
    None,
    Token,             // none was sent, or it was not accepted; `link` is where to make one
    RulesNotAccepted,  // a competition's; `link` is its rules
    AccessNotGranted,  // a gated or private dataset; `link` is its page
    NotFound,
    LoadingScript,  // see ParquetCopy
    NoFiles,
    TooManyRequests,
    Other,
};
struct Failure {
    Problem problem = Problem::None;
    std::string message;  // plain words
    std::string link;     // the page where the user can put it right, if there is one

    bool Failed() const { return problem != Problem::None; }
};
// What a request that did not end Ok means for the user. `with_token`: one was
// sent along.
Failure ExplainFailure(const Source& source, const HttpsAnswer& answer, bool with_token);

// An answer of either list or details is small; more than this is a fault.
inline constexpr uint64_t kMaxAnswerBytes = 32 * 1024 * 1024;

struct Details {
    std::string version;  // the one that is served now: a number, or a commit
    std::string license;  // its name, "" when the provider names none that is fit to show
    bool gated = false;   // the owner gives access on request
};
// `names` is a licence as somebody else wrote it, or several with ", " between
// them. What is not fit to show, one line of at most 300 bytes, counts as no
// licence named, and `license` stays as it is. So do all of them when one is
// not: the rest would read as the whole.
void TakeLicense(const std::string& names, std::string& license);
// What the source says itself, before any answer
Details KnownDetails(const Source& source);
// One answer each, all read into the same Details. A competition needs none.
// `with_token` as in ExplainFailure: an error can also come as a normal answer.
std::vector<HttpsRequest> DetailsRequests(const Source& source);
Failure ReadDetails(const Source& source, const std::string& text, bool with_token, Details& details);

struct File {
    std::string path;     // the provider's name for it, with "/"
    std::string renamed;  // Local(), when it is another name than `path`: a list can be long, and few are
    std::optional<uint64_t> bytes;

    // Its path made safe for every system (MakeSafePath): where to save it, under DownloadFolder
    const std::string& Local() const { return renamed.empty() ? path : renamed; }
};
// The one file of that name, or nothing when its path is not safe
std::optional<File> MakeFile(std::string path, std::optional<uint64_t> bytes);

// A sum of sizes that a provider named. Past the largest number it stays there:
// no list of absurd sizes may add up to a small one.
inline uint64_t AddBytes(uint64_t sum, uint64_t bytes) {
    constexpr auto kMost = (std::numeric_limits<uint64_t>::max)();
    return bytes > kMost - sum ? kMost : sum + bytes;
}

struct Listing {
    std::vector<File> files;
    std::string next_page;  // for FilesRequest; "" after the last page
    // Files whose path leads elsewhere or is too long (MakeSafePath), whose
    // local name another file already has when A-Z and a-z count as the same,
    // or whose name the Engine needs itself: its source.json (hub_origin.h),
    // and the endings of what is beside a file until it is whole (kPartEnding
    // and the like). Only those: a disk can take more names for one, such as
    // two spellings of an accented letter, so whoever downloads these must not
    // write one target twice.
    uint64_t left_out = 0;
    std::string newest;  // the newest file's date, "2026-12-30", when the provider gives dates
    // AppendPage's own, of no use after the last page: the names used so far
    // and every next_page
    std::set<std::string> taken;
    std::set<std::string> pages;
};
inline constexpr size_t kMaxFiles = 100000;
inline constexpr size_t kMaxPages = 2000;

HttpsRequest FilesRequest(const Source& source, const std::string& page);
// Adds one page. `link` is the answer's Link header; `with_token` as above.
Failure AppendPage(const Source& source, const std::string& text, const std::string& link, bool with_token,
                   Listing& listing);
// Once the last page is in: whether the files are of use as they are
Failure CheckListing(const Source& source, const Listing& listing);

// `path` as in File. Kaggle may send a large file as a ZIP: ask IsZipFile.
HttpsRequest FileRequest(const Source& source, const std::string& path);

// The Parquet files Hugging Face makes of most datasets, also of those whose
// own files need a Python script. A source like any other.
Source ParquetCopy(const Source& source);

// Under the project's datasets folder: <provider>/<owner>--<name>/<version>,
// each safe as a name and at most 80 bytes. Without a version, the newest
// file's date. A part that had to be changed or cut for that, or whose owner or
// name has "--" itself, ends with a digest of the original: another source or
// version may read the same without it.
std::filesystem::path DownloadFolder(const Source& source, const Listing& listing);

}  // namespace cyxwiz::hub
