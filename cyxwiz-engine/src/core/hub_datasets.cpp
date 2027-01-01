#include "hub_datasets.h"

#include "archive_extract.h"
#include "hub_download.h"
#include "hub_origin.h"
#include "node_executors/text_vectorizer_contract.h"
#include "path_text.h"
#include "portable_name.h"

#include <cyxwiz/utilities.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <string_view>
#include <system_error>
#include <utility>

namespace cyxwiz::hub {

namespace {

using nlohmann::json;

constexpr char kKaggleApi[] = "https://api.kaggle.com/v1/";
constexpr char kKaggleSite[] = "https://www.kaggle.com/";
constexpr char kHubApi[] = "https://huggingface.co/api/datasets/";
constexpr char kHubFiles[] = "https://huggingface.co/datasets/";
constexpr char kParquetRevision[] = "refs/convert/parquet";
constexpr int kKagglePageSize = 200;
constexpr size_t kMaxTypedBytes = 2048;
constexpr size_t kMaxReasonBytes = 300;
constexpr size_t kMaxAccountBytes = 80;
constexpr size_t kMaxLicenseBytes = 300;
constexpr size_t kMaxFolderNameBytes = 80;
constexpr size_t kFolderDigestLetters = 8;

bool IsLetterOrDigit(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'); }

// One part of an address: only letters that mean nothing in one stay as they are
std::string Escaped(std::string_view text) {
    constexpr char kHex[] = "0123456789ABCDEF";
    std::string escaped;
    escaped.reserve(text.size());
    for (const char c : text) {
        if (IsLetterOrDigit(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            escaped += c;
        } else {
            const auto byte = static_cast<unsigned char>(c);
            escaped += '%';
            escaped += kHex[byte >> 4];
            escaped += kHex[byte & 0x0f];
        }
    }
    return escaped;
}

std::string Unescaped(std::string_view text) {
    std::string plain;
    plain.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        unsigned value = 0;
        if (text[i] == '%' && i + 2 < text.size()) {
            const char* digits = text.data() + i + 1;
            const auto parsed = std::from_chars(digits, digits + 2, value, 16);
            if (parsed.ec == std::errc() && parsed.ptr == digits + 2) {
                plain += static_cast<char>(value);
                i += 2;
                continue;
            }
        }
        plain += text[i];
    }
    return plain;
}

// The parts between the slashes, unescaped, without empty ones
std::vector<std::string> Parts(std::string_view path) {
    std::vector<std::string> parts;
    for (size_t start = 0; start < path.size();) {
        const auto end = (std::min)(path.find('/', start), path.size());
        if (end > start) parts.push_back(Unescaped(path.substr(start, end - start)));
        start = end + 1;
    }
    return parts;
}

ParsedSource Refuse(std::string error) {
    ParsedSource parsed;
    parsed.error = std::move(error);
    return parsed;
}

// The name of an owner, a dataset or a competition. Only Hugging Face has dots.
bool IsHubName(std::string_view name, bool dots) {
    if (name.empty() || name.size() > 100 || !IsLetterOrDigit(name.front()) || name.back() == '.') return false;
    if (name.find("..") != std::string_view::npos) return false;
    return std::all_of(name.begin(), name.end(), [dots](char c) {
        return IsLetterOrDigit(c) || c == '-' || c == '_' || (dots && c == '.');
    });
}

bool IsVersionNumber(std::string_view text) {
    return !text.empty() && text.size() <= 9 && text.front() != '0' &&
           std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; });
}

bool IsRevision(std::string_view text) {
    if (text.empty() || text.size() > 255 || text.front() == '/' || text.find("..") != std::string_view::npos) return false;
    return std::all_of(text.begin(), text.end(), [](char c) { return c > ' ' && c <= '~' && c != '\\'; });
}

ParsedSource KaggleDataset(const std::string& owner, const std::string& name, const std::string& version) {
    if (!IsHubName(owner, false) || !IsHubName(name, false))
        return Refuse("This is not the name of a Kaggle dataset. It looks like owner/name.");
    if (!version.empty() && !IsVersionNumber(version))
        return Refuse("The version of a Kaggle dataset is a number, such as 3.");
    return {{Kind::KaggleDataset, owner + "/" + name, version}, {}};
}

ParsedSource KaggleCompetition(const std::string& name) {
    if (!IsHubName(name, false))
        return Refuse("This is not the name of a Kaggle competition. It is the last part of the competition's address.");
    return {{Kind::KaggleCompetition, name, {}}, {}};
}

ParsedSource HubDataset(const std::string& id, const std::string& revision) {
    const auto slash = id.find('/');
    const bool named = slash == std::string::npos
                           ? IsHubName(id, true)  // the oldest datasets have no owner
                           : IsHubName(std::string_view(id).substr(0, slash), true) &&
                                 IsHubName(std::string_view(id).substr(slash + 1), true);
    if (!named) return Refuse("This is not the name of a Hugging Face dataset. It looks like owner/name.");
    if (!revision.empty() && !IsRevision(revision))
        return Refuse("The part after the dataset's name is not a branch, tag or commit.");
    return {{Kind::HuggingFaceDataset, id, revision}, {}};
}

bool IsKaggleSection(const std::string& part) { return part == "datasets" || part == "competitions" || part == "c"; }

// datasets/<owner>/<name>[/versions/<number>], competitions/<name>, c/<name>
ParsedSource FromKaggleParts(const std::vector<std::string>& parts) {
    if (parts.size() >= 3 && parts[0] == "datasets") {
        const bool versioned = parts.size() >= 5 && parts[3] == "versions";
        return KaggleDataset(parts[1], parts[2], versioned ? parts[4] : std::string());
    }
    if (parts.size() >= 2 && (parts[0] == "competitions" || parts[0] == "c")) return KaggleCompetition(parts[1]);
    return Refuse("This Kaggle address does not lead to a dataset or a competition.");
}

// datasets/<owner>/<name>[/tree/<revision>], also blob, resolve and raw
ParsedSource FromHubParts(const std::vector<std::string>& parts) {
    if (parts.size() < 2 || parts[0] != "datasets")
        return Refuse("This Hugging Face address does not lead to a dataset. A dataset's begins with huggingface.co/datasets/.");
    const auto names_revision = [](const std::string& part) {
        return part == "tree" || part == "blob" || part == "resolve" || part == "raw";
    };
    const bool owner = parts.size() >= 3 && !names_revision(parts[2]) && parts[2] != "viewer" &&
                       parts[2] != "discussions" && parts[2] != "commits";
    const size_t after = owner ? 3 : 2;
    const bool versioned = parts.size() > after + 1 && names_revision(parts[after]);
    return HubDataset(owner ? parts[1] + "/" + parts[2] : parts[1], versioned ? parts[after + 1] : std::string());
}

std::string Number(uint64_t value) { return std::to_string(value); }

HttpsRequest KaggleRequest(const std::string& method, const json& body) { return {kKaggleApi + method, body.dump()}; }

// The names that tell a Kaggle call which dataset or competition is meant
json KaggleNames(const Source& source) {
    json names = json::object();
    if (source.kind == Kind::KaggleCompetition) {
        names["competitionName"] = source.id;
    } else {
        const auto slash = source.id.find('/');
        names["ownerSlug"] = source.id.substr(0, slash);
        names["datasetSlug"] = source.id.substr(slash + 1);
    }
    return names;
}

void AddKaggleVersion(const Source& source, json& body) {
    int number = 0;
    const auto& text = source.version;
    if (source.kind == Kind::KaggleDataset &&
        std::from_chars(text.data(), text.data() + text.size(), number).ec == std::errc())
        body["datasetVersionNumber"] = number;
}

std::string TextOf(const json& object, const char* key) {
    if (!object.is_object()) return {};
    const auto found = object.find(key);
    return found != object.end() && found->is_string() ? found->get<std::string>() : std::string();
}

// A size as a number, or as the text that JSON makes of a 64-bit one
std::optional<uint64_t> BytesOf(const json& object, const char* key) {
    const auto found = object.find(key);
    if (found == object.end()) return std::nullopt;
    if (found->is_number_unsigned()) return found->get<uint64_t>();
    if (!found->is_string()) return std::nullopt;
    const auto& text = found->get_ref<const std::string&>();
    uint64_t bytes = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), bytes);
    if (parsed.ec != std::errc() || parsed.ptr != text.data() + text.size()) return std::nullopt;
    return bytes;
}

bool IsPlainLine(const std::string& text) { return std::none_of(text.begin(), text.end(), IsControlCharacter); }

// What the provider wrote about its refusal, when it is fit to show:
// {"message": "..."}, {"error": "..."} or {"error": {"message": "..."}}
std::string ReasonOf(const std::string& error_body) {
    const auto answer = json::parse(error_body, nullptr, false);
    std::string reason = TextOf(answer, "message");
    if (reason.empty()) reason = TextOf(answer, "error");
    if (reason.empty() && answer.is_object() && answer.contains("error")) reason = TextOf(answer["error"], "message");
    if (!IsPlainLine(reason) || reason.size() > kMaxReasonBytes || reason.find("://") != std::string::npos) return {};
    return reason;
}

// `names` is the licence, or several with ", " between them. What is not fit to
// show counts as no licence named, and so do all of them when one is not: the
// rest would read as the whole.
void TakeLicense(const std::string& names, Details& details) {
    if (!names.empty() && names.size() <= kMaxLicenseBytes && IsPlainLine(names)) details.license = names;
}

std::string Quoted(const Source& source) { return "\"" + source.id + "\""; }

Failure ExplainKaggle(const Source& source, const HttpsAnswer& answer, bool with_token) {
    const bool competition = source.kind == Kind::KaggleCompetition;
    // Without a token, Kaggle answers 403 for a dataset that is private and for
    // one that does not exist; a public one it gives to everybody
    if (answer.status == 403 && !with_token && !competition)
        return {Problem::Token,
                "Kaggle shows no public dataset named " + Quoted(source) +
                    ". Check the name. If the dataset is private, save your token in Preferences, under Data sources.",
                kKaggleTokenPage};
    if (answer.status == 401 || (answer.status == 403 && !with_token))
        return {Problem::Token,
                with_token ? "Kaggle did not accept your token. Create a new one on Kaggle, under API, and save it in "
                             "Preferences, under Data sources."
                           : "Kaggle needs a token of your own. Create one on Kaggle, under API, and save it in "
                             "Preferences, under Data sources.",
                kKaggleTokenPage};
    if (answer.status == 403 && competition)
        return {Problem::RulesNotAccepted,
                "Kaggle gives these files only to people who have accepted the competition's rules. Open the rules page, "
                "accept them there, then try again.",
                RulesUrl(source)};
    if (answer.status == 403)
        return {Problem::AccessNotGranted,
                "Your Kaggle account may not open the dataset " + Quoted(source) + ". It may be private.",
                RulesUrl(source)};
    if (answer.status == 404)
        return {Problem::NotFound,
                competition ? "Kaggle has no competition named " + Quoted(source) + ", or not this file of it."
                            : "Kaggle has no dataset named " + Quoted(source) + ", or not this version or file of it.",
                {}};
    return {Problem::Other, answer.message, {}};
}

Failure ExplainHub(const Source& source, const HttpsAnswer& answer, bool with_token) {
    const auto& code = answer.error_code;
    if (code == "GatedRepo" || (answer.status == 403 && code.empty()))
        return {Problem::AccessNotGranted,
                std::string("The owner of this dataset gives access on request. Open its page, ask for access with your "
                            "Hugging Face account, ") +
                    (with_token ? "then try again." : "save your token in Preferences, under Data sources, then try again."),
                RulesUrl(source)};
    if (answer.status == 401 && with_token && code.empty())
        return {Problem::Token,
                "Hugging Face did not accept your token. Create a new one there and save it in Preferences, under Data "
                "sources.",
                kHuggingFaceTokenPage};
    if (answer.status == 401 || code == "RepoNotFound")
        return {with_token ? Problem::NotFound : Problem::Token,
                "Hugging Face shows no dataset named " + Quoted(source) +
                    (with_token ? " to your account. Check the name, and whether you may open it."
                                : ". Check the name. If the dataset is private or gated, save your token in Preferences, "
                                  "under Data sources."),
                with_token ? "" : kHuggingFaceTokenPage};
    if (answer.status == 404) {
        if (source.version == kParquetRevision)
            return {Problem::NotFound, "Hugging Face has made no Parquet copy of this dataset.", {}};
        return {Problem::NotFound,
                "Hugging Face has no dataset named " + Quoted(source) + ", or not this version or file of it.",
                {}};
    }
    return {Problem::Other, answer.message, {}};
}

// The text as JSON, unless it is an error in the shape of an answer
Failure ReadAnswer(const Source& source, const std::string& text, bool with_token, json& read) {
    read = json::parse(text, nullptr, false);
    const std::string name = ProviderName(source.From());
    if (read.is_discarded() || !read.is_structured())
        return {Problem::Other, name + " sent an answer the Engine cannot read.", {}};
    const auto status = JsonErrorStatus(read);
    if (!status) return {};
    HttpsAnswer answer;
    answer.outcome = *status == 429 ? HttpsOutcome::TooManyRequests : HttpsOutcome::Refused;
    answer.status = *status;
    answer.message = name + " refused the request (answer " + std::to_string(*status) + ").";
    answer.error_body = text;
    return ExplainFailure(source, answer, with_token);
}

// The cursor in <https://...?cursor=...>; rel="next". httplib has unescaped the
// header already; doing it once more changes nothing in a cursor.
std::string NextCursor(const std::string& link) {
    const auto next = link.find("rel=\"next\"");
    if (next == std::string::npos) return {};
    const auto start = link.rfind('<', next);
    const auto end = link.find('>', start == std::string::npos ? 0 : start);
    if (start == std::string::npos || end == std::string::npos || end > next) return {};
    const auto address = std::string_view(link).substr(start + 1, end - start - 1);
    constexpr std::string_view kKey = "cursor=";
    for (auto at = address.find(kKey); at != std::string_view::npos; at = address.find(kKey, at + 1)) {
        if (at == 0 || (address[at - 1] != '?' && address[at - 1] != '&')) continue;
        const auto value = address.substr(at + kKey.size());
        return Unescaped(value.substr(0, value.find('&')));
    }
    return {};
}

// "2026-12-30T09:15:00Z" -> "2026-12-30"
std::string DayOf(const std::string& time) {
    constexpr size_t kDayLength = 10;
    if (time.size() < kDayLength) return {};
    for (size_t i = 0; i < kDayLength; ++i) {
        const bool dash = i == 4 || i == 7;
        if (dash ? time[i] != '-' : (time[i] < '0' || time[i] > '9')) return {};
    }
    return time.substr(0, kDayLength);
}

// What the Engine itself writes into the folder of a version: its note, and
// beside a file what is there while it arrives or is unpacked. Two endings hide
// such a name: a ZIP gets a folder of its name without ".zip", and a note is
// first written to a ".tmp". `local` is in lower case.
bool IsOurs(std::string_view local) {
    const auto drop = [](std::string_view& part, std::string_view ending) {
        if (part.ends_with(ending)) part.remove_suffix(ending.size());
    };
    for (size_t start = 0; start < local.size();) {
        const auto end = (std::min)(local.find('/', start), local.size());
        auto part = local.substr(start, end - start);
        if (end == local.size()) drop(part, ".zip");
        drop(part, ".tmp");
        if (start == 0 && part == kOriginFileName) return true;
        for (const std::string_view ours :
             {kPartEnding, kPartNoteEnding, kWrapEnding, kUnwrapEnding, kAgainEnding, kUnpackEnding})
            if (part.ends_with(ours)) return true;
        start = end + 1;
    }
    return false;
}

void AddFile(std::string path, std::optional<uint64_t> bytes, Listing& listing) {
    auto file = MakeFile(std::move(path), bytes);
    if (file) {
        auto name = AsciiLower(file->Local());
        if (!IsOurs(name) && listing.taken.insert(std::move(name)).second) {
            listing.files.push_back(std::move(*file));
            return;
        }
    }
    ++listing.left_out;
}

bool IsCommit(std::string_view version) {
    return version.size() == 40 && std::all_of(version.begin(), version.end(), [](char c) {
               return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}

// `text` as it is when a folder can have that name. When it had to be changed
// or cut, or is `unclear` because something else reads the same, a digest of
// `original` keeps the two apart.
std::string FolderName(const std::string& text, const std::string& original, bool unclear) {
    const auto name = PortableName(text);
    if (name == text && name.size() <= kMaxFolderNameBytes && !unclear) return name;
    return std::string(CutAtLetter(name, kMaxFolderNameBytes - kFolderDigestLetters - 1)) + "-" +
           Utilities::HashText(original, "sha256").sha256_hash.substr(0, kFolderDigestLetters);
}

}  // namespace

const char* ProviderId(Provider provider) { return provider == Provider::Kaggle ? "kaggle" : "huggingface"; }

const char* ProviderName(Provider provider) { return provider == Provider::Kaggle ? "Kaggle" : "Hugging Face"; }

std::vector<std::string> ProviderHosts(Provider provider) {
    if (provider == Provider::Kaggle) return {"api.kaggle.com", "www.kaggle.com"};
    return {"huggingface.co", "hf.co"};
}

bool HasFixedVersion(const Source& source) {
    switch (source.kind) {
        case Kind::KaggleDataset: return !source.version.empty();
        case Kind::HuggingFaceDataset: return IsCommit(source.version);
        case Kind::KaggleCompetition: break;
    }
    return false;
}

std::optional<File> MakeFile(std::string path, std::optional<uint64_t> bytes) {
    auto safe = MakeSafePath(path);
    if (safe.problem != PathProblem::None) return std::nullopt;
    File file;
    if (safe.path != path) file.renamed = std::move(safe.path);
    file.path = std::move(path);
    file.bytes = bytes;
    return file;
}

HttpsRequest TokenCheckRequest(Provider provider) {
    HttpsRequest request;
    request.url = provider == Provider::Kaggle ? std::string(kKaggleApi) + "hello" : "https://huggingface.co/api/whoami-v2";
    return request;
}

TokenCheck ReadTokenCheck(Provider provider, const HttpsTextAnswer& answer) {
    const std::string name = ProviderName(provider);
    const auto read = json::parse(answer.text, nullptr, false);
    // An error can also come as a normal answer
    const auto error = answer.Ok() ? JsonErrorStatus(read) : std::nullopt;
    const int status = error.value_or(answer.status);
    if (status == 401 || status == 403)
        return {false, name + " did not accept the token. Create a new one and save it here."};
    if (!answer.Ok()) return {false, answer.message};
    if (error) return {false, name + " refused the request (answer " + std::to_string(status) + ")."};
    // A page put in between, by a proxy or a network that asks to sign in, is a
    // normal answer too: only the provider's own shape counts. What Kaggle calls
    // the account is not known for sure, so there a missing one is no fault.
    const bool kaggle = provider == Provider::Kaggle;
    const auto account = TextOf(read, kaggle ? "userName" : "name");
    const bool refusal = read.contains("error") || (read.contains("code") && read.contains("message"));
    if (!read.is_object() || refusal || (account.empty() && !kaggle))
        return {false, name + " sent an answer the Engine cannot read."};
    const bool named = !account.empty() && account.size() <= kMaxAccountBytes && IsPlainLine(account);
    return {true, "Works: " + name + " accepted the token" + (named ? " of the account " + account : std::string()) + "."};
}

ParsedSource ParseSource(std::string_view typed, Provider provider) {
    typed = text_vectorizer_contract::TrimAsciiWhitespace(typed);
    // Quotation marks or <> around it come along from a document
    while (typed.size() >= 2 && ((typed.front() == '"' && typed.back() == '"') ||
                                 (typed.front() == '\'' && typed.back() == '\'') ||
                                 (typed.front() == '<' && typed.back() == '>')))
        typed = text_vectorizer_contract::TrimAsciiWhitespace(typed.substr(1, typed.size() - 2));
    if (typed.empty()) return Refuse("Paste the web address of a dataset, or its short name.");
    if (typed.size() > kMaxTypedBytes) return Refuse("This is too long to be the address of a dataset.");

    std::string_view rest = typed;
    const auto scheme_end = rest.find("://");
    const bool has_scheme = scheme_end != std::string_view::npos;
    if (has_scheme) {
        const auto scheme = AsciiLower(rest.substr(0, scheme_end));
        if (scheme != "https" && scheme != "http") return Refuse("This is not a web address. One begins with https://.");
        rest.remove_prefix(scheme_end + 3);
    }
    const auto host = AsciiLower(rest.substr(0, rest.find_first_of("/?#")));
    const bool kaggle = host == "www.kaggle.com" || host == "kaggle.com";
    const bool hugging_face = host == "huggingface.co" || host == "www.huggingface.co" || host == "hf.co";
    if (has_scheme || kaggle || hugging_face) {
        if (!kaggle && !hugging_face) return Refuse("This address is neither Kaggle's nor Hugging Face's.");
        rest.remove_prefix(host.size());
        const auto parts = Parts(rest.substr(0, rest.find_first_of("?#")));
        return kaggle ? FromKaggleParts(parts) : FromHubParts(parts);
    }

    if (rest.front() == '/') return Refuse("This looks like a file on this computer. Choose This computer to use one.");
    if (provider == Provider::HuggingFace) {
        const auto at = rest.find('@');
        const auto revision = at == std::string_view::npos ? std::string_view() : rest.substr(at + 1);
        if (at != std::string_view::npos && revision.empty()) return Refuse("The version after the @ is missing.");
        const auto name = rest.substr(0, at);
        if (name.starts_with("datasets/")) return HubDataset(std::string(name.substr(9)), std::string(revision));
        return HubDataset(std::string(name), std::string(revision));
    }
    const auto parts = Parts(rest);
    if (parts.empty()) return Refuse("Paste the web address of a dataset, or its short name.");
    if (IsKaggleSection(parts[0])) return FromKaggleParts(parts);
    if (parts.size() == 1) return KaggleCompetition(parts[0]);
    if (parts.size() == 2) return KaggleDataset(parts[0], parts[1], {});
    if (parts.size() == 4 && parts[2] == "versions") return KaggleDataset(parts[0], parts[1], parts[3]);
    return Refuse("The short name of a Kaggle dataset is owner/name; a competition's is its name alone.");
}

std::string RulesUrl(const Source& source) {
    switch (source.kind) {
        case Kind::KaggleCompetition: return std::string(kKaggleSite) + "competitions/" + source.id + "/rules";
        case Kind::KaggleDataset: return std::string(kKaggleSite) + "datasets/" + source.id;
        case Kind::HuggingFaceDataset: break;
    }
    return kHubFiles + source.id;
}

Failure ExplainFailure(const Source& source, const HttpsAnswer& answer, bool with_token) {
    if (answer.Ok()) return {};
    const std::string name = ProviderName(source.From());
    if (answer.outcome == HttpsOutcome::TooManyRequests) {
        const auto wait = answer.retry_after_seconds > 0 ? Number(static_cast<uint64_t>(answer.retry_after_seconds)) + " seconds"
                                                         : std::string("a few minutes");
        return {Problem::TooManyRequests, name + " has had too many requests from you. Wait " + wait + ", then try again.", {}};
    }
    if (answer.outcome != HttpsOutcome::Refused) return {Problem::Other, answer.message, {}};
    auto failure = source.From() == Provider::Kaggle ? ExplainKaggle(source, answer, with_token)
                                                     : ExplainHub(source, answer, with_token);
    if (failure.problem == Problem::Other) {
        const auto reason = ReasonOf(answer.error_body);
        if (!reason.empty()) failure.message += " " + name + " says: " + reason;
    }
    return failure;
}

Details KnownDetails(const Source& source) {
    Details details;
    details.version = source.version;
    if (source.kind == Kind::KaggleCompetition) details.license = "Competition rules";
    return details;
}

std::vector<HttpsRequest> DetailsRequests(const Source& source) {
    switch (source.kind) {
        case Kind::KaggleCompetition: return {};
        case Kind::KaggleDataset:
            return {KaggleRequest("datasets.DatasetApiService/GetDataset", KaggleNames(source)),
                    KaggleRequest("datasets.DatasetApiService/GetDatasetMetadata", KaggleNames(source))};
        case Kind::HuggingFaceDataset: break;
    }
    HttpsRequest request;
    request.url = kHubApi + source.id;
    if (!source.version.empty()) request.url += "/revision/" + Escaped(source.version);
    return {request};
}

Failure ReadDetails(const Source& source, const std::string& text, bool with_token, Details& details) {
    json answer;
    if (auto failure = ReadAnswer(source, text, with_token, answer); failure.Failed()) return failure;
    if (source.From() == Provider::Kaggle) {
        // GetDataset; a version the user asked for stays
        if (const auto number = BytesOf(answer, "currentVersionNumber"); number && *number > 0 && details.version.empty())
            details.version = Number(*number);
        // GetDatasetMetadata
        const auto info = answer.find("info");
        if (info == answer.end() || !info->is_object()) return {};
        const auto licenses = info->find("licenses");
        if (licenses == info->end() || !licenses->is_array()) return {};
        std::string names;
        for (const auto& license : *licenses) {
            const auto name = TextOf(license, "name");
            if (!name.empty()) names += (names.empty() ? "" : ", ") + name;
        }
        TakeLicense(names, details);
        return {};
    }

    // The commit, so that a branch that moves on changes nothing half-way
    if (const auto commit = TextOf(answer, "sha"); IsCommit(commit)) details.version = commit;
    // false, "auto" or "manual"
    if (const auto gated = answer.find("gated"); gated != answer.end())
        details.gated = gated->is_string() || (gated->is_boolean() && gated->get<bool>());
    // One name or several; the tags name it too
    std::string names;
    if (const auto card = answer.find("cardData"); card != answer.end() && card->is_object()) {
        names = TextOf(*card, "license");
        if (const auto several = card->find("license"); several != card->end() && several->is_array()) {
            for (const auto& license : *several)
                if (license.is_string()) names += (names.empty() ? "" : ", ") + license.get<std::string>();
        }
    }
    if (const auto tags = answer.find("tags"); names.empty() && tags != answer.end() && tags->is_array()) {
        constexpr std::string_view kTag = "license:";
        for (const auto& tag : *tags)
            if (tag.is_string() && tag.get_ref<const std::string&>().starts_with(kTag))
                names = tag.get<std::string>().substr(kTag.size());
    }
    // The Parquet copy names none: what its dataset said stays
    TakeLicense(names, details);
    return {};
}

HttpsRequest FilesRequest(const Source& source, const std::string& page) {
    if (source.From() == Provider::HuggingFace) {
        HttpsRequest request;
        request.url = kHubApi + source.id + "/tree/" + Escaped(source.version.empty() ? "main" : source.version) +
                      "?recursive=true";
        if (!page.empty()) request.url += "&cursor=" + Escaped(page);
        return request;
    }
    auto body = KaggleNames(source);
    AddKaggleVersion(source, body);
    body["pageSize"] = kKagglePageSize;
    if (!page.empty()) body["pageToken"] = page;
    return KaggleRequest(source.kind == Kind::KaggleCompetition ? "competitions.CompetitionApiService/ListDataFiles"
                                                                : "datasets.DatasetApiService/ListDatasetFiles",
                         body);
}

Failure AppendPage(const Source& source, const std::string& text, const std::string& link, bool with_token,
                   Listing& listing) {
    json answer;
    if (auto failure = ReadAnswer(source, text, with_token, answer); failure.Failed()) return failure;
    const bool hugging_face = source.From() == Provider::HuggingFace;
    const std::string name = ProviderName(source.From());
    const Failure unreadable{Problem::Other, name + " sent a file list the Engine cannot read.", {}};

    json files = json::array();
    std::string next;
    if (hugging_face) {
        files = std::move(answer);
        next = NextCursor(link);
    } else {
        if (!answer.is_object()) return unreadable;
        next = TextOf(answer, "nextPageToken");
        const auto found = answer.find(source.kind == Kind::KaggleCompetition ? "files" : "datasetFiles");
        if (found != answer.end() && !found->is_null()) files = std::move(*found);  // left out when there are none
    }
    if (!files.is_array()) return unreadable;
    if (!next.empty() && !listing.pages.insert(next).second)
        return {Problem::Other, name + " sends the same page of the file list again and again.", {}};
    // Each of them leads to one more page after the first
    if (listing.pages.size() >= kMaxPages)
        return {Problem::Other,
                name + "'s file list has more than " + Number(kMaxPages) + " pages, more than the Engine reads.",
                RulesUrl(source)};

    for (const auto& file : files) {
        if (hugging_face && TextOf(file, "type") != "file") continue;  // a folder
        auto path = TextOf(file, hugging_face ? "path" : "name");
        if (path.empty()) return unreadable;
        if (listing.files.size() == kMaxFiles)
            return {Problem::Other,
                    "This dataset has more than " + Number(kMaxFiles) + " files, more than the Engine lists.",
                    RulesUrl(source)};
        listing.newest = (std::max)(listing.newest, DayOf(TextOf(file, "creationDate")));
        AddFile(std::move(path), BytesOf(file, hugging_face ? "size" : "totalBytes"), listing);
    }
    listing.next_page = std::move(next);
    return {};
}

Failure CheckListing(const Source& source, const Listing& listing) {
    if (listing.files.empty())
        return {Problem::NoFiles,
                listing.left_out > 0 ? "None of its files can be downloaded: their names are not safe on this computer, too long, or "
                                       "ones the Engine uses itself, such as source.json."
                                     : "There are no files to download.",
                RulesUrl(source)};
    if (source.From() != Provider::HuggingFace) return {};
    // The old way: <name>.py at the top builds the rows from the other files
    const auto script = source.id.substr(source.id.find('/') + 1) + ".py";
    const bool scripted = std::any_of(listing.files.begin(), listing.files.end(),
                                      [&script](const File& file) { return file.path == script; });
    if (!scripted) return {};
    return {Problem::LoadingScript,
            "A Python script puts this dataset together, and the Engine does not run it. Hugging Face keeps most such "
            "datasets as Parquet files too: take the Parquet copy.",
            RulesUrl(source)};
}

HttpsRequest FileRequest(const Source& source, const std::string& path) {
    if (source.From() == Provider::HuggingFace) {
        HttpsRequest request;
        request.url = kHubFiles + source.id + "/resolve/" + Escaped(source.version.empty() ? "main" : source.version);
        for (size_t start = 0; start < path.size();) {
            const auto end = (std::min)(path.find('/', start), path.size());
            request.url += "/" + Escaped(std::string_view(path).substr(start, end - start));
            start = end + 1;
        }
        return request;
    }
    auto body = KaggleNames(source);
    AddKaggleVersion(source, body);
    body["fileName"] = path;
    return KaggleRequest(source.kind == Kind::KaggleCompetition ? "competitions.CompetitionApiService/DownloadDataFile"
                                                                : "datasets.DatasetApiService/DownloadDataset",
                         body);
}

Source ParquetCopy(const Source& source) {
    auto copy = source;
    copy.version = kParquetRevision;
    return copy;
}

std::filesystem::path DownloadFolder(const Source& source, const Listing& listing) {
    std::string version = !source.version.empty() ? source.version : !listing.newest.empty() ? listing.newest : "current";
    if (IsCommit(version)) version.resize(12);
    std::string id = source.id;
    // One folder for each source, so owner and name share it: a/b as a--b
    if (const auto slash = id.find('/'); slash != std::string::npos) id.replace(slash, 1, "--");
    const bool own_dashes = source.id.find("--") != std::string::npos;  // a--b/c would be a/b--c
    return std::filesystem::path(ProviderId(source.From())) / PathFromText(FolderName(id, source.id, own_dashes)) /
           PathFromText(FolderName(version, version, false));
}

}  // namespace cyxwiz::hub
