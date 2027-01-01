// Datasets on Kaggle and Hugging Face: what a user pastes, the requests sent
// for it, and the providers' answers read into one file list and plain words
// (TOFIX268 slice 268.2). No network.
//
// The answers are written by hand in the providers' shapes. Sure, from the
// ticket: Kaggle's calls, files / datasetFiles with name, totalBytes and
// creationDate, nextPageToken, currentVersionNumber, info.licenses[].name and
// {code, message}; Hugging Face's sha, gated, cardData.license, the license
// tag, and the tree's type, size and path (read live on 2026-12-30). Assumed:
// the bodies of GetDataset and GetDatasetMetadata, sizes as text, the cursor in
// the Link header, the X-Error-Code names, which refusals carry them, and what
// a good token gets from Kaggle's token check (an object, maybe with userName).
#include "core/hub_datasets.h"
#include "core/path_text.h"
#include "core/portable_name.h"

#include <cyxwiz/utilities.h>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cyxwiz;
using namespace cyxwiz::hub;
using nlohmann::json;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

const std::string kCommit = "0123456789abcdef0123456789abcdef01234567";

const Source kDataset{Kind::KaggleDataset, "some-owner/some-data", {}};
const Source kCompetition{Kind::KaggleCompetition, "some-competition", {}};
const Source kHubDataset{Kind::HuggingFaceDataset, "some-owner/some.data", {}};

void TestParse() {
    struct Case {
        std::string typed;
        Provider provider;
        Kind kind;
        std::string id;
        std::string version;
    };
    const Case good[] = {
        {"https://www.kaggle.com/datasets/some-owner/some-data", Provider::Kaggle, Kind::KaggleDataset, "some-owner/some-data", ""},
        {"https://www.kaggle.com/datasets/some-owner/some_data/versions/12?select=a.csv", Provider::Kaggle, Kind::KaggleDataset,
         "some-owner/some_data", "12"},
        {"www.kaggle.com/datasets/some-owner/some-data/data", Provider::Kaggle, Kind::KaggleDataset, "some-owner/some-data", ""},
        {"HTTPS://Kaggle.com/competitions/some-competition/data#files", Provider::Kaggle, Kind::KaggleCompetition,
         "some-competition", ""},
        {"https://www.kaggle.com/c/some-competition/", Provider::Kaggle, Kind::KaggleCompetition, "some-competition", ""},
        {" \"some-competition\"\r\n", Provider::Kaggle, Kind::KaggleCompetition, "some-competition", ""},
        {"some-owner/some-data", Provider::Kaggle, Kind::KaggleDataset, "some-owner/some-data", ""},
        {"some-owner/some-data/versions/3", Provider::Kaggle, Kind::KaggleDataset, "some-owner/some-data", "3"},
        {"competitions/some-competition", Provider::Kaggle, Kind::KaggleCompetition, "some-competition", ""},
        {"https://huggingface.co/datasets/some-owner/some.data", Provider::HuggingFace, Kind::HuggingFaceDataset,
         "some-owner/some.data", ""},
        {"<https://huggingface.co/datasets/some-owner/some.data/tree/main/data>", Provider::HuggingFace,
         Kind::HuggingFaceDataset, "some-owner/some.data", "main"},
        {"https://huggingface.co/datasets/some-owner/some.data/blob/refs%2Fpr%2F1/a.csv", Provider::HuggingFace,
         Kind::HuggingFaceDataset, "some-owner/some.data", "refs/pr/1"},
        {"hf.co/datasets/olddata/viewer/default/train", Provider::HuggingFace, Kind::HuggingFaceDataset, "olddata", ""},
        {"https://huggingface.co/datasets/olddata/tree/v1.0", Provider::HuggingFace, Kind::HuggingFaceDataset, "olddata", "v1.0"},
        {"some-owner/some.data", Provider::HuggingFace, Kind::HuggingFaceDataset, "some-owner/some.data", ""},
        {"some-owner/some.data@v1.0", Provider::HuggingFace, Kind::HuggingFaceDataset, "some-owner/some.data", "v1.0"},
        {"datasets/some-owner/some.data", Provider::HuggingFace, Kind::HuggingFaceDataset, "some-owner/some.data", ""},
        // An address says itself whose it is
        {"https://huggingface.co/datasets/some-owner/some.data", Provider::Kaggle, Kind::HuggingFaceDataset,
         "some-owner/some.data", ""},
        {"https://www.kaggle.com/c/some-competition", Provider::HuggingFace, Kind::KaggleCompetition, "some-competition", ""},
    };
    for (const auto& item : good) {
        const auto parsed = ParseSource(item.typed, item.provider);
        Check(parsed.Ok(), item.typed + " is accepted, not: " + parsed.error);
        Check(parsed.source.kind == item.kind && parsed.source.id == item.id && parsed.source.version == item.version,
              item.typed + " is read as " + parsed.source.id + " version " + parsed.source.version);
    }

    const std::pair<std::string, Provider> bad[] = {
        {"", Provider::Kaggle},
        {" \t\n", Provider::HuggingFace},
        {"\"\"", Provider::Kaggle},
        {std::string(5000, 'a'), Provider::Kaggle},
        {"https://example.com/datasets/a/b", Provider::Kaggle},
        {"https://www.kaggle.com@example.com/datasets/a/b", Provider::Kaggle},
        {"https://www.kaggle.com.example.com/datasets/a/b", Provider::Kaggle},
        {"ftp://www.kaggle.com/datasets/a/b", Provider::Kaggle},
        {"https://www.kaggle.com/code/a/b", Provider::Kaggle},
        {"https://www.kaggle.com/datasets/a", Provider::Kaggle},
        {"https://www.kaggle.com/datasets/a/b/versions/x", Provider::Kaggle},
        {"https://www.kaggle.com", Provider::Kaggle},
        {"https://huggingface.co/a/b", Provider::HuggingFace},
        {"https://huggingface.co/datasets", Provider::HuggingFace},
        {"https://huggingface.co/datasets/a/b/tree/..%2F..", Provider::HuggingFace},
        {"https://huggingface.co/datasets/a%2Fb%2Fc/d", Provider::HuggingFace},
        {"a/b/c", Provider::Kaggle},
        {"a/b/c", Provider::HuggingFace},
        {"../secret", Provider::Kaggle},
        {"a/..", Provider::HuggingFace},
        {"C:\\data\\train.csv", Provider::Kaggle},
        {"/home/me/train.csv", Provider::HuggingFace},
        {"data/train.csv", Provider::Kaggle},
        {"two words", Provider::Kaggle},
        {"a/b@", Provider::HuggingFace},
        {"a/b\r\nX: y", Provider::HuggingFace},
    };
    for (const auto& [typed, provider] : bad) {
        const auto parsed = ParseSource(typed, provider);
        Check(!parsed.Ok() && parsed.source.id.empty(), "refused: " + typed);
    }
}

// Checks a Kaggle call: always a POST to its API
void CheckCall(const HttpsRequest& request, const std::string& method, const json& body) {
    Check(request.url == "https://api.kaggle.com/v1/" + method, "the call " + method + ", not " + request.url);
    Check(json::parse(request.json_body) == body, method + " is asked with " + request.json_body);
}

void CheckGet(const HttpsRequest& request, const std::string& url) {
    Check(request.url == url && request.json_body.empty(), "GET " + url + ", not " + request.url);
}

void TestRequests() {
    const std::string competitions = "competitions.CompetitionApiService/";
    const std::string datasets = "datasets.DatasetApiService/";
    CheckCall(FilesRequest(kCompetition, ""), competitions + "ListDataFiles",
              {{"competitionName", "some-competition"}, {"pageSize", 200}});
    CheckCall(FilesRequest(kCompetition, "next/1"), competitions + "ListDataFiles",
              {{"competitionName", "some-competition"}, {"pageSize", 200}, {"pageToken", "next/1"}});
    CheckCall(FileRequest(kCompetition, "train/a b.csv"), competitions + "DownloadDataFile",
              {{"competitionName", "some-competition"}, {"fileName", "train/a b.csv"}});
    Check(DetailsRequests(kCompetition).empty(), "a competition has no details to ask for");

    auto versioned = kDataset;
    versioned.version = "3";
    CheckCall(FilesRequest(kDataset, ""), datasets + "ListDatasetFiles",
              {{"ownerSlug", "some-owner"}, {"datasetSlug", "some-data"}, {"pageSize", 200}});
    CheckCall(FilesRequest(versioned, ""), datasets + "ListDatasetFiles",
              {{"ownerSlug", "some-owner"}, {"datasetSlug", "some-data"}, {"pageSize", 200}, {"datasetVersionNumber", 3}});
    CheckCall(FileRequest(versioned, "a.csv"), datasets + "DownloadDataset",
              {{"ownerSlug", "some-owner"}, {"datasetSlug", "some-data"}, {"datasetVersionNumber", 3}, {"fileName", "a.csv"}});
    const auto details = DetailsRequests(kDataset);
    Check(details.size() == 2, "a Kaggle dataset's version and licence are two calls");
    CheckCall(details[0], datasets + "GetDataset", {{"ownerSlug", "some-owner"}, {"datasetSlug", "some-data"}});
    CheckCall(details[1], datasets + "GetDatasetMetadata", {{"ownerSlug", "some-owner"}, {"datasetSlug", "some-data"}});

    const std::string api = "https://huggingface.co/api/datasets/some-owner/some.data";
    auto pinned = kHubDataset;
    pinned.version = kCommit;
    CheckGet(DetailsRequests(kHubDataset).at(0), api);
    CheckGet(DetailsRequests(pinned).at(0), api + "/revision/" + kCommit);
    CheckGet(FilesRequest(kHubDataset, ""), api + "/tree/main?recursive=true");
    CheckGet(FilesRequest(pinned, "ab+/=="), api + "/tree/" + kCommit + "?recursive=true&cursor=ab%2B%2F%3D%3D");
    CheckGet(FileRequest(pinned, "data/caf\xc3\xa9 #1?.csv"),
             "https://huggingface.co/datasets/some-owner/some.data/resolve/" + kCommit + "/data/caf%C3%A9%20%231%3F.csv");
    CheckGet(FilesRequest(ParquetCopy(pinned), ""), api + "/tree/refs%2Fconvert%2Fparquet?recursive=true");

    Check(ProviderHosts(Provider::Kaggle) == std::vector<std::string>{"api.kaggle.com", "www.kaggle.com"} &&
              ProviderHosts(Provider::HuggingFace) == std::vector<std::string>{"huggingface.co", "hf.co"},
          "the hosts that may get a token");
    Check(RulesUrl(kCompetition) == "https://www.kaggle.com/competitions/some-competition/rules" &&
              RulesUrl(kDataset) == "https://www.kaggle.com/datasets/some-owner/some-data" &&
              RulesUrl(kHubDataset) == "https://huggingface.co/datasets/some-owner/some.data",
          "the page with the rules or the licence");
}

void TestDetails() {
    auto details = KnownDetails(kCompetition);
    Check(details.license == "Competition rules" && details.version.empty(), "a competition's rules are its licence");

    details = KnownDetails(kDataset);
    Check(!ReadDetails(kDataset, R"({"id":7,"currentVersionNumber":4,"versions":[{"versionNumber":4},{"versionNumber":3}]})", true, details).Failed(),
          "GetDataset is read");
    Check(!ReadDetails(kDataset, R"({"info":{"title":"Some data","licenses":[{"name":"CC0-1.0"},{"name":"other"},{}]}})", true, details).Failed(),
          "GetDatasetMetadata is read");
    Check(details.version == "4" && details.license == "CC0-1.0, other" && !details.gated, "version and licence come together");
    auto versioned = kDataset;
    versioned.version = "2";
    details = KnownDetails(versioned);
    Check(!ReadDetails(versioned, R"({"currentVersionNumber":4})", true, details).Failed() && details.version == "2", "the version asked for stays");

    details = KnownDetails(kHubDataset);
    Check(!ReadDetails(kHubDataset, R"({"id":"some-owner/some.data","private":false,"gated":"manual","disabled":false,"sha":")" + kCommit +
                                        R"(","tags":["license:mit"],"cardData":{"license":"cc-by-4.0"},"siblings":[{"rfilename":"a.csv"}]})",
                       true, details)
               .Failed(),
          "a Hugging Face dataset is read");
    Check(details.version == kCommit && details.license == "cc-by-4.0" && details.gated, "commit, licence and gate");
    // The Parquet copy has no card: the licence read before stays
    Check(!ReadDetails(ParquetCopy(kHubDataset), R"({"sha":"ffffffffffffffffffffffffffffffffffffffff","gated":false})", true, details).Failed() &&
              details.version == std::string(40, 'f') && details.license == "cc-by-4.0" && !details.gated,
          "the Parquet copy's own commit");
    details = {};
    Check(!ReadDetails(kHubDataset, R"({"gated":false,"tags":["size:small","license:mit"],"cardData":null})", true, details).Failed() &&
              details.license == "mit" && details.version.empty(),
          "a licence from the tags");
    details = {};
    Check(!ReadDetails(kHubDataset, R"({"cardData":{"license":["mit","apache-2.0"]}})", true, details).Failed() && details.license == "mit, apache-2.0",
          "two licences");

    // A licence that is no short line counts as none
    struct Place {
        Source source;
        std::string before;
        std::string after;
    };
    const Place places[] = {
        {kDataset, R"({"info":{"licenses":[{"name":")", R"("}]}})"},
        {kDataset, R"({"info":{"licenses":[{"name":"mit"},{"name":")", R"("}]}})"},
        {kHubDataset, R"({"cardData":{"license":")", R"("}})"},
        {kHubDataset, R"({"cardData":{"license":["mit",")", R"("]}})"},
        {kHubDataset, R"({"tags":["license:)", R"("]})"},
    };
    for (const auto& place : places) {
        const auto license_of = [&place](const std::string& name) {
            Details read;
            Check(!ReadDetails(place.source, place.before + name + place.after, true, read).Failed(), "a licence is read: " + name);
            return read.license;
        };
        const std::string longest(300 - license_of("x").size() + 1, 'l');
        Check(license_of(longest).size() == 300 && license_of(longest).ends_with(longest), "a long licence after " + place.before);
        for (const std::string& bad : {longest + "l", std::string("one\\nand more"), std::string("one\\u001b[2J")})
            Check(license_of(bad).empty(), "no licence, and no part of a list: " + place.before + bad);
    }

    for (const std::string text : {"", "<html></html>", "12", "\"text\""}) {
        const auto failure = ReadDetails(kDataset, text, true, details);
        Check(failure.problem == Problem::Other && !failure.message.empty(), "not an answer: " + text);
    }
}

// Whether a token was sent decides what an error in the shape of an answer means
void TestErrorsInAnswers() {
    const std::string unauthenticated = R"({"code":401,"message":"Unauthenticated"})";
    struct Case {
        Source source;
        bool with_token;
        std::string link;
        std::string words;
    };
    const std::string kaggle_token = kKaggleTokenPage;
    const std::string hub_token = kHuggingFaceTokenPage;
    const Case cases[] = {
        {kDataset, false, kaggle_token, "save it in Preferences"},
        {kDataset, true, kaggle_token, "did not accept your token"},
        {kCompetition, false, kaggle_token, "save it in Preferences"},
        {kCompetition, true, kaggle_token, "did not accept your token"},
        {kHubDataset, false, hub_token, "save your token in Preferences"},
        {kHubDataset, true, hub_token, "did not accept your token"},
    };
    for (const auto& item : cases) {
        Details details;
        Listing listing;
        for (const auto& failure : {ReadDetails(item.source, unauthenticated, item.with_token, details),
                                    AppendPage(item.source, unauthenticated, "", item.with_token, listing)}) {
            const auto what = item.source.id + (item.with_token ? " with" : " without") + " a token: " + failure.message;
            Check(failure.problem == Problem::Token && failure.link == item.link && Contains(failure.message, item.words), what);
            Check(Contains(failure.message, "did not accept") == item.with_token, what);
        }
    }
}

void TestKagglePages() {
    Listing listing;
    Check(!AppendPage(kCompetition,
                      R"({"files":[{"ref":"train.csv","name":"train.csv","description":"","totalBytes":1048576,"url":"","creationDate":"2025-03-01T10:00:00.123Z"},)"
                      R"({"name":"images/1.png","totalBytes":"2048","creationDate":"2025-04-02T10:00:00Z"}],"nextPageToken":"page2"})",
                      "", true, listing)
               .Failed(),
          "the first page");
    Check(listing.next_page == "page2" && listing.files.size() == 2, "there is a second page");
    Check(!AppendPage(kCompetition, R"({"files":[{"name":"test.csv","creationDate":"soon"},{"name":"notes.txt","totalBytes":null}],"nextPageToken":""})", "", true, listing)
               .Failed(),
          "the last page");
    Check(listing.next_page.empty() && listing.files.size() == 4 && listing.left_out == 0, "all files are in one list");
    Check(listing.files[0].path == "train.csv" && listing.files[0].bytes == 1048576u && listing.files[1].bytes == 2048u, "names and sizes");
    Check(!listing.files[2].bytes && !listing.files[3].bytes, "a size the provider leaves out stays unknown");
    Check(listing.newest == "2025-04-02", "the newest file's day: " + listing.newest);
    Check(!CheckListing(kCompetition, listing).Failed(), "the list is of use");
    Check(DownloadFolder(kCompetition, listing).generic_string() == "kaggle/some-competition/2025-04-02", "a competition's folder");

    Listing files;
    Check(!AppendPage(kDataset, R"({"datasetFiles":[{"name":"a.csv","totalBytes":5,"fileType":".csv"}]})", "", true, files).Failed() &&
              files.files.size() == 1 && files.next_page.empty(),
          "a dataset's files, without a page token");
    auto versioned = kDataset;
    versioned.version = "3";
    Check(DownloadFolder(versioned, files).generic_string() == "kaggle/some-owner--some-data/3" &&
              DownloadFolder(kDataset, files).generic_string() == "kaggle/some-owner--some-data/current",
          "a dataset's folder");

    // An error in the shape of an answer, and a list without an end
    auto failure = AppendPage(kCompetition, R"({"code":403,"message":"You must accept this competition's rules"})", "", true, listing);
    Check(failure.problem == Problem::RulesNotAccepted && failure.link == RulesUrl(kCompetition), "the rules are not accepted yet");
    failure = AppendPage(kDataset, R"({"code":404,"message":"Not found"})", "", true, files);
    Check(failure.problem == Problem::NotFound, "an error of a dataset");
    Listing endless;
    const std::string page = R"({"files":[],"nextPageToken":"again"})";
    Check(!AppendPage(kCompetition, page, "", true, endless).Failed() && AppendPage(kCompetition, page, "", true, endless).problem == Problem::Other,
          "the same page twice is refused");
    const auto leads_to = [](const std::string& token) { return json::object({{"files", json::array()}, {"nextPageToken", token}}).dump(); };
    Listing circle;
    Check(!AppendPage(kCompetition, leads_to("A"), "", true, circle).Failed() && !AppendPage(kCompetition, leads_to("B"), "", true, circle).Failed() &&
              AppendPage(kCompetition, leads_to("A"), "", true, circle).problem == Problem::Other,
          "pages that lead back to an earlier one are refused");
    Listing many;
    for (size_t page_number = 1; page_number < kMaxPages; ++page_number)
        Check(!AppendPage(kCompetition, leads_to(std::to_string(page_number)), "", true, many).Failed(), "page " + std::to_string(page_number));
    failure = AppendPage(kCompetition, leads_to("one more"), "", true, many);
    Check(failure.problem == Problem::Other && Contains(failure.message, "2000 pages"), "a list has an end: " + failure.message);
    for (const std::string text : {"[]", "not json", R"({"files":{}})", R"({"files":[{"totalBytes":1}]})", R"({"files":["a.csv"]})"})
        Check(AppendPage(kCompetition, text, "", true, endless).problem == Problem::Other, "not a file list: " + text);

    Listing none;
    Check(!AppendPage(kCompetition, "{}", "", true, none).Failed() && CheckListing(kCompetition, none).problem == Problem::NoFiles, "no files at all");
}

void TestHubPages() {
    Listing listing;
    Check(!AppendPage(kHubDataset,
                      R"([{"type":"directory","oid":"d1","size":0,"path":"data"},{"type":"file","oid":"f1","size":5107,"path":"data/iris.csv"},)"
                      R"({"type":"file","oid":"f2","size":300,"path":".gitattributes"}])",
                      "<https://huggingface.co/api/datasets/some-owner/some.data/tree/main?recursive=true&limit=1000&cursor=ZXlK+/==>; rel=\"next\"",
                      true, listing)
               .Failed(),
          "the first page");
    Check(listing.files.size() == 2 && listing.files[0].path == "data/iris.csv" && listing.files[0].bytes == 5107u, "files, not folders");
    Check(listing.next_page == "ZXlK+/==", "the next page's cursor: " + listing.next_page);
    Check(!AppendPage(kHubDataset, R"([{"type":"file","path":"README.md"}])", "", true, listing).Failed(), "the last page");
    Check(listing.files.size() == 3 && !listing.files[2].bytes && listing.next_page.empty(), "the last page is added");
    Check(!CheckListing(kHubDataset, listing).Failed(), "the list is of use");
    Listing other;
    Check(!AppendPage(kHubDataset, "[]", "<https://huggingface.co/x?cursor=a%3D>; rel=\"prev\"", true, other).Failed() && other.next_page.empty(),
          "only the next page counts");
    Check(!AppendPage(kHubDataset, "[]", "<https://huggingface.co/x?recursive=true&cursor=a%3D&limit=9>; rel=\"next\"", true, other).Failed() &&
              other.next_page == "a=",
          "a cursor that is still escaped");
    Check(AppendPage(kHubDataset, R"({"error":"x"})", "", true, other).problem == Problem::Other, "not a file list");

    auto pinned = kHubDataset;
    pinned.version = kCommit;
    Check(DownloadFolder(pinned, listing).generic_string() == "huggingface/some-owner--some.data/0123456789ab", "a commit's folder is short");

    // A dataset put together by a script: its Parquet copy is offered
    Check(!AppendPage(kHubDataset, R"([{"type":"file","size":9,"path":"some.data.py"}])", "", true, listing).Failed(), "a script among the files");
    const auto failure = CheckListing(kHubDataset, listing);
    Check(failure.problem == Problem::LoadingScript && Contains(failure.message, "Parquet"), "the script is not run");
    Listing copy;
    Check(!AppendPage(ParquetCopy(kHubDataset), R"([{"type":"file","size":9,"path":"default/train/0000.parquet"}])", "", true, copy).Failed() &&
              !CheckListing(ParquetCopy(kHubDataset), copy).Failed(),
          "the Parquet copy is a list like any other");
}

// Two sources, or two versions of one, never end up in one folder
void TestFolders() {
    const auto folder = [](Kind kind, const std::string& id, const std::string& version) {
        return DownloadFolder({kind, id, version}, {}).generic_string();
    };
    // "-" and the first eight letters of the digest of what the part stands for
    const auto digest = [](const std::string& text) { return "-" + Utilities::HashText(text, "sha256").sha256_hash.substr(0, 8); };
    Check(digest("abc") == "-ba7816bf", "the digest is SHA-256");

    // Nothing had to be changed: the plain name
    Check(folder(Kind::KaggleDataset, "owner/name", "3") == "kaggle/owner--name/3", "a dataset's folder");
    Check(folder(Kind::KaggleCompetition, "some-competition", "") == "kaggle/some-competition/current", "a competition's folder");
    Check(folder(Kind::HuggingFaceDataset, "olddata", "v1.0") == "huggingface/olddata/v1.0", "a dataset without an owner");
    Check(folder(Kind::HuggingFaceDataset, "owner/name", kCommit) == "huggingface/owner--name/0123456789ab", "a commit's folder");

    // Letters a folder cannot have
    Check(folder(Kind::HuggingFaceDataset, "owner/name", "refs/pr/1") == "huggingface/owner--name/refs_pr_1" + digest("refs/pr/1"),
          "a branch with slashes: " + folder(Kind::HuggingFaceDataset, "owner/name", "refs/pr/1"));
    Check(folder(Kind::HuggingFaceDataset, "owner/name", "refs_pr_1") == "huggingface/owner--name/refs_pr_1", "a branch without them");
    Check(folder(Kind::HuggingFaceDataset, "owner/name", "aux") == "huggingface/owner--name/_aux" + digest("aux"), "a device's name");
    Check(folder(Kind::HuggingFaceDataset, "owner/name", "_aux") == "huggingface/owner--name/_aux", "and the one it was changed to");

    // Two dashes of its own
    Check(folder(Kind::KaggleDataset, "a--b/c", "3") == "kaggle/a--b--c" + digest("a--b/c") + "/3", "two dashes in the owner");
    Check(folder(Kind::KaggleDataset, "a/b--c", "3") == "kaggle/a--b--c" + digest("a/b--c") + "/3", "two dashes in the name");
    Check(folder(Kind::HuggingFaceDataset, "a--b", "") == "huggingface/a--b" + digest("a--b") + "/current", "two dashes and no owner");
    Check(folder(Kind::HuggingFaceDataset, "a/b", "") == "huggingface/a--b/current", "the dataset it would share with");

    // As long as a part may be, and longer
    const std::string longest(80, 'v');
    Check(folder(Kind::HuggingFaceDataset, "owner/name", longest) == "huggingface/owner--name/" + longest, "eighty letters stay");
    for (const auto& version : {longest + "v", longest + std::string(174, 'v') + "1", longest + std::string(174, 'v') + "2"})
        Check(folder(Kind::HuggingFaceDataset, "owner/name", version) == "huggingface/owner--name/" + std::string(71, 'v') + digest(version),
              "a branch of " + std::to_string(version.size()) + " letters is cut");
    const std::string owner(100, 'o');
    Check(folder(Kind::KaggleDataset, owner + "/name", "3") == "kaggle/" + std::string(71, 'o') + digest(owner + "/name") + "/3",
          "a long owner is cut");
    // 70 letters and one of two bytes: it goes whole
    const std::string accented = std::string(70, 'v') + "\xc3\xa9" + std::string(20, 'v');
    const auto cut = DownloadFolder({Kind::HuggingFaceDataset, "owner/name", accented}, {});
    Check(PathText(cut.filename()) == std::string(70, 'v') + digest(accented), "no letter is cut in two: " + PathText(cut.filename()));
}

void TestNames() {
    Listing listing;
    Check(!AppendPage(kCompetition,
                      R"({"files":[{"name":"../up.csv"},{"name":"a/../../up.csv"},{"name":"/root.csv"},{"name":"C:/disk.csv"},)"
                      R"({"name":"back\\slash.csv"},{"name":"a//b.csv"},{"name":"folder/"},{"name":"."},)"
                      R"({"name":"Data.csv"},{"name":"data.CSV"},)"
                      R"({"name":"aux.csv"},{"name":"what?.csv"},{"name":"end./x.csv"},{"name":"x\u0001.csv"},)"
                      R"({"name":"rec_10:30:00.wav"},{"name":"rec_10_30_00.wav"}]})",
                      "", true, listing)
               .Failed(),
          "a list with unsafe names is read");
    Check(listing.left_out == 11, "unsafe names and a second of the same name are left out: " + std::to_string(listing.left_out));
    Check(listing.files.size() == 5 && listing.files[0].Local() == "Data.csv" && listing.files[0].renamed.empty(), "the others stay");
    Check(listing.files[1].path == "aux.csv" && listing.files[1].Local() == "_aux.csv", "a device's name is changed on the disk only");
    Check(listing.files[2].path == "what?.csv" && listing.files[2].Local() == "what_.csv", "a letter Windows refuses");
    Check(listing.files[3].Local() == "end._/x.csv", "an end Windows drops: " + listing.files[3].Local());
    Check(listing.files[4].path == "rec_10:30:00.wav" && listing.files[4].Local() == "rec_10_30_00.wav",
          "a time in a name, and not a second file of that name on the disk");

    // As long as a name and a path may be, and one letter more
    const std::string part(kMaxSafePartBytes, 'a');
    const std::string path = part + "/" + part.substr(1);
    json files = json::array();
    for (const auto& name : {part, part + "a", path, path + "/b"}) files.push_back(json::object({{"name", name}}));
    Listing lengths;
    Check(!AppendPage(kCompetition, json::object({{"files", files}}).dump(), "", true, lengths).Failed(), "a list with long names is read");
    Check(path.size() == kMaxSafePathBytes && lengths.left_out == 2 && lengths.files.size() == 2 && lengths.files[0].Local() == part &&
              lengths.files[1].Local() == path,
          "names that are too long to save are left out: " + std::to_string(lengths.left_out));

    Listing unsafe;
    Check(!AppendPage(kCompetition, R"({"files":[{"name":"../up.csv"}]})", "", true, unsafe).Failed(), "only unsafe names");
    const auto failure = CheckListing(kCompetition, unsafe);
    Check(failure.problem == Problem::NoFiles && Contains(failure.message, "not safe"), "the reason is said: " + failure.message);
}

// The Engine's note on a download lies beside the files, and so does what is
// there of a file for a while: no file of a list may take one of those places
void TestOurNames() {
    const std::string ours[] = {
        "source.json", "Source.JSON", "source.json/a.csv", "SOURCE.json.ZIP", "source.json.tmp", "source.json.tmp/a.csv",
        "source.json.tmp.zip",  // its folder would have the name without ".zip"
        "x.csv.cyxpart", "x.csv.cyxpart.json", "x.csv.cyxpart.json.tmp", "X.CSV.CyxPart", "data/x.csv.cyxpart", "x.csv.cyxzip",
        "x.csv.cyxone/a.csv", "x.csv.cyxone.zip", "photos.cyxagain/a.png", "photos.cyxunpack/cats/a.png"};
    const std::string others[] = {"data/source.json", "source.jsonl", "source.json.csv", "my source.json",
                                  "x.cyxpart.csv",    "cyxpart",      "x.tmp",           "x.tmp.zip"};
    json files = json::array();
    std::string expected;
    for (const auto& name : ours) files.push_back(json::object({{"name", name}}));
    for (const auto& name : others) {
        files.push_back(json::object({{"name", name}}));
        expected += name + ";";
    }
    Listing listing;
    Check(!AppendPage(kDataset, json::object({{"datasetFiles", files}}).dump(), "", true, listing).Failed(),
          "a list with the Engine's own names is read");
    std::string names;
    for (const auto& file : listing.files) names += file.path + ";";
    Check(names == expected, "only names that are in the way go: " + names);
    Check(listing.left_out == std::size(ours), "and are counted: " + std::to_string(listing.left_out));

    Listing only_ours;
    Check(!AppendPage(kDataset, R"({"datasetFiles":[{"name":"x.csv.cyxzip"}]})", "", true, only_ours).Failed(), "only such a name");
    const auto failure = CheckListing(kDataset, only_ours);
    Check(failure.problem == Problem::NoFiles && Contains(failure.message, "the Engine uses itself"), "the reason is said: " + failure.message);
}

void TestFiles() {
    const auto plain = MakeFile("data/a.csv", uint64_t{7});
    Check(plain && plain->Local() == "data/a.csv" && plain->renamed.empty() && plain->bytes == 7u, "a plain name is held once");
    const auto changed = MakeFile("a?.csv", std::nullopt);
    Check(changed && changed->path == "a?.csv" && changed->Local() == "a_.csv" && !changed->bytes, "another name on the disk");
    Check(!MakeFile("../a.csv", uint64_t{7}), "a path that leads elsewhere is no file");

    constexpr uint64_t kMost = (std::numeric_limits<uint64_t>::max)();
    Check(AddBytes(2, 3) == 5 && AddBytes(kMost - 1, 1) == kMost && AddBytes(kMost - 1, 2) == kMost && AddBytes(kMost, kMost) == kMost,
          "a sum of sizes never starts again from 0");

    const auto fixed = [](Kind kind, const std::string& version) { return HasFixedVersion({kind, "a/b", version}); };
    Check(fixed(Kind::KaggleDataset, "3") && fixed(Kind::HuggingFaceDataset, kCommit), "a number and a commit stay as they are");
    Check(!fixed(Kind::KaggleDataset, "") && !fixed(Kind::HuggingFaceDataset, "main") && !fixed(Kind::HuggingFaceDataset, "v1.0") &&
              !fixed(Kind::KaggleCompetition, ""),
          "the newest, a branch, a tag and a competition's files can change");
}

void TestDeviceNames() {
    for (const std::string name : {"con", "PRN", "aux.csv", "nul.tar.gz", "aux .csv", "con  .txt", "nul. .txt", "CONIN$", "conout$.log",
                                   "com1", "LPT9.txt", "COM\xc2\xb9", "lpt\xc2\xb2.txt", "com\xc2\xb3 .csv"}) {
        Check(IsDeviceName(name), "Windows opens a device for " + name);
        Check(PortableName(name) == "_" + name, "another name is used for " + name);
    }
    for (const std::string name : {"", "console.csv", "conin", "auxiliary", " aux", "com", "com0", "com10", "lptx", "COM\xc2\xb4", "a.con"})
        Check(!IsDeviceName(name), "not a device: " + name);
}

HttpsAnswer Refused(int status, const std::string& code = {}, const std::string& body = {}) {
    HttpsAnswer answer;
    answer.outcome = HttpsOutcome::Refused;
    answer.status = status;
    answer.message = "The host refused the request.";
    answer.error_code = code;
    answer.error_body = body;
    return answer;
}

void TestFailures() {
    struct Case {
        Source source;
        HttpsAnswer answer;
        bool with_token;
        Problem problem;
        std::string link;
        std::string words;
    };
    const std::string kaggle_token = "https://www.kaggle.com/settings";
    const std::string hub_token = "https://huggingface.co/settings/tokens";
    const Case cases[] = {
        {kCompetition, Refused(401), false, Problem::Token, kaggle_token, "needs a token"},
        {kCompetition, Refused(403), false, Problem::Token, kaggle_token, "needs a token"},
        {kCompetition, Refused(401), true, Problem::Token, kaggle_token, "did not accept your token"},
        {kCompetition, Refused(403), true, Problem::RulesNotAccepted, RulesUrl(kCompetition), "accepted the competition's rules"},
        {kCompetition, Refused(404), true, Problem::NotFound, "", "some-competition"},
        {kDataset, Refused(401), false, Problem::Token, kaggle_token, "needs a token"},
        {kDataset, Refused(403), false, Problem::Token, kaggle_token, "Kaggle shows no public dataset named \"some-owner/some-data\". Check the name."},
        {kDataset, Refused(403), true, Problem::AccessNotGranted, RulesUrl(kDataset), "private"},
        {kDataset, Refused(404), true, Problem::NotFound, "", "some-owner/some-data"},
        {kHubDataset, Refused(401, "GatedRepo"), false, Problem::AccessNotGranted, RulesUrl(kHubDataset), "save your token"},
        {kHubDataset, Refused(403, "GatedRepo"), true, Problem::AccessNotGranted, RulesUrl(kHubDataset), "ask for access"},
        {kHubDataset, Refused(403), true, Problem::AccessNotGranted, RulesUrl(kHubDataset), "ask for access"},
        {kHubDataset, Refused(401), false, Problem::Token, hub_token, "Check the name"},
        {kHubDataset, Refused(401, "RepoNotFound"), false, Problem::Token, hub_token, "Check the name"},
        {kHubDataset, Refused(404, "RepoNotFound"), true, Problem::NotFound, "", "to your account"},
        {kHubDataset, Refused(401), true, Problem::Token, hub_token, "did not accept your token"},
        {kHubDataset, Refused(404, "EntryNotFound"), true, Problem::NotFound, "", "version or file"},
        {ParquetCopy(kHubDataset), Refused(404, "RevisionNotFound"), false, Problem::NotFound, "", "no Parquet copy"},
        {kDataset, Refused(400, "", R"({"message":"Page size is wrong"})"), true, Problem::Other, "", "Kaggle says: Page size is wrong"},
        {kDataset, Refused(400, "", R"({"error":{"code":400,"message":"Page size is wrong","status":"INVALID_ARGUMENT"}})"), true,
         Problem::Other, "", "Kaggle says: Page size is wrong"},
        {kHubDataset, Refused(400, "", R"({"error":"Bad cursor"})"), true, Problem::Other, "", "Hugging Face says: Bad cursor"},
        {kDataset, Refused(500, "", "<html>"), true, Problem::Other, "", "The host refused the request."},
    };
    for (const auto& item : cases) {
        const auto failure = ExplainFailure(item.source, item.answer, item.with_token);
        const auto what = item.source.id + " " + std::to_string(item.answer.status) + " " + item.answer.error_code + ": " + failure.message;
        Check(failure.problem == item.problem && failure.link == item.link && Contains(failure.message, item.words), what);
    }

    // A reason with an address or a line of its own is not shown
    for (const std::string body : {R"({"message":"see https://files.example/a"})", R"({"message":"one\ntwo"})", R"({"message":7})",
                                   R"({"error":{"message":"one\ntwo"}})", R"({"error":{"code":400}})", R"({"error":[1]})"})
        Check(ExplainFailure(kDataset, Refused(400, "", body), true).message == "The host refused the request.", "not shown: " + body);

    HttpsAnswer busy;
    busy.outcome = HttpsOutcome::TooManyRequests;
    busy.status = 429;
    busy.retry_after_seconds = 40;
    Check(ExplainFailure(kDataset, busy, true).problem == Problem::TooManyRequests &&
              Contains(ExplainFailure(kDataset, busy, true).message, "Wait 40 seconds"),
          "the wait is said");
    HttpsAnswer offline;
    offline.outcome = HttpsOutcome::NotReachable;
    offline.message = "The host could not be reached.";
    const auto failure = ExplainFailure(kDataset, offline, true);
    Check(failure.problem == Problem::Other && failure.message == offline.message, "no answer keeps its own words");
    HttpsAnswer fine;
    fine.outcome = HttpsOutcome::Ok;
    Check(!ExplainFailure(kDataset, fine, true).Failed(), "nothing to explain");
}

void TestTokenCheck() {
    CheckGet(TokenCheckRequest(Provider::Kaggle), "https://api.kaggle.com/v1/hello");
    CheckGet(TokenCheckRequest(Provider::HuggingFace), "https://huggingface.co/api/whoami-v2");

    const auto answered = [](Provider provider, const std::string& text) {
        HttpsTextAnswer answer;
        answer.outcome = HttpsOutcome::Ok;
        answer.status = 200;
        answer.text = text;
        return ReadTokenCheck(provider, answer);
    };
    auto check = answered(Provider::Kaggle, R"({"userName":"some-user"})");
    Check(check.works && check.message == "Works: Kaggle accepted the token of the account some-user.", check.message);
    check = answered(Provider::HuggingFace, R"({"type":"user","name":"some-user"})");
    Check(check.works && check.message == "Works: Hugging Face accepted the token of the account some-user.", check.message);
    // An account that Kaggle does not name, or one not fit to show, is left out
    for (const std::string& text : {std::string("{}"), std::string(R"({"userName":7})"), std::string(R"({"userName":""})"),
                                    std::string(R"({"userName":"one\ntwo"})"), R"({"userName":")" + std::string(81, 'a') + R"("})"}) {
        check = answered(Provider::Kaggle, text);
        Check(check.works && check.message == "Works: Kaggle accepted the token.", "no account in " + text + ": " + check.message);
    }
    check = answered(Provider::HuggingFace, R"({"name":")" + std::string(81, 'a') + R"("})");
    Check(check.works && check.message == "Works: Hugging Face accepted the token.", "an account not fit to show: " + check.message);

    // Any other normal answer, such as the page of a proxy, is no yes
    for (const char* text : {"", "hello", "\"hello\"", "<html><body>Sign in</body></html>", "[]", R"([{"userName":"some-user"}])",
                             "null", R"({"error":"no"})", R"({"code":16,"message":"Unauthenticated"})"}) {
        check = answered(Provider::Kaggle, text);
        Check(!check.works && check.message == "Kaggle sent an answer the Engine cannot read.", std::string(text) + ": " + check.message);
    }
    for (const char* text : {"", "hello", "\"hello\"", "<html><body>Sign in</body></html>", "[]", R"([{"name":"some-user"}])", "null",
                             "{}", R"({"name":""})", R"({"name":7})", R"({"userName":"some-user"})", R"({"error":"no"})"}) {
        check = answered(Provider::HuggingFace, text);
        Check(!check.works && check.message == "Hugging Face sent an answer the Engine cannot read.", std::string(text) + ": " + check.message);
    }
    check = answered(Provider::Kaggle, R"({"code":401,"message":"Unauthenticated"})");
    Check(!check.works && Contains(check.message, "did not accept"), "an error in the shape of an answer: " + check.message);
    check = answered(Provider::Kaggle, R"({"code":500,"message":"Internal"})");
    Check(!check.works && Contains(check.message, "answer 500"), "another error in that shape: " + check.message);

    const auto failed = [](HttpsOutcome outcome, int status) {
        HttpsTextAnswer answer;
        answer.outcome = outcome;
        answer.status = status;
        answer.message = "What went wrong.";
        return ReadTokenCheck(Provider::Kaggle, answer);
    };
    for (const int status : {401, 403}) {
        check = failed(HttpsOutcome::Refused, status);
        Check(!check.works && check.message == "Kaggle did not accept the token. Create a new one and save it here.", check.message);
    }
    for (const auto& [outcome, status] : {std::pair{HttpsOutcome::NotReachable, 0}, std::pair{HttpsOutcome::NotTrusted, 0},
                                          std::pair{HttpsOutcome::TooManyRequests, 429}, std::pair{HttpsOutcome::Refused, 500}}) {
        check = failed(outcome, status);
        Check(!check.works && check.message == "What went wrong.", "the answer's own words: " + check.message);
    }
}

}  // namespace

int main() {
    TestParse();
    TestRequests();
    TestDetails();
    TestErrorsInAnswers();
    TestKagglePages();
    TestHubPages();
    TestFolders();
    TestNames();
    TestOurNames();
    TestFiles();
    TestDeviceNames();
    TestFailures();
    TestTokenCheck();
    std::cout << "hub datasets: OK\n";
    return 0;
}
