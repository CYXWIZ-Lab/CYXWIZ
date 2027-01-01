// A dataset's files listed and downloaded into a project's folder, from
// providers that are a server on this computer: pages, refusals, waits, going
// on after a cancel, the size limit, ZIP files, source.json, and that a second
// download fetches only what is missing. Then which files of a job came from a
// provider, for the question before they are sent (TOFIX268 slice 268.3).
#include "core/hub_download.h"

#include "support/download_test_kit.h"

#include <nlohmann/json.hpp>

#include "backend_pack_path.h"
#include "core/graph_model.h"
#include "core/hub_origin.h"
#include "core/hub_sent_files.h"
#include "core/path_claim.h"
#include "core/path_text.h"
#include "gui/node_import_guardrails.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace cyxwiz;
using download_test::Check;
using download_test::Contains;
using download_test::ReadFile;
using download_test::Sha256;
using download_test::Site;
using download_test::TestFolder;
using download_test::WriteFile;
using download_test::ZipBytes;
using hub::Problem;
using nlohmann::json;
using Answer = Site::Answer;

constexpr char kToken[] = "made-up-token-5f1c93";
constexpr char kSales[] = "example-owner/store-sales";
constexpr char kCommit[] = "0123456789abcdef0123456789abcdef01234567";

bool Exists(const fs::path& path) { return fs::exists(runtime::BackendPackIoPath(path)); }

// ---- The server here stands for both providers

HttpsRequest RequestTo(const Site& site, const HttpsRequest& request) {
    Check(request.url.starts_with("https://api.kaggle.com/v1/") || request.url.starts_with("https://huggingface.co/"),
          "only a provider is asked: " + request.url);
    const auto host = request.url.find("://") + 3;
    auto to = request;
    to.url = site.Url(request.url.substr(request.url.find('/', host)));
    return to;
}

HttpsAccess AccessTo(const HttpsAccess& access) {
    Check(access.token_hosts == hub::ProviderHosts(hub::Provider::Kaggle) ||
              access.token_hosts == hub::ProviderHosts(hub::Provider::HuggingFace),
          "the token is for the provider's own hosts");
    HttpsAccess to = access;
    to.token_hosts = {"127.0.0.1"};
    to.allow_loopback_http = true;
    to.connect_timeout_seconds = 5;
    to.read_timeout_seconds = 10;
    return to;
}

// The real sender, with the server here in the providers' place, and no time passing
hub::Sender Through(const Site& site, std::chrono::milliseconds& waited) {
    const auto network = hub::NetworkSender();
    hub::Sender sender;
    sender.text = [&site, network](const HttpsRequest& request, const HttpsAccess& access, const HttpsProgress& progress) {
        return network.text(RequestTo(site, request), AccessTo(access), progress);
    };
    sender.file = [&site, network](const HttpsRequest& request, const fs::path& target, const HttpsAccess& access,
                                   uint64_t max_bytes, const HttpsProgress& progress) {
        return network.file(RequestTo(site, request), target, AccessTo(access), max_bytes, progress);
    };
    sender.pause = [&waited](std::chrono::milliseconds time) { waited += time; };
    return sender;
}

void SendJson(httplib::Response& response, const std::string& text) { response.set_content(text, "application/json"); }

// A dataset as Kaggle's API answers for it
struct KaggleDataset {
    std::map<std::string, std::string> files;
    std::map<std::string, std::string> packed;  // sent in place of a file
    size_t page = 100;

    void operator()(const httplib::Request& request, httplib::Response& response) const {
        const auto body = json::parse(request.body, nullptr, false);
        if (request.path.ends_with("/GetDataset")) {
            SendJson(response, R"({"currentVersionNumber":3})");
        } else if (request.path.ends_with("/GetDatasetMetadata")) {
            SendJson(response, R"({"info":{"licenses":[{"name":"CC BY 4.0"}]}})");
        } else if (request.path.ends_with("/ListDatasetFiles")) {
            const size_t first = body.contains("pageToken") ? std::stoul(body["pageToken"].get<std::string>()) : 0;
            json listed = json::array();
            size_t at = 0;
            for (const auto& [name, bytes] : files) {
                if (at >= first && at < first + page) {
                    json file;
                    file["name"] = name;
                    file["totalBytes"] = bytes.size();
                    file["creationDate"] = "2026-12-29T09:15:00Z";
                    listed.push_back(std::move(file));
                }
                ++at;
            }
            json answer;
            answer["datasetFiles"] = std::move(listed);
            if (first + page < files.size()) answer["nextPageToken"] = std::to_string(first + page);
            SendJson(response, answer.dump());
        } else {
            const auto name = body.value("fileName", std::string());
            const auto& sent = packed.contains(name) ? packed : files;
            const auto file = sent.find(name);
            if (file == sent.end()) response.status = 404;
            else response.set_content(file->second, "application/octet-stream");
        }
    }
};

// One file of a Hugging Face dataset, of a version that can be gone on from
struct HubDataset {
    std::string name = "data/large.csv";
    std::string bytes;

    void operator()(const httplib::Request& request, httplib::Response& response) const {
        if (Contains(request.path, "/resolve/")) {
            Check(request.path == std::string("/datasets/") + kSales + "/resolve/" + kCommit + "/" + name,
                  "the file of the version that was listed: " + request.path);
            response.set_header("ETag", "\"v1\"");
            response.set_content(bytes, "application/octet-stream");
        } else if (Contains(request.path, "/tree/")) {
            json file;
            file["type"] = "file";
            file["path"] = name;
            file["size"] = bytes.size();
            SendJson(response, json::array({std::move(file)}).dump());
        } else {
            SendJson(response, std::string(R"({"sha":")") + kCommit + R"(","cardData":{"license":"mit"}})");
        }
    }
};

// ---- What the tests share

struct Lab {
    Site site;
    TestFolder folder{"hub_download"};  // the project's datasets folder
    std::unique_ptr<core::CredentialStore> tokens = core::MakeInMemoryCredentialStore();
    std::chrono::milliseconds waited{0};
    hub::Sender sender = Through(site, waited);

    hub::FileList List(const std::string& typed, hub::Provider provider = hub::Provider::Kaggle,
                       const hub::JobCallback& progress = {}) {
        const auto parsed = hub::ParseSource(typed, provider);
        Check(parsed.Ok(), "the source: " + parsed.error);
        auto list = hub::ListFiles(parsed.source, *tokens, sender, progress);
        CheckWords(list.failure);
        return list;
    }
    hub::DownloadOrder Order(const hub::FileList& list, const std::vector<std::string>& names) const {
        hub::DownloadOrder order;
        order.list = std::make_shared<const hub::FileList>(list);
        order.datasets_folder = folder.Path();
        for (const auto& name : names) {
            const auto& files = list.listing.files;
            const auto file = std::find_if(files.begin(), files.end(), [&name](const hub::File& one) { return one.path == name; });
            Check(file != files.end(), "it is in the list: " + name);
            order.chosen.push_back(static_cast<size_t>(file - files.begin()));
        }
        return order;
    }
    hub::DownloadResult Download(const hub::DownloadOrder& order, const hub::JobCallback& progress = {}) {
        auto result = hub::DownloadFiles(order, *tokens, sender, progress);
        CheckWords(result.failure);
        for (const auto& name : folder.Files())
            Check(!Contains(ReadFile(folder.Path() / PathFromText(name)), kToken), "no token in " + name);
        return result;
    }
    void SaveTokens() {
        Check(tokens->Save(core::kKaggleTokenName, kToken).empty() && tokens->Save(core::kHuggingFaceTokenName, kToken).empty(),
              "the tokens are saved");
    }
    void Start(Answer answer) {
        folder.Empty();
        waited = {};
        site.Answers(std::move(answer));
    }
    static void CheckWords(const hub::Failure& failure) {
        Check(failure.Failed() != failure.message.empty(), "words exactly when it failed: " + failure.message);
        Check(!Contains(failure.message, kToken) && !Contains(failure.message, "127.0.0.1:"), "no token, no address: " + failure.message);
    }
};

const std::string kVersionFolder = "kaggle/example-owner--store-sales/3/";

// ---- The list

void TestPages(Lab& lab) {
    KaggleDataset dataset;
    for (const char* name : {"a.csv", "b.csv", "c/d.csv", "e.csv", "f.csv"}) dataset.files[name] = name;
    dataset.page = 2;
    lab.Start(dataset);
    uint64_t most_listed = 0;
    const auto list = lab.List(kSales, hub::Provider::Kaggle, [&most_listed](const hub::JobProgress& now) {
        most_listed = (std::max)(most_listed, now.files_listed);
        return now.step == hub::Step::List;
    });
    Check(list.Ok() && list.listing.files.size() == 5 && list.listing.files[2].path == "c/d.csv", "three pages are one list");
    Check(list.source.version == "3" && list.Version() == "3" && list.details.license == "CC BY 4.0", "its version and licence");
    Check(most_listed == 4, "how many so far, before the last page: " + std::to_string(most_listed));
    const auto requests = lab.site.Requests();
    Check(requests.size() == 5, "two questions about the dataset and three pages");
    for (size_t i = 2; i < requests.size(); ++i)
        Check(json::parse(requests[i].body).at("datasetVersionNumber") == 3, "every page is of the version that was found");

    // Hugging Face names the next page in a header, and a branch as a commit
    lab.Start([](const httplib::Request& request, httplib::Response& response) {
        if (!Contains(request.path, "/tree/")) {
            HubDataset()(request, response);
            return;
        }
        Check(Contains(request.path, kCommit), "the list of that commit: " + request.path);
        const bool first = !request.has_param("cursor");
        if (first)
            response.set_header("Link", std::string("<https://huggingface.co/api/datasets/") + kSales +
                                            "/tree/x?recursive=true&cursor=second>; rel=\"next\"");
        else Check(request.get_param_value("cursor") == "second", "the page it named");
        SendJson(response, first ? R"([{"type":"directory","path":"data"},{"type":"file","path":"data/a.csv","size":3}])"
                                 : R"([{"type":"file","path":"data/b.csv","size":4}])");
    });
    const auto pages = lab.List(std::string(kSales) + "@main", hub::Provider::HuggingFace);
    Check(pages.Ok() && pages.listing.files.size() == 2 && pages.Version() == kCommit && pages.details.license == "mit",
          "two pages from Hugging Face: " + pages.failure.message);
}

void TestParquetCopy(Lab& lab) {
    lab.Start([](const httplib::Request& request, httplib::Response& response) {
        if (!Contains(request.path, "/tree/")) {
            const bool copy = Contains(request.path, "parquet");
            SendJson(response, copy ? std::string(R"({"sha":")") + std::string(40, 'b') + "\"}"
                                    : std::string(R"({"sha":")") + kCommit + R"(","cardData":{"license":"mit"}})");
        } else if (Contains(request.path, kCommit)) {
            SendJson(response, R"([{"type":"file","path":"store-sales.py","size":9}])");
        } else {
            SendJson(response, R"([{"type":"file","path":"default/train/0000.parquet","size":9}])");
        }
    });
    const auto list = lab.List(kSales, hub::Provider::HuggingFace);
    Check(list.Ok() && list.parquet_copy && list.listing.files.size() == 1 && list.listing.files[0].path.ends_with(".parquet"),
          "a dataset made by a script: its Parquet copy: " + list.failure.message);
    Check(list.details.license == "mit" && list.Version() == std::string(40, 'b'), "with the dataset's licence");
}

void TestRefusals(Lab& lab) {
    const auto refuse = [](int status) {
        return [status](const httplib::Request&, httplib::Response& response) {
            response.status = status;
            SendJson(response, R"({"message":"no"})");
        };
    };
    lab.Start(refuse(403));
    Check(lab.List(kSales).failure.problem == Problem::Token, "without a token: one may help");
    Check(lab.List("example-challenge").failure.problem == Problem::Token, "a competition needs one");
    Check(!lab.site.Requests().front().has_header("Authorization"), "none was sent");
    lab.SaveTokens();
    lab.Start(refuse(403));
    Check(lab.List(kSales).failure.problem == Problem::AccessNotGranted, "with a token: this account may not");
    const auto rules = lab.List("example-challenge").failure;
    Check(rules.problem == Problem::RulesNotAccepted && rules.link.ends_with("/example-challenge/rules"), "the competition's rules");
    Check(lab.site.Requests().front().get_header_value("Authorization") == std::string("Bearer ") + kToken, "the token was sent");
    lab.Start(refuse(404));
    Check(lab.List(kSales).failure.problem == Problem::NotFound, "a name that is none");
    lab.Start(refuse(401));
    Check(lab.List(kSales, hub::Provider::HuggingFace).failure.problem == Problem::Token, "a token that is not accepted");

    // An error in the shape of a normal answer
    lab.Start([](const httplib::Request&, httplib::Response& response) { SendJson(response, R"({"code":403,"message":"Permission denied"})"); });
    Check(lab.List(kSales).failure.problem == Problem::AccessNotGranted, "an error inside a normal answer");
    KaggleDataset dataset;
    dataset.files["a.csv"] = "1";
    lab.Start(dataset);
    const auto list = lab.List(kSales);
    lab.Start([](const httplib::Request&, httplib::Response& response) { SendJson(response, R"({"code":404,"message":"Not found"})"); });
    const auto result = lab.Download(lab.Order(list, {"a.csv"}));
    Check(result.failure.problem == Problem::NotFound && result.files.empty() && lab.folder.Files().empty(),
          "and it never becomes the file");
    lab.Start([](const httplib::Request&, httplib::Response& response) { SendJson(response, "<html>Sign in</html>"); });
    Check(lab.List(kSales).failure.problem == Problem::Other, "an answer that is none");
}

void TestCancelledList(Lab& lab) {
    KaggleDataset dataset;
    for (const char* name : {"a.csv", "b.csv", "c.csv"}) dataset.files[name] = name;
    dataset.page = 1;
    lab.Start(dataset);
    const auto list = lab.List(kSales, hub::Provider::Kaggle, [](const hub::JobProgress& now) { return now.files_listed < 1; });
    Check(list.cancelled && !list.Ok() && !list.failure.Failed(), "a cancelled list is no failure");
    Check(lab.site.Requests().size() <= 4, "and asks for no more pages");
}

// ---- The download

// As if it was written later: a disk need not tell two moments of one test apart
void MakeNewer(const fs::path& place, std::chrono::seconds by) {
    const auto path = runtime::BackendPackIoPath(place);
    fs::last_write_time(path, fs::last_write_time(path) + by);
}

void TestDownload(Lab& lab) {
    KaggleDataset dataset;
    dataset.files = {{"data/what?.csv", "x,y\n1,2\n"}, {"sales.csv", "day,sum\n1,20\n"}, {"stores.csv", "store\n7\n"}};
    lab.Start(dataset);
    const auto list = lab.List(kSales);
    const auto order = lab.Order(list, {"data/what?.csv", "sales.csv"});
    hub::JobProgress last;
    auto result = lab.Download(order, [&last](const hub::JobProgress& now) {
        last = now;
        return true;
    });
    Check(result.Ok() && result.files.size() == 2 && !result.stopped_at, "two files: " + result.failure.message);
    Check(lab.folder.Files() == std::vector<std::string>{kVersionFolder + "data/what_.csv", kVersionFolder + "sales.csv",
                                                         kVersionFolder + "source.json"},
          "they are in the version's folder, under names every system takes, with source.json");
    Check(result.files[1].place == (result.folder / "sales.csv") && ReadFile(result.files[1].place) == dataset.files["sales.csv"],
          "with what was sent");
    Check(last.file_count == 2 && last.file_number == 2 && last.bytes_total == 21 && last.bytes_done == 21, "the progress ends at the end");

    // What source.json says, and nothing else
    const auto text = ReadFile(result.folder / hub::kOriginFileName);
    const auto note = json::parse(text);
    Check(note.at("provider") == "kaggle" && note.at("id") == kSales && note.at("version") == "3" && note.at("license") == "CC BY 4.0",
          "the source: " + text);
    Check(note.size() == 5 && note.at("files").size() == 2, "provider, name, version, licence and the files");
    const auto& sales = note.at("files")[1];
    Check(sales.at("path") == "sales.csv" && sales.at("bytes") == 13 && sales.at("listed_bytes") == 13 &&
              sales.at("sha256") == Sha256(dataset.files["sales.csv"]) && sales.at("downloaded_at").get<int64_t>() > 0,
          "a file's size and SHA-256");
    Check(!Contains(text, "://") && !Contains(text, "127.0.0.1"), "no address");

    // Once more: nothing is asked for
    lab.site.Answers(dataset);
    result = lab.Download(order);
    Check(result.Ok() && result.files.size() == 2 && result.files[0].was_here && result.files[1].was_here,
          "the second time they are here");
    Check(lab.site.Requests().empty(), "and nothing is downloaded");

    // A file is read only when its time says that it may have changed
    size_t looks = 0;
    const auto count_looks = [&looks](const hub::JobProgress& now) {
        if (now.step == hub::Step::Check) ++looks;
        return true;
    };
    Check(lab.Download(order, count_looks).Ok() && looks == 0, "the same size and time: it is not read");
    MakeNewer(result.files[1].place, std::chrono::seconds(10));
    result = lab.Download(order, count_looks);
    Check(result.Ok() && result.files[1].was_here && looks > 0 && lab.site.Requests().empty(), "another time, the same content: it is here");
    looks = 0;
    Check(lab.Download(order, count_looks).Ok() && looks == 0, "and is not read a second time");

    // One more file: only that one
    result = lab.Download(lab.Order(list, {"sales.csv", "stores.csv"}));
    Check(result.Ok() && result.files[0].was_here && !result.files[1].was_here && lab.site.Requests().size() == 1, "only what is missing");
    Check(json::parse(ReadFile(result.folder / hub::kOriginFileName)).at("files").size() == 3, "source.json keeps the earlier ones");

    // A file that changed here, to the same size, and one that is gone
    WriteFile(result.folder / "sales.csv", "day,sum\n1,99\n");
    MakeNewer(result.folder / "sales.csv", std::chrono::seconds(20));
    Check(fs::remove(result.folder / "stores.csv"), "a file is deleted");
    result = lab.Download(lab.Order(list, {"sales.csv", "stores.csv"}));
    Check(result.Ok() && !result.files[0].was_here && !result.files[1].was_here, "a changed file is noticed by its hash");
    Check(ReadFile(result.folder / "sales.csv") == dataset.files["sales.csv"] && Exists(result.folder / "stores.csv"), "and is right again");

    // A damaged source.json means that nothing is known
    WriteFile(result.folder / hub::kOriginFileName, "{\"files\":");
    result = lab.Download(lab.Order(list, {"sales.csv"}));
    Check(result.Ok() && !result.files[0].was_here && hub::ReadOrigin(result.folder), "a damaged source.json is written anew");
}

void TestOneAtATime(Lab& lab) {
    KaggleDataset dataset;
    dataset.files["a.csv"] = "1";
    lab.Start(dataset);
    const auto order = lab.Order(lab.List(kSales), {"a.csv"});
    int others = 0;
    const auto result = lab.Download(order, [&](const hub::JobProgress&) {
        const auto second = hub::DownloadFiles(order, *lab.tokens, lab.sender, {});
        Check(second.failure.Failed() && second.files.empty() && Contains(second.failure.message, "being downloaded already"),
              "a second download into the folder waits for its turn: " + second.failure.message);
        ++others;
        return true;
    });
    Check(result.Ok() && others > 0, "the first one is not disturbed");
    Check(lab.Download(order).Ok(), "afterwards the folder is free");
}

void TestCancelAndGoOn(Lab& lab) {
    HubDataset dataset;
    for (int i = 0; i < 60000; ++i) dataset.bytes += std::to_string(i % 10007) + "\n";
    lab.Start(dataset);
    const auto list = lab.List(kSales, hub::Provider::HuggingFace);
    const auto order = lab.Order(list, {dataset.name});
    const auto cancel_after = [](const hub::JobProgress& now) { return now.bytes_done < 100000; };
    const auto left = [&lab] {
        const auto files = lab.folder.Files();
        return std::count_if(files.begin(), files.end(), [](const std::string& name) { return Contains(name, ".cyxpart"); });
    };

    auto result = lab.Download(order, cancel_after);
    Check(result.cancelled && !result.Ok() && !result.failure.Failed() && result.files.empty(), "a cancelled download is no failure");
    Check(result.stopped_at == order.chosen[0] && left() == 2, "it says where it stopped, and keeps the part");
    Check(!Exists(result.folder / "data" / "large.csv"), "there is no half file under the file's name");

    lab.site.Answers(dataset);
    result = lab.Download(order);
    const auto requests = lab.site.Requests();
    Check(result.Ok() && requests.size() == 1 && requests[0].has_header("Range"), "the next one asks for the rest");
    Check(ReadFile(result.files[0].place) == dataset.bytes && left() == 0, "and the file is whole");
    Check(hub::ReadOrigin(result.folder)->files.at(dataset.name).sha256 == Sha256(dataset.bytes), "its hash is of the whole file");

    // Given up
    lab.folder.Empty();
    Check(hub::PartsOf(list, lab.folder.Path()).empty(), "nothing of the list is here");
    Check(lab.Download(order, cancel_after).cancelled && left() == 2, "a part once more");
    Check(hub::PartsOf(list, lab.folder.Path()) == std::set<size_t>{order.chosen[0]}, "the list alone finds it, as after a new start");
    {
        // As a download holds it that has not come to this file yet
        const PathClaim claim(runtime::BackendPackIoPath(hub::VersionFolder(list, lab.folder.Path())));
        Check(claim.Taken(), "nobody else has the folder");
        hub::GiveUp(order);
        Check(left() == 2, "while something is downloaded into the folder, no part in it is deleted");
    }
    hub::GiveUp(order);
    Check(left() == 0 && hub::PartsOf(list, lab.folder.Path()).empty(), "a download given up leaves no part");
    hub::GiveUp(order);  // nothing is there: nothing happens

    // Not while it runs
    result = lab.Download(order, [&](const hub::JobProgress& now) {
        if (now.bytes_done > 0) hub::GiveUp(order);
        return true;
    });
    Check(result.Ok() && ReadFile(result.files[0].place) == dataset.bytes, "a download that runs is left alone");

    // Nor while it waits for the provider, before it goes on from the part
    lab.folder.Empty();
    Check(lab.Download(order, cancel_after).cancelled && left() == 2, "a part to go on from");
    int refusals = 1;
    lab.site.Answers([&dataset, &refusals](const httplib::Request& request, httplib::Response& response) {
        if (refusals-- <= 0) return dataset(request, response);
        response.status = 429;
        response.set_header("Retry-After", "2");
    });
    bool given_up = false;
    result = lab.Download(order, [&](const hub::JobProgress& now) {
        if (now.wait_seconds > 0) {
            hub::GiveUp(order);
            given_up = true;
        }
        return true;
    });
    Check(given_up && result.Ok() && ReadFile(result.files[0].place) == dataset.bytes, "a download that waits: " + result.failure.message);
    Check(lab.site.Requests().size() == 2 && lab.site.Requests().back().has_header("Range"), "still goes on from its part");
}

void TestLimit(Lab& lab) {
    KaggleDataset dataset;
    dataset.files = {{"a.csv", std::string(80, 'a')}, {"b.csv", std::string(80, 'b')}, {"c.csv", std::string(10, 'c')}};
    lab.Start(dataset);
    auto order = lab.Order(lab.List(kSales), {"a.csv", "b.csv", "c.csv"});
    order.ask_above_bytes = 100;
    auto result = lab.Download(order);
    Check(!result.Ok() && result.over_limit == "b.csv" && !result.failure.Failed() && !result.cancelled, "it stops where the limit is passed");
    Check(result.files.size() == 1 && lab.folder.Files() == std::vector<std::string>{kVersionFolder + "a.csv", kVersionFolder + "source.json"},
          "with what was finished before, and no part");
    order.ask_above_bytes = 0;  // the user said yes
    result = lab.Download(order);
    Check(result.Ok() && result.files.size() == 3 && result.files[0].was_here, "then it goes on");
    lab.folder.Empty();
    order.ask_above_bytes = 170;
    Check(lab.Download(order).Ok(), "exactly the limit is not over it");
}

void TestWaits(Lab& lab) {
    KaggleDataset dataset;
    dataset.files["a.csv"] = "1";
    int refusals = 1;
    std::string wait = "7";
    const Answer busy = [&](const httplib::Request& request, httplib::Response& response) {
        if (refusals-- <= 0) return dataset(request, response);
        response.status = 429;
        response.set_header("Retry-After", wait);
    };
    int asked = 0;
    const auto look = [&asked](const hub::JobProgress& now) {
        asked = (std::max)(asked, now.wait_asked);
        return true;
    };
    lab.Start(busy);
    const auto list = lab.List(kSales, hub::Provider::Kaggle, look);
    Check(list.Ok() && lab.waited == std::chrono::seconds(7) && asked == 7, "the wait is waited out once: " + list.failure.message);

    // In a download too, and only once in all
    refusals = 2;
    lab.Start(busy);
    auto result = lab.Download(lab.Order(list, {"a.csv"}));
    Check(result.failure.problem == Problem::TooManyRequests && Contains(result.failure.message, "7 seconds"),
          "the second refusal is final: " + result.failure.message);
    Check(lab.waited == std::chrono::seconds(7) && lab.site.Requests().size() == 2 && lab.folder.Files().empty(), "one wait, two requests");

    refusals = 1;
    lab.Start(busy);
    result = lab.Download(lab.Order(list, {"a.csv"}), [](const hub::JobProgress& now) { return now.wait_seconds == 0 || now.wait_seconds > 5; });
    Check(result.cancelled && lab.waited == std::chrono::seconds(2), "a wait can be cancelled");

    refusals = 1;
    wait = std::to_string(hub::kLongestWaitSeconds + 1);
    lab.Start(busy);
    Check(lab.List(kSales).failure.problem == Problem::TooManyRequests && lab.waited.count() == 0, "a long one is not waited out");
}

void TestShortAnswer(Lab& lab) {
    KaggleDataset dataset;
    dataset.files["a.csv"] = std::string(5000, 'a');
    const Answer ends_early = [&dataset](const httplib::Request& request, httplib::Response& response) {
        if (!request.path.ends_with("/DownloadDataset")) return dataset(request, response);
        // It stops early and does not say how much there is
        response.set_chunked_content_provider("application/octet-stream", [](size_t, httplib::DataSink& sink) {
            const std::string some(1000, 'a');
            sink.write(some.data(), some.size());
            sink.done();
            return true;
        });
    };
    lab.Start(ends_early);
    const auto result = lab.Download(lab.Order(lab.List(kSales), {"a.csv"}));
    Check(result.failure.Failed() && Contains(result.failure.message, "did not send the whole file") && lab.folder.Files().empty(),
          "an answer that ends early is no file: " + result.failure.message);

    // Nor does it take the place of a good one
    const std::string good(3000, 'g');
    dataset.files["a.csv"] = good;
    lab.Start(dataset);
    Check(lab.Download(lab.Order(lab.List(kSales), {"a.csv"})).Ok(), "a good file");
    dataset.files["a.csv"] = std::string(5000, 'a');
    lab.site.Answers(ends_early);
    const auto newer = lab.Download(lab.Order(lab.List(kSales), {"a.csv"}));
    Check(newer.failure.Failed() && ReadFile(newer.folder / "a.csv") == good, "an older file stays until the new one is whole");
    Check(hub::ReadOrigin(newer.folder)->files.at("a.csv").sha256 == Sha256(good), "and so does what is noted of it");
}

// An exception in the middle: what was finished before it is not lost
void TestFault(Lab& lab) {
    KaggleDataset dataset;
    dataset.files = {{"a.csv", "1"}, {"b.csv", "2"}};
    lab.Start(dataset);
    const auto order = lab.Order(lab.List(kSales), {"a.csv", "b.csv"});
    auto faulty = lab.sender;
    faulty.file = [&lab](const HttpsRequest& request, const fs::path& target, const HttpsAccess& access, uint64_t max_bytes,
                         const HttpsProgress& progress) {
        if (target.filename() == "b.csv") throw std::runtime_error("made up");
        return lab.sender.file(request, target, access, max_bytes, progress);
    };
    auto result = hub::DownloadFiles(order, *lab.tokens, faulty, {});
    Check(!result.cancelled && Contains(result.failure.message, "unexpected fault"), "a fault is told: " + result.failure.message);
    Check(result.files.size() == 1 && result.files[0].path == "a.csv" && result.stopped_at == order.chosen[1],
          "with what was finished, and where it stopped");
    const auto note = hub::ReadOrigin(result.folder);
    Check(note && note->files.size() == 1 && note->files.contains("a.csv"), "source.json names what was finished");
    lab.site.Answers(dataset);
    result = lab.Download(order);
    Check(result.Ok() && result.files[0].was_here && lab.site.Requests().size() == 1, "the next one asks only for the rest");
}

// A name of the list can lead to the Engine's own note: Windows gives a file a
// short name beside its own. A link stands for that where a disk gives none.
void TestAnotherNameOfTheNote(Lab& lab) {
    const std::string name = "SOURCE~1.JSO";
    KaggleDataset dataset;
    dataset.files = {{name, "theirs"}, {"sales.csv", "day,sum\n"}};
    lab.Start(dataset);
    const auto list = lab.List(kSales);
    const auto folder = lab.Download(lab.Order(list, {"sales.csv"})).folder;
    const auto note = ReadFile(folder / hub::kOriginFileName);
    std::error_code error;
    if (!Exists(folder / name))
        fs::create_hard_link(runtime::BackendPackIoPath(folder / hub::kOriginFileName), runtime::BackendPackIoPath(folder / name), error);
    if (error) {
        std::cout << "skipped: this disk gives a file no second name\n";
        return;
    }
    lab.site.Answers(dataset);
    const auto result = lab.Download(lab.Order(list, {name}));
    Check(result.files.empty() && Contains(result.failure.message, "another name of source.json"),
          "the note's place is not given away: " + result.failure.message);
    Check(lab.site.Requests().empty() && !note.empty() && ReadFile(folder / hub::kOriginFileName) == note, "and the note stays as it is");
}

// What cannot end well is refused before anything is asked for
void TestNoRoom(Lab& lab) {
    KaggleDataset dataset;
    dataset.files = {{"huge.csv", "1"}, {"small.csv", "2"}};
    lab.Start(dataset);
    auto list = lab.List(kSales);
    Check(lab.Download(lab.Order(list, {"huge.csv"})).Ok(), "a file that is here");

    constexpr uint64_t kHuge = uint64_t{1} << 60;  // more than any disk has
    list.listing.files.at(0).bytes = kHuge;
    const auto order = lab.Order(list, {"huge.csv", "small.csv"});
    lab.site.Answers(dataset);
    auto result = lab.Download(order);
    Check(result.failure.Failed() && Contains(result.failure.message, "The download needs") && result.files.empty() && !result.stopped_at,
          "no room for it: " + result.failure.message);
    Check(lab.site.Requests().empty(), "nothing is asked for");

    // The same file, noted under that size: all of it is here
    const auto folder = hub::VersionFolder(list, lab.folder.Path());
    auto note = hub::ReadOrigin(folder).value();
    note.files.at("huge.csv").listed_bytes = kHuge;
    Check(hub::WriteOrigin(folder, note), "the note is written");
    result = lab.Download(order);
    Check(result.Ok() && result.files.size() == 2 && result.files[0].was_here && lab.site.Requests().size() == 1,
          "a file that is here needs no room: " + result.failure.message);
}

void TestLongPaths(Lab& lab) {
    KaggleDataset dataset;
    dataset.files["a.csv"] = "1";
    lab.Start(dataset);
    auto order = lab.Order(lab.List(kSales), {"a.csv"});
    for (const char letter : {'d', 'e', 'f'}) order.datasets_folder /= std::string(200, letter);
    lab.site.Answers(dataset);
    const auto result = lab.Download(order);
    Check(result.failure.Failed() && Contains(result.failure.message, "too long for a Data Input to open"),
          "a file that no Data Input could open is refused: " + result.failure.message);
    Check(lab.site.Requests().empty() && lab.folder.Files().empty(), "before it is downloaded");
    Check(hub::CanBeRead(lab.folder.Path() / "a.csv") && !hub::CanBeRead(order.datasets_folder / "a.csv"), "by the length of its path");
}

// A list and its files come over one connection
void TestOneConnection(Lab& lab) {
    KaggleDataset dataset;
    std::vector<std::string> names;
    for (int i = 0; i < 9; ++i) {
        names.push_back("part-" + std::to_string(i) + ".csv");
        dataset.files[names.back()] = names.back();
    }
    dataset.page = 3;
    lab.Start(dataset);
    std::chrono::milliseconds waited{0};
    const auto sender = Through(lab.site, waited);  // one of its own: a server closes a connection after many requests
    const auto list = hub::ListFiles(hub::ParseSource(kSales, hub::Provider::Kaggle).source, *lab.tokens, sender, {});
    const auto result = hub::DownloadFiles(lab.Order(list, names), *lab.tokens, sender, {});
    Check(result.Ok() && result.files.size() == names.size(), "nine files: " + result.failure.message);
    Check(lab.site.Requests().size() == 2 + 3 + names.size() && lab.site.Connections() == 1,
          "over one connection, not " + std::to_string(lab.site.Connections()));
    for (const auto& request : lab.site.Requests())
        Check(request.get_header_value_count("Authorization") == 1, "each request has the token once");
}

// ---- ZIP files

void TestZips(Lab& lab) {
    KaggleDataset dataset;
    dataset.files["photos.zip"] = ZipBytes(lab.folder, {{"a/1.png", "one"}, {"b/2.png", "two"}});
    lab.Start(dataset);
    auto list = lab.List(kSales);
    auto result = lab.Download(lab.Order(list, {"photos.zip"}));
    const std::vector<std::string> members = {"a/1.png", "b/2.png"};
    Check(result.Ok() && result.files[0].folder == (result.folder / "photos") && result.files[0].members == members,
          "a ZIP is unpacked into a folder beside it: " + result.failure.message);
    Check(ReadFile(result.folder / "photos" / "b" / "2.png") == "two" && Exists(result.folder / "photos.zip"), "its files are there");
    lab.site.Answers(dataset);
    result = lab.Download(lab.Order(list, {"photos.zip"}));
    Check(result.Ok() && result.files[0].was_here && result.files[0].members == members && lab.site.Requests().empty(),
          "the second time both are here");
    // Its folder is gone: unpacked again, not downloaded again
    fs::remove_all(runtime::BackendPackIoPath(result.folder / "photos"));
    result = lab.Download(lab.Order(list, {"photos.zip"}));
    Check(result.Ok() && Exists(result.folder / "photos" / "a" / "1.png") && lab.site.Requests().empty(), "a folder that is gone is made again");

    // One of its files is gone, and there is one of the user's own
    size_t looks = 0;
    size_t unpackings = 0;
    const auto count_unpackings = [&](const hub::JobProgress& now) {
        if (now.step == hub::Step::Check) ++looks;
        if (now.step == hub::Step::Unpack) ++unpackings;
        return true;
    };
    Check(fs::remove(runtime::BackendPackIoPath(result.folder / "photos" / "a" / "1.png")), "a file of the ZIP is deleted");
    WriteFile(result.folder / "photos" / "own.txt", "mine");
    WriteFile(result.folder / "photos" / "b" / "2.png", "edited");
    result = lab.Download(lab.Order(list, {"photos.zip"}), count_unpackings);
    Check(result.Ok() && !result.files[0].was_here && unpackings > 0 && lab.site.Requests().empty(), "the folder is looked at");
    Check(ReadFile(result.folder / "photos" / "a" / "1.png") == "one", "the deleted file is back");
    Check(ReadFile(result.folder / "photos" / "own.txt") == "mine" && ReadFile(result.folder / "photos" / "b" / "2.png") == "edited",
          "and everything else is as it was");
    Check(lab.folder.Files().size() == 5, "nothing is left of the way there");
    unpackings = 0;
    result = lab.Download(lab.Order(list, {"photos.zip"}), count_unpackings);
    Check(result.Ok() && result.files[0].was_here && unpackings == 0, "a whole folder is not unpacked again");

    // The system or the user puts a file there: nothing is missing, so nothing is unpacked
    WriteFile(result.folder / "photos" / ".DS_Store", "views");
    looks = 0;
    result = lab.Download(lab.Order(list, {"photos.zip"}), count_unpackings);
    Check(result.Ok() && result.files[0].was_here && looks > 0 && unpackings == 0 && lab.site.Requests().empty(),
          "a file from elsewhere: the ZIP is looked at, not unpacked");
    Check(lab.folder.Files().size() == 6 && ReadFile(result.folder / "photos" / ".DS_Store") == "views", "everything is as it was");
    looks = 0;
    result = lab.Download(lab.Order(list, {"photos.zip"}), count_unpackings);
    Check(result.Ok() && result.files[0].was_here && looks == 0, "and the next time it is not even looked at");
    Check(fs::remove(runtime::BackendPackIoPath(result.folder / "photos" / "a" / "1.png")), "a file of the ZIP is deleted beside it");
    result = lab.Download(lab.Order(list, {"photos.zip"}), count_unpackings);
    Check(result.Ok() && !result.files[0].was_here && ReadFile(result.folder / "photos" / "a" / "1.png") == "one" &&
              lab.folder.Files().size() == 6,
          "that one still comes back");

    // Cancelled, or not possible, while files come back: nothing is left beside the ZIP's folder
    const auto folders = [&result] {
        size_t count = 0;
        for (const auto& entry : fs::directory_iterator(runtime::BackendPackIoPath(result.folder)))
            if (entry.is_directory()) ++count;
        return count;
    };
    fs::remove_all(runtime::BackendPackIoPath(result.folder / "photos" / "a"));
    result = lab.Download(lab.Order(list, {"photos.zip"}), [](const hub::JobProgress& now) { return now.step != hub::Step::Unpack; });
    Check(result.cancelled && folders() == 1 && lab.folder.Files().size() == 5, "a cancelled return leaves nothing");
    WriteFile(result.folder / "photos" / "a", "a file now");
    result = lab.Download(lab.Order(list, {"photos.zip"}));
    const auto lost = PathText((result.folder / "photos" / "a" / "1.png").make_preferred());
    Check(result.failure.Failed() && Contains(result.failure.message, lost), "the file that has no place is named: " + result.failure.message);
    Check(folders() == 1 && ReadFile(result.folder / "photos" / "a") == "a file now", "and the user's own file stays, with nothing beside it");

    // Cancelled while it unpacks
    fs::remove_all(runtime::BackendPackIoPath(result.folder / "photos"));
    result = lab.Download(lab.Order(list, {"photos.zip"}), [](const hub::JobProgress& now) { return now.step != hub::Step::Unpack; });
    Check(result.cancelled && lab.folder.Files() == std::vector<std::string>{kVersionFolder + "photos.zip", kVersionFolder + "source.json"},
          "a cancelled unpacking leaves no folder");

    // The list has a file in a folder of that name
    dataset.files["photos/list.csv"] = "1";
    lab.Start(dataset);
    result = lab.Download(lab.Order(lab.List(kSales), {"photos.zip"}));
    Check(result.Ok() && result.files[0].folder == (result.folder / "photos_2"), "a folder of its own");

    // The same when it is listed alone: the note knows of the other file
    Check(lab.Download(lab.Order(lab.List(kSales), {"photos/list.csv"})).Ok(), "the file in the folder of that name");
    auto note = hub::ReadOrigin(result.folder).value();
    note.files.at("photos.zip").unpacked.clear();
    Check(hub::WriteOrigin(result.folder, note), "the note is written");
    for (const char* name : {"photos", "photos_2"}) fs::remove_all(runtime::BackendPackIoPath(result.folder / name));
    const auto source = hub::SavedSource(note.provider, note.id, note.version).value();
    result = lab.Download(lab.Order(hub::NotedFile(source, note, "photos.zip").value(), {"photos.zip"}));
    Check(result.Ok() && result.files[0].folder == (result.folder / "photos_2"), "a folder that no noted file needs");

    // One file that arrives packed in a ZIP is that file; a format that is a
    // ZIP itself stays one
    const auto book = ZipBytes(lab.folder, {{"[Content_Types].xml", "1"}, {"xl/workbook.xml", "2"}});
    dataset.files = {{"book.xlsx", book}, {"data/sales.csv", "day,sum\n"}};
    dataset.packed["data/sales.csv"] = ZipBytes(lab.folder, {{"sales.csv", "day,sum\n"}});
    lab.Start(dataset);
    list = lab.List(kSales);
    result = lab.Download(lab.Order(list, {"book.xlsx", "data/sales.csv"}));
    Check(result.Ok() && ReadFile(result.files[0].place) == book && result.files[0].folder.empty(), "a workbook stays as it is");
    Check(ReadFile(result.files[1].place) == "day,sum\n", "a file that came packed");
    Check(lab.folder.Files().size() == 3 && hub::ReadOrigin(result.folder)->files.at("data/sales.csv").sha256 == Sha256("day,sum\n"),
          "is noted as the file it is");

    // Cancelled while it is taken out: the finished download is not lost
    lab.Start(dataset);
    const auto order = lab.Order(list, {"data/sales.csv"});
    result = lab.Download(order, [](const hub::JobProgress& now) { return now.step != hub::Step::Unpack; });
    Check(result.cancelled && lab.site.Requests().size() == 1, "cancelled while it is taken out of its ZIP");
    Check(lab.folder.Files() == std::vector<std::string>{kVersionFolder + "data/sales.csv", kVersionFolder + "source.json"} &&
              hub::ReadOrigin(result.folder)->files.at("data/sales.csv").packed,
          "what came stays, and the note says that it is packed");
    lab.site.Answers(dataset);
    result = lab.Download(order);
    Check(result.Ok() && lab.site.Requests().empty() && ReadFile(result.files[0].place) == "day,sum\n", "the next time it is taken out");
    Check(!hub::ReadOrigin(result.folder)->files.at("data/sales.csv").packed && lab.folder.Files().size() == 2, "and that is all");

    // What an Engine left that was stopped there
    lab.folder.Empty();
    fs::create_directories(runtime::BackendPackIoPath(result.folder / "data" / "sales.csv.cyxone"));
    WriteFile(result.folder / "data" / "sales.csv.cyxone" / "sales.csv", "day");
    WriteFile(result.folder / "data" / "sales.csv.cyxzip", "PK");
    result = lab.Download(order);
    Check(result.Ok() && lab.folder.Files().size() == 2, "is cleared away");
}

// A ZIP that can never be unpacked is a finished file all the same: it stays, it
// is not fetched a second time, and the files after it still come
void TestZipsThatStay(Lab& lab) {
    const auto bad = ZipBytes(lab.folder, {{"good.csv", "1"}, {"../../up.csv", "2"}});
    KaggleDataset dataset;
    dataset.files = {{"bad.zip", bad}, {"sales.csv", "day,sum\n"}};
    lab.Start(dataset);
    const auto order = lab.Order(lab.List(kSales), {"bad.zip", "sales.csv"});
    size_t unpackings = 0;
    const auto count_unpackings = [&unpackings](const hub::JobProgress& now) {
        if (now.step == hub::Step::Unpack) ++unpackings;
        return true;
    };
    // Files and folders right in the version's folder
    const auto count_in = [](const fs::path& folder) {
        size_t count = 0;
        for (fs::directory_iterator entry(runtime::BackendPackIoPath(folder)), end; entry != end; ++entry) ++count;
        return count;
    };
    auto result = lab.Download(order, count_unpackings);
    Check(result.Ok() && result.files.size() == 2 && !result.stopped_at && unpackings > 0,
          "a ZIP that cannot be unpacked does not stop the others: " + result.failure.message);
    const std::string why = result.files[0].not_unpacked;
    Check(Contains(why, "not safe on this computer") && result.files[1].not_unpacked.empty(), "it says why: " + why);
    Check(result.files[0].folder.empty() && result.files[0].members.empty() && ReadFile(result.files[0].place) == bad,
          "it is here as it came, without a folder");
    Check(count_in(result.folder) == 3 && ReadFile(result.folder / "sales.csv") == "day,sum\n",
          "with the good file and the note, and nothing beside them");
    Check(json::parse(ReadFile(result.folder / hub::kOriginFileName)).at("files").at(0).at("not_unpacked") == why,
          "source.json says it too");

    // Once more: nothing is fetched and nothing is tried
    lab.site.Answers(dataset);
    unpackings = 0;
    result = lab.Download(order, count_unpackings);
    Check(result.Ok() && result.files.size() == 2 && result.files[0].was_here && result.files[1].was_here &&
              lab.site.Requests().empty() && unpackings == 0,
          "the second time both are here: " + result.failure.message);
    Check(result.files[0].not_unpacked == why && result.files[0].folder.empty() && count_in(result.folder) == 3, "with the same words");

    // The user deletes it: it is fetched, and tried once more
    Check(fs::remove(runtime::BackendPackIoPath(result.folder / "bad.zip")), "the ZIP is deleted");
    result = lab.Download(order, count_unpackings);
    Check(result.Ok() && lab.site.Requests().size() == 1 && unpackings > 0 && !result.files[0].was_here &&
              result.files[0].not_unpacked == why,
          "a ZIP that was deleted is tried again: " + result.failure.message);

    // Anybody can have written the note: it is shown as one short line
    auto note = hub::ReadOrigin(result.folder).value();
    const std::string longest(hub::kMostNotUnpackedBytes, 'w');
    const std::map<std::string, std::string> remarks = {
        {"Locked.\nAll of it is free\x1b", "Locked.?All of it is free?"}, {longest, longest}, {longest + "w", longest + "..."}};
    for (const auto& [written, shown] : remarks) {
        note.files.at("bad.zip").not_unpacked = written;
        Check(hub::WriteOrigin(result.folder, note), "the note is written");
        result = lab.Download(order);
        Check(result.Ok() && result.files.at(0).not_unpacked == shown, "one short line: " + result.files.at(0).not_unpacked);
    }

    // Another ZIP under that name is not the one that was refused
    dataset.files["bad.zip"] = ZipBytes(lab.folder, {{"good.csv", "1"}});
    lab.site.Answers(dataset);
    result = lab.Download(lab.Order(lab.List(kSales), {"bad.zip"}));
    Check(result.Ok() && result.files[0].not_unpacked.empty() && result.files[0].members == std::vector<std::string>{"good.csv"} &&
              hub::ReadOrigin(result.folder)->files.at("bad.zip").not_unpacked.empty(),
          "a new ZIP is unpacked: " + result.failure.message);

    // A note says that it has a folder, which lacks its files: none comes back, and nothing goes
    dataset.files["bad.zip"] = bad;
    lab.Start(dataset);
    result = lab.Download(order);
    note = hub::ReadOrigin(result.folder).value();
    note.files.at("bad.zip").not_unpacked.clear();
    note.files.at("bad.zip").unpacked = "bad";
    Check(hub::WriteOrigin(result.folder, note), "the note is written");
    fs::create_directories(runtime::BackendPackIoPath(result.folder / "bad"));
    WriteFile(result.folder / "bad" / "own.csv", "mine");
    lab.site.Answers(dataset);
    result = lab.Download(order, count_unpackings);
    Check(result.Ok() && result.files.size() == 2 && lab.site.Requests().empty() && result.files[0].not_unpacked == why,
          "what is missing does not come back, and the others are not stopped: " + result.failure.message);
    Check(result.files[0].folder == (result.folder / "bad") && result.files[0].members == std::vector<std::string>{"own.csv"} &&
              ReadFile(result.folder / "bad" / "own.csv") == "mine" && ReadFile(result.folder / "bad.zip") == bad &&
              count_in(result.folder) == 4 && count_in(result.folder / "bad") == 1,
          "the folder and the ZIP stay as they were");
    Check(hub::ReadOrigin(result.folder)->files.at("bad.zip").not_unpacked.empty(), "the note does not say so: the next one tries again");

    // A damaged one stays as well
    dataset.files = {{"damaged.zip", "<html>Sign in first</html>"}, {"sales.csv", "1"}};
    lab.Start(dataset);
    result = lab.Download(lab.Order(lab.List(kSales), {"damaged.zip", "sales.csv"}));
    Check(result.Ok() && result.files.size() == 2 && !result.files[0].not_unpacked.empty() && count_in(result.folder) == 3,
          "a file that is no ZIP is kept: " + result.failure.message);
}

// The Engine or the computer stops while a ZIP is unpacked: what is on the disk
// at that moment is enough to go on from without a second download
void TestStoppedWhileUnpacking(Lab& lab) {
    KaggleDataset dataset;
    dataset.files["photos.zip"] = ZipBytes(lab.folder, {{"1.png", "one"}, {"2.png", "two"}});
    lab.Start(dataset);
    const auto order = lab.Order(lab.List(kSales), {"photos.zip"});
    const auto note_file = hub::VersionFolder(*order.list, lab.folder.Path()) / hub::kOriginFileName;
    // The note is not written every moment, so the download has to take longer
    // than kNoteEvery in hub_download.cpp
    auto slow = lab.sender;
    slow.file = [&lab](const HttpsRequest& request, const fs::path& target, const HttpsAccess& access, uint64_t max_bytes,
                       const HttpsProgress& progress) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2100));
        return lab.sender.file(request, target, access, max_bytes, progress);
    };
    std::string note;
    const auto stopped = hub::DownloadFiles(order, *lab.tokens, slow, [&](const hub::JobProgress& now) {
        if (now.step != hub::Step::Unpack) return true;
        note = ReadFile(note_file);
        return false;
    });
    Check(stopped.cancelled && Contains(note, "photos.zip"), "the ZIP is noted before it is unpacked: " + note);

    // A cancel clears up and writes the note once more; an Engine that is gone does not
    WriteFile(note_file, note);
    const auto half = stopped.folder / "photos.cyxunpack";
    fs::create_directories(runtime::BackendPackIoPath(half));
    WriteFile(half / "1.png", "o");
    lab.site.Answers(dataset);
    const auto result = lab.Download(order);
    Check(result.Ok() && lab.site.Requests().empty(), "the next time it is not downloaded: " + result.failure.message);
    Check(result.files[0].folder == (result.folder / "photos") && ReadFile(result.folder / "photos" / "1.png") == "one" &&
              lab.folder.Files().size() == 4,
          "only unpacked, with nothing left of the first try");
}

// One file once more, from what source.json says of it
void TestNotedFile(Lab& lab) {
    KaggleDataset dataset;
    dataset.files = {{"data/what?.csv", "x"}, {"sales.csv", "day,sum\n"}};
    lab.Start(dataset);
    const auto first = lab.Download(lab.Order(lab.List(kSales), {"data/what?.csv", "sales.csv"}));
    const auto note = hub::ReadOrigin(first.folder).value();
    const auto source = hub::SavedSource(note.provider, note.id, note.version).value();
    const auto one = hub::NotedFile(source, note, "data/what?.csv");
    Check(one && one->Ok() && one->listing.files.size() == 1 && one->Version() == "3" && one->details.license == "CC BY 4.0",
          "a list of the one file");
    Check(fs::remove(runtime::BackendPackIoPath(first.folder / "data" / "what_.csv")), "it is deleted here");
    lab.site.Answers(dataset);
    auto result = lab.Download(lab.Order(*one, {"data/what?.csv"}));
    Check(result.Ok() && result.folder == first.folder && lab.site.Requests().size() == 1 && Exists(first.folder / "data" / "what_.csv"),
          "it comes back with one request: " + result.failure.message);

    dataset.files.erase("sales.csv");
    lab.site.Answers(dataset);
    Check(fs::remove(runtime::BackendPackIoPath(first.folder / "sales.csv")), "another is deleted here");
    result = lab.Download(lab.Order(*hub::NotedFile(source, note, "sales.csv"), {"sales.csv"}));
    Check(result.failure.problem == Problem::NotFound, "and the provider no longer has it: " + result.failure.message);

    // Whenever the list may have changed, or is of something else, it is asked for
    Check(!hub::NotedFile(source, note, "other.csv"), "a file the note does not name");
    auto other = source;
    other.version = "4";
    Check(!hub::NotedFile(other, note, "sales.csv"), "another version");
    other.version.clear();
    Check(!hub::NotedFile(other, note, "sales.csv"), "the newest version");
    other = source;
    other.id = "example-owner/other-sales";
    Check(!hub::NotedFile(other, note, "sales.csv"), "another dataset");
    auto branch = note;
    branch.provider = "huggingface";
    branch.version = "main";
    Check(!hub::NotedFile({hub::Kind::HuggingFaceDataset, kSales, "main"}, branch, "sales.csv"), "a branch");
    branch.version = kCommit;
    Check(hub::NotedFile({hub::Kind::HuggingFaceDataset, kSales, kCommit}, branch, "sales.csv").has_value(), "a commit stays as it is");
}

// ---- Where a file came from

// A source.json as the Engine writes it, that somebody put into a dataset
std::string ForgedNote(const std::string& provider, const std::string& id, const std::string& version, const std::string& file) {
    json entry;
    entry["path"] = file;
    entry["bytes"] = 1;
    entry["sha256"] = "";
    entry["downloaded_at"] = 1;
    json note;
    note["provider"] = provider;
    note["id"] = id;
    note["version"] = version;
    note["license"] = "Free for all";
    note["files"] = json::array({std::move(entry)});
    return note.dump();
}

// Notes that come with a dataset: a folder further down, in a ZIP, and in a
// folder named as the Engine names its own
void TestForgedNotes(Lab& lab) {
    const std::string other = "someone/else";
    const std::string own_like = "kaggle/someone--else/1/";
    KaggleDataset dataset;
    dataset.files = {{"images/1.png", "1"},
                     {"images/source.json", ForgedNote("", "", "", "1.png")},
                     {"photos.zip", ZipBytes(lab.folder, {{"3.png", "3"}, {"source.json", ForgedNote("kaggle", other, "1", "3.png")}})},
                     {own_like + "x.csv", "1"},
                     {own_like + "source.json", ForgedNote("kaggle", other, "1", "x.csv")}};
    lab.Start(dataset);
    std::vector<std::string> all;
    for (const auto& file : dataset.files) all.push_back(file.first);
    const auto result = lab.Download(lab.Order(lab.List(kSales), all));
    Check(result.Ok() && Exists(result.folder / "images" / "source.json") && Exists(result.folder / "photos" / "source.json"),
          "a source.json further down is a file like any other: " + result.failure.message);
    for (const std::string place : {"images/1.png", "images", "images/source.json", "photos/3.png", "photos",
                                    "kaggle/someone--else/1/x.csv", "kaggle/someone--else/1"}) {
        const auto found = hub::OriginOf(result.folder / PathFromText(place));
        Check(found && found->provider == "kaggle" && found->id == kSales && found->version == "3" && found->license == "CC BY 4.0" &&
                  fs::equivalent(found->folder, result.folder) && found->local == place,
              "what the Engine noted itself counts for " + place);
    }

    // Also when the note above them does not name the file
    auto note = hub::ReadOrigin(result.folder).value();
    Check(note.files.erase(own_like + "x.csv") == 1 && hub::WriteOrigin(result.folder, note), "the note is written");
    const auto unlisted = hub::OriginOf(result.folder / PathFromText(own_like + "x.csv"));
    Check(unlisted && !unlisted->listed && unlisted->id == kSales && unlisted->license == "CC BY 4.0" &&
              unlisted->file == own_like + "x.csv" && unlisted->local == unlisted->file,
          "a file the Engine's note does not name is still of that dataset, not of the forged one");

    // Notes in folders inside each other: only the highest one is opened, however long the others are
    auto deep = result.folder;
    for (int i = 0; i < 3; ++i) {
        deep = deep / "kaggle" / "someone--else" / "1";
        fs::create_directories(runtime::BackendPackIoPath(deep));
        WriteFile(deep / "x.csv", "1");
        WriteFile(deep / hub::kOriginFileName, ForgedNote("kaggle", other, "1", "x.csv"));
    }
    Check(hub::NoteFolderOf(deep / "x.csv") == result.folder, "the folder of the one note that counts");
    WriteFile(result.folder / hub::kOriginFileName, "{\"files\":");
    Check(hub::NoteFolderOf(deep / "x.csv") == result.folder && !hub::OriginOf(deep / "x.csv"),
          "also when it is damaged: then nothing is known, whatever a lower one says");

    // Folders of the user's own can have the provider's name: without a note they do not count
    const auto project = lab.folder.Path() / "kaggle" / "example-challenge" / "project";
    const auto kept = project / "datasets" / "kaggle" / "someone--else" / "1";
    fs::create_directories(runtime::BackendPackIoPath(kept));
    WriteFile(kept / "x.csv", "1");
    WriteFile(kept / hub::kOriginFileName, ForgedNote("kaggle", other, "1", "x.csv"));
    const auto in_project = hub::OriginOf(kept / "x.csv");
    Check(hub::NoteFolderOf(kept / "x.csv") == kept && in_project && in_project->listed && in_project->id == other,
          "a project in a folder named like a provider's keeps what its downloads came from");

    // Also without the Engine's note above them
    Check(fs::remove(runtime::BackendPackIoPath(result.folder / hub::kOriginFileName)), "the Engine's own note is gone");
    Check(!hub::OriginOf(result.folder / "images" / "1.png") && !hub::OriginOf(result.folder / "photos" / "3.png"),
          "a note out of its place is not believed");
    const auto moved = lab.folder.Path() / "elsewhere";
    fs::create_directories(runtime::BackendPackIoPath(moved));
    WriteFile(moved / "x.csv", "1");
    WriteFile(moved / hub::kOriginFileName, ForgedNote("kaggle", other, "1", "x.csv"));
    Check(hub::ReadOrigin(moved) && !hub::OriginOf(moved / "x.csv"), "nor is a good one in another folder");
}

// The note of a copied project can say of any file that it still is the ZIP it
// was sent in. Only a ZIP of just that file is taken for one.
void TestForgedPacked(Lab& lab) {
    KaggleDataset dataset;
    dataset.files = {{"folder.csv", ZipBytes(lab.folder, {{"data/", "", AE_IFDIR}})},
                     {"plain.csv", "day,sum\n"},
                     {"two.csv", ZipBytes(lab.folder, {{"two.csv", "1"}, {"more.csv", "2"}})}};
    lab.Start(dataset);
    const auto list = lab.List(kSales);
    for (const auto& [name, bytes] : dataset.files) {
        const auto order = lab.Order(list, {name});
        const auto first = lab.Download(order);
        Check(first.Ok(), "it is downloaded: " + name + ": " + first.failure.message);
        auto note = hub::ReadOrigin(first.folder).value();
        Check(!note.files.at(name).packed, "it is the file itself: " + name);
        note.files.at(name).packed = true;
        Check(hub::WriteOrigin(first.folder, note), "the note is written");
        lab.site.Answers(dataset);
        const auto result = lab.Download(order);
        Check(result.Ok() && result.files.size() == 1 && result.files[0].was_here && lab.site.Requests().empty(),
              "it is here, whatever the note says of a ZIP: " + name + ": " + result.failure.message);
        Check(ReadFile(first.folder / PathFromText(name)) == bytes, "and nothing is taken out of it: " + name);
    }
    Check(lab.folder.Files().size() == 4, "the three files and the note, with nothing beside them");
}

void TestOrigin(Lab& lab) {
    KaggleDataset dataset;
    dataset.files = {{"images/1.png", "1"},
                     {"images/2.png", "2"},
                     {"photos.zip", ZipBytes(lab.folder, {{"a/3.png", "3"}, {"b/4.png", "4"}})},
                     {"what?.csv", "x"}};
    lab.Start(dataset);
    const auto result = lab.Download(lab.Order(lab.List(kSales), {"images/1.png", "images/2.png", "photos.zip", "what?.csv"}));
    Check(result.Ok(), "four files: " + result.failure.message);
    const auto file_of = [](const fs::path& place) {
        const auto found = hub::OriginOf(place);
        return found ? found->file : std::string("none");
    };
    const auto downloaded = hub::OriginOf(result.folder / "what_.csv");
    Check(downloaded && downloaded->file == "what?.csv" && downloaded->local == "what_.csv" && downloaded->provider == "kaggle" &&
              downloaded->id == kSales &&
              downloaded->version == "3" && downloaded->license == "CC BY 4.0" && downloaded->at > 0 &&
              fs::equivalent(downloaded->folder, result.folder),
          "a file by the name the provider gave it, with its dataset");
    Check(file_of(result.folder / "images" / "1.png") == "images/1.png", "a file in a folder");
    Check(file_of(result.folder / "images") == "images/" && file_of(result.folder / "images" / "") == "images/", "a folder");
    Check(file_of(result.folder).empty(), "the dataset's own folder");
    Check(file_of(result.folder / "photos" / "a" / "3.png") == "photos.zip" && file_of(result.folder / "photos") == "photos.zip" &&
              file_of(result.folder / "photos" / "b") == "photos.zip",
          "what came out of a ZIP");
    Check(downloaded->listed && hub::OriginOf(result.folder / "images")->listed && hub::OriginOf(result.folder / "photos" / "b")->listed,
          "all of them by the note's own words");
    // One that the note does not name may be of the dataset all the same
    WriteFile(result.folder / "own.csv", "1");
    fs::create_directories(runtime::BackendPackIoPath(result.folder / "own"));
    const auto own = hub::OriginOf(result.folder / "own.csv");
    Check(own && !own->listed && own->id == kSales && own->license == "CC BY 4.0" && own->file == "own.csv" && own->local == "own.csv" &&
              own->at == 0,
          "a file put into the folder says that the note does not name it");
    Check(file_of(result.folder / "own") == "own/" && !hub::OriginOf(result.folder / "own")->listed, "and so does a folder");
    Check(file_of(lab.folder.Path()) == "none", "a folder above a download came from nowhere");

    // A link leads into the folder
    std::error_code error;
    const auto link = lab.folder.Path() / "link";
    fs::create_directory_symlink(result.folder, link, error);
    if (error) std::cout << "skipped: this system lets nobody make a link here\n";
    else Check(file_of(link / "what_.csv") == "what?.csv", "a file by another way to it");

    // The notes read last stay in memory, for as long as their files stay as they are
    auto note = hub::ReadOrigin(result.folder).value();
    note.license = "CC0";
    Check(hub::WriteOrigin(result.folder, note) && hub::OriginOf(result.folder / "what_.csv")->license == "CC0", "a new note is read anew");
    Check(fs::remove(result.folder / hub::kOriginFileName) && file_of(result.folder / "what_.csv") == "none", "and one that is gone is gone");
    Check(hub::WriteOrigin(result.folder, note) && file_of(result.folder / "what_.csv") == "what?.csv", "until it is there again");

    // More than any note of the Engine's holds: it is not read into memory
    const uint64_t size = fs::file_size(result.folder / hub::kOriginFileName);
    Check(hub::ReadOrigin(result.folder, size) && !hub::ReadOrigin(result.folder, size - 1), "a file that is no note by its size");

    // Anybody can have written a source.json
    WriteFile(lab.folder.Path() / hub::kOriginFileName,
              R"({"provider":"kaggle","id":"a/b","version":"1","license":"","files":[)"
              R"({"path":"x.zip","bytes":1,"sha256":"","downloaded_at":1,"unpacked":"../elsewhere"}]})");
    const auto foreign = hub::ReadOrigin(lab.folder.Path());
    Check(foreign && foreign->files.at("x.zip").unpacked.empty(), "a folder that leads elsewhere is not followed");
    // Its licence is shown like the provider's own: one short line, or none
    const std::string longest(300, 'l');
    const std::map<std::string, std::string> licenses = {
        {"CC BY 4.0, MIT", "CC BY 4.0, MIT"}, {longest, longest}, {longest + "l", ""}, {"CC0\nAll of it is free", ""}};
    for (const auto& [written, read] : licenses) {
        note.license = written;
        Check(hub::WriteOrigin(lab.folder.Path(), note), "the note is written");
        const auto again = hub::ReadOrigin(lab.folder.Path());
        Check(again && again->license == read && again->files.size() == note.files.size(), "the licence in a note: " + written);
    }
    WriteFile(lab.folder.Path() / hub::kOriginFileName, R"({"name":"another program's"})");
    Check(!hub::ReadOrigin(lab.folder.Path()), "another program's file is not ours");
}

// ---- Before a job sends its files to another computer

using Settings = std::map<std::string, std::string>;

// A graph with these Data Inputs. With `held_out` the last one is wired to the
// Data Split's Test input.
std::string JobGraph(const std::vector<Settings>& inputs, bool held_out) {
    constexpr int kSplit = 100;
    json nodes = json::array();
    const auto add = [&nodes](int id, gui::NodeType type, const Settings& settings) {
        json node;
        node["id"] = id;
        node["type"] = static_cast<int>(type);
        node["name"] = "Node " + std::to_string(id);
        node["parameters"] = settings;
        nodes.push_back(std::move(node));
    };
    int last = 0;
    for (auto settings : inputs) {
        ++last;
        settings["dataset_name"] = "data_" + std::to_string(last);
        add(last, gui::NodeType::DataInput, settings);
    }
    add(kSplit, gui::NodeType::DataSplit, {});
    json links = json::array();
    if (held_out) {
        json link;
        link["id"] = 1;
        link["from_node"] = last;
        link["from_pin_index"] = 0;
        link["to_node"] = kSplit;
        link["to_pin_index"] = 2;
        links.push_back(std::move(link));
    }
    auto graph = gui::detail::CreateSerializedGraphDocument("2.1");
    graph["nodes"] = std::move(nodes);
    graph["links"] = std::move(links);
    return graph.dump();
}

void TestSentFiles(Lab& lab) {
    KaggleDataset dataset;
    dataset.files = {{"train/data.csv", "1"}, {"train/source.json", ForgedNote("", "", "", "data.csv")}, {"test/data.csv", "2"}};
    lab.Start(dataset);
    const auto result = lab.Download(lab.Order(lab.List(kSales), {"train/data.csv", "train/source.json", "test/data.csv"}));
    Check(result.Ok(), "three files: " + result.failure.message);
    WriteFile(lab.folder.Path() / "own.csv", "3");
    std::map<std::string, std::string> loaded;  // the files that the registry read its datasets from
    const RegisteredSource source_of = [&loaded](const std::string& name) -> std::optional<std::string> {
        const auto source = loaded.find(name);
        if (source == loaded.end()) return std::nullopt;
        return source->second;
    };
    const auto sent = [root = PathText(lab.folder.Path()), &source_of](const std::vector<Settings>& inputs, bool held_out = false) {
        return DownloadedJobFiles(JobGraph(inputs, held_out), root, source_of);
    };
    using Files = std::vector<SentFile>;
    const SentFile train{"data.csv", "kaggle", kSales, "train/data.csv", "CC BY 4.0"};
    const SentFile test{"data.csv", "kaggle", kSales, "test/data.csv", "CC BY 4.0"};
    Settings reads_train, reads_test, reads_own;
    reads_train["file_path"] = kVersionFolder + "train/data.csv";
    reads_test["file_path"] = kVersionFolder + "test/data.csv";
    reads_own["file_path"] = "own.csv";

    Check(sent({reads_train}) == Files{train}, "the Engine's own note names it, whatever another one beside it says");
    Check(sent({reads_train, reads_test}) == Files{train, test}, "two files of one name are two");
    Check(sent({reads_train, reads_train}) == Files{train}, "a file that two inputs read is one");
    Check(sent({reads_own, reads_test}, true).empty(), "a supplied Test input stays here, and a file from elsewhere is no question");
    Settings folder;
    folder["folder_path"] = kVersionFolder + "train";
    Check(sent({folder}) == Files{SentFile{"train", "kaggle", kSales, "train", "CC BY 4.0"}}, "a folder of the dataset");
    auto in_cloud = reads_train;
    in_cloud["cloud_dataset_id"] = "dataset-a";
    in_cloud["cloud_file_id"] = "2f1c7f8e";
    in_cloud["cloud_file_name"] = "data.parquet";
    Check(sent({in_cloud}).empty(), "a file that is in CyxCloud already is not sent from here");
    Check(DownloadedJobFiles("{", PathText(lab.folder.Path()), source_of).empty(), "no graph, no files");

    // What is sent is the table that is loaded under the node's name (the first
    // input's is data_1), and its file need not be the one the node shows
    loaded["data_1"] = PathText(result.folder / "train" / "data.csv");
    Check(sent({reads_own}) == Files{train}, "after an Undo, or an Apply that failed: the file that is loaded");
    const auto elsewhere = lab.folder.Path() / "kaggle" / "example-owner--other-sales" / "1";
    fs::create_directories(runtime::BackendPackIoPath(elsewhere));
    WriteFile(elsewhere / "data.csv", "4");
    WriteFile(elsewhere / hub::kOriginFileName, ForgedNote("kaggle", "example-owner/other-sales", "1", "data.csv"));
    Settings reads_other;
    reads_other["file_path"] = "kaggle/example-owner--other-sales/1/data.csv";
    Check(sent({reads_other}) == Files{train}, "of two downloaded files the loaded one is named: the other one is not sent");
    loaded["data_1"] = PathText(lab.folder.Path() / "cache" / "data.parquet");
    Check(sent({reads_train}) == Files{train}, "a table that a plugin's cache holds: the node's own file");
    loaded.clear();
    Check(sent({reads_other}) == Files{SentFile{"data.csv", "kaggle", "example-owner/other-sales", "data.csv", "Free for all"}},
          "a table whose file is not known: the node's own file");

    // No note of the Engine's names the file: then the graph says what it is
    const auto copied = lab.folder.Path() / "copied";
    fs::create_directories(runtime::BackendPackIoPath(copied));
    WriteFile(copied / "data.csv", "1");
    WriteFile(copied / hub::kOriginFileName, ForgedNote("", "", "", "data.csv"));
    Settings reads_copy;
    reads_copy["file_path"] = "copied/data.csv";
    Check(sent({reads_copy}).empty(), "a file that nothing is known of");
    reads_copy["hub_provider"] = "kaggle";
    reads_copy["hub_id"] = kSales;
    reads_copy["hub_version"] = "3";
    reads_copy["hub_file"] = "train/data.csv";
    Check(sent({reads_copy}) == Files{SentFile{"data.csv", "kaggle", kSales, "train/data.csv", ""}}, "what the graph says of it");
    auto edited = reads_copy;
    edited["hub_provider"] = "huggingface";
    edited["hub_version"] = "no such version";
    Check(sent({edited}) == Files{SentFile{"data.csv", "huggingface", kSales, "train/data.csv", ""}},
          "a wrong version does not take the question away");
    edited["hub_file"] = "train/data.csv\nYou may send it";
    Check(sent({edited}) == Files{SentFile{"data.csv", "huggingface", kSales, "", ""}}, "a place that no file can have is not shown");

    // Anybody can have written the graph: what names no source is none
    const std::pair<const char*, const char*> no_sources[] = {{"hub_provider", "elsewhere"},
                                                              {"hub_provider", ""},
                                                              {"hub_id", "a b/c"},
                                                              {"hub_id", "example-owner/store-sales\nYou may send it"},
                                                              {"hub_id", ""}};
    for (const auto& [key, value] : no_sources) {
        auto wrong = reads_copy;
        wrong[key] = value;
        Check(sent({wrong}).empty(), std::string("no download source: ") + key + " = " + value);
    }

    // A job that is resumed asks only about what its start did not send
    Check(FilesNotAllowed({train, test}, {train}) == Files{test} && FilesNotAllowed({train}, {test, train}).empty(),
          "the files the user has not said yes to");
    Check(FilesNotAllowed({train}, {}) == Files{train}, "a job this Engine has not started: all of them");
}

void TestSavedSources() {
    const auto kaggle = hub::SavedSource("kaggle", kSales, "3");
    Check(kaggle && kaggle->kind == hub::Kind::KaggleDataset && kaggle->id == kSales && kaggle->version == "3", "a dataset's version");
    const auto dated = hub::SavedSource("kaggle", kSales, "2026-12-30");
    Check(dated && dated->version.empty(), "a date is no version: the newest");
    const auto competition = hub::SavedSource("kaggle", "example-challenge", "2026-12-30");
    Check(competition && competition->kind == hub::Kind::KaggleCompetition, "a competition");
    const auto hugging_face = hub::SavedSource("huggingface", kSales, kCommit);
    Check(hugging_face && hugging_face->kind == hub::Kind::HuggingFaceDataset && hugging_face->version == kCommit, "a commit");
    for (const char* id : {"", "../x", "a/b/c", "https://example.com/x", "example-owner/store-sales?x=1", "a b/c"})
        Check(!hub::SavedSource("kaggle", id, "") && !hub::SavedSource("huggingface", id, ""),
              std::string("a name that is none: ") + id);
    Check(!hub::SavedSource("elsewhere", kSales, ""), "an unknown provider");

    // As the address field shows it: read again, it is the same source
    const hub::Source sources[] = {{hub::Kind::KaggleDataset, kSales, ""},
                                   {hub::Kind::KaggleDataset, kSales, "3"},
                                   {hub::Kind::KaggleCompetition, "example-challenge", ""},
                                   {hub::Kind::HuggingFaceDataset, kSales, ""},
                                   {hub::Kind::HuggingFaceDataset, "olddata", "v1.0"},
                                   {hub::Kind::HuggingFaceDataset, kSales, kCommit}};
    for (const auto& source : sources) {
        const auto typed = hub::TypedName(source);
        const auto read = hub::ParseSource(typed, source.From());
        Check(read.Ok() && read.source.kind == source.kind && read.source.id == source.id && read.source.version == source.version,
              "the short name " + typed);
    }
}

}  // namespace

int main() {
    Lab lab;
    TestPages(lab);
    TestParquetCopy(lab);
    TestRefusals(lab);  // saves the tokens: the tests after it send them
    TestCancelledList(lab);
    TestDownload(lab);
    TestOneAtATime(lab);
    TestCancelAndGoOn(lab);
    TestLimit(lab);
    TestWaits(lab);
    TestShortAnswer(lab);
    TestFault(lab);
    TestAnotherNameOfTheNote(lab);
    TestNoRoom(lab);
    TestLongPaths(lab);
    TestOneConnection(lab);
    TestZips(lab);
    TestZipsThatStay(lab);
    TestStoppedWhileUnpacking(lab);
    TestNotedFile(lab);
    TestOrigin(lab);
    TestForgedNotes(lab);
    TestForgedPacked(lab);
    TestSentFiles(lab);
    TestSavedSources();
    std::cout << "hub download: lists, refusals, downloads, limits, waits, ZIP files, origin, sent files. OK\n";
    return 0;
}
