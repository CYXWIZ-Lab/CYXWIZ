// Downloads into a file, against a server on this computer: where the token
// goes, going on after a cut or a cancel, limits, refusals, and that no half
// file and no secret is left anywhere (TOFIX268 slice 268.2).
#include "core/https_download.h"

#include "support/download_test_kit.h"

#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <openssl/rsa.h>
#include <openssl/x509.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <system_error>
#include <thread>

#ifndef _WIN32
#include <csignal>
#include <sys/resource.h>
#endif

namespace {

namespace fs = std::filesystem;
using namespace cyxwiz;
using download_test::Check;
using download_test::Contains;
using download_test::ReadFile;
using download_test::Sha256;
using download_test::Site;
using download_test::TestFolder;

constexpr char kToken[] = "made-up-token-5f1c93";
constexpr char kSecret[] = "SECRETSIGNATURE";  // in the query of a signed address

void CheckOutcome(const HttpsAnswer& answer, HttpsOutcome expected, const std::string& what) {
    Check(answer.outcome == expected, what + ": outcome " + std::to_string(static_cast<int>(answer.outcome)) + ", status " +
                                          std::to_string(answer.status) + ", \"" + answer.message + "\"");
    Check(answer.Ok() == answer.message.empty(), what + ": words exactly when it failed");
    Check(!Contains(answer.message, "?"), what + ": no query in the words: " + answer.message);
    for (const auto& text : {answer.message, answer.error_body, answer.error_code}) {
        Check(!Contains(text, kToken), what + ": the token is nowhere in the answer");
        Check(!Contains(text, kSecret), what + ": no signature is anywhere in the answer");
    }
}

// Bytes that differ along the file, so that a piece in the wrong place shows
std::string Body(size_t size, int kind = 0) {
    std::string body(size, '\0');
    for (size_t i = 0; i < size; ++i) body[i] = static_cast<char>((i * 7 + i / 251 + static_cast<size_t>(kind)) % 256);
    return body;
}

std::string Authorization(const httplib::Request& request) { return request.get_header_value("Authorization"); }
std::string Range(const httplib::Request& request) { return request.get_header_value("Range"); }

fs::path PartOf(fs::path target) { return target += ".cyxpart"; }
fs::path NoteOf(fs::path target) { return target += ".cyxpart.json"; }

HttpsAccess Access(const std::string& own_host = "127.0.0.1") {
    HttpsAccess access;
    access.token = kToken;
    access.token_hosts = {own_host};
    access.allow_loopback_http = true;
    access.connect_timeout_seconds = 5;
    access.read_timeout_seconds = 10;
    return access;
}

// A file with an ETag. `honest`: a changed file is sent whole, as If-Range asks.
void Serve(const httplib::Request& request, httplib::Response& response, const std::string& body,
           const std::string& tag, bool honest = true) {
    response.set_header("ETag", tag);
    if (honest && request.has_header("If-Range") && request.get_header_value("If-Range") != tag) response.status = 200;
    response.set_content(body, "application/octet-stream");
}

// The same file from a server that does not say how large it is. `body` has to
// outlive the answer.
void ServeUnannounced(httplib::Response& response, const std::string& body, const std::string& tag) {
    response.set_header("ETag", tag);
    response.set_chunked_content_provider("application/octet-stream", [&body](size_t offset, httplib::DataSink& sink) {
        if (offset < body.size()) return sink.write(body.data() + offset, (std::min)(body.size() - offset, size_t{10000}));
        sink.done();
        return true;
    });
}

void TestHostHeader() {
    Check(HostHeader("files.example", 443, true) == "files.example" && HostHeader("files.example", 80, false) == "files.example",
          "the usual port is not named");
    Check(HostHeader("files.example", 8443, true) == "files.example:8443" && HostHeader("files.example", 80, true) == "files.example:80" &&
              HostHeader("files.example", 443, false) == "files.example:443",
          "any other port is");
}

void TestPlainDownload(Site& site, const TestFolder& folder) {
    site.Answers([](const httplib::Request&, httplib::Response& response) { response.set_content("abc", "text/csv"); });
    uint64_t last_done = 0;
    uint64_t last_total = 0;
    const auto target = folder / "new folder/caf\xc3\xa9.csv";
    const auto answer = DownloadToFile({site.Url("/abc")}, target, Access(), 0, [&](uint64_t done, uint64_t total) {
        last_done = done;
        last_total = total;
        return true;
    });
    CheckOutcome(answer, HttpsOutcome::Ok, "a plain download");
    Check(ReadFile(target) == "abc", "the file holds what was sent");
    Check(answer.bytes == 3 && answer.resumed_from == 0 && answer.status == 200, "its size");
    Check(answer.sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "its SHA-256");
    Check(last_done == 3 && last_total == 3, "the progress ends at the whole file");
    Check(!fs::exists(PartOf(target)), "no part is left");
    Check(site.Requests().size() == 1 && site.Requests()[0].get_header_value("Accept-Encoding") == "identity", "asked for without compression");

    // An empty file is a file
    site.Answers([](const httplib::Request&, httplib::Response& response) { response.set_content("", "text/csv"); });
    const auto empty = DownloadToFile({site.Url("/empty")}, folder / "empty.csv", Access(), 0);
    CheckOutcome(empty, HttpsOutcome::Ok, "an empty file");
    Check(fs::exists(folder / "empty.csv") && empty.bytes == 0 &&
              empty.sha256 == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "the empty file is there");

    // A path longer than Windows' old limit
    site.Answers([](const httplib::Request&, httplib::Response& response) { response.set_content("deep", "text/csv"); });
    const auto deep = folder / (std::string(120, 'a') + "/" + std::string(120, 'b') + "/" + std::string(60, 'c') + ".csv");
    CheckOutcome(DownloadToFile({site.Url("/deep")}, deep, Access(), 0), HttpsOutcome::Ok, "a long path");
    Check(ReadFile(deep) == "deep", "the file with the long path");

    // A finished download takes the place of an older file; a folder stays
    CheckOutcome(DownloadToFile({site.Url("/deep")}, target, Access(), 0), HttpsOutcome::Ok, "over an older file");
    Check(ReadFile(target) == "deep", "the older file is replaced");
    CheckOutcome(DownloadToFile({site.Url("/deep")}, target.parent_path(), Access(), 0), HttpsOutcome::FileError, "over a folder");
}

void TestTokenStaysWithItsHost(Site& site, const TestFolder& folder) {
    // Not in order, with escapes of its own: a signature covers every letter
    const std::string signed_target =
        "/signed/a%20b.bin?z=1&a=b%2Fc%2Bd+e&X-Signature=" + std::string(kSecret) + "~%3d&a=0&empty=";
    for (const std::string own : {"127.0.0.1", "localhost"}) {
        const std::string other = own == "localhost" ? "127.0.0.1" : "localhost";
        site.Answers([&](const httplib::Request& request, httplib::Response& response) {
            if (request.target == "/start") response.set_redirect(site.Url(signed_target, other));
            else response.set_content("abc", "application/octet-stream");
        });
        CheckOutcome(DownloadToFile({site.Url("/start", own)}, folder / "file.bin", Access(own), 0), HttpsOutcome::Ok,
                     "a redirect from " + own + " to " + other);
        const auto requests = site.Requests();
        Check(requests.size() == 2, "the request and its redirect");
        Check(Authorization(requests[0]) == std::string("Bearer ") + kToken, "the provider's host gets the token");
        Check(Authorization(requests[1]).empty(), "another host never gets it");
        const auto port = ":" + std::to_string(site.Port());
        Check(requests[0].get_header_value("Host") == own + port && requests[1].get_header_value("Host") == other + port,
              "each host is asked by its own name");
        Check(requests[1].target == signed_target, "a signed address arrives letter for letter: " + requests[1].target);
    }

    // On the same host the token goes along, also with a short Location
    site.Answers([](const httplib::Request& request, httplib::Response& response) {
        if (request.target == "/a/start?x=1") response.set_redirect("next?y=2", 307);
        else if (request.target == "/a/next?y=2") response.set_redirect("/b", 308);
        else response.set_content("abc", "application/octet-stream");
    });
    CheckOutcome(DownloadToFile({site.Url("/a/start?x=1")}, folder / "file.bin", Access(), 0), HttpsOutcome::Ok, "short redirects");
    auto requests = site.Requests();
    Check(requests.size() == 3 && requests[1].target == "/a/next?y=2" && requests[2].target == "/b", "short redirects are followed");
    Check(!Authorization(requests[1]).empty() && !Authorization(requests[2]).empty(), "the same host gets the token again");

    // A host that is not in the list, or only looks like one that is
    site.Answers([](const httplib::Request&, httplib::Response& response) { response.set_content("abc", "text/csv"); });
    for (const std::string own : {"kaggle.example", "127.0.0.10", "27.0.0.1", ""})
        CheckOutcome(DownloadToFile({site.Url("/x")}, folder / "file.bin", Access(own), 0), HttpsOutcome::Ok, "not an own host");
    for (const auto& request : site.Requests()) Check(Authorization(request).empty(), "only an exact host gets the token");
}

// One caller's requests go over one connection to each host, and what goes out
// is decided for each request alone
void TestKeptConnections(Site& site, const TestFolder& folder) {
    const auto body = Body(50000);
    // A list, then files: each one is a redirect to a storage host
    const auto answer = [&](const httplib::Request& request, httplib::Response& response) {
        if (request.target == "/list") response.set_content("[1]", "application/json");
        else if (request.target.starts_with("/file")) response.set_redirect(site.Url("/stored" + request.target, "localhost"));
        else response.set_content(body, "application/octet-stream");
    };
    const auto ask_all = [&](HttpsConnections* connections) {
        site.Answers(answer);
        CheckOutcome(FetchText({site.Url("/list"), R"({"page":1})"}, Access(), 100, {}, connections), HttpsOutcome::Ok, "a list");
        for (const char* name : {"1", "2", "3"}) {
            const auto target = folder / name;
            CheckOutcome(DownloadToFile({site.Url(std::string("/file") + name)}, target, Access(), 0, {}, connections),
                         HttpsOutcome::Ok, "a file");
            Check(ReadFile(target) == body, "what came over the kept connection is the file");
        }
        const auto requests = site.Requests();
        Check(requests.size() == 7, "a list, and three files that are redirected once each");
        for (const auto& request : requests) {
            const bool own = request.get_header_value("Host").starts_with("127.0.0.1:");
            Check(own == !request.target.starts_with("/stored") && Authorization(request).empty() != own,
                  "the token goes to its host with every request, and never to the other: " + request.target);
            Check(request.get_header_value_count("Authorization") <= 1 && request.body.empty() == (request.target != "/list"),
                  "nothing of the request before it goes along");
        }
        return site.Connections();
    };
    HttpsConnections connections;
    Check(ask_all(&connections) == 2, "one connection to each host");
    Check(ask_all(nullptr) > 2, "without them each request has its own");

    // The other way round: the host that was the storage is the provider now
    site.Answers(answer);
    CheckOutcome(FetchText({site.Url("/list", "localhost")}, Access("localhost"), 100, {}, &connections), HttpsOutcome::Ok, "the other host");
    CheckOutcome(FetchText({site.Url("/list")}, Access("localhost"), 100, {}, &connections), HttpsOutcome::Ok, "the first host");
    const auto swapped = site.Requests();
    Check(swapped.size() == 2 && !Authorization(swapped[0]).empty() && Authorization(swapped[1]).empty(),
          "a kept connection remembers no token");

    // A refusal and a cancel leave it usable
    site.Answers([&](const httplib::Request& request, httplib::Response& response) {
        if (request.target == "/none") response.status = 404;
        else response.set_content(body, "application/octet-stream");
    });
    CheckOutcome(FetchText({site.Url("/none")}, Access(), 100, {}, &connections), HttpsOutcome::Refused, "a refusal");
    CheckOutcome(DownloadToFile({site.Url("/x")}, folder / "4", Access(), 0, [](uint64_t done, uint64_t) { return done == 0; }, &connections),
                 HttpsOutcome::Cancelled, "a cancel");
    CheckOutcome(DownloadToFile({site.Url("/x")}, folder / "4", Access(), 0, {}, &connections), HttpsOutcome::Ok, "the next request");
    Check(ReadFile(folder / "4") == body, "gets its own answer, whole");

    // A kept connection whose server has gone says so, like a new one
    auto second = std::make_unique<Site>();
    second->Answers(answer);
    CheckOutcome(FetchText({second->Url("/list")}, Access(), 100, {}, &connections), HttpsOutcome::Ok, "a second server");
    const auto gone = second->Url("/list");
    second.reset();
    CheckOutcome(FetchText({gone}, Access(), 100, {}, &connections), HttpsOutcome::NotReachable, "a server that has gone");
}

// A kept connection that may be gone by the next request
void TestConnectionsThatWent(Site& site) {
    const auto answer = [](const httplib::Request&, httplib::Response& response) { response.set_content("[1]", "application/json"); };
    const auto ask = [&site](HttpsConnections& connections, HttpsOutcome expected, const std::string& what) {
        CheckOutcome(FetchText({site.Url("/list")}, Access(), 100, {}, &connections), expected, what);
    };

    // Half a minute without a request: a firewall can have dropped it and told nobody
    auto now = std::chrono::steady_clock::now();
    HttpsConnections connections([&now] { return now; });
    site.Answers(answer);
    ask(connections, HttpsOutcome::Ok, "the first request");
    now += std::chrono::seconds(30);
    ask(connections, HttpsOutcome::Ok, "one after a short wait");
    Check(site.Connections() == 1, "goes over the same connection");
    now += std::chrono::seconds(31);
    ask(connections, HttpsOutcome::Ok, "one after a long wait");
    Check(site.Requests().size() == 3 && site.Connections() == 2, "goes over a new one");

    // The server closes it in the moment of the next request
    site.Answers(answer);
    site.HangUp(1);
    ask(connections, HttpsOutcome::Ok, "a kept connection that is closed");
    Check(site.Requests().size() == 2 && site.Connections() == 2, "is asked once more, on a new one");
    site.Answers(answer);
    site.HangUp(2);
    ask(connections, HttpsOutcome::Interrupted, "one that is closed again");
    Check(site.Requests().size() == 2, "is not asked a third time");

    // It has not answered, so the next try is a first one
    site.Answers(answer);
    site.HangUp(1);
    ask(connections, HttpsOutcome::Interrupted, "a new connection that is closed");
    Check(site.Requests().size() == 1, "is asked once");
    ask(connections, HttpsOutcome::Ok, "the next request");
}

void TestPost(Site& site, const TestFolder& folder) {
    const std::string body = R"({"fileName":"train.csv"})";
    for (const int status : {302, 307}) {
        site.Answers([status](const httplib::Request& request, httplib::Response& response) {
            if (request.target == "/call") response.set_redirect("/file", status);
            else response.set_content("abc", "application/octet-stream");
        });
        CheckOutcome(DownloadToFile({site.Url("/call"), body}, folder / "file.bin", Access(), 0), HttpsOutcome::Ok, "a POST");
        const auto requests = site.Requests();
        Check(requests.size() == 2 && requests[0].method == "POST" && requests[0].body == body, "the JSON is sent");
        Check(Authorization(requests[0]) == std::string("Bearer ") + kToken, "with the token");
        if (status == 302) Check(requests[1].method == "GET" && requests[1].body.empty(), "302: the file is fetched with GET");
        else Check(requests[1].method == "POST" && requests[1].body == body, "307: the same request again");
    }
}

void TestAddresses(Site& site, const TestFolder& folder) {
    folder.Empty();
    site.Answers([](const httplib::Request&, httplib::Response& response) { response.set_content("abc", "text/csv"); });
    for (const std::string url : {"", "example.com/a", "ftp://example.com/a", "http://example.com/a", "https://",
                                  "https://user:word@example.com/a", "https://example.com:0/a", "https://example.com:x/a",
                                  "https://exam ple.com/a", "https://\xc3\xa9.example/a"})
        CheckOutcome(DownloadToFile({url}, folder / "file.bin", Access(), 0), HttpsOutcome::BadRequest, "the address " + url);
    auto strict = Access();
    strict.allow_loopback_http = false;
    CheckOutcome(DownloadToFile({site.Url("/x")}, folder / "file.bin", strict, 0), HttpsOutcome::BadRequest, "http is off by default");
    auto broken = Access();
    broken.token = "word\r\nX-Injected: 1";
    CheckOutcome(DownloadToFile({site.Url("/x")}, folder / "file.bin", broken, 0), HttpsOutcome::BadRequest, "a token with a line end");
    Check(site.Requests().empty(), "nothing was sent for any of them");

    for (const std::string location : {"http://example.com/x?sig=", "ftp://example.com/x?sig=", "https://a@b/x?sig="}) {
        site.Answers([location](const httplib::Request&, httplib::Response& response) {
            response.set_redirect(location + kSecret);
        });
        CheckOutcome(DownloadToFile({site.Url("/x")}, folder / "file.bin", Access(), 0), HttpsOutcome::Refused, "a redirect to " + location);
    }
    site.Answers([](const httplib::Request&, httplib::Response& response) { response.set_redirect("/again?sig=" + std::string(kSecret)); });
    CheckOutcome(DownloadToFile({site.Url("/again")}, folder / "file.bin", Access(), 0), HttpsOutcome::TooManyRedirects, "redirects without an end");
    Check(site.Requests().size() == 6, "five redirects are followed, not more");
    Check(folder.FirstName().empty(), "nothing is left on the disk: " + folder.FirstName());
}

// Cancels once `bytes` have arrived, and says how many the part then holds
uint64_t CancelAfter(Site& site, const std::string& path, const fs::path& target, uint64_t bytes) {
    const auto answer = DownloadToFile({site.Url(path)}, target, Access(), 0, [bytes](uint64_t done, uint64_t) { return done < bytes; });
    CheckOutcome(answer, HttpsOutcome::Cancelled, "a cancelled download");
    Check(answer.bytes == 0 && answer.sha256.empty(), "a cancelled download names no file");
    Check(!fs::exists(target), "a cancelled download leaves no finished file");
    std::error_code error;
    const auto kept = fs::file_size(PartOf(target), error);
    return error ? 0 : kept;
}

void TestResume(Site& site, const TestFolder& folder) {
    folder.Empty();
    const auto body = Body(300000);
    const auto target = folder / "big.bin";
    site.Answers([&](const httplib::Request& request, httplib::Response& response) { Serve(request, response, body, "\"v1\""); });

    const auto kept = CancelAfter(site, "/big", target, 100000);
    Check(kept >= 100000 && kept < body.size(), "the part is kept: " + std::to_string(kept));
    uint64_t last_done = 0;
    auto answer = DownloadToFile({site.Url("/big")}, target, Access(), 0, [&](uint64_t done, uint64_t total) {
        last_done = done;
        return total == body.size();
    });
    CheckOutcome(answer, HttpsOutcome::Ok, "going on after a cancel");
    auto requests = site.Requests();
    Check(requests.size() == 2 && Range(requests[0]).empty(), "the first try asks for the whole file");
    Check(Range(requests[1]) == "bytes=" + std::to_string(kept) + "-" && requests[1].get_header_value("If-Range") == "\"v1\"",
          "the second for the rest");
    Check(answer.resumed_from == kept && answer.bytes == body.size() && last_done == body.size(), "it went on from the part");
    Check(ReadFile(target) == body && answer.sha256 == Sha256(body), "the file is whole");
    fs::remove(target);
    Check(folder.FirstName().empty(), "nothing else is left: " + folder.FirstName());

    // The file has changed in between: whole again, also when the server sends
    // the wrong piece, and also when the new file is shorter than the part
    for (const bool honest : {true, false}) {
        for (const size_t size : {size_t{250000}, size_t{50000}}) {
            folder.Empty();
            site.Answers([&](const httplib::Request& request, httplib::Response& response) { Serve(request, response, body, "\"v1\""); });
            Check(CancelAfter(site, "/big", target, 100000) > 0, "a part to go on from");
            const auto changed = Body(size, 3);
            site.Answers([&](const httplib::Request& request, httplib::Response& response) { Serve(request, response, changed, "\"v2\"", honest); });
            answer = DownloadToFile({site.Url("/big")}, target, Access(), 0);
            CheckOutcome(answer, HttpsOutcome::Ok, "a file that changed");
            Check(answer.resumed_from == 0 && ReadFile(target) == changed && answer.sha256 == Sha256(changed), "the new file, whole");
            // (the test server answers 416 to every range past the end)
            Check(site.Requests().size() == (honest && size > 100000 ? 1u : 2u), "asked again only when the piece was wrong");
        }
    }

    // A part of another request is not gone on from
    folder.Empty();
    site.Answers([&](const httplib::Request& request, httplib::Response& response) { Serve(request, response, body, "\"v1\""); });
    Check(CancelAfter(site, "/big", target, 100000) > 0, "a part to go on from");
    CheckOutcome(DownloadToFile({site.Url("/other")}, target, Access(), 0), HttpsOutcome::Ok, "another request for the same file");
    Check(Range(site.Requests().back()).empty() && ReadFile(target) == body, "it starts from nothing");

    // Without a version to check by, nothing is kept. A weak ETag is none.
    for (const std::string tag : {"", "W/\"v1\""}) {
        folder.Empty();
        site.Answers([&](const httplib::Request&, httplib::Response& response) {
            if (!tag.empty()) response.set_header("ETag", tag);
            response.set_content(body, "application/octet-stream");
        });
        Check(CancelAfter(site, "/big", target, 100000) == 0 && folder.FirstName().empty(), "no part that could not be gone on from");
    }
}

// Only what the note says is on the disk is trusted, as after a power cut
void TestDamagedPart(Site& site, const TestFolder& folder) {
    const auto body = Body(300000);
    const auto target = folder / "big.bin";
    site.Answers([&](const httplib::Request& request, httplib::Response& response) { Serve(request, response, body, "\"v1\""); });
    // `change` is given how many bytes were kept and says from where to go on
    const auto goes_on = [&](const std::string& what, const std::function<uint64_t(uint64_t)>& change) {
        folder.Empty();
        const auto expected = change(CancelAfter(site, "/big", target, 100000));
        const auto answer = DownloadToFile({site.Url("/big")}, target, Access(), 0);
        CheckOutcome(answer, HttpsOutcome::Ok, what);
        Check(answer.resumed_from == expected, what + ": it went on from " + std::to_string(answer.resumed_from));
        Check(ReadFile(target) == body && answer.sha256 == Sha256(body), what + ": the file is whole");
    };
    goes_on("bytes past the noted ones", [&](uint64_t kept) {
        Check(nlohmann::json::parse(ReadFile(NoteOf(target))).at("kept").get<uint64_t>() == kept, "the note names what was kept");
        std::ofstream(PartOf(target), std::ios::binary | std::ios::app) << std::string(5000, '!');
        return kept;
    });
    goes_on("a part shorter than its note", [&](uint64_t kept) {
        fs::resize_file(PartOf(target), kept - 1);
        return uint64_t{0};
    });
    goes_on("a note without that number", [&](uint64_t) {
        auto note = nlohmann::json::parse(ReadFile(NoteOf(target)));
        note.erase("kept");
        std::ofstream(NoteOf(target), std::ios::trunc) << note;
        return uint64_t{0};
    });
    goes_on("a damaged note", [&](uint64_t) {
        std::ofstream(NoteOf(target), std::ios::trunc) << "{\"request\":";
        return uint64_t{0};
    });
    // The version goes back to the server in a header
    goes_on("a note with a line break in its version", [&](uint64_t) {
        auto note = nlohmann::json::parse(ReadFile(NoteOf(target)));
        note["validator"] = "\"v1\"\r\nX-Planted: yes";
        std::ofstream(NoteOf(target), std::ios::trunc) << note;
        return uint64_t{0};
    });
    for (const auto& request : site.Requests()) Check(!request.has_header("X-Planted"), "no header comes out of a note");
}

// The bytes cannot be written: what was sure to be on the disk before stays,
// and the next call goes on from there
void TestFailedWrite(Site& site, const TestFolder& folder) {
    const auto body = Body(300000);
    const auto target = folder / "big.bin";
    const auto part = PartOf(target);
    site.Answers([&](const httplib::Request& request, httplib::Response& response) { Serve(request, response, body, "\"v1\""); });
    const auto download = [&] { return DownloadToFile({site.Url("/big")}, target, Access(), 0); };
    const auto goes_on = [&](const HttpsFileAnswer& failed, uint64_t kept, const std::string& what) {
        CheckOutcome(failed, HttpsOutcome::FileError, what);
        Check(Contains(failed.message, "could not be written") && Contains(failed.message, "goes on from what is already here"),
              what + ": what to do is said: " + failed.message);
        Check(!fs::exists(target) && fs::file_size(part) >= kept, what + ": the part is kept");
        Check(nlohmann::json::parse(ReadFile(NoteOf(target))).at("kept").get<uint64_t>() == kept, what + ": and its note");
        const auto answer = download();
        CheckOutcome(answer, HttpsOutcome::Ok, what + ", then again");
        Check(answer.resumed_from == kept, what + ": it went on from " + std::to_string(answer.resumed_from));
        Check(ReadFile(target) == body && answer.sha256 == Sha256(body), what + ": the file is whole");
    };

    folder.Empty();
    auto kept = CancelAfter(site, "/big", target, 100000);
    fs::permissions(part, fs::perms::owner_read, fs::perm_options::replace);
    if (std::ofstream(part, std::ios::binary | std::ios::app).is_open()) {
        std::cout << "skipped: this user can write to a read-only file, so no write fails\n";
        fs::permissions(part, fs::perms::owner_all, fs::perm_options::replace);
    } else {
        const auto failed = download();
        fs::permissions(part, fs::perms::owner_all, fs::perm_options::replace);
        goes_on(failed, kept, "a part that cannot be written to");
    }

#ifndef _WIN32
    // Half-way, as when the disk fills up: no file may grow past a limit.
    // Windows has none to set.
    folder.Empty();
    kept = CancelAfter(site, "/big", target, 100000);
    std::signal(SIGXFSZ, SIG_IGN);
    rlimit usual{};
    Check(getrlimit(RLIMIT_FSIZE, &usual) == 0, "the limit on a file's size is read");
    rlimit low = usual;
    low.rlim_cur = static_cast<rlim_t>(kept + 50000);
    Check(setrlimit(RLIMIT_FSIZE, &low) == 0, "the limit is set");
    const auto failed = download();
    Check(setrlimit(RLIMIT_FSIZE, &usual) == 0, "the limit is as before");
    goes_on(failed, kept, "a write that fails half-way");
#endif
}

// What another request left stays until the first byte that takes its place
void TestPartOfAnotherRequest(Site& site, const TestFolder& folder) {
    folder.Empty();
    const auto body = Body(300000);
    const auto target = folder / "big.bin";
    const auto big = [&](const httplib::Request& request, httplib::Response& response) { Serve(request, response, body, "\"v1\""); };
    site.Answers(big);
    const auto kept = CancelAfter(site, "/big", target, 100000);
    const auto part = ReadFile(PartOf(target));
    const auto note = ReadFile(NoteOf(target));
    Check(kept > 0 && part.size() == kept && !note.empty(), "a part and its note");
    const auto stays = [&](const std::string& url, HttpsOutcome expected, const std::string& what) {
        CheckOutcome(DownloadToFile({url}, target, Access(), 0), expected, what);
        Check(ReadFile(PartOf(target)) == part && ReadFile(NoteOf(target)) == note, what + ": the other request's part stays");
    };

    const std::string nobody_there = Site().Url("/new");  // that server is gone again
    stays(nobody_there, HttpsOutcome::NotReachable, "another request without a server");
    site.Answers([](const httplib::Request&, httplib::Response& response) { response.status = 404; });
    stays(site.Url("/new"), HttpsOutcome::Refused, "another request that is refused");
    site.Answers([](const httplib::Request&, httplib::Response& response) {
        response.set_header("ETag", "\"new\"");
        response.set_content_provider(size_t{300000}, "application/octet-stream",
                                      [](size_t, size_t, httplib::DataSink&) { return false; });
    });
    stays(site.Url("/new"), HttpsOutcome::Interrupted, "another request cut before its first byte");
    site.Answers([](const httplib::Request&, httplib::Response& response) {
        response.set_content_provider(size_t{1} << 60, "application/octet-stream",
                                      [](size_t, size_t, httplib::DataSink& sink) { return sink.write("x", 1); });
    });
    stays(site.Url("/new"), HttpsOutcome::NoDiskSpace, "another request for more than the disk has");

    site.Answers(big);
    const auto answer = DownloadToFile({site.Url("/big")}, target, Access(), 0);
    CheckOutcome(answer, HttpsOutcome::Ok, "the first request again");
    Check(answer.resumed_from == kept && ReadFile(target) == body && answer.sha256 == Sha256(body), "it goes on from its part");
}

// All of it has arrived and the target cannot be replaced: here a folder has
// taken the name, which stops a rename on every system
void TestTargetInUse(Site& site, const TestFolder& folder) {
    const auto body = Body(300000);
    const auto target = folder / "big.bin";
    const auto stopped = [&] {
        folder.Empty();
        const auto answer = DownloadToFile({site.Url("/big")}, target, Access(), 0, [&](uint64_t done, uint64_t) {
            if (done > 0) fs::create_directory(target);
            return true;
        });
        CheckOutcome(answer, HttpsOutcome::FileError, "a target that cannot be replaced");
        Check(Contains(answer.message, "in use") && Contains(answer.message, "already here"), "what to do is said: " + answer.message);
        Check(answer.bytes == 0 && ReadFile(PartOf(target)) == body, "the finished part is kept");
        fs::remove(target);
    };
    const auto announced = [&](const httplib::Request& request, httplib::Response& response) { Serve(request, response, body, "\"v1\""); };
    const auto unannounced = [&](const httplib::Request&, httplib::Response& response) { ServeUnannounced(response, body, "\"v1\""); };
    for (const Site::Answer& served : {Site::Answer(announced), Site::Answer(unannounced)}) {
        site.Answers(served);
        stopped();
        const auto answer = DownloadToFile({site.Url("/big")}, target, Access(), 0);
        CheckOutcome(answer, HttpsOutcome::Ok, "the finished part takes its name");
        Check(answer.resumed_from == body.size() && answer.bytes == body.size(), "nothing came anew");
        Check(ReadFile(target) == body && answer.sha256 == Sha256(body), "the file is whole");
        const auto requests = site.Requests();
        Check(requests.size() == 2 && Range(requests[1]).empty(), "asked once for the version, not for an empty rest");
        fs::remove(target);
        Check(folder.FirstName().empty(), "nothing else is left: " + folder.FirstName());
    }

    site.Answers(announced);
    stopped();
    const auto changed = Body(200000, 3);
    site.Answers([&](const httplib::Request& request, httplib::Response& response) { Serve(request, response, changed, "\"v2\""); });
    const auto answer = DownloadToFile({site.Url("/big")}, target, Access(), 0);
    CheckOutcome(answer, HttpsOutcome::Ok, "a file that changed after its part was finished");
    Check(answer.resumed_from == 0 && ReadFile(target) == changed && answer.sha256 == Sha256(changed), "the new file, whole");
}

void TestCut(Site& site, const TestFolder& folder) {
    folder.Empty();
    const auto body = Body(300000);
    const auto target = folder / "big.bin";
    site.Answers([&](const httplib::Request&, httplib::Response& response) {
        response.set_header("ETag", "\"v1\"");
        response.set_content_provider(body.size(), "application/octet-stream", [&](size_t offset, size_t length, httplib::DataSink& sink) {
            return offset == 0 && sink.write(body.data(), length / 2);  // then the connection goes
        });
    });
    CheckOutcome(DownloadToFile({site.Url("/big")}, target, Access(), 0), HttpsOutcome::Interrupted, "a cut connection");
    Check(!fs::exists(target), "a cut connection leaves no finished file");

    site.Answers([&](const httplib::Request& request, httplib::Response& response) { Serve(request, response, body, "\"v1\""); });
    const auto answer = DownloadToFile({site.Url("/big")}, target, Access(), 0);
    CheckOutcome(answer, HttpsOutcome::Ok, "going on after a cut");
    Check(answer.resumed_from > 0 && ReadFile(target) == body && answer.sha256 == Sha256(body), "the rest is added");

    // The same when no size was announced
    folder.Empty();
    site.Answers([&](const httplib::Request&, httplib::Response& response) {
        response.set_chunked_content_provider("application/octet-stream", [&](size_t offset, httplib::DataSink& sink) {
            return offset == 0 && sink.write(body.data(), 1000);
        });
    });
    CheckOutcome(DownloadToFile({site.Url("/big")}, target, Access(), 0), HttpsOutcome::Interrupted, "a cut connection without a size");
    Check(folder.FirstName().empty(), "and without a version nothing is kept: " + folder.FirstName());

    // An answer without a size that ends early looks whole: only the caller
    // can tell. The older file stays, and the part is gone on from.
    const auto start = body.substr(0, 120000);
    std::ofstream(target, std::ios::binary) << "old";
    HttpsRequest request{site.Url("/big")};
    int asked = 0;
    request.is_whole = [&](const fs::path& part, uint64_t bytes) {
        ++asked;
        Check(fs::equivalent(part, PartOf(target)) && fs::file_size(part) == bytes, "it is asked about what is on the disk");
        return bytes == body.size();
    };
    site.Answers([&](const httplib::Request&, httplib::Response& response) { ServeUnannounced(response, start, "\"v1\""); });
    CheckOutcome(DownloadToFile(request, target, Access(), 0), HttpsOutcome::Interrupted, "an answer that ends early");
    Check(asked == 1 && ReadFile(target) == "old" && PartBytes(target) == start.size(), "the older file stays, and the part");
    site.Answers([&](const httplib::Request& get, httplib::Response& response) { Serve(get, response, body, "\"v1\""); });
    const auto rest = DownloadToFile(request, target, Access(), 0);
    CheckOutcome(rest, HttpsOutcome::Ok, "the rest of it");
    Check(asked == 1 && rest.resumed_from == start.size() && ReadFile(target) == body, "a size that is announced decides alone");
    Check(PartBytes(target) == 0, "no part is left");
}

void TestLimits(Site& site, const TestFolder& folder) {
    folder.Empty();
    const auto body = Body(300000);
    const auto target = folder / "big.bin";
    const auto announced = [&](const httplib::Request& request, httplib::Response& response) { Serve(request, response, body, "\"v1\""); };
    const auto unannounced = [&](const httplib::Request&, httplib::Response& response) { ServeUnannounced(response, body, "\"v1\""); };
    int parts = 0;
    for (const Site::Answer& served : {Site::Answer(announced), Site::Answer(unannounced)}) {
        site.Answers(served);
        CheckOutcome(DownloadToFile({site.Url("/big")}, target, Access(), body.size() - 1), HttpsOutcome::TooLarge, "over the limit");
        // A size that was announced stops it before the first byte; else what
        // had arrived is there for the user who then says yes
        std::error_code error;
        const uint64_t kept = fs::exists(PartOf(target), error) ? fs::file_size(PartOf(target)) : 0;
        const bool was_announced = kept == 0;
        Check(!fs::exists(target) && kept < body.size() && (was_announced ? folder.FirstName().empty() : fs::exists(NoteOf(target))),
              "a file over the limit keeps no more than its part: " + folder.FirstName());
        site.Answers(announced);  // (the test server gives no range of a file without a size)
        auto answer = DownloadToFile({site.Url("/big")}, target, Access(), 0);
        CheckOutcome(answer, HttpsOutcome::Ok, "without the limit");
        Check(answer.resumed_from == kept && ReadFile(target) == body && answer.sha256 == Sha256(body), "it goes on from there");
        fs::remove(target);
        parts += was_announced ? 0 : 1;

        site.Answers(served);
        answer = DownloadToFile({site.Url("/big")}, target, Access(), body.size());
        CheckOutcome(answer, HttpsOutcome::Ok, "exactly the limit");
        Check(ReadFile(target) == body && answer.sha256 == Sha256(body), "the file at the limit is whole");
        fs::remove(target);
    }
    Check(parts == 1, "the one that announced no size kept a part");

    // Without a version nothing could go on from a part, so none stays
    site.Answers([&](const httplib::Request&, httplib::Response& response) { ServeUnannounced(response, body, "W/\"v1\""); });
    CheckOutcome(DownloadToFile({site.Url("/big")}, target, Access(), 50000), HttpsOutcome::TooLarge, "over the limit without a version");
    Check(folder.FirstName().empty(), "nothing is left of it either: " + folder.FirstName());

    // More than any disk has: refused before the first byte
    site.Answers([](const httplib::Request&, httplib::Response& response) {
        response.set_content_provider(size_t{1} << 60, "application/octet-stream",
                                      [](size_t, size_t, httplib::DataSink& sink) { return sink.write("x", 1); });
    });
    CheckOutcome(DownloadToFile({site.Url("/huge")}, target, Access(), 0), HttpsOutcome::NoDiskSpace, "more than the disk has");
    Check(folder.FirstName().empty(), "nothing is left of it: " + folder.FirstName());
}

void TestRefusals(Site& site, const TestFolder& folder) {
    folder.Empty();
    const auto target = folder / "file.csv";
    std::ofstream(target) << "old";
    const std::string reason = std::string(R"({"message":"no )") + kToken + R"( at https://files.example/a?X-Signature=)" + kSecret + R"("})";
    for (const int status : {400, 401, 403, 404, 500, 503}) {
        site.Answers([&](const httplib::Request&, httplib::Response& response) {
            response.status = status;
            response.set_header("X-Error-Code", "GatedRepo");
            response.set_content(reason, "application/json");
        });
        const auto answer = DownloadToFile({site.Url("/x")}, target, Access(), 0);
        CheckOutcome(answer, HttpsOutcome::Refused, "status " + std::to_string(status));
        Check(answer.status == status && answer.error_code == "GatedRepo", "the status and the code are reported");
        Check(Contains(answer.error_body, "https://files.example/a\"}"), "the reason stays readable: " + answer.error_body);
        const auto foreign = DownloadToFile({site.Url("/x")}, target, Access("kaggle.example"), 0);
        CheckOutcome(foreign, HttpsOutcome::Refused, "a refusal by another host");
        Check(foreign.error_body.empty() && foreign.error_code.empty(), "another host's words are not taken over");
    }

    const auto wait_named = [&](const char* header, const char* value) {
        site.Answers([header, value](const httplib::Request&, httplib::Response& response) {
            response.status = 429;
            if (header) response.set_header(header, value);
        });
        const auto answer = DownloadToFile({site.Url("/x")}, target, Access(), 0);
        CheckOutcome(answer, HttpsOutcome::TooManyRequests, "too many requests");
        Check(site.Requests().size() == 1, "it is not tried again here");
        return answer.retry_after_seconds;
    };
    Check(wait_named("Retry-After", "7") == 7, "the wait the server names");
    Check(wait_named("RateLimit", "\"api\";r=0;t=55") == 55, "the wait of a RateLimit header");
    Check(wait_named("Retry-After", "Wed, 30 Dec 2026 10:00:00 GMT") == 0, "a date is not read as seconds");
    Check(wait_named(nullptr, nullptr) == 0, "no wait named");

    // An error in the shape of a file, from the provider itself
    const std::string error = R"({"code":403,"message":"You must accept the rules"})";
    site.Answers([&](const httplib::Request&, httplib::Response& response) { response.set_content(error, "application/json"); });
    const auto answer = DownloadToFile({site.Url("/x")}, target, Access(), 0);
    CheckOutcome(answer, HttpsOutcome::Refused, "an error inside a normal answer");
    Check(answer.status == 403 && answer.error_body == error, "with its own status and words");

    Check(ReadFile(target) == "old", "no refusal touches the file that was there");
    fs::remove(target);
    Check(folder.FirstName().empty(), "no refusal leaves a part: " + folder.FirstName());

    // From a storage host the same bytes are a file
    CheckOutcome(DownloadToFile({site.Url("/x")}, target, Access("kaggle.example"), 0), HttpsOutcome::Ok, "a JSON file from a storage host");
    Check(ReadFile(target) == error, "it is saved as it is");
}

void TestCompressedAnswer(Site& site, const TestFolder& folder) {
    folder.Empty();
    site.Answers([](const httplib::Request&, httplib::Response& response) {
        response.set_header("Content-Encoding", "gzip");
        response.set_content("not the file's bytes", "text/csv");
    });
    CheckOutcome(DownloadToFile({site.Url("/x")}, folder / "file.csv", Access(), 0), HttpsOutcome::Refused, "a compressed answer");
    Check(folder.FirstName().empty(), "it does not become the file");
}

void TestText(Site& site) {
    site.Answers([](const httplib::Request&, httplib::Response& response) {
        response.set_header("Link", "<https://hub.example/list?cursor=abc>; rel=\"next\"");
        response.set_content("[1,2,3]", "application/json");
    });
    auto answer = FetchText({site.Url("/list")}, Access(), 7);
    CheckOutcome(answer, HttpsOutcome::Ok, "a small text");
    Check(answer.text == "[1,2,3]" && Contains(answer.link, "cursor=abc") && answer.status == 200, "the text and its next page");
    Check(!Authorization(site.Requests()[0]).empty(), "a list is asked for with the token");

    answer = FetchText({site.Url("/list")}, Access(), 6);
    CheckOutcome(answer, HttpsOutcome::TooLarge, "a text over the limit");
    Check(answer.text.empty(), "nothing of it is returned");
    CheckOutcome(FetchText({site.Url("/list")}, Access(), 7, [](uint64_t, uint64_t) { return false; }), HttpsOutcome::Cancelled, "a cancelled text");

    site.Answers([](const httplib::Request&, httplib::Response& response) {
        response.status = 404;
        response.set_content(R"({"error":"Repository not found"})", "application/json");
    });
    answer = FetchText({site.Url("/list")}, Access(), 1000);
    CheckOutcome(answer, HttpsOutcome::Refused, "a refused text");
    Check(answer.status == 404 && answer.text.empty() && Contains(answer.error_body, "Repository not found"), "why it was refused");
}

void TestNoServer(const TestFolder& folder) {
    folder.Empty();
    std::string url;
    { url = Site().Url("/x"); }
    CheckOutcome(DownloadToFile({url}, folder / "file.csv", Access(), 0), HttpsOutcome::NotReachable, "no server");
    Check(folder.FirstName().empty(), "nothing is left");
}

// A server whose certificate nobody vouches for gets no request and no token
void TestCertificate(const TestFolder& folder) {
    folder.Empty();
    const std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)> key(EVP_RSA_gen(2048), EVP_PKEY_free);
    const std::unique_ptr<X509, decltype(&X509_free)> certificate(X509_new(), X509_free);
    Check(key && certificate, "a key and a certificate for the test");
    ASN1_INTEGER_set(X509_get_serialNumber(certificate.get()), 1);
    X509_gmtime_adj(X509_getm_notBefore(certificate.get()), -3600);
    X509_gmtime_adj(X509_getm_notAfter(certificate.get()), 3600);
    X509_set_pubkey(certificate.get(), key.get());
    X509_NAME* name = X509_get_subject_name(certificate.get());
    X509_NAME_add_entry_by_txt(name, "CN", MBSTRING_ASC, reinterpret_cast<const unsigned char*>("localhost"), -1, -1, 0);
    X509_set_issuer_name(certificate.get(), name);
    Check(X509_sign(certificate.get(), key.get(), EVP_sha256()) > 0, "the certificate signs itself");

    httplib::SSLServer server(certificate.get(), key.get());
    std::atomic<int> requests{0};
    server.Get(".*", [&](const httplib::Request&, httplib::Response& response) {
        ++requests;
        response.set_content("abc", "text/csv");
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    Check(server.is_valid() && port > 0, "the https test server binds a port");
    std::thread serving([&] { server.listen_after_bind(); });
    server.wait_until_ready();
    const auto answer = DownloadToFile({"https://localhost:" + std::to_string(port) + "/x"}, folder / "file.csv", Access("localhost"), 0);
    CheckOutcome(answer, HttpsOutcome::NotTrusted, "a certificate nobody vouches for");
    server.stop();
    serving.join();
    Check(requests == 0 && folder.FirstName().empty(), "nothing was asked of that server");
}

void TestJsonError() {
    const auto status = [](const char* text) { return JsonErrorStatus(nlohmann::json::parse(text, nullptr, false)).value_or(0); };
    Check(status(R"({"code":429,"message":"slow down"})") == 429, "a code and a message are an error");
    for (const char* text : {R"({"code":200,"message":"fine"})", R"({"code":403})", R"({"message":"x"})", "[]", "x", "{}",
                             R"({"code":"403","message":"x"})", R"({"code":403,"message":1})"})
        Check(status(text) == 0, std::string("not an error: ") + text);
}

}  // namespace

int main() {
    TestJsonError();
    TestHostHeader();
    Site site;
    const TestFolder folder("https_download");
    TestPlainDownload(site, folder);
    TestTokenStaysWithItsHost(site, folder);
    TestKeptConnections(site, folder);
    TestConnectionsThatWent(site);
    TestPost(site, folder);
    TestAddresses(site, folder);
    TestResume(site, folder);
    TestDamagedPart(site, folder);
    TestFailedWrite(site, folder);
    TestPartOfAnotherRequest(site, folder);
    TestTargetInUse(site, folder);
    TestCut(site, folder);
    TestLimits(site, folder);
    TestRefusals(site, folder);
    TestCompressedAnswer(site, folder);
    TestText(site);
    TestNoServer(folder);
    TestCertificate(folder);
    std::cout << "https download: OK\n";
    return 0;
}
