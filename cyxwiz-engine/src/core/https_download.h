#pragma once
// One address downloaded into a file, or a small text answer read into memory
// (TOFIX268 slice 268.2). It knows no provider: the caller says which hosts
// are the provider's own, and only those ever get the token. Certificates are
// always checked against the system's. Nothing here writes a log line, and no
// message carries the token or the query of an address, where a storage host
// puts its signature.
//
// Both calls block, so run them off the GUI thread; they do not throw.

#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

struct HttpsRequest {
    std::string url;
    std::string json_body = {};  // "" asks with GET; otherwise POST with this JSON
};

struct HttpsAccess {
    // Sent only to a host of token_hosts, the exact name, over https on its
    // usual port. It points into the caller's Secret. "" sends none.
    std::string_view token;
    std::vector<std::string> token_hosts;  // lower case
    // Tests only: plain http, to this computer alone
    bool allow_loopback_http = false;
    int connect_timeout_seconds = 15;
    int read_timeout_seconds = 60;  // without a byte arriving
};

// Bytes so far and in all (0: the server did not say). Called on the calling
// thread, before each connection and as data arrives; false cancels.
using HttpsProgress = std::function<bool(uint64_t done, uint64_t total)>;

enum class HttpsOutcome {
    Ok,
    BadRequest,        // the address or the token cannot be sent; nothing was
    NotReachable,
    NotTrusted,        // the certificate could not be checked
    Interrupted,       // the answer did not come, or was cut short
    Refused,           // `status` says how
    TooManyRequests,   // `retry_after_seconds`; nothing is tried again here
    TooManyRedirects,
    TooLarge,
    NoDiskSpace,
    Cancelled,
    FileError,
};

struct HttpsAnswer {
    HttpsOutcome outcome = HttpsOutcome::Interrupted;
    int status = 0;                // the last answer's HTTP status; 0 when none came
    std::string message;           // what went wrong, in plain words
    int retry_after_seconds = 0;   // TooManyRequests: 0 when the server named no wait
    // Refused by one of token_hosts: the X-Error-Code header and the start of
    // the answer's text, for the caller to find the reason in. Not for display.
    std::string error_code;
    std::string error_body;

    bool Ok() const { return outcome == HttpsOutcome::Ok; }
};

struct HttpsTextAnswer : HttpsAnswer {
    std::string text;
    std::string link;  // the Link header, which names a list's next page
};

struct HttpsFileAnswer : HttpsAnswer {
    uint64_t bytes = 0;
    std::string sha256;
    // The size the server announced, 0 when it did not. Without one, a server
    // that stops early cannot be told from the end of the file: compare
    // `bytes` with a size known from elsewhere.
    uint64_t announced_bytes = 0;
    uint64_t resumed_from = 0;  // bytes an earlier, unfinished try had left
};

// Reads the answer into memory. More than max_bytes is TooLarge.
HttpsTextAnswer FetchText(const HttpsRequest& request, const HttpsAccess& access, uint64_t max_bytes,
                          const HttpsProgress& progress = {});

// Writes the answer to `target`, whose folder is made when missing. The bytes
// go to "<target>.cyxpart" and take the target's name only when all arrived
// and are on the disk, so a file under that name is always whole, also after a
// power cut. A cancelled or cut download keeps its part, when the server names
// a version to check it by, and the next call for the same request goes on
// from there. One that could not be written to its end (FileError: the disk is
// full) keeps what was sure to be on the disk by then. A finished one keeps it
// too when the target cannot be replaced (FileError: it is open in another
// program); the next call then only gives it its name. A part that another
// request left stays until the first byte of this one is here. More than
// max_bytes is TooLarge (0: no limit).
HttpsFileAnswer DownloadToFile(const HttpsRequest& request, const std::filesystem::path& target,
                               const HttpsAccess& access, uint64_t max_bytes, const HttpsProgress& progress = {});

// The Host header for an address: the host alone on the usual port of https
// (`secure`) or http, else "host:port". Storage hosts sign it.
std::string HostHeader(std::string_view host, int port, bool secure);

// The status of an error that came as a normal answer: {"code": 403,
// "message": "..."}. Nothing when `answer` is not one.
std::optional<int> JsonErrorStatus(const nlohmann::json& answer);

}  // namespace cyxwiz
