#include "https_download.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "atomic_json_file.h"
#include "backend_pack_path.h"
#include "data_input_presentation.h"
#include "exclusive_file.h"
#include "path_claim.h"
#include "portable_name.h"
#include "sha256_digest.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iterator>
#include <memory>
#include <system_error>
#include <utility>

namespace cyxwiz {

struct HttpsConnections::Lines {
    struct Line {
        std::string origin;
        std::unique_ptr<httplib::Client> client;
        bool used = false;  // it has answered, so it may hold a connection the server has closed since
        std::chrono::steady_clock::time_point last_used{};
    };
    std::vector<Line> last_used_first;
    HttpsConnections::Clock now = std::chrono::steady_clock::now;
};

namespace {

namespace fs = std::filesystem;
using data_input_view::FormatSize;

constexpr int kMaxRedirects = 5;
constexpr size_t kMaxAddressBytes = 8192;
constexpr size_t kMaxErrorBytes = 64 * 1024;  // of a refusal's text
constexpr int kMaxWaitSeconds = 24 * 60 * 60;
constexpr size_t kMostLines = 4;  // a provider's own hosts and its storage
constexpr auto kClosedWithin = std::chrono::seconds(5);
// Between two requests, while a ZIP is unpacked or the provider asked to wait
constexpr auto kLongestIdle = std::chrono::seconds(30);
constexpr size_t kHashBlockBytes = 1024 * 1024;
constexpr uint64_t kNoteEveryBytes = 256 * 1024 * 1024;  // what a crash of the Engine costs at most
constexpr char kUserAgent[] = "CyxWiz-Engine/1.0";

constexpr char kCancelled[] = "The download was cancelled.";
constexpr char kFault[] = "The download stopped because of an unexpected fault.";
constexpr char kWriteFailed[] =
    "The file could not be written. Check the free space on the disk and that the folder can be written to.";
constexpr char kThenGoesOn[] = " Then try again, which goes on from what is already here.";

template <typename Number>
bool ParseNumber(std::string_view text, Number& number) {
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), number);
    return parsed.ec == std::errc() && parsed.ptr == text.data() + text.size();
}

// One web address, taken apart
struct Address {
    bool secure = true;
    std::string host;  // lower case
    int port = 443;
    std::string target;  // the path and query, letter for letter as they are sent

    std::string Origin() const { return (secure ? "https://" : "http://") + host + ":" + std::to_string(port); }
};

bool IsLoopback(const std::string& host) { return host == "127.0.0.1" || host == "localhost"; }

// The path and query with only the bytes escaped that a request line cannot
// hold. What is escaped already stays: a signature covers the exact letters.
std::string SendableTarget(std::string_view target) {
    constexpr char kHex[] = "0123456789ABCDEF";
    constexpr std::string_view kNeverSent = "\"<>\\^`{|}";
    std::string sendable;
    sendable.reserve(target.size());
    for (const char letter : target) {
        const auto byte = static_cast<unsigned char>(letter);
        if (byte > 0x20 && byte < 0x7f && kNeverSent.find(letter) == std::string_view::npos) {
            sendable += letter;
        } else {
            sendable += '%';
            sendable += kHex[byte >> 4];
            sendable += kHex[byte & 0x0f];
        }
    }
    return sendable;
}

// Nothing for an address that is not https with a plain host name (http to
// this computer counts only when it is allowed).
std::optional<Address> ParseAddress(std::string_view text, bool allow_loopback_http) {
    const auto scheme_end = text.find("://");
    if (scheme_end == std::string_view::npos || text.size() > kMaxAddressBytes) return std::nullopt;
    const std::string scheme = AsciiLower(text.substr(0, scheme_end));
    Address address;
    address.secure = scheme == "https";
    if (!address.secure && (scheme != "http" || !allow_loopback_http)) return std::nullopt;
    address.port = address.secure ? 443 : 80;

    const auto rest = text.substr(scheme_end + 3);
    const auto host_end = (std::min)(rest.find_first_of("/?#"), rest.size());
    const auto authority = rest.substr(0, host_end);
    const auto colon = authority.find(':');
    address.host = AsciiLower(authority.substr(0, colon));
    if (colon != std::string_view::npos &&
        (!ParseNumber(authority.substr(colon + 1), address.port) || address.port < 1 || address.port > 65535))
        return std::nullopt;
    // No user name, no bracketed number, no letter outside ASCII
    const auto plain = [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '-'; };
    if (address.host.empty() || !std::all_of(address.host.begin(), address.host.end(), plain)) return std::nullopt;
    if (!address.secure && !IsLoopback(address.host)) return std::nullopt;

    const auto target = rest.substr(host_end);
    address.target = SendableTarget(target.substr(0, target.find('#')));
    if (address.target.empty() || address.target.front() != '/') address.target.insert(0, 1, '/');
    return address;
}

// Where a redirect leads. Never from https down to http.
std::optional<Address> FollowRedirect(const Address& from, const std::string& location, bool allow_loopback_http) {
    std::optional<Address> to;
    const auto scheme_end = location.find("://");
    if (location.starts_with("//")) {
        to = ParseAddress((from.secure ? "https:" : "http:") + location, allow_loopback_http);
    } else if (scheme_end != std::string::npos && location.find_first_of("/?#") > scheme_end) {
        to = ParseAddress(location, allow_loopback_http);
    } else if (!location.empty()) {
        to = from;
        const std::string target = location.substr(0, location.find('#'));
        const std::string path = from.target.substr(0, from.target.find('?'));
        if (location.front() == '/') to->target = SendableTarget(target);
        else if (location.front() == '?') to->target = SendableTarget(path + target);
        else to->target = SendableTarget(path.substr(0, path.rfind('/') + 1) + target);
    }
    if (to && from.secure && !to->secure) return std::nullopt;
    return to;
}

// Whether the token may go there: one of the provider's own hosts, by its
// exact name. Asked again for every address of a chain of redirects.
bool IsOwnHost(const Address& address, const HttpsAccess& access) {
    if (address.secure && address.port != 443) return false;
    return std::find(access.token_hosts.begin(), access.token_hosts.end(), address.host) != access.token_hosts.end();
}

bool IsRedirect(int status) {
    return status == 301 || status == 302 || status == 303 || status == 307 || status == 308;
}

// Sets why it ended; false, for a callback to return
bool Stop(HttpsAnswer& answer, HttpsOutcome outcome, std::string message) {
    answer.outcome = outcome;
    answer.message = std::move(message);
    return false;
}

// Without the token and without the query of any address in it
std::string WithoutSecrets(std::string text, std::string_view token) {
    constexpr std::string_view kHidden = "***";
    if (!token.empty()) {
        for (size_t at = text.find(token); at != std::string::npos; at = text.find(token, at + kHidden.size()))
            text.replace(at, token.size(), kHidden);
    }
    for (size_t at = text.find("://"); at != std::string::npos; at = text.find("://", at + 1)) {
        const auto end = (std::min)(text.find_first_of(" \t\r\n\"'<>", at), text.size());
        const auto query = text.find('?', at);
        if (query < end) text.erase(query, end - query);
    }
    return text;
}

// The wait a 429 names: Retry-After in seconds, or the seconds left in a
// RateLimit header ("name";r=0;t=55). 0 when neither does.
int WaitSeconds(const httplib::Response& response) {
    std::string named = response.get_header_value("Retry-After");
    if (named.empty()) {
        const auto limit = response.get_header_value("RateLimit");
        const auto at = limit.find(";t=");
        if (at != std::string::npos) named = limit.substr(at + 3);
    }
    int seconds = 0;
    const auto parsed = std::from_chars(named.data(), named.data() + named.size(), seconds);
    return parsed.ec == std::errc() ? std::clamp(seconds, 0, kMaxWaitSeconds) : 0;
}

void SetRefusal(HttpsAnswer& answer, const std::string& host, int status, bool with_token) {
    answer.status = status;
    if (status == 429) {
        Stop(answer, HttpsOutcome::TooManyRequests,
             host + " has had too many requests. Wait " +
                 (answer.retry_after_seconds > 0 ? std::to_string(answer.retry_after_seconds) + " seconds" : "a while") +
                 ", then try again.");
        return;
    }
    std::string message;
    if (status == 401) message = host + (with_token ? " did not accept the token." : " asks for a token.");
    else if (status == 403) message = host + " does not allow this download.";
    else if (status == 404) message = host + " does not have what was asked for.";
    else if (status >= 500) message = host + " has a problem of its own (error " + std::to_string(status) + "). Try again later.";
    else message = host + " refused the request (answer " + std::to_string(status) + ").";
    Stop(answer, HttpsOutcome::Refused, std::move(message));
}

// No answer came at all
void SetUnreached(HttpsAnswer& answer, const std::string& host, httplib::Error error) {
    switch (error) {
        case httplib::Error::SSLServerVerification:
        case httplib::Error::SSLServerHostnameVerification:
        case httplib::Error::SSLLoadingCerts:
            Stop(answer, HttpsOutcome::NotTrusted,
                 "The certificate of " + host +
                     " could not be checked, so nothing was sent. Check this computer's date and time, and whether a "
                     "firewall or proxy stands in between.");
            break;
        case httplib::Error::Read:
        case httplib::Error::Write:
            Stop(answer, HttpsOutcome::Interrupted, host + " did not answer. Try again.");
            break;
        default:
            Stop(answer, HttpsOutcome::NotReachable,
                 host + " could not be reached. Check the internet connection and try again.");
            break;
    }
}

// Asked for without compression; a server that compresses all the same sends
// other bytes than the file's.
bool IsUncompressed(const httplib::Response& response) {
    const auto encoding = AsciiLower(response.get_header_value("Content-Encoding"));
    return encoding.empty() || encoding == "identity";
}

uint64_t AnnouncedBytes(const httplib::Response& response) {
    uint64_t bytes = 0;
    if (response.has_header("Transfer-Encoding") || !ParseNumber(response.get_header_value("Content-Length"), bytes))
        return 0;
    return bytes;
}

// What becomes of the answer that carries the data (200 or 206). `begin` and
// `data` return false to stop, after Stop said why.
struct Receiver {
    std::function<bool(const httplib::Response&, const Address&, bool own_host)> begin;
    std::function<bool(const char*, size_t)> data;
    std::function<bool()> go_on;
};

using Line = HttpsConnections::Lines::Line;

// The line to `origin`, which is the scheme, host and port: the one that is
// open already, or a new one
Line& LineTo(const std::string& origin, HttpsConnections::Lines& lines) {
    auto& all = lines.last_used_first;
    auto line = std::find_if(all.begin(), all.end(), [&origin](const Line& one) { return one.origin == origin; });
    // A firewall can drop an idle connection and tell nobody: a request on it
    // would wait the whole read timeout for an answer
    if (line != all.end() && lines.now() - line->last_used > kLongestIdle) {
        all.erase(line);
        line = all.end();
    }
    if (line == all.end()) {
        if (all.size() == kMostLines) all.pop_back();
        all.push_back({origin, std::make_unique<httplib::Client>(origin)});
        line = std::prev(all.end());
        auto& client = *line->client;
        client.enable_server_certificate_verification(true);
        client.enable_server_hostname_verification(true);
        client.set_follow_location(false);  // by hand in RunRequest: the token must not go along
        client.set_decompress(false);
        // The headers and a request's text are two writes: without this the
        // second one waits on a kept connection
        client.set_tcp_nodelay(true);
    }
    std::rotate(all.begin(), line, std::next(line));
    return all.front();
}

// Writes the headers of one request on a client that others use after it. The
// writer sees the token, so it goes when the request ends.
class HeaderWriter {
public:
    template <typename Writer>
    HeaderWriter(httplib::Client& client, Writer writer) : client_(client) {
        client_.set_header_writer(std::move(writer));
    }
    ~HeaderWriter() { client_.set_header_writer(httplib::detail::write_headers); }
    HeaderWriter(const HeaderWriter&) = delete;
    HeaderWriter& operator=(const HeaderWriter&) = delete;

private:
    httplib::Client& client_;
};

// Sends the request, follows its redirects and hands the data to `receiver`.
// `answer` is Ok when all of it arrived.
void RunRequest(const HttpsRequest& request, const HttpsAccess& access, const httplib::Headers& extra_headers,
                const Receiver& receiver, HttpsConnections* connections, HttpsAnswer& answer) {
    HttpsConnections::Lines own;  // when none are kept: closed when this ends
    auto& lines = connections ? connections->Open() : own;
    answer.outcome = HttpsOutcome::Ok;
    auto address = ParseAddress(request.url, access.allow_loopback_http);
    if (!address) {
        Stop(answer, HttpsOutcome::BadRequest, "This address cannot be used: it has to be a plain https:// address.");
        return;
    }
    if (!std::all_of(access.token.begin(), access.token.end(), [](char c) { return c > ' ' && c <= '~'; })) {
        Stop(answer, HttpsOutcome::BadRequest,
             "The saved token has letters that no token has. Copy it from the provider's page and save it again.");
        return;
    }

    bool post = !request.json_body.empty();
    for (int redirects = 0;; ++redirects) {
        if (!receiver.go_on()) {
            Stop(answer, HttpsOutcome::Cancelled, kCancelled);
            return;
        }
        const bool own_host = IsOwnHost(*address, access);
        const bool with_token = own_host && !access.token.empty();

        httplib::Request http;
        http.method = post ? "POST" : "GET";
        http.path = address->target;
        http.headers = extra_headers;
        http.set_header("Host", HostHeader(address->host, address->port, address->secure));
        http.set_header("Accept-Encoding", "identity");
        http.set_header("User-Agent", kUserAgent);
        if (post) {
            http.set_header("Content-Type", "application/json");
            http.body = request.json_body;
        }

        auto& line = LineTo(address->Origin(), lines);
        auto& client = *line.client;
        client.set_keep_alive(connections != nullptr);
        client.set_connection_timeout(access.connect_timeout_seconds);
        client.set_read_timeout(access.read_timeout_seconds);
        client.set_write_timeout(access.read_timeout_seconds);
        // httplib takes a query apart, sorts it and escapes it anew. A signed
        // address has to arrive letter for letter, so its request line, the
        // only thing in the buffer when the headers are written, is replaced.
        //
        // The token is written here too and never set as a header: httplib
        // copies its headers several times, into memory that nobody
        // overwrites. The buffer gets its full size first, so that it leaves
        // no copy behind by growing. It is httplib's own and gone before
        // send() returns: that one copy cannot be overwritten from here.
        const std::string request_line = http.method + " " + address->target + " HTTP/1.1\r\n";
        const auto token = with_token ? access.token : std::string_view();
        const HeaderWriter writer(client, [request_line, token](httplib::Stream& stream, httplib::Headers& headers) {
            constexpr std::string_view kBearer = "Authorization: Bearer ";
            if (auto* buffered = dynamic_cast<httplib::detail::BufferStream*>(&stream)) {
                size_t size = request_line.size() + kBearer.size() + token.size() + 4;
                for (const auto& [name, value] : headers) size += name.size() + value.size() + 4;
                auto& buffer = const_cast<std::string&>(buffered->get_buffer());
                buffer = request_line;
                buffer.reserve(size);
            }
            if (!token.empty()) {
                stream.write(kBearer.data(), kBearer.size());
                stream.write(token.data(), token.size());
                stream.write("\r\n", 2);
            }
            return httplib::detail::write_headers(stream, headers);
        });

        int status = 0;
        std::string location;
        std::string error_body;
        const auto carries_data = [&status] { return status == 200 || status == 206; };
        http.response_handler = [&](const httplib::Response& response) {
            status = response.status;
            if (carries_data()) return receiver.begin(response, *address, own_host);
            if (IsRedirect(status)) {
                location = response.get_header_value("Location");
                // Its own text says nothing. A short one is read past all the
                // same, which leaves the connection open for the next request.
                return connections && response.has_header("Content-Length") && !response.has_header("Transfer-Encoding") &&
                       AnnouncedBytes(response) <= kMaxErrorBytes;
            }
            answer.error_code = response.get_header_value("X-Error-Code");
            answer.retry_after_seconds = status == 429 ? WaitSeconds(response) : 0;
            return own_host;
        };
        http.content_receiver = [&](const char* data, size_t size, size_t, size_t) {
            if (carries_data()) return receiver.data(data, size);
            if (IsRedirect(status)) return true;
            error_body.append(data, (std::min)(size, kMaxErrorBytes - error_body.size()));
            return error_body.size() < kMaxErrorBytes;
        };
        const auto sent = std::chrono::steady_clock::now();
        auto result = client.send(http);
        // A server may close a kept connection in the moment it is used again.
        // Nothing of an answer came then, and what is asked for here changes
        // nothing on the server, so it is asked for once more on a new one.
        const bool closed = result.error() == httplib::Error::Read || result.error() == httplib::Error::Write;
        if (line.used && status == 0 && closed && std::chrono::steady_clock::now() - sent < kClosedWithin)
            result = client.send(http);
        if (result) status = result->status;
        line.used = status != 0;
        line.last_used = lines.now();
        answer.status = status;

        if (answer.outcome != HttpsOutcome::Ok) return;  // the receiver stopped it
        if (carries_data()) {
            if (!result)
                Stop(answer, HttpsOutcome::Interrupted,
                     "The connection to " + address->host + " was cut before everything had arrived. Try again.");
            return;
        }
        if (status == 0) {
            SetUnreached(answer, address->host, result.error());
            return;
        }
        if (!IsRedirect(status)) {
            if (own_host) {
                answer.error_code = WithoutSecrets(std::move(answer.error_code), access.token);
                answer.error_body = WithoutSecrets(std::move(error_body), access.token);
            } else {
                answer.error_code.clear();
            }
            SetRefusal(answer, address->host, status, with_token);
            return;
        }
        if (redirects == kMaxRedirects) {
            Stop(answer, HttpsOutcome::TooManyRedirects,
                 address->host + " sends the request from one address to the next without an end.");
            return;
        }
        auto next = FollowRedirect(*address, location, access.allow_loopback_http);
        if (!next) {
            Stop(answer, HttpsOutcome::Refused, address->host + " sends the download to an address that is not safe to use.");
            return;
        }
        if (status == 301 || status == 302 || status == 303) post = false;
        address = std::move(next);
    }
}

struct ByteRange {
    uint64_t first = 0;
    uint64_t total = 0;  // 0: not named
};

// "bytes 500-999/1000"
std::optional<ByteRange> ParseContentRange(std::string_view text) {
    constexpr std::string_view kUnit = "bytes ";
    if (!text.starts_with(kUnit)) return std::nullopt;
    text.remove_prefix(kUnit.size());
    const auto dash = text.find('-');
    const auto slash = text.find('/');
    if (dash == std::string_view::npos || slash == std::string_view::npos || slash < dash) return std::nullopt;
    ByteRange range;
    if (!ParseNumber(text.substr(0, dash), range.first)) return std::nullopt;
    const auto total = text.substr(slash + 1);
    if (total != "*" && !ParseNumber(total, range.total)) return std::nullopt;
    return range;
}

// What goes into a header is written there as it is: a line break would begin
// another header
bool FitsHeader(const std::string& value) {
    return std::all_of(value.begin(), value.end(), [](char c) { return c >= ' ' && c <= '~'; });
}

// What names this version of the file, for If-Range: the ETag unless it is a
// weak one, else the time of the last change. It goes back into a header, so
// only plain letters count (httplib unescapes what it reads).
std::string Validator(const httplib::Response& response) {
    const auto tag = response.get_header_value("ETag");
    const auto validator = !tag.empty() && !tag.starts_with("W/") ? tag : response.get_header_value("Last-Modified");
    return FitsHeader(validator) ? validator : std::string();
}

fs::path PartOf(const fs::path& target) { return fs::path(target) += kPartEnding; }
fs::path NoteOf(const fs::path& target) { return fs::path(target) += kPartNoteEnding; }

void DeletePart(const fs::path& target) {
    std::error_code ignored;
    fs::remove(PartOf(target), ignored);
    fs::remove(NoteOf(target), ignored);
}

class FileDownload {
public:
    FileDownload(const HttpsRequest& request, const fs::path& target, const HttpsAccess& access, uint64_t max_bytes,
                 const HttpsProgress& progress, HttpsConnections* connections, HttpsFileAnswer& answer)
        : request_(request), access_(access), max_bytes_(max_bytes), progress_(progress), connections_(connections),
          answer_(answer), target_(target), part_(PartOf(target)), note_(NoteOf(target)) {}

    void Run() {
        std::error_code error;
        fs::create_directories(target_.parent_path(), error);
        if (error) {
            Stop(answer_, HttpsOutcome::FileError, "The folder for the download could not be made.");
            return;
        }
        if (!ReadEarlierPart()) {
            Stop(answer_, HttpsOutcome::Cancelled, kCancelled);
            return;
        }
        Attempt();
        // The server has another version by now, or ignores what was asked
        if (start_again_ || (answer_.status == 416 && done_ > 0)) {
            start_again_ = false;
            RemovePart();
            answer_ = HttpsFileAnswer{};
            Attempt();
        }
        if (already_here_) {
            answer_ = HttpsFileAnswer{};
            answer_.outcome = HttpsOutcome::Ok;
            answer_.status = 200;
            answer_.resumed_from = done_;
        }
        if (answer_.Ok()) Publish();
        // A part of something else stays as it was
        if (answer_.Ok() || waits_for_target_ || !ours_) return;
        // After a failed write only what was noted before is sure to be there
        const bool keeps = write_failed_ ? can_go_on_ && noted_ > 0 : NotePart();
        if (!keeps) RemovePart();
        else if (write_failed_ && answer_.outcome == HttpsOutcome::FileError) answer_.message += kThenGoesOn;
    }

private:
    bool GoOn() const { return !progress_ || progress_(done_, total_); }
    // Every byte came with an earlier call
    bool HasAll() const { return done_ > 0 && done_ == total_; }

    void Attempt() {
        httplib::Headers headers;
        if (done_ > 0 && !HasAll()) {
            headers.emplace("Range", "bytes=" + std::to_string(done_) + "-");
            headers.emplace("If-Range", validator_);
        }
        Receiver receiver;
        receiver.begin = [this](const httplib::Response& response, const Address& from, bool own_host) {
            return Begin(response, from, own_host);
        };
        receiver.data = [this](const char* data, size_t size) { return Take(data, size); };
        receiver.go_on = [this] { return GoOn(); };
        RunRequest(request_, access_, headers, receiver, connections_, answer_);
        if (answer_.Ok() && !file_.is_open()) Open();  // not a byte came: an empty file is a file
        if (file_.is_open()) {
            file_.close();
            write_failed_ = write_failed_ || file_.fail();
            if (write_failed_ && answer_.Ok()) WriteFailed();
        }
    }

    // Always false, for a callback to return
    bool WriteFailed() {
        write_failed_ = true;
        return Stop(answer_, HttpsOutcome::FileError, kWriteFailed);
    }

    bool Begin(const httplib::Response& response, const Address& from, bool own_host) {
        if (!IsUncompressed(response))
            return Stop(answer_, HttpsOutcome::Refused, from.host + " sent the file compressed, which was not asked for.");
        host_ = from.host;
        may_be_error_ = own_host && AsciiLower(response.get_header_value("Content-Type")).starts_with("application/json");
        if (response.status == 206) {
            if (done_ == 0)
                return Stop(answer_, HttpsOutcome::Refused, from.host + " sent only a piece of the file.");
            const auto range = ParseContentRange(response.get_header_value("Content-Range"));
            const auto validator = Validator(response);
            const bool same = range && range->first == done_ && (validator.empty() || validator == validator_) &&
                              (range->total == 0 || total_ == 0 || range->total == total_);
            if (!same) {
                start_again_ = true;
                return false;
            }
            if (range->total > 0) total_ = range->total;
            answer_.resumed_from = done_;
        } else {
            const auto validator = Validator(response);
            const auto announced = AnnouncedBytes(response);
            if (HasAll() && validator == validator_ && (announced == 0 || announced == total_)) {
                already_here_ = Fits();
                return false;  // the same bytes once more
            }
            // Of a version the server no longer has. Any other part stays until
            // the first byte that takes its place is here (Open).
            if (ours_ && validator != validator_) RemovePart();
            ours_ = false;
            done_ = 0;
            noted_ = 0;
            total_ = announced;
            validator_ = validator;
            can_go_on_ = !validator_.empty();
            hasher_ = std::make_unique<Sha256Hasher>();
        }
        return Fits();
    }

    // Goes on in our part, or puts a new one in the place of what is there
    bool Open() {
        std::error_code error;
        if (!ours_) {
            fs::remove(part_, error);
            if (!error) fs::remove(note_, error);  // never beside bytes it does not speak of
        }
        if (!error) file_.open(part_, std::ios::binary | (ours_ ? std::ios::app : std::ios::trunc));
        if (!file_.is_open()) return WriteFailed();
        ours_ = true;
        next_note_ = done_ + kNoteEveryBytes;
        return true;
    }

    bool Fits() {
        if (max_bytes_ > 0 && total_ > max_bytes_)
            return Stop(answer_, HttpsOutcome::TooLarge,
                        "The file is " + FormatSize(total_) + ", more than the limit of " + FormatSize(max_bytes_) + ".");
        std::error_code error;
        const auto disk = fs::space(target_.parent_path(), error);
        const uint64_t needed = total_ > done_ ? total_ - done_ : 0;
        if (error || disk.available >= needed) return true;
        uint64_t room = disk.available;
        if (!ours_) {  // a part that will make way
            const auto old = fs::file_size(part_, error);
            if (!error) room += old;
        }
        return room >= needed ||
               Stop(answer_, HttpsOutcome::NoDiskSpace,
                    "The download needs " + FormatSize(needed) + " and the disk has " + FormatSize(room) + " free.");
    }

    bool Take(const char* data, size_t size) {
        if (max_bytes_ > 0 && done_ + size > max_bytes_)
            return Stop(answer_, HttpsOutcome::TooLarge,
                        "The file is larger than the limit of " + FormatSize(max_bytes_) + ".");
        if (!file_.is_open() && !Open()) return false;
        std::string error;
        if (!hasher_->Update({data, size}, error)) return Stop(answer_, HttpsOutcome::FileError, kFault);
        if (!file_.write(data, static_cast<std::streamsize>(size))) return WriteFailed();
        done_ += size;
        if (done_ >= next_note_) {
            next_note_ = done_ + kNoteEveryBytes;
            if (!file_.flush()) return WriteFailed();
            NotePart();
        }
        return GoOn() || Stop(answer_, HttpsOutcome::Cancelled, kCancelled);
    }

    void StopAsCut() { Stop(answer_, HttpsOutcome::Interrupted, host_ + " did not send the whole file. Try again."); }

    void Publish() {
        // A server may answer the rest of a file with less than the rest
        if (total_ > 0 && done_ != total_) {
            can_go_on_ = can_go_on_ && done_ < total_;
            StopAsCut();
            return;
        }
        std::error_code error;
        std::string digest;
        std::string digest_error;
        if (fs::file_size(part_, error) != done_ || error || !hasher_->Finish(digest, digest_error)) {
            WriteFailed();
            return;
        }
        if (IsErrorAnswer()) return;
        if (total_ == 0 && request_.is_whole && !request_.is_whole(part_, done_)) {
            StopAsCut();
            return;
        }
        if (!core::FlushToDisk(part_)) {
            WriteFailed();
            return;
        }
        if (!ReplaceFileWithRetry(part_, target_)) {
            if (total_ == 0) {  // it is known now, and the note has to say it
                total_ = done_;
                noted_ = 0;
            }
            waits_for_target_ = NotePart();
            Stop(answer_, HttpsOutcome::FileError,
                 std::string("The download is finished, but the file of that name is in use by another program and could "
                             "not be replaced. Close it there and try again") +
                     (waits_for_target_ ? ", which goes on from what is already here." : "."));
            return;
        }
        fs::remove(note_, error);
        answer_.bytes = done_;
        answer_.sha256 = std::move(digest);
    }

    // A provider can report an error as a normal answer; it must not become
    // the file.
    bool IsErrorAnswer() {
        if (!may_be_error_ || done_ > kMaxErrorBytes) return false;
        std::string text(static_cast<size_t>(done_), '\0');
        std::ifstream file(part_, std::ios::binary);
        if (!file.read(text.data(), static_cast<std::streamsize>(text.size()))) return false;
        const auto status = JsonErrorStatus(nlohmann::json::parse(text, nullptr, false));
        if (!status) return false;
        answer_.error_body = WithoutSecrets(std::move(text), access_.token);
        SetRefusal(answer_, host_, *status, !access_.token.empty());
        can_go_on_ = false;
        return true;
    }

    // The request this part belongs to. Only its digest is kept: an address
    // can carry more than a file should.
    std::string RequestDigest() const {
        Sha256Hasher hasher;
        std::string digest;
        std::string error;
        if (!hasher.Update(request_.url + "\n" + request_.json_body, error) || !hasher.Finish(digest, error)) return {};
        return digest;
    }

    // Puts the part on the disk, then notes how much of it is there. False:
    // there is nothing a later call could go on from.
    bool NotePart() {
        const auto digest = can_go_on_ ? RequestDigest() : std::string();
        if (noted_ != done_ && !digest.empty() && core::FlushToDisk(part_) &&
            WriteJsonFileAtomically(note_, {{"request", digest}, {"validator", validator_}, {"bytes", total_}, {"kept", done_}}))
            noted_ = done_;
        return can_go_on_ && noted_ > 0;  // an older note stands when the new one failed
    }

    // Finds what an earlier try left and hashes it. False: cancelled.
    bool ReadEarlierPart() {
        std::error_code error;
        const uint64_t size = fs::file_size(part_, error);
        if (error || size == 0) return true;
        uint64_t total = 0;
        uint64_t kept = 0;
        try {
            const auto note = ReadJsonFileWithRetry(note_);
            if (!note || note->at("request").get<std::string>() != RequestDigest()) return true;
            validator_ = note->at("validator").get<std::string>();
            total = note->at("bytes").get<uint64_t>();
            kept = note->at("kept").get<uint64_t>();
        } catch (const nlohmann::json::exception&) {
            return true;  // a damaged note: start from nothing
        }
        // Anyone can have changed the note
        if (validator_.empty() || !FitsHeader(validator_) || kept == 0 || kept > size) return true;
        // Only what was noted is sure to be on the disk
        if (size > kept) fs::resize_file(part_, kept, error);
        if (error) return true;

        auto hasher = std::make_unique<Sha256Hasher>();
        std::ifstream file(part_, std::ios::binary);
        std::vector<char> block(kHashBlockBytes);
        uint64_t hashed = 0;
        while (hashed < kept) {
            file.read(block.data(), static_cast<std::streamsize>((std::min<uint64_t>)(block.size(), kept - hashed)));
            const auto count = static_cast<size_t>(file.gcount());
            std::string digest_error;
            if (count == 0 || !hasher->Update({block.data(), count}, digest_error)) return true;
            hashed += count;
            if (progress_ && !progress_(hashed, total)) return false;
        }
        hasher_ = std::move(hasher);
        done_ = kept;
        noted_ = kept;
        total_ = total;
        can_go_on_ = true;
        ours_ = true;
        return true;
    }

    // For a part of our own that nothing can go on from
    void RemovePart() {
        DeletePart(target_);
        ours_ = false;
        can_go_on_ = false;
        done_ = 0;
        total_ = 0;
        noted_ = 0;
    }

    const HttpsRequest& request_;
    const HttpsAccess& access_;
    const uint64_t max_bytes_;
    const HttpsProgress& progress_;
    HttpsConnections* const connections_;  // may be none
    HttpsFileAnswer& answer_;
    const fs::path target_;
    const fs::path part_;  // the bytes so far
    const fs::path note_;  // which request and version they belong to, and how many are sure to be on the disk

    std::ofstream file_;
    std::unique_ptr<Sha256Hasher> hasher_;  // of the bytes so far
    uint64_t done_ = 0;
    uint64_t total_ = 0;  // 0: not known
    uint64_t noted_ = 0;  // the bytes our note speaks of; 0: there is none
    uint64_t next_note_ = 0;
    std::string validator_;
    std::string host_;
    bool ours_ = false;          // the part on the disk holds the bytes so far; else it is of something else, or there is none
    bool write_failed_ = false;  // the part may hold less than done_
    bool can_go_on_ = false;     // the server names a version, so a later call can add to the part
    bool start_again_ = false;
    bool already_here_ = false;  // the server still has the version the finished part is of
    bool waits_for_target_ = false;
    bool may_be_error_ = false;
};

}  // namespace

HttpsConnections::HttpsConnections() : lines_(std::make_unique<Lines>()) {}
HttpsConnections::HttpsConnections(Clock clock) : HttpsConnections() { lines_->now = std::move(clock); }
HttpsConnections::~HttpsConnections() = default;

std::string HostHeader(std::string_view host, int port, bool secure) {
    std::string header(host);
    if (port != (secure ? 443 : 80)) header += ":" + std::to_string(port);
    return header;
}

std::optional<int> JsonErrorStatus(const nlohmann::json& answer) {
    if (!answer.is_object()) return std::nullopt;
    const auto code = answer.find("code");
    const auto message = answer.find("message");
    if (code == answer.end() || !code->is_number_integer() || message == answer.end() || !message->is_string())
        return std::nullopt;
    const auto status = code->get<int64_t>();
    if (status < 400 || status > 599) return std::nullopt;
    return static_cast<int>(status);
}

HttpsTextAnswer FetchText(const HttpsRequest& request, const HttpsAccess& access, uint64_t max_bytes,
                          const HttpsProgress& progress, HttpsConnections* connections) {
    HttpsTextAnswer answer;
    try {
        uint64_t total = 0;
        const auto go_on = [&] { return !progress || progress(answer.text.size(), total); };
        const auto too_large = [&] {
            return Stop(answer, HttpsOutcome::TooLarge, "The answer is larger than " + FormatSize(max_bytes) + ".");
        };
        Receiver receiver;
        receiver.begin = [&](const httplib::Response& response, const Address& from, bool) {
            if (response.status != 200 || !IsUncompressed(response))
                return Stop(answer, HttpsOutcome::Refused, from.host + " sent an answer the Engine cannot read.");
            total = AnnouncedBytes(response);
            if (total > max_bytes) return too_large();
            answer.link = response.get_header_value("Link");
            return true;
        };
        receiver.data = [&](const char* data, size_t size) {
            if (answer.text.size() + size > max_bytes) return too_large();
            answer.text.append(data, size);
            return go_on() || Stop(answer, HttpsOutcome::Cancelled, kCancelled);
        };
        receiver.go_on = go_on;
        RunRequest(request, access, {}, receiver, connections, answer);
    } catch (...) {
        Stop(answer, HttpsOutcome::Interrupted, kFault);
    }
    if (!answer.Ok()) {
        answer.text.clear();
        answer.link.clear();
    }
    return answer;
}

HttpsFileAnswer DownloadToFile(const HttpsRequest& request, const fs::path& target, const HttpsAccess& access,
                               uint64_t max_bytes, const HttpsProgress& progress, HttpsConnections* connections) {
    HttpsFileAnswer answer;
    try {
        const auto full_target = runtime::BackendPackIoPath(fs::absolute(target));
        const PathClaim claim(full_target);
        if (target.filename().empty() || fs::is_directory(full_target)) {
            Stop(answer, HttpsOutcome::FileError, "The place for the download is a folder, not a file.");
        } else if (!claim.Taken()) {
            Stop(answer, HttpsOutcome::FileError, "This file is being downloaded already.");
        } else {
            FileDownload(request, full_target, access, max_bytes, progress, connections, answer).Run();
        }
    } catch (...) {
        Stop(answer, HttpsOutcome::FileError, kFault);
    }
    return answer;
}

void DiscardPart(const fs::path& target) {
    try {
        const auto full_target = runtime::BackendPackIoPath(fs::absolute(target));
        const PathClaim claim(full_target);
        if (claim.Taken()) DeletePart(full_target);
    } catch (...) {
        // It stays, and the next download of this file replaces it
    }
}

uint64_t PartBytes(const fs::path& target) {
    std::error_code error;
    const auto bytes = fs::file_size(PartOf(runtime::BackendPackIoPath(fs::absolute(target))), error);
    return error ? 0 : bytes;
}

}  // namespace cyxwiz
