// local_http.h - what the Engine's and the server node's HTTP servers share: they answer
// the programs of this computer, on a port of their own
#pragma once

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz::local_http {

// JSON whose numbers have the digits that a float32 needs: 0.1, and not 0.10000000149011612.
// Read back as float32 each is the number it was. By way of a double too, but for one:
// 7.038531e-26 comes out one step beside it.
using FloatJson = nlohmann::basic_json<std::map, std::vector, std::string, bool, std::int64_t, std::uint64_t, float>;

// "localhost" of "localhost:8082", "[::1]" of "[::1]:8082"
inline std::string HostOf(const std::string& address) {
    const bool brackets = !address.empty() && address.front() == '[';
    const auto end = address.find(brackets ? ']' : ':');
    return address.substr(0, brackets && end != std::string::npos ? end + 1 : end);
}

inline bool NamesThisMachine(const std::string& host) {
    return host == "localhost" || host == "127.0.0.1" || host == "[::1]";
}

// A page in this computer's browser is no program of its owner: another website must
// not reach the models through it, neither openly nor under a name that leads here.
inline bool FromAWebsite(const httplib::Request& req, bool only_this_machine) {
    if (only_this_machine && !NamesThisMachine(HostOf(req.get_header_value("Host")))) return true;
    return req.has_header("Origin");  // only a page says that; a server here has none
}

// Whether this machine has ::1. "localhost" is 127.0.0.1 and ::1: with a server on one
// alone, a program on Windows waits two seconds before each request, or asks another
// program that listens on the other.
inline bool HasIPv6() {
    const socket_t socket = ::socket(AF_INET6, SOCK_STREAM, 0);
    if (socket == INVALID_SOCKET) return false;
    sockaddr_in6 any_port{};
    any_port.sin6_family = AF_INET6;
    any_port.sin6_addr = in6addr_loopback;
    const bool has = ::bind(socket, reinterpret_cast<const sockaddr*>(&any_port), sizeof(any_port)) == 0;
    httplib::detail::close_socket(socket);
    return has;
}

// Its port is its own: usually another program could listen there too, and get the requests
inline void OwnThePort(httplib::Server& server) {
    // An answer goes out in two parts. Without this the second waits until the caller has
    // confirmed the first, which it does after up to 200 ms.
    server.set_tcp_nodelay(true);
#ifdef _WIN32
    server.set_idle_interval(1, 0);  // else it looks for callers a thousand times a second
#endif
    server.set_socket_options([](socket_t socket) {
        const int on = 1;
#ifdef _WIN32
        const int option = SO_EXCLUSIVEADDRUSE;
#else
        const int option = SO_REUSEADDR;  // again at once after a restart
#endif
        setsockopt(socket, SOL_SOCKET, option, reinterpret_cast<const char*>(&on), sizeof(on));
    });
}

}  // namespace cyxwiz::local_http
