#include "auth/account_service.h"

#include <cyxwiz/cyxwiz.h>
#include <httplib.h>
#include "common/server_http_trust.h"
#include <nlohmann/json.hpp>

#include <initializer_list>

namespace cyxwiz::servernode::auth {

namespace {

httplib::Headers Bearer(const std::string& token) { return {{"Authorization", "Bearer " + token}}; }

ServiceAnswer Call(const char* method, const std::string& api_base_url, const std::string& path,
                   const httplib::Headers& headers, const nlohmann::json& body = nlohmann::json::object(), Limit limit = {}) {
    // Split "http://host:port/base" into the server and the path prefix.
    std::string rest = api_base_url;
    const auto scheme_end = rest.find("://");
    const std::string scheme = scheme_end == std::string::npos ? "http" : rest.substr(0, scheme_end);
    if (scheme_end != std::string::npos) rest = rest.substr(scheme_end + 3);
    const auto slash = rest.find('/');
    const std::string server = slash == std::string::npos ? rest : rest.substr(0, slash);
    std::string base_path = slash == std::string::npos ? "" : rest.substr(slash);
    while (!base_path.empty() && base_path.back() == '/') base_path.pop_back();

    ServiceAnswer answer;
    try {
        httplib::Client client(scheme + "://" + server);
        cyxwiz::protocol::TrustServer(client);
        // The heartbeat waits for the renewal, and the central server gives a node 30 seconds
        client.set_connection_timeout(5);
        client.set_read_timeout(10);
        if (limit > Limit::zero()) {
            client.set_connection_timeout(limit);
            client.set_max_timeout(limit);
        }
        httplib::Request request;
        request.start_time_ = std::chrono::steady_clock::now();  // the limit counts from it, and send() does not set it
        request.method = method;
        request.path = base_path + path;
        request.headers = headers;
        request.set_header("Content-Type", "application/json");
        // A name that is no UTF-8 must not keep the rest from being sent
        request.body = body.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        const auto res = client.send(request);
        if (!res) {
            answer.error = httplib::to_string(res.error());
            return answer;
        }
        answer.http_status = res->status;
        const auto json = nlohmann::json::parse(res->body, nullptr, false);
        if (answer.Done()) {
            if (!json.is_object()) return answer;
            answer.token = json.value("token", "");
            answer.machine_id = json.value("machine_id", "");
            answer.machine_key = json.value("api_key", "");
            if (const auto machine = json.find("machine"); machine != json.end() && machine->is_object()) {
                answer.machine_id = machine->value("machine_id", "");
            }
            if (const auto user = json.find("user"); user != json.end() && user->is_object()) {
                answer.account = user->value("email", "");
                if (answer.account.empty()) answer.account = user->value("username", "");
            }
            answer.code = json.value("user_code", "");
            answer.address = json.value("verify_at", "");
            answer.code_secret = json.value("device_code", "");
            answer.expires_in = json.value("expires_in", 0);
            answer.interval = json.value("interval", 0);
            return answer;
        }
        if (json.is_object()) answer.error = json.value("error", "");
        answer.in_its_words = !answer.error.empty();
        if (!answer.in_its_words) answer.error = "HTTP " + std::to_string(res->status);
    } catch (const std::exception& e) {
        answer = {};
        answer.error = e.what();
    }
    return answer;
}

// An answer without what was asked for is none
ServiceAnswer With(std::initializer_list<std::string ServiceAnswer::*> wanted, ServiceAnswer answer) {
    for (const auto field : wanted) {
        if (!answer.Done() || !(answer.*field).empty()) continue;
        answer = {};
        answer.error = "the answer is not one of the accounts service";
    }
    return answer;
}

}  // namespace

ServiceAnswer SignInWithPassword(const std::string& api_base_url, const std::string& email, const std::string& password) {
    return With({&ServiceAnswer::token},
                Call("POST", api_base_url, "/auth/login", {}, {{"email", email}, {"password", password}}));
}

ServiceAnswer RenewByToken(const std::string& api_base_url, const std::string& token) {
    return With({&ServiceAnswer::token}, Call("POST", api_base_url, "/auth/refresh", Bearer(token)));
}

ServiceAnswer RenewByKey(const std::string& api_base_url, const std::string& machine_key, Limit limit) {
    return With({&ServiceAnswer::token},
                Call("POST", api_base_url, "/machines/token", {}, {{"api_key", machine_key}}, limit));
}

ServiceAnswer RegisterMachine(const std::string& api_base_url, const std::string& token, const std::string& machine_id,
                              const nlohmann::json& machine) {
    auto body = machine;
    body["node_id"] = machine_id;
    return With({&ServiceAnswer::machine_key, &ServiceAnswer::machine_id},
                Call("POST", api_base_url, "/machines/register", Bearer(token), body));
}

ServiceAnswer UpdateMachine(const std::string& api_base_url, const std::string& machine_id,
                            const std::string& machine_key, const nlohmann::json& machine) {
    auto body = machine;
    body["api_key"] = machine_key;
    return Call("PUT", api_base_url, "/machines/" + machine_id, {}, body);
}

ServiceAnswer RenameMachine(const std::string& api_base_url, const std::string& machine_id,
                            const std::string& machine_key, const std::string& new_id) {
    return Call("PUT", api_base_url, "/machines/" + machine_id + "/node-id", {},
                {{"api_key", machine_key}, {"new_node_id", new_id}});
}

ServiceAnswer BeatMachine(const std::string& api_base_url, const std::string& machine_id,
                          const std::string& machine_key, bool online, Limit limit) {
    return Call("POST", api_base_url, "/machines/" + machine_id + "/heartbeat", {},
                {{"api_key", machine_key}, {"is_online", online}, {"version", cyxwiz::GetVersionString()}}, limit);
}

ServiceAnswer RemoveMachine(const std::string& api_base_url, const std::string& token, const std::string& machine_id,
                            Limit limit) {
    return Call("DELETE", api_base_url, "/machines/" + machine_id, Bearer(token), nlohmann::json::object(), limit);
}

ServiceAnswer AskForCode(const std::string& api_base_url, const std::string& machine_id, const nlohmann::json& machine) {
    auto body = machine;
    body["node_id"] = machine_id;
    return With({&ServiceAnswer::code, &ServiceAnswer::address, &ServiceAnswer::code_secret},
                Call("POST", api_base_url, "/auth/device", {}, body));
}

ServiceAnswer CollectByCode(const std::string& api_base_url, const std::string& code_secret) {
    auto answer = Call("POST", api_base_url, "/auth/device/token", {}, {{"device_code", code_secret}});
    if (answer.http_status == 202) return answer;
    return With({&ServiceAnswer::token, &ServiceAnswer::machine_id, &ServiceAnswer::machine_key}, std::move(answer));
}

}  // namespace cyxwiz::servernode::auth
