#pragma once

// The calls to the accounts service. A machine that is registered there renews
// its owner's sign-in with its own key, so that it goes on after weeks without
// them; removing it on the website ends that.

#include <nlohmann/json_fwd.hpp>

#include <chrono>
#include <string>

namespace cyxwiz::servernode::auth {

struct ServiceAnswer {
    int http_status = 0;      // 0: no answer
    std::string error;        // the service's own words, or the network's
    bool in_its_words = false;  // the service said no itself, not something on the way to it
    std::string token;        // a fresh sign-in
    std::string account;      // whose: the email, or the name
    std::string machine_id;   // as the account lists this machine
    std::string machine_key;  // only when it registers
    // A code that the owner enters on the website, at this address
    std::string code, address;
    std::string code_secret;  // what the machine collects the answer with; nobody else sees it
    int expires_in = 0, interval = 0;  // seconds: the code counts, and between two questions for the answer

    bool Done() const { return http_status >= 200 && http_status < 300; }
    // It said no to who asks. Anything else that went wrong can pass by itself,
    // also a 403 of a firewall before the service.
    bool Refused() const { return in_its_words && (http_status == 401 || http_status == 403); }
};

// In each, `api_base_url` is like "http://127.0.0.1:3002/api". They wait up to
// 15 seconds for an answer, or for `limit` where one is given.
using Limit = std::chrono::milliseconds;

ServiceAnswer SignInWithPassword(const std::string& api_base_url, const std::string& email, const std::string& password);
ServiceAnswer RenewByToken(const std::string& api_base_url, const std::string& token);
ServiceAnswer RenewByKey(const std::string& api_base_url, const std::string& machine_key, Limit limit = {});  // token, machine_id

// `machine`: its name, what it has and what it lends. The answer's id can be
// another than the one it asks for.
ServiceAnswer RegisterMachine(const std::string& api_base_url, const std::string& token, const std::string& machine_id,
                              const nlohmann::json& machine);
ServiceAnswer UpdateMachine(const std::string& api_base_url, const std::string& machine_id,
                            const std::string& machine_key, const nlohmann::json& machine);
ServiceAnswer RenameMachine(const std::string& api_base_url, const std::string& machine_id,
                            const std::string& machine_key, const std::string& new_id);
ServiceAnswer BeatMachine(const std::string& api_base_url, const std::string& machine_id,
                          const std::string& machine_key, bool online, Limit limit = {});
ServiceAnswer RemoveMachine(const std::string& api_base_url, const std::string& token, const std::string& machine_id,
                            Limit limit = {});

// The owner signs the machine in on the website. 404 and 501: this service has no codes.
ServiceAnswer AskForCode(const std::string& api_base_url, const std::string& machine_id, const nlohmann::json& machine);
// 202: the owner has not answered yet. 200, given once: token, account, machine_id and machine_key.
ServiceAnswer CollectByCode(const std::string& api_base_url, const std::string& code_secret);

}  // namespace cyxwiz::servernode::auth
