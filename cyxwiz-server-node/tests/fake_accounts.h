// fake_accounts.h - an accounts service for the tests of the node
#pragma once

#include "core/jwt_expiry.h"
#include "fake_central.h"

#include <catch2/catch_test_macros.hpp>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

// The accounts service, as far as a machine sees it.
class FakeAccounts {
public:
    struct Machine {
        std::string owner, key;
        nlohmann::json described;
        bool online = false;
        std::string version;
    };

    FakeAccounts() { Open(); }
    ~FakeAccounts() { Close(); }

    // Nobody answers on its port between the two
    void Close() {
        held = silent = false;
        if (!server_) return;
        server_->stop();
        serves_.join();
        server_.reset();
    }
    void Open() {
        server_ = std::make_unique<httplib::Server>();
        Answer();
        if (port_ == 0) {
            port_ = server_->bind_to_any_port("127.0.0.1");
        } else {
            REQUIRE(server_->bind_to_port("127.0.0.1", port_));
        }
        serves_ = std::thread([this] { server_->listen_after_bind(); });
        server_->wait_until_ready();
    }
    std::string Url() const { return "http://127.0.0.1:" + std::to_string(port_) + "/api"; }

    std::map<std::string, Machine> Machines() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return machines_;
    }
    // Such a sign-in ends with the machine; the owner's own does not
    bool GaveForKey(const std::string& token) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return given_for_key_.contains(token);
    }
    // Its owner removes it on the website
    void Remove(const std::string& id) {
        std::lock_guard<std::mutex> lock(mutex_);
        machines_.erase(id);
    }
    // An owner answers the newest code on the website, or the one given
    void OwnerSays(bool allow, const std::string& owner = "ada", const std::string& code = {}) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& one : codes_) {
            if (!code.empty() ? one.shown != code : &one != &codes_.back()) continue;
            one.owner = owner;
            one.allowed = allow;
        }
    }
    // The central server's id of it belongs to someone else's machine
    void Add(const std::string& id, Machine machine) {
        std::lock_guard<std::mutex> lock(mutex_);
        machines_[id] = std::move(machine);
    }

    std::atomic<int> calls{0};
    std::atomic<int> registered{0}, renewed_by_key{0}, renewed_by_token{0}, updated{0}, beats{0};
    std::atomic<int> asked_for_id{0};      // how often a machine wanted to stand under another one
    std::atomic<int> codes{0}, collected{0};  // how often a machine asked for a code, and for the answer
    std::atomic<int> no_codes{0};          // the status with which it refuses to make one
    std::atomic<int> code_seconds{600};
    std::atomic<int> troubles{0};          // the next answers to a code are none
    std::atomic<bool> held{false};         // a registration, or the answer to a code, waits before it is given
    std::atomic<bool> loses_answer{false};  // the next registration, or change of id, counts but breaks its connection
    std::atomic<bool> suspended{false};    // the account
    std::atomic<bool> walled{false};       // something before the service refuses everyone
    std::atomic<bool> silent{false};       // it takes every question, and no answer comes

private:
    static void Refuse(httplib::Response& response, int status, const std::string& words) {
        response.status = status;
        response.set_content(nlohmann::json{{"error", words}}.dump(), "application/json");
    }
    static void Say(httplib::Response& response, const nlohmann::json& json) {
        response.set_content(json.dump(), "application/json");
    }
    struct Code {
        std::string shown, secret;
        nlohmann::json machine;
        std::chrono::steady_clock::time_point runs_out;
        std::string owner;  // who answered; empty: nobody yet
        bool allowed = false;
    };
    // With mutex_ held; under another id when this one is on another account's list
    std::string List(const std::string& owner, const nlohmann::json& machine) {
        std::string id = machine.at("node_id");
        const int number = ++listed_;
        if (machines_.contains(id) && machines_[id].owner != owner) id = "machine-" + std::to_string(number);
        machines_[id] = {owner, "key-" + std::to_string(number), machine};
        return id;
    }
    static std::string Owner(const httplib::Request& request) {
        const auto token = request.get_header_value("Authorization").substr(7);
        return cyxwiz::JwtExpiry(token) > std::time(nullptr) ? cyxwiz::JwtSubject(token) : "";
    }
    // With mutex_ held; the machine of this id, when the key is its own
    std::map<std::string, Machine>::iterator Of(const std::string& id, const nlohmann::json& body) {
        const auto found = machines_.find(id);
        return found != machines_.end() && found->second.key == body.at("api_key").get<std::string>() ? found : machines_.end();
    }

    void Answer() {
        server_->set_pre_routing_handler([this](const httplib::Request&, httplib::Response& response) {
            ++calls;
            while (silent) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if (!walled) return httplib::Server::HandlerResponse::Unhandled;
            response.status = 403;
            if (calls % 2) {
                response.set_content("<html>Checking your browser</html>", "text/html");
            } else {
                response.set_content(R"({"message": "Forbidden"})", "application/json");  // as gateways say it
            }
            return httplib::Server::HandlerResponse::Handled;
        });
        server_->Post("/api/machines/register", [this](const httplib::Request& request, httplib::Response& response) {
            const auto owner = Owner(request);
            if (owner.empty()) return Refuse(response, 401, "Invalid or expired token");
            while (held) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            const auto body = nlohmann::json::parse(request.body);
            std::lock_guard<std::mutex> lock(mutex_);
            if (given_for_key_.contains(request.get_header_value("Authorization").substr(7))) {
                return Refuse(response, 403, "Only the owner can do this, signed in with their password");
            }
            ++registered;
            const std::string id = List(owner, body);
            if (loses_answer.exchange(false)) return Refuse(response, 502, "Bad gateway");
            Say(response, {{"machine", {{"machine_id", id}}}, {"api_key", machines_[id].key}});
        });
        server_->Post("/api/auth/device", [this](const httplib::Request& request, httplib::Response& response) {
            ++codes;
            if (no_codes == 429) return Refuse(response, 429, "Too many codes were asked for. Try again in an hour.");
            if (no_codes == 501) return Refuse(response, 501, "This service has no website to enter a code on");
            if (no_codes != 0) {
                response.status = no_codes;
                return;
            }
            std::lock_guard<std::mutex> lock(mutex_);
            const auto number = std::to_string(codes);
            codes_.push_back({"CODE-" + number, "secret-" + number, nlohmann::json::parse(request.body),
                              std::chrono::steady_clock::now() + std::chrono::seconds(code_seconds)});
            Say(response, {{"device_code", codes_.back().secret},
                           {"user_code", codes_.back().shown},
                           {"verify_at", "https://example.test/activate"},
                           {"expires_in", code_seconds.load()},
                           {"interval", 1}});
        });
        server_->Post("/api/auth/device/token", [this](const httplib::Request& request, httplib::Response& response) {
            const auto body = nlohmann::json::parse(request.body);
            ++collected;
            if (troubles > 0) {
                switch (troubles-- % 4) {
                    case 0: return Refuse(response, 500, "Database error");
                    case 1: return Refuse(response, 429, "Slower");
                    case 2: response.set_content("<html>Sign in to this network</html>", "text/html"); return;
                    default: response.status = 404; return;  // of a front door whose service starts again
                }
            }
            std::unique_lock<std::mutex> lock(mutex_);
            const auto code = std::find_if(codes_.begin(), codes_.end(), [&](const Code& one) {
                return one.secret == body.at("device_code").get<std::string>();
            });
            if (code == codes_.end() || code->runs_out <= std::chrono::steady_clock::now()) {
                return Refuse(response, 410, "The code ran out");
            }
            if (code->owner.empty()) {
                response.status = 202;
                return Say(response, {{"state", "waiting"}});
            }
            const auto answered = *code;
            codes_.erase(code);
            if (!answered.allowed) return Refuse(response, 403, "This machine was refused on the website");
            const auto id = List(answered.owner, answered.machine);
            const auto token = *given_for_key_.insert(Token(answered.owner)).first;
            const auto key = machines_[id].key;
            lock.unlock();
            while (held) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            Say(response, {{"state", "signed_in"},
                           {"token", token},
                           {"user", {{"email", answered.owner + "@example.test"}, {"username", answered.owner}, {"name", nullptr}}},
                           {"machine_id", id},
                           {"api_key", key}});
        });
        server_->Post("/api/machines/token", [this](const httplib::Request& request, httplib::Response& response) {
            const auto body = nlohmann::json::parse(request.body);
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto& [id, machine] : machines_) {
                if (machine.key != body.at("api_key").get<std::string>()) continue;
                if (suspended) return Refuse(response, 403, "This account is suspended");
                ++renewed_by_key;
                const auto token = *given_for_key_.insert(Token(machine.owner)).first;
                return Say(response, {{"token", token}, {"machine_id", id}});
            }
            Refuse(response, 401, "This machine was removed from its account");
        });
        server_->Post("/api/auth/refresh", [this](const httplib::Request& request, httplib::Response& response) {
            const auto owner = Owner(request);
            if (owner.empty()) return Refuse(response, 401, "Invalid or expired token");
            if (suspended) return Refuse(response, 403, "This account is suspended");
            ++renewed_by_token;
            Say(response, {{"token", Token(owner)}});
        });
        server_->Put(R"(/api/machines/([^/]+))", [this](const httplib::Request& request, httplib::Response& response) {
            const auto body = nlohmann::json::parse(request.body);
            std::lock_guard<std::mutex> lock(mutex_);
            const auto machine = Of(request.matches[1], body);
            if (machine == machines_.end()) return Refuse(response, 401, "This machine was removed from its account");
            ++updated;
            machine->second.described = body;
            Say(response, {{"machine", {{"machine_id", machine->first}}}});
        });
        server_->Put(R"(/api/machines/([^/]+)/node-id)", [this](const httplib::Request& request, httplib::Response& response) {
            ++asked_for_id;
            const auto body = nlohmann::json::parse(request.body);
            std::lock_guard<std::mutex> lock(mutex_);
            const auto machine = Of(request.matches[1], body);
            if (machine == machines_.end()) return Refuse(response, 404, "Machine not found");
            const std::string id = body.at("new_node_id");
            if (machines_.contains(id) && machines_[id].owner != machine->second.owner) {
                return Refuse(response, 409, "This node ID belongs to another account");
            }
            const auto moved = machine->second;
            machines_.erase(machine);
            machines_[id] = moved;
            if (loses_answer.exchange(false)) return Refuse(response, 502, "Bad gateway");
            Say(response, {{"success", true}});
        });
        server_->Post(R"(/api/machines/([^/]+)/heartbeat)", [this](const httplib::Request& request, httplib::Response& response) {
            const auto body = nlohmann::json::parse(request.body);
            std::lock_guard<std::mutex> lock(mutex_);
            const auto machine = Of(request.matches[1], body);
            if (machine == machines_.end()) return Refuse(response, 401, "This machine was removed from its account");
            ++beats;
            machine->second.online = body.at("is_online");
            machine->second.version = body.at("version");
            Say(response, {{"machine", {{"machine_id", machine->first}}}});
        });
        server_->Delete(R"(/api/machines/([^/]+))", [this](const httplib::Request& request, httplib::Response& response) {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto machine = machines_.find(request.matches[1]);
            if (machine == machines_.end()) return Refuse(response, 404, "Machine not found");
            if (machine->second.owner != Owner(request)) return Refuse(response, 403, "This machine belongs to another account");
            machines_.erase(machine);
            response.status = 204;
        });
    }

    mutable std::mutex mutex_;
    std::map<std::string, Machine> machines_;
    std::set<std::string> given_for_key_;
    std::vector<Code> codes_;
    int listed_ = 0;
    std::unique_ptr<httplib::Server> server_;
    std::thread serves_;
    int port_ = 0;
};

}  // namespace
