#include "gui/server_probe.h"

#include "common/server_address_probe.h"
#include "common/server_http_trust.h"

#include <httplib.h>
#include <spdlog/spdlog.h>

#include <exception>

namespace cyxwiz::servernode::gui {

namespace proto = cyxwiz::protocol;

namespace {

// Its status, and its body when `body` is given; 0: no answer within three seconds
int HttpGet(const std::string& url, std::string* body) {
    try {
        const auto scheme = url.find("://");
        const auto path = url.find('/', scheme == std::string::npos ? 0 : scheme + 3);
        httplib::Client client(url.substr(0, path));
        proto::TrustServer(client);
        client.set_connection_timeout(3);
        client.set_read_timeout(3);
        const auto answer = client.Get(path == std::string::npos ? "/" : url.substr(path));
        if (!answer) return 0;
        if (body) *body = answer->body;
        return answer->status;
    } catch (const std::exception& e) {
        spdlog::debug("GET {} failed: {}", url, e.what());
        return 0;
    }
}

}  // namespace

void ServerProbe::Edited() { edited_at_ = Clock::now(); }

void ServerProbe::TakeAnswer() {
    if (!future_.valid() || future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    reach_ = future_.get();
    answered_ = probed_;
    answered_at_ = Clock::now();
}

void ServerProbe::Update(const std::string& address, bool usable) {
    TakeAnswer();
    if (!usable) return;
    Start(address, {}, address);
}

void ServerProbe::UpdateSeparate(const std::string& central, const std::string& api_base_url) {
    TakeAnswer();
    proto::ServerEndpoints endpoints;
    endpoints.central = central;
    endpoints.api_base_url = api_base_url;
    Start(SeparateKey(central, api_base_url), endpoints, {});
}

void ServerProbe::Start(const std::string& key, proto::ServerEndpoints endpoints, std::string address) {
    if (future_.valid() || (key == probed_ && Clock::now() - answered_at_ < fresh_)) return;
    // Probe 600 ms after the last keystroke.
    if (Clock::now() - edited_at_ < std::chrono::milliseconds(600)) return;
    probed_ = key;
    future_ = std::async(std::launch::async, [endpoints, address]() {
        return address.empty() ? proto::ProbeEndpoints(endpoints, proto::ServiceSet::NodeServices, HttpGet)
                               : proto::ProbeServer(address, proto::ServiceSet::NodeServices, HttpGet);
    });
}

proto::ServerReach ServerProbe::ReachFor(const std::string& address) const {
    // One from before the window was minimised for an hour does not count as of now
    if (address == answered_ && Clock::now() - answered_at_ < 2 * fresh_) return reach_;
    proto::ServerReach reach;
    if (future_.valid() && address == probed_) {
        reach.central = reach.gateway = reach.api = proto::ServiceReach::Checking;
    }
    return reach;
}

}  // namespace cyxwiz::servernode::gui
