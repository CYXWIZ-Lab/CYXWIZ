#pragma once

#include "network/reservation_client.h"

#include <ctime>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <variant>

namespace cyxwiz {

// One pending reply for the connection dialog. Only the UI starts, retires
// and drains a delivery. Each worker sees a weak handle to its own attempt.
class ReservationDelivery {
public:
    struct Result {
        bool success;
        network::ReservationInfo info;
        std::string error;
    };
    struct Heartbeat {
        network::HeartbeatReport report;
        std::time_t received;
    };
    using Update = std::variant<std::monostate, Result, Heartbeat>;

    network::ReservationCallback BeginRequest() {
        return [target = NewAttempt()](bool success, const network::ReservationInfo& info, const std::string& error) {
            if (const auto inbox = target.lock()) {
                std::lock_guard lock(inbox->mutex);
                inbox->pending = Result{success, info, error};
            }
        };
    }

    network::HeartbeatCallback BeginHeartbeat() {
        return [target = NewAttempt()](const network::HeartbeatReport& report) {
            if (const auto inbox = target.lock()) {
                std::lock_guard lock(inbox->mutex);
                // Coalesce regular replies, but keep a terminal reply until
                // the UI handles it, even if another heartbeat arrived.
                const auto* last = std::get_if<Heartbeat>(&inbox->pending);
                if (!last || !last->report.gone) inbox->pending = Heartbeat{report, std::time(nullptr)};
            }
        };
    }

    Update Take() {
        if (!current_) return {};
        std::lock_guard lock(current_->mutex);
        return std::exchange(current_->pending, {});
    }

    void Retire() { current_.reset(); }

private:
    struct Inbox {
        std::mutex mutex;
        Update pending;
    };

    std::weak_ptr<Inbox> NewAttempt() {
        current_ = std::make_shared<Inbox>();
        return current_;
    }

    std::shared_ptr<Inbox> current_;
};

}  // namespace cyxwiz
