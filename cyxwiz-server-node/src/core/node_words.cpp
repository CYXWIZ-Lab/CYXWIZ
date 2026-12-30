#include "core/node_words.h"

#include "core/node_status.h"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <utility>

namespace cyxwiz::servernode::core {

namespace pb = cyxwiz::daemon;

namespace {

std::tm LocalTime(std::int64_t at) {
    const auto time = static_cast<std::time_t>(at);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &time);
#else
    localtime_r(&time, &local);
#endif
    return local;
}

}  // namespace

std::string Grouped(std::uint64_t number) {
    std::string text = std::to_string(number);
    for (auto at = static_cast<std::ptrdiff_t>(text.size()) - 3; at > 0; at -= 3) text.insert(static_cast<size_t>(at), ",");
    return text;
}

std::string Took(std::int64_t seconds) {
    if (seconds < 60) return std::to_string(std::max<std::int64_t>(seconds, 0)) + " s";
    const auto minutes = (seconds + 30) / 60;
    if (minutes < 60) return std::to_string(minutes) + " min";
    return std::to_string(minutes / 60) + " h" + (minutes % 60 ? " " + std::to_string(minutes % 60) + " min" : "");
}

std::string When(std::int64_t at, std::int64_t now) {
    if (at <= 0) return "-";
    const auto day = [](std::int64_t time) {
        const auto local = LocalTime(time);
        return std::pair(local.tm_year, local.tm_yday);
    };
    const std::string text = ClockTime(at, now);
    if (day(at) == day(now)) return "Today " + text;
    if (day(at) == day(now - LocalTime(now).tm_hour * 3600 - 7200)) return "Yesterday " + ClockTime(at, at);
    return text;
}

std::string Capital(std::string words) {
    if (!words.empty()) words[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(words[0])));
    return words;
}

std::string LentAmount(const pb::NodeDevice& device) {
    const auto& choice = device.choice();
    if (!choice.is_enabled()) return {};
    if (choice.device_type() == pb::DEVICE_TYPE_GPU) return Grouped(device.memory_for_jobs_mb()) + " MB";
    if (choice.cores_allocated() > 0 && choice.cores_total() > 0) {
        if (choice.cores_allocated() >= choice.cores_total()) return "all " + std::to_string(choice.cores_total()) + " threads";
        return std::to_string(choice.cores_allocated()) + " of " + std::to_string(choice.cores_total()) + " threads";
    }
    return "yes";
}

std::string JobName(const NodeJob& job) { return job.name.empty() ? job.id : job.name; }

std::string EpochWords(const NodeJob& job) {
    const std::string all = std::to_string(job.epochs);
    return job.last.epoch > 0 ? "epoch " + std::to_string(job.last.epoch) + " of " + all : "first of " + all + " epochs";
}

std::string Outcome(const NodeJob& job) {
    std::string words = Capital(JobPhaseName(job.phase));
    if (Runs(job.phase) && job.epochs > 0) words += ", " + EpochWords(job);
    if (job.phase != JobPhase::Finished && HasEnded(job.phase) && !job.reason.empty()) words += ": " + job.reason;
    return words;
}

std::string ServerWords(const pb::GetStatusResponse& status) {
    if (status.central_server().empty()) return {};
    const auto link = status.central_server_status();
    return ServerName(status.central_server()) +
           (link == pb::CONNECTION_STATUS_CONNECTED                      ? ", answers"
            : status.node().state() == pb::NODE_STATE_CONNECTING         ? ", has not answered yet"
            : link == pb::CONNECTION_STATUS_CONNECTING                   ? ", does not answer"
            : link == pb::CONNECTION_STATUS_REFUSED                      ? ", refuses this node"
                                                                         : "");
}

std::string CodeTime(std::int64_t seconds) {
    const auto minutes = std::max<std::int64_t>(1, (seconds + 30) / 60);
    return std::to_string(minutes) + (minutes == 1 ? " minute" : " minutes");
}

}  // namespace cyxwiz::servernode::core
