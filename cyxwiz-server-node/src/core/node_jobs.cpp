#include "node_jobs.h"

#include <algorithm>
#include <cmath>
#include <fstream>

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

namespace cyxwiz::servernode::core {

namespace {

constexpr std::size_t kEndedKept = 200;
constexpr std::size_t kCurvePoints = 200;
// A job writes a line when it comes, when it trains and when it ends
constexpr std::size_t kHistoryLines = 4 * kEndedKept;
// Texts come from whoever sent the job; the whole list must fit in one message
constexpr std::size_t kLongestText = 200;
constexpr std::size_t kLongestReason = 1000;
constexpr const char* kCancelled = "CANCELLED";  // TrainingFailureCode, which the window does not link
constexpr const char* kPhases[] = {"waiting", "loading data", "training", "paused", "finished", "stopped", "failed"};

std::int64_t Now() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

void Cut(NodeJob& job) {
    for (auto* text : {&job.name, &job.reservation, &job.sender}) {
        if (text->size() > kLongestText) text->resize(kLongestText);
    }
}

nlohmann::json ToJson(const NodeJob& job) {
    const auto number = [](double value) { return std::isfinite(value) ? nlohmann::json(value) : nlohmann::json(); };
    return {{"id", job.id}, {"name", job.name}, {"reservation", job.reservation}, {"sender", job.sender},
            {"device", job.device}, {"path", job.path},
            {"phase", JobPhaseName(job.phase)}, {"reason_code", job.reason_code}, {"reason", job.reason},
            {"epoch", job.last.epoch}, {"epochs", job.epochs}, {"progress", job.progress},
            {"loss", number(job.last.loss)}, {"accuracy", number(job.last.accuracy)},
            {"validation_loss", number(job.last.validation_loss)},
            {"validation_accuracy", number(job.last.validation_accuracy)}, {"losses", job.losses},
            {"losses_from", job.losses_from}, {"losses_step", job.losses_step},
            {"received_at", job.received_at}, {"started_at", job.started_at}, {"ended_at", job.ended_at},
            {"data_seconds", job.data_seconds}};
}

NodeJob FromJson(const nlohmann::json& json) {
    const auto number = [&](const char* key) {
        const auto it = json.find(key);
        return it != json.end() && it->is_number() ? it->get<double>() : std::nan("");
    };
    NodeJob job;
    job.id = json.at("id").get<std::string>();
    job.name = json.value("name", "");
    job.reservation = json.value("reservation", "");
    job.sender = json.value("sender", "");
    job.device = json.value("device", "");
    job.path = json.value("path", "");
    const auto phase = std::find(std::begin(kPhases), std::end(kPhases), json.at("phase").get<std::string>());
    if (phase == std::end(kPhases)) throw std::runtime_error("unknown phase");
    job.phase = static_cast<JobPhase>(phase - std::begin(kPhases));
    job.reason_code = json.value("reason_code", "");
    job.reason = json.value("reason", "");
    job.last = {json.value("epoch", 0), number("loss"), number("accuracy"), number("validation_loss"),
                number("validation_accuracy")};
    job.epochs = json.value("epochs", 0);
    job.progress = json.value("progress", 0.0);
    for (const auto& loss : json.value("losses", nlohmann::json::array())) {
        job.losses.push_back(loss.is_number() ? loss.get<float>() : std::nanf(""));
    }
    job.losses_from = json.value("losses_from", 0);
    job.losses_step = json.value("losses_step", 1);
    job.received_at = json.value("received_at", std::int64_t{0});
    job.started_at = json.value("started_at", std::int64_t{0});
    job.ended_at = json.value("ended_at", std::int64_t{0});
    job.data_seconds = json.value("data_seconds", 0.0);
    return job;
}

// The last epoch's loss, when its turn has come
void AddToCurve(NodeJob& job) {
    if (job.losses.empty()) job.losses_from = job.last.epoch;
    if ((job.last.epoch - job.losses_from) % job.losses_step != 0) return;
    job.losses.push_back(static_cast<float>(job.last.loss));
    if (job.losses.size() > kCurvePoints) {
        for (std::size_t i = 0; 2 * i < job.losses.size(); ++i) job.losses[i] = job.losses[2 * i];
        job.losses.resize((job.losses.size() + 1) / 2);
        job.losses_step *= 2;
    }
}

std::string Line(const NodeJob& job) {
    // A reason can hold any bytes, for example of a file's name
    return ToJson(job).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
}

}  // namespace

const char* JobPhaseName(JobPhase phase) { return kPhases[static_cast<int>(phase)]; }

void NodeJobs::KeepHistoryIn(const std::filesystem::path& file) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<NodeJob> known;  // in the order they ended
    std::size_t line_number = 0;
    std::ifstream in(file);
    std::error_code ec;
    if (!in && std::filesystem::exists(file, ec)) {
        spdlog::warn("The job history {} cannot be read; the jobs of this run are not kept", file.string());
        return;
    }
    std::string line;
    while (std::getline(in, line)) {
        ++line_number;
        try {
            auto job = FromJson(nlohmann::json::parse(line));
            // What an earlier line said of the same job; an ended one of its id is another job
            std::erase_if(known, [&](const NodeJob& j) { return j.id == job.id && !HasEnded(j.phase); });
            known.push_back(std::move(job));
        } catch (const std::exception& e) {
            // The last line of a node that lost its power, or a hand's edit
            spdlog::warn("Job history {}: line {} is not a job ({}); it is left out", file.string(), line_number,
                         e.what());
        }
    }
    in.close();
    // They ended last, whenever their lines were written
    std::stable_partition(known.begin(), known.end(), [](const NodeJob& j) { return HasEnded(j.phase); });
    for (auto& job : known) {
        if (HasEnded(job.phase)) continue;
        job.phase = JobPhase::Stopped;
        job.reason_code = kCancelled;
        job.reason = "The node ended without stopping this job: its window was closed, the machine went off, or it crashed.";
    }
    if (known.size() > kEndedKept) known.erase(known.begin(), known.end() - kEndedKept);
    for (auto& job : known) job.change = ++change_;
    std::stable_sort(known.begin(), known.end(),
                     [](const NodeJob& a, const NodeJob& b) { return a.received_at < b.received_at; });
    jobs_.insert(jobs_.begin(), std::make_move_iterator(known.begin()), std::make_move_iterator(known.end()));
    history_ = file;
    // Also when its last line has no end: the next job would join it
    WriteHistory();
}

void NodeJobs::NodeStops() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> open;
    for (const auto& job : jobs_) {
        if (!HasEnded(job.phase)) open.push_back(job.id);
    }
    for (const auto& id : open) {
        auto* job = Current(id, false);
        if (!job) job = Current(id, true);
        EndLocked(*job, JobPhase::Stopped, kCancelled,
                  "The node was stopped.");
    }
}

// The whole file, with the jobs that are still kept.
void NodeJobs::WriteHistory() {
    const auto fresh = std::filesystem::path(history_).concat(".new");
    std::error_code ec;
    std::filesystem::create_directories(history_.parent_path(), ec);
    std::vector<const NodeJob*> by_end;
    for (const auto& job : jobs_) by_end.push_back(&job);
    std::sort(by_end.begin(), by_end.end(), [](const NodeJob* a, const NodeJob* b) { return a->change < b->change; });
    std::ofstream out(fresh, std::ios::binary | std::ios::trunc);
    for (const auto* job : by_end) out << Line(*job);
    out.close();
    ec.clear();
    if (out) std::filesystem::rename(fresh, history_, ec);
    if (!out || ec) {
        spdlog::warn("The job history {} could not be written", history_.string());
    } else {
        history_lines_ = by_end.size();
    }
}

void NodeJobs::AppendHistory(const NodeJob& job) {
    if (history_.empty()) return;
    if (history_lines_ >= kHistoryLines) {
        WriteHistory();
        return;
    }
    std::ofstream out(history_, std::ios::binary | std::ios::app);
    out << Line(job);
    out.flush();
    ++history_lines_;
    if (!out) spdlog::warn("The job history {} could not be written", history_.string());
}

// The job of this id that has not ended, when it does (or does not) run.
NodeJob* NodeJobs::Current(const std::string& id, bool runs) {
    // The newest: a job that came again has ended ones of its id before it
    const auto it = std::find_if(jobs_.rbegin(), jobs_.rend(), [&](const NodeJob& job) { return job.id == id; });
    return it != jobs_.rend() && !HasEnded(it->phase) && Runs(it->phase) == runs ? &*it : nullptr;
}

void NodeJobs::Touch(NodeJob& job) {
    job.change = ++change_;
    changed_.notify_all();
}

void NodeJobs::AddLocked(NodeJob job) {
    // Sent again: one job for its owner, which goes on
    std::erase_if(jobs_, [&](const NodeJob& earlier) { return earlier.id == job.id && !HasEnded(earlier.phase); });
    if (job.received_at == 0) job.received_at = Now();
    jobs_.push_back(std::move(job));
    Touch(jobs_.back());
}

void NodeJobs::Add(NodeJob job) {
    std::lock_guard<std::mutex> lock(mutex_);
    Cut(job);
    AddLocked(std::move(job));
    AppendHistory(jobs_.back());
}

void NodeJobs::AddRefused(NodeJob job, const std::string& reason_code, const std::string& reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    Cut(job);
    job.id = job.id.substr(0, kLongestText);  // too long an id is one reason to refuse it
    const auto earlier = std::find_if(jobs_.rbegin(), jobs_.rend(), [&](const NodeJob& j) { return j.id == job.id; });
    if (earlier != jobs_.rend()) {
        // It is on the node already, or was refused for the same reason
        if (!HasEnded(earlier->phase)) return;
        if (earlier->phase == JobPhase::Failed && earlier->reason == reason.substr(0, kLongestReason) && earlier->started_at == 0) return;
    }
    AddLocked(std::move(job));
    EndLocked(jobs_.back(), JobPhase::Failed, reason_code, reason);
}

void NodeJobs::LoadsData(const std::string& id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (auto* job = Current(id, false)) {
        job->phase = JobPhase::LoadingData;
        Touch(*job);
    }
}

void NodeJobs::DataLoaded(const std::string& id, double seconds) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (auto* job = Current(id, false)) {
        job->data_seconds = seconds;
        Touch(*job);
    }
}

void NodeJobs::EndedBeforeRun(const std::string& id, JobPhase phase, const std::string& reason_code,
                              const std::string& reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (auto* job = Current(id, false)) EndLocked(*job, phase, reason_code, reason);
}

void NodeJobs::RunStarted(const std::string& id, const std::string& name, int epochs) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!Current(id, false)) {
        NodeJob job;  // from the central server: nothing came before its run
        job.id = id;
        job.name = name;
        Cut(job);
        AddLocked(std::move(job));
    }
    auto* job = Current(id, false);
    job->phase = JobPhase::Training;
    job->epochs = epochs;
    job->started_at = Now();
    Touch(*job);
    AppendHistory(*job);
}

void NodeJobs::RunsOn(const std::string& id, const std::string& device, const std::string& path) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto* job = Current(id, true);
    if (!job) return;
    job->device = device;
    job->path = path;
    Touch(*job);
    AppendHistory(*job);
}

void NodeJobs::RunChange(const std::string& id, const std::function<void(NodeJob&)>& change) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (auto* job = Current(id, true)) {
        change(*job);
        Touch(*job);
    }
}

void NodeJobs::EpochDone(const std::string& id, const JobEpoch& epoch) {
    RunChange(id, [&](NodeJob& job) {
        if (epoch.epoch <= job.last.epoch) return;
        job.last = epoch;
        AddToCurve(job);
        // For the case that the node ends without a word; a line a minute is enough
        const auto now = std::chrono::steady_clock::now();
        if (now - job.written < std::chrono::minutes(1) && job.written.time_since_epoch().count() != 0) return;
        job.written = now;
        AppendHistory(job);
    });
}

void NodeJobs::RunEnded(const std::string& id, JobPhase phase, const std::string& reason_code,
                        const std::string& reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto* job = Current(id, true);
    if (!job) return;
    if (phase == JobPhase::Finished) job->progress = 1.0;
    EndLocked(*job, phase, reason_code, reason);
}

void NodeJobs::EndLocked(NodeJob& job, JobPhase phase, const std::string& reason_code, const std::string& reason) {
    job.phase = phase;
    job.reason_code = reason_code;
    job.reason = reason.substr(0, kLongestReason);
    job.ended_at = Now();
    Touch(job);
    AppendHistory(job);
    const auto ended = std::count_if(jobs_.begin(), jobs_.end(), [](const NodeJob& j) { return HasEnded(j.phase); });
    if (static_cast<std::size_t>(ended) <= kEndedKept) return;
    // The one that ended first, which a long job is not
    const auto key = [](const NodeJob& j) { return HasEnded(j.phase) ? j.change : ~std::uint64_t{0}; };
    jobs_.erase(std::min_element(jobs_.begin(), jobs_.end(),
                                 [&](const NodeJob& a, const NodeJob& b) { return key(a) < key(b); }));
}

std::vector<NodeJob> NodeJobs::List(bool with_ended) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<NodeJob> list;
    for (auto it = jobs_.rbegin(); it != jobs_.rend(); ++it) {
        if (with_ended || !HasEnded(it->phase)) list.push_back(*it);
    }
    return list;
}

std::optional<NodeJob> NodeJobs::Find(const std::string& id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = std::find_if(jobs_.rbegin(), jobs_.rend(), [&](const NodeJob& job) { return job.id == id; });
    return it == jobs_.rend() ? std::nullopt : std::make_optional(*it);
}

std::vector<NodeJob> NodeJobs::ChangedSince(std::uint64_t& seen, std::chrono::milliseconds limit) const {
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait_for(lock, limit, [&] { return change_ > seen; });
    std::vector<NodeJob> list;
    for (const auto& job : jobs_) {
        if (job.change > seen) list.push_back(job);
    }
    seen = change_;
    return list;
}

NodeJobs& JobsOfThisNode() {
    static NodeJobs jobs;
    return jobs;
}

}  // namespace cyxwiz::servernode::core
