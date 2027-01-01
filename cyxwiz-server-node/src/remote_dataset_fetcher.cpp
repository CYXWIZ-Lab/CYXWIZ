#include "remote_dataset_fetcher.h"

#include "cloud_dataset_fetcher.h"
#include "node_data_dir.h"

#include <spdlog/spdlog.h>

#include <cctype>
#include <chrono>
#include <fstream>
#include <map>

// Shared training core (after the protocol headers)
#include "core/graph_training_job.h"
#include "core/path_text.h"
#include "core/sha256_digest.h"

#ifdef STATUS_ERROR
#undef STATUS_ERROR
#endif

namespace cyxwiz {
namespace server_node {

namespace fs = std::filesystem;

namespace {

// Dataset names become file names: keep only path-safe characters.
std::string SafeName(const std::string& text) {
    std::string safe;
    for (const char c : text) {
        safe.push_back((std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_') ? c : '_');
    }
    return safe.empty() ? std::string("_") : safe;
}

}  // namespace

RemoteDatasetFetcher::RemoteDatasetFetcher(WriteUpdate write, std::string job_id, fs::path directory,
                                           int chunk_timeout_ms, int max_resumes)
    : write_(std::move(write)),
      job_id_(std::move(job_id)),
      directory_(std::move(directory)),
      chunk_timeout_ms_(chunk_timeout_ms),
      max_resumes_(max_resumes) {}

void RemoteDatasetFetcher::OnChunk(cyxwiz::protocol::DatasetFileChunk chunk) {
    constexpr std::size_t kMostWaiting = 64;  // of 1 MB each
    {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto nobody_takes_it = [this] { return cancelled_ || !takes_chunks_; };
        changed_.wait(lock, [&] { return nobody_takes_it() || chunks_.size() < kMostWaiting; });
        if (nobody_takes_it()) return;
        chunks_.push_back(std::move(chunk));
    }
    changed_.notify_all();
}

void RemoteDatasetFetcher::Cancel() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelled_ = true;
        chunks_.clear();
    }
    changed_.notify_all();
}

bool RemoteDatasetFetcher::Request(const std::string& dataset_name, int64_t offset, int32_t& request_id) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        request_id = next_request_id_++;
        chunks_.clear();  // anything left belongs to an abandoned request
    }
    changed_.notify_all();
    cyxwiz::protocol::TrainingUpdate update;
    update.set_job_id(job_id_);
    update.set_timestamp(std::chrono::system_clock::now().time_since_epoch().count());
    auto* request = update.mutable_dataset_file_request();
    request->set_job_id(job_id_);
    request->set_dataset_name(dataset_name);
    request->set_offset(offset);
    request->set_request_id(request_id);
    return write_(update);
}

bool RemoteDatasetFetcher::Fetch(const std::string& dataset_name, fs::path& file, std::string& error,
                                 std::string* sha256) {
    // From the first request until this returns, however it does: the Engine can
    // still be sending when a download has failed
    struct TakesChunks {
        RemoteDatasetFetcher& fetcher;
        explicit TakesChunks(RemoteDatasetFetcher& fetcher) : fetcher(fetcher) { Set(true); }
        ~TakesChunks() { Set(false); }
        void Set(bool takes) {
            {
                std::lock_guard<std::mutex> lock(fetcher.mutex_);
                fetcher.takes_chunks_ = takes;
                fetcher.chunks_.clear();
            }
            fetcher.changed_.notify_all();
        }
    } takes_chunks(*this);

    std::error_code ec;
    fs::create_directories(directory_, ec);
    const fs::path part = directory_ / (SafeName(dataset_name) + ".part");
    std::ofstream output(part, std::ios::binary | std::ios::trunc);
    if (!output.is_open()) {
        error = "cannot write " + PathText(part);
        return false;
    }

    Sha256Hasher hasher;
    int64_t received = 0;
    int64_t next_look = 0;  // at the disk, when so much has arrived
    int64_t total = -1;
    std::string expected_sha;
    std::string format;
    int resumes = 0;
    int32_t request_id = 0;
    if (!Request(dataset_name, 0, request_id)) {
        error = "could not ask the Engine for dataset '" + dataset_name + "' (stream closed)";
        return false;
    }
    spdlog::info("Job {}: fetching dataset '{}' from the Engine", job_id_, dataset_name);

    while (true) {
        cyxwiz::protocol::DatasetFileChunk chunk;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            const bool got = changed_.wait_for(lock, std::chrono::milliseconds(chunk_timeout_ms_), [this] {
                return cancelled_.load() || !chunks_.empty();
            });
            if (cancelled_) {
                error = "the job was stopped while dataset '" + dataset_name + "' was downloading";
                return false;
            }
            if (!got) {
                lock.unlock();
                if (++resumes > max_resumes_) {
                    error = "the Engine stopped sending dataset '" + dataset_name + "' (" +
                            std::to_string(received) + " bytes received)";
                    return false;
                }
                spdlog::warn("Job {}: dataset '{}' stalled at {} bytes; resuming ({}/{})", job_id_, dataset_name,
                             received, resumes, max_resumes_);
                if (!Request(dataset_name, received, request_id)) {
                    error = "could not resume dataset '" + dataset_name + "' (stream closed)";
                    return false;
                }
                continue;
            }
            chunk = std::move(chunks_.front());
            chunks_.pop_front();
        }
        changed_.notify_all();
        if (chunk.request_id() != request_id || chunk.dataset_name() != dataset_name) continue;  // stale
        if (chunk.status() != cyxwiz::protocol::STATUS_SUCCESS) {
            error = "the Engine refused dataset '" + dataset_name + "': " + chunk.error().message();
            return false;
        }
        if (total < 0) {
            total = chunk.total_size();
            expected_sha = chunk.sha256();
            format = chunk.format();
        } else if (chunk.total_size() != total || chunk.sha256() != expected_sha || chunk.format() != format) {
            error = "dataset '" + dataset_name + "' changed on the Engine during the download";
            return false;
        }
        if (chunk.offset() != received) {
            error = "dataset '" + dataset_name + "' arrived out of order (offset " + std::to_string(chunk.offset()) +
                    ", expected " + std::to_string(received) + ")";
            return false;
        }
        const auto not_stored = [&](const std::string& why) {
            error = "cannot store dataset '" + dataset_name + "': " + why;
            return false;
        };
        if (received >= next_look) {
            const auto left = static_cast<std::uint64_t>(total) - static_cast<std::uint64_t>(received);
            if (const auto why = servernode::NoRoomFor(directory_, left); !why.empty()) return not_stored(why);
            next_look = received + static_cast<int64_t>(servernode::kBetweenLooksAtDisk);
        }
        output.write(chunk.data().data(), static_cast<std::streamsize>(chunk.data().size()));
        if (chunk.last()) output.close();
        if (!output) return not_stored(servernode::WhyNotWritten());
        if (!hasher.Update(chunk.data(), error)) return not_stored(error);
        received += static_cast<int64_t>(chunk.data().size());
        if (received > total) {
            error = "dataset '" + dataset_name + "' is larger than announced";
            return false;
        }
        if (!chunk.last()) continue;

        std::string digest;
        if (received != total) {
            error = "dataset '" + dataset_name + "' ended early (" + std::to_string(received) + " of " +
                    std::to_string(total) + " bytes)";
            return false;
        }
        if (!hasher.Finish(digest, error)) return false;
        if (digest != expected_sha) {
            error = "dataset '" + dataset_name + "' failed its SHA-256 check";
            return false;
        }
        file = directory_ / (SafeName(dataset_name) + (format == "parquet" ? ".parquet" : ".arrow"));
        fs::remove(file, ec);
        fs::rename(part, file, ec);
        if (ec) {
            error = "cannot place dataset '" + dataset_name + "': " + ec.message();
            return false;
        }
        spdlog::info("Job {}: dataset '{}' received ({} bytes, SHA-256 verified)", job_id_, dataset_name, total);
        if (sha256) *sha256 = digest;
        return true;
    }
}

// Gives a fetched file the place and time its content decides. A job sent again
// fetches its data again, and a run that continues knows a file by its path, size
// and time: a new time would refuse the job's own checkpoint. The path keeps
// different data under one name apart, for the converted copies kept by path too.
static bool PlaceByContent(fs::path& file, const std::string& sha256, std::string& error) {
    std::error_code ec;
    const fs::path folder = file.parent_path() / sha256.substr(0, 16);
    fs::create_directories(folder, ec);
    const fs::path placed = folder / file.filename();
    fs::remove(placed, ec);
    fs::rename(file, placed, ec);
    if (ec) {
        error = "cannot place " + PathText(placed) + ": " + ec.message();
        return false;
    }
    file = placed;

    // 1 January 2000. The file clock's start differs from the system clock's by whole hours.
    using std::chrono::hours;
    const auto apart = std::chrono::round<hours>(fs::file_time_type::clock::now().time_since_epoch() -
                                                 std::chrono::system_clock::now().time_since_epoch());
    fs::last_write_time(file, fs::file_time_type(apart + hours(24 * 10957)), ec);
    if (ec) spdlog::warn("The time of {} could not be set ({}); the job may not resume here", PathText(file), ec.message());
    return true;
}

bool FetchRemoteJobDatasets(RemoteDatasetFetcher& engine, CloudDatasetFetcher* cloud,
                            cyxwiz::protocol::JobConfig& config, std::string& error) {
    cyxwiz::GraphJobDatasetPlan plan;
    if (!cyxwiz::PlanGraphJobDatasets(config.model_definition(), plan, error)) return false;
    std::map<std::string, std::string> files;
    std::map<std::string, std::string> digests;  // each fetched file's verified SHA-256: its identity for a resume
    for (const auto& name : plan.ship) {
        fs::path file;
        if (!engine.Fetch(name, file, error, &digests[name]) || !PlaceByContent(file, digests[name], error)) return false;
        files[name] = PathText(file);
    }
    if (!plan.cloud.empty()) {
        if (!cloud) {
            error = "dataset '" + plan.cloud.front().dataset_name + "' lives in CyxCloud but this node has no cloud fetcher";
            return false;
        }
        // The Engine sends a gateway address and an access token per cloud
        // dataset (TOFIX164 slice 4a); a plan entry without one cannot be met.
        std::map<std::string, const cyxwiz::protocol::CloudDatasetSource*> sources;
        for (const auto& source : config.cloud_datasets()) sources[source.dataset_name()] = &source;
        for (const auto& entry : plan.cloud) {
            const auto source = sources.find(entry.dataset_name);
            if (source == sources.end()) {
                error = "dataset '" + entry.dataset_name +
                        "' lives in CyxCloud but the job carries no access for it (no gateway address or token)";
                return false;
            }
            fs::path file;
            auto& digest = digests[entry.dataset_name];
            if (!cloud->Fetch(*source->second, file, error, &digest) || !PlaceByContent(file, digest, error)) return false;
            files[entry.dataset_name] = PathText(file);
        }
    }
    std::string bound;
    if (!cyxwiz::BindGraphJobDatasets(config.model_definition(), files, digests, plan.kept_private, bound, error)) {
        return false;
    }
    if (!plan.kept_private.empty()) {
        spdlog::info("Job {}: {} Test input(s) stay on the Engine; the node trains without them", config.job_id(),
                     plan.kept_private.size());
    }
    config.set_model_definition(bound);
    config.set_dataset_uri("");
    return true;
}

}  // namespace server_node
}  // namespace cyxwiz
