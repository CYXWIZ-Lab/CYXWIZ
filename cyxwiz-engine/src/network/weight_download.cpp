#include "weight_download.h"
#include "remote_model_weights.h"

#include "../core/atomic_json_file.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <limits>
#include <system_error>
#include <utility>

namespace network {
namespace {
namespace fs = std::filesystem;
using Reader = grpc::ClientReaderInterface<cyxwiz::protocol::WeightsChunk>;

bool ValidChunkSize(size_t size, std::string& error) {
    if (size == 0 || size > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        error = "Download chunk size must be between 1 and INT32_MAX bytes";
        return false;
    }
    return true;
}

// Exclusive directory creation reserves a private filename on the same volume
// as the destination. Never reuse or recursively erase a candidate.
class StagedWeights {
public:
    StagedWeights() = default;
    StagedWeights(const StagedWeights&) = delete;
    StagedWeights& operator=(const StagedWeights&) = delete;

    ~StagedWeights() {
        if (directory_.empty()) return;
        std::error_code file_error, directory_error;
        fs::remove(payload_, file_error);
        fs::remove(directory_, directory_error);
        if (file_error || directory_error) {
            // Avoid converting paths or allocating an error message during unwinding.
            std::fprintf(stderr, "Weight download staging cleanup failed (file %d, directory %d)\n",
                         file_error.value(), directory_error.value());
        }
    }

    bool Create(fs::path parent, std::string& error) {
#ifdef _WIN32
        // The package writer stages a second file below this directory. Even
        // an ordinary destination can put that internal path past MAX_PATH.
        // Only extend our absolute staging paths, never the user's filename.
        parent.make_preferred();
        const auto& path = parent.native();
        if (!path.starts_with(LR"(\\?\)") && !path.starts_with(LR"(\\.\)")) {
            if (path.starts_with(LR"(\\)"))
                parent = LR"(\\?\UNC\)" + path.substr(2);
            else
                parent = LR"(\\?\)" + path;
        }
#endif
        static std::atomic<uint64_t> sequence{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int attempt = 0; attempt < 32; ++attempt) {
            auto candidate = parent / (".cyxwiz-weight-download-" + std::to_string(stamp) + "-" +
                std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)));
            auto payload = candidate / "weights.part";
            std::error_code ec;
            if (fs::create_directory(candidate, ec)) {
                directory_ = std::move(candidate);
                payload_ = std::move(payload);
                return true;
            }
            if (ec && ec != std::errc::file_exists) {
                error = "Cannot create weight download staging directory: " + ec.message();
                return false;
            }
        }
        error = "Cannot reserve a unique weight download staging directory";
        return false;
    }

    const fs::path& Payload() const { return payload_; }

private:
    fs::path directory_;
    fs::path payload_;
};

// Stop on the first local failure. For clean EOF, let Finish report the remote
// status before diagnosing a missing final marker.
bool CopyChunks(Reader& reader, std::ostream& output, size_t chunk_size, std::string& error) {
    if (!ValidChunkSize(chunk_size, error)) return false;
    int64_t received = 0;
    int64_t total = -1;
    bool final = false;
    cyxwiz::protocol::WeightsChunk chunk;
    while (reader.Read(&chunk)) {
        const size_t bytes = chunk.data().size();
        if (final) {
            error = "Weight download contained a chunk after the final marker";
        } else if (chunk.offset() != received) {
            error = "Weight download chunk offset is not contiguous";
        } else if (chunk.total_size() < 0 || (total >= 0 && total != chunk.total_size())) {
            error = "Weight download has an invalid or inconsistent total size";
        } else if (bytes > chunk_size ||
                   bytes > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
            error = "Weight download chunk exceeds the requested size";
        } else if (bytes == 0 && !chunk.is_last_chunk()) {
            error = "Weight download contained an empty nonfinal chunk";
        }
        if (!error.empty()) return false;

        total = chunk.total_size();
        // bytes fits int32_t. Check against the remaining space before adding.
        const auto count = static_cast<int64_t>(bytes);
        if (count > total - received || (chunk.is_last_chunk() && count != total - received)) {
            error = "Weight download does not match the advertised size";
            return false;
        }
        if (bytes && !output.write(chunk.data().data(), static_cast<std::streamsize>(bytes))) {
            error = "Failed to write downloaded weights";
            return false;
        }
        received += count;
        final = chunk.is_last_chunk();
    }
    if (final && !output.flush()) {
        error = "Failed to flush downloaded weights";
        return false;
    }
    return final;
}

}  // namespace

bool ReceiveWeightDownload(Reader& reader, grpc::ClientContext& context,
                           std::ostream& output, size_t chunk_size, std::string& error) {
    error.clear();
    bool complete = false;
    try {
        complete = CopyChunks(reader, output, chunk_size, error);
    } catch (const std::exception& e) {
        error = std::string("Weight download stream failed: ") + e.what();
    } catch (...) {
        error = "Unknown weight download stream failure";
    }
    if (!error.empty()) context.TryCancel();
    try {
        const auto status = reader.Finish();
        if (error.empty() && !status.ok()) {
            error = "Weight download RPC failed (" +
                    std::to_string(static_cast<int>(status.error_code())) + "): " +
                    status.error_message();
        }
    } catch (const std::exception& e) {
        if (error.empty()) error = std::string("Cannot finish weight download: ") + e.what();
    } catch (...) {
        if (error.empty()) error = "Cannot finish weight download";
    }
    if (error.empty() && !complete) error = "Weight download ended without a final chunk";
    return error.empty();
}

WeightDownload::WeightDownload(
    std::unique_ptr<cyxwiz::protocol::JobExecutionService::StubInterface> stub)
    : stub_(std::move(stub)) {}

bool WeightDownload::Save(const std::string& job_id, const std::string& output_path,
                          const RemoteModelExport* package, std::string& error) {
    auto stub = std::move(stub_);  // Each gRPC context serves a single request.
    if (!stub) {
        error = "No connection for weight download";
        return false;
    }
    return DownloadWeightsToFile(*stub, context_, job_id, output_path, 0, 1024 * 1024,
                                 error, package, [this] { return !retired_.exchange(true); });
}

bool DownloadWeightsToFile(
    cyxwiz::protocol::JobExecutionService::StubInterface& stub,
    grpc::ClientContext& context, const std::string& job_id,
    const fs::path& output_path, size_t offset, size_t chunk_size,
    std::string& error, const RemoteModelExport* package,
    const std::function<bool()>& begin_publish) {
    error.clear();
    // The current server labels chunks from the requested offset but reads at zero.
    if (offset != 0) {
        error = "Resuming weight downloads is unsupported. Restart from byte zero.";
        return false;
    }
    if (!ValidChunkSize(chunk_size, error)) return false;
    const auto filename = output_path.filename();
    if (filename.empty() || filename == "." || filename == "..") {
        error = "Weight download destination must name a file";
        return false;
    }
    std::error_code ec;
    const auto destination = fs::absolute(output_path, ec);
    if (ec) {
        error = "Cannot resolve weight download destination: " + ec.message();
        return false;
    }

    StagedWeights staging;
    if (!staging.Create(destination.parent_path(), error)) return false;
    std::ofstream output(staging.Payload(), std::ios::binary | std::ios::trunc);
    if (!output) {
        error = "Cannot open weight download staging file";
        return false;
    }
    cyxwiz::protocol::DownloadRequest request;
    request.set_job_id(job_id);
    request.set_offset(0);
    request.set_chunk_size(static_cast<int32_t>(chunk_size));
    auto reader = stub.DownloadWeights(&context, request);
    if (!reader) {
        error = "Cannot start weight download RPC";
        return false;
    }
    const bool received = ReceiveWeightDownload(*reader, context, output, chunk_size, error);
    output.close();
    if (!received) return false;
    if (output.fail()) {
        error = "Failed to close downloaded weights";
        return false;
    }
    if (package) {
        // The decoder closes the raw input before the archive writer atomically
        // replaces it. Both formats now share the final publication decision.
        if (!ExportRemoteModel(staging.Payload(), staging.Payload().string(), job_id, *package, error))
            return false;
        const auto status = fs::symlink_status(destination, ec);
        if ((ec && ec != std::errc::no_such_file_or_directory) ||
            fs::is_directory(status) || fs::is_symlink(status)) {
            error = "Cannot publish a model archive to this destination. Choose a regular file.";
            return false;
        }
    }
    if (begin_publish && !begin_publish()) {
        error = "Weight download cancelled before publication";
        return false;
    }
    if (!cyxwiz::ReplaceFileAtomically(staging.Payload(), destination)) {
        error = "Cannot replace the destination with the downloaded weights";
        return false;
    }
    return true;
}

}  // namespace network
