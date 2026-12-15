#pragma once

#include "execution.grpc.pb.h"

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <memory>
#include <string>

namespace network {

struct RemoteModelExport;

// One RPC owned by the panel and its worker. The client supplies metadata
// before launch. The worker never needs to consult a reconnecting P2PClient.
class WeightDownload {
public:
    explicit WeightDownload(std::unique_ptr<cyxwiz::protocol::JobExecutionService::StubInterface> stub);
    void Cancel() {
        if (!retired_.exchange(true)) context_.TryCancel();
    }
    bool Save(const std::string& job_id, const std::string& output_path,
              const RemoteModelExport* package, std::string& error);

private:
    friend class P2PClient;
    std::unique_ptr<cyxwiz::protocol::JobExecutionService::StubInterface> stub_;
    grpc::ClientContext context_;
    // Cancellation and publication compete for the same one-way transition.
    std::atomic<bool> retired_{false};
};

// Consumes and finishes an open RPC exactly once. The caller closes the sink
// and must discard any partial output on failure.
bool ReceiveWeightDownload(
    grpc::ClientReaderInterface<cyxwiz::protocol::WeightsChunk>& reader,
    grpc::ClientContext& context, std::ostream& output, size_t chunk_size,
    std::string& error);

// The caller supplies a fresh context with its metadata. Only complete
// downloads from byte zero can replace the destination. With package metadata
// the archive writer first replaces the private staged bytes. begin_publish
// can decline the final rename even after the RPC has finished.
bool DownloadWeightsToFile(
    cyxwiz::protocol::JobExecutionService::StubInterface& stub,
    grpc::ClientContext& context, const std::string& job_id,
    const std::filesystem::path& output_path, size_t offset, size_t chunk_size,
    std::string& error, const RemoteModelExport* package = nullptr,
    const std::function<bool()>& begin_publish = {});

}  // namespace network
