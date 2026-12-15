#pragma once

#include "execution.grpc.pb.h"

#include <cstddef>
#include <filesystem>
#include <iosfwd>
#include <string>

namespace network {

// Consumes and finishes an open RPC exactly once. The caller closes the sink
// and must discard any partial output on failure.
bool ReceiveWeightDownload(
    grpc::ClientReaderInterface<cyxwiz::protocol::WeightsChunk>& reader,
    grpc::ClientContext& context, std::ostream& output, size_t chunk_size,
    std::string& error);

// The caller supplies a fresh context with its metadata. Only complete
// downloads from byte zero can replace the destination.
bool DownloadWeightsToFile(
    cyxwiz::protocol::JobExecutionService::StubInterface& stub,
    grpc::ClientContext& context, const std::string& job_id,
    const std::filesystem::path& output_path, size_t offset, size_t chunk_size,
    std::string& error);

}  // namespace network
