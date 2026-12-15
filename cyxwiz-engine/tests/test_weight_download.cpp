// TOFIX254 B20. Exercise stream failures and real file publication without sockets.
#include "network/weight_download.h"
#include "core/user_folders.h"

#include <grpcpp/grpcpp.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Chunk = cyxwiz::protocol::WeightsChunk;
using Service = cyxwiz::protocol::JobExecutionService;
using namespace std::chrono_literals;

int checks = 0;
void Check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

Chunk Part(int64_t offset, int64_t total, const std::string& bytes, bool last = false) {
    Chunk chunk;
    chunk.set_offset(offset);
    chunk.set_total_size(total);
    chunk.set_data(bytes);
    chunk.set_is_last_chunk(last);
    return chunk;
}

class Reader final : public grpc::ClientReaderInterface<Chunk> {
public:
    explicit Reader(std::vector<Chunk> parts) : parts_(std::move(parts)) {}
    bool NextMessageSize(uint32_t*) override { return false; }
    void WaitForInitialMetadata() override {}
    bool Read(Chunk* part) override {
        if (throw_read) throw std::runtime_error("injected read failure");
        if (next_ == parts_.size()) {
            eof = true;
            return false;
        }
        *part = parts_[next_++];
        return true;
    }
    grpc::Status Finish() override {
        ++finishes;
        if (throw_finish) throw std::runtime_error("injected finish failure");
        return status;
    }
    grpc::Status status;
    int finishes = 0;
    bool eof = false;
    bool throw_read = false;
    bool throw_finish = false;

private:
    std::vector<Chunk> parts_;
    size_t next_ = 0;
};

void CheckStreams() {
    const auto stream = [](const char* name, std::vector<Chunk> parts, bool valid = false) {
        Reader reader(std::move(parts));
        grpc::ClientContext context;
        std::ostringstream sink;
        std::string error;
        const bool ok = network::ReceiveWeightDownload(reader, context, sink, 2, error);
        Check(ok == valid && error.empty() == valid && reader.finishes == 1, name);
        if (valid) Check(reader.eof && sink.str() == "ab", "read through final marker to EOF");
    };
    stream("explicit final marker", {Part(0, 2, "ab"), Part(2, 2, "", true)}, true);
    stream("empty EOF", {});
    stream("missing final marker", {Part(0, 2, "ab")});
    stream("empty nonfinal", {Part(0, 1, ""), Part(0, 1, "a", true)});
    stream("premature final", {Part(0, 2, "a", true)});
    stream("negative total", {Part(0, -1, "a", true)});
    stream("negative offset", {Part(-1, 1, "a", true)});
    stream("gap", {Part(0, 2, "a"), Part(2, 2, "b", true)});
    stream("overlap", {Part(0, 2, "a"), Part(0, 2, "b", true)});
    stream("changing total", {Part(0, 3, "a"), Part(1, 2, "b", true)});
    stream("excess payload", {Part(0, 1, "ab", true)});
    stream("oversized chunk", {Part(0, 3, "abc", true)});
    stream("trailing chunk", {Part(0, 1, "a", true), Part(1, 1, "", true)});

    for (const bool read_failure : {true, false}) {
        Reader reader({Part(0, 2, "ab", true)});
        reader.throw_read = read_failure;
        reader.throw_finish = true;
        grpc::ClientContext context;
        std::ostringstream sink;
        std::string error;
        Check(!network::ReceiveWeightDownload(reader, context, sink, 2, error) &&
                  reader.finishes == 1 &&
                  error.find(read_failure ? "injected read" : "injected finish") != std::string::npos,
              "a throwing reader finishes once and keeps the original failure");
    }
    Reader missing({});
    missing.status = {grpc::StatusCode::NOT_FOUND, "no weights for job"};
    grpc::ClientContext context;
    std::ostringstream sink;
    std::string error;
    Check(!network::ReceiveWeightDownload(missing, context, sink, 2, error) &&
              missing.finishes == 1 && error.find("no weights for job") != std::string::npos,
          "retain the RPC reason when the server returned no data");
}

class FailingSink final : public std::streambuf {
public:
    explicit FailingSink(bool fail_flush) : fail_flush_(fail_flush) {}
    std::streamsize xsputn(const char*, std::streamsize count) override {
        return fail_flush_ ? count : 0;
    }
    int sync() override { return fail_flush_ ? -1 : 0; }

private:
    bool fail_flush_;
};

void CheckSinkFailures() {
    for (bool flush : {false, true}) {
        for (bool exceptions : {false, true}) {
            for (bool rpc_error : {false, true}) {
                Reader reader({Part(0, 1, "a", true)});
                if (rpc_error) reader.status = {grpc::StatusCode::CANCELLED, "secondary failure"};
                grpc::ClientContext context;
                FailingSink buf(flush);
                std::ostream output(&buf);
                if (exceptions) output.exceptions(std::ios::badbit | std::ios::failbit);
                std::string error;
                Check(!network::ReceiveWeightDownload(reader, context, output, 2, error),
                      "sink failure must fail the download");
                Check(output.fail() && reader.finishes == 1 && !error.empty() &&
                          error.find("secondary failure") == std::string::npos,
                      "preserve local sink error and finish exactly once");
            }
        }
    }
}

class Fixture final : public Service::Service {
public:
    std::atomic<int> calls{0};
    grpc::Status DownloadWeights(grpc::ServerContext*, const cyxwiz::protocol::DownloadRequest* request,
                                 grpc::ServerWriter<Chunk>* writer) override {
        ++calls;
        if (request->offset() != 0 || request->chunk_size() != 2)
            return {grpc::StatusCode::INVALID_ARGUMENT, "unexpected request"};
        const auto& job = request->job_id();
        if (job == "empty") {
            if (!writer->Write(Part(0, 0, "", true))) return grpc::Status::CANCELLED;
        } else {
            // All failed transfers carry bytes distinct from the saved model.
            const auto first = job == "binary" ? std::string("a\0", 2) : std::string("XY");
            if (!writer->Write(Part(0, 3, first))) return grpc::Status::CANCELLED;
            if (job == "truncated") return grpc::Status::OK;
            if (!writer->Write(Part(2, 3, "z", true))) return grpc::Status::CANCELLED;
            if (job == "late") return {grpc::StatusCode::INTERNAL, "late failure"};
        }
        return grpc::Status::OK;
    }
};

std::string Contents(const fs::path& file) {
    std::ifstream input(file, std::ios::binary);
    Check(input.is_open(), "read the published destination");
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void CheckPublication() {
    Fixture service;
    grpc::ServerBuilder builder;
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    Check(server != nullptr, "start in-process gRPC service");
    auto stub = Service::NewStub(server->InProcessChannel(grpc::ChannelArguments{}));

    const auto root = cyxwiz::UserCacheDir();
    Check(!root.empty(), "resolve the test scratch cache");
    const auto dir = root / "weight_download";
    Check(fs::create_directories(dir), "reserve an isolated temporary directory");
    const auto target = dir / "model.bin";
    const auto blocked = dir / "directory";
    Check(fs::create_directory(blocked), "reserve a directory that cannot be replaced by a file");
    const auto fetch = [&](const char* id, const fs::path& path, bool valid,
                           size_t offset = 0, size_t size = 2) {
        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + 5s);
        std::string error;
        const bool ok = network::DownloadWeightsToFile(*stub, context, id, path, offset, size, error);
        Check(ok == valid && error.empty() == valid, std::string("file download ") + id + " " + error);
        for (const auto& entry : fs::directory_iterator(dir))
            Check(entry.path() == target || entry.path() == blocked, "no leftover staging entries");
        Check(fs::is_directory(blocked) && fs::is_empty(blocked), "preserve neighboring directory");
    };

    fetch("binary", target, true);
    const std::string expected("a\0z", 3);
    Check(Contents(target) == expected, "publish exact binary data");
    const int before = service.calls.load();
    Check(before == 1, "one binary download request");
    fetch("binary", target, false, 1);
    fetch("binary", target, false, 0, 0);
    fetch("binary", target, false, 0, static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1);
    fetch("binary", dir / "absent" / "model.bin", false);
    Check(service.calls.load() == before && Contents(target) == expected,
          "invalid requests and staging failures preserve the file without RPC");
    for (const auto* id : {"truncated", "late"}) {
        fetch(id, target, false);
        Check(Contents(target) == expected, "failed transfer preserves existing weights");
    }
    Check(service.calls.load() == before + 2, "both failed transfers reached the service");
    fetch("binary", blocked, false);
    fetch("empty", target, true);
    Check(Contents(target).empty(), "explicit zero-size final replaces existing weights");

    server->Shutdown();
    Check(fs::remove(target) && fs::remove(blocked) && fs::remove(dir), "clean fixture directory");
}
}  // namespace

int main() {
    try {
        CheckStreams();
        CheckSinkFailures();
        CheckPublication();
        std::cout << "Weight download checks passed: " << checks << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
