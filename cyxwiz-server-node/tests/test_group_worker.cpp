// A group worker against a coordinator that follows a script: the worker's
// side is real (the model is built and trained); the coordinator only hands
// out rounds and checks what comes back.

// gRPC first: it brings in the Windows socket headers, which need macros
// that the headers of the fixture below remove.
#include <grpcpp/grpcpp.h>
#include <training_group.grpc.pb.h>

#include "group_worker.h"
#include "fake_cloud_gateway.h"

#include "core/debug_run_paths.h"
#include "core/execution_device_preferences.h"
#include "core/sha256_digest.h"
#include "../../cyxwiz-engine/tests/causal_lm_token_window_fixture.h"
#include "../../cyxwiz-engine/tests/pipeline_rows_fixture.h"
#include "../../cyxwiz-engine/tests/route_qualification_test_fixture.h"

#include <catch2/catch_test_macros.hpp>
#include <cyxwiz/device.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <chrono>
#include <atomic>
#include <thread>
#include <utility>
#include <vector>

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

namespace {

namespace fs = std::filesystem;
namespace wire = cyxwiz::protocol;

std::string Sha256Of(const std::string& bytes) {
    cyxwiz::Sha256Hasher hasher;
    std::string digest, error;
    hasher.Update(bytes, error);
    hasher.Finish(digest, error);
    return digest;
}

void SelectArrayFireCpu() {
    const auto devices = cyxwiz::Device::GetAvailableDevices();
    const auto cpu = std::find_if(devices.begin(), devices.end(), [](const cyxwiz::DeviceInfo& device) {
        return device.type == cyxwiz::DeviceType::CPU;
    });
    REQUIRE(cpu != devices.end());
    cyxwiz::test::InstallQualifiedRouteSnapshot(devices);
    cyxwiz::ClearPendingExecutionDeviceSelection();
    cyxwiz::SetPendingExecutionDeviceSelection(cyxwiz::DeviceType::CPU, cpu->device_id);
    cyxwiz::ClearSessionExecutionPolicy();
    cyxwiz::SetSessionExecutionPolicy(cyxwiz::ExecutionPolicy::Strict);
}

struct ReceivedUpdate {
    wire::UpdateHeader header;
    std::string bytes;
};

// Hands out `rounds` rounds, each leasing the same rows, then ends the job.
class ScriptedCoordinator final : public wire::TrainingGroupService::Service {
public:
    ScriptedCoordinator(std::string graph, std::string part, std::string second_part, int rounds)
        : graph_(std::move(graph)), part_(std::move(part)), second_part_(std::move(second_part)), rounds_(rounds) {}

    grpc::Status Join(grpc::ServerContext*, const wire::JoinRequest* request, wire::JoinResponse* response) override {
        std::lock_guard<std::mutex> lock(mutex);
        ++joins;
        if (request->ticket() != "the-ticket-of-this-node") {
            response->set_refusal(wire::GROUP_REFUSAL_TICKET);
            response->set_refusal_text("this ticket is not one of the group's");
            return grpc::Status::OK;
        }
        protocol_version = request->protocol_version();
        response->set_worker_id("worker-" + std::to_string(joins));
        response->set_worker_number(static_cast<uint32_t>(joins - 1));
        response->set_session_token("session-" + std::to_string(joins));
        response->set_uploads_initial_state(initial_state.empty());
        auto* job = response->mutable_job();
        job->set_group_id("scripted-group");
        job->set_model_definition(graph_);
        job->mutable_sample()->set_local_path(part_);
        job->mutable_sample()->set_rows(8);
        auto* settings = response->mutable_settings();
        settings->set_update_encoding(wire::UPDATE_ENCODING_INT8);
        settings->set_piece_bytes(64 * 1024);
        settings->set_progress_seconds(1);
        settings->set_warm_up_steps(1);
        settings->set_probe_bytes(kProbeBytes);
        return grpc::Status::OK;
    }

    // The coordinator's side of the probe, with fixed results: the test checks
    // the worker answers and sends, and keeps what it is told.
    grpc::Status ProbeLink(grpc::ServerContext*,
                           grpc::ServerReaderWriter<wire::ProbeMessage, wire::ProbeMessage>* stream) override {
        wire::ProbeMessage message;
        if (!stream->Read(&message) || !message.has_start()) return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "start");
        for (uint32_t sequence = 1; sequence <= 5; ++sequence) {
            wire::ProbeMessage ping;
            ping.set_ping(sequence);
            stream->Write(ping);
            if (!stream->Read(&message) || message.pong() != sequence) return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "pong");
        }
        for (uint64_t sent = 0; sent < kProbeBytes; sent += 16 * 1024) {
            wire::ProbeMessage data;
            data.set_data(std::string(16 * 1024, 'd'));
            stream->Write(data);
        }
        wire::ProbeMessage done;
        done.set_done(kProbeBytes);
        stream->Write(done);
        if (!stream->Read(&message) || message.received() != kProbeBytes) {
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "received");
        }
        uint64_t up = 0;
        while (stream->Read(&message) && message.has_data()) up += message.data().size();
        if (message.done() != kProbeBytes || up != kProbeBytes) return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "upload");
        wire::ProbeMessage result;
        result.mutable_result()->set_up_mbit(12.5);
        result.mutable_result()->set_down_mbit(34.5);
        result.mutable_result()->set_latency_ms(1.5);
        stream->Write(result);
        std::lock_guard<std::mutex> lock(mutex);
        ++probes;
        return grpc::Status::OK;
    }

    grpc::Status DescribeModel(grpc::ServerContext*, const wire::ModelDescription* request, wire::ModelAccepted*) override {
        std::lock_guard<std::mutex> lock(mutex);
        descriptions.push_back(*request);
        return grpc::Status::OK;
    }

    grpc::Status UploadInitialState(grpc::ServerContext*, grpc::ServerReader<wire::StatePiece>* reader, wire::StateReceipt*) override {
        wire::StatePiece piece;
        wire::StateHeader header;
        std::string bytes;
        while (reader->Read(&piece)) {
            if (piece.has_header()) header = piece.header();
            else bytes += piece.data();
        }
        std::lock_guard<std::mutex> lock(mutex);
        initial_header = header;
        initial_state = bytes;
        return grpc::Status::OK;
    }

    grpc::Status DownloadInitialState(grpc::ServerContext*, const wire::InitialStateRequest*,
                                      grpc::ServerWriter<wire::StatePiece>* writer) override {
        std::lock_guard<std::mutex> lock(mutex);
        ++downloads;
        wire::StatePiece first;
        first.mutable_header()->set_layout_hash(initial_header.layout_hash());
        first.mutable_header()->set_bytes(initial_state.size());
        first.mutable_header()->set_sha256(Sha256Of(initial_state));
        writer->Write(first);
        for (size_t offset = 0; offset < initial_state.size(); offset += 50'000) {
            wire::StatePiece piece;
            piece.set_data(initial_state.substr(offset, 50'000));
            writer->Write(piece);
        }
        return grpc::Status::OK;
    }

    grpc::Status NextRound(grpc::ServerContext* context, const wire::NextRoundRequest* request,
                           grpc::ServerWriter<wire::RoundPiece>* writer) override {
        // A coordinator that has not opened the next round: the call stays open until the worker
        // cancels it.
        while (hold_next_round.load()) {
            if (context->IsCancelled()) return grpc::Status::CANCELLED;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        std::lock_guard<std::mutex> lock(mutex);
        wire::RoundPiece first;
        auto* header = first.mutable_header();
        if (away_worker == request->worker_id()) {
            header->set_removed(true);
            header->set_removal(wire::GROUP_REFUSAL_STALE);
            header->set_removal_text("missed 2 rounds in a row");
            writer->Write(first);
            return grpc::Status::OK;
        }
        if (remove_worker == request->worker_id()) {
            header->set_removed(true);
            header->set_removal(wire::GROUP_REFUSAL_SPEED);
            header->set_removal_text("slower than the group allows");
            writer->Write(first);
            return grpc::Status::OK;
        }
        if (static_cast<int>(updates.size()) >= rounds_) {
            header->set_job_ending(true);
            header->set_removal_text("completed: the script is over");
            writer->Write(first);
            return grpc::Status::OK;
        }
        // The exchanged state: here every value is exchanged, so it is the starting state.
        const std::string& state = initial_state;
        const uint64_t round = updates.size() + 1;
        header->set_round(round);
        header->set_attempt("attempt-" + std::to_string(round));
        header->set_global_epoch(round - 1);
        header->set_train_seconds(20.0);
        header->set_report_within_seconds(60.0);
        header->set_layout_hash(initial_header.layout_hash());
        header->set_state_bytes(state.size());
        header->set_state_sha256(Sha256Of(state));
        // Round 1: the first part whole. Round 2: rows of two parts.
        if (round == 1) {
            auto* lease = header->add_leases();
            lease->mutable_chunk()->set_local_path(part_);
            lease->set_rows(8);
        } else {
            auto* lease = header->add_leases();
            lease->mutable_chunk()->set_local_path(part_);
            lease->set_row_offset(4);
            lease->set_rows(4);
            lease = header->add_leases();
            lease->mutable_chunk()->set_chunk_id(1);
            if (cloud_gateway.empty()) {
                lease->mutable_chunk()->set_local_path(second_part_);
            } else {
                // The second part from CyxCloud, with the hash the job expects.
                auto* source = lease->mutable_chunk()->mutable_source();
                source->set_dataset_name("tiny_causal_lm_tokens");
                source->set_gateway_address(cloud_gateway);
                source->set_file_id("part-1");
                source->set_access_token("good-token");
                source->set_file_name("part_1.parquet");
                lease->mutable_chunk()->set_sha256(cloud_sha256);
            }
            lease->set_rows(2);
        }
        writer->Write(first);
        for (size_t offset = 0; offset < state.size(); offset += 50'000) {
            wire::RoundPiece piece;
            piece.set_data(state.substr(offset, 50'000));
            writer->Write(piece);
        }
        return grpc::Status::OK;
    }

    grpc::Status ReportProgress(grpc::ServerContext*, const wire::RoundProgress*, wire::RoundDirective*) override {
        return grpc::Status::OK;
    }

    grpc::Status SubmitUpdate(grpc::ServerContext*, grpc::ServerReader<wire::UpdatePiece>* reader, wire::UpdateReceipt* receipt) override {
        ReceivedUpdate update;
        wire::UpdatePiece piece;
        while (reader->Read(&piece)) {
            if (piece.has_header()) update.header = piece.header();
            else update.bytes += piece.data();
        }
        std::lock_guard<std::mutex> lock(mutex);
        updates.push_back(std::move(update));
        receipt->set_accepted(true);
        return grpc::Status::OK;
    }

    grpc::Status Leave(grpc::ServerContext*, const wire::LeaveRequest* request, wire::LeaveResponse*) override {
        std::lock_guard<std::mutex> lock(mutex);
        leaves.push_back(*request);
        return grpc::Status::OK;
    }

    static constexpr uint64_t kProbeBytes = 96 * 1024;
    std::mutex mutex;
    int joins = 0;
    int probes = 0;
    int downloads = 0;
    uint32_t protocol_version = 0;
    std::vector<wire::ModelDescription> descriptions;
    wire::StateHeader initial_header;
    std::string initial_state;
    std::vector<ReceivedUpdate> updates;
    std::vector<wire::LeaveRequest> leaves;
    std::string remove_worker;
    std::string away_worker;  // told the group went on without it
    std::string cloud_gateway;  // when set, rounds 2 on lease the second part from CyxCloud
    std::string cloud_sha256;
    std::atomic<bool> hold_next_round{false};

private:
    std::string graph_;
    std::string part_;
    std::string second_part_;
    int rounds_;
};

// A pipeline job's coordinator that plays the other stage of a two-stage
// model by script: it hands out the rows (the worker is the first stage) or
// sends made-up activations (the worker is the last), and checks every
// message that comes back. Each stage link starts from the last checkpoint the
// worker sent whole; `links` says how each goes wrong.
struct ScriptedLink {
    uint64_t breaks_at = 0;      // in the middle of this step's traffic (0: it does not)
    bool stale = false;          // ... the coordinator ends it, as when another stage dropped
    bool cuts_restore = false;   // breaks in the middle of the state
    bool damages = false;        // one byte of the state changes on the way
    bool skips_restore = false;  // begins with a step
};

class ScriptedStageCoordinator final : public wire::TrainingGroupService::Service {
public:
    ScriptedStageCoordinator(std::string graph, std::string part) : graph_(std::move(graph)), part_(std::move(part)) {}

    grpc::Status Join(grpc::ServerContext*, const wire::JoinRequest* request, wire::JoinResponse* response) override {
        std::lock_guard<std::mutex> lock(mutex);
        ++joins;
        if (gone && joins > 1) return grpc::Status(grpc::StatusCode::UNAVAILABLE, "nobody is there");
        protocol_version = request->protocol_version();
        response->set_worker_id("stage-worker");
        response->set_session_token("stage-session-" + std::to_string(joins));
        auto* job = response->mutable_job();
        job->set_group_id("scripted-pipeline");
        job->set_model_definition(graph_);
        job->set_batch_size(kBatch);
        job->mutable_sample()->set_local_path(part_);
        job->mutable_sample()->set_rows(kRows);
        auto* pipeline = job->mutable_pipeline();
        pipeline->set_stage(first ? 0 : 1);
        pipeline->set_stages(2);
        pipeline->set_first_layer(first ? 0 : 2);
        pipeline->set_end_layer(first ? 2 : 5);
        pipeline->set_model_seed(other_job && joins > 1 ? 8 : 7);
        pipeline->set_rejoin_seconds(rejoin_seconds);
        auto* settings = response->mutable_settings();
        settings->set_piece_bytes(64 * 1024);
        settings->set_progress_seconds(1);
        return grpc::Status::OK;
    }

    grpc::Status DescribeModel(grpc::ServerContext*, const wire::ModelDescription* request, wire::ModelAccepted*) override {
        std::lock_guard<std::mutex> lock(mutex);
        descriptions.push_back(*request);
        return grpc::Status::OK;
    }

    grpc::Status Leave(grpc::ServerContext*, const wire::LeaveRequest* request, wire::LeaveResponse*) override {
        std::lock_guard<std::mutex> lock(mutex);
        leaves.push_back(*request);
        return grpc::Status::OK;
    }

    grpc::Status StageLink(grpc::ServerContext*,
                           grpc::ServerReaderWriter<wire::StageMessage, wire::StageMessage>* stream) override {
        wire::StageMessage message;
        ScriptedLink script;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (links_opened < links.size()) script = links[links_opened];
            ++links_opened;
        }
        if (!stream->Read(&message) || !message.has_start() || message.start().session_token() != "stage-session-" + std::to_string(joins)) {
            return Fail("the link did not begin with its session's start");
        }
        uint64_t from = 0;
        bool over = false;
        if (const grpc::Status status = Restore(*stream, script, from, over); !status.ok() || over) return status;
        return first ? PlayLastStage(*stream, script, from) : PlayFirstStage(*stream, script, from);
    }

    static constexpr uint32_t kBatch = 8;
    static constexpr uint64_t kRows = 48;
    static constexpr uint64_t kSteps = 3;
    bool first = true;          // the worker is the first stage, else the last
    bool misfit = false;        // the activations sent are one value a row too wide
    bool break_checkpoint = false;  // the link ends after a checkpoint's first piece
    uint64_t last_step = 2;     // of a worker that is the last stage; a checkpoint every second one
    double rejoin_seconds = 30.0;
    bool gone = false;          // nobody answers after the first link
    bool other_job = false;     // another seed when the worker joins again
    std::vector<ScriptedLink> links;
    std::mutex mutex;
    int joins = 0;
    size_t links_opened = 0;
    std::vector<uint64_t> restores;           // the steps the worker said it is restored to
    std::string stored_state, stored_optimizer;  // of the last checkpoint that arrived whole
    uint32_t protocol_version = 0;
    std::vector<wire::ModelDescription> descriptions;
    std::vector<wire::LeaveRequest> leaves;
    std::vector<double> losses;               // the worker's (the last stage)
    std::vector<uint64_t> checkpoints;        // steps whose state arrived whole
    std::string problem;                      // the first thing that was not as the script expects

private:
    using Stream = grpc::ServerReaderWriter<wire::StageMessage, wire::StageMessage>;

    grpc::Status Fail(const std::string& text) {
        std::lock_guard<std::mutex> lock(mutex);
        if (problem.empty()) problem = text;
        return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, text);
    }

    // The link begins: the worker takes the last checkpoint's state, or none.
    // `over`: that was all of this link.
    grpc::Status Restore(Stream& stream, const ScriptedLink& script, uint64_t& from, bool& over) {
        if (script.skips_restore) return grpc::Status::OK;
        std::string data;
        wire::StageMessage message;
        auto* restore = message.mutable_restore();
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!checkpoints.empty()) {
                from = checkpoints.back();
                data = stored_state + stored_optimizer;
                restore->set_step(from);
                restore->set_layout_hash(descriptions.back().layout_hash());
                restore->set_state_bytes(stored_state.size());
                restore->set_optimizer_bytes(stored_optimizer.size());
                restore->set_state_sha256(Sha256Of(stored_state));
                restore->set_optimizer_sha256(Sha256Of(stored_optimizer));
            }
        }
        if (script.damages) data[7] ^= 1;
        stream.Write(message);
        if (script.cuts_restore) {
            WriteData(stream, data.substr(0, data.size() / 2));
            over = true;
            return grpc::Status(grpc::StatusCode::UNAVAILABLE, "the line broke");
        }
        WriteData(stream, data);
        wire::StageMessage reply;
        if (!stream.Read(&reply) || !reply.has_restored() || reply.restored().step() != from ||
            reply.restored().damaged() != script.damages) {
            return Fail("the worker did not say that it is restored: " + reply.ShortDebugString());
        }
        if (script.damages) {
            over = true;
            EndStale(stream);
            return grpc::Status::OK;
        }
        std::lock_guard<std::mutex> lock(mutex);
        restores.push_back(from);
        return grpc::Status::OK;
    }

    static bool ReadData(Stream& stream, uint64_t bytes, std::string& data) {
        wire::StageMessage piece;
        data.clear();
        while (data.size() < bytes) {
            if (!stream.Read(&piece) || !piece.has_data()) return false;
            data += piece.data();
        }
        return data.size() == bytes;
    }

    static void WriteData(Stream& stream, const std::string& bytes) {
        for (size_t offset = 0; offset < bytes.size(); offset += 1000) {
            wire::StageMessage piece;
            piece.set_data(bytes.substr(offset, 1000));
            stream.Write(piece);
        }
    }

    static std::string Floats(size_t count, float value) {
        std::string bytes(count * sizeof(float), '\0');
        for (size_t i = 0; i < count; ++i) std::memcpy(bytes.data() + i * sizeof(float), &value, sizeof(float));
        return bytes;
    }

    // The worker's whole state after `step`, as a checkpoint.
    grpc::Status ReadCheckpoint(Stream& stream, uint64_t step, uint64_t layout_values) {
        wire::StageMessage message;
        if (!stream.Read(&message) || !message.has_checkpoint()) return Fail("no checkpoint after step " + std::to_string(step));
        const wire::StageCheckpoint& checkpoint = message.checkpoint();
        if (checkpoint.step() != step || checkpoint.state_bytes() != layout_values * 4 || checkpoint.optimizer_bytes() == 0) {
            return Fail("the checkpoint of step " + std::to_string(checkpoint.step()) + " holds " +
                        std::to_string(checkpoint.state_bytes()) + " state bytes");
        }
        std::string data;
        if (break_checkpoint) {
            wire::StageMessage piece;
            if (!stream.Read(&piece) || !piece.has_data()) return Fail("the checkpoint's first piece");
            return grpc::Status(grpc::StatusCode::UNAVAILABLE, "the line broke");
        }
        if (!ReadData(stream, checkpoint.state_bytes() + checkpoint.optimizer_bytes(), data)) return Fail("the checkpoint's bytes");
        wire::StageMessage last;
        if (!stream.Read(&last) || !last.has_checkpoint_end()) return Fail("no hashes after the checkpoint's bytes");
        const size_t state_bytes = static_cast<size_t>(checkpoint.state_bytes());
        if (Sha256Of(data.substr(0, state_bytes)) != last.checkpoint_end().state_sha256() ||
            Sha256Of(data.substr(state_bytes)) != last.checkpoint_end().optimizer_sha256()) {
            return Fail("the checkpoint's hashes");
        }
        std::lock_guard<std::mutex> lock(mutex);
        checkpoints.push_back(step);
        stored_state = data.substr(0, state_bytes);
        stored_optimizer = data.substr(state_bytes);
        return grpc::Status::OK;
    }

    uint64_t LayoutValues() {
        std::lock_guard<std::mutex> lock(mutex);
        uint64_t values = 0;
        for (const auto& segment : descriptions.back().layout()) {
            uint64_t count = 1;
            for (const uint64_t dimension : segment.shape()) count *= dimension;
            values += count;
        }
        return values;
    }

    void End(Stream& stream) {
        wire::StageMessage end;
        end.mutable_end()->set_text("completed: the script is over");
        end.mutable_end()->set_refusal(wire::GROUP_REFUSAL_JOB_ENDED);
        stream.Write(end);
    }

    static void EndStale(Stream& stream) {
        wire::StageMessage end;
        end.mutable_end()->set_text("stage 1 dropped");
        end.mutable_end()->set_refusal(wire::GROUP_REFUSAL_STALE);
        stream.Write(end);
    }

    static grpc::Status Break(Stream& stream, const ScriptedLink& script) {
        if (!script.stale) return grpc::Status(grpc::StatusCode::UNAVAILABLE, "the line broke");
        EndStale(stream);
        return grpc::Status::OK;
    }

    // The worker is the first stage: rows for the steps up to the third, then a
    // made-up gradient for each output.
    grpc::Status PlayLastStage(Stream& stream, const ScriptedLink& script, uint64_t from) {
        const uint64_t values = LayoutValues();
        wire::StageMessage work;
        work.mutable_work()->set_first_step(from + 1);
        work.mutable_work()->set_steps(kSteps - from);
        auto* lease = work.mutable_work()->add_leases();
        lease->mutable_chunk()->set_local_path(part_);
        lease->set_row_offset(from * kBatch);
        lease->set_rows((kSteps - from) * kBatch);
        stream.Write(work);
        for (uint64_t step = from + 1; step <= kSteps; ++step) {
            wire::StageMessage message;
            if (!stream.Read(&message) || !message.has_forward()) return Fail("no output for step " + std::to_string(step));
            const wire::StageForward& forward = message.forward();
            const auto& output = forward.output();
            const auto& targets = forward.targets();
            if (forward.step() != step || output.type() != cyxwiz::protocol::DATA_TYPE_FLOAT32 || output.shape_size() != 2 ||
                output.shape(0) != kBatch || output.shape(1) != 32 || targets.type() != cyxwiz::protocol::DATA_TYPE_INT32 ||
                targets.shape_size() != 1 || targets.shape(0) != kBatch || forward.bytes() != kBatch * 32 * 4 + kBatch * 4) {
                return Fail("step " + std::to_string(step) + "'s output header: " + forward.ShortDebugString());
            }
            std::string data;
            if (!ReadData(stream, forward.bytes(), data)) return Fail("step " + std::to_string(step) + "'s output bytes");
            int32_t label = -1;
            for (uint32_t row = 0; row < kBatch; ++row) {
                std::memcpy(&label, data.data() + kBatch * 32 * 4 + row * 4, 4);
                if (label < 0 || label > 3) return Fail("a target that is not a class: " + std::to_string(label));
            }
            const bool checkpoint = step >= 2;
            wire::StageMessage reply;
            auto* backward = reply.mutable_backward();
            backward->set_step(step);
            backward->mutable_gradient()->set_type(cyxwiz::protocol::DATA_TYPE_FLOAT32);
            backward->mutable_gradient()->add_shape(kBatch);
            backward->mutable_gradient()->add_shape(32);
            backward->set_bytes(kBatch * 32 * 4);
            backward->set_loss(1.5 - 0.25 * static_cast<double>(step));
            backward->set_checkpoint(checkpoint);
            backward->set_last(step == kSteps);
            stream.Write(reply);
            if (step == script.breaks_at) return Break(stream, script);  // the gradient's bytes do not follow
            WriteData(stream, Floats(kBatch * 32, 0.01f));
            if (checkpoint) {
                if (const grpc::Status status = ReadCheckpoint(stream, step, values); !status.ok()) return status;
            }
        }
        End(stream);
        return grpc::Status::OK;
    }

    // The worker is the last stage: made-up activations and targets for the
    // steps; its loss and the gradient of its input come back.
    grpc::Status PlayFirstStage(Stream& stream, const ScriptedLink& script, uint64_t from) {
        const uint64_t values = LayoutValues();
        const uint64_t width = misfit ? 33 : 32;
        for (uint64_t step = from + 1; step <= last_step; ++step) {
            wire::StageMessage message;
            auto* forward = message.mutable_forward();
            forward->set_step(step);
            forward->mutable_output()->set_type(cyxwiz::protocol::DATA_TYPE_FLOAT32);
            forward->mutable_output()->add_shape(kBatch);
            forward->mutable_output()->add_shape(width);
            forward->mutable_targets()->set_type(cyxwiz::protocol::DATA_TYPE_INT32);
            forward->mutable_targets()->add_shape(kBatch);
            forward->set_bytes(kBatch * width * 4 + kBatch * 4);
            forward->set_checkpoint(step % 2 == 0);
            forward->set_last(step == last_step);
            std::string targets(kBatch * 4, '\0');
            for (uint32_t row = 0; row < kBatch; ++row) {
                const int32_t label = static_cast<int32_t>((row + step) % 4);
                std::memcpy(targets.data() + row * 4, &label, 4);
            }
            stream.Write(message);
            const std::string data_sent = Floats(kBatch * width, 0.1f * static_cast<float>(step)) + targets;
            if (step == script.breaks_at) {
                WriteData(stream, data_sent.substr(0, 1000));
                return Break(stream, script);
            }
            WriteData(stream, data_sent);
            wire::StageMessage reply;
            if (!stream.Read(&reply)) return Fail("the link ended at step " + std::to_string(step));
            if (!reply.has_backward()) return Fail("no gradient for step " + std::to_string(step));
            const wire::StageBackward& backward = reply.backward();
            const auto& gradient = backward.gradient();
            if (backward.step() != step || gradient.shape_size() != 2 || gradient.shape(0) != kBatch || gradient.shape(1) != 32 ||
                backward.bytes() != kBatch * 32 * 4 || !std::isfinite(backward.loss()) || backward.loss() <= 0.0) {
                return Fail("step " + std::to_string(step) + "'s gradient header: " + backward.ShortDebugString());
            }
            std::string data;
            if (!ReadData(stream, backward.bytes(), data)) return Fail("step " + std::to_string(step) + "'s gradient bytes");
            {
                std::lock_guard<std::mutex> lock(mutex);
                losses.push_back(backward.loss());
            }
            if (step % 2 == 0) {
                if (const grpc::Status status = ReadCheckpoint(stream, step, values); !status.ok()) return status;
            }
        }
        End(stream);
        return grpc::Status::OK;
    }

    std::string graph_;
    std::string part_;
};

cyxwiz::servernode::GroupWorkerOptions Options(int port, const std::string& ticket) {
    cyxwiz::servernode::GroupWorkerOptions options;
    options.coordinator_address = "127.0.0.1:" + std::to_string(port);
    options.ticket = ticket;
    options.node_version = "test";
    options.select_device = SelectArrayFireCpu;
    options.retry_seconds_max = 1.0;
    return options;
}

}  // namespace

TEST_CASE("A group worker joins, trains its rounds and leaves when the job ends", "[group][worker]") {
    const fs::path root = CYXWIZ_SOURCE_ROOT;
    const fs::path work = fs::temp_directory_path() / "cyxwiz_group_worker_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    const fs::path first = work / "windows_a.parquet";
    const fs::path second = work / "windows_b.parquet";
    REQUIRE(cyxwiz::test::WriteTokenWindows(root, first, 0, 8));
    REQUIRE(cyxwiz::test::WriteTokenWindows(root, second, 8, 2));

    // Parts fetched from CyxCloud go under the node's data folder.
    const fs::path node_data = work / "node_data";
#ifdef _WIN32
    _putenv_s("CYXWIZ_NODE_DATA_DIR", node_data.string().c_str());
#else
    setenv("CYXWIZ_NODE_DATA_DIR", node_data.string().c_str(), 1);
#endif
    // Not among the runs of this computer's Engine
    const cyxwiz::ScopedDebugRunRootOverrideForTesting runs(work / "runs");
    ScriptedCoordinator coordinator(cyxwiz::test::LoadTokenWindowGraph(root).dump(), first.string(), second.string(),
                                    3);
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&coordinator);
    auto server = builder.BuildAndStart();
    REQUIRE(server);
    REQUIRE(port > 0);

    SECTION("the first worker builds the model the group starts from") {
        cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
        worker.Run();
        const auto status = worker.Status();
        INFO(status.text);
        REQUIRE(status.state == cyxwiz::servernode::GroupWorkerState::Finished);
        CHECK(status.text == "completed: the script is over");
        CHECK(status.group_id == "scripted-group");
        CHECK(status.rounds_joined == 3);
        CHECK(status.updates_refused == 0);
        // The link as the coordinator measured it.
        CHECK(status.up_mbit == 12.5);
        CHECK(status.down_mbit == 34.5);
        CHECK(status.latency_ms == 1.5);

        std::lock_guard<std::mutex> lock(coordinator.mutex);
        CHECK(coordinator.protocol_version == 3);
        CHECK(coordinator.probes == 1);
        REQUIRE(coordinator.descriptions.size() == 1);
        const wire::ModelDescription& description = coordinator.descriptions[0];
        CHECK(description.layout_hash().size() == 64);
        CHECK(description.layout_size() > 0);
        CHECK(description.warm_up_steps() == 1);
        CHECK(description.warm_up_samples() > 0);
        CHECK(description.warm_up_seconds() > 0.0);
        uint64_t values = 0;
        for (const auto& segment : description.layout()) {
            uint64_t count = 1;
            for (const uint64_t dimension : segment.shape()) count *= dimension;
            values += count;
            CHECK(segment.kind() != wire::STATE_KIND_UNSPECIFIED);
        }
        CHECK(status.state_values == values);

        // The starting state: every value, with the hash its header gave.
        CHECK(coordinator.initial_state.size() == values * sizeof(float));
        CHECK(coordinator.initial_header.sha256() == Sha256Of(coordinator.initial_state));
        CHECK(coordinator.initial_header.layout_hash() == description.layout_hash());

        REQUIRE(coordinator.updates.size() == 3);
        for (size_t index = 0; index < 3; ++index) {
            const ReceivedUpdate& update = coordinator.updates[index];
            INFO("round " << index + 1);
            CHECK(update.header.round() == index + 1);
            CHECK(update.header.attempt() == "attempt-" + std::to_string(index + 1));
            CHECK(update.header.layout_hash() == description.layout_hash());
            CHECK(update.header.base_state_sha256() == Sha256Of(coordinator.initial_state));
            CHECK(update.header.encoding() == wire::UPDATE_ENCODING_INT8);
            CHECK(update.header.bytes() == update.bytes.size());
            CHECK(update.header.sha256() == Sha256Of(update.bytes));
            CHECK(update.header.steps() > 0);
            CHECK(update.header.learning_rate() > 0.0);
            // Smaller than float32: the large tensors travel as one byte a value plus a table.
            CHECK(update.bytes.size() < values * sizeof(float));
            CHECK(update.bytes.size() > values);
            CHECK(update.header.tables() > 0);
        }
        CHECK(coordinator.updates[0].header.samples() == 8);
        CHECK(coordinator.updates[0].header.rows_done_size() == 1);
        CHECK(coordinator.updates[1].header.samples() == 6);
        REQUIRE(coordinator.updates[1].header.rows_done_size() == 2);
        CHECK(coordinator.updates[1].header.rows_done(0) == 4);
        CHECK(coordinator.updates[1].header.rows_done(1) == 2);
        CHECK(coordinator.leaves.empty());
    }

    SECTION("a later worker fetches the starting state, and is told when it is taken out") {
        {
            cyxwiz::servernode::GroupWorker first_worker(Options(port, "the-ticket-of-this-node"));
            first_worker.Run();
            REQUIRE(first_worker.Status().state == cyxwiz::servernode::GroupWorkerState::Finished);
        }
        {
            std::lock_guard<std::mutex> lock(coordinator.mutex);
            coordinator.remove_worker = "worker-2";
        }
        cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
        worker.Run();
        const auto status = worker.Status();
        CHECK(status.state == cyxwiz::servernode::GroupWorkerState::Removed);
        CHECK(status.text == "slower than the group allows");
        std::lock_guard<std::mutex> lock(coordinator.mutex);
        CHECK(coordinator.downloads == 1);
        REQUIRE(coordinator.descriptions.size() == 2);
        CHECK(coordinator.descriptions[1].layout_hash() == coordinator.descriptions[0].layout_hash());
    }

    SECTION("a ticket the group does not know ends the worker with the reason") {
        cyxwiz::servernode::GroupWorker worker(Options(port, "another-ticket"));
        worker.Run();
        const auto status = worker.Status();
        CHECK(status.state == cyxwiz::servernode::GroupWorkerState::Failed);
        CHECK(status.text == "The group did not take this node: this ticket is not one of the group's");
    }

    SECTION("a part from CyxCloud is fetched once, checked, kept for later rounds and removed at the end") {
        std::ifstream in(second, std::ios::binary);
        const std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        cyxwiz::server_node::test::FakeGateway gateway;
        gateway.service.content = content;
        gateway.service.chunk_size = 4096;
        {
            std::lock_guard<std::mutex> lock(coordinator.mutex);
            coordinator.cloud_gateway = gateway.address();
            coordinator.cloud_sha256 = Sha256Of(content);
        }
        auto options = Options(port, "the-ticket-of-this-node");
        options.cloud_gateway = gateway.address();
        cyxwiz::servernode::GroupWorker worker(std::move(options));
        worker.Run();
        const auto status = worker.Status();
        INFO(status.text);
        REQUIRE(status.state == cyxwiz::servernode::GroupWorkerState::Finished);
        CHECK(status.rounds_joined == 3);
        CHECK(status.parts_fetched == 1);
        CHECK(status.bytes_fetched == content.size());
        CHECK(gateway.service.requests == 1);  // rounds 2 and 3 both lease it
        std::lock_guard<std::mutex> lock(coordinator.mutex);
        REQUIRE(coordinator.updates.size() == 3);
        CHECK(coordinator.updates[1].header.samples() == 6);
        CHECK(coordinator.updates[2].header.samples() == 6);
        CHECK_FALSE(fs::exists(node_data / "cyxwiz-node" / "groups" / "scripted-group"));
        CHECK(fs::exists(node_data / "cyxwiz-node" / "groups"));
        CHECK_FALSE(fs::exists(node_data / "groups"));  // beside the node's own folder: the owner's
    }

    SECTION("a part from CyxCloud that is not the file the job names ends the worker") {
        cyxwiz::server_node::test::FakeGateway gateway;
        gateway.service.content = "not the part";
        {
            std::lock_guard<std::mutex> lock(coordinator.mutex);
            coordinator.cloud_gateway = gateway.address();
            coordinator.cloud_sha256 = std::string(64, '0');
        }
        auto options = Options(port, "the-ticket-of-this-node");
        options.cloud_gateway = gateway.address();
        cyxwiz::servernode::GroupWorker worker(std::move(options));
        worker.Run();
        const auto status = worker.Status();
        CHECK(status.state == cyxwiz::servernode::GroupWorkerState::Failed);
        CHECK(status.text.find("SHA-256 differs") != std::string::npos);
        std::lock_guard<std::mutex> lock(coordinator.mutex);
        REQUIRE(coordinator.leaves.size() == 1);
        CHECK(coordinator.leaves[0].reason() == wire::LeaveRequest::REASON_DATA_ERROR);
    }

    SECTION("a job in rounds is refused on a node with a memory cap") {
        auto options = Options(port, "the-ticket-of-this-node");
        options.memory_cap_bytes = 1ull << 30;
        cyxwiz::servernode::GroupWorker worker(options);
        worker.Run();
        CHECK(worker.Status().state == cyxwiz::servernode::GroupWorkerState::Failed);
        CHECK(worker.Status().text.find("this job trains in rounds") != std::string::npos);
        std::lock_guard<std::mutex> lock(coordinator.mutex);
        REQUIRE(coordinator.leaves.size() == 1);
        CHECK(coordinator.leaves[0].reason() == wire::LeaveRequest::REASON_OUT_OF_MEMORY);
    }

    SECTION("Stop ends a worker that waits for a coordinator that is not there") {
        server->Shutdown();
        cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
        worker.Start();
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        CHECK(worker.Status().state == cyxwiz::servernode::GroupWorkerState::Joining);
        worker.Stop();
        CHECK(worker.Status().state == cyxwiz::servernode::GroupWorkerState::Finished);
        CHECK(worker.Status().text == "Stopped on this node");
    }

    SECTION("a worker the group went on without joins again and trains") {
        coordinator.away_worker = "worker-1";
        cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
        worker.Run();
        const auto status = worker.Status();
        INFO(status.text);
        CHECK(status.state == cyxwiz::servernode::GroupWorkerState::Finished);
        CHECK(coordinator.joins == 2);
        CHECK(status.rounds_joined == 3);
    }

    SECTION("Stop ends a worker that waits for a round the coordinator has not opened") {
        coordinator.hold_next_round.store(true);
        cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
        worker.Start();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (worker.Status().state != cyxwiz::servernode::GroupWorkerState::WaitingForRound &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        REQUIRE(worker.Status().state == cyxwiz::servernode::GroupWorkerState::WaitingForRound);
        std::this_thread::sleep_for(std::chrono::milliseconds(300));  // NextRound is open and held
        const auto stop_started = std::chrono::steady_clock::now();
        worker.Stop();
        const auto stop_took = std::chrono::steady_clock::now() - stop_started;
        CHECK(stop_took < std::chrono::seconds(5));
        CHECK(worker.Status().state == cyxwiz::servernode::GroupWorkerState::Finished);
        CHECK(worker.Status().text == "Stopped on this node");
        coordinator.hold_next_round.store(false);
    }

    server->Shutdown();
    fs::remove_all(work, ec);
}

TEST_CASE("A memory cap on a command line is whole megabytes above 0", "[group][worker]") {
    uint64_t bytes = 7;
    CHECK(cyxwiz::servernode::ParseMemoryCapMb("3072", bytes));
    CHECK(bytes == 3072ull << 20);
    for (const char* text : {"", "0", "-1", "3 GB", "3.5", "99999999999999999999", "17592186044416"}) {
        INFO(text);
        CHECK_FALSE(cyxwiz::servernode::ParseMemoryCapMb(text, bytes));
    }
    CHECK(bytes == 3072ull << 20);
}

TEST_CASE("A pipeline stage worker trains its stage over the stage link", "[group][worker][pipeline]") {
    const fs::path work = fs::temp_directory_path() / "cyxwiz_stage_worker_test";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work);
    const fs::path rows = work / "stage_rows.parquet";
    REQUIRE(cyxwiz::test::WritePipelineRows(rows, ScriptedStageCoordinator::kRows));
    ScriptedStageCoordinator coordinator(cyxwiz::test::PipelineGraph(ScriptedStageCoordinator::kBatch, 7), rows.string());
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&coordinator);
    auto server = builder.BuildAndStart();
    REQUIRE(server);

    SECTION("as the first stage it trains the rows it is given and sends its outputs and its state") {
        coordinator.first = true;
        cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
        worker.Run();
        const auto status = worker.Status();
        INFO(status.text);
        std::lock_guard<std::mutex> lock(coordinator.mutex);
        INFO(coordinator.problem);
        CHECK(coordinator.problem.empty());
        REQUIRE(status.state == cyxwiz::servernode::GroupWorkerState::Finished);
        CHECK(status.text == "completed: the script is over");
        CHECK(coordinator.protocol_version == 3);
        CHECK((status.stage == 0 && status.stages == 2 && status.stage_steps == ScriptedStageCoordinator::kSteps));
        CHECK(status.last_loss == 1.5 - 0.25 * 3);
        CHECK(coordinator.checkpoints == std::vector<uint64_t>{2, 3});
        CHECK(coordinator.restores == std::vector<uint64_t>{0});
        CHECK(status.stage_restores == 0);  // as it was built: nothing was put back
        REQUIRE(coordinator.descriptions.size() == 1);
        const wire::ModelDescription& description = coordinator.descriptions[0];
        CHECK(std::vector<uint64_t>(description.stage_input_shape().begin(), description.stage_input_shape().end()) ==
              std::vector<uint64_t>{cyxwiz::test::kPipelineFeatures});
        CHECK(std::vector<uint64_t>(description.stage_output_shape().begin(), description.stage_output_shape().end()) ==
              std::vector<uint64_t>{32});
        REQUIRE(description.layout_size() == 2);
        for (const auto& segment : description.layout()) CHECK(segment.name().rfind("layer0.", 0) == 0);
        CHECK(description.warm_up_steps() == 0);
        CHECK(coordinator.leaves.empty());
    }

    SECTION("as the last stage it gives its loss and the gradient of its input") {
        coordinator.first = false;
        cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
        worker.Run();
        const auto status = worker.Status();
        INFO(status.text);
        std::lock_guard<std::mutex> lock(coordinator.mutex);
        INFO(coordinator.problem);
        CHECK(coordinator.problem.empty());
        REQUIRE(status.state == cyxwiz::servernode::GroupWorkerState::Finished);
        CHECK((status.stage == 1 && status.stage_steps == 2));
        CHECK(coordinator.losses.size() == 2);
        CHECK(coordinator.checkpoints == std::vector<uint64_t>{2});
        REQUIRE(coordinator.descriptions.size() == 1);
        const wire::ModelDescription& description = coordinator.descriptions[0];
        CHECK(std::vector<uint64_t>(description.stage_input_shape().begin(), description.stage_input_shape().end()) ==
              std::vector<uint64_t>{32});
        for (const auto& segment : description.layout()) CHECK((segment.name().rfind("layer2.", 0) == 0 || segment.name().rfind("layer4.", 0) == 0));
    }

    SECTION("an activation that does not fit the stage fails the worker, which leaves") {
        coordinator.first = false;
        coordinator.misfit = true;
        cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
        worker.Run();
        const auto status = worker.Status();
        INFO(status.text);
        CHECK(status.state == cyxwiz::servernode::GroupWorkerState::Failed);
        CHECK(status.text.find("this stage takes float32 [1 to 8 rows, 32]") != std::string::npos);
        CHECK(status.stage_steps == 0);
        std::lock_guard<std::mutex> lock(coordinator.mutex);
        CHECK(coordinator.leaves.size() == 1);
    }

    SECTION("a worker whose link is lost and never comes back gives up in the time the job gives") {
        coordinator.first = false;
        coordinator.break_checkpoint = true;
        coordinator.gone = true;
        coordinator.rejoin_seconds = 1.5;
        cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
        const auto started = std::chrono::steady_clock::now();
        worker.Run();
        CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(20));
        const auto status = worker.Status();
        INFO(status.text);
        CHECK(status.state == cyxwiz::servernode::GroupWorkerState::Failed);
        CHECK(status.text.find("did not come back within 1.5 s") != std::string::npos);
        CHECK(status.stage_steps == 2);
        CHECK(coordinator.joins > 1);
        CHECK(coordinator.checkpoints.empty());
    }

    // Whatever breaks, the worker ends with the state of the run that nothing broke.
    const auto ends_the_same = [&](std::vector<ScriptedLink> links, std::vector<uint64_t> restores, size_t opened) {
        coordinator.last_step = 4;
        const auto run = [&] {
            cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
            worker.Run();
            INFO(worker.Status().text);
            std::lock_guard<std::mutex> lock(coordinator.mutex);
            INFO(coordinator.problem);
            CHECK(coordinator.problem.empty());
            CHECK(coordinator.leaves.empty());
            CHECK(worker.Status().state == cyxwiz::servernode::GroupWorkerState::Finished);
            CHECK(worker.Status().stage_restores == coordinator.restores.size() - 1);
            CHECK(worker.Status().stage_steps == (coordinator.first ? ScriptedStageCoordinator::kSteps : 4));
        };
        run();
        const std::string state = coordinator.stored_state;
        const std::string optimizer = coordinator.stored_optimizer;
        const std::vector<double> losses = coordinator.losses;
        REQUIRE_FALSE(state.empty());
        coordinator.checkpoints.clear();
        coordinator.restores.clear();
        coordinator.losses.clear();
        coordinator.links_opened = 0;
        coordinator.links = std::move(links);
        run();
        CHECK(coordinator.stored_state == state);
        CHECK(coordinator.stored_optimizer == optimizer);
        CHECK(coordinator.restores == restores);
        CHECK(coordinator.links_opened == opened);
        // The step's loss again, for each it trained again.
        if (!losses.empty()) CHECK(coordinator.losses.back() == losses.back());
    };

    SECTION("the last stage goes on from the checkpoint after its link broke in a step") {
        coordinator.first = false;
        ends_the_same({{.breaks_at = 3}}, {0, 2}, 2);
    }
    SECTION("the last stage goes back when another stage dropped") {
        coordinator.first = false;
        ends_the_same({{.breaks_at = 4, .stale = true}}, {0, 2}, 2);
    }
    SECTION("the first stage goes back with the rows it had left") {
        coordinator.first = true;
        ends_the_same({{.breaks_at = 3}}, {0, 2}, 2);
    }
    SECTION("the first stage goes back when another stage dropped") {
        coordinator.first = true;
        ends_the_same({{.breaks_at = 3, .stale = true}}, {0, 2}, 2);
    }
    SECTION("before the first checkpoint the stage is built again and starts over") {
        coordinator.first = false;
        ends_the_same({{.breaks_at = 2}}, {0, 0}, 2);
    }
    SECTION("the first stage starts over too") {
        coordinator.first = true;
        ends_the_same({{.breaks_at = 2, .stale = true}}, {0, 0}, 2);
    }
    SECTION("a state that breaks off or is damaged on the way is taken again") {
        coordinator.first = false;
        ends_the_same({{.breaks_at = 3}, {.cuts_restore = true}, {.damages = true}}, {0, 2}, 4);
    }
    SECTION("a new process takes the state into the stage it builds") {
        // The process before trained two steps and is gone.
        coordinator.first = false;
        ends_the_same({}, {0}, 1);
        const std::string state = coordinator.stored_state;
        coordinator.checkpoints.clear();
        coordinator.last_step = 2;
        {
            cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
            worker.Run();
        }
        coordinator.last_step = 4;
        cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
        worker.Run();
        CHECK(worker.Status().state == cyxwiz::servernode::GroupWorkerState::Finished);
        CHECK(worker.Status().stage_restores == 1);
        CHECK(coordinator.restores.back() == 2);
        CHECK(coordinator.stored_state == state);
        CHECK(coordinator.problem.empty());
    }

    SECTION("a step that comes before the state is refused, and nothing is trained") {
        coordinator.first = false;
        coordinator.links = {{.skips_restore = true}};
        cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
        worker.Run();
        CHECK(worker.Status().state == cyxwiz::servernode::GroupWorkerState::Failed);
        CHECK(worker.Status().text.find("out of turn") != std::string::npos);
        CHECK(worker.Status().stage_steps == 0);
    }

    SECTION("a worker that comes back to another job leaves it") {
        coordinator.first = false;
        coordinator.other_job = true;
        coordinator.links = {{.breaks_at = 1}};
        cyxwiz::servernode::GroupWorker worker(Options(port, "the-ticket-of-this-node"));
        worker.Run();
        CHECK(worker.Status().state == cyxwiz::servernode::GroupWorkerState::Failed);
        CHECK(worker.Status().text.find("another stage") != std::string::npos);
        std::lock_guard<std::mutex> lock(coordinator.mutex);
        REQUIRE(coordinator.leaves.size() == 1);
        CHECK(coordinator.leaves[0].reason() == wire::LeaveRequest::REASON_SHUTDOWN);  // the job waits for another worker
    }

    SECTION("a memory cap refuses a stage that needs more, before it is built, and says why") {
        coordinator.first = false;
        auto options = Options(port, "the-ticket-of-this-node");
        options.memory_cap_bytes = 8192;
        cyxwiz::servernode::GroupWorker worker(options);
        worker.Run();
        const auto status = worker.Status();
        INFO(status.text);
        CHECK(status.state == cyxwiz::servernode::GroupWorkerState::Failed);
        CHECK(status.text.find("need about") != std::string::npos);
        CHECK(status.text.find("this node allows") != std::string::npos);
        std::lock_guard<std::mutex> lock(coordinator.mutex);
        CHECK(coordinator.descriptions.empty());
        REQUIRE(coordinator.leaves.size() == 1);
        CHECK(coordinator.leaves[0].reason() == wire::LeaveRequest::REASON_OUT_OF_MEMORY);
        CHECK(coordinator.leaves[0].text() == status.text);
    }

    SECTION("a stage under its memory cap trains, and what it held is known") {
        coordinator.first = false;
        auto options = Options(port, "the-ticket-of-this-node");
        options.memory_cap_bytes = 256ull << 20;
        cyxwiz::servernode::GroupWorker worker(options);
        worker.Run();
        const auto status = worker.Status();
        INFO(status.text);
        CHECK(status.state == cyxwiz::servernode::GroupWorkerState::Finished);
        CHECK(status.stage_memory_estimate > 0);
        CHECK(status.stage_memory_peak > 0);
        CHECK(status.stage_memory_peak <= options.memory_cap_bytes);
    }

    server->Shutdown();
    fs::remove_all(work, ec);
}
