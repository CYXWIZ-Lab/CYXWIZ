// gRPC first: it brings in the Windows socket headers, which need macros that
// headers included further down remove.
#include <grpcpp/grpcpp.h>
#include <training_group.grpc.pb.h>

#include "group_worker.h"

#include "common/server_address.h"
#include "core/execution_device_preferences.h"
#include "core/graph_document.h"
#include "core/pipeline_stage_session.h"
#include "core/round_training_session.h"
#include "core/round_update_codec.h"
#include "core/sha256_digest.h"
#include "cloud_dataset_fetcher.h"
#include "core/path_text.h"
#include "node_data_dir.h"
#include "node_group_state.h"
#include "node_job_route.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace cyxwiz::servernode {

namespace {

namespace pb = cyxwiz::protocol;
using Clock = std::chrono::steady_clock;

// 3: rounds, and pipeline jobs whose stages can be restored (StageRestore).
constexpr uint32_t kProtocolVersion = 3;
constexpr int kCallSeconds = 30;          // a short call (join, describe, report, leave)
constexpr int kTransferSeconds = 15 * 60; // a state or an update on a slow link
// The most one step of a pipeline job carries in one tensor message.
constexpr uint64_t kMaxStepBytes = 256ull << 20;

std::string Sha256Of(const void* data, size_t bytes) {
    Sha256Hasher hasher;
    std::string digest;
    std::string error;
    if (!hasher.Update(std::string_view(static_cast<const char*>(data), bytes), error) || !hasher.Finish(digest, error)) {
        return {};
    }
    return digest;
}

std::string FloatBytes(const std::vector<float>& values) {
    std::string bytes(values.size() * sizeof(float), '\0');
    if (!values.empty()) std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

bool FloatsFrom(const std::string& bytes, std::vector<float>& values) {
    if (bytes.size() % sizeof(float) != 0) return false;
    values.resize(bytes.size() / sizeof(float));
    if (!values.empty()) std::memcpy(values.data(), bytes.data(), bytes.size());
    return true;
}

pb::StateKind KindOf(ModelStateRole role) {
    switch (role) {
        case ModelStateRole::Trainable: return pb::STATE_KIND_TRAINABLE;
        case ModelStateRole::Statistic: return pb::STATE_KIND_STATISTIC;
        case ModelStateRole::Frozen: return pb::STATE_KIND_FROZEN;
    }
    return pb::STATE_KIND_UNSPECIFIED;
}

pb::LeaveRequest::Reason ReasonOf(TrainingFailureKind kind) {
    switch (kind) {
        case TrainingFailureKind::OutOfMemory: return pb::LeaveRequest::REASON_OUT_OF_MEMORY;
        case TrainingFailureKind::DeviceError: return pb::LeaveRequest::REASON_DEVICE_ERROR;
        case TrainingFailureKind::DataError: return pb::LeaveRequest::REASON_DATA_ERROR;
        case TrainingFailureKind::Cancelled: return pb::LeaveRequest::REASON_OWNER_STOP;
        default: return pb::LeaveRequest::REASON_TRAINING_ERROR;
    }
}

// The Engine's tensor types on the wire: float32 and int32 only.
bool DataTypeOf(int wire, DataType& type) {
    switch (wire) {
        case pb::DATA_TYPE_FLOAT32: type = DataType::Float32; return true;
        case pb::DATA_TYPE_INT32: type = DataType::Int32; return true;
        default: return false;
    }
}

void PutTensor(const StageTensorBytes& tensor, pb::StageTensor& wire) {
    wire.set_type(tensor.type == DataType::Int32 ? pb::DATA_TYPE_INT32 : pb::DATA_TYPE_FLOAT32);
    for (const size_t dimension : tensor.shape) wire.add_shape(dimension);
}

// A tensor header from the network: its type, and its shape when every
// dimension is above 0 and the whole fits in `max_bytes`; else why not.
std::string TensorFrom(const pb::StageTensor& wire, uint64_t max_bytes, DataType& type, std::vector<size_t>& shape,
                       uint64_t& bytes) {
    if (!DataTypeOf(wire.type(), type)) return "a tensor that is neither float32 nor int32";
    if (wire.shape_size() == 0 || wire.shape_size() > 8) return "a tensor with no shape, or more than 8 dimensions";
    uint64_t count = 1;
    shape.clear();
    for (const uint64_t dimension : wire.shape()) {
        if (dimension == 0 || count > max_bytes / 4 / dimension) return "a tensor larger than a step carries";
        count *= dimension;
        shape.push_back(static_cast<size_t>(dimension));
    }
    bytes = count * 4;
    return {};
}

// The graph's one Data Input: the name the job's data parts stand for.
bool TrainingInputName(const std::string& graph_json, std::string& name, std::string& error) {
    GraphDocument graph;
    if (!ParseGraphDocument(graph_json, graph, error)) return false;
    std::vector<std::string> names;
    for (const auto& node : graph.nodes) {
        if (node.type != gui::NodeType::DataInput) continue;
        const auto found = node.parameters.find("dataset_name");
        if (found != node.parameters.end() && !found->second.empty()) names.push_back(found->second);
    }
    if (names.size() != 1) {
        error = "a group job's graph has exactly one Data Input (the coordinator owns validation); this one has " +
                std::to_string(names.size());
        return false;
    }
    name = names.front();
    return true;
}

// Where a group's data parts are kept on this node while it is in the group.
std::filesystem::path GroupDataDir(const std::string& group_id) {
    return NodeDataRoot() / "groups" / server_node::SafeCloudFileName(group_id.empty() ? "group" : group_id);
}

}  // namespace

bool ParseMemoryCapMb(const char* text, uint64_t& bytes) {
    const char* end = text + std::strlen(text);
    uint64_t megabytes = 0;
    const auto [last, problem] = std::from_chars(text, end, megabytes);
    if (problem != std::errc() || last != end || megabytes == 0 || megabytes > (UINT64_MAX >> 20)) return false;
    bytes = megabytes << 20;
    return true;
}

const char* GroupWorkerStateName(GroupWorkerState state) {
    switch (state) {
        case GroupWorkerState::NotStarted: return "Not in a group";
        case GroupWorkerState::Joining: return "Joining";
        case GroupWorkerState::BuildingModel: return "Building the model";
        case GroupWorkerState::MeasuringLink: return "Measuring the link";
        case GroupWorkerState::GettingModel: return "Getting the model";
        case GroupWorkerState::WaitingForRound: return "Waiting for the round";
        case GroupWorkerState::ReceivingState: return "Getting the model";
        case GroupWorkerState::Training: return "Training";
        case GroupWorkerState::SendingUpdate: return "Sending its update";
        case GroupWorkerState::Finished: return "Group finished";
        case GroupWorkerState::Removed: return "Removed from the group";
        case GroupWorkerState::Failed: return "Could not go on";
    }
    return "";
}

// One stay in a group: the connection, this node's place and its model.
class GroupWorker::Session {
public:
    explicit Session(GroupWorker& worker) : worker_(worker) {
        grpc::ChannelArguments arguments;
        // Pings go on while the stage link carries nothing: a stage waits for
        // minutes while another sends its state, and a router forgets a quiet
        // connection sooner. An answer can queue behind a state on a slow line.
        arguments.SetInt(GRPC_ARG_KEEPALIVE_TIME_MS, 30'000);
        arguments.SetInt(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, 60'000);
        arguments.SetInt(GRPC_ARG_HTTP2_MAX_PINGS_WITHOUT_DATA, 0);
        // gRPC waits up to two minutes between attempts by default: too long for
        // a node whose line is back while the group trains without it.
        arguments.SetInt(GRPC_ARG_MAX_RECONNECT_BACKOFF_MS, 10'000);
        stub_ = pb::TrainingGroupService::NewStub(protocol::CreateServerChannel(worker.options_.coordinator_address, arguments));
    }

    enum class Step { Ok, Retry, Rejoin, End };

    // A call's context, cancelled by Stop while it is open.
    struct Call {
        Call(GroupWorker& worker, int seconds) : worker(worker) {
            if (seconds > 0) context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(seconds));
            worker.Track(&context);
        }
        ~Call() { worker.Track(nullptr); }
        GroupWorker& worker;
        grpc::ClientContext context;
    };

    Step FromStatus(const grpc::Status& status, const char* what) {
        if (status.ok()) return Step::Ok;
        if (worker_.stop_.load()) return Step::End;
        if (status.error_code() == grpc::StatusCode::UNAUTHENTICATED) {
            spdlog::warn("Group worker: {}: the coordinator does not know this session ({}); joining again", what, status.error_message());
            return Step::Rejoin;
        }
        spdlog::warn("Group worker: {}: {} ({})", what, status.error_message(), static_cast<int>(status.error_code()));
        return Step::Retry;
    }

    Step Join() {
        worker_.Set(GroupWorkerState::Joining);
        pb::JoinRequest request;
        request.set_ticket(worker_.options_.ticket);
        request.set_node_version(worker_.options_.node_version);
        request.set_protocol_version(kProtocolVersion);
        pb::JoinResponse response;
        Call call(worker_, kCallSeconds);
        if (const Step step = FromStatus(stub_->Join(&call.context, request, &response), "join"); step != Step::Ok) {
            return step == Step::Rejoin ? Step::Retry : step;
        }
        if (response.refusal() != pb::GROUP_REFUSAL_NONE) {
            return Refused(response.refusal(), response.refusal_text());
        }
        worker_id_ = response.worker_id();
        token_ = response.session_token();
        uploads_ = response.uploads_initial_state();
        if (!joined_once_) {
            job_ = response.job();
            settings_ = response.settings();
            worker_number_ = response.worker_number();
            joined_once_ = true;
        } else if (response.job().group_id() != job_.group_id()) {
            worker_.Set(GroupWorkerState::Failed, "The coordinator now runs another group");
            return Step::End;
        } else if (Pipeline() && !SameStage(response.job())) {
            // Not an error of the job: a worker started anew can take this place.
            return Fail(pb::LeaveRequest::REASON_SHUTDOWN, "the coordinator now gives this node another stage, or the job another graph");
        }
        worker_.Update([&](GroupWorkerStatus& status) { status.group_id = job_.group_id(); });
        spdlog::info("Group worker: joined group {} as worker {}", job_.group_id(), worker_number_);
        return Step::Ok;
    }

    // Builds the model against the job's sample part and times a few steps.
    Step BuildModel() {
        if (session_) return Step::Ok;
        worker_.Set(GroupWorkerState::BuildingModel);
        if (worker_.options_.memory_cap_bytes > 0) {
            return Fail(pb::LeaveRequest::REASON_OUT_OF_MEMORY,
                        "this node has a memory cap, which is kept for a stage of a pipeline job only; this job trains in rounds");
        }
        std::string error;
        std::string sample_path;
        if (!TrainingInputName(job_.model_definition(), dataset_name_, error) || !PartFile(job_.sample(), sample_path, error)) {
            return Fail(pb::LeaveRequest::REASON_DATA_ERROR, error);
        }
        GraphTrainingJobRequest request;
        request.graph_json = job_.model_definition();
        request.dataset_files[dataset_name_] = sample_path;
        request.batch_size_override = static_cast<int>(job_.batch_size());
        RoundSessionOptions options;
        options.worker = worker_number_;
        options.schedule_total_steps = job_.schedule_total_steps();
        RoundFailure failure;
        SelectDevice();
        session_ = RoundTrainingSession::Open(request, options, failure);
        if (!session_) return Fail(ReasonOf(failure.kind), failure.text);
        const ModelStateLayout& layout = session_->Layout();
        worker_.Update([&](GroupWorkerStatus& status) { status.state_values = layout.exchanged_count; });

        // The warm-up: the coordinator divides samples by seconds itself.
        std::vector<float> theta(layout.exchanged_count);
        const std::vector<float>& built = session_->InitialState();
        for (const StateSegment& segment : layout.segments) {
            if (segment.role == ModelStateRole::Frozen) continue;
            std::copy_n(built.begin() + static_cast<std::ptrdiff_t>(segment.offset), segment.count,
                        theta.begin() + static_cast<std::ptrdiff_t>(segment.exchanged_offset));
        }
        RoundData data;
        data.leases.push_back({sample_path, 0, 0});
        RoundBudget budget;
        budget.max_steps = std::max<uint32_t>(1, settings_.warm_up_steps());
        RoundOutcome outcome;
        // Twice, and only the second is timed: in the first a GPU compiles its
        // programs, for seconds when its driver keeps no compiled copies, and
        // the group would take that for a slow node.
        for (int pass = 0; pass < 2; ++pass) {
            outcome = {};
            SelectDevice();
            if (!session_->TrainRound({0, 0, 0}, theta, data, budget, StopCallbacks(), outcome, failure)) {
                session_.reset();
                return Fail(ReasonOf(failure.kind), failure.text);
            }
        }
        warm_up_steps_ = outcome.steps;
        warm_up_samples_ = outcome.samples;
        warm_up_seconds_ = outcome.train_seconds;
        spdlog::info("Group worker: model built ({} values exchanged, layout {}); warm-up {} samples in {:.2f} s",
                     layout.exchanged_count, layout.hash, warm_up_samples_, warm_up_seconds_);
        return Step::Ok;
    }

    Step Describe() {
        const ModelStateLayout& layout = stage_ ? stage_->Layout() : session_->Layout();
        pb::ModelDescription request;
        request.set_worker_id(worker_id_);
        request.set_session_token(token_);
        request.set_layout_hash(layout.hash);
        for (const StateSegment& segment : layout.segments) {
            pb::StateSegment* sent = request.add_layout();
            sent->set_name(segment.name);
            for (const size_t dimension : segment.shape) sent->add_shape(dimension);
            sent->set_kind(KindOf(segment.role));
        }
        request.set_warm_up_steps(warm_up_steps_);
        request.set_warm_up_samples(warm_up_samples_);
        request.set_warm_up_seconds(warm_up_seconds_);
        if (stage_) {
            for (const size_t dimension : stage_->InputShape()) request.add_stage_input_shape(dimension);
            for (const size_t dimension : stage_->OutputShape()) request.add_stage_output_shape(dimension);
            request.set_device_name(stage_->DeviceName());
        }
        // The group's first worker defines the layout; the others wait for it.
        for (;;) {
            pb::ModelAccepted response;
            Call call(worker_, kCallSeconds);
            if (const Step step = FromStatus(stub_->DescribeModel(&call.context, request, &response), "describe the model");
                step != Step::Ok) {
                return step;
            }
            if (response.refusal() == pb::GROUP_REFUSAL_NONE) return Step::Ok;
            if (response.refusal() != pb::GROUP_REFUSAL_STALE) return Refused(response.refusal(), response.refusal_text());
            if (!worker_.Wait(0.5)) return Step::End;
        }
    }

    // The coordinator times everything; this side answers and sends.
    Step ProbeLink() {
        const uint64_t bytes = settings_.probe_bytes();
        if (bytes == 0) return Step::Ok;
        worker_.Set(GroupWorkerState::MeasuringLink);
        Call call(worker_, kTransferSeconds);
        auto stream = stub_->ProbeLink(&call.context);
        pb::ProbeMessage start;
        start.mutable_start()->set_worker_id(worker_id_);
        start.mutable_start()->set_session_token(token_);
        stream->Write(start);
        pb::ProbeMessage message;
        uint64_t received = 0;
        bool measured = false;
        pb::LinkMeasurement link;
        while (!measured && stream->Read(&message)) {
            switch (message.kind_case()) {
                case pb::ProbeMessage::kPing: {
                    pb::ProbeMessage pong;
                    pong.set_pong(message.ping());
                    stream->Write(pong);
                    break;
                }
                case pb::ProbeMessage::kData:
                    received += message.data().size();
                    break;
                case pb::ProbeMessage::kDone: {
                    pb::ProbeMessage got;
                    got.set_received(received);
                    bool open = stream->Write(got);
                    const std::string piece(PieceBytes(), '\x5a');
                    for (uint64_t sent = 0; open && sent < bytes;) {
                        const size_t size = static_cast<size_t>(std::min<uint64_t>(bytes - sent, piece.size()));
                        pb::ProbeMessage data;
                        data.set_data(piece.substr(0, size));
                        open = stream->Write(data);
                        sent += size;
                    }
                    pb::ProbeMessage done;
                    done.set_done(bytes);
                    if (open) stream->Write(done);
                    break;
                }
                case pb::ProbeMessage::kResult:
                    link = message.result();
                    measured = true;
                    break;
                default:
                    break;
            }
        }
        stream->WritesDone();
        if (const Step step = FromStatus(stream->Finish(), "measure the link"); step != Step::Ok) return step;
        if (!measured) return Step::Retry;
        worker_.Update([&](GroupWorkerStatus& status) {
            status.up_mbit = link.up_mbit();
            status.down_mbit = link.down_mbit();
            status.latency_ms = link.latency_ms();
        });
        spdlog::info("Group worker: link to the coordinator: up {:.1f} Mbit/s, down {:.1f} Mbit/s, round trip {:.1f} ms",
                     link.up_mbit(), link.down_mbit(), link.latency_ms());
        return Step::Ok;
    }

    Step ExchangeInitialState() {
        worker_.Set(GroupWorkerState::GettingModel);
        const ModelStateLayout& layout = session_->Layout();
        if (uploads_) {
            const std::string bytes = FloatBytes(session_->InitialState());
            pb::StateReceipt receipt;
            Call call(worker_, kTransferSeconds);
            auto writer = stub_->UploadInitialState(&call.context, &receipt);
            pb::StatePiece piece;
            pb::StateHeader* header = piece.mutable_header();
            header->set_worker_id(worker_id_);
            header->set_session_token(token_);
            header->set_layout_hash(layout.hash);
            header->set_bytes(bytes.size());
            header->set_sha256(Sha256Of(bytes.data(), bytes.size()));
            bool open = writer->Write(piece);
            for (size_t offset = 0; open && offset < bytes.size(); offset += PieceBytes()) {
                pb::StatePiece data;
                data.set_data(bytes.substr(offset, PieceBytes()));
                open = writer->Write(data);
            }
            writer->WritesDone();
            if (const Step step = FromStatus(writer->Finish(), "send the starting state"); step != Step::Ok) return step;
            if (receipt.refusal() != pb::GROUP_REFUSAL_NONE) {
                return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR, "the starting state was refused: " + receipt.refusal_text());
            }
            return Step::Ok;
        }
        // The first worker may still be sending it.
        for (;;) {
            pb::InitialStateRequest request;
            request.set_worker_id(worker_id_);
            request.set_session_token(token_);
            Call call(worker_, kTransferSeconds);
            auto reader = stub_->DownloadInitialState(&call.context, request);
            pb::StatePiece piece;
            pb::StateHeader header;
            std::string bytes;
            while (reader->Read(&piece)) {
                if (piece.has_header()) header = piece.header();
                else bytes += piece.data();
            }
            const grpc::Status status = reader->Finish();
            if (status.error_code() == grpc::StatusCode::FAILED_PRECONDITION) {
                if (!worker_.Wait(0.5)) return Step::End;
                continue;
            }
            if (const Step step = FromStatus(status, "get the starting state"); step != Step::Ok) return step;
            std::vector<float> state;
            std::string error;
            if (header.layout_hash() != layout.hash || bytes.size() != header.bytes() ||
                Sha256Of(bytes.data(), bytes.size()) != header.sha256() || !FloatsFrom(bytes, state)) {
                spdlog::warn("Group worker: the starting state arrived damaged; asking again");
                return Step::Retry;
            }
            if (!session_->LoadInitialState(state, error)) return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR, error);
            return Step::Ok;
        }
    }

    bool Pipeline() const { return job_.has_pipeline(); }

    // A pipeline job: builds this worker's stage against the job's sample
    // part. No warm-up: a step before the first would change the weights.
    Step BuildStage() {
        if (stage_) return Step::Ok;
        worker_.Set(GroupWorkerState::BuildingModel);
        std::string error;
        std::string sample_path;
        if (!TrainingInputName(job_.model_definition(), dataset_name_, error) || !PartFile(job_.sample(), sample_path, error)) {
            return Fail(pb::LeaveRequest::REASON_DATA_ERROR, error);
        }
        GraphTrainingJobRequest request;
        request.graph_json = job_.model_definition();
        request.dataset_files[dataset_name_] = sample_path;
        request.batch_size_override = static_cast<int>(job_.batch_size());
        const pb::PipelineStage& plan = job_.pipeline();
        PipelineStageOptions options;
        options.range = {plan.first_layer(), plan.end_layer()};
        options.model_seed = plan.model_seed();
        options.memory_cap_bytes = worker_.options_.memory_cap_bytes;
        RoundFailure failure;
        SelectDevice();
        stage_ = PipelineStageSession::Open(request, options, failure);
        if (!stage_) return Fail(ReasonOf(failure.kind), failure.text);
        worker_.Update([&](GroupWorkerStatus& status) {
            status.state_values = stage_->Layout().total_count;
            status.stage = plan.stage();
            status.stages = plan.stages();
            status.stage_memory_estimate = stage_->EstimatedMemoryBytes();
            status.stage_memory_peak = stage_->PeakMemoryBytes();
        });
        spdlog::info("Group worker: stage {} of {} built (layers {} to {}, {} values, layout {})", plan.stage() + 1,
                     plan.stages(), plan.first_layer(), plan.end_layer(), stage_->Layout().total_count, stage_->Layout().hash);
        return Step::Ok;
    }

    // A pipeline job's stream: every step's traffic, until the job ends or the
    // stream does (Step::Rejoin: the stage goes on from the job's checkpoint).
    Step StageLink() {
        worker_.Set(GroupWorkerState::GettingModel);
        link_finished_ = false;
        Call call(worker_, 0);  // as long as the job
        auto stream = stub_->StageLink(&call.context);
        const Step step = TrainOver(*stream);
        // A call is finished once: FinishLink and TakeEnd have done it.
        if (!link_finished_) {
            call.context.TryCancel();
            stream->Finish();
        }
        return step;
    }

    // A pipeline worker without its link gives up once the job no longer waits
    // for it: the coordinator may be gone for good.
    bool AwayTooLong() {
        if (!away_since_) return false;
        const double limit = job_.pipeline().rejoin_seconds();
        if (std::chrono::duration<double>(Clock::now() - *away_since_).count() < limit) return false;
        char seconds[32];
        std::snprintf(seconds, sizeof(seconds), "%g", limit);
        const std::string text = std::string("The link to the coordinator was lost, and did not come back within ") + seconds +
                                 " s; the job's last checkpoint is with the coordinator";
        spdlog::error("Group worker: {}", text);
        worker_.Set(GroupWorkerState::Failed, text);
        return true;
    }
    // The coordinator ended the last link itself, and waits for this node.
    bool ExpectedBack() { return std::exchange(expected_back_, false); }

    // One round: wait for it, train, send. Step::Ok means "ask for the next".
    Step Round() {
        worker_.Set(GroupWorkerState::WaitingForRound);
        pb::RoundHeader header;
        std::string state_bytes;
        Clock::time_point header_at;
        {
            pb::NextRoundRequest request;
            request.set_worker_id(worker_id_);
            request.set_session_token(token_);
            request.set_last_round_seen(last_round_);
            Call call(worker_, 0);  // waits as long as the round takes to open
            auto reader = stub_->NextRound(&call.context, request);
            pb::RoundPiece piece;
            bool got_header = false;
            while (reader->Read(&piece)) {
                if (piece.has_header()) {
                    header = piece.header();
                    got_header = true;
                    header_at = Clock::now();
                    state_bytes.reserve(header.state_bytes());
                    if (!header.removed() && !header.job_ending()) worker_.Set(GroupWorkerState::ReceivingState);
                } else {
                    state_bytes += piece.data();
                }
            }
            if (const Step step = FromStatus(reader->Finish(), "wait for the round"); step != Step::Ok) return step;
            if (!got_header) return Step::Retry;
        }
        if (header.removed() && header.removal() == pb::GROUP_REFUSAL_STALE) {
            // Out only because it was away (a lost line, a PC that slept).
            spdlog::warn("Group worker: the group went on without this node ({}); joining again", header.removal_text());
            return Step::Rejoin;
        }
        if (header.removed()) {
            worker_.Set(GroupWorkerState::Removed, header.removal_text());
            return Step::End;
        }
        if (header.job_ending()) {
            worker_.Set(GroupWorkerState::Finished, header.removal_text());
            return Step::End;
        }
        const ModelStateLayout& layout = session_->Layout();
        std::vector<float> theta;
        if (header.layout_hash() != layout.hash || state_bytes.size() != header.state_bytes() ||
            Sha256Of(state_bytes.data(), state_bytes.size()) != header.state_sha256() || !FloatsFrom(state_bytes, theta)) {
            spdlog::warn("Group worker: round {}: the state arrived damaged; asking again", header.round());
            return Step::Retry;
        }
        state_bytes.clear();
        state_bytes.shrink_to_fit();

        RoundData data;
        std::string error;
        for (const pb::RowLease& lease : header.leases()) {
            std::string path;
            if (!PartFile(lease.chunk(), path, error)) return Fail(pb::LeaveRequest::REASON_DATA_ERROR, error);
            data.leases.push_back({path, lease.row_offset(), lease.rows()});
        }
        // Stop training in time for the update to arrive: the last upload's
        // duration, doubled, is kept back from what the coordinator allows.
        const double received_seconds = std::chrono::duration<double>(Clock::now() - header_at).count();
        RoundBudget budget;
        budget.max_steps = header.max_steps();
        budget.train_seconds = header.train_seconds();
        if (header.report_within_seconds() > 0.0) {
            const double room = header.report_within_seconds() - received_seconds - 2.0 * last_send_seconds_ - 1.0;
            budget.train_seconds = std::clamp(room, 0.5, std::max(0.5, header.train_seconds()));
        }

        worker_.Set(GroupWorkerState::Training);
        worker_.Update([&](GroupWorkerStatus& status) {
            status.round = header.round();
            status.steps_this_round = 0;
            status.samples_this_round = 0;
        });
        bool abandon = false;
        RoundCallbacks callbacks = StopCallbacks();
        Clock::time_point next_report = Clock::now() + std::chrono::seconds(std::max<uint32_t>(1, settings_.progress_seconds()));
        callbacks.should_stop = [&] { return worker_.stop_.load() || abandon; };
        callbacks.on_progress = [&](uint64_t steps, uint64_t samples, double loss) {
            worker_.Update([&](GroupWorkerStatus& status) {
                status.steps_this_round = steps;
                status.samples_this_round = samples;
                status.last_loss = loss;
            });
            if (Clock::now() < next_report) return;
            next_report = Clock::now() + std::chrono::seconds(std::max<uint32_t>(1, settings_.progress_seconds()));
            pb::RoundProgress progress;
            progress.set_worker_id(worker_id_);
            progress.set_session_token(token_);
            progress.set_round(header.round());
            progress.set_attempt(header.attempt());
            progress.set_stage(pb::ROUND_STAGE_TRAINING);
            progress.set_steps(steps);
            progress.set_samples(samples);
            progress.set_last_loss(loss);
            pb::RoundDirective directive;
            grpc::ClientContext context;
            context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
            if (stub_->ReportProgress(&context, progress, &directive).ok() &&
                directive.action() != pb::RoundDirective::ACTION_CONTINUE &&
                directive.action() != pb::RoundDirective::ACTION_STOP_AND_REPORT) {
                abandon = true;  // the round is over, or this node is out: NextRound says which
            }
        };
        RoundOutcome outcome;
        RoundFailure failure;
        SelectDevice();
        const bool trained = session_->TrainRound({header.round(), header.global_epoch(), header.global_step()}, theta, data,
                                                  budget, callbacks, outcome, failure);
        if (!trained) {
            if (abandon && !worker_.stop_.load()) return Step::Ok;
            if (worker_.stop_.load()) return Step::End;
            return Fail(ReasonOf(failure.kind), failure.text);
        }
        last_round_ = header.round();
        const double speed = outcome.train_seconds > 0.0 ? static_cast<double>(outcome.samples) / outcome.train_seconds : 0.0;
        worker_.Update([&](GroupWorkerStatus& status) {
            status.steps_this_round = outcome.steps;
            status.samples_this_round = outcome.samples;
            status.samples_per_second = speed;
            status.last_loss = outcome.last_loss;
        });

        // The update on the wire: the decode tables, then the tensors.
        worker_.Set(GroupWorkerState::SendingUpdate);
        const UpdateWire wire = settings_.update_encoding() == pb::UPDATE_ENCODING_INT8 ? UpdateWire::Int8 : UpdateWire::Float32;
        EncodedUpdate encoded;
        if (!EncodeUpdate(outcome.delta, layout, wire, encoded, error)) return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR, error);
        std::string bytes(encoded.tables.size() * sizeof(Int8Table) + encoded.bytes.size(), '\0');
        if (!encoded.tables.empty()) std::memcpy(bytes.data(), encoded.tables.data(), encoded.tables.size() * sizeof(Int8Table));
        if (!encoded.bytes.empty()) {
            std::memcpy(bytes.data() + encoded.tables.size() * sizeof(Int8Table), encoded.bytes.data(), encoded.bytes.size());
        }
        const auto send_start = Clock::now();
        pb::UpdateReceipt receipt;
        Call call(worker_, kTransferSeconds);
        auto writer = stub_->SubmitUpdate(&call.context, &receipt);
        pb::UpdatePiece first;
        pb::UpdateHeader* update = first.mutable_header();
        update->set_worker_id(worker_id_);
        update->set_session_token(token_);
        update->set_round(header.round());
        update->set_attempt(header.attempt());
        update->set_layout_hash(layout.hash);
        update->set_base_state_sha256(header.state_sha256());
        update->set_encoding(wire == UpdateWire::Int8 ? pb::UPDATE_ENCODING_INT8 : pb::UPDATE_ENCODING_FLOAT32);
        update->set_tables(static_cast<uint32_t>(encoded.tables.size()));
        update->set_bytes(bytes.size());
        update->set_sha256(Sha256Of(bytes.data(), bytes.size()));
        update->set_samples(outcome.samples);
        update->set_steps(outcome.steps);
        update->set_last_loss(outcome.last_loss);
        update->set_learning_rate(outcome.learning_rate);
        for (const uint64_t rows : outcome.rows_done) update->add_rows_done(rows);
        update->mutable_timing()->set_receive_seconds(received_seconds);
        update->mutable_timing()->set_train_seconds(outcome.train_seconds);
        bool open = writer->Write(first);
        for (size_t offset = 0; open && offset < bytes.size(); offset += PieceBytes()) {
            pb::UpdatePiece piece;
            piece.set_data(bytes.substr(offset, PieceBytes()));
            open = writer->Write(piece);
        }
        writer->WritesDone();
        const Step sent = FromStatus(writer->Finish(), "send the update");
        last_send_seconds_ = std::chrono::duration<double>(Clock::now() - send_start).count();
        if (sent != Step::Ok) return sent;
        if (receipt.accepted()) {
            worker_.Update([](GroupWorkerStatus& status) { ++status.rounds_joined; });
            spdlog::info("Group worker: round {}: {} steps, {} samples, loss {:.4f}, update sent in {:.2f} s", header.round(),
                         outcome.steps, outcome.samples, outcome.last_loss, last_send_seconds_);
        } else {
            worker_.Update([](GroupWorkerStatus& status) { ++status.updates_refused; });
            spdlog::warn("Group worker: round {}: the update was not taken: {}", header.round(), receipt.refusal_text());
        }
        return Step::Ok;
    }

    // An error nothing below caught (out of memory, a device or data library throwing): the node
    // leaves the group and reports it, instead of the exception ending the whole daemon.
    void Abort(const std::string& what) {
        const std::string text = "The group worker stopped on an error: " + what;
        spdlog::error("Group worker: {}", text);
        try {
            Leave(pb::LeaveRequest::REASON_TRAINING_ERROR, text);
        } catch (...) {
            // Leaving is a courtesy; the coordinator also drops a worker that stops answering.
        }
        worker_.Set(GroupWorkerState::Failed, text);
    }

    void Leave(pb::LeaveRequest::Reason reason, const std::string& text) {
        if (worker_id_.empty()) return;
        pb::LeaveRequest request;
        request.set_worker_id(worker_id_);
        request.set_session_token(token_);
        request.set_reason(reason);
        request.set_text(text);
        pb::LeaveResponse response;
        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
        stub_->Leave(&context, request, &response);
    }

private:
    Step Fail(pb::LeaveRequest::Reason reason, const std::string& text) {
        spdlog::error("Group worker: {}", text);
        Leave(reason, text);
        worker_.Set(GroupWorkerState::Failed, text);
        return Step::End;
    }

    // The coordinator refused this node, or said that the job is over.
    Step Refused(pb::GroupRefusal refusal, const std::string& text) {
        if (joined_once_ && refusal == pb::GROUP_REFUSAL_JOB_ENDED) {
            worker_.Set(GroupWorkerState::Finished, text);
        } else {
            worker_.Set(GroupWorkerState::Failed, "The group did not take this node: " + text);
        }
        return Step::End;
    }

    // Whether the job this node comes back to is the one its stage was built
    // for. How long to wait for each other may have changed.
    bool SameStage(const pb::GroupJobSpec& job) {
        const pb::PipelineStage& before = job_.pipeline();
        const pb::PipelineStage& now = job.pipeline();
        const bool same = job.model_definition() == job_.model_definition() && job.batch_size() == job_.batch_size() &&
                          now.stage() == before.stage() && now.first_layer() == before.first_layer() &&
                          now.end_layer() == before.end_layer() && now.model_seed() == before.model_seed();
        job_.mutable_pipeline()->set_rejoin_seconds(now.rejoin_seconds());
        return same;
    }

    void SelectDevice() {
        if (worker_.options_.select_device) {
            worker_.options_.select_device();
        } else if (const auto route = NodeJobRoute()) {
            // Every training run takes the pending selection with it.
            SetPendingExecutionDeviceSelection(route->type, route->device_id);
        }
    }

    RoundCallbacks StopCallbacks() {
        RoundCallbacks callbacks;
        callbacks.should_stop = [this] { return worker_.stop_.load(); };
        return callbacks;
    }

    size_t PieceBytes() const { return std::clamp<size_t>(settings_.piece_bytes(), 64 * 1024, 2 * 1024 * 1024); }

    using StageStream = grpc::ClientReaderWriter<pb::StageMessage, pb::StageMessage>;

    // Where this stage is over one stage link.
    struct StageRun {
        bool restored = false;    // it holds the state the steps go on from
        uint64_t next_step = 1;   // the first stage: the step it forwards next
        uint64_t steps = 0;       // steps trained (optimizer steps taken)
        bool in_flight = false;   // a step's forward went out and its backward has not come
        uint64_t step = 0;        // the step in flight
        bool finishing = false;   // the last step is in flight or done
        double backward_seconds = 0.0;  // the first stage: its last backward and optimizer step
    };

    Step TrainOver(StageStream& stream) {
        pb::StageMessage start;
        start.mutable_start()->set_worker_id(worker_id_);
        start.mutable_start()->set_session_token(token_);
        if (!stream.Write(start)) return FinishLink(stream, "start the stage link");
        StageRun run;
        pb::StageMessage message;
        Step step = Step::Ok;
        while (step == Step::Ok) {
            // The first stage starts each step itself once it has rows for it.
            if (run.restored && stage_->IsFirst() && !run.in_flight && !run.finishing && stage_->StepsReady() > 0) {
                step = SendForward(stream, run);
                continue;
            }
            step = Receive(stream, message, "the stage link");
            if (step != Step::Ok) break;
            const auto kind = message.kind_case();
            if (kind == pb::StageMessage::kRestore && !run.restored) {
                step = TakeRestore(stream, message.restore(), run);
            } else if (kind == pb::StageMessage::kWork && run.restored) {
                step = TakeWork(message.work(), run);
            } else if (kind == pb::StageMessage::kForward && run.restored) {
                step = TakeForward(stream, message.forward(), run);
            } else if (kind == pb::StageMessage::kBackward && run.restored) {
                step = TakeBackward(stream, message.backward(), run);
            } else {
                step = OutOfTurn(message);
            }
        }
        return step;
    }

    Step OutOfTurn(const pb::StageMessage& message) {
        return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR,
                    "the coordinator sent a stage message out of turn (" + std::to_string(static_cast<int>(message.kind_case())) + ")");
    }

    // The next message of the stream; the coordinator's end of it and a broken
    // one are taken care of here.
    Step Receive(StageStream& stream, pb::StageMessage& message, const char* what) {
        if (!stream.Read(&message)) return FinishLink(stream, what);
        away_since_.reset();
        return message.has_end() ? TakeEnd(stream, message.end()) : Step::Ok;
    }

    Step TakeEnd(StageStream& stream, const pb::StageEnd& end) {
        stream.WritesDone();
        stream.Finish();
        link_finished_ = true;
        if (!end.removed() && end.refusal() == pb::GROUP_REFUSAL_STALE) {
            spdlog::warn("Group worker: the job goes back to its last checkpoint: {}", end.text());
            away_since_ = Clock::now();
            expected_back_ = true;
            return Step::Rejoin;
        }
        worker_.Set(end.removed() ? GroupWorkerState::Removed : GroupWorkerState::Finished, end.text());
        spdlog::info("Group worker: the pipeline job ended: {}", end.text());
        return Step::End;
    }

    // The stream takes or gives no more. What it still holds is read first: the
    // coordinator may have said why, and a call with unread messages does not finish.
    Step FinishLink(StageStream& stream, const char* what) {
        pb::StageMessage message;
        while (stream.Read(&message)) {
            if (message.has_end()) return TakeEnd(stream, message.end());
        }
        const grpc::Status status = stream.Finish();
        link_finished_ = true;
        if (worker_.stop_.load()) return Step::End;
        spdlog::warn("Group worker: {}: the link to the coordinator ended ({}); joining again", what,
                     status.ok() ? "closed" : status.error_message());
        if (!away_since_) away_since_ = Clock::now();
        expected_back_ = false;
        return Step::Rejoin;
    }

    // Reads the data pieces of a message that announced `bytes`.
    Step ReadPieces(StageStream& stream, uint64_t bytes, std::string& data, const char* what) {
        data.clear();
        data.reserve(static_cast<size_t>(bytes));
        pb::StageMessage piece;
        while (data.size() < bytes) {
            if (const Step step = Receive(stream, piece, what); step != Step::Ok) return step;
            if (!piece.has_data() || piece.data().empty() || piece.data().size() > bytes - data.size()) return OutOfTurn(piece);
            data += piece.data();
        }
        return Step::Ok;
    }

    // The state the job goes on from, in place of whatever the stage holds. It
    // goes to the device as it arrives, a tensor at a time.
    Step TakeRestore(StageStream& stream, const pb::StageRestore& restore, StageRun& run) {
        const uint64_t step = restore.step();
        const auto started = Clock::now();
        bool damaged = false;
        if (step == 0) {
            if (!stage_->AsBuilt()) {
                stage_.reset();  // its memory first
                if (const Step built = BuildStage(); built != Step::Ok) return built;
            }
        } else {
            if (restore.layout_hash() != stage_->Layout().hash) {
                return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR, "the state of step " + std::to_string(step) + " has layout " +
                                                                         restore.layout_hash() + ", this stage has " + stage_->Layout().hash);
            }
            pb::StageMessage piece;
            size_t used = 0;
            Step link = Step::Ok;
            StageStateSource source;
            source.state_bytes = restore.state_bytes();
            source.optimizer_bytes = restore.optimizer_bytes();
            source.state_sha256 = restore.state_sha256();
            source.optimizer_sha256 = restore.optimizer_sha256();
            source.read = [&](char* to, size_t bytes) {
                while (bytes > 0) {
                    if (used == piece.data().size()) {
                        used = 0;
                        link = Receive(stream, piece, "read the stage's state");
                        if (link == Step::Ok && (!piece.has_data() || piece.data().empty())) link = OutOfTurn(piece);
                        if (link != Step::Ok) return false;
                    }
                    const size_t size = std::min(bytes, piece.data().size() - used);
                    std::memcpy(to, piece.data().data() + used, size);
                    used += size;
                    to += size;
                    bytes -= size;
                }
                return true;
            };
            RoundFailure failure;
            SelectDevice();
            switch (stage_->LoadState(source, failure)) {
                case StageLoad::Loaded: break;
                case StageLoad::Stopped: return link;
                case StageLoad::Damaged: damaged = true; break;
                case StageLoad::Failed: return Fail(ReasonOf(failure.kind), failure.text);
            }
        }
        pb::StageMessage message;
        message.mutable_restored()->set_step(step);
        message.mutable_restored()->set_damaged(damaged);
        if (!stream.Write(message)) return FinishLink(stream, "say that the stage is restored");
        if (damaged) return Step::Ok;  // the coordinator ends this link and sends the state again
        run.restored = true;
        run.steps = step;
        run.next_step = step + 1;
        worker_.Set(GroupWorkerState::Training);
        worker_.Update([&](GroupWorkerStatus& status) {
            status.stage_steps = step;
            status.stage_memory_peak = stage_->PeakMemoryBytes();
            if (linked_before_ || step > 0) ++status.stage_restores;
        });
        if (linked_before_ || step > 0) {
            spdlog::info("Group worker: the stage goes on from step {} ({} bytes in {:.1f} s)", step,
                         restore.state_bytes() + restore.optimizer_bytes(), std::chrono::duration<double>(Clock::now() - started).count());
        }
        linked_before_ = true;
        return Step::Ok;
    }

    bool WritePieces(StageStream& stream, std::string_view bytes) {
        for (size_t offset = 0; offset < bytes.size(); offset += PieceBytes()) {
            pb::StageMessage piece;
            piece.set_data(bytes.data() + offset, std::min(PieceBytes(), bytes.size() - offset));
            if (!stream.Write(piece)) return false;
        }
        return true;
    }

    void Stepped(StageRun& run, uint64_t step, double loss, bool has_loss) {
        run.steps = step;
        run.in_flight = false;
        worker_.Update([&](GroupWorkerStatus& status) {
            status.stage_steps = step;
            status.stage_memory_peak = stage_->PeakMemoryBytes();
            if (has_loss) status.last_loss = loss;
        });
    }

    // The first stage's rows for the steps that follow.
    Step TakeWork(const pb::StageWork& work, StageRun& run) {
        if (!stage_->IsFirst()) return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR, "the coordinator sent rows to a later stage");
        if (work.first_step() != run.next_step + stage_->StepsReady()) {
            return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR,
                        "the coordinator's rows start at step " + std::to_string(work.first_step()) + ", this stage is at " +
                            std::to_string(run.next_step + stage_->StepsReady()));
        }
        RoundData data;
        std::string error;
        for (const pb::RowLease& lease : work.leases()) {
            std::string path;
            if (!PartFile(lease.chunk(), path, error)) return Fail(pb::LeaveRequest::REASON_DATA_ERROR, error);
            data.leases.push_back({path, lease.row_offset(), lease.rows()});
        }
        const uint64_t before = stage_->StepsReady();
        RoundFailure failure;
        SelectDevice();
        if (!stage_->AddRows(data, failure)) return Fail(ReasonOf(failure.kind), failure.text);
        if (stage_->StepsReady() - before != work.steps()) {
            return Fail(pb::LeaveRequest::REASON_DATA_ERROR,
                        "the rows make " + std::to_string(stage_->StepsReady() - before) + " batches, the coordinator counts " +
                            std::to_string(work.steps()));
        }
        return Step::Ok;
    }

    // The first stage: the next batch's forward, on to the next stage.
    Step SendForward(StageStream& stream, StageRun& run) {
        StagePiece piece;  // the whole batch: this worker asks for one
        StageTensorBytes output, targets;
        RoundFailure failure;
        const auto started = Clock::now();
        if (!stage_->ForwardNext(piece, output, targets, failure)) return Fail(ReasonOf(failure.kind), failure.text);
        const double forward_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        run.in_flight = true;
        run.step = run.next_step++;
        if (stage_->IsLast()) {
            // The whole model in one stage: its loss and backward here.
            const auto loss_started = Clock::now();
            StageLoss loss;
            if (!stage_->LossAndBackward(piece, nullptr, nullptr, loss, nullptr, failure)) return Fail(ReasonOf(failure.kind), failure.text);
            if (!stage_->Step(failure)) return Fail(ReasonOf(failure.kind), failure.text);
            pb::StageMessage message;
            pb::StageBackward* backward = message.mutable_backward();
            backward->set_step(run.step);
            backward->set_loss(loss.batch_loss);
            backward->set_compute_seconds(forward_seconds + std::chrono::duration<double>(Clock::now() - loss_started).count());
            if (!stream.Write(message)) return FinishLink(stream, "send the step's loss");
            return Step::Ok;  // the coordinator answers with the step's flags (no gradient)
        }
        pb::StageMessage message;
        pb::StageForward* forward = message.mutable_forward();
        forward->set_step(run.step);
        PutTensor(output, *forward->mutable_output());
        PutTensor(targets, *forward->mutable_targets());
        forward->set_bytes(output.bytes.size() + targets.bytes.size());
        forward->set_forward_seconds(forward_seconds);
        forward->set_backward_seconds(run.backward_seconds);
        if (!stream.Write(message) || !WritePieces(stream, output.bytes) || !WritePieces(stream, targets.bytes)) {
            return FinishLink(stream, "send the step's output");
        }
        return Step::Ok;
    }

    // A later stage: the stage before's output (and the targets).
    Step TakeForward(StageStream& stream, const pb::StageForward& forward, StageRun& run) {
        if (stage_->IsFirst()) return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR, "the coordinator sent an activation to the first stage");
        if (run.in_flight || run.finishing || forward.step() != run.steps + 1) {
            return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR,
                        "the coordinator sent step " + std::to_string(forward.step()) + "'s activation; this stage expects step " +
                            std::to_string(run.steps + 1));
        }
        const StagePiece piece;  // the whole batch: this worker asks for one
        StageTensorBytes input, targets;
        uint64_t input_bytes = 0, target_bytes = 0;
        std::string problem = TensorFrom(forward.output(), kMaxStepBytes, input.type, input.shape, input_bytes);
        if (problem.empty()) problem = stage_->InputProblem(piece, input.type, input.shape);
        if (problem.empty()) problem = TensorFrom(forward.targets(), kMaxStepBytes, targets.type, targets.shape, target_bytes);
        if (problem.empty() && stage_->IsLast()) problem = stage_->TargetsProblem(targets.type, targets.shape, input.shape[0]);
        if (problem.empty() && forward.bytes() != input_bytes + target_bytes) {
            problem = "the step announces " + std::to_string(forward.bytes()) + " bytes, its tensors take " +
                      std::to_string(input_bytes + target_bytes);
        }
        if (!problem.empty()) return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR, "step " + std::to_string(forward.step()) + ": " + problem);
        std::string data;
        if (const Step read = ReadPieces(stream, forward.bytes(), data, "read the step's activation"); read != Step::Ok) return read;
        input.bytes = data.substr(0, static_cast<size_t>(input_bytes));
        targets.bytes = data.substr(static_cast<size_t>(input_bytes));
        run.in_flight = true;
        run.step = forward.step();
        run.finishing = forward.last();
        RoundFailure failure;
        const auto started = Clock::now();
        if (!stage_->IsLast()) {
            StageTensorBytes output;
            if (!stage_->Forward(piece, input, output, failure)) return Fail(ReasonOf(failure.kind), failure.text);
            pb::StageMessage message;
            pb::StageForward* next = message.mutable_forward();
            next->set_step(forward.step());
            PutTensor(output, *next->mutable_output());
            *next->mutable_targets() = forward.targets();
            next->set_bytes(output.bytes.size() + targets.bytes.size());
            next->set_forward_seconds(std::chrono::duration<double>(Clock::now() - started).count());
            next->set_backward_seconds(run.backward_seconds);
            if (!stream.Write(message) || !WritePieces(stream, output.bytes) || !WritePieces(stream, targets.bytes)) {
                return FinishLink(stream, "send the step's output");
            }
            return Step::Ok;
        }
        StageLoss loss;
        StageTensorBytes gradient;
        if (!stage_->LossAndBackward(piece, &input, &targets, loss, &gradient, failure)) return Fail(ReasonOf(failure.kind), failure.text);
        pb::StageMessage message;
        pb::StageBackward* backward = message.mutable_backward();
        backward->set_step(forward.step());
        PutTensor(gradient, *backward->mutable_gradient());
        backward->set_bytes(gradient.bytes.size());
        backward->set_loss(loss.batch_loss);
        backward->set_compute_seconds(std::chrono::duration<double>(Clock::now() - started).count());
        if (!stream.Write(message) || !WritePieces(stream, gradient.bytes)) return FinishLink(stream, "send the step's gradient");
        // The optimizer step while the gradient travels back.
        if (!stage_->Step(failure)) return Fail(ReasonOf(failure.kind), failure.text);
        Stepped(run, forward.step(), loss.batch_loss, true);
        if (forward.checkpoint()) return SendCheckpoint(stream, forward.step());
        return Step::Ok;
    }

    // A stage that is not the last: the gradient of its output.
    Step TakeBackward(StageStream& stream, const pb::StageBackward& backward, StageRun& run) {
        if (!run.in_flight || backward.step() != run.step) {
            return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR,
                        "the coordinator sent step " + std::to_string(backward.step()) + "'s gradient; this stage has " +
                            (run.in_flight ? "step " + std::to_string(run.step) : std::string("no step")) + " in flight");
        }
        run.finishing = run.finishing || backward.last();
        const auto started = Clock::now();
        if (stage_->IsLast()) {
            // The whole model in one stage: the coordinator's answer to its
            // loss; the optimizer stepped when the loss was sent.
            if (backward.bytes() != 0) return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR, "a gradient for the last stage");
            Stepped(run, backward.step(), backward.loss(), true);
            if (backward.checkpoint()) return SendCheckpoint(stream, backward.step());
            return Step::Ok;
        } else {
            const StagePiece piece;  // the whole batch: this worker asks for one
            StageTensorBytes gradient;
            uint64_t bytes = 0;
            std::string problem = TensorFrom(backward.gradient(), kMaxStepBytes, gradient.type, gradient.shape, bytes);
            if (problem.empty()) problem = stage_->OutputGradientProblem(piece, gradient.type, gradient.shape);
            if (problem.empty() && backward.bytes() != bytes) problem = "the gradient's bytes do not match its shape";
            if (!problem.empty()) return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR, "step " + std::to_string(backward.step()) + ": " + problem);
            if (const Step read = ReadPieces(stream, bytes, gradient.bytes, "read the step's gradient"); read != Step::Ok) return read;
            RoundFailure failure;
            StageTensorBytes before;
            if (!stage_->Backward(piece, 1.0, gradient, stage_->IsFirst() ? nullptr : &before, failure)) return Fail(ReasonOf(failure.kind), failure.text);
            if (!stage_->IsFirst()) {
                pb::StageMessage message;
                pb::StageBackward* back = message.mutable_backward();
                back->set_step(backward.step());
                PutTensor(before, *back->mutable_gradient());
                back->set_bytes(before.bytes.size());
                back->set_compute_seconds(std::chrono::duration<double>(Clock::now() - started).count());
                if (!stream.Write(message) || !WritePieces(stream, before.bytes)) return FinishLink(stream, "send the step's gradient");
            }
        }
        if (RoundFailure failure; !stage_->Step(failure)) return Fail(ReasonOf(failure.kind), failure.text);
        run.backward_seconds = std::chrono::duration<double>(Clock::now() - started).count();
        Stepped(run, backward.step(), backward.loss(), stage_->IsFirst());
        if (backward.checkpoint()) return SendCheckpoint(stream, backward.step());
        return Step::Ok;
    }

    // The stage's whole state after `step`: its values, then its optimizer's,
    // sent as they are read from the device, a tensor at a time; then their
    // hashes.
    Step SendCheckpoint(StageStream& stream, uint64_t step) {
        Sha256Hasher state_hash, optimizer_hash;
        std::string hash_error;
        uint64_t sent_bytes = 0;
        bool open = true;
        const auto send = [&](Sha256Hasher& hash) {
            return [&](std::string_view bytes) {
                if (!hash.Update(bytes, hash_error)) return false;
                sent_bytes += bytes.size();
                return open = WritePieces(stream, bytes);
            };
        };
        StageStateSink sink;
        sink.begin = [&](uint64_t state_bytes, uint64_t optimizer_bytes) {
            pb::StageMessage message;
            pb::StageCheckpoint* checkpoint = message.mutable_checkpoint();
            checkpoint->set_step(step);
            checkpoint->set_layout_hash(stage_->Layout().hash);
            checkpoint->set_state_bytes(state_bytes);
            checkpoint->set_optimizer_bytes(optimizer_bytes);
            return open = stream.Write(message);
        };
        sink.state = send(state_hash);
        sink.optimizer = send(optimizer_hash);
        const auto started = Clock::now();
        std::string error;
        const bool sent = stage_->SendState(sink, error);
        if (!open) return FinishLink(stream, "send the stage's state");
        pb::StageMessage message;
        pb::StageCheckpointEnd* end = message.mutable_checkpoint_end();
        if (!sent || !state_hash.Finish(*end->mutable_state_sha256(), hash_error) ||
            !optimizer_hash.Finish(*end->mutable_optimizer_sha256(), hash_error)) {
            return Fail(pb::LeaveRequest::REASON_TRAINING_ERROR,
                        "the stage's state could not be sent: " + (error.empty() ? hash_error : error));
        }
        if (!stream.Write(message)) return FinishLink(stream, "send the stage's state");
        spdlog::info("Group worker: step {}: the stage's state sent ({} bytes in {:.1f} s)", step, sent_bytes,
                     std::chrono::duration<double>(Clock::now() - started).count());
        return Step::Ok;
    }

    // A data part as a file on this node: its path, or the part fetched from
    // CyxCloud into the group's folder (once; later rounds reuse it).
    bool PartFile(const pb::ChunkGrant& chunk, std::string& path, std::string& error) {
        if (chunk.has_local_path() && !chunk.local_path().empty()) {
            path = chunk.local_path();
            return true;
        }
        if (!chunk.has_source()) {
            error = "data part " + std::to_string(chunk.chunk_id()) + " names no file";
            return false;
        }
        if (const auto known = fetched_.find(chunk.chunk_id()); known != fetched_.end()) {
            path = known->second;
            return true;
        }
        // One folder per part: the fetcher names the file after the dataset.
        const std::filesystem::path folder = GroupDataDir(job_.group_id()) / ("part_" + std::to_string(chunk.chunk_id()));
        server_node::CloudDatasetFetcher fetcher(folder, worker_.options_.cloud_gateway);
        {
            std::lock_guard<std::mutex> lock(worker_.mutex_);
            worker_.cancel_fetch_ = [&fetcher] { fetcher.Cancel(); };
        }
        std::filesystem::path file;
        const bool fetched = fetcher.Fetch(chunk.source(), file, error);
        {
            std::lock_guard<std::mutex> lock(worker_.mutex_);
            worker_.cancel_fetch_ = nullptr;
        }
        if (!fetched) return false;
        if (!chunk.sha256().empty()) {
            std::string digest;
            if (!Sha256File(file, digest, error)) return false;
            if (digest != chunk.sha256()) {
                error = "data part " + std::to_string(chunk.chunk_id()) + " from CyxCloud is not the file the job names "
                        "(its SHA-256 differs)";
                std::error_code ignored;
                std::filesystem::remove(file, ignored);
                return false;
            }
        }
        worker_.Update([&](GroupWorkerStatus& status) {
            ++status.parts_fetched;
            status.bytes_fetched += fetcher.bytes_received();
        });
        spdlog::info("Group worker: data part {} fetched from CyxCloud ({} bytes)", chunk.chunk_id(), fetcher.bytes_received());
        path = PathText(file);
        fetched_[chunk.chunk_id()] = path;
        return true;
    }

public:
    // The group's data parts on this node, removed when the worker is done.
    std::filesystem::path DataDir() const { return GroupDataDir(job_.group_id()); }
    bool HasJob() const { return joined_once_; }

private:
    GroupWorker& worker_;
    std::map<uint32_t, std::string> fetched_;
    std::unique_ptr<pb::TrainingGroupService::Stub> stub_;
    std::unique_ptr<RoundTrainingSession> session_;
    std::unique_ptr<PipelineStageSession> stage_;  // a pipeline job's stage, in place of session_
    bool link_finished_ = false;                   // the stage link's call was finished
    bool linked_before_ = false;                   // the stage held a state to train from
    bool expected_back_ = false;
    std::optional<Clock::time_point> away_since_;  // the stage link was lost, and nothing came over a new one
    pb::GroupJobSpec job_;
    pb::GroupSettings settings_;
    bool joined_once_ = false;
    bool uploads_ = false;
    uint32_t worker_number_ = 0;
    std::string worker_id_;
    std::string token_;
    std::string dataset_name_;
    uint64_t warm_up_steps_ = 0;
    uint64_t warm_up_samples_ = 0;
    double warm_up_seconds_ = 0.0;
    uint64_t last_round_ = 0;
    double last_send_seconds_ = 0.0;
};

GroupWorker::GroupWorker(GroupWorkerOptions options) : options_(std::move(options)) {}

GroupWorker::~GroupWorker() { Stop(); }

void GroupWorker::Start() {
    if (thread_.joinable()) return;
    stop_.store(false);
    NodeInGroup().store(true);  // before anything else can offer the device; Run gives it back
    thread_ = std::thread([this] { Run(); });
}

void GroupWorker::Stop() {
    stop_.store(true);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_call_) active_call_->TryCancel();
        if (cancel_fetch_) cancel_fetch_();
    }
    if (thread_.joinable()) thread_.join();
}

void GroupWorker::Run() {
    spdlog::info("Group worker: joining the group at {}", options_.coordinator_address);
    // The device is the group's from here to the end of Run.
    struct InGroup {
        ~InGroup() { NodeInGroup().store(false); }
    } in_group_guard;
    Session session(*this);
    using Step = Session::Step;
    double retry_seconds = 1.0;
    // After a step that asks to retry: wait, a little longer each time.
    const auto pause = [&] {
        const bool go_on = Wait(retry_seconds);
        retry_seconds = std::min(options_.retry_seconds_max, retry_seconds * 2.0);
        return go_on;
    };
    bool in_group = false;
    try {
        while (!stop_.load()) {
            Step step = Step::Ok;
            if (!in_group) {
                // Join, build (once), describe, then send or fetch the starting
                // state; a pipeline stage has none to exchange.
                step = session.Join();
                if (step == Step::Ok) step = session.Pipeline() ? session.BuildStage() : session.BuildModel();
                if (step == Step::Ok) step = session.Describe();
                if (step == Step::Ok) step = session.ProbeLink();
                if (step == Step::Ok && !session.Pipeline()) step = session.ExchangeInitialState();
                in_group = step == Step::Ok;
            } else {
                step = session.Pipeline() ? session.StageLink() : session.Round();
            }
            if (step == Step::End) break;
            if (step == Step::Rejoin) in_group = false;
            if (step != Step::Ok && session.AwayTooLong()) break;
            // Back at once when the group goes on or waits; a stage whose link broke waits too.
            if (step == Step::Rejoin && (!session.Pipeline() || session.ExpectedBack())) continue;
            if (step != Step::Ok) {
                if (!pause()) break;
                continue;
            }
            retry_seconds = 1.0;
        }
        if (stop_.load() && !Done()) {
            session.Leave(protocol::LeaveRequest::REASON_OWNER_STOP, "the node was stopped");
            Set(GroupWorkerState::Finished, "Stopped on this node");
        }
    } catch (const std::exception& error) {
        session.Abort(error.what());
    } catch (...) {
        session.Abort("an unknown error");
    }
    // The parts fetched for the group go with it.
    if (session.HasJob()) {
        std::error_code ignored;
        std::filesystem::remove_all(session.DataDir(), ignored);
    }
    const GroupWorkerStatus status = Status();
    spdlog::info("Group worker: {}{}{}", GroupWorkerStateName(status.state), status.text.empty() ? "" : ": ", status.text);
}

GroupWorkerStatus GroupWorker::Status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return status_;
}

bool GroupWorker::Done() const {
    const GroupWorkerState state = Status().state;
    return state == GroupWorkerState::Finished || state == GroupWorkerState::Removed || state == GroupWorkerState::Failed;
}

void GroupWorker::Set(GroupWorkerState state, const std::string& text) {
    std::lock_guard<std::mutex> lock(mutex_);
    status_.state = state;
    status_.text = text;
}

void GroupWorker::Update(const std::function<void(GroupWorkerStatus&)>& change) {
    std::lock_guard<std::mutex> lock(mutex_);
    change(status_);
}

bool GroupWorker::Wait(double seconds) {
    const auto until = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
    while (Clock::now() < until) {
        if (stop_.load()) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return !stop_.load();
}

void GroupWorker::Track(grpc::ClientContext* context) {
    std::lock_guard<std::mutex> lock(mutex_);
    active_call_ = context;
    // Stop() may have run after the worker's last stop check but before this call was tracked:
    // cancel it now (gRPC applies a cancel made before the call starts), so Stop() never waits
    // on a NextRound that has no deadline.
    if (context && stop_.load()) context->TryCancel();
}

}  // namespace cyxwiz::servernode
