// A pipeline job whose batches travel in pieces, with real workers:
//  - every stage of a job has a worker, and the coordinator passes on what each
//    sends as the bytes come, both ways at once. What they trained is compared
//    with the same model trained in one part in this process, bit for bit;
//  - one worker against a coordinator that follows a script, for what goes wrong.

// gRPC first: it brings in the Windows socket headers, which need macros
// that the headers of the fixture below remove.
#include <grpcpp/grpcpp.h>
#include <training_group.grpc.pb.h>

#include "group_worker.h"
#include "group_worker_fixture.h"

#include "core/pipeline_stage_session.h"
#include "../../cyxwiz-engine/tests/pipeline_rows_fixture.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace wire = cyxwiz::protocol;
using namespace std::chrono_literals;
using cyxwiz::StagePiece;
using cyxwiz::servernode::GroupWorker;
using cyxwiz::servernode::GroupWorkerState;
using cyxwiz::servernode::GroupWorkerStatus;
using cyxwiz::servernode::test::Options;
using cyxwiz::servernode::test::SelectArrayFireCpu;
using cyxwiz::servernode::test::Sha256Of;
using Stream = grpc::ServerReaderWriter<wire::StageMessage, wire::StageMessage>;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kLayers = 5;  // of PipelineGraph
constexpr uint64_t kSeed = 7;
// Longer than a test takes on a busy machine: it ends one that is locked up.
constexpr auto kLong = 180s;

struct Job {
    std::string graph;
    std::string part;
    uint64_t rows = 48;
    uint32_t batch = 8;
    std::vector<uint32_t> cuts;
    uint32_t pieces = 4;
    uint64_t checkpoint_steps = 2;
    double rejoin_seconds = 60.0;
    wire::StageEncoding encoding = wire::STAGE_ENCODING_PLAIN;

    size_t Stages() const { return cuts.size() + 1; }
    uint64_t Steps() const { return (rows + batch - 1) / batch; }
    void Describe(size_t stage, wire::GroupJobSpec& spec) const {
        spec.set_group_id("group-in-pieces");
        spec.set_model_definition(graph);
        spec.set_batch_size(batch);
        spec.mutable_sample()->set_local_path(part);
        spec.mutable_sample()->set_rows(rows);
        auto* pipeline = spec.mutable_pipeline();
        pipeline->set_stage(static_cast<uint32_t>(stage));
        pipeline->set_stages(static_cast<uint32_t>(Stages()));
        pipeline->set_first_layer(stage == 0 ? 0 : cuts[stage - 1]);
        pipeline->set_end_layer(stage == cuts.size() ? kLayers : cuts[stage]);
        pipeline->set_model_seed(kSeed);
        pipeline->set_rejoin_seconds(rejoin_seconds);
        for (const uint32_t cut : cuts) pipeline->add_cut_layers(cut);
        pipeline->set_pieces(pieces);
        pipeline->set_value_encoding(encoding);
    }
};

// A folder of one test, and the rows its job trains on
struct Folder {
    Folder() : path(fs::temp_directory_path() / ("cyxwiz_pieces_test_" + std::to_string(Clock::now().time_since_epoch().count()))) {
        fs::create_directories(path);
    }
    ~Folder() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    std::string Rows(uint64_t rows) const {
        const fs::path file = path / "rows.parquet";
        REQUIRE(cyxwiz::test::WritePipelineRows(file, static_cast<size_t>(rows)));
        return file.string();
    }
    fs::path path;
};

// PipelineGraph with the first ReLU as another layer
std::string GraphWith(gui::NodeType type, uint32_t batch) {
    auto graph = nlohmann::json::parse(cyxwiz::test::PipelineGraph(batch, static_cast<int>(kSeed)));
    for (auto& node : graph["nodes"]) {
        if (node["name"] == "ReLU A") node["type"] = static_cast<int>(type);
    }
    return graph.dump();
}

struct Trained {
    std::vector<double> losses;
    std::vector<double> divisors;
    std::string values;  // the whole model's
};

// The job's model in one part, on this thread.
Trained TrainInOnePart(const Job& job, size_t pieces) {
    Trained trained;
    cyxwiz::GraphTrainingJobRequest request;
    request.graph_json = job.graph;
    request.dataset_files["stage_rows"] = job.part;
    request.batch_size_override = static_cast<int>(job.batch);
    cyxwiz::PipelineStageOptions options;
    options.range = {0, kLayers};
    options.model_seed = kSeed;
    options.pieces = pieces;
    cyxwiz::RoundFailure failure;
    SelectArrayFireCpu();
    const auto stage = cyxwiz::PipelineStageSession::Open(request, options, failure);
    INFO(failure.text);
    REQUIRE(stage);
    REQUIRE(stage->Pieces() == pieces);
    cyxwiz::RoundData rows;
    rows.leases.push_back({job.part, 0, job.rows});
    REQUIRE(stage->AddRows(rows, failure));
    REQUIRE(stage->StepsReady() == job.Steps());
    for (uint64_t step = 0; step < job.Steps(); ++step) {
        StagePiece piece;
        cyxwiz::StageLoss loss;
        do {
            cyxwiz::StageTensorBytes output, targets;
            REQUIRE(stage->ForwardNext(piece, output, targets, failure));
            REQUIRE(stage->LossAndBackward(piece, nullptr, nullptr, loss, nullptr, failure));
        } while (!piece.IsLast());
        REQUIRE(stage->Step(failure));
        trained.losses.push_back(loss.batch_loss);
        trained.divisors.push_back(loss.divisor);
    }
    cyxwiz::StageStateSink sink;
    sink.begin = [](uint64_t, uint64_t) { return true; };
    sink.state = [&](std::string_view bytes) {
        trained.values += bytes;
        return true;
    };
    sink.optimizer = [](std::string_view) { return true; };
    std::string error;
    REQUIRE(stage->SendState(sink, error));
    return trained;
}

// What a coordinator's calls have in common
class Coordinator : public wire::TrainingGroupService::Service {
public:
    grpc::Status DescribeModel(grpc::ServerContext*, const wire::ModelDescription* request, wire::ModelAccepted*) override {
        std::lock_guard<std::mutex> lock(mutex);
        descriptions[request->worker_id()] = *request;
        return grpc::Status::OK;
    }
    grpc::Status Leave(grpc::ServerContext*, const wire::LeaveRequest* request, wire::LeaveResponse*) override {
        std::lock_guard<std::mutex> lock(mutex);
        leaves.push_back(*request);
        return grpc::Status::OK;
    }

    std::mutex mutex;
    std::map<std::string, wire::ModelDescription> descriptions;  // by worker
    std::vector<wire::LeaveRequest> leaves;
};

void Restore(Stream& stream, uint64_t step, const std::string& layout_hash, const std::string& state, const std::string& optimizer) {
    wire::StageMessage message;
    auto* restore = message.mutable_restore();
    restore->set_step(step);
    if (step > 0) {
        restore->set_layout_hash(layout_hash);
        restore->set_state_bytes(state.size());
        restore->set_optimizer_bytes(optimizer.size());
        restore->set_state_sha256(Sha256Of(state));
        restore->set_optimizer_sha256(Sha256Of(optimizer));
    }
    stream.Write(message);
    const std::string bytes = step > 0 ? state + optimizer : std::string();
    for (size_t offset = 0; offset < bytes.size(); offset += 5000) {
        message.set_data(bytes.substr(offset, 5000));
        stream.Write(message);
    }
}

wire::StageMessage EndMessage(const std::string& text, wire::GroupRefusal refusal) {
    wire::StageMessage message;
    message.mutable_end()->set_text(text);
    message.mutable_end()->set_refusal(refusal);
    return message;
}

// How the relay holds things up, or breaks.
struct Manner {
    // The first stage gets no gradient before all outputs of the step are out.
    bool holds_gradients = false;
    // The last stage gets a piece only after the gradient of the one before.
    bool holds_outputs = false;
    // This stage's messages are read slowly, or it is sent its own slowly.
    int slow_from = -1, slow_to = -1;
    std::chrono::microseconds pause{2000};
    // The link of this stage breaks once, in this piece of this step: of its output, the last stage's of its gradient.
    int breaks_at = -1;
    uint64_t break_step = 0;
    uint32_t break_piece = 1;
    bool break_is_stale = false;  // the coordinator ends the link, as all others'
};

struct StepRecord {
    uint32_t pieces = 0;
    std::vector<uint64_t> rows;           // of each piece
    std::vector<uint32_t> outputs_in;     // whole, by the stage they went to
    std::vector<uint32_t> gradients_in;   // likewise
    std::vector<double> backward_seconds;  // of each stage's pieces together
    double loss = std::numeric_limits<double>::quiet_NaN();
    double divisor = std::numeric_limits<double>::quiet_NaN();
};

// The coordinator of a job with a worker for each stage. It checks that every
// message comes in its turn and only after what it needs, and passes it on.
class Relay final : public Coordinator {
public:
    explicit Relay(Job job, Manner manner = {}) : job_(std::move(job)), manner_(manner), gathering_(NewRun()) {
        states.resize(job_.Stages());
        optimizers.resize(job_.Stages());
    }

    grpc::Status Join(grpc::ServerContext*, const wire::JoinRequest* request, wire::JoinResponse* response) override {
        const size_t stage = static_cast<size_t>(std::stoul(request->ticket()));
        response->set_worker_id(request->ticket());
        response->set_session_token("session");
        response->mutable_settings()->set_piece_bytes(64 * 1024);
        job_.Describe(stage, *response->mutable_job());
        std::lock_guard<std::mutex> lock(mutex);
        if (request->protocol_version() != 5) Problem("protocol " + std::to_string(request->protocol_version()));
        return grpc::Status::OK;
    }

    grpc::Status StageLink(grpc::ServerContext*, Stream* stream) override {
        wire::StageMessage message;
        if (!stream->Read(&message) || !message.has_start()) return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "no start");
        const size_t stage = static_cast<size_t>(std::stoul(message.start().worker_id()));
        std::shared_ptr<Run> run;
        {
            std::unique_lock<std::mutex> lock(mutex);
            run = gathering_;
            run->links[stage]->stream = stream;
            if (++run->linked == job_.Stages()) {
                run->from = committed;
                gathering_ = NewRun();
                changed_.notify_all();
            }
            changed_.wait_for(lock, kLong, [&] { return run->linked == job_.Stages(); });
        }
        const grpc::Status status = PassOn(*run, stage, *stream);
        {
            // Its end may still have to be written to it, by another stage's call.
            std::unique_lock<std::mutex> lock(mutex);
            changed_.wait_for(lock, kLong, [&] { return run->over; });
        }
        std::lock_guard<std::mutex> writing(run->links[stage]->writing);
        run->links[stage]->stream = nullptr;
        return status;
    }

    // All guarded by `mutex` while workers run
    std::map<uint64_t, StepRecord> steps;  // a step trained again: its last
    std::vector<std::string> states, optimizers;  // of the last checkpoint all stages sent
    uint64_t committed = 0;
    std::vector<uint64_t> restores;  // of stage 0
    std::string problem;             // the first thing that was not as it should be

private:
    struct Link {
        std::mutex writing;
        Stream* stream = nullptr;
    };
    // From a start of the steps to their end, or to a break.
    struct Run {
        std::vector<std::unique_ptr<Link>> links;
        size_t linked = 0;
        size_t restored = 0;
        uint64_t from = 0;
        bool ending = false;  // the links are being ended
        bool over = false;    // ... and are
        size_t states_in = 0;
        std::vector<std::string> states, optimizers;
    };
    // How far a stage is with its outputs, or its gradients, of a step
    struct Passed {
        uint32_t pieces = 0;
        uint64_t left = 0;
    };

    std::shared_ptr<Run> NewRun() const {
        auto run = std::make_shared<Run>();
        for (size_t stage = 0; stage < job_.Stages(); ++stage) run->links.push_back(std::make_unique<Link>());
        run->states.resize(job_.Stages());
        run->optimizers.resize(job_.Stages());
        return run;
    }

    void Problem(const std::string& text) {  // with the lock held
        if (problem.empty()) problem = text;
    }

    bool Write(Run& run, size_t stage, const wire::StageMessage& message) {
        if (static_cast<int>(stage) == manner_.slow_to) std::this_thread::sleep_for(manner_.pause);
        Link& link = *run.links[stage];
        std::lock_guard<std::mutex> writing(link.writing);
        return link.stream && link.stream->Write(message);
    }

    // Ends all links, but that of stage `but`. The first reason counts.
    void EndAll(Run& run, const std::string& text, wire::GroupRefusal refusal, size_t but = SIZE_MAX) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (run.ending) return;
            run.ending = true;
        }
        for (size_t stage = 0; stage < job_.Stages(); ++stage) {
            if (stage != but) Write(run, stage, EndMessage(text, refusal));
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            run.over = true;
        }
        changed_.notify_all();
    }

    grpc::Status Refuse(Run& run, size_t stage, uint64_t step, const std::string& what) {
        const std::string text = "stage " + std::to_string(stage) + ", step " + std::to_string(step) + ": " + what;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (run.ending) return grpc::Status::OK;
            Problem(text);
        }
        EndAll(run, text, wire::GROUP_REFUSAL_JOB_ENDED);
        return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, text);
    }

    // Waits until `holds`, asked with the lock held; false when the run is over or it takes too long.
    bool WaitFor(Run& run, const std::function<bool()>& holds) {
        std::unique_lock<std::mutex> lock(mutex);
        return changed_.wait_for(lock, kLong, [&] { return run.over || holds(); }) && !run.over;
    }

    void GiveRows(Run& run, uint64_t first_step) {
        const uint64_t every = job_.checkpoint_steps;
        const uint64_t given = std::min(every - (first_step - 1) % every, job_.Steps() + 1 - first_step);
        wire::StageMessage message;
        auto* work = message.mutable_work();
        work->set_first_step(first_step);
        work->set_steps(given);
        auto* lease = work->add_leases();
        lease->mutable_chunk()->set_local_path(job_.part);
        lease->set_row_offset((first_step - 1) * job_.batch);
        lease->set_rows(std::min(given * job_.batch, job_.rows - lease->row_offset()));
        Write(run, 0, message);
    }

    bool Breaks(size_t stage, uint64_t step, uint32_t piece) {
        std::lock_guard<std::mutex> lock(mutex);
        if (broke_ || static_cast<int>(stage) != manner_.breaks_at || step != manner_.break_step || piece != manner_.break_piece) return false;
        return broke_ = true;
    }

    grpc::Status PassOn(Run& run, size_t stage, Stream& stream) {
        const size_t last = job_.Stages() - 1;
        std::string layout_hash, state, optimizer;
        uint64_t values = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            const wire::ModelDescription& description = descriptions[std::to_string(stage)];
            layout_hash = description.layout_hash();
            for (const auto& segment : description.layout()) {
                uint64_t count = 1;
                for (const uint64_t dimension : segment.shape()) count *= dimension;
                values += count;
            }
            state = states[stage];
            optimizer = optimizers[stage];
        }
        ::Restore(stream, run.from, layout_hash, state, optimizer);
        wire::StageMessage message;
        if (!stream.Read(&message) || !message.has_restored() || message.restored().step() != run.from || message.restored().damaged()) {
            return Refuse(run, stage, run.from, "it did not say that it is restored");
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            ++run.restored;
            if (stage == 0) restores.push_back(run.from);
        }
        changed_.notify_all();
        if (!WaitFor(run, [&] { return run.restored == job_.Stages(); })) return grpc::Status::OK;
        if (stage == 0) GiveRows(run, run.from + 1);

        uint64_t step = run.from + 1;
        Passed outputs, gradients;
        uint64_t state_left = 0;
        const auto refuse = [&](const std::string& what) { return Refuse(run, stage, step, what); };
        while (stream.Read(&message)) {
            if (static_cast<int>(stage) == manner_.slow_from) std::this_thread::sleep_for(manner_.pause);
            switch (message.kind_case()) {
                case wire::StageMessage::kForward: {
                    wire::StageForward& forward = *message.mutable_forward();
                    if (stage == last) return refuse("an output of the last stage");
                    const std::string text = CheckForward(run, stage, step, outputs, forward);
                    if (!text.empty()) return refuse(text + ": " + forward.ShortDebugString());
                    outputs.left = forward.bytes();
                    SetFlags(step, forward);
                    if (manner_.holds_outputs && stage + 1 == last && forward.piece() > 1 && !WaitFor(run, [&] {
                            return GradientsOut(step, last) + 1 >= forward.piece();
                        })) {
                        return refuse("the last stage waits for the next piece");
                    }
                    Write(run, stage + 1, message);
                    if (Breaks(stage, step, forward.piece())) return Break(run, stage);
                    break;
                }
                case wire::StageMessage::kData: {
                    if (state_left > 0) {
                        if (message.data().size() > state_left) return refuse("too much of a state");
                        state_left -= message.data().size();
                        Keep(run, stage, values, message.data());
                        break;
                    }
                    if (message.data().empty() || message.data().size() > outputs.left) return refuse("bytes nothing announced");
                    outputs.left -= message.data().size();
                    // Counted before it goes on: the answer may come at once.
                    if (outputs.left == 0) Count(step, &StepRecord::outputs_in, stage + 1, ++outputs.pieces);
                    Write(run, stage + 1, message);
                    break;
                }
                case wire::StageMessage::kBackward: {
                    wire::StageBackward& backward = *message.mutable_backward();
                    if (last == 0) {
                        if (backward.step() != step || backward.bytes() != 0 || !std::isfinite(backward.loss()) || !(backward.compute_seconds() > 0.0)) {
                            return refuse("the whole model's loss: " + backward.ShortDebugString());
                        }
                        {
                            std::lock_guard<std::mutex> lock(mutex);
                            StepRecord& record = steps[step] = {};
                            record.pieces = backward.pieces();
                            record.loss = backward.loss();
                            record.divisor = backward.divisor();
                        }
                        wire::StageMessage answer;
                        answer.mutable_backward()->set_step(step);
                        answer.mutable_backward()->set_loss(backward.loss());
                        SetFlags(step, *answer.mutable_backward());
                        Write(run, 0, answer);
                        if (!answer.backward().checkpoint()) ++step;
                        break;
                    }
                    if (stage == 0) return refuse("a gradient of the first stage");
                    const std::string text = CheckBackward(stage, step, gradients, backward);
                    if (!text.empty()) return refuse(text + ": " + backward.ShortDebugString());
                    gradients.left = backward.bytes();
                    SetFlags(step, backward);
                    if (manner_.holds_gradients && stage == 1 && !WaitFor(run, [&] {
                            return steps[step].outputs_in[1] == steps[step].pieces;
                        })) {
                        return refuse("the first stage waits for an answer before its next piece");
                    }
                    Write(run, stage - 1, message);
                    if (stage == last && Breaks(stage, step, backward.piece())) return Break(run, stage);
                    break;
                }
                case wire::StageMessage::kGradientData: {
                    if (message.gradient_data().empty() || message.gradient_data().size() > gradients.left) return refuse("gradient bytes nothing announced");
                    gradients.left -= message.gradient_data().size();
                    if (gradients.left == 0) Count(step, &StepRecord::gradients_in, stage - 1, ++gradients.pieces);
                    Write(run, stage - 1, message);
                    break;
                }
                case wire::StageMessage::kCheckpoint: {
                    const wire::StageCheckpoint& checkpoint = message.checkpoint();
                    if (!Flagged(step) || checkpoint.step() != step || checkpoint.layout_hash() != layout_hash || checkpoint.state_bytes() != values * 4 ||
                        checkpoint.optimizer_bytes() == 0 || !Through(step, stage, outputs, gradients)) {
                        return refuse("a state: " + checkpoint.ShortDebugString());
                    }
                    state_left = checkpoint.state_bytes() + checkpoint.optimizer_bytes();
                    break;
                }
                case wire::StageMessage::kCheckpointEnd: {
                    if (state_left > 0) return refuse("the end of a state that is not whole");
                    const int done = EndState(run, stage, step, message.checkpoint_end());
                    if (done < 0) return refuse("the hashes of its state");
                    outputs = gradients = {};
                    if (done > 0) {
                        if (step == job_.Steps()) EndAll(run, "completed: every step is trained", wire::GROUP_REFUSAL_JOB_ENDED);
                        else GiveRows(run, step + 1);
                    }
                    ++step;
                    break;
                }
                default: return refuse("out of turn: " + message.ShortDebugString());
            }
            if (last > 0 && !Flagged(step) && Through(step, stage, outputs, gradients)) {
                outputs = gradients = {};
                ++step;
            }
        }
        // The worker closed it: after the end it was sent, or by itself.
        return refuse("its link ended");
    }

    bool Flagged(uint64_t step) const { return step == job_.Steps() || step % job_.checkpoint_steps == 0; }

    template <typename Message>
    void SetFlags(uint64_t step, Message& message) const {
        message.set_checkpoint(Flagged(step));
        message.set_last(step == job_.Steps());
    }

    // The stage sent all of the step that it has to.
    bool Through(uint64_t step, size_t stage, const Passed& outputs, const Passed& gradients) {
        if (job_.Stages() == 1) return true;
        std::lock_guard<std::mutex> lock(mutex);
        const auto record = steps.find(step);
        const uint32_t pieces = record == steps.end() ? 0 : record->second.pieces;
        return pieces > 0 && (stage + 1 == job_.Stages() || outputs.pieces == pieces) && (stage == 0 || gradients.pieces == pieces);
    }

    uint32_t GradientsOut(uint64_t step, size_t stage) { return steps[step].gradients_in[stage - 1]; }  // with the lock held

    void Count(uint64_t step, std::vector<uint32_t> StepRecord::*of, size_t stage, uint32_t pieces) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            (steps[step].*of)[stage] = pieces;
        }
        changed_.notify_all();
    }

    uint64_t ValueBytes() const { return job_.encoding == wire::STAGE_ENCODING_FLOAT16 ? 2 : 4; }

    static std::vector<uint64_t> Shape(const wire::StageTensor& tensor) { return {tensor.shape().begin(), tensor.shape().end()}; }

    std::string CheckForward(const Run& run, size_t stage, uint64_t step, const Passed& outputs, const wire::StageForward& forward) {
        std::lock_guard<std::mutex> lock(mutex);
        StepRecord& record = steps[step];
        if (stage == 0 && outputs.pieces == 0 && outputs.left == 0) {
            record = {};
            record.pieces = forward.pieces();
            record.outputs_in.resize(job_.Stages());
            record.gradients_in.resize(job_.Stages());
            record.backward_seconds.resize(job_.Stages());
        }
        if (outputs.left > 0) return "an output before the one before it is whole";
        if (forward.step() != step || forward.piece() != outputs.pieces + 1 || forward.pieces() != record.pieces) return "an output out of turn";
        if (stage > 0 && record.outputs_in[stage] < forward.piece()) return "an output before its input was whole";
        const std::vector<uint64_t> shape = Shape(forward.output()), targets = Shape(forward.targets());
        if (stage == 0) record.rows.push_back(shape.empty() ? 0 : shape[0]);
        const auto& given = descriptions[std::to_string(stage)].stage_output_shape();
        if (shape.size() != static_cast<size_t>(given.size()) + 1 || !std::equal(given.begin(), given.end(), shape.begin() + 1) ||
            shape[0] != record.rows[forward.piece() - 1] || targets != std::vector<uint64_t>{shape[0]}) {
            return "an output's shape";
        }
        uint64_t count = 1;
        for (const uint64_t dimension : shape) count *= dimension;
        if (forward.output().encoding() != job_.encoding || forward.targets().encoding() != wire::STAGE_ENCODING_PLAIN) return "an output's encoding";
        if (forward.bytes() != count * ValueBytes() + shape[0] * 4) return "an output's bytes";
        // The first piece tells what the step before took beside its forwards: its
        // backwards and the optimizer step. This start's first step has none before.
        const bool tells = forward.piece() == 1 && step > run.from + 1;
        if (!(forward.forward_seconds() > 0.0) ||
            (tells ? !(forward.backward_seconds() > steps[step - 1].backward_seconds[stage]) : forward.backward_seconds() != 0.0)) {
            return "an output's times";
        }
        return {};
    }

    std::string CheckBackward(size_t stage, uint64_t step, const Passed& gradients, wire::StageBackward& backward) {
        const size_t last = job_.Stages() - 1;
        std::lock_guard<std::mutex> lock(mutex);
        StepRecord& record = steps[step];
        if (gradients.left > 0) return "a gradient before the one before it is whole";
        if (backward.step() != step || backward.piece() != gradients.pieces + 1 || backward.pieces() != record.pieces) return "a gradient out of turn";
        if ((stage == last ? record.outputs_in[stage] : record.gradients_in[stage]) < backward.piece()) return "a gradient before what it needs was whole";
        const std::vector<uint64_t> shape = Shape(backward.gradient());
        const auto& taken = descriptions[std::to_string(stage)].stage_input_shape();
        if (shape.size() != static_cast<size_t>(taken.size()) + 1 || !std::equal(taken.begin(), taken.end(), shape.begin() + 1) ||
            shape[0] != record.rows[backward.piece() - 1]) {
            return "a gradient's shape";
        }
        uint64_t count = 1;
        for (const uint64_t dimension : shape) count *= dimension;
        if (backward.gradient().encoding() != job_.encoding || backward.bytes() != count * ValueBytes()) return "a gradient's bytes";
        if (!(backward.compute_seconds() > 0.0)) return "a gradient's time";
        record.backward_seconds[stage] += backward.compute_seconds();
        const bool ends = backward.piece() == backward.pieces();
        if (stage == last && ends) {
            record.loss = backward.loss();
            record.divisor = backward.divisor();
        } else if (backward.loss() != 0.0 || backward.divisor() != 0.0) {
            return "a loss or a divisor that is not its to give";
        }
        backward.set_loss(ends ? record.loss : 0.0);
        backward.set_divisor(ends ? record.divisor : 0.0);
        return {};
    }

    void Keep(Run& run, size_t stage, uint64_t values, const std::string& data) {
        std::string &state = run.states[stage], &optimizer = run.optimizers[stage];
        const size_t of_state = static_cast<size_t>(std::min<uint64_t>(data.size(), values * 4 - state.size()));
        state.append(data, 0, of_state);
        optimizer.append(data, of_state, std::string::npos);
    }

    // 1 when it was the last stage's, -1 when it is damaged.
    int EndState(Run& run, size_t stage, uint64_t step, const wire::StageCheckpointEnd& end) {
        if (Sha256Of(run.states[stage]) != end.state_sha256() || Sha256Of(run.optimizers[stage]) != end.optimizer_sha256()) return -1;
        std::lock_guard<std::mutex> lock(mutex);
        if (++run.states_in < job_.Stages()) return 0;
        run.states_in = 0;
        states = std::exchange(run.states, std::vector<std::string>(job_.Stages()));
        optimizers = std::exchange(run.optimizers, std::vector<std::string>(job_.Stages()));
        committed = step;
        return 1;
    }

    grpc::Status Break(Run& run, size_t stage) {
        EndAll(run, "stage " + std::to_string(stage) + " dropped", wire::GROUP_REFUSAL_STALE, manner_.break_is_stale ? SIZE_MAX : stage);
        return manner_.break_is_stale ? grpc::Status::OK : grpc::Status(grpc::StatusCode::UNAVAILABLE, "the line broke");
    }

    const Job job_;
    const Manner manner_;
    std::condition_variable changed_;
    std::shared_ptr<Run> gathering_;
    bool broke_ = false;
};

// A coordinator on a port of this machine
struct Server {
    explicit Server(Coordinator& coordinator) {
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(&coordinator);
        server = builder.BuildAndStart();
        REQUIRE(server);
    }
    ~Server() { Stop(); }
    void Stop() { server->Shutdown(std::chrono::system_clock::now() + 2s); }
    int port = 0;
    std::unique_ptr<grpc::Server> server;
};

// Waits for it, as long as no test takes unless it is locked up.
bool Waited(const std::function<bool()>& holds, std::chrono::milliseconds limit = kLong) {
    for (const auto until = Clock::now() + limit; Clock::now() < until; std::this_thread::sleep_for(5ms)) {
        if (holds()) return true;
    }
    return false;
}

// Runs a worker for each stage until all are done, or one failed: the others would wait for it.
std::vector<GroupWorkerStatus> RunStages(const Server& server, size_t stages) {
    std::vector<std::unique_ptr<GroupWorker>> workers;
    for (size_t stage = 0; stage < stages; ++stage) {
        workers.push_back(std::make_unique<GroupWorker>(Options(server.port, std::to_string(stage))));
    }
    for (auto& worker : workers) worker->Start();
    const bool done = Waited([&] {
        return std::all_of(workers.begin(), workers.end(), [](const auto& worker) { return worker->Done(); }) ||
               std::any_of(workers.begin(), workers.end(), [](const auto& worker) { return worker->Status().state == GroupWorkerState::Failed; });
    });
    std::vector<GroupWorkerStatus> ended;
    for (auto& worker : workers) {
        worker->Stop();
        ended.push_back(worker->Status());
    }
    REQUIRE(done);
    return ended;
}

struct Outcome {
    std::map<uint64_t, StepRecord> steps;
    std::vector<std::string> states, optimizers;
    std::vector<uint64_t> restores;
    std::map<std::string, wire::ModelDescription> descriptions;

    std::vector<double> Losses() const {
        std::vector<double> losses;
        for (const auto& [step, record] : steps) losses.push_back(record.loss);
        return losses;
    }
    std::string Values() const {
        std::string values;
        for (const std::string& state : states) values += state;
        return values;
    }
};

// The whole job, each stage in a worker; every check of the relay has passed.
Outcome RunJob(const Job& job, const Manner& manner = {}) {
    Relay relay(job, manner);
    std::vector<GroupWorkerStatus> ended;
    {
        const Server server(relay);
        ended = RunStages(server, job.Stages());
    }
    INFO(relay.problem);
    CHECK(relay.problem.empty());
    CHECK(relay.leaves.empty());
    for (size_t stage = 0; stage < ended.size(); ++stage) {
        INFO("stage " << stage << ": " << ended[stage].text);
        CHECK(ended[stage].state == GroupWorkerState::Finished);
        CHECK(ended[stage].text == "completed: every step is trained");
        CHECK(ended[stage].stage_steps == job.Steps());
        CHECK(ended[stage].stage_restores == relay.restores.size() - 1);
        CHECK(ended[stage].last_loss == relay.steps[job.Steps()].loss);
    }
    CHECK(relay.committed == job.Steps());
    CHECK(relay.steps.size() == job.Steps());
    return {relay.steps, relay.states, relay.optimizers, relay.restores, relay.descriptions};
}

// The workers trained what one part trains with as many pieces, to the bit.
void CheckAgainstOnePart(const Job& job, const Outcome& split, size_t pieces) {
    const Trained whole = TrainInOnePart(job, pieces);
    for (const double loss : whole.losses) CHECK(std::isfinite(loss));
    CHECK(split.Losses() == whole.losses);
    CHECK_FALSE(whole.values.empty());
    CHECK(split.Values() == whole.values);
    for (size_t step = 0; step < whole.divisors.size(); ++step) CHECK(split.steps.at(step + 1).divisor == whole.divisors[step]);
}

// A coordinator of the one worker that stage `stage` of the job has: it starts
// it as it was built and then plays `play`, a script for each link.
class Script final : public Coordinator {
public:
    using Play = std::function<grpc::Status(grpc::ServerContext&, Stream&)>;

    Script(Job job, size_t stage, std::vector<Play> plays) : job_(std::move(job)), stage_(stage), plays_(std::move(plays)) {}

    grpc::Status Join(grpc::ServerContext*, const wire::JoinRequest*, wire::JoinResponse* response) override {
        response->set_worker_id("worker");
        response->set_session_token("session");
        response->mutable_settings()->set_piece_bytes(64 * 1024);
        job_.Describe(stage_, *response->mutable_job());
        return grpc::Status::OK;
    }

    grpc::Status StageLink(grpc::ServerContext* context, Stream* stream) override {
        Play play;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (links == plays_.size()) return grpc::Status(grpc::StatusCode::UNAVAILABLE, "the script is over");
            play = plays_[links++];
        }
        wire::StageMessage message;
        if (!stream->Read(&message) || !message.has_start()) return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "no start");
        ::Restore(*stream, 0, {}, {}, {});
        if (!stream->Read(&message) || !message.has_restored()) return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "not restored");
        return play(*context, *stream);
    }

    size_t links = 0;

private:
    const Job job_;
    const size_t stage_;
    const std::vector<Play> plays_;
};

// A call that says and takes nothing until the worker lets go of it.
grpc::Status Silence(grpc::ServerContext& context) {
    while (!context.IsCancelled()) std::this_thread::sleep_for(10ms);
    return grpc::Status::CANCELLED;
}

void WriteBytes(Stream& stream, const std::string& bytes, bool gradient = false) {
    wire::StageMessage message;
    for (size_t offset = 0; offset < bytes.size(); offset += 64 * 1024) {
        if (gradient) message.set_gradient_data(bytes.substr(offset, 64 * 1024));
        else message.set_data(bytes.substr(offset, 64 * 1024));
        stream.Write(message);
    }
}

std::string Floats(size_t count, float value) {
    std::string bytes(count * sizeof(float), '\0');
    for (size_t i = 0; i < count; ++i) std::memcpy(bytes.data() + i * sizeof(float), &value, sizeof(float));
    return bytes;
}

// A piece's made-up activation, of `value`, and its targets (class 1)
wire::StageMessage ForwardHeader(uint64_t step, StagePiece piece, uint64_t rows, uint64_t width) {
    wire::StageMessage message;
    auto* forward = message.mutable_forward();
    forward->set_step(step);
    forward->set_piece(static_cast<uint32_t>(piece.index));
    forward->set_pieces(static_cast<uint32_t>(piece.count));
    forward->mutable_output()->set_type(wire::DATA_TYPE_FLOAT32);
    forward->mutable_output()->add_shape(rows);
    forward->mutable_output()->add_shape(width);
    forward->mutable_targets()->set_type(wire::DATA_TYPE_INT32);
    forward->mutable_targets()->add_shape(rows);
    forward->set_bytes(rows * width * 4 + rows * 4);
    return message;
}

void GiveForward(Stream& stream, uint64_t step, StagePiece piece, uint64_t rows, uint64_t width, float value) {
    stream.Write(ForwardHeader(step, piece, rows, width));
    std::string targets(rows * 4, '\0');
    for (uint64_t row = 0; row < rows; ++row) targets[row * 4] = 1;
    WriteBytes(stream, Floats(rows * width, value) + targets);
}

wire::StageMessage WorkMessage(const Job& job, uint64_t steps) {
    wire::StageMessage message;
    message.mutable_work()->set_first_step(1);
    message.mutable_work()->set_steps(steps);
    auto* lease = message.mutable_work()->add_leases();
    lease->mutable_chunk()->set_local_path(job.part);
    lease->set_rows(steps * job.batch);
    return message;
}

// Runs the script's worker to its end.
GroupWorkerStatus RunScript(Script& script, cyxwiz::servernode::GroupWorkerOptions (*options)(int, const std::string&) = Options) {
    const Server server(script);
    GroupWorker worker(options(server.port, "ticket"));
    worker.Start();
    const bool done = Waited([&] { return worker.Done(); });
    worker.Stop();
    REQUIRE(done);
    return worker.Status();
}

}  // namespace

TEST_CASE("A model in stages, a worker each, trains as in one part, batches in pieces or whole", "[group][worker][pieces]") {
    const Folder folder;
    Job job;
    job.graph = cyxwiz::test::PipelineGraph(job.batch, static_cast<int>(kSeed));
    job.part = folder.Rows(job.rows);
    job.pieces = GENERATE(1u, 2u, 4u);
    job.cuts = GENERATE(std::vector<uint32_t>{2, 4}, std::vector<uint32_t>{2}, std::vector<uint32_t>{});
    INFO(job.pieces << " pieces, " << job.Stages() << " stages");
    const Outcome split = RunJob(job);
    for (const auto& [worker, description] : split.descriptions) {
        CHECK(description.stage_pieces() == job.pieces);
        CHECK(description.one_piece_reason().empty());
    }
    for (const auto& [step, record] : split.steps) {
        CHECK(record.pieces == job.pieces);
        CHECK(record.divisor == (job.pieces == 1 ? 1.0 : 8.0));
    }
    CheckAgainstOnePart(job, split, job.pieces);
}

TEST_CASE("With 16-bit values at the cuts a model in stages trains the same each time, and nearly as in one part", "[group][worker][pieces]") {
    const Folder folder;
    Job job;
    job.graph = cyxwiz::test::PipelineGraph(job.batch, static_cast<int>(kSeed));
    job.part = folder.Rows(job.rows);
    job.pieces = GENERATE(1u, 4u);
    job.cuts = GENERATE(std::vector<uint32_t>{2, 4}, std::vector<uint32_t>{2}, std::vector<uint32_t>{});
    job.encoding = wire::STAGE_ENCODING_FLOAT16;
    INFO(job.pieces << " pieces, " << job.Stages() << " stages");
    const Outcome split = RunJob(job);
    if (job.cuts.empty()) {  // nothing crosses a cut
        CheckAgainstOnePart(job, split, job.pieces);
        return;
    }
    const Outcome again = RunJob(job);
    CHECK(split.Losses() == again.Losses());
    CHECK(split.states == again.states);
    CHECK(split.optimizers == again.optimizers);
    const Trained whole = TrainInOnePart(job, job.pieces);
    REQUIRE(split.Losses().size() == whole.losses.size());
    for (size_t step = 0; step < whole.losses.size(); ++step) {
        INFO("step " << step + 1 << ": " << split.Losses()[step] << " and " << whole.losses[step]);
        CHECK(std::abs(split.Losses()[step] - whole.losses[step]) <= 1e-3);
    }
    CHECK(split.Values().size() == whole.values.size());
    CHECK(split.Values() != whole.values);  // the values were rounded
}

TEST_CASE("A batch shorter than the others has fewer pieces", "[group][worker][pieces]") {
    const Folder folder;
    Job job;
    job.graph = cyxwiz::test::PipelineGraph(job.batch, static_cast<int>(kSeed));
    job.rows = 3 * 8 + 5;
    job.part = folder.Rows(job.rows);
    job.cuts = {2, 4};
    const Outcome split = RunJob(job);
    REQUIRE(split.steps.size() == 4);
    CHECK(split.steps.at(3).rows == std::vector<uint64_t>{2, 2, 2, 2});
    CHECK(split.steps.at(4).rows == std::vector<uint64_t>{2, 2, 1});
    CHECK(split.steps.at(4).divisor == 5.0);
    for (const auto& [worker, description] : split.descriptions) CHECK(description.stage_pieces() == 4);
    CheckAgainstOnePart(job, split, 4);
}

TEST_CASE("A model that does not allow pieces travels in whole batches, and every stage says why", "[group][worker][pieces]") {
    const Folder folder;
    Job job;
    job.graph = GraphWith(gui::NodeType::BatchNorm, job.batch);
    job.part = folder.Rows(job.rows);
    job.cuts = {2, 4};
    const Outcome split = RunJob(job);
    CHECK(split.descriptions.size() == 3);
    for (const auto& [worker, description] : split.descriptions) {
        INFO(description.one_piece_reason());
        CHECK(description.stage_pieces() == 1);
        CHECK(description.one_piece_reason().find("takes its statistics from the whole batch") != std::string::npos);
    }
    for (const auto& [step, record] : split.steps) CHECK((record.pieces == 1 && record.divisor == 1.0));
    CheckAgainstOnePart(job, split, 1);
}

TEST_CASE("No stage waits for an answer to a piece, or for the next one", "[group][worker][pieces]") {
    const Folder folder;
    Job job;
    job.graph = cyxwiz::test::PipelineGraph(job.batch, static_cast<int>(kSeed));
    job.part = folder.Rows(job.rows);
    job.cuts = {2, 4};
    Manner manner;
    SECTION("the first stage sends all of a step without a gradient") { manner.holds_gradients = true; }
    SECTION("the last stage answers each piece without the next") { manner.holds_outputs = true; }
    CheckAgainstOnePart(job, RunJob(job, manner), 4);
}

TEST_CASE("After a break in the middle of a step the stages go on from the checkpoint, to the same end", "[group][worker][pieces]") {
    const Folder folder;
    Job job;
    job.graph = cyxwiz::test::PipelineGraph(job.batch, static_cast<int>(kSeed));
    job.part = folder.Rows(job.rows);
    job.cuts = {2, 4};
    Manner manner;
    manner.breaks_at = GENERATE(0, 1, 2);
    manner.break_piece = GENERATE(1u, 3u);
    manner.break_is_stale = manner.break_piece == 3;
    SECTION("before the first checkpoint") { manner.break_step = 2; }
    SECTION("after it") { manner.break_step = 4; }
    INFO("stage " << manner.breaks_at << ", step " << manner.break_step << ", piece " << manner.break_piece);
    if (manner.breaks_at == 1) job.encoding = wire::STAGE_ENCODING_FLOAT16;  // the second stage sends both ways
    const Outcome broken = RunJob(job, manner);
    CHECK(broken.restores == (manner.break_step == 2 ? std::vector<uint64_t>{0, 0} : std::vector<uint64_t>{0, 2}));
    const Outcome whole = RunJob(job);
    CHECK(broken.Losses() == whole.Losses());
    CHECK(broken.states == whole.states);
    CHECK(broken.optimizers == whole.optimizers);
}

TEST_CASE("Large activations through a slow line lock nobody up", "[group][worker][pieces][large]") {
    // Pieces of 2 MB each way, more than what the connections take in by themselves
    const Folder folder;
    Job job;
    job.batch = 1024;
    job.rows = 2 * job.batch;
    job.graph = cyxwiz::test::PipelineGraph(job.batch, static_cast<int>(kSeed), false, 2048);
    job.part = folder.Rows(job.rows);
    job.cuts = {2, 4};
    Manner manner;
    const int stage = GENERATE(0, 1, 2);
    SECTION("a stage's messages are read slowly") { manner.slow_from = stage; }
    SECTION("a stage gets its messages slowly") { manner.slow_to = stage; }
    const Outcome split = RunJob(job, manner);
    for (const double loss : split.Losses()) CHECK(std::isfinite(loss));
}

TEST_CASE("What goes wrong in a step ends the worker with the reason", "[group][worker][pieces]") {
    const Folder folder;
    Job job;
    job.graph = cyxwiz::test::PipelineGraph(job.batch, static_cast<int>(kSeed));
    job.part = folder.Rows(job.rows);
    job.cuts = {2};
    const auto started = Clock::now();
    const auto fails = [&](size_t stage, const Script::Play& play, const std::string& words, wire::LeaveRequest::Reason reason) {
        Script script(job, stage, {play});
        const GroupWorkerStatus status = RunScript(script);
        INFO(status.text);
        CHECK(status.state == GroupWorkerState::Failed);
        CHECK(status.text.find(words) != std::string::npos);
        CHECK(status.stage_steps == 0);
        REQUIRE(script.leaves.size() == 1);
        CHECK(script.leaves[0].reason() == reason);
        CHECK(script.leaves[0].text() == status.text);
    };
    const auto training = wire::LeaveRequest::REASON_TRAINING_ERROR;

    SECTION("values that travel in a way the worker does not know") {
        job.encoding = static_cast<wire::StageEncoding>(7);
        Script script(job, 1, {});
        const GroupWorkerStatus status = RunScript(script);
        CHECK(status.state == GroupWorkerState::Failed);
        CHECK(status.text.find("in a way this node does not know (7)") != std::string::npos);
        CHECK(script.links == 0);
        CHECK(script.leaves.size() == 1);
    }
    SECTION("a piece out of turn") {
        fails(1, [](grpc::ServerContext& context, Stream& stream) {
            GiveForward(stream, 1, {1, 4}, 2, 32, 0.5f);
            GiveForward(stream, 1, {3, 4}, 2, 32, 0.5f);
            return Silence(context);
        }, "the activation of step 1, piece 3 of 4; this stage expects step 1, piece 2 of 4", training);
    }
    SECTION("another number of pieces") {
        fails(1, [](grpc::ServerContext& context, Stream& stream) {
            GiveForward(stream, 1, {1, 4}, 2, 32, 0.5f);
            GiveForward(stream, 1, {2, 3}, 2, 32, 0.5f);
            return Silence(context);
        }, "piece 2 of 3; this stage expects step 1, piece 2 of 4", training);
    }
    SECTION("too many bytes") {
        fails(1, [](grpc::ServerContext& context, Stream& stream) {
            stream.Write(ForwardHeader(1, {1, 4}, 2, 32));
            WriteBytes(stream, std::string(2 * 32 * 4 + 2 * 4 + 1, '\0'));
            return Silence(context);
        }, "265 bytes of data came, where 264 were due", training);
    }
    SECTION("an activation that gives no finite loss, while more pieces come") {
        fails(1, [](grpc::ServerContext& context, Stream& stream) {
            for (size_t index = 1; index <= 4; ++index) {
                GiveForward(stream, 1, {index, 4}, 2, 32, std::numeric_limits<float>::quiet_NaN());
            }
            return Silence(context);
        }, "the loss is not a finite number", training);
    }
    SECTION("a gradient that cannot be the output's") {
        // What the first stage gets for its first piece, or its last
        const int which = GENERATE(0, 1, 2, 3, 4);
        const std::vector<std::string> words{"no header announced it", "the gradient of step 1, piece 2 of 4; this stage waits for that of step 1, piece 1 of 4",
                                             "the divisor of the step's gradients is 0", "the divisor of the step's gradients is", "the gradient is float32 [2, 31]"};
        INFO(words[static_cast<size_t>(which)]);
        fails(0, [&, which](grpc::ServerContext& context, Stream& stream) {
            stream.Write(WorkMessage(job, 1));
            uint64_t bytes = 0;
            wire::StageMessage message;
            for (uint64_t pieces = 0; pieces < 4 || bytes > 0;) {  // all outputs
                if (!stream.Read(&message)) return grpc::Status::OK;
                if (message.has_forward()) {
                    ++pieces;
                    bytes = message.forward().bytes();
                } else {
                    bytes -= message.data().size();
                }
            }
            const bool at_the_end = which == 2 || which == 3;
            for (uint32_t index = 1; index <= (at_the_end ? 4u : 1u); ++index) {
                wire::StageMessage answer;
                auto* backward = answer.mutable_backward();
                backward->set_step(1);
                backward->set_piece(which == 1 ? 2 : index);
                backward->set_pieces(4);
                backward->mutable_gradient()->set_type(wire::DATA_TYPE_FLOAT32);
                backward->mutable_gradient()->add_shape(2);
                const uint64_t width = which == 4 ? 31 : 32;
                backward->mutable_gradient()->add_shape(width);
                backward->set_bytes(2 * width * 4);
                if (index == 4) backward->set_divisor(which == 2 ? 0.0 : std::numeric_limits<double>::quiet_NaN());
                stream.Write(answer);
                WriteBytes(stream, Floats(2 * width, 0.01f), which != 0);
            }
            return Silence(context);
        }, words[static_cast<size_t>(which)], training);
    }
    SECTION("rows that are not there") {
        fails(0, [&](grpc::ServerContext& context, Stream& stream) {
            wire::StageMessage message = WorkMessage(job, 1);
            message.mutable_work()->mutable_leases(0)->mutable_chunk()->set_local_path((folder.path / "none.parquet").string());
            stream.Write(message);
            return Silence(context);
        }, "none.parquet", wire::LeaveRequest::REASON_DATA_ERROR);
    }
    SECTION("an error that nothing catches, with the link open") {
        // The device is chosen when the stage is built and again for its rows.
        static std::atomic<int> choices{0};
        choices = 0;
        Script script(job, 0, {[&](grpc::ServerContext& context, Stream& stream) {
            stream.Write(WorkMessage(job, 1));
            return Silence(context);
        }});
        const GroupWorkerStatus status = RunScript(script, [](int port, const std::string& ticket) {
            auto options = Options(port, ticket);
            options.select_device = [] {
                if (++choices > 1) throw std::runtime_error("the device is gone");
                SelectArrayFireCpu();
            };
            return options;
        });
        CHECK(status.state == GroupWorkerState::Failed);
        CHECK(status.text.find("the device is gone") != std::string::npos);
        CHECK(script.leaves.size() == 1);
    }
    CHECK(Clock::now() - started < 60s);
}

TEST_CASE("A worker that cannot send hears the coordinator's reason", "[group][worker][pieces][large]") {
    const Folder folder;
    Job job;
    job.batch = 4096;
    job.rows = 2 * job.batch;
    job.graph = cyxwiz::test::PipelineGraph(job.batch, static_cast<int>(kSeed), false, 1024);
    job.part = folder.Rows(job.rows);
    job.cuts = {2};
    // Takes the first output's header, and nothing of its 4 MB.
    const auto stops_taking = [&](const wire::StageMessage& end) {
        return [&job, end](grpc::ServerContext&, Stream& stream) {
            stream.Write(WorkMessage(job, 2));
            wire::StageMessage message;
            if (!stream.Read(&message) || !message.has_forward()) return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "no output");
            std::this_thread::sleep_for(300ms);  // it sends until nothing takes any more
            if (end.has_end()) stream.Write(end);
            return end.has_end() ? grpc::Status::OK : grpc::Status(grpc::StatusCode::UNAVAILABLE, "the line broke");
        };
    };
    const wire::StageMessage over = EndMessage("the script says why", wire::GROUP_REFUSAL_JOB_ENDED);
    SECTION("at once") {
        Script script(job, 0, {stops_taking(over)});
        const GroupWorkerStatus status = RunScript(script);
        CHECK(status.state == GroupWorkerState::Finished);
        CHECK(status.text == "the script says why");
        CHECK(script.links == 1);
    }
    SECTION("after another stage dropped, and after the line broke") {
        Script script(job, 0, {stops_taking(EndMessage("stage 1 dropped", wire::GROUP_REFUSAL_STALE)), stops_taking({}), stops_taking(over)});
        const GroupWorkerStatus status = RunScript(script);
        CHECK(status.state == GroupWorkerState::Finished);
        CHECK(status.text == "the script says why");
        CHECK(script.links == 3);
        CHECK(status.stage_restores == 2);
    }
}

TEST_CASE("Stop ends a stage's worker whatever it is doing, and so does a coordinator that is gone", "[group][worker][pieces][large]") {
    const Folder folder;
    Job job;
    job.batch = 4096;
    job.rows = 2 * job.batch;
    job.graph = cyxwiz::test::PipelineGraph(job.batch, static_cast<int>(kSeed), false, 1024);
    job.part = folder.Rows(job.rows);
    job.cuts = {2};
    job.rejoin_seconds = 1.5;
    const bool gone = GENERATE(false, true);
    std::atomic<bool> there{false};  // the worker does what the section says
    size_t stage = 0;
    Script::Play play;
    SECTION("waiting for a piece") {
        stage = 1;
        play = [&](grpc::ServerContext& context, Stream&) {
            there = true;
            return Silence(context);
        };
    }
    SECTION("waiting for the rest of a piece") {
        stage = 1;
        play = [&](grpc::ServerContext& context, Stream& stream) {
            stream.Write(ForwardHeader(1, {1, 4}, 1024, 1024));
            WriteBytes(stream, std::string(100'000, '\0'));
            there = true;
            return Silence(context);
        };
    }
    SECTION("sending, with the next pieces waiting") {
        play = [&](grpc::ServerContext& context, Stream& stream) {
            stream.Write(WorkMessage(job, 2));
            wire::StageMessage message;
            there = stream.Read(&message) && message.has_forward();
            std::this_thread::sleep_for(300ms);
            return Silence(context);
        };
    }
    SECTION("computing, with the next pieces waiting") {
        stage = 1;
        play = [&](grpc::ServerContext& context, Stream& stream) {
            for (size_t index = 1; index <= 4; ++index) {
                GiveForward(stream, 1, {index, 4}, 1024, 1024, 0.5f);
                there = true;
            }
            return Silence(context);
        };
    }
    Script script(job, stage, {play});
    Server server(script);
    GroupWorker worker(Options(server.port, "ticket"));
    worker.Start();
    CHECK(Waited([&] { return there.load() || worker.Done(); }));
    REQUIRE(there.load());
    std::this_thread::sleep_for(100ms);
    const auto started = Clock::now();
    if (gone) {
        server.Stop();
        CHECK(Waited([&] { return worker.Done(); }));
        CHECK(worker.Status().state == GroupWorkerState::Failed);
        CHECK(worker.Status().text.find("did not come back within 1.5 s") != std::string::npos);
        CHECK(Clock::now() - started < 30s);
    }
    worker.Stop();
    if (!gone) {
        CHECK(Clock::now() - started < 10s);
        CHECK(worker.Status().state == GroupWorkerState::Finished);
        CHECK(worker.Status().text == "Stopped on this node");
        std::lock_guard<std::mutex> lock(script.mutex);
        REQUIRE(script.leaves.size() == 1);
        CHECK(script.leaves[0].reason() == wire::LeaveRequest::REASON_OWNER_STOP);
    }
}
