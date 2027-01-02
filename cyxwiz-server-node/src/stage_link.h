#pragma once

// A pipeline stage's link to its group's coordinator (StageLink in
// training_group.proto), read and written at the same time.
//
// A link begins with the state the steps go on from, which the worker's own
// thread reads and answers (Read, Write). From Start on three threads share it:
//  - the worker's thread, which has the stage, asks what is next (Next),
//    computes it and hands over what came of it (Send);
//  - the reading thread takes in all that comes, whatever the stage is doing. It
//    checks a message against the stage's shapes and against what is due before
//    it makes room for its bytes, and keeps each piece until the stage takes it.
//    It never waits for the stage, so no stage can hold up another one's sending.
//    It has one step's pieces at most: a step begins only after this stage has
//    given the last gradient of the step before;
//  - the writing thread sends, so that the next piece is computed meanwhile. A
//    piece is begun only while no more than one is still to be sent, so at most
//    two wait for the line, in the host's memory.
// What ends the link ends it for all three: Next and Send say so at once, what
// waits is dropped, and Finish ends the two threads.

#include "core/pipeline_stage_session.h"

#include <grpcpp/support/sync_stream.h>
#include <training_group.pb.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace cyxwiz::servernode {

using StageStream = grpc::ClientReaderWriterInterface<protocol::StageMessage, protocol::StageMessage>;

// A tensor's header: its type and shape.
void PutTensor(const StageTensorBytes& tensor, protocol::StageTensor& wire);

// "step 3, piece 2 of 4"
std::string PieceWords(uint64_t step, const StagePiece& piece);

// What the stage says of a message that has no place where it came.
std::string OutOfTurn(const protocol::StageMessage& message);

// What the steps' messages are checked against: the stage as it was built, so
// that the reading thread need not touch it.
struct StageTraffic {
    bool first = false;
    bool last = false;                 // both: the whole model in one stage
    std::vector<size_t> input_shape;   // one sample, as PipelineStageSession gives it
    std::vector<size_t> output_shape;
    size_t batch_size = 1;
    size_t rows_per_piece = 1;         // of every piece but a batch's last
    uint64_t next_step = 1;
    size_t data_bytes = 64 * 1024;     // a data message this side sends
    // How outputs and gradients travel. The stage has them as float32 either way:
    // the writing and the reading thread turn them into 16-bit values and back.
    protocol::StageEncoding encoding = protocol::STAGE_ENCODING_PLAIN;
};

// A step's piece from the coordinator, whole: the activation of the stage
// before with its targets, or the gradient from the stage after.
struct StagePieceIn {
    uint64_t step = 0;
    StagePiece piece;
    bool checkpoint = false;
    bool last = false;
    StageTensorBytes tensor;
    StageTensorBytes targets;
    double loss = 0.0;     // with a step's last gradient, and so the divisor
    double divisor = 0.0;
};

// How a link ended.
struct StageLinkOver {
    enum class How {
        Ended,    // the coordinator ended it: `end`
        Broken,   // nothing more comes, and nothing said why
        Refused,  // something came that has no place there: `text`
    };
    How how = How::Broken;
    protocol::StageEnd end;
    std::string text;
};

class StageLink {
public:
    // `cancel` ends the stream's call, from any thread. Both outlive the link.
    StageLink(StageStream& stream, std::function<void()> cancel);
    ~StageLink();
    StageLink(const StageLink&) = delete;
    StageLink& operator=(const StageLink&) = delete;

    // Before Start, on the calling thread. False: the link is over, or takes
    // nothing more (WaitOver).
    bool Read(protocol::StageMessage& message);
    bool Write(const protocol::StageMessage& message);

    // The stage holds its state: its steps' traffic begins.
    void Start(StageTraffic traffic);

    enum class Turn {
        OwnForward,  // the first stage's next piece, from its rows
        Forward,     // `piece`: an activation
        Backward,    // `piece`: a gradient, or the answer to the whole model's loss
        Work,        // `work`: rows for the steps that follow
        Over,        // the link takes or gives nothing more (WaitOver)
    };
    // Waits for what the stage does next. A forward goes before a backward: the
    // stages after this one have nothing to do without it. `own_forward`: the
    // first stage has a piece to run forward.
    Turn Next(bool own_forward, StagePieceIn& piece, protocol::StageWork& work);

    // Hands over a message, and the bytes that follow it as gradient_data after a
    // backward and as data after any other. Returns when there is room for it, as
    // there is for what Next asked for. False: the link takes nothing more (WaitOver).
    // The header says what `bytes` are; on the wire they have the link's encoding.
    bool Send(protocol::StageMessage message, std::string bytes = {}, std::string more_bytes = {});

    // Whether the link is still of use, for work that takes longer than a piece.
    bool Open() const;

    // Waits until the link is over and says how; after a send that failed it reads
    // on to the coordinator's reason. Throws what one of the threads threw.
    const StageLinkOver& WaitOver();

    // Ends both threads and the call, and gives its status: the reason, when the
    // link broke. The destructor does it too.
    grpc::Status Finish();

private:
    // A piece whose bytes are on their way.
    struct Coming {
        StagePieceIn in;
        size_t tensor_bytes = 0;
        size_t target_bytes = 0;
        int exponent = 0;  // the tensor's, when it travels as 16-bit values
        bool under_way = false;

        size_t Left() const { return tensor_bytes - in.tensor.bytes.size() + target_bytes - in.targets.bytes.size(); }
    };
    // What goes out, in the order it was handed over.
    struct Outgoing {
        protocol::StageMessage message;
        std::string bytes;
        std::string more_bytes;
    };
    // An output that was handed over and whose gradient has not come.
    struct Awaited {
        uint64_t step = 0;
        StagePiece piece;
        std::vector<size_t> shape;
    };

    void ReadAll();
    void WriteAll();
    bool WriteOut(Outgoing& out);
    void Encode(Outgoing& out) const;
    // Each says what is wrong with the message, or takes it in.
    std::string TakeIn(protocol::StageMessage& message);
    std::string BeginForward(const protocol::StageForward& forward);
    std::string BeginBackward(const protocol::StageBackward& backward);
    std::string ValuesFrom(const protocol::StageTensor& wire, Coming& coming) const;
    std::string AddBytes(Coming& coming, const std::string& data, std::deque<StagePieceIn>& whole);
    std::string ActivationProblem(const StageTensorBytes& tensor, const StagePiece& piece) const;
    std::string TargetsProblem(const StageTensorBytes& targets, size_t rows) const;
    void Conclude(StageLinkOver over);
    void KeepError();
    // With the lock held:
    bool IsOver() const { return over_ || error_ || send_failed_; }
    bool HasRoom() const { return outgoing_.size() + (sending_ ? 1 : 0) < kMostUnsent; }

    static constexpr size_t kMostUnsent = 2;

    StageStream& stream_;
    const std::function<void()> cancel_;
    StageTraffic traffic_;
    std::thread reader_;
    std::thread writer_;

    // The reading thread's own
    Coming forward_;
    Coming backward_;
    uint64_t due_step_ = 1;  // the forward that is due
    StagePiece due_;         // ... and its count, once the step's first piece has come
    bool last_step_came_ = false;

    mutable std::mutex mutex_;  // of all below
    std::condition_variable changed_;
    std::deque<StagePieceIn> forwards_;
    std::deque<StagePieceIn> backwards_;
    std::optional<protocol::StageWork> work_;
    std::deque<Outgoing> outgoing_;
    bool sending_ = false;            // one that is no longer in outgoing_
    std::deque<Awaited> awaited_;
    size_t unanswered_ = 0;           // forwards that came and whose gradient was not handed over
    bool send_failed_ = false;
    std::optional<StageLinkOver> over_;
    std::exception_ptr error_;
    bool closing_ = false;
    bool finished_ = false;
    grpc::Status status_;
};

}  // namespace cyxwiz::servernode
