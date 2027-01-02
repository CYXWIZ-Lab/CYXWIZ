// A stage's link (stage_link.h) over a stream that holds nothing by itself: a
// message that is sent stays with its sender until the test takes it, so nothing
// here can lean on what a network would keep. No stage and no model: what the
// stage would hand over is made up.

#include <grpcpp/grpcpp.h>

#include "stage_link.h"

#include "core/half_values.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace wire = cyxwiz::protocol;
using namespace std::chrono_literals;
using cyxwiz::StagePiece;
using cyxwiz::servernode::StageLink;
using cyxwiz::servernode::StageLinkOver;
using cyxwiz::servernode::StagePieceIn;
using cyxwiz::servernode::StageTraffic;
using Turn = StageLink::Turn;

// Longer than anything here takes on a busy machine
constexpr auto kLong = 20s;

class FakeStream final : public cyxwiz::servernode::StageStream {
public:
    // ---- the link's side
    bool Read(wire::StageMessage* message) override {
        std::unique_lock<std::mutex> lock(mutex_);
        waits_ = coming_.empty();
        changed_.notify_all();
        changed_.wait(lock, [this] { return !coming_.empty() || over_ || unreadable_; });
        waits_ = false;
        if (throws_) throw std::bad_alloc();
        if (coming_.empty()) return false;
        *message = std::move(coming_.front());
        coming_.pop_front();
        return true;
    }
    bool Write(const wire::StageMessage& message, grpc::WriteOptions) override {
        std::unique_lock<std::mutex> lock(mutex_);
        if (over_ || deaf_) return false;
        offered_ = message;
        changed_.notify_all();
        changed_.wait(lock, [this] { return !offered_ || over_ || deaf_; });
        const bool taken = !offered_;
        offered_.reset();
        return taken;
    }
    bool WritesDone() override { return true; }
    grpc::Status Finish() override {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this] { return over_; });
        return status_;
    }
    void WaitForInitialMetadata() override {}
    bool NextMessageSize(uint32_t*) override { return false; }
    void Cancel() {
        std::lock_guard<std::mutex> lock(mutex_);
        ++cancels_;
        EndLocked({grpc::StatusCode::CANCELLED, "cancelled"});
    }

    // ---- the test's: the coordinator
    void Give(wire::StageMessage message) {
        std::lock_guard<std::mutex> lock(mutex_);
        coming_.push_back(std::move(message));
        changed_.notify_all();
    }
    // The next message that the link sends; nothing when none comes in time.
    std::optional<wire::StageMessage> Take(std::chrono::milliseconds time = kLong) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!changed_.wait_for(lock, time, [this] { return offered_.has_value(); })) return std::nullopt;
        std::optional<wire::StageMessage> message = std::move(offered_);
        offered_.reset();
        changed_.notify_all();
        return message;
    }
    // The link has taken in all it was given and reads on.
    bool AllRead() {
        std::unique_lock<std::mutex> lock(mutex_);
        return changed_.wait_for(lock, kLong, [this] { return coming_.empty() && waits_; });
    }
    void End(grpc::Status status) {
        std::lock_guard<std::mutex> lock(mutex_);
        EndLocked(std::move(status));
    }
    // It takes nothing more; what it has still to say can be read.
    void StopTaking() {
        std::lock_guard<std::mutex> lock(mutex_);
        deaf_ = true;
        changed_.notify_all();
    }
    // A message comes that cannot be read; the call itself goes on.
    void GiveUnreadable() {
        std::lock_guard<std::mutex> lock(mutex_);
        unreadable_ = true;
        changed_.notify_all();
    }
    void ThrowInRead() {
        std::lock_guard<std::mutex> lock(mutex_);
        throws_ = unreadable_ = true;
        changed_.notify_all();
    }
    int Cancels() {
        std::lock_guard<std::mutex> lock(mutex_);
        return cancels_;
    }

private:
    void EndLocked(grpc::Status status) {
        if (!over_) status_ = std::move(status);
        over_ = true;
        changed_.notify_all();
    }

    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<wire::StageMessage> coming_;
    std::optional<wire::StageMessage> offered_;
    bool waits_ = false, over_ = false, deaf_ = false, unreadable_ = false, throws_ = false;
    int cancels_ = 0;
    grpc::Status status_;
};

// 8 rows in pieces of 2; a row is 3 values on its way in and 5 on its way out.
constexpr size_t kIn = 3, kOut = 5, kRows = 2;

StageTraffic Traffic(bool first, bool last) {
    StageTraffic traffic;
    traffic.first = first;
    traffic.last = last;
    traffic.input_shape = {kIn};
    traffic.output_shape = {kOut};
    traffic.batch_size = 8;
    traffic.rows_per_piece = kRows;
    traffic.data_bytes = 16;
    return traffic;
}

void PutShape(wire::StageTensor& tensor, size_t rows, size_t values) {
    tensor.set_type(wire::DATA_TYPE_FLOAT32);
    tensor.add_shape(rows);
    if (values) tensor.add_shape(values);
}

// Bytes no other piece has
std::string Bytes(uint64_t step, size_t piece, size_t size) {
    std::string bytes(size, '\0');
    for (size_t i = 0; i < size; ++i) bytes[i] = static_cast<char>(step * 31 + piece * 7 + i);
    return bytes;
}

wire::StageMessage ForwardHeader(uint64_t step, StagePiece piece, size_t values, size_t rows = kRows) {
    wire::StageMessage message;
    auto* forward = message.mutable_forward();
    forward->set_step(step);
    forward->set_piece(static_cast<uint32_t>(piece.index));
    forward->set_pieces(static_cast<uint32_t>(piece.count));
    PutShape(*forward->mutable_output(), rows, values);
    PutShape(*forward->mutable_targets(), rows, 0);
    forward->mutable_targets()->set_type(wire::DATA_TYPE_INT32);
    forward->set_bytes(rows * values * 4 + rows * 4);
    return message;
}

wire::StageMessage BackwardHeader(uint64_t step, StagePiece piece, size_t values, size_t rows = kRows) {
    wire::StageMessage message;
    auto* backward = message.mutable_backward();
    backward->set_step(step);
    backward->set_piece(static_cast<uint32_t>(piece.index));
    backward->set_pieces(static_cast<uint32_t>(piece.count));
    PutShape(*backward->mutable_gradient(), rows, values);
    backward->set_bytes(rows * values * 4);
    if (piece.IsLast()) {
        backward->set_loss(0.5);
        backward->set_divisor(piece.count == 1 ? 1.0 : 8.0);
    }
    return message;
}

wire::StageMessage Data(std::string bytes, bool gradient = false) {
    wire::StageMessage message;
    if (gradient) message.set_gradient_data(std::move(bytes));
    else message.set_data(std::move(bytes));
    return message;
}

void GiveForward(FakeStream& stream, uint64_t step, StagePiece piece) {
    stream.Give(ForwardHeader(step, piece, kIn));
    const std::string bytes = Bytes(step, piece.index, kRows * kIn * 4 + kRows * 4);
    stream.Give(Data(bytes.substr(0, 10)));
    stream.Give(Data(bytes.substr(10)));  // over the end of the activation into the targets
}

void GiveBackward(FakeStream& stream, uint64_t step, StagePiece piece) {
    stream.Give(BackwardHeader(step, piece, kOut));
    stream.Give(Data(Bytes(step, piece.index, kRows * kOut * 4), true));
}

bool SendOutput(StageLink& link, uint64_t step, StagePiece piece) {
    return link.Send(ForwardHeader(step, piece, kOut), Bytes(step, piece.index, kRows * kOut * 4), Bytes(step, piece.index, kRows * 4));
}

bool SendGradient(StageLink& link, uint64_t step, StagePiece piece) {
    return link.Send(BackwardHeader(step, piece, kIn), Bytes(step, piece.index, kRows * kIn * 4));
}

// Takes a header and all its bytes out of the stream.
bool TakeWhole(FakeStream& stream, wire::StageMessage::KindCase kind, uint64_t step, StagePiece piece) {
    const auto header = stream.Take();
    if (!header || header->kind_case() != kind) return false;
    const bool gradient = kind == wire::StageMessage::kBackward;
    if (gradient ? header->backward().step() != step || header->backward().piece() != piece.index
                 : header->forward().step() != step || header->forward().piece() != piece.index) {
        return false;
    }
    const size_t size = static_cast<size_t>(gradient ? header->backward().bytes() : header->forward().bytes());
    std::string bytes;
    while (bytes.size() < size) {
        const auto data = stream.Take();
        if (!data || (gradient ? !data->has_gradient_data() : !data->has_data())) return false;
        bytes += gradient ? data->gradient_data() : data->data();
    }
    const std::string expected = gradient ? Bytes(step, piece.index, size)
                                          : Bytes(step, piece.index, size - kRows * 4) + Bytes(step, piece.index, kRows * 4);
    return bytes == expected;
}

// A link and the stream it is on. What may wait for ever is asked from a thread.
struct Fixture {
    explicit Fixture(StageTraffic traffic) : link(std::make_unique<StageLink>(stream, [this] { stream.Cancel(); })) { link->Start(std::move(traffic)); }

    Turn Next(bool own_forward = false) {
        std::future<Turn> next = std::async(std::launch::async, [&] { return link->Next(own_forward, piece, work); });
        if (next.wait_for(kLong) == std::future_status::ready) return next.get();
        FAIL_CHECK("the stage waits for ever");
        stream.Cancel();
        return next.get();
    }
    // Nothing to do for the stage now
    bool Waits(bool own_forward = false) {
        std::future<Turn> next = std::async(std::launch::async, [&] { return link->Next(own_forward, piece, work); });
        const bool waits = next.wait_for(200ms) == std::future_status::timeout;
        if (waits) stream.Cancel();  // the last question of a test
        next.get();
        return waits;
    }
    // The link is over, and the stage hears it before all that still waits.
    void Ends() {
        for (const auto until = std::chrono::steady_clock::now() + kLong; link->Open() && std::chrono::steady_clock::now() < until;) {
            std::this_thread::sleep_for(1ms);
        }
        REQUIRE_FALSE(link->Open());
        REQUIRE(Next(true) == Turn::Over);
    }
    // The link refuses what it was given last, and says `words` of it.
    void Refuses(const std::string& words) {
        Ends();
        const StageLinkOver& over = link->WaitOver();
        INFO(over.text);
        CHECK(over.how == StageLinkOver::How::Refused);
        CHECK(over.text.find(words) != std::string::npos);
    }

    FakeStream stream;
    std::unique_ptr<StageLink> link;
    StagePieceIn piece;
    wire::StageWork work;
};

}  // namespace

TEST_CASE("A stage takes a forward before a backward, and each kind in order", "[stage-link]") {
    Fixture at(Traffic(false, false));
    // Two outputs are out, so their gradients may come; they come before the third piece.
    for (size_t index = 1; index <= 2; ++index) {
        GiveForward(at.stream, 1, {index, 4});
        REQUIRE(at.Next() == Turn::Forward);
        CHECK((at.piece.step == 1 && at.piece.piece.index == index && at.piece.piece.count == 4));
        CHECK(at.piece.tensor.shape == std::vector<size_t>{kRows, kIn});
        const std::string bytes = Bytes(1, index, kRows * kIn * 4 + kRows * 4);
        CHECK(at.piece.tensor.bytes == bytes.substr(0, kRows * kIn * 4));
        CHECK(at.piece.targets.bytes == bytes.substr(kRows * kIn * 4));
        REQUIRE(SendOutput(*at.link, 1, {index, 4}));
        REQUIRE(TakeWhole(at.stream, wire::StageMessage::kForward, 1, {index, 4}));
    }
    GiveBackward(at.stream, 1, {1, 4});
    // The bytes of a gradient and of an activation in turns
    at.stream.Give(BackwardHeader(1, {2, 4}, kOut));
    at.stream.Give(ForwardHeader(1, {3, 4}, kIn));
    const std::string gradient = Bytes(1, 2, kRows * kOut * 4), activation = Bytes(1, 3, kRows * kIn * 4 + kRows * 4);
    at.stream.Give(Data(gradient.substr(0, 8), true));
    at.stream.Give(Data(activation.substr(0, 8)));
    at.stream.Give(Data(gradient.substr(8), true));
    at.stream.Give(Data(activation.substr(8)));
    REQUIRE(at.stream.AllRead());
    REQUIRE(at.Next() == Turn::Forward);
    CHECK(at.piece.piece.index == 3);
    CHECK(at.piece.tensor.bytes + at.piece.targets.bytes == activation);
    REQUIRE(at.Next() == Turn::Backward);
    CHECK((at.piece.piece.index == 1 && at.piece.tensor.bytes == Bytes(1, 1, kRows * kOut * 4)));
    REQUIRE(at.Next() == Turn::Backward);
    CHECK((at.piece.piece.index == 2 && at.piece.tensor.bytes == gradient));
    CHECK(at.piece.divisor == 0.0);
}

TEST_CASE("The link takes in a step's pieces while the stage computes and its sending is held up", "[stage-link]") {
    Fixture at(Traffic(false, false));
    GiveForward(at.stream, 1, {1, 4});
    REQUIRE(at.Next() == Turn::Forward);
    REQUIRE(SendOutput(*at.link, 1, {1, 4}));  // nobody takes it
    for (size_t index = 2; index <= 4; ++index) GiveForward(at.stream, 1, {index, 4});
    REQUIRE(at.stream.AllRead());
    REQUIRE(TakeWhole(at.stream, wire::StageMessage::kForward, 1, {1, 4}));
    for (size_t index = 2; index <= 4; ++index) {
        REQUIRE(at.Next() == Turn::Forward);
        CHECK(at.piece.piece.index == index);
    }
}

TEST_CASE("Outputs and gradients travel as 16-bit values when the job says so", "[stage-link]") {
    StageTraffic traffic = Traffic(false, false);
    traffic.encoding = wire::STAGE_ENCODING_FLOAT16;
    Fixture at(traffic);
    const std::vector<float> activation{1.0f, -2.5f, 3e-6f, 0.0f, 0.1f, 7.0f}, output{1e-9f, -2e-9f, 3e-9f, 0.1e-9f, 5e-9f, 0.0f, 1.5e-9f, 1e-9f, 9e-9f, -7e-9f};
    const auto bytes_of = [](const std::vector<float>& values) {
        return std::string(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    };
    const std::string targets = Bytes(1, 1, kRows * 4);

    // In: 2 bytes a value with the tensor's exponent; the targets as they are
    const cyxwiz::HalfValues halves = cyxwiz::PackHalf(bytes_of(activation));
    wire::StageMessage message = ForwardHeader(1, {1, 1}, kIn);
    message.mutable_forward()->mutable_output()->set_encoding(wire::STAGE_ENCODING_FLOAT16);
    message.mutable_forward()->mutable_output()->set_exponent(halves.exponent);
    message.mutable_forward()->set_bytes(kRows * kIn * 2 + kRows * 4);
    at.stream.Give(message);
    at.stream.Give(Data(halves.bytes.substr(0, 5)));  // in the middle of a value
    at.stream.Give(Data(halves.bytes.substr(5) + targets));
    REQUIRE(at.Next() == Turn::Forward);
    CHECK((at.piece.tensor.type == cyxwiz::DataType::Float32 && at.piece.tensor.shape == std::vector<size_t>{kRows, kIn}));
    CHECK(at.piece.tensor.bytes == cyxwiz::UnpackHalf(halves.bytes, halves.exponent));
    CHECK(at.piece.tensor.bytes.size() == kRows * kIn * 4);
    CHECK(at.piece.targets.bytes == targets);

    // Out: the stage gives float32 and a header for it
    const auto check_sent = [&](const wire::StageTensor& tensor, uint64_t bytes, size_t others, const std::string& sent, const std::vector<float>& values) {
        const cyxwiz::HalfValues expected = cyxwiz::PackHalf(bytes_of(values));
        CHECK((tensor.type() == wire::DATA_TYPE_FLOAT32 && tensor.encoding() == wire::STAGE_ENCODING_FLOAT16));
        CHECK(tensor.exponent() == expected.exponent);
        CHECK(bytes == expected.bytes.size() + others);
        CHECK(sent.substr(0, expected.bytes.size()) == expected.bytes);
        CHECK(sent.size() == bytes);
    };
    REQUIRE(at.link->Send(ForwardHeader(1, {1, 1}, kOut), bytes_of(output), targets));
    auto header = at.stream.Take();
    REQUIRE((header && header->has_forward()));
    std::string sent;
    while (sent.size() < header->forward().bytes()) {
        const auto data = at.stream.Take();
        REQUIRE((data && data->has_data()));
        sent += data->data();
    }
    check_sent(header->forward().output(), header->forward().bytes(), targets.size(), sent, output);
    CHECK(sent.substr(sent.size() - targets.size()) == targets);
    CHECK((header->forward().targets().encoding() == wire::STAGE_ENCODING_PLAIN && header->forward().targets().exponent() == 0));

    // A gradient both ways
    const cyxwiz::HalfValues back = cyxwiz::PackHalf(bytes_of(output));
    message = BackwardHeader(1, {1, 1}, kOut);
    message.mutable_backward()->mutable_gradient()->set_encoding(wire::STAGE_ENCODING_FLOAT16);
    message.mutable_backward()->mutable_gradient()->set_exponent(back.exponent);
    message.mutable_backward()->set_bytes(kRows * kOut * 2);
    at.stream.Give(message);
    at.stream.Give(Data(back.bytes, true));
    REQUIRE(at.Next() == Turn::Backward);
    CHECK(at.piece.tensor.bytes == cyxwiz::UnpackHalf(back.bytes, back.exponent));
    REQUIRE(at.link->Send(BackwardHeader(1, {1, 1}, kIn), bytes_of(activation)));
    header = at.stream.Take();
    REQUIRE((header && header->has_backward()));
    sent.clear();
    while (sent.size() < header->backward().bytes()) {
        const auto data = at.stream.Take();
        REQUIRE((data && data->has_gradient_data()));
        sent += data->gradient_data();
    }
    check_sent(header->backward().gradient(), header->backward().bytes(), 0, sent, activation);
}

TEST_CASE("No more than two pieces wait to be sent, and a stage begins none before", "[stage-link]") {
    Fixture at(Traffic(true, false));
    REQUIRE(at.Next(true) == Turn::OwnForward);
    REQUIRE(SendOutput(*at.link, 1, {1, 4}));
    REQUIRE(at.Next(true) == Turn::OwnForward);  // computed while the first is being sent
    REQUIRE(SendOutput(*at.link, 1, {2, 4}));
    std::atomic<bool> handed_over{false};
    SECTION("a third one waits until one is out") {
        std::thread third([&] {
            const bool sent = SendOutput(*at.link, 1, {3, 4});
            handed_over = sent;
        });
        std::this_thread::sleep_for(200ms);
        CHECK_FALSE(handed_over.load());
        CHECK(TakeWhole(at.stream, wire::StageMessage::kForward, 1, {1, 4}));
        third.join();
        CHECK(handed_over.load());
    }
    SECTION("the first stage goes back meanwhile: that sends nothing") {
        GiveBackward(at.stream, 1, {1, 4});
        REQUIRE(at.Next(true) == Turn::Backward);
        CHECK(at.Waits(true));
    }
}

TEST_CASE("A stage in the middle begins a backward only when there is room for its gradient", "[stage-link]") {
    Fixture at(Traffic(false, false));
    for (size_t index = 1; index <= 2; ++index) {
        GiveForward(at.stream, 1, {index, 4});
        REQUIRE(at.Next() == Turn::Forward);
        REQUIRE(SendOutput(*at.link, 1, {index, 4}));
    }
    GiveBackward(at.stream, 1, {1, 4});
    REQUIRE(at.stream.AllRead());
    std::future<Turn> next = std::async(std::launch::async, [&] { return at.link->Next(false, at.piece, at.work); });
    CHECK(next.wait_for(200ms) == std::future_status::timeout);
    CHECK(TakeWhole(at.stream, wire::StageMessage::kForward, 1, {1, 4}));
    CHECK(next.get() == Turn::Backward);
}

TEST_CASE("After a send that failed the link reads on to the coordinator's reason", "[stage-link]") {
    Fixture at(Traffic(true, false));
    REQUIRE(SendOutput(*at.link, 1, {1, 4}));
    REQUIRE(at.stream.Take());  // its header, and then no more
    at.stream.StopTaking();
    at.Ends();
    CHECK_FALSE(SendOutput(*at.link, 1, {2, 4}));
    // What still comes before it has no meaning any more, whatever it is.
    at.stream.Give(Data("bytes"));
    wire::StageMessage end;
    end.mutable_end()->set_text("stage 2 dropped");
    end.mutable_end()->set_refusal(wire::GROUP_REFUSAL_STALE);
    at.stream.Give(end);
    const StageLinkOver& over = at.link->WaitOver();
    CHECK(over.how == StageLinkOver::How::Ended);
    CHECK(over.end.text() == "stage 2 dropped");
}

TEST_CASE("Whatever ends a link, both its threads end and nobody waits", "[stage-link]") {
    const auto started = std::chrono::steady_clock::now();
    auto limit = 3s;
    Fixture at(Traffic(true, false));
    SECTION("the worker lets go of a coordinator that says nothing") {
        at.link.reset();
        CHECK(at.stream.Cancels() == 1);
    }
    SECTION("... and takes nothing") {
        REQUIRE(SendOutput(*at.link, 1, {1, 4}));
        REQUIRE(SendOutput(*at.link, 1, {2, 4}));
        at.link.reset();
        CHECK(at.stream.Cancels() == 1);
    }
    SECTION("the call breaks while the stage waits for room") {
        REQUIRE(SendOutput(*at.link, 1, {1, 4}));
        REQUIRE(SendOutput(*at.link, 1, {2, 4}));
        std::future<bool> third = std::async(std::launch::async, [&] { return SendOutput(*at.link, 1, {3, 4}); });
        std::this_thread::sleep_for(50ms);
        at.stream.End({grpc::StatusCode::UNAVAILABLE, "the line broke"});
        CHECK_FALSE(third.get());
        CHECK(at.link->WaitOver().how == StageLinkOver::How::Broken);
        CHECK(at.link->Finish().error_message() == "the line broke");  // not our cancel
        CHECK(at.stream.Cancels() == 0);
    }
    SECTION("the coordinator ends the job while a piece waits to be sent") {
        REQUIRE(SendOutput(*at.link, 1, {1, 4}));
        wire::StageMessage end;
        end.mutable_end()->set_text("over");
        at.stream.Give(end);
        at.Ends();
        CHECK(at.link->WaitOver().end.text() == "over");
        at.link.reset();
    }
    SECTION("a message that cannot be read, on a call that goes on") {
        limit = 9s;
        REQUIRE(SendOutput(*at.link, 1, {1, 4}));
        at.stream.GiveUnreadable();
        at.Ends();
        CHECK(at.link->WaitOver().how == StageLinkOver::How::Broken);
        CHECK(at.link->Finish().error_code() == grpc::StatusCode::CANCELLED);
    }
    SECTION("the reading thread runs out of memory") {
        at.stream.ThrowInRead();
        at.Ends();
        CHECK_THROWS_AS(at.link->WaitOver(), std::bad_alloc);
        at.link.reset();
    }
    CHECK(std::chrono::steady_clock::now() - started < limit);
}

TEST_CASE("Before its steps a link is read in place", "[stage-link]") {
    FakeStream stream;
    StageLink link(stream, [&] { stream.Cancel(); });
    wire::StageMessage message;
    stream.Give(Data("state"));
    REQUIRE(link.Read(message));
    CHECK(message.data() == "state");
    stream.StopTaking();
    CHECK_FALSE(link.Write(message));
    stream.Give(Data("more"));
    wire::StageMessage end;
    end.mutable_end()->set_text("the job is over");
    stream.Give(end);
    CHECK(link.WaitOver().end.text() == "the job is over");
}

TEST_CASE("What does not belong on a stage's link is refused before its bytes are taken", "[stage-link]") {
    const size_t bytes_in = kRows * kIn * 4 + kRows * 4;
    SECTION("an activation") {
        Fixture at(Traffic(false, true));
        SECTION("of another piece") {
            at.stream.Give(ForwardHeader(1, {2, 4}, kIn));
            at.Refuses("the activation of step 1, piece 2 of 4; this stage expects step 1, piece 1");
        }
        SECTION("of another step") {
            at.stream.Give(ForwardHeader(2, {1, 4}, kIn));
            at.Refuses("this stage expects step 1, piece 1");
        }
        SECTION("of the same piece again") {
            GiveForward(at.stream, 1, {1, 4});
            at.stream.Give(ForwardHeader(1, {1, 4}, kIn));
            at.Refuses("expects step 1, piece 2 of 4");
        }
        SECTION("of another number of pieces") {
            GiveForward(at.stream, 1, {1, 4});
            REQUIRE(at.Next() == Turn::Forward);
            at.stream.Give(ForwardHeader(1, {2, 3}, kIn));
            at.Refuses("piece 2 of 3; this stage expects step 1, piece 2 of 4");
        }
        SECTION("of more pieces than a batch has, or none") {
            at.stream.Give(ForwardHeader(1, {1, GENERATE(size_t{0}, size_t{5}, size_t{4'000'000'000})}, kIn));
            at.Refuses("this job's batches have 1 to 4 pieces");
        }
        SECTION("before the one before is whole") {
            at.stream.Give(ForwardHeader(1, {1, 4}, kIn));
            at.stream.Give(ForwardHeader(1, {2, 4}, kIn));
            at.Refuses("before the last bytes of the one before");
        }
        SECTION("of the next step before this one is answered") {
            GiveForward(at.stream, 1, {1, 1});
            REQUIRE(at.Next() == Turn::Forward);
            at.stream.Give(ForwardHeader(2, {1, 1}, kIn));
            at.Refuses("before this stage gave the last gradient of the step before");
        }
        SECTION("after the last step") {
            wire::StageMessage last = ForwardHeader(1, {1, 1}, kIn);
            last.mutable_forward()->set_last(true);
            at.stream.Give(last);
            at.stream.Give(Data(Bytes(1, 1, bytes_in)));
            REQUIRE(at.Next() == Turn::Forward);
            CHECK(at.piece.last);
            REQUIRE(SendGradient(*at.link, 1, {1, 1}));
            at.stream.Give(ForwardHeader(2, {1, 1}, kIn));
            at.Refuses("after the job's last step");
        }
        SECTION("with too few rows, too many, or more than are left of the batch") {
            at.stream.Give(ForwardHeader(1, {1, 4}, kIn, GENERATE(size_t{1}, size_t{3})));
            at.Refuses("this stage takes float32 [2 rows, 3]");
        }
        SECTION("of another width") {
            at.stream.Give(ForwardHeader(1, {1, 1}, kIn + 1));
            at.Refuses("the activation is float32 [2, 4]; this stage takes float32 [1 to 2 rows, 3]");
        }
        SECTION("whose size is none") {
            wire::StageMessage message = ForwardHeader(1, {1, 1}, kIn);
            message.mutable_forward()->mutable_output()->set_shape(1, GENERATE(uint64_t{0}, std::numeric_limits<uint64_t>::max(), uint64_t{1} << 62));
            at.stream.Give(message);
            at.Refuses("a tensor that is empty, or larger than a piece carries");
        }
        SECTION("of a type that does not travel") {
            wire::StageMessage message = ForwardHeader(1, {1, 1}, kIn);
            message.mutable_forward()->mutable_output()->set_type(wire::DATA_TYPE_INT64);
            at.stream.Give(message);
            at.Refuses("neither float32 nor int32");
        }
        SECTION("with targets for other rows, or too many of them") {
            wire::StageMessage message = ForwardHeader(1, {1, 1}, kIn);
            const bool rows = GENERATE(true, false);
            if (rows) message.mutable_forward()->mutable_targets()->set_shape(0, 1);
            else message.mutable_forward()->mutable_targets()->add_shape(kOut + 1);
            at.stream.Give(message);
            at.Refuses(rows ? "not one row for each of the piece's 2" : "the targets have 6 values a row; the model gives 5");
        }
        SECTION("that announces other bytes than its tensors take") {
            wire::StageMessage message = ForwardHeader(1, {1, 1}, kIn);
            message.mutable_forward()->set_bytes(GENERATE(uint64_t{31}, uint64_t{33}, std::numeric_limits<uint64_t>::max()));
            at.stream.Give(message);
            at.Refuses("bytes, its tensors take 32");
        }
        SECTION("with more bytes than it announced, or none in a message") {
            at.stream.Give(ForwardHeader(1, {1, 1}, kIn));
            at.stream.Give(Data(std::string(GENERATE(size_t{0}, size_t{33}), 'x')));
            at.Refuses("bytes of data came, where 32 were due");
        }
    }
    SECTION("values sent in another way than the job's") {
        StageTraffic traffic = Traffic(false, true);
        wire::StageMessage message = ForwardHeader(1, {1, 1}, kIn);
        auto& output = *message.mutable_forward()->mutable_output();
        SECTION("16-bit ones in a job without them") {
            Fixture at(traffic);
            output.set_encoding(wire::STAGE_ENCODING_FLOAT16);
            at.stream.Give(message);
            at.Refuses("a tensor sent as 16-bit values, where it is due as its type says");
        }
        SECTION("in a job with 16-bit ones") {
            traffic.encoding = wire::STAGE_ENCODING_FLOAT16;
            Fixture at(traffic);
            SECTION("float32 ones") {
                at.stream.Give(message);
                at.Refuses("a tensor sent as its type says, where it is due as 16-bit values");
            }
            SECTION("ones nobody knows") {
                output.set_encoding(static_cast<wire::StageEncoding>(7));
                at.stream.Give(message);
                at.Refuses("a tensor sent in a way this node does not know");
            }
            SECTION("targets that are not as their type says") {
                output.set_encoding(wire::STAGE_ENCODING_FLOAT16);
                message.mutable_forward()->mutable_targets()->set_encoding(wire::STAGE_ENCODING_FLOAT16);
                at.stream.Give(message);
                at.Refuses("a tensor sent as 16-bit values, where it is due as its type says");
            }
            SECTION("with the bytes of float32") {
                output.set_encoding(wire::STAGE_ENCODING_FLOAT16);
                at.stream.Give(message);
                at.Refuses("it announces 32 bytes, its tensors take 20");
            }
            SECTION("with an exponent no float32 value has") {
                output.set_encoding(wire::STAGE_ENCODING_FLOAT16);
                output.set_exponent(GENERATE(-164, 114, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()));
                at.stream.Give(message);
                at.Refuses("it is -163 to 113");
            }
        }
    }
    SECTION("bytes, rows or a gradient that the last stage has no use for") {
        Fixture at(Traffic(false, true));
        SECTION("data that no header announced") {
            at.stream.Give(Data("bytes"));
            at.Refuses("data out of turn: no header announced it");
        }
        SECTION("a gradient") {
            at.stream.Give(BackwardHeader(1, {1, 1}, kOut));
            at.Refuses("this stage waits for none");
        }
        SECTION("rows") {
            wire::StageMessage message;
            message.mutable_work()->set_first_step(1);
            at.stream.Give(message);
            at.Refuses("rows to a later stage");
        }
        SECTION("the state once more") {
            wire::StageMessage message;
            message.mutable_restore();
            at.stream.Give(message);
            at.Refuses("out of turn");
        }
        SECTION("a message that says nothing") {
            at.stream.Give({});
            at.Refuses("out of turn (0)");
        }
    }
    SECTION("a gradient") {
        Fixture at(Traffic(true, false));
        const size_t pieces = 2;
        REQUIRE(SendOutput(*at.link, 1, {1, pieces}));
        REQUIRE(TakeWhole(at.stream, wire::StageMessage::kForward, 1, {1, pieces}));
        SECTION("of an output that was not sent") {
            GiveBackward(at.stream, 1, {1, pieces});
            REQUIRE(at.Next() == Turn::Backward);
            at.stream.Give(BackwardHeader(1, {2, pieces}, kOut));
            at.Refuses("the gradient of step 1, piece 2 of 2; this stage waits for none");
        }
        SECTION("of another piece, another step or another number of pieces") {
            const auto [step, index, count] = GENERATE(std::tuple{1, 2, 2}, std::tuple{2, 1, 2}, std::tuple{1, 1, 3});
            at.stream.Give(BackwardHeader(static_cast<uint64_t>(step), {static_cast<size_t>(index), static_cast<size_t>(count)}, kOut));
            at.Refuses("this stage waits for that of step 1, piece 1 of 2");
        }
        SECTION("of another shape") {
            at.stream.Give(BackwardHeader(1, {1, pieces}, kOut, 1));
            at.Refuses("the gradient is float32 [1, 5]; the stage's output was float32 [2, 5]");
        }
        SECTION("before the one before is whole") {
            REQUIRE(SendOutput(*at.link, 1, {2, pieces}));
            REQUIRE(TakeWhole(at.stream, wire::StageMessage::kForward, 1, {2, pieces}));
            at.stream.Give(BackwardHeader(1, {1, pieces}, kOut));
            at.stream.Give(BackwardHeader(1, {2, pieces}, kOut));
            at.Refuses("the gradient of step 1, piece 2 of 2 before the last bytes of the one before");
        }
        SECTION("that announces other bytes than it takes") {
            wire::StageMessage message = BackwardHeader(1, {1, pieces}, kOut);
            message.mutable_backward()->set_bytes(GENERATE(uint64_t{0}, uint64_t{39}, std::numeric_limits<uint64_t>::max()));
            at.stream.Give(message);
            at.Refuses("bytes, its gradient takes 40");
        }
        SECTION("whose bytes come as data") {
            at.stream.Give(BackwardHeader(1, {1, pieces}, kOut));
            at.stream.Give(Data(Bytes(1, 1, kRows * kOut * 4)));
            at.Refuses("data out of turn: no header announced it");
        }
        SECTION("with more bytes than announced") {
            at.stream.Give(BackwardHeader(1, {1, pieces}, kOut));
            at.stream.Give(Data(std::string(41, 'x'), true));
            at.Refuses("41 bytes of gradient data came, where 40 were due");
        }
        SECTION("with a divisor that divides nothing") {
            GiveBackward(at.stream, 1, {1, pieces});
            REQUIRE(at.Next() == Turn::Backward);
            REQUIRE(SendOutput(*at.link, 1, {2, pieces}));
            REQUIRE(TakeWhole(at.stream, wire::StageMessage::kForward, 1, {2, pieces}));
            wire::StageMessage message = BackwardHeader(1, {2, pieces}, kOut);
            message.mutable_backward()->set_divisor(GENERATE(0.0, -1.0, 1e300, std::numeric_limits<double>::quiet_NaN(),
                                                             std::numeric_limits<double>::infinity()));
            at.stream.Give(message);
            at.Refuses("the divisor of the step's gradients is");
        }
        SECTION("with a loss that is not a number") {
            GiveBackward(at.stream, 1, {1, pieces});
            REQUIRE(at.Next() == Turn::Backward);
            REQUIRE(SendOutput(*at.link, 1, {2, pieces}));
            REQUIRE(TakeWhole(at.stream, wire::StageMessage::kForward, 1, {2, pieces}));
            wire::StageMessage message = BackwardHeader(1, {2, pieces}, kOut);
            message.mutable_backward()->set_loss(std::numeric_limits<double>::quiet_NaN());
            at.stream.Give(message);
            at.Refuses("the step's loss is not a finite number");
        }
        SECTION("rows while the ones before wait") {
            wire::StageMessage message;
            message.mutable_work()->set_first_step(1);
            at.stream.Give(message);
            at.stream.Give(message);
            at.Refuses("rows before this stage took the ones before");
        }
    }
    SECTION("a divisor other than 1 for a batch in one piece") {
        Fixture at(Traffic(true, false));
        REQUIRE(SendOutput(*at.link, 1, {1, 1}));
        REQUIRE(TakeWhole(at.stream, wire::StageMessage::kForward, 1, {1, 1}));
        wire::StageMessage message = BackwardHeader(1, {1, 1}, kOut);
        message.mutable_backward()->set_divisor(2.0);
        at.stream.Give(message);
        at.Refuses("it is 1 for a batch in one piece");
    }
    SECTION("an answer to the whole model's loss with another step, or a gradient") {
        Fixture at(Traffic(true, true));
        wire::StageMessage loss;
        loss.mutable_backward()->set_step(1);
        REQUIRE(at.link->Send(loss));
        REQUIRE(at.stream.Take());
        const bool step = GENERATE(true, false);
        wire::StageMessage answer = loss;
        if (step) answer.mutable_backward()->set_step(2);
        else answer.mutable_backward()->set_bytes(4);
        at.stream.Give(answer);
        at.Refuses("the coordinator answered step 1's loss with step");
    }
}

TEST_CASE("Steps in pieces go through a link whatever the timing", "[stage-link][stress]") {
    // A stage in the middle; the coordinator gives and takes on threads of its
    // own, and all of them pause at random.
    constexpr uint64_t kSteps = 40;
    constexpr size_t kPieces = 4;
    const unsigned seed = GENERATE(1u, 2u, 3u, 4u, 5u);
    Fixture at(Traffic(false, false));
    const auto pause = [](std::minstd_rand& random) {
        if (random() % 3 == 0) std::this_thread::sleep_for(std::chrono::microseconds(random() % 300));
    };
    std::mutex mutex;
    std::condition_variable changed;
    size_t outputs = 0, gradients = 0;  // that came out of the stage
    std::atomic<bool> in_order{true};
    const auto wait_for = [&](size_t& count, size_t wanted) {
        std::unique_lock<std::mutex> lock(mutex);
        return changed.wait_for(lock, kLong, [&] { return count >= wanted; });
    };
    std::thread forwards([&] {
        std::minstd_rand random(seed);
        for (uint64_t step = 1; step <= kSteps; ++step) {
            if (!wait_for(gradients, (step - 1) * kPieces)) in_order = false;
            for (size_t index = 1; index <= kPieces; ++index) {
                pause(random);
                GiveForward(at.stream, step, {index, kPieces});
            }
        }
    });
    std::thread backwards([&] {
        std::minstd_rand random(seed + 100);
        for (size_t piece = 0; piece < kSteps * kPieces; ++piece) {
            if (!wait_for(outputs, piece + 1)) in_order = false;
            pause(random);
            GiveBackward(at.stream, piece / kPieces + 1, {piece % kPieces + 1, kPieces});
        }
    });
    std::thread takes([&] {
        std::minstd_rand random(seed + 200);
        size_t of_outputs = 0, of_gradients = 0;
        while (of_outputs + of_gradients < 2 * kSteps * kPieces) {
            const auto header = at.stream.Take();
            if (!header) {
                in_order = false;
                return;
            }
            const bool gradient = header->has_backward();
            size_t& of = gradient ? of_gradients : of_outputs;
            const uint64_t step = of / kPieces + 1;
            const size_t index = of % kPieces + 1;
            if ((gradient ? header->backward().step() : header->forward().step()) != step ||
                (gradient ? header->backward().piece() : header->forward().piece()) != index) {
                in_order = false;
            }
            const size_t size = static_cast<size_t>(gradient ? header->backward().bytes() : header->forward().bytes());
            std::string bytes;
            while (bytes.size() < size) {
                pause(random);
                const auto data = at.stream.Take();
                if (!data || (gradient ? !data->has_gradient_data() : !data->has_data())) {
                    in_order = false;
                    return;
                }
                bytes += gradient ? data->gradient_data() : data->data();
            }
            if (bytes != (gradient ? Bytes(step, index, size) : Bytes(step, index, size - kRows * 4) + Bytes(step, index, kRows * 4))) in_order = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                ++of;
                outputs = of_outputs;
                gradients = of_gradients;
            }
            changed.notify_all();
        }
    });
    // The stage
    std::minstd_rand random(seed + 300);
    size_t forwards_done = 0, backwards_done = 0;
    while (in_order && backwards_done < kSteps * kPieces) {
        const Turn turn = at.Next();
        if (turn != Turn::Forward && turn != Turn::Backward) break;
        size_t& done = turn == Turn::Forward ? forwards_done : backwards_done;
        const uint64_t step = done / kPieces + 1;
        const StagePiece piece{done % kPieces + 1, kPieces};
        const size_t size = turn == Turn::Forward ? kRows * kIn * 4 + kRows * 4 : kRows * kOut * 4;
        if (at.piece.step != step || at.piece.piece.index != piece.index ||
            at.piece.tensor.bytes + at.piece.targets.bytes != Bytes(step, piece.index, size)) {
            in_order = false;
        }
        ++done;
        pause(random);
        if (!(turn == Turn::Forward ? SendOutput(*at.link, step, piece) : SendGradient(*at.link, step, piece))) in_order = false;
    }
    forwards.join();
    backwards.join();
    takes.join();
    CHECK(in_order.load());
    CHECK(forwards_done == kSteps * kPieces);
    CHECK(backwards_done == kSteps * kPieces);
    at.link.reset();
}
