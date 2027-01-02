// gRPC first: it brings in the Windows socket headers, which need macros that
// headers included further down remove.
#include <grpcpp/grpcpp.h>

#include "stage_link.h"

#include "core/half_values.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <system_error>
#include <utility>

namespace cyxwiz::servernode {

namespace pb = cyxwiz::protocol;
using How = StageLinkOver::How;

namespace {

// The most one tensor of a piece takes.
constexpr uint64_t kMaxTensorBytes = 256ull << 20;
// How long a call that broke has to end by itself.
constexpr std::chrono::seconds kToEnd{5};

// The Engine's tensor types on the wire: float32 and int32 only.
bool DataTypeOf(int wire, DataType& type) {
    switch (wire) {
        case pb::DATA_TYPE_FLOAT32: type = DataType::Float32; return true;
        case pb::DATA_TYPE_INT32: type = DataType::Int32; return true;
        default: return false;
    }
}

const char* EncodingText(pb::StageEncoding encoding) {
    switch (encoding) {
        case pb::STAGE_ENCODING_PLAIN: return "as its type says";
        case pb::STAGE_ENCODING_FLOAT16: return "as 16-bit values";
        default: return "in a way this node does not know";
    }
}

// A tensor header from the network: its type, its shape when every dimension is
// above 0 and the whole is not too large, and its bytes; else why not.
std::string TensorFrom(const pb::StageTensor& wire, pb::StageEncoding encoding, StageTensorBytes& tensor, size_t& bytes) {
    if (!DataTypeOf(wire.type(), tensor.type)) return "a tensor that is neither float32 nor int32";
    if (wire.shape_size() == 0 || wire.shape_size() > 8) return "a tensor with no shape, or more than 8 dimensions";
    uint64_t count = 1;
    tensor.shape.clear();
    for (const uint64_t dimension : wire.shape()) {
        if (dimension == 0 || count > kMaxTensorBytes / 4 / dimension) return "a tensor that is empty, or larger than a piece carries";
        count *= dimension;
        tensor.shape.push_back(static_cast<size_t>(dimension));
    }
    if (wire.encoding() != encoding) return std::string("a tensor sent ") + EncodingText(wire.encoding()) + ", where it is due " + EncodingText(encoding);
    bytes = static_cast<size_t>(count * (encoding == pb::STAGE_ENCODING_FLOAT16 ? 2 : 4));
    return {};
}

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text;
    for (const size_t dimension : shape) text += (text.empty() ? "" : ", ") + std::to_string(dimension);
    return text;
}

const char* TypeText(DataType type) { return type == DataType::Float32 ? "float32" : "int32"; }

}  // namespace

void PutTensor(const StageTensorBytes& tensor, pb::StageTensor& wire) {
    wire.set_type(tensor.type == DataType::Int32 ? pb::DATA_TYPE_INT32 : pb::DATA_TYPE_FLOAT32);
    for (const size_t dimension : tensor.shape) wire.add_shape(dimension);
}

std::string PieceWords(uint64_t step, const StagePiece& piece) {
    return "step " + std::to_string(step) + ", piece " + std::to_string(piece.index) + " of " + std::to_string(piece.count);
}

std::string OutOfTurn(const pb::StageMessage& message) {
    return "the coordinator sent a stage message out of turn (" + std::to_string(static_cast<int>(message.kind_case())) + ")";
}

StageLink::StageLink(StageStream& stream, std::function<void()> cancel) : stream_(stream), cancel_(std::move(cancel)) {}

StageLink::~StageLink() { Finish(); }

bool StageLink::Read(pb::StageMessage& message) {
    if (!stream_.Read(&message)) {
        Conclude({How::Broken, {}, {}});
        return false;
    }
    if (!message.has_end()) return true;
    Conclude({How::Ended, message.end(), {}});
    return false;
}

bool StageLink::Write(const pb::StageMessage& message) { return stream_.Write(message); }

void StageLink::Start(StageTraffic traffic) {
    traffic_ = std::move(traffic);
    due_step_ = traffic_.next_step;
    reader_ = std::thread([this] { ReadAll(); });
    writer_ = std::thread([this] { WriteAll(); });
}

StageLink::Turn StageLink::Next(bool own_forward, StagePieceIn& piece, pb::StageWork& work) {
    Turn turn = Turn::Over;
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [&] {
        if (IsOver()) turn = Turn::Over;
        else if (own_forward && HasRoom()) turn = Turn::OwnForward;
        else if (!forwards_.empty() && HasRoom()) turn = Turn::Forward;
        else if (work_) turn = Turn::Work;
        else if (!backwards_.empty() && (traffic_.first || HasRoom())) turn = Turn::Backward;  // the first stage sends nothing for it
        else return false;
        return true;
    });
    if (turn == Turn::Work) {
        work = std::move(*work_);
        work_.reset();
    } else if (turn == Turn::Forward || turn == Turn::Backward) {
        std::deque<StagePieceIn>& from = turn == Turn::Forward ? forwards_ : backwards_;
        piece = std::move(from.front());
        from.pop_front();
    }
    return turn;
}

bool StageLink::Send(pb::StageMessage message, std::string bytes, std::string more_bytes) {
    {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this] { return IsOver() || HasRoom(); });
        if (IsOver()) return false;
        // Before it goes out: its answer cannot come first.
        if (message.has_forward()) {
            const pb::StageForward& forward = message.forward();
            awaited_.push_back({forward.step(), {forward.piece(), forward.pieces()}, {forward.output().shape().begin(), forward.output().shape().end()}});
        } else if (message.has_backward()) {
            if (traffic_.first) awaited_.push_back({message.backward().step(), {}, {}});
            else --unanswered_;
        }
        outgoing_.push_back({std::move(message), std::move(bytes), std::move(more_bytes)});
    }
    changed_.notify_all();
    return true;
}

bool StageLink::Open() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !IsOver();
}

const StageLinkOver& StageLink::WaitOver() {
    if (!reader_.joinable() && !over_) {  // before Start nobody else reads
        pb::StageMessage message;
        while (Read(message)) {
        }
    }
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this] { return over_ || error_; });
    if (error_) std::rethrow_exception(error_);
    return *over_;
}

grpc::Status StageLink::Finish() {
    if (finished_) return status_;
    bool broken = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closing_ = true;
        broken = over_ && over_->how == How::Broken;
    }
    changed_.notify_all();
    // A call that broke ends by itself, and its status is the reason; a cancel
    // would take its place. But a message that cannot be read looks the same
    // from here and ends nothing: after a while the call is cancelled.
    std::thread patience;
    if (broken) {
        try {
            patience = std::thread([this] {
                std::unique_lock<std::mutex> lock(mutex_);
                if (!changed_.wait_for(lock, kToEnd, [this] { return finished_; })) cancel_();
            });
        } catch (const std::system_error&) {
            broken = false;
        }
    }
    if (!broken) cancel_();
    if (writer_.joinable()) writer_.join();
    if (reader_.joinable()) reader_.join();
    status_ = stream_.Finish();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        finished_ = true;
    }
    changed_.notify_all();
    if (patience.joinable()) patience.join();
    return status_;
}

void StageLink::Conclude(StageLinkOver over) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        over_ = std::move(over);
    }
    changed_.notify_all();
}

void StageLink::KeepError() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        error_ = std::current_exception();
    }
    changed_.notify_all();
}

void StageLink::ReadAll() {
    try {
        pb::StageMessage message;
        while (Read(message)) {
            if (!Open()) continue;  // the sending failed: only the end is of use, for it says why
            if (std::string problem = TakeIn(message); !problem.empty()) {
                Conclude({How::Refused, {}, std::move(problem)});
                return;
            }
        }
    } catch (...) {
        KeepError();
    }
}

void StageLink::WriteAll() {
    try {
        for (;;) {
            Outgoing out;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock, [this] { return closing_ || !outgoing_.empty(); });
                if (closing_) return;
                out = std::move(outgoing_.front());
                outgoing_.pop_front();
                sending_ = true;
            }
            const bool sent = WriteOut(out);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                sending_ = false;
                send_failed_ = !sent;
            }
            changed_.notify_all();
            if (!sent) return;
        }
    } catch (...) {
        KeepError();
    }
}

void StageLink::Encode(Outgoing& out) const {
    if (traffic_.encoding != pb::STAGE_ENCODING_FLOAT16 || out.bytes.empty()) return;
    pb::StageTensor* tensor = nullptr;
    if (out.message.has_forward()) tensor = out.message.mutable_forward()->mutable_output();
    else if (out.message.has_backward()) tensor = out.message.mutable_backward()->mutable_gradient();
    else return;
    HalfValues values = PackHalf(out.bytes);
    tensor->set_encoding(pb::STAGE_ENCODING_FLOAT16);
    tensor->set_exponent(values.exponent);
    out.bytes = std::move(values.bytes);
    const uint64_t bytes = out.bytes.size() + out.more_bytes.size();
    if (out.message.has_forward()) out.message.mutable_forward()->set_bytes(bytes);
    else out.message.mutable_backward()->set_bytes(bytes);
}

bool StageLink::WriteOut(Outgoing& out) {
    Encode(out);
    if (!stream_.Write(out.message)) return false;
    const bool gradient = out.message.has_backward();
    pb::StageMessage data;
    for (std::string* bytes : {&out.bytes, &out.more_bytes}) {
        for (size_t offset = 0; offset < bytes->size(); offset += traffic_.data_bytes) {
            const size_t size = std::min(traffic_.data_bytes, bytes->size() - offset);
            if (gradient) data.set_gradient_data(bytes->data() + offset, size);
            else data.set_data(bytes->data() + offset, size);
            if (!stream_.Write(data)) return false;
        }
    }
    return true;
}

std::string StageLink::TakeIn(pb::StageMessage& message) {
    switch (message.kind_case()) {
        case pb::StageMessage::kForward: return BeginForward(message.forward());
        case pb::StageMessage::kBackward: return BeginBackward(message.backward());
        case pb::StageMessage::kData: return AddBytes(forward_, message.data(), forwards_);
        case pb::StageMessage::kGradientData: return AddBytes(backward_, message.gradient_data(), backwards_);
        case pb::StageMessage::kWork: {
            if (!traffic_.first) return "the coordinator sent rows to a later stage";
            std::lock_guard<std::mutex> lock(mutex_);
            if (work_) return "the coordinator sent rows before this stage took the ones before";
            work_ = std::move(*message.mutable_work());
            break;
        }
        default: return OutOfTurn(message);
    }
    changed_.notify_all();
    return {};
}

std::string StageLink::BeginForward(const pb::StageForward& forward) {
    if (traffic_.first) return "the coordinator sent an activation to the first stage";
    Coming coming;
    StagePieceIn& in = coming.in;
    in.step = forward.step();
    in.piece = {forward.piece(), forward.pieces()};
    in.checkpoint = forward.checkpoint();
    in.last = forward.last();
    const std::string words = PieceWords(in.step, in.piece);
    const std::string sent = "the coordinator sent the activation of " + words;
    if (forward_.under_way) return sent + " before the last bytes of the one before";
    if (last_step_came_) return sent + " after the job's last step";
    const bool begins = due_.index == 1;
    if (in.step != due_step_ || in.piece.index != due_.index || (!begins && in.piece.count != due_.count)) {
        return sent + "; this stage expects " +
               (begins ? "step " + std::to_string(due_step_) + ", piece 1" : PieceWords(due_step_, due_));
    }
    const size_t most = (traffic_.batch_size + traffic_.rows_per_piece - 1) / traffic_.rows_per_piece;
    if (in.piece.count == 0 || in.piece.count > most) return sent + "; this job's batches have 1 to " + std::to_string(most) + " pieces";

    std::string problem = ValuesFrom(forward.output(), coming);
    if (problem.empty()) problem = ActivationProblem(in.tensor, in.piece);
    if (problem.empty()) problem = TensorFrom(forward.targets(), pb::STAGE_ENCODING_PLAIN, in.targets, coming.target_bytes);
    if (problem.empty()) problem = TargetsProblem(in.targets, in.tensor.shape[0]);
    if (problem.empty() && forward.bytes() != coming.tensor_bytes + coming.target_bytes) {
        problem = "it announces " + std::to_string(forward.bytes()) + " bytes, its tensors take " +
                  std::to_string(coming.tensor_bytes + coming.target_bytes);
    }
    if (!problem.empty()) return words + ": " + problem;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (begins && unanswered_ > 0) return sent + " before this stage gave the last gradient of the step before";
        ++unanswered_;
    }
    if (in.piece.IsLast()) {
        ++due_step_;
        due_ = {};
        last_step_came_ = in.last;
    } else {
        due_ = {in.piece.index + 1, in.piece.count};
    }
    in.tensor.bytes.reserve(coming.tensor_bytes);
    in.targets.bytes.reserve(coming.target_bytes);
    coming.under_way = true;
    forward_ = std::move(coming);
    return {};
}

std::string StageLink::BeginBackward(const pb::StageBackward& backward) {
    Coming coming;
    StagePieceIn& in = coming.in;
    in.step = backward.step();
    in.piece = {backward.piece(), backward.pieces()};
    in.checkpoint = backward.checkpoint();
    in.last = backward.last();
    in.loss = backward.loss();
    in.divisor = backward.divisor();
    const std::string words = PieceWords(in.step, in.piece);
    const std::string sent = "the coordinator sent the gradient of " + words;
    if (backward_.under_way) return sent + " before the last bytes of the one before";
    Awaited awaited;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (awaited_.empty()) return sent + "; this stage waits for none";
        awaited = std::move(awaited_.front());
        awaited_.pop_front();
    }
    if (traffic_.last) {
        // The whole model in one stage: the answer to its loss, with the step's flags alone.
        if (in.step != awaited.step || backward.bytes() != 0) {
            return "the coordinator answered step " + std::to_string(awaited.step) + "'s loss with step " + std::to_string(in.step) + " and " +
                   std::to_string(backward.bytes()) + " bytes";
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            backwards_.push_back(std::move(in));
        }
        changed_.notify_all();
        return {};
    }
    if (in.step != awaited.step || in.piece.index != awaited.piece.index || in.piece.count != awaited.piece.count) {
        return sent + "; this stage waits for that of " + PieceWords(awaited.step, awaited.piece);
    }
    std::string problem = ValuesFrom(backward.gradient(), coming);
    if (problem.empty() && (in.tensor.type != DataType::Float32 || in.tensor.shape != awaited.shape)) {
        problem = std::string("the gradient is ") + TypeText(in.tensor.type) + " [" + ShapeText(in.tensor.shape) +
                  "]; the stage's output was float32 [" + ShapeText(awaited.shape) + "]";
    }
    if (problem.empty() && backward.bytes() != coming.tensor_bytes) {
        problem = "it announces " + std::to_string(backward.bytes()) + " bytes, its gradient takes " + std::to_string(coming.tensor_bytes);
    }
    if (problem.empty() && in.piece.IsLast()) {
        // Written so that what is not a number is refused too.
        const bool divides = in.divisor > 0.0 && in.divisor <= static_cast<double>(std::numeric_limits<float>::max());
        if (!divides || (in.piece.count == 1 && in.divisor != 1.0)) {
            problem = "the divisor of the step's gradients is " + std::to_string(in.divisor) +
                      (in.piece.count == 1 ? "; it is 1 for a batch in one piece" : ", not a number above 0");
        } else if (!std::isfinite(in.loss)) {
            problem = "the step's loss is not a finite number";
        }
    }
    if (!problem.empty()) return words + ": " + problem;
    in.tensor.bytes.reserve(coming.tensor_bytes);
    coming.under_way = true;
    backward_ = std::move(coming);
    return {};
}

// The header of an activation or a gradient.
std::string StageLink::ValuesFrom(const pb::StageTensor& wire, Coming& coming) const {
    coming.exponent = wire.exponent();
    const std::string problem = TensorFrom(wire, traffic_.encoding, coming.in.tensor, coming.tensor_bytes);
    if (!problem.empty() || traffic_.encoding != pb::STAGE_ENCODING_FLOAT16) return problem;
    if (coming.exponent >= kLeastHalfExponent && coming.exponent <= kMostHalfExponent) return {};
    return "16-bit values with the exponent " + std::to_string(coming.exponent) + "; it is " + std::to_string(kLeastHalfExponent) + " to " +
           std::to_string(kMostHalfExponent);
}

std::string StageLink::AddBytes(Coming& coming, const std::string& data, std::deque<StagePieceIn>& whole) {
    const char* kind = &coming == &forward_ ? "data" : "gradient data";
    if (!coming.under_way) return std::string("the coordinator sent ") + kind + " out of turn: no header announced it";
    StagePieceIn& in = coming.in;
    if (data.empty() || data.size() > coming.Left()) {
        return PieceWords(in.step, in.piece) + ": " + std::to_string(data.size()) + " bytes of " + kind + " came, where " +
               std::to_string(coming.Left()) + " were due";
    }
    const size_t of_tensor = std::min(data.size(), coming.tensor_bytes - in.tensor.bytes.size());
    in.tensor.bytes.append(data, 0, of_tensor);
    in.targets.bytes.append(data, of_tensor, std::string::npos);
    if (coming.Left() > 0) return {};
    if (traffic_.encoding == pb::STAGE_ENCODING_FLOAT16) in.tensor.bytes = UnpackHalf(in.tensor.bytes, coming.exponent);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        whole.push_back(std::move(in));
    }
    coming = {};
    changed_.notify_all();
    return {};
}

std::string StageLink::ActivationProblem(const StageTensorBytes& tensor, const StagePiece& piece) const {
    const std::vector<size_t>& sample = traffic_.input_shape;
    const std::vector<size_t>& shape = tensor.shape;
    // Every piece but the last has all its rows, and together they have no more than the batch.
    const size_t most = std::min(traffic_.rows_per_piece, traffic_.batch_size - (piece.index - 1) * traffic_.rows_per_piece);
    const size_t least = piece.IsLast() ? 1 : traffic_.rows_per_piece;
    if (tensor.type == DataType::Float32 && shape.size() == sample.size() + 1 && shape[0] >= least && shape[0] <= most &&
        std::equal(sample.begin(), sample.end(), shape.begin() + 1)) {
        return {};
    }
    return std::string("the activation is ") + TypeText(tensor.type) + " [" + ShapeText(shape) + "]; this stage takes float32 [" +
           (least == most ? "" : std::to_string(least) + " to ") + std::to_string(most) + " rows, " + ShapeText(sample) + "]";
}

std::string StageLink::TargetsProblem(const StageTensorBytes& targets, size_t rows) const {
    if (targets.shape[0] != rows) {
        return "the targets [" + ShapeText(targets.shape) + "] are not one row for each of the piece's " + std::to_string(rows);
    }
    if (!traffic_.last) return {};  // the last stage knows what the model gives
    size_t values = 1, allowed = 1;
    for (size_t i = 1; i < targets.shape.size(); ++i) values *= targets.shape[i];
    for (const size_t dimension : traffic_.output_shape) allowed *= dimension;
    if (values <= allowed) return {};
    return "the targets have " + std::to_string(values) + " values a row; the model gives " + std::to_string(allowed);
}

}  // namespace cyxwiz::servernode
