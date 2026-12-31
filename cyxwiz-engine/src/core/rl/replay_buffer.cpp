#include "replay_buffer.h"

#include "../device_data_budget.h"
#include "algorithms/arrayfire_host_materialization.h"
#include "algorithms/device_random.h"

#include <arrayfire.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz::rl {

// Columns: observation | action | reward | next observation | done
struct ReplayBuffer::Table {
    af::array rows;  // [capacity, width] f32
    // Collect consecutive host transitions between gradient steps. Keep at most
    // 64 KiB pending and always upload before sampling or checkpoint access.
    std::vector<float> pending;
    size_t first = 0;

    void Flush() {
        if (pending.empty()) return;
        const size_t width = static_cast<size_t>(rows.dims(1));
        const size_t count = pending.size() / width;
        const af::array block(static_cast<dim_t>(width), static_cast<dim_t>(count), pending.data());
        rows(af::seq(static_cast<double>(first), static_cast<double>(first + count - 1)), af::span) = block.T();
        rows.eval();
        pending.clear();
    }
};

namespace {

size_t RowWidth(size_t obs, size_t act) { return 2 * obs + act + 2; }

// Rows read or written at once: what they need besides the table stays small
constexpr int64_t kRowsAtOnce = 65536;

std::string Megabytes(uint64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.0f MB", static_cast<double>(bytes) / 1e6);
    return text;
}

}  // namespace

ReplayBuffer::ReplayBuffer(int64_t capacity, size_t observation_size, size_t action_size,
                           const std::string& learner)
    : table_(std::make_unique<Table>()), capacity_(capacity), observation_size_(observation_size),
      action_size_(action_size) {
    if (capacity < 1) throw std::invalid_argument("The replay buffer needs room for at least one step.");
    if (observation_size < 1 || action_size < 1) throw std::invalid_argument("The replay buffer needs observations and actions.");
    // Sampling uses uint32 indices, and the checkpoint header stores a
    // uint32 row width. Reject a narrowing conversion before allocating.
    constexpr auto max_index = std::numeric_limits<uint32_t>::max();
    if (capacity > max_index || action_size > max_index - 2 || observation_size > (max_index - action_size - 2) / 2 ||
        Bytes() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
        throw std::overflow_error("The replay buffer exceeds the supported row, column or byte range.");
    const auto refuse = [&](const std::string& why) {
        return std::runtime_error("The replay buffer of " + std::to_string(capacity) + " steps (" + Megabytes(Bytes()) +
                                  ") does not fit on the training device (" + why + "). Lower Buffer size on the " +
                                  learner + " node.");
    };
    // More than the whole GPU holds: refused before ArrayFire is asked. On
    // OpenCL such an allocation fails inside ArrayFire's JIT evaluation, which
    // leaves the thread's JIT state stale (ArrayFire 3.10.0): every later
    // evaluation on the thread then fails or crashes
    // (scripts/arrayfire_probes/opencl_failed_eval_state)
    const uint64_t device_bytes = ActiveDeviceMemoryBytes();
    const uint64_t row_bytes = RowWidth(observation_size, action_size) * sizeof(float);
    if (device_bytes > 0 && static_cast<uint64_t>(capacity) > device_bytes / row_bytes)
        throw refuse("the device has " + Megabytes(device_bytes));
    try {
        table_->rows = af::constant(0.0f, static_cast<dim_t>(capacity),
                                    static_cast<dim_t>(RowWidth(observation_size, action_size)), f32);
        table_->rows.eval();
        af::sync();
    } catch (const std::exception& e) {  // af::exception, or the host's bad_alloc on the CPU device
        throw refuse(e.what());
    }
}

ReplayBuffer::~ReplayBuffer() = default;

uint64_t ReplayBuffer::Bytes() const { return BytesFor(capacity_, observation_size_, action_size_); }

uint64_t ReplayBuffer::BytesFor(int64_t capacity, size_t observation_size, size_t action_size) {
    if (capacity <= 0) return 0;
    // Also used by the GUI before it has a device or a validated graph.
    constexpr auto limit = std::numeric_limits<uint64_t>::max();
    const auto width_limit = limit / sizeof(float) / static_cast<uint64_t>(capacity);
    if (width_limit < 2 || action_size > width_limit - 2 || observation_size > (width_limit - 2 - action_size) / 2)
        return limit;
    return static_cast<uint64_t>(capacity) * RowWidth(observation_size, action_size) * sizeof(float);
}

void ReplayBuffer::Add(const float* observations, const float* actions, const float* rewards,
                       const float* next_observations, const uint8_t* terminated, size_t rows) {
    if (rows == 0) return;
    const size_t obs = observation_size_, act = action_size_, width = RowWidth(obs, act);
    if (rows > static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - added_) ||
        rows > std::numeric_limits<size_t>::max() / sizeof(float) / std::max(obs, act))
        throw std::overflow_error("The replay draw exceeds the transition or input size limit.");
    // Only the last `capacity` of a batch larger than the buffer survive
    const size_t skip = rows > static_cast<size_t>(capacity_) ? rows - static_cast<size_t>(capacity_) : 0;
    const size_t count = rows - skip;
    // Count even the discarded prefix so the physical row for transition t
    // remains t % capacity across checkpoints and oversized vector steps.
    const size_t capacity = static_cast<size_t>(capacity_);
    const size_t limit = std::max<size_t>(1, (64 * 1024 / sizeof(float)) / width);
    if (skip) {
        table_->pending.clear();  // the incoming rows replace the entire ring
        added_ += static_cast<int64_t>(skip);
    }
    for (size_t r = skip; r < rows; ++r) {
        auto& pending = table_->pending;
        const size_t row = static_cast<size_t>(added_ % capacity_);
        if (pending.empty()) table_->first = row;
        const auto insert = [&](const float* src, size_t n) {
            pending.insert(pending.end(), src + r * n, src + (r + 1) * n);
        };
        insert(observations, obs);
        insert(actions, act);
        pending.push_back(rewards[r]);
        insert(next_observations, obs);
        pending.push_back(terminated[r] ? 1.0f : 0.0f);
        ++added_;
        if (row + 1 == capacity || pending.size() >= limit * width) table_->Flush();
    }
    size_ = std::min<int64_t>(capacity_, size_ + static_cast<int64_t>(count));
}

size_t ReplayBuffer::Width() const { return RowWidth(observation_size_, action_size_); }

std::vector<float> ReplayBuffer::Read(int64_t from, int64_t count) const {
    if (from < added_ - size_ || from > added_ || count < 0 || count > added_ - from)
        throw std::out_of_range("The replay buffer no longer holds those steps.");
    const size_t width = Width();
    table_->Flush();
    std::vector<float> out(static_cast<size_t>(count) * width);
    for (int64_t done = 0; done < count;) {
        const int64_t row = (from + done) % capacity_;
        const int64_t part = std::min({count - done, capacity_ - row, kRowsAtOnce});
        // [width, part] column-major: a transition after the other
        const af::array rows =
            table_->rows(af::seq(static_cast<double>(row), static_cast<double>(row + part) - 1.0), af::span).T();
        MaterializeArrayFireToHost(rows, out.data() + static_cast<size_t>(done) * width,
                                   ArrayFireHostSyncCategory::CheckpointOutput, "ReplayBuffer::Read",
                                   "arrayfire_column_major");
        done += part;
    }
    return out;
}

void ReplayBuffer::Write(int64_t from, const float* rows, int64_t count) {
    if (from < 0 || count < 0 || count > capacity_ - size_ || count > std::numeric_limits<int64_t>::max() - from ||
        (size_ > 0 && from != added_) || (count > 0 && !rows))
        throw std::invalid_argument("The saved steps do not fit the replay buffer.");
    table_->Flush();
    const size_t width = Width();
    for (int64_t done = 0; done < count;) {
        const int64_t row = (from + done) % capacity_;
        const int64_t part = std::min({count - done, capacity_ - row, kRowsAtOnce});
        const af::array block(static_cast<dim_t>(width), static_cast<dim_t>(part),
                              rows + static_cast<size_t>(done) * width);
        table_->rows(af::seq(static_cast<double>(row), static_cast<double>(row + part) - 1.0), af::span) = block.T();
        table_->rows.eval();
        done += part;
    }
    size_ += count;
    added_ = from + count;
}

ReplayBuffer::Batch ReplayBuffer::Sample(size_t batch, uint64_t seed) const {
    if (size_ < 1) throw std::logic_error("The replay buffer is empty.");
    if (batch < 1) throw std::invalid_argument("A replay batch needs at least one row.");
    if (batch > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / sizeof(float) / Width())
        throw std::overflow_error("The replay sample exceeds the supported tensor size.");
    table_->Flush();
    // Uniform rows in [0, size): 32-bit Philox draws (the same on every
    // device) modulo the size; the bias is below size / 2^32
    af::randomEngine engine = cyxwiz::DeviceRandomEngine(seed);
    const af::array draws = af::randu(af::dim4(static_cast<dim_t>(batch)), u32, engine);
    const af::array index = draws % static_cast<unsigned>(size_);
    af::array rows = af::lookup(table_->rows, index, 0);
    rows.eval();
    const size_t obs = observation_size_, act = action_size_;
    const auto columns = [&](size_t from, size_t count) {
        af::array part = rows(af::span, af::seq(static_cast<double>(from), static_cast<double>(from + count) - 1.0));
        part.eval();
        return Tensor::FromSemanticArray(part, {batch, count});
    };
    Batch out;
    out.observations = columns(0, obs);
    out.actions = columns(obs, act);
    out.rewards = columns(obs + act, 1);
    out.next_observations = columns(obs + act + 1, obs);
    out.dones = columns(2 * obs + act + 1, 1);
    return out;
}

}  // namespace cyxwiz::rl
