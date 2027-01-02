// The processor: numbers lie in the computer's memory, and the library's
// processor code computes them with a pool of threads.

#include "hardware.h"

#include "words.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cstring>

namespace cyxwiz::text_runtime {

const char* const kPartName = "cpu";
const bool kGraphicsCards = false;

uint32_t CountDevices() { return 1; }

DeviceFacts DescribeDevice(uint32_t device) {
    if (device != 0) throw Refused("There is no such device: the processor is the only one, number 0.");
    DeviceFacts facts;
    facts.name = DeviceName();
    facts.memory = ComputerMemory();
    return facts;
}

GraphRules OpenDevice(uint32_t device) {
    if (device != 0) throw Refused("There is no device " + std::to_string(device) + ": the processor is the only one, number 0.");
    return {};
}

uint32_t ThreadsFor(uint32_t asked) { return asked != 0 ? asked : (std::min)(PhysicalCores(), uint32_t{GGML_MAX_N_THREADS}); }

std::string WhyNot(uint32_t, const ggml_tensor*) { return {}; }

void FinishLayout(const Settings& settings, ggml_cgraph* graph, Layout& layout) {
    layout.side_bytes = Aligned(ggml_graph_plan(graph, static_cast<int>(settings.threads), nullptr).work_size);
}

uint64_t TransferBytes(const Settings&, const Layout&, uint64_t, uint64_t) { return 0; }

void CheckMemory(const Settings&, uint64_t bytes, const std::string& parts) {
    const Memory computer = ComputerMemory();
    if (computer.bytes != 0 && bytes > computer.bytes)
        throw Failed("The model needs " + BytesText(bytes) + " of memory (" + parts + "), and this computer has " + BytesText(computer.bytes) +
                     ". Hold fewer positions, or use a smaller model.");
}

namespace {

struct PoolDeleter {
    void operator()(ggml_threadpool* pool) const { ggml_threadpool_free(pool); }
};

}  // namespace

struct Hardware::Parts {
    MemoryCount& count;
    uint32_t threads = 0;
    std::vector<std::unique_ptr<Block>> held;
    Block arena;  // the inputs, and behind them all others of a graph
    Block side;   // what the threads use on the side
    Ground ground;
    std::unique_ptr<ggml_threadpool, PoolDeleter> pool;
    ggml_cplan computing = {};
    const float* scores = nullptr;
};

Hardware::Hardware(const Settings& settings, MemoryCount& count) : parts_(new Parts{count, settings.threads, {}, {}, {}, {}, {}, {}, nullptr}) {
#if defined(CYXWIZ_TEXT_RUNTIME_OPENMP) && defined(_WIN32)
    // OpenMP's threads wait for more work after the last job and cannot be ended, and a program that unloads the file
    // under them crashes. Elsewhere OpenMP's own library is made to stay
    StayLoaded();
#endif
    ggml_cpu_init();
    ggml_threadpool_params params = ggml_threadpool_params_default(static_cast<int>(settings.threads));
    // It gives a pool or ends the program: a thread that cannot be started is not told back (see log.cpp)
    parts_->pool.reset(ggml_threadpool_new(&params));
}

Hardware::~Hardware() = default;

uint64_t Hardware::Hold(const std::vector<ggml_tensor*>& tables, const char* what, Fresh fresh) {
    size_t bytes = 0;
    for (const ggml_tensor* table : tables) bytes += Aligned(ggml_nbytes(table));
    auto block = std::make_unique<Block>();
    block->Take(bytes, what, parts_->count, fresh);
    size_t offset = 0;
    for (ggml_tensor* table : tables) {
        table->data = block->Data() + offset;
        offset += Aligned(ggml_nbytes(table));
    }
    parts_->held.push_back(std::move(block));
    return bytes;
}

void Hardware::HoldParts(const Layout& layout, uint64_t) {
    parts_->arena.Take(layout.input_bytes + layout.arena_bytes, "the numbers of one part", parts_->count);
    parts_->side.Take(layout.side_bytes, "the threads", parts_->count);
    parts_->ground.inputs = parts_->arena.Data();
    parts_->ground.others = parts_->arena.Data() + layout.input_bytes;
}

const Ground& Hardware::PartsGround() const { return parts_->ground; }

// They are written where the graph reads them
InputWindow Hardware::Inputs() const { return {parts_->ground.inputs, parts_->ground.inputs}; }

void Hardware::Write(ggml_tensor* table, const void* numbers) { std::memcpy(table->data, numbers, ggml_nbytes(table)); }

void Hardware::Zero(ggml_tensor* table, size_t offset, size_t bytes) { std::memset(static_cast<char*>(table->data) + offset, 0, bytes); }

bool Hardware::ZeroAll() { return false; }

void Hardware::Prepare(ggml_cgraph* graph) {
    parts_->computing = ggml_graph_plan(graph, static_cast<int>(parts_->threads), parts_->pool.get());
    // It grows with the tokens and the keys of a part, and the largest part has the most of both
    if (parts_->computing.work_size > parts_->side.Bytes())
        throw Failed("The threads need " + BytesText(parts_->computing.work_size) +
                     " to work in, more than was worked out for the largest part. This is a mistake in the text runtime; please report it.");
    parts_->computing.work_data = reinterpret_cast<uint8_t*>(parts_->side.Data());
}

ggml_status Hardware::Compute(ggml_cgraph* graph, size_t, const ggml_tensor* scores) {
    if (scores != nullptr) parts_->scores = static_cast<const float*>(scores->data);
    return ggml_graph_compute(graph, &parts_->computing);
}

const float* Hardware::Scores() const { return parts_->scores; }

uint64_t Hardware::WorkingBytes() const { return parts_->arena.Bytes() + parts_->side.Bytes(); }

uint64_t Hardware::ComputerBytes() const { return 0; }

std::string Hardware::Words() const { return std::to_string(parts_->threads) + " threads"; }

}  // namespace cyxwiz::text_runtime
