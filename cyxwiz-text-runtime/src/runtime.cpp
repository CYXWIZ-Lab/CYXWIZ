#include "runtime.h"

#include "device.h"
#include "log.h"
#include "words.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace cyxwiz::text_runtime {

namespace {

// Positions up to here are whole numbers in 32-bit floats, and the library
// underneath holds them in 32 bits.
constexpr uint64_t kMostPositions = 1u << 24;
constexpr uint32_t kMostThreads = GGML_MAX_N_THREADS;
// Tokens computed as one job when the caller leaves it open. With distance
// slopes a part holds the scores of every head, token and key at once.
constexpr uint64_t kPart = 512;
constexpr uint64_t kPartWithSlopes = 128;
// The keys one token sees are counted in steps of this many, so that the graph
// of one token serves for as many of them.
constexpr uint64_t kKeyStep = 32;

// False for infinities and for what is not a number.
bool AllFinite(const void* numbers, uint64_t count) {
    constexpr uint32_t kExponent = 0x7f800000u;
    const auto* bytes = static_cast<const char*>(numbers);
    uint64_t at = 0;
    // In stretches, so that the loop inside has no way out and can be done many numbers at a time
    while (at < count) {
        const uint64_t end = (std::min)(count, at + 4096);
        uint32_t wrong = 0;
        for (; at < end; ++at) {
            uint32_t bits = 0;
            std::memcpy(&bits, bytes + at * sizeof(bits), sizeof(bits));
            wrong |= static_cast<uint32_t>((bits & kExponent) == kExponent);
        }
        if (wrong != 0) return false;
    }
    return true;
}

uint64_t FirstNotFinite(const void* numbers, uint64_t count) {
    uint64_t at = 0;
    while (at < count && AllFinite(static_cast<const char*>(numbers) + at * sizeof(float), 1)) ++at;
    return at;
}

}  // namespace

Settings ReadSettings(const Plan& plan, uint32_t device, uint32_t threads, uint64_t positions, uint64_t longest_part) {
    if (device != 0) throw Refused("There is no device " + std::to_string(device) + ": the processor is the only one, number 0.");
    if (threads > kMostThreads)
        throw Refused(std::to_string(threads) + " threads were asked for; at most " + std::to_string(kMostThreads) + " can compute.");
    if (positions == 0) throw Refused("The positions to hold are 0; at least one is needed.");
    if (plan.longest_text != 0 && positions > plan.longest_text)
        throw Refused(std::to_string(positions) + " positions were asked for, and the model's position tables reach " +
                      std::to_string(plan.longest_text) + ".");
    if (positions > kMostPositions)
        throw Refused(std::to_string(positions) + " positions were asked for; this module holds at most " + std::to_string(kMostPositions) + ".");
    Settings settings;
    settings.threads = threads != 0 ? threads : (std::min)(PhysicalCores(), kMostThreads);
    settings.positions = positions;
    const bool slopes = std::any_of(plan.ops.begin(), plan.ops.end(), [](const Op& op) { return !op.attention.distance_slopes.empty(); });
    settings.longest_part = (std::min)(positions, longest_part != 0 ? longest_part : slopes ? kPartWithSlopes : kPart);
    return settings;
}

Blueprint::Blueprint(Plan read, const Settings& chosen) : plan(std::move(read)), settings(chosen), program(MakeProgram(plan)) {
    CheckCounts(plan, program, settings);
    MemoryCount count;
    const Store store(plan, program, settings, count);
    Graph graph(plan, program, store);
    // Described once in more room than it can need, to learn what it needs
    const size_t most_nodes = program.most_tensors + store.Tensors();
    Block description;
    description.Take(ContextBytes(program.most_tensors, most_nodes), "the description of the model's operations", count);
    const Context context = DescribeIn(description);
    graph.Build(context.get(), most_nodes, static_cast<int64_t>(settings.longest_part), static_cast<int64_t>(settings.positions));
    layout = graph.LayOut(context.get(), most_nodes, static_cast<int>(settings.threads));

    sizes.weights = store.WeightsBytes();
    sizes.cache = store.CacheBytes();
    // Each of these is far below what 64 bits hold: see CheckCounts()
    sizes.working = store.DescriptionBytes() + layout.context_bytes + layout.arena_bytes + layout.work_bytes + InputNumbers::BytesFor(program);
    sizes.all = Together(sizes.weights + sizes.cache, sizes.working, "its weights, the text it holds and the space to work in");
}

namespace {

std::string Parts(const Blueprint& blueprint) {
    const Sizes& sizes = blueprint.sizes;
    return BytesText(sizes.weights) + " for the weights, " + BytesText(sizes.cache) + " to hold " + std::to_string(blueprint.settings.positions) +
           " positions and " + BytesText(sizes.working) + " to work in";
}

// Asked before anything of the model's size is taken: some systems promise
// more than they have, and end the program when it is used.
std::unique_ptr<Blueprint> Fitting(std::unique_ptr<Blueprint> blueprint) {
    const uint64_t all = blueprint->sizes.all;
    const Memory computer = ComputerMemory();
    if (computer.bytes != 0 && all > computer.bytes)
        throw Failed("The model needs " + BytesText(all) + " of memory (" + Parts(*blueprint) + "), and this computer has " +
                     BytesText(computer.bytes) + ". Hold fewer positions, or use a smaller model.");
    return blueprint;
}

}  // namespace

Runtime::Runtime(std::unique_ptr<Blueprint> blueprint)
    : blueprint_(Fitting(std::move(blueprint))),
      store_(blueprint_->plan, blueprint_->program, blueprint_->settings, memory_),
      graph_(blueprint_->plan, blueprint_->program, store_),
      numbers_(blueprint_->plan, blueprint_->program),
      given_(blueprint_->plan.weights.size(), false) {
    const Settings& settings = blueprint_->settings;
    store_.TakeMemory(memory_);
    description_.Take(blueprint_->layout.context_bytes, "the description of the model's operations", memory_);
    arena_.Take(blueprint_->layout.arena_bytes, "the numbers of one part", memory_);
    work_.Take(blueprint_->layout.work_bytes, "the threads", memory_);
    context_ = DescribeIn(description_);

#if defined(CYXWIZ_TEXT_RUNTIME_OPENMP)
    StayLoaded();
#endif
    ggml_cpu_init();
    ggml_threadpool_params params = ggml_threadpool_params_default(static_cast<int>(settings.threads));
    // It gives a pool or ends the program: a thread that cannot be started is not told back (see log.cpp)
    pool_.reset(ggml_threadpool_new(&params));

    const std::string note = "text runtime: " + std::to_string(blueprint_->program.steps.size()) + " operations, " + Parts(*blueprint_) + ", " +
                             std::to_string(settings.threads) + " threads, parts of at most " + std::to_string(settings.longest_part) + " tokens";
    Log(LogLevel::Note, note.c_str());
}

void Runtime::Give(std::string_view name, const uint64_t* shape, uint32_t dimensions, uint32_t type, const void* numbers, uint64_t bytes) {
    const std::string which = "The weight " + Quoted(name);
    if (ready_) throw Refused(which + " comes after the runtime was made ready; it takes no weight any more.");
    const int found = blueprint_->plan.FindWeight(name);
    if (found == kNoWeight) throw Refused(which + " is not in the plan.");
    if (given_[static_cast<size_t>(found)]) throw Refused(which + " was given before.");
    const std::vector<uint64_t>& wanted = blueprint_->plan.weights[static_cast<size_t>(found)].shape;
    if (shape == nullptr) throw Refused(which + " has no shape; the plan says " + ShapeText(wanted) + ".");
    if (dimensions != wanted.size() || !std::equal(wanted.begin(), wanted.end(), shape)) {
        // At most a few numbers of a shape that may be anything
        const std::vector<uint64_t> got(shape, shape + (std::min)(dimensions, 4u));
        throw Refused(which + " has the shape " + ShapeText(got) + (dimensions > 4 ? " and more" : "") + "; the plan says " + ShapeText(wanted) + ".");
    }
    if (type != CYXWIZ_TEXT_RUNTIME_FLOAT32)
        throw Refused(which + " has the type " + std::to_string(type) + "; this module takes 32-bit floats (type 0).");
    ggml_tensor* const tensor = store_.Weight(found);
    const uint64_t count = static_cast<uint64_t>(ggml_nelements(tensor));
    if (bytes != count * sizeof(float))
        throw Refused(which + " comes with " + std::to_string(bytes) + " bytes; its shape " + ShapeText(wanted) + " has " +
                      std::to_string(count * sizeof(float)) + ".");
    if (numbers == nullptr) throw Refused(which + " comes without its numbers.");
    if (!AllFinite(numbers, count))
        throw Refused(which + " has a number that is not finite, number " + std::to_string(FirstNotFinite(numbers, count)) + ".");
    std::memcpy(tensor->data, numbers, static_cast<size_t>(bytes));
    given_[static_cast<size_t>(found)] = true;
}

void Runtime::Ready() {
    if (ready_) return;
    const auto missing = std::find(given_.begin(), given_.end(), false);
    if (missing != given_.end()) {
        const auto more = std::count(given_.begin(), given_.end(), false) - 1;
        throw Refused("The weight " + Quoted(blueprint_->plan.weights[static_cast<size_t>(missing - given_.begin())].name) + " was not given" +
                      (more > 0 ? ", and " + std::to_string(more) + " more" : std::string()) + ".");
    }
    ready_ = true;
    taken_when_ready_ = memory_.taken;
}

void Runtime::CheckNext(const int64_t* tokens, uint64_t count, uint64_t at, const float* scores, uint64_t scores_count) const {
    const Plan& plan = blueprint_->plan;
    const uint64_t positions = blueprint_->settings.positions;
    if (!ready_) throw Refused("The runtime is not ready: its weights are not all given and agreed.");
    if (count == 0 || tokens == nullptr) throw Refused("No token was given.");
    if (at > held_) throw Refused("The tokens start at position " + std::to_string(at) + ", and " + std::to_string(held_) + " positions are held.");
    if (count > positions - at)
        throw Refused(std::to_string(count) + " tokens from position " + std::to_string(at) + " on do not fit the " + std::to_string(positions) +
                      " positions this runtime holds.");
    if (scores == nullptr) throw Refused("There is no place for the scores.");
    if (scores_count != plan.score_width)
        throw Refused("There is place for " + std::to_string(scores_count) + " scores; the model gives " + std::to_string(plan.score_width) + ".");
    for (uint64_t i = 0; i < count; ++i)
        if (tokens[i] < 0 || static_cast<uint64_t>(tokens[i]) >= plan.vocabulary)
            throw Refused("Token " + std::to_string(tokens[i]) + " at position " + std::to_string(at + i) + " is outside the vocabulary of " +
                          std::to_string(plan.vocabulary) + ".");
}

bool Runtime::Next(const int64_t* tokens, uint64_t count, uint64_t at, float* scores, uint64_t scores_count, cyxwiz_text_runtime_cancel cancel,
                   void* cancel_user) {
    CheckNext(tokens, count, at, scores, scores_count);
    Drop(at);
    try {
        for (uint64_t done = 0; done < count;) {
            if (done > 0 && cancel != nullptr && cancel(cancel_user) != 0) {
                Drop(0);
                return false;
            }
            const uint64_t part = (std::min)(count - done, blueprint_->settings.longest_part);
            ComputePart(tokens + done, part, at + done);
            done += part;
            held_ = at + done;
        }
        const ggml_tensor* const result = graph_.Scores();
        const uint64_t width = blueprint_->plan.score_width;
        if (!AllFinite(result->data, width))
            throw Failed("The model's scores after position " + std::to_string(held_ - 1) + " are not finite numbers (score " +
                         std::to_string(FirstNotFinite(result->data, width)) + " is the first). Its weights may be damaged or far too large.");
        std::memcpy(scores, result->data, static_cast<size_t>(width) * sizeof(float));
        return true;
    } catch (...) {
        Drop(0);
        throw;
    }
}

void Runtime::ComputePart(const int64_t* tokens, uint64_t count, uint64_t at) {
    const Layout& layout = blueprint_->layout;
    const uint64_t end = at + count;
    // One token looks at a few rows more than are written: they are zeros and
    // not seen, and the graph need not be made again for the next tokens
    const uint64_t keys = count > 1 ? end : (std::min)(blueprint_->settings.positions, (end + (kKeyStep - 1)) / kKeyStep * kKeyStep);
    if (count != built_tokens_ || keys != built_keys_) {
        built_tokens_ = 0;
        graph_.Build(context_.get(), layout.graph_size, static_cast<int64_t>(count), static_cast<int64_t>(keys));
        if (!graph_.Bind(context_.get(), layout, arena_.Data()))
            throw Failed("The memory worked out for the largest part does not fit a part of " + std::to_string(count) +
                         " tokens. This is a mistake in the text runtime; please report it.");
        computing_ = ggml_graph_plan(graph_.Nodes(), static_cast<int>(blueprint_->settings.threads), pool_.get());
        // It grows with the tokens and the keys of a part, and the largest part has the most of both
        if (computing_.work_size > work_.Bytes())
            throw Failed("The threads need " + BytesText(computing_.work_size) + " to work in for a part of " + std::to_string(count) +
                         " tokens, more than was worked out for the largest part. This is a mistake in the text runtime; please report it.");
        built_tokens_ = count;
        built_keys_ = keys;
    }
    computing_.work_data = reinterpret_cast<uint8_t*>(work_.Data());
    graph_.WriteAt(at);
    numbers_.Fill(graph_.Inputs(), tokens, at);
    written_ = end;
    ++jobs_;
    const ggml_status status = ggml_graph_compute(graph_.Nodes(), &computing_);
    if (status != GGML_STATUS_SUCCESS)
        throw Failed("The library that computes gave up on the tokens at positions " + std::to_string(at) + " to " + std::to_string(end - 1) + ": " +
                     ggml_status_to_string(status) + ".");
}

void Runtime::Drop(uint64_t at) {
    // Rows that are not held are zeros: what is computed never depends on a
    // text that was dropped, not even by a number that was not finite
    store_.ZeroRows(at, written_);
    written_ = (std::min)(written_, at);
    held_ = (std::min)(held_, at);
}

cyxwiz_text_runtime_facts Runtime::Facts() const {
    cyxwiz_text_runtime_facts facts = {};
    facts.weights_bytes = store_.HeldWeightsBytes();
    facts.cache_bytes = store_.HeldCacheBytes();
    facts.working_bytes = store_.DescriptionBytes() + description_.Bytes() + arena_.Bytes() + work_.Bytes() + numbers_.Bytes();
    facts.jobs = jobs_;
    facts.allocations = ready_ ? memory_.taken - taken_when_ready_ : 0;
    facts.positions = blueprint_->settings.positions;
    facts.held = held_;
    facts.vocabulary = blueprint_->plan.vocabulary;
    facts.score_width = blueprint_->plan.score_width;
    facts.longest_part = blueprint_->settings.longest_part;
    facts.threads = blueprint_->settings.threads;
    facts.device = 0;
    return facts;
}

}  // namespace cyxwiz::text_runtime
