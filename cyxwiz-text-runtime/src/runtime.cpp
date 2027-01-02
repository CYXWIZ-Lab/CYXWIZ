#include "runtime.h"

#include "log.h"
#include "words.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

namespace cyxwiz::text_runtime {

namespace {

// Positions up to here are whole numbers in 32-bit floats, and the library
// underneath holds them in 32 bits.
constexpr uint64_t kMostPositions = 1u << 24;
constexpr uint32_t kMostThreads = GGML_MAX_N_THREADS;
// Tokens computed as one job when the caller leaves it open. Where the steps of an attention are computed one by one,
// a part holds the scores of every head, token and key at once.
constexpr uint64_t kPart = 512;
constexpr uint64_t kPartStepByStep = 128;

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
    Settings settings;
    settings.device = device;
    settings.rules = OpenDevice(device);
    if (threads > kMostThreads)
        throw Refused(std::to_string(threads) + " threads were asked for; at most " + std::to_string(kMostThreads) + " can compute.");
    if (positions == 0) throw Refused("The positions to hold are 0; at least one is needed.");
    if (plan.longest_text != 0 && positions > plan.longest_text)
        throw Refused(std::to_string(positions) + " positions were asked for, and the model's position tables reach " +
                      std::to_string(plan.longest_text) + ".");
    if (positions > kMostPositions)
        throw Refused(std::to_string(positions) + " positions were asked for; this module holds at most " + std::to_string(kMostPositions) + ".");
    settings.threads = ThreadsFor(threads);
    settings.positions = positions;
    const bool step_by_step = std::any_of(plan.ops.begin(), plan.ops.end(), [&](const Op& op) {
        return op.kind == Op::Kind::Attention && !InOnePiece(op.attention, settings.rules);
    });
    settings.longest_part = (std::min)(positions, longest_part != 0 ? longest_part : step_by_step ? kPartStepByStep : kPart);
    return settings;
}

namespace {

// The library's own question for each node. What it says yes to, it computes; nothing is left to the processor.
void AskForEveryNode(const Settings& settings, const Graph& graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph.Nodes()); ++i) {
        const std::string why_not = WhyNot(settings.device, ggml_graph_node(graph.Nodes(), i));
        if (!why_not.empty()) throw Refused(OpName(graph.OpOf(i)) + " " + why_not);
    }
}

void AskForEveryTable(const Settings& settings, const Plan& plan, const Store& store) {
    for (size_t i = 0; i < store.Weights().size(); ++i) {
        const std::string why_not = WhyNot(settings.device, store.Weights()[i]);
        if (!why_not.empty()) throw Refused("the weight " + Quoted(plan.weights[i].name) + " " + why_not);
    }
    for (const Op& op : plan.ops) {
        const ggml_tensor* const keys = op.kind == Op::Kind::Attention ? store.Caches()[static_cast<size_t>(op.attention.cache)].keys : nullptr;
        const std::string why_not = keys != nullptr ? WhyNot(settings.device, keys) : std::string();
        if (!why_not.empty()) throw Refused(OpName(static_cast<size_t>(&op - plan.ops.data())) + " " + why_not);
    }
}

}  // namespace

Blueprint::Blueprint(Plan read, const Settings& chosen) : plan(std::move(read)), settings(chosen), program(MakeProgram(plan)) {
    CheckCounts(plan, program, settings);
    MemoryCount count;
    const Store store(plan, program, settings, count);
    AskForEveryTable(settings, plan, store);
    Graph graph(plan, program, store, settings.rules);
    // Described once in more room than it can need, to learn what it needs
    const size_t most_nodes = program.most_tensors + store.Tensors();
    Block description;
    description.Take(ContextBytes(program.most_tensors, most_nodes), "the description of the model's operations", count);
    const Context context = DescribeIn(description);
    const auto keys = static_cast<int64_t>(settings.CacheRows());
    graph.Build(context.get(), most_nodes, static_cast<int64_t>(settings.longest_part), keys);
    layout = graph.LayOut(context.get(), most_nodes);
    AskForEveryNode(settings, graph);
    FinishLayout(settings, graph.Nodes(), layout);

    sizes.weights = store.WeightsBytes();
    sizes.cache = store.CacheBytes();
    // Each of these is far below what 64 bits hold: see CheckCounts()
    sizes.working = layout.input_bytes + layout.arena_bytes + layout.side_bytes;
    const uint64_t lists = store.DescriptionBytes() + layout.context_bytes + InputNumbers::BytesFor(program);
    if (kGraphicsCards) {
        uint64_t largest_weight = 0;
        for (const ggml_tensor* weight : store.Weights()) largest_weight = (std::max)(largest_weight, static_cast<uint64_t>(ggml_nbytes(weight)));
        sizes.computer = lists + TransferBytes(settings, layout, plan.score_width, largest_weight);
        // One token is computed by other programs of the card's than many are
        graph.Build(context.get(), most_nodes, 1, keys);
        AskForEveryNode(settings, graph);
    } else {
        sizes.working += lists;
    }
    sizes.all = Together(sizes.weights + sizes.cache, sizes.working, "its weights, the text it holds and the space to work in");
}

namespace {

std::string Parts(const Blueprint& blueprint) {
    const Sizes& sizes = blueprint.sizes;
    return BytesText(sizes.weights) + " for the weights, " + BytesText(sizes.cache) + " to hold " + std::to_string(blueprint.settings.positions) +
           " positions and " + BytesText(sizes.working) + " to work in";
}

// Asked before anything of the model's size is taken.
std::unique_ptr<Blueprint> Fitting(std::unique_ptr<Blueprint> blueprint) {
    CheckMemory(blueprint->settings, blueprint->sizes.all, Parts(*blueprint));
    return blueprint;
}

}  // namespace

Runtime::Runtime(std::unique_ptr<Blueprint> blueprint)
    : blueprint_(Fitting(std::move(blueprint))),
      store_(blueprint_->plan, blueprint_->program, blueprint_->settings, memory_),
      graph_(blueprint_->plan, blueprint_->program, store_, blueprint_->settings.rules),
      numbers_(blueprint_->plan, blueprint_->program),
      hardware_(blueprint_->settings, memory_),
      given_(blueprint_->plan.weights.size(), false) {
    const Settings& settings = blueprint_->settings;
    // Every weight is copied over it before the runtime is ready
    weights_bytes_ = hardware_.Hold(store_.Weights(), "the weights", Fresh::Anything);
    cache_bytes_ = hardware_.Hold(store_.CacheTables(), "the keys and values of the text", Fresh::Zeros);
    hardware_.HoldParts(blueprint_->layout, blueprint_->plan.score_width);
    description_.Take(blueprint_->layout.context_bytes, "the description of the model's operations", memory_);
    context_ = DescribeIn(description_);

    const std::string note = "text runtime: " + std::to_string(blueprint_->program.steps.size()) + " operations, " + Parts(*blueprint_) + ", " +
                             hardware_.Words() + ", parts of at most " + std::to_string(settings.longest_part) + " tokens";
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
    ggml_tensor* const tensor = store_.Weights()[static_cast<size_t>(found)];
    const uint64_t count = static_cast<uint64_t>(ggml_nelements(tensor));
    if (bytes != count * sizeof(float))
        throw Refused(which + " comes with " + std::to_string(bytes) + " bytes; its shape " + ShapeText(wanted) + " has " +
                      std::to_string(count * sizeof(float)) + ".");
    if (numbers == nullptr) throw Refused(which + " comes without its numbers.");
    if (!AllFinite(numbers, count))
        throw Refused(which + " has a number that is not finite, number " + std::to_string(FirstNotFinite(numbers, count)) + ".");
    hardware_.Write(tensor, numbers);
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
    if (kGraphicsCards) WarmUp();
    ready_ = true;
    taken_when_ready_ = memory_.taken;
}

void Runtime::WarmUp() {
    const auto start = std::chrono::steady_clock::now();
    const Settings& settings = blueprint_->settings;
    const std::vector<int64_t> tokens(static_cast<size_t>(settings.longest_part), 0);
    const size_t steps = StepsOfEachKind(blueprint_->plan, blueprint_->program);
    try {
        for (const FirstPart& part : blueprint_->layout.first_parts)
            ComputePart(tokens.data(), part.tokens, (std::min)(part.keys, settings.positions) - part.tokens, true,
                        part.whole ? Graph::kAllSteps : steps);
        Drop(0);
        jobs_ = 0;
    } catch (...) {
        DropAll();
        jobs_ = 0;
        throw;
    }
    const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
    char note[128];
    std::snprintf(note, sizeof(note), "text runtime: the first jobs on %s took %.2f s", hardware_.Words().c_str(), took.count());
    Log(LogLevel::Note, note);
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
    try {
        Drop(at);
        for (uint64_t done = 0; done < count;) {
            if (done > 0 && cancel != nullptr && cancel(cancel_user) != 0) {
                Drop(0);
                return false;
            }
            const uint64_t part = (std::min)(count - done, blueprint_->settings.longest_part);
            ComputePart(tokens + done, part, at + done, done + part == count);
            done += part;
            held_ = at + done;
        }
        const float* const result = hardware_.Scores();
        const uint64_t width = blueprint_->plan.score_width;
        if (!AllFinite(result, width))
            throw Failed("The model's scores after position " + std::to_string(held_ - 1) + " are not finite numbers (score " +
                         std::to_string(FirstNotFinite(result, width)) + " is the first). Its weights may be damaged or far too large.");
        std::memcpy(scores, result, static_cast<size_t>(width) * sizeof(float));
        return true;
    } catch (...) {
        DropAll();
        throw;
    }
}

void Runtime::ComputePart(const int64_t* tokens, uint64_t count, uint64_t at, bool scores_wanted, size_t steps) {
    const Layout& layout = blueprint_->layout;
    const Settings& settings = blueprint_->settings;
    const uint64_t end = at + count;
    // One token looks at a few rows more than are written: they are zeros and
    // not seen, and the graph need not be made again for the next tokens
    const uint64_t keys =
        count > 1 && !settings.rules.whole_key_steps ? end : (std::min)(settings.CacheRows(), settings.WholeKeySteps(end));
    if (count != built_tokens_ || keys != built_keys_ || steps != Graph::kAllSteps) {
        built_tokens_ = 0;
        graph_.Build(context_.get(), layout.graph_size, static_cast<int64_t>(count), static_cast<int64_t>(keys), steps);
        if (!graph_.Bind(context_.get(), layout, hardware_.PartsGround()))
            throw Failed("The memory worked out for the largest part does not fit a part of " + std::to_string(count) +
                         " tokens. This is a mistake in the text runtime; please report it.");
        hardware_.Prepare(graph_.Nodes());
        // Only its first steps serve for no other part
        built_tokens_ = graph_.Scores() != nullptr ? count : 0;
        built_keys_ = keys;
    }
    graph_.WriteAt(at);
    numbers_.Fill(graph_.Inputs(), hardware_.Inputs(), tokens, at);
    written_ = (std::max)(written_, end);
    ++jobs_;
    const ggml_status status = hardware_.Compute(graph_.Nodes(), graph_.InputBytes(), scores_wanted ? graph_.Scores() : nullptr);
    if (status != GGML_STATUS_SUCCESS)
        throw Failed("The library that computes gave up on the tokens at positions " + std::to_string(at) + " to " + std::to_string(end - 1) + ": " +
                     ggml_status_to_string(status) + ".");
}

void Runtime::Drop(uint64_t at) {
    held_ = (std::min)(held_, at);
    if (at >= written_) return;
    // Rows that are not held are zeros: what is computed never depends on a
    // text that was dropped, not even by a number that was not finite
    if (at == 0 && hardware_.ZeroAll()) {
        written_ = 0;
        return;
    }
    const auto from = static_cast<size_t>(at);
    const auto rows = static_cast<size_t>(written_ - at);
    for (const Cache& cache : store_.Caches()) {
        if (cache.keys == nullptr) continue;
        hardware_.Zero(cache.keys, from * cache.keys->nb[1], rows * cache.keys->nb[1]);
        if (!cache.turned) {
            hardware_.Zero(cache.values, from * cache.values->nb[1], rows * cache.values->nb[1]);
            continue;
        }
        for (int64_t number = 0; number < cache.values->ne[1]; ++number)
            hardware_.Zero(cache.values, static_cast<size_t>(number) * cache.values->nb[1] + from * sizeof(float), rows * sizeof(float));
    }
    written_ = at;
}

void Runtime::DropAll() {
    try {
        Drop(0);
    } catch (const Failed&) {
        // Nothing is held all the same. The rows still count as written: the next text writes their zeros first, and where the
        // file is closed for good there is none
    }
}

cyxwiz_text_runtime_facts Runtime::Facts() const {
    cyxwiz_text_runtime_facts facts = {};
    const uint64_t lists = store_.DescriptionBytes() + description_.Bytes() + numbers_.Bytes();
    facts.weights_bytes = weights_bytes_;
    facts.cache_bytes = cache_bytes_;
    facts.working_bytes = hardware_.WorkingBytes() + (kGraphicsCards ? 0 : lists);
    facts.computer_bytes = hardware_.ComputerBytes() + (kGraphicsCards ? lists : 0);
    facts.jobs = jobs_;
    facts.allocations = ready_ ? memory_.taken - taken_when_ready_ : 0;
    facts.positions = blueprint_->settings.positions;
    facts.held = held_;
    facts.vocabulary = blueprint_->plan.vocabulary;
    facts.score_width = blueprint_->plan.score_width;
    facts.longest_part = blueprint_->settings.longest_part;
    facts.threads = blueprint_->settings.threads;
    facts.device = blueprint_->settings.device;
    return facts;
}

}  // namespace cyxwiz::text_runtime
