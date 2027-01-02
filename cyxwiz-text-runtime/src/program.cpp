#include "program.h"

#include "memory.h"
#include "words.h"

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <utility>

namespace cyxwiz::text_runtime {

namespace {

// Far above any model: a graph of this many tensors takes about 100 MB to describe.
constexpr size_t kMostTensors = 1u << 18;
// More than Graph makes for one operation with everything on (the tests build one).
constexpr size_t kTensorsOfAttention = 64;
constexpr size_t kTensorsOfOther = 12;
constexpr size_t kTensorsOfInputs = 6;
// One tensor of 16 TB. As many as one graph holds still add up in 63 bits; those
// of a whole plan would not, and are added up with Together().
constexpr uint64_t kMostBytesInOne = 1ull << 44;
static_assert(kMostTensors <= (1ull << 63) / kMostBytesInOne / 2);
// All of it: 64 TB, more than any computer this runs on can give one program.
constexpr uint64_t kMostBytesInAll = 1ull << 46;

enum class Need : unsigned char { Nothing, Last, All };

// The bytes a tensor of 32-bit numbers takes, checked.
uint64_t CheckTensor(const std::string& where, const char* what, uint64_t a, uint64_t b, uint64_t c = 1) {
    uint64_t numbers = a;
    for (const uint64_t factor : {b, c}) {
        if (factor != 0 && numbers > kMostBytesInOne / 4 / factor)
            throw Refused(where + ": " + what + " would be " + std::to_string(a) + " by " + std::to_string(b) +
                          (c != 1 ? " by " + std::to_string(c) : std::string()) + " numbers, more than the " +
                          BytesText(kMostBytesInOne) + " this module counts for one table");
        numbers *= factor;
    }
    return Aligned(static_cast<size_t>(numbers * 4));
}

// A value of `rows` tokens. The library underneath has operations that hold
// the count of all its numbers in 32 bits (its copy of one table over another
// is one), and does part of the work, without a word, when they do not fit.
void CheckValue(const std::string& where, const char* what, uint64_t width, uint64_t rows) {
    if (width > kMostInOneCount / rows)
        throw Refused(where + ": " + what + " for a part of " + std::to_string(rows) + " tokens would be " + std::to_string(width) + " by " +
                      std::to_string(rows) + " numbers, more than the " + std::to_string(kMostInOneCount) +
                      " this module counts in one value; a smaller longest part may do");
}

// What the work of a step depends on, but for the count of tokens.
std::vector<uint64_t> KindOf(const Plan& plan, const Op& op) {
    const Attention& attention = op.attention;
    const auto width_of = [&](int value) { return value < 0 ? 0 : plan.ops[static_cast<size_t>(value)].width; };
    const auto has = [](int weight) { return uint64_t{weight != kNoWeight}; };
    return {static_cast<uint64_t>(op.kind), op.width, width_of(op.a), width_of(op.b), uint64_t{op.zero_row >= 0}, has(op.weight), has(op.bias),
            uint64_t{op.centered}, static_cast<uint64_t>(op.activation), attention.heads, attention.kv_heads, attention.head_width,
            attention.rotary_width, has(attention.q_bias), has(attention.q_gain), uint64_t{attention.soft_cap > 0.0f},
            uint64_t{!attention.distance_slopes.empty()}};
}

}  // namespace

uint64_t Together(uint64_t bytes, uint64_t more, const char* what) {
    if (bytes > kMostBytesInAll || more > kMostBytesInAll - bytes)
        throw Refused(std::string(what) + " would take more than the " + BytesText(kMostBytesInAll) + " this module counts in all");
    return bytes + more;
}

bool InOnePiece(const Attention& attention, const GraphRules& rules) {
    const bool joined = attention.head_width < rules.joined_heads.size() && rules.joined_heads[static_cast<size_t>(attention.head_width)];
    return attention.distance_slopes.empty() && (rules.joined_any_head || joined);
}

Program MakeProgram(const Plan& plan) {
    Program program;
    std::vector<Need> needs(plan.ops.size(), Need::Nothing);
    needs[static_cast<size_t>(plan.scores)] = Need::Last;
    size_t tensors = kTensorsOfInputs;
    for (size_t i = plan.ops.size(); i-- > 0;) {
        if (needs[i] == Need::Nothing) continue;
        const Op& op = plan.ops[i];
        tensors += op.kind == Op::Kind::Attention ? kTensorsOfAttention : kTensorsOfOther;
        if (tensors > kMostTensors)
            throw Refused("it has too many operations for one graph of this module, which holds " + std::to_string(kMostTensors) +
                          " tables; operation " + std::to_string(i) + " is where they run out, counted from the end");
        // An attention reads the keys and values of every token, whatever is asked of it
        const Need reads = op.kind == Op::Kind::Attention ? Need::All : needs[i];
        for (const int value : {op.a, op.b})
            if (value >= 0) needs[static_cast<size_t>(value)] = (std::max)(needs[static_cast<size_t>(value)], reads);
    }
    program.most_tensors = tensors;

    std::map<uint64_t, int> sines;
    std::map<std::tuple<uint64_t, uint64_t, float>, int> rotaries;
    std::map<std::tuple<uint64_t, std::vector<float>, bool>, int> masks;
    for (size_t i = 0; i < plan.ops.size(); ++i) {
        if (needs[i] == Need::Nothing) continue;
        const Op& op = plan.ops[i];
        Step step;
        step.op = i;
        step.all = needs[i] == Need::All;
        if (op.kind == Op::Kind::AddPositionRows) program.reads_positions = true;
        if (op.kind == Op::Kind::AddSinePositions) {
            const auto [found, added] = sines.try_emplace(op.width, static_cast<int>(program.sine_widths.size()));
            if (added) program.sine_widths.push_back(op.width);
            step.sine = found->second;
        }
        if (op.kind == Op::Kind::Attention) {
            const Attention& attention = op.attention;
            if (attention.rotary_width > 0) {
                const auto [found, added] =
                    rotaries.try_emplace(std::make_tuple(attention.rotary_width, attention.head_width, attention.rotary_base),
                                         static_cast<int>(program.rotaries.size()));
                if (added) program.rotaries.push_back({attention.rotary_width, attention.head_width, attention.rotary_base});
                step.rotary = found->second;
            }
            const auto [found, added] = masks.try_emplace(std::make_tuple(attention.window, attention.distance_slopes, step.all),
                                                          static_cast<int>(program.masks.size()));
            if (added) program.masks.push_back({attention.window, attention.distance_slopes, step.all});
            step.mask = found->second;
        }
        program.steps.push_back(step);
    }
    return program;
}

size_t StepsOfEachKind(const Plan& plan, const Program& program) {
    std::set<std::vector<uint64_t>> seen;
    std::vector<uint64_t> before;
    size_t steps = 1;
    for (size_t i = 0; i < program.steps.size(); ++i) {
        const Op& op = plan.ops[program.steps[i].op];
        if (!program.steps[i].all && op.kind != Op::Kind::Attention) continue;
        std::vector<uint64_t> kind = KindOf(plan, op);
        before.insert(before.end(), kind.begin(), kind.end());
        if (seen.insert(std::move(before)).second) steps = i + 1;
        before = std::move(kind);
    }
    return steps;
}

void CheckCounts(const Plan& plan, const Program& program, const Settings& settings) {
    uint64_t held = 0;
    // All that are listed, not only those the scores need: every one is given and held
    for (const Weight& weight : plan.weights)
        held = Together(held, CheckTensor("the weight " + Quoted(weight.name), "it", weight.shape[0], weight.shape.size() == 2 ? weight.shape[1] : 1),
                        "its weights");
    const uint64_t part = settings.longest_part;
    for (const Step& step : program.steps) {
        const Op& op = plan.ops[step.op];
        const std::string where = OpName(step.op);
        const uint64_t rows = step.all ? part : 1;
        CheckValue(where, "its value", op.width, rows);
        // Worked out for every token, also where only the last one's are read
        if (op.kind == Op::Kind::AddSinePositions) CheckTensor(where, "the sines and cosines of one part", op.width, part);
        if (op.kind != Op::Kind::Attention) continue;
        // The queries are as many numbers as the value; with them the heads times the tokens, which the library underneath
        // counts in 32 bits too, are few enough
        const Attention& attention = op.attention;
        const uint64_t key_width = attention.kv_heads * attention.head_width;
        CheckValue(where, "its keys", key_width, part);
        const uint64_t cache = CheckTensor(where, "its keys", key_width, settings.CacheRows());
        held = Together(held, cache, "its weights and the text it holds");  // the keys
        held = Together(held, cache, "its weights and the text it holds");  // the values
        CheckTensor(where, "the scores of one part", settings.CacheRows(), rows, InOnePiece(attention, settings.rules) ? 1 : attention.heads);
    }
}

}  // namespace cyxwiz::text_runtime
