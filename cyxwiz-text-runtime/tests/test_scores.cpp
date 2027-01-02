// The scores: against the fixed cases, and against a plan computed with plain
// loops in double precision (plain_runtime.h).

#include "checks.h"
#include "model.h"
#include "plain_runtime.h"
#include "sample_plans.h"
#include "tests.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace module = cyxwiz::text_runtime;

constexpr double kClose = 1e-4;

size_t Best(const std::vector<double>& scores) {
    return static_cast<size_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
}

double Distance(const std::vector<float>& scores, const std::vector<double>& wanted) {
    if (scores.size() != wanted.size()) return HUGE_VAL;
    double distance = 0.0;
    for (size_t i = 0; i < wanted.size(); ++i) distance = (std::max)(distance, std::abs(static_cast<double>(scores[i]) - wanted[i]));
    return distance;
}

// The largest distance met by the last tests, to see how far from the limit they are.
double g_worst = 0.0;

bool SameScores(const Said& said, const std::vector<float>& scores, const std::vector<double>& wanted, double close,
                const std::string& where) {
    if (!CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, where + ": " + said.words)) return false;
    const double distance = Distance(scores, wanted);
    g_worst = (std::max)(g_worst, distance);
    const bool close_enough = CHECK_SAYING(distance <= close, where + ": " + std::to_string(distance) + " away");
    // Two scores of the plain result may be closer to each other than the limit; then either is the best
    const size_t best = Best({scores.begin(), scores.end()});
    return CHECK_SAYING(wanted[best] >= wanted[Best(wanted)] - 1e-6, where + ": another best score") && close_enough;
}

using Text = std::vector<int64_t>;

Text Part(const Text& text, size_t from, size_t to) {
    return Text(text.begin() + static_cast<std::ptrdiff_t>(from), text.begin() + static_cast<std::ptrdiff_t>(to));
}

// Reads the text in every way a caller may, against the scores wanted after some of its positions.
void ReadEveryWay(const ModuleFile& file, const std::string& name, const std::string& plan, const Weights& weights, const Text& text,
                  const std::map<uint64_t, std::vector<double>>& wanted, double close) {
    std::vector<float> scores;
    std::set<uint64_t> longest_parts = {0, 1, 2, 3, 5, 7, text.size()};
    for (const uint64_t longest : longest_parts) {
        Model model(file);
        if (!model.Start(plan, weights, Options(text.size(), longest, longest % 2 == 0 ? 2 : 3))) return;
        const std::string way = name + ", parts of " + std::to_string(longest);
        // The text whole, up to each position
        for (const auto& [position, expected] : wanted) {
            SameScores(model.Next(Part(text, 0, static_cast<size_t>(position) + 1), 0, scores), scores, expected, close, way + ", whole");
            CHECK(model.Held() == position + 1);
        }
        // From an earlier position anew, on what is held
        for (const auto& [position, expected] : wanted)
            for (const size_t from :
                 {static_cast<size_t>(position), static_cast<size_t>(position) / 2, static_cast<size_t>(position) / 3}) {
                Text other = text;
                for (size_t i = from; i < other.size(); ++i) other[i] = text[text.size() - 1 - i];
                CHECK(model.Next(other, 0, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
                SameScores(model.Next(Part(text, from, static_cast<size_t>(position) + 1), from, scores), scores, expected, close,
                           way + ", anew from " + std::to_string(from));
            }
        model.Clear();
        CHECK(model.Held() == 0);
        // One token at a time, then two and three
        for (const size_t step : {size_t{1}, size_t{2}, size_t{3}}) {
            for (const auto& [position, expected] : wanted) {
                const auto end = static_cast<size_t>(position) + 1;
                size_t from = static_cast<size_t>(model.Held()) >= end ? 0 : static_cast<size_t>(model.Held());
                Said said;
                for (; from < end; from += step) {
                    said = model.Next(Part(text, from, (std::min)(from + step, end)), from, scores);
                    if (said.status != CYXWIZ_TEXT_RUNTIME_OK) break;
                }
                SameScores(said, scores, expected, close, way + ", " + std::to_string(step) + " at a time");
            }
            model.Clear();
        }
        const cyxwiz_text_runtime_facts facts = model.Facts();
        CHECK(facts.allocations == 0);
    }
}

// Numbers that look random and are the same on every computer.
class Dice {
public:
    explicit Dice(uint64_t seed) : state_(seed) {}
    uint64_t Below(uint64_t end) {
        state_ += 0x9E3779B97F4A7C15ull;
        uint64_t x = state_;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return (x ^ (x >> 31)) % end;
    }
    bool OneIn(uint64_t count) { return Below(count) == 0; }
    uint64_t From(uint64_t first, uint64_t last) { return first + Below(last - first + 1); }

private:
    uint64_t state_;
};

std::string Number(double number) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.9g", static_cast<double>(static_cast<float>(number)));
    return text;
}

// Writes plans of every operation, joined at random.
class PlanWriter {
public:
    PlanWriter(uint64_t seed, uint64_t longest_text) : dice_(seed), longest_text_(longest_text) {}

    std::string Write() {
        vocabulary_ = dice_.From(3, 13);
        const uint64_t width = dice_.From(1, 4) * 6;
        std::string tokens = "tokens " + Weight({vocabulary_, width}) + ", " + std::to_string(vocabulary_) + " rows";
        if (dice_.OneIn(3)) tokens += ", zeros for token " + std::to_string(dice_.Below(vocabulary_));
        Add(width, tokens);
        const uint64_t steps = dice_.From(3, 12);
        for (uint64_t i = 0; i < steps; ++i) AddStep();
        const uint64_t last = Norm(values_.size() - 1);
        const uint64_t scores = Add(vocabulary_, "linear(v" + std::to_string(last) + ") " + Weight({vocabulary_, values_[last]}) +
                                                     (dice_.OneIn(2) ? " bias " + Weight({vocabulary_}) : ""));
        // At times a value no score needs, after the scores and before them
        if (dice_.OneIn(3)) Attention(scores);
        std::string plan = "text plan 1: vocabulary " + std::to_string(vocabulary_) + ", scores v" + std::to_string(scores) + " of " +
                           std::to_string(vocabulary_) + ", longest text " + (limited_ ? std::to_string(longest_text_) : "any") +
                           ", caches " + std::to_string(caches_) + "\n" + lines_;
        for (const auto& [name, shape] : weights_) {
            plan += "weight " + name + " [";
            for (size_t i = 0; i < shape.size(); ++i) plan += (i > 0 ? ", " : "") + std::to_string(shape[i]);
            plan += "]\n";
        }
        return plan;
    }

private:
    uint64_t Add(uint64_t width, const std::string& what) {
        lines_ += "v" + std::to_string(values_.size()) + " [" + std::to_string(width) + "] = " + what + "\n";
        values_.push_back(width);
        return values_.size() - 1;
    }

    std::string Weight(const std::vector<uint64_t>& shape) {
        const std::string name = "w" + std::to_string(1000 + weights_.size());
        weights_[name] = shape;
        return name;
    }

    uint64_t Any() { return dice_.OneIn(3) ? dice_.Below(values_.size()) : values_.size() - 1; }

    uint64_t Norm(uint64_t of) {
        const uint64_t width = values_[of];
        std::string what = std::string(dice_.OneIn(2) ? "layer" : "rms") + " norm(v" + std::to_string(of) + ") eps " +
                           Number(dice_.OneIn(2) ? 1e-5 : 3e-2);
        if (dice_.OneIn(2)) what += " gain " + Weight({width});
        if (dice_.OneIn(2)) what += " shift " + Weight({width});
        return Add(width, what);
    }

    uint64_t Attention(uint64_t of) {
        const uint64_t width = values_[of];
        uint64_t heads = dice_.From(1, 6);
        while (width % heads != 0) --heads;
        const uint64_t head_width = width / heads;
        uint64_t kv_heads = dice_.From(1, heads);
        while (heads % kv_heads != 0) --kv_heads;
        const bool bias = dice_.OneIn(2);
        const auto map = [&](const char* name, uint64_t out) {
            return std::string(name) + Weight({out, width}) + (bias ? " bias " + Weight({out}) : "");
        };
        std::string what = "attention(v" + std::to_string(of) + ") cache " + std::to_string(caches_++) + ", heads " +
                           std::to_string(heads) + ", key heads " + std::to_string(kv_heads) + ", head width " +
                           std::to_string(head_width) + ", scale " + Number(1.0 / std::sqrt(static_cast<double>(head_width)));
        what += map(", q ", width) + map(", k ", kv_heads * head_width) + map(", v ", kv_heads * head_width) + map(", out ", width);
        if (dice_.OneIn(3)) what += ", gains " + Weight({head_width}) + " " + Weight({head_width}) + " eps " + Number(1e-6);
        if (head_width >= 2 && dice_.OneIn(2))
            what += ", rotary " + std::to_string(2 * dice_.From(1, head_width / 2)) + " base " + Number(dice_.OneIn(2) ? 10000.0 : 137.5);
        if (dice_.OneIn(3)) what += ", soft cap " + Number(0.75);
        if (dice_.OneIn(3)) {
            what += ", distance slopes";
            for (uint64_t head = 0; head < heads; ++head)
                what += " " + Number(dice_.OneIn(4) ? 0.0 : std::pow(2.0, -static_cast<double>(head) - 1.0));
        }
        if (dice_.OneIn(3)) what += ", window " + std::to_string(dice_.From(1, 9));
        return Add(width, what);
    }

    void AddStep() {
        static const char* const kActivations[] = {"relu", "sigmoid", "tanh",       "leaky_relu", "elu",          "gelu_tanh",    "gelu",
                                                   "silu", "mish",    "hard_swish", "selu",       "squared_relu", "hard_sigmoid", "relu6"};
        const uint64_t of = Any();
        const std::string in = "v" + std::to_string(of);
        const uint64_t width = values_[of];
        switch (dice_.Below(10)) {
            case 0: {
                const uint64_t out = dice_.From(1, 4) * 6;
                Add(out, "linear(" + in + ") " + Weight({out, width}) + (dice_.OneIn(2) ? " bias " + Weight({out}) : ""));
                break;
            }
            case 1:
                Norm(of);
                break;
            case 2: {
                const char* const activation = kActivations[dice_.Below(14)];
                const bool with_alpha = std::string(activation) == "leaky_relu" || std::string(activation) == "elu";
                static const double kAlphas[] = {0.01, 0.3, 1.0, 1.7, 0.0, -0.4};
                const uint64_t norm = Norm(of);
                Add(width, std::string(activation) + "(v" + std::to_string(norm) +
                               (with_alpha ? ", " + Number(kAlphas[dice_.Below(6)]) : "") + ")");
                break;
            }
            case 3:
            case 4: {
                uint64_t other = Any();
                while (values_[other] != width) other = other == 0 ? values_.size() - 1 : other - 1;
                Add(width, in + (dice_.OneIn(3) ? " * v" : " + v") + std::to_string(other));
                break;
            }
            case 5:
                if (dice_.OneIn(2)) {
                    limited_ = true;
                    Add(width, in + " + position rows " + Weight({longest_text_, width}) + ", " + std::to_string(longest_text_) + " rows");
                } else {
                    limited_ = true;
                    Add(width, in + " + sine positions, up to " + std::to_string(longest_text_));
                }
                break;
            case 6: {
                const uint64_t rows = dice_.From(1, 4);
                Add(width, in + " + row " + std::to_string(dice_.Below(rows)) + " of " + Weight({rows, width}));
                break;
            }
            default:
                Attention(Norm(of));
                break;
        }
    }

    Dice dice_;
    uint64_t longest_text_ = 0;
    uint64_t vocabulary_ = 0;
    std::string lines_;
    std::vector<uint64_t> values_;  // the width of each
    std::map<std::string, std::vector<uint64_t>> weights_;
    uint64_t caches_ = 0;
    bool limited_ = false;
};

std::map<uint64_t, std::vector<double>> Rows(const std::vector<std::vector<double>>& all, const std::set<uint64_t>& positions) {
    std::map<uint64_t, std::vector<double>> rows;
    for (const uint64_t position : positions) rows[position] = all[static_cast<size_t>(position)];
    return rows;
}

Text RandomText(uint64_t seed, uint64_t vocabulary, uint64_t count) {
    Dice dice(seed);
    Text text;
    for (uint64_t i = 0; i < count; ++i) text.push_back(static_cast<int64_t>(dice.Below(vocabulary)));
    return text;
}

}  // namespace

void TestCases(const ModuleFile& file, const std::string& folder) {
    const std::vector<std::string> files = CaseFiles(folder);
    if (!CHECK_SAYING(!files.empty(), "there is no *.case file in " + folder)) return;
    g_worst = 0.0;
    for (const std::string& path : files) {
        const Case read = ReadCase(path);
        const module::Plan plan = module::ReadPlan(read.plan);
        CHECK_SAYING(read.fills.size() == plan.weights.size(), read.name);
        for (const module::Weight& weight : plan.weights) CHECK_SAYING(read.fills.count(weight.name) == 1, read.name + ": " + weight.name);
        const Weights weights = FillWeights(plan, read.seed, read.fills);
        for (const auto& [position, scores] : read.scores) CHECK(position < read.tokens.size() && scores.size() == plan.score_width);
        // The plain loops give the file's numbers too, so what they say of other plans can be trusted
        const auto plain = PlainScores(plan, weights, read.tokens);
        for (const auto& [position, scores] : read.scores) {
            double distance = 0.0;
            for (size_t i = 0; i < scores.size(); ++i)
                distance = (std::max)(distance, std::abs(plain[static_cast<size_t>(position)][i] - scores[i]));
            CHECK_SAYING(distance < 1e-9, read.name + ": the plain loops are " + std::to_string(distance) + " away");
        }
        ReadEveryWay(file, read.name, read.plan, weights, read.tokens, read.scores, kClose);
    }
    std::printf("%zu fixed cases, the farthest score %.2g away\n", files.size(), g_worst);
}

void TestActivations(const ModuleFile& file) {
    // One token for each number, through an activation alone
    std::vector<float> numbers;
    for (int i = -1200; i <= 1200; ++i) numbers.push_back(static_cast<float>(i) / 100.0f);
    for (const float number : {-60.0f, -30.0f, 30.0f, 60.0f, -3.0f, 3.0f, 0.0f, 6.0f, 1e-6f, -1e-6f, -1e3f, 1e3f})
        numbers.push_back(number);
    const auto count = static_cast<uint64_t>(numbers.size());
    struct Shape {
        const char* name;
        module::Activation activation;
        double alpha;
    };
    using module::Activation;
    const Shape shapes[] = {
        {"relu", Activation::Relu, 0.0},
        {"sigmoid", Activation::Sigmoid, 0.0},
        {"tanh", Activation::Tanh, 0.0},
        {"leaky_relu", Activation::LeakyRelu, 0.01},
        {"leaky_relu", Activation::LeakyRelu, -0.5},
        {"leaky_relu", Activation::LeakyRelu, 0.0},
        {"elu", Activation::Elu, 1.0},
        {"elu", Activation::Elu, 0.3},
        {"elu", Activation::Elu, -2.0},
        {"elu", Activation::Elu, 0.0},
        {"gelu_tanh", Activation::GeluTanh, 0.0},
        {"gelu", Activation::Gelu, 0.0},
        {"silu", Activation::Silu, 0.0},
        {"mish", Activation::Mish, 0.0},
        {"hard_swish", Activation::HardSwish, 0.0},
        {"selu", Activation::Selu, 0.0},
        {"squared_relu", Activation::SquaredRelu, 0.0},
        {"hard_sigmoid", Activation::HardSigmoid, 0.0},
        {"relu6", Activation::Relu6, 0.0},
    };
    for (const Shape& shape : shapes) {
        const bool with_alpha = shape.activation == Activation::LeakyRelu || shape.activation == Activation::Elu;
        const std::string call = std::string(shape.name) + "(v0" + (with_alpha ? ", " + Number(shape.alpha) : "") + ")";
        // All numbers side by side in one row, so that the wide loops and their ends are both used
        const std::string plan = "text plan 1: vocabulary 1, scores v1 of " + std::to_string(count) + ", longest text any, caches 0\nv0 [" +
                                 std::to_string(count) + "] = tokens t, 1 rows\nv1 [" + std::to_string(count) + "] = " + call +
                                 "\nweight t [1, " + std::to_string(count) + "]\n";
        Model model(file);
        if (!model.Start(plan, {{"t", numbers}}, Options(1))) continue;
        std::vector<float> scores;
        const Said said = model.Next({0}, 0, scores);
        if (!CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, call + ": " + said.words)) continue;
        double worst = 0.0;
        float worst_at = 0.0f;
        for (size_t i = 0; i < numbers.size(); ++i) {
            const double wanted =
                PlainActivation(shape.activation, static_cast<double>(static_cast<float>(shape.alpha)), static_cast<double>(numbers[i]));
            // Half a dozen steps of a 32-bit float, at the size of the numbers that were joined on the way
            const double limit = 1e-6 * (std::max)({1.0, std::abs(wanted), std::abs(static_cast<double>(numbers[i]))});
            const double part = std::abs(static_cast<double>(scores[i]) - wanted) / limit;
            if (part > worst) {
                worst = part;
                worst_at = numbers[i];
            }
        }
        CHECK_SAYING(worst <= 1.0, call + " at " + std::to_string(worst_at) + ": " + std::to_string(worst) + " times the limit");
    }
}

void TestLargeMeans(const ModuleFile& file) {
    // A norm of numbers that lie close together and far from 0: worked out from the mean of their squares, it would
    // have few digits left
    g_worst = 0.0;
    const std::string text_plan =
        "text plan 1: vocabulary 6, scores v2 of 6, longest text any, caches 0\nv0 [96] = tokens t, 6 rows\n"
        "v1 [96] = layer norm(v0) eps 9.99999975e-06\nv2 [6] = linear(v1) h\nweight h [6, 96]\nweight t [6, 96]\n";
    const module::Plan plan = module::ReadPlan(text_plan);
    const Text text = {0, 1, 2, 3, 4, 5};
    for (const double mean : {0.0, 10.0, 100.0, 1000.0}) {
        const Weights weights = FillWeights(plan, 12, {{"h", {0.0, 0.02}}, {"t", {mean, 1.0}}});
        const auto wanted = PlainScores(plan, weights, text);
        Model model(file);
        if (!CHECK(model.Start(text_plan, weights, Options(6)))) return;
        std::vector<float> scores;
        for (size_t at = 0; at < text.size(); ++at)
            SameScores(model.Next({text[at]}, at, scores), scores, wanted[at], kClose, "a mean of " + std::to_string(mean));
    }
    std::printf("norms of large numbers, the farthest score %.2g away\n", g_worst);
}

void TestRandomPlans(const ModuleFile& file) {
    g_worst = 0.0;
    double largest = 0.0;
    int plans = 0;
    for (uint64_t seed = 1; seed <= 150; ++seed) {
        const std::string text_plan = PlanWriter(seed * 7919, 23).Write();
        const module::Plan plan = module::ReadPlan(text_plan);
        const Weights weights = FillWeights(plan, seed, {}, {0.1, 0.6});
        const Text text = RandomText(seed, plan.vocabulary, 23);
        const auto all = PlainScores(plan, weights, text);
        for (const auto& row : all)
            for (const double score : row) largest = (std::max)(largest, std::abs(score));
        const uint64_t failed = checks::g_failed;
        ReadEveryWay(file, "plan " + std::to_string(seed), text_plan, weights, text, Rows(all, {0, 10, 22}), kClose);
        ++plans;
        if (checks::g_failed != failed) {
            std::printf("%s", text_plan.c_str());
            break;
        }
    }
    std::printf("%d random plans, the farthest score %.2g away, the largest score %.3g\n", plans, g_worst, largest);
}

void TestLongText(const ModuleFile& file) {
    // Longer than a part of any choice, past several widths of the cache's reading, with and without a window.
    // The library has a way of its own for one token with many keys, one for many tokens whose head
    // width fits its registers, and one for the rest
    constexpr uint64_t kCount = 700;
    const Text text = RandomText(3, 11, kCount);
    g_worst = 0.0;
    const auto read = [&](int head_width, const std::string& more) {
        const std::string head = std::to_string(head_width);
        const std::string width = std::to_string(4 * head_width);
        const std::string value = " [" + width + "] = ";
        const auto attention = [&](int in, int cache) {
            return "attention(v" + std::to_string(in) + ") cache " + std::to_string(cache) + ", heads 4, key heads 2, head width " + head +
                   ", scale " + Number(1.0 / std::sqrt(static_cast<double>(head_width))) + ", q a, k b, v b, out a, rotary " + head +
                   " base 10000" + more + "\n";
        };
        const std::string text_plan = "text plan 1: vocabulary 11, scores v5 of 11, longest text any, caches 2\nv0" + value +
                                      "tokens t, 11 rows\nv1" + value + attention(0, 0) + "v2" + value + "v0 + v1\nv3" + value +
                                      attention(2, 1) + "v4" + value + "rms norm(v3) eps 9.99999975e-06\nv5 [11] = linear(v4) t\n" +
                                      "weight a [" + width + ", " + width + "]\nweight b [" + std::to_string(2 * head_width) + ", " +
                                      width + "]\nweight t [11, " + width + "]\n";
        const module::Plan plan = module::ReadPlan(text_plan);
        // Smaller in a wider model, as in a trained one. With large ones the scores of the second attention
        // grow until one step of a 32-bit weight moves the result by more than the limit, computed exactly
        const Weights weights = FillWeights(plan, 3, {}, {0.0, 3.0 / std::sqrt(4.0 * head_width)});
        const auto all = PlainScores(plan, weights, text);
        const std::string where = "a long text, head width " + head + more;
        for (const uint64_t longest : {uint64_t{0}, uint64_t{64}}) {
            Model model(file);
            if (!model.Start(text_plan, weights, Options(kCount, longest, 4))) return;
            std::vector<float> scores;
            for (const uint64_t position : {uint64_t{699}, uint64_t{511}, uint64_t{512}, uint64_t{30}, uint64_t{31}, uint64_t{32}})
                SameScores(model.Next(Part(text, 0, static_cast<size_t>(position) + 1), 0, scores), scores,
                           all[static_cast<size_t>(position)], kClose, where);
            for (size_t at = 33; at < kCount; ++at)
                if (!SameScores(model.Next({text[at]}, at, scores), scores, all[at], kClose, where + ", token " + std::to_string(at)))
                    break;
            CHECK(model.Facts().allocations == 0);
        }
    };
    for (const int head_width : {6, 16})
        for (const char* more :
             {"", ", window 100", ", soft cap 1.5", ", soft cap 3, window 70", ", distance slopes 0.5 0.25 0.0625 0.00390625",
              ", soft cap 2, distance slopes 0.5 0.25 0 0.00390625, window 37"})
            read(head_width, more);
    std::printf("long texts, the farthest score %.2g away\n", g_worst);
}

void TestTwoAtOnce(const ModuleFile& file, const std::string& folder) {
    const std::vector<std::string> files = CaseFiles(folder);
    if (!CHECK(files.size() >= 4)) return;
    // Two models of their own, each read by its own thread; and different ones one after the other
    const auto read_again = [&](const std::vector<std::string>& paths, int times, std::string& wrong) {
        for (int time = 0; time < times && wrong.empty(); ++time)
            for (const std::string& path : paths) {
                const Case read = ReadCase(path);
                const module::Plan plan = module::ReadPlan(read.plan);
                char words[kWords] = {};
                const auto options = Options(read.tokens.size(), 4);  // on a card: both threads on the same one
                cyxwiz_text_runtime* runtime = nullptr;
                if (file.create(read.plan.data(), read.plan.size(), &options, &runtime, words, sizeof(words)) != 0) wrong = words;
                for (const auto& [name, numbers] : FillWeights(plan, read.seed, read.fills)) {
                    const auto weight = std::find_if(plan.weights.begin(), plan.weights.end(),
                                                     [&, &wanted = name](const module::Weight& one) { return one.name == wanted; });
                    if (file.weight(runtime, name.c_str(), weight->shape.data(), static_cast<uint32_t>(weight->shape.size()), 0,
                                    numbers.data(), numbers.size() * 4, words, sizeof(words)) != 0)
                        wrong = words;
                }
                if (file.ready(runtime, words, sizeof(words)) != 0) wrong = words;
                for (const auto& [position, expected] : read.scores)
                    for (int again = 0; again < 5; ++again) {
                        std::vector<float> scores(expected.size());
                        if (file.next(runtime, read.tokens.data(), position + 1, 0, scores.data(), scores.size(), nullptr, nullptr, words,
                                      sizeof(words)) != 0)
                            wrong = words;
                        else if (Distance(scores, expected) > kClose)
                            wrong = read.name + ": other scores";
                    }
                file.destroy(runtime);
            }
    };
    std::string first_wrong;
    std::string second_wrong;
    const std::vector<std::string> first(files.begin(), files.begin() + static_cast<std::ptrdiff_t>(files.size() / 2));
    const std::vector<std::string> second(files.begin() + static_cast<std::ptrdiff_t>(files.size() / 2), files.end());
    std::thread one([&] { read_again(first, 3, first_wrong); });
    std::thread other([&] { read_again(second, 3, second_wrong); });
    one.join();
    other.join();
    CHECK_SAYING(first_wrong.empty(), first_wrong);
    CHECK_SAYING(second_wrong.empty(), second_wrong);
}
