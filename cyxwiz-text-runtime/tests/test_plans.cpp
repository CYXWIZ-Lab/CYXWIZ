// Plans that must be refused, each for its own reason, and options.

#include "checks.h"
#include "model.h"
#include "plan.h"
#include "sample_plans.h"
#include "tests.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// The first `from` of the full plan becomes `to`; the words must hold `reason`.
struct Damage {
    const char* from;
    const char* to;
    const char* reason;
};

const Damage kDamages[] = {
    // The first line
    {"text plan 1", "text plan 2", "version 2, and this module reads version 1"},
    {"text plan 1", "text plan 0", "version 0, and"},
    {"text plan 1", "text plan", "line 1: expected 'text plan '"},
    {"text plan 1", "test plan 1", "line 1: expected 'text plan '"},
    {"text plan 1", " text plan 1", "line 1: expected 'text plan '"},
    {"vocabulary 7", "vocabulary 0", "its vocabulary is empty"},
    {"vocabulary 7", "vocabulary 07", "the vocabulary is written with a zero in front"},
    {"vocabulary 7", "vocabulary -7", "expected the vocabulary, a whole number"},
    {"vocabulary 7", "vocabulary 8", "7 rows for a vocabulary of 8"},
    {"vocabulary 7", "vocabulary 18446744073709551616", "above the largest 64-bit"},
    {"vocabulary 7", "vocabulary 99999999999999999999999", "above the largest 64-bit"},
    {"scores v9", "scores v10", "its scores are value 10, which is not there"},
    {"scores v9", "scores v8", "its scores are 8 wide, not 7"},
    {"scores v9", "scores 9", "expected the scores, a value as 'v0'"},
    {"scores v9", "scores v4000000000", "is value 4000000000, which is not there"},
    {"of 7, longest", "of 9, longest", "its scores are 7 wide, not 9"},
    {"longest text 16", "longest text 0", "a plan without a limit says 'any'"},
    {"longest text 16", "longest text 15", "its longest text is 15, and its position tables reach 16"},
    {"longest text 16", "longest text any", "its longest text is any, and its position tables reach 16"},
    {"caches 2", "caches 1", "uses cache 1, which is not there"},
    {"caches 2", "caches 3", "a cache no attention uses, number 2"},
    {"caches 2", "caches 9999999999", "9999999999 caches for 10 operations"},
    {"caches 2", "caches 2 ", "expected the end of the line at character 69"},
    // Lines
    {"v4 [8] = v1 + v3\n", "\nv4 [8] = v1 + v3\n", "line 6: it is empty"},
    {"v4 [8] = v1 + v3\n", "v4 [8] = v1 + v3\r\n", "control character (13)"},
    {"v4 [8] = v1 + v3\n", "v4 [8] =\tv1 + v3\n", "control character (9)"},
    {"v4 [8] = v1 + v3\n", "v4 [8] = v1 + v3 \n", "expected the end of the line"},
    {"v4 [8] = v1 + v3\n", "", "operation 4 (line 6): it makes value 5"},
    {"v4 [8] = v1 + v3\n", "v4 [8] = v1 + v3\nv4 [8] = v1 + v3\n", "operation 5 (line 7): it makes value 4"},
    {"weight tok [7, 8]\n", "weight tok [7, 8]", "the text ends in the middle of a line"},
    {"v0 [8]", "w0 [8]", "expected the value it makes, a value as 'v0'"},
    {"v4 [8] = ", "v4 [8]= ", "expected '] = '"},
    {"v4 [8] = ", "v4 [0] = ", "a value without width"},
    {"v4 [8] = ", "v4 [9] = ", "it makes 9 numbers from 8"},
    {"v4 [8] = ", "v4 [2147479553] = ", "2147479553 wide; this module counts to 2147479552"},
    // The token table
    {"= tokens tok, 7 rows", "= v0 + row 1 of rows", "a plan starts with the token table"},
    {"v4 [8] = v1 + v3", "v4 [8] = tokens tok, 7 rows", "operation 4 (line 6): it is a second token table"},
    {"tokens tok, 7 rows", "tokens tok, 8 rows", "8 rows for a vocabulary of 7"},
    {"tokens tok, 7 rows", "tokens pos, 7 rows", "the token table 'pos' is [16, 8] and must be [7, 8]"},
    {"tokens tok, 7 rows", "tokens gone, 7 rows", "the token table 'gone' is not among the plan's weights"},
    {"tokens tok, 7 rows", "tokens , 7 rows", "expected the token table, a weight's name"},
    {"zeros for token 3", "zeros for token 7", "zeros for token 7 of 7"},
    {"zeros for token 3", "zeros for token -1", "expected the token of zeros, a whole number"},
    // Values
    {"v4 [8] = v1 + v3", "v4 [8] = v1 + v4", "reads value 4, which is not made before it"},
    {"v4 [8] = v1 + v3", "v4 [8] = v5 + v3", "reads value 5, which is not made before it"},
    {"v4 [8] = v1 + v3", "v4 [8] = v1 - v3", "expected ' * '"},
    {"v4 [8] = v1 + v3", "v4 [8] = v1 + 3", "expected the second value"},
    {"v4 [8] = v1 + v3", "v4 [8] = v1", "found the end of the line"},
    {"v6 [8] = v4 * v5\nv7 [8] = elu(v6, 0.5)", "v6 [7] = linear(v5) head\nv7 [8] = v5 * v6", "it joins values of two widths"},
    // Positions and rows
    {"position rows pos, 16 rows", "position rows pos, 0 rows", "it has no position"},
    {"position rows pos, 16 rows", "position rows pos, 15 rows", "the position table 'pos' is [16, 8] and must be [15, 8]"},
    {"position rows pos, 16 rows", "sine positions, up to 0", "it has no position"},
    {"position rows pos, 16 rows", "sine positions, up to 18446744073709551615", "more positions than 64 bits can count numbers for"},
    {"position rows pos, 16 rows", "sine positions, up to 16", "it lists the weight 'pos', which no operation uses"},
    {"row 2 of rows", "row 3 of rows", "it adds row 3 of a table that does not have it"},
    {"row 2 of rows", "row 0 of n.g", "it adds row 0 of a table that does not have it"},
    {"row 2 of rows", "row 2 of nowhere", "the row table 'nowhere' is not among the plan's weights"},
    // Norms, linear maps, activations
    {"eps 9.99999975e-06 gain", "eps 0 gain", "it normalises with eps 0"},
    {"eps 9.99999975e-06 gain", "eps -1e-05 gain", "it normalises with eps -"},
    {"eps 9.99999975e-06 gain", "eps nan gain", "expected eps, a number"},
    {"eps 9.99999975e-06 gain", "eps inf gain", "expected eps, a number"},
    {"eps 9.99999975e-06 gain", "eps 1e39 gain", "expected eps, a number"},
    {"eps 9.99999975e-06 gain", "eps 1e+39 gain", "eps is above the largest 32-bit float"},
    {"eps 9.99999975e-06 gain", "eps 1e-400 gain", "eps has an exponent no 32-bit float has"},
    {"eps 9.99999975e-06 gain", "eps 0.123456789012345678 gain", "more digits than a 32-bit float has"},
    {"eps 9.99999975e-06 gain", "eps 0x1p-3 gain", "expected eps, a number"},
    {"gain n.g shift n.s", "gain a.qg shift n.s", "the gain 'a.qg' is [2] and must be [8]"},
    {"gain n.g shift n.s", "shift n.s gain n.g", "expected the end of the line"},
    {"gain n.g shift n.s", "gain n.g shift", "expected the end of the line"},
    {"linear(v8) head bias head.b", "linear(v8) pos bias head.b", "the weight 'pos' is [16, 8] and must be [7, 8]"},
    {"linear(v8) head bias head.b", "linear(v8) head bias n.g", "the bias 'n.g' is [8] and must be [7]"},
    {"linear(v8) head bias head.b", "linear(v8) head.b bias head.b", "the weight 'head.b' is [7] and must be [7, 8]"},
    {"linear(v8) head bias head.b", "linear(v8) head", "it lists the weight 'head.b', which no operation uses"},
    {"linear(v8) head bias head.b", "linear(v8 head bias head.b", "expected ') '"},
    {"elu(v6, 0.5)", "swish(v6)", "does not know the operation 'swish'"},
    {"elu(v6, 0.5)", "unknown(v6)", "does not know the operation 'unknown'"},
    {"elu(v6, 0.5)", "elu(v6)", "expected ', '"},
    {"elu(v6, 0.5)", "relu(v6, 0.5)", "expected ')'"},
    {"elu(v6, 0.5)", "elu(v6, )", "expected its alpha, a number"},
    // Attention
    {"cache 1, heads 2", "cache 0, heads 2", "uses cache 0, which is not there or is another attention's"},
    {"heads 4, key heads 2", "heads 0, key heads 2", "0 heads of 2 with 2 key heads do not fit a width of 8"},
    {"heads 4, key heads 2", "heads 4, key heads 0", "with 0 key heads do not fit"},
    {"heads 4, key heads 2", "heads 4, key heads 3", "with 3 key heads do not fit"},
    {"heads 4, key heads 2", "heads 4, key heads 8", "with 8 key heads do not fit"},
    {"heads 4, key heads 2", "heads 9223372036854775808, key heads 2", "do not fit a width of 8"},
    {"head width 2,", "head width 3,", "4 heads of 3 with 2 key heads do not fit a width of 8"},
    {"head width 2,", "head width 0,", "4 heads of 0 with"},
    {"scale 0.707106769", "scale 0", "it has the scale 0"},
    {"scale 0.707106769", "scale -1", "it has the scale -1"},
    {"q a.q bias a.qb", "q a.k bias a.qb", "the query weight 'a.k' is [4, 8] and must be [8, 8]"},
    {"k a.k bias a.kb", "k a.q bias a.kb", "the key weight 'a.q' is [8, 8] and must be [4, 8]"},
    {"v a.v bias a.vb", "v a.v bias a.qb", "the value bias 'a.qb' is [8] and must be [4]"},
    {"v a.v bias a.vb", "v a.v", "some of its four linear maps have a bias and some have none"},
    {"out a.o bias a.ob", "out a.k bias a.ob", "the output weight 'a.k' is [4, 8] and must be [8, 8]"},
    {"gains a.qg a.kg eps", "gains a.qg eps", "the key gain 'eps' is not among the plan's weights"},
    {"gains a.qg a.kg eps", "gains a.qg n.g eps", "the key gain 'n.g' is [8] and must be [2]"},
    {"eps 9.99999997e-07", "eps 0", "it has gains with eps 0"},
    {"rotary 2 base 10000", "rotary 1 base 10000", "it turns 1 numbers of a head of 2"},
    {"rotary 2 base 10000", "rotary 4 base 10000", "it turns 4 numbers of a head of 2"},
    {"rotary 2 base 10000", "rotary 0 base 10000", "it turns 0 numbers of a head of 2"},
    {"rotary 2 base 10000", "rotary 2 base 1", "it has the rotary base 1"},
    {"soft cap 50", "soft cap 0", "it has the soft cap 0"},
    {"soft cap 50", "soft cap -50", "it has the soft cap -50"},
    {"slopes 0.5 0.25 0.125 0.0625", "slopes 0.5 0.25 0.125", "it has 3 distance slopes for 4 heads"},
    {"slopes 0.5 0.25 0.125 0.0625", "slopes 0.5 0.25 0.125 0.0625 1", "it has 5 distance slopes for 4 heads"},
    {"slopes 0.5 0.25 0.125 0.0625", "slopes", "it has 0 distance slopes for 4 heads"},
    {"window 5", "window 0", "it has a window of 0 positions"},
    {"soft cap 50, distance slopes 0.5 0.25 0.125 0.0625, window 5", "window 5, soft cap 50, distance slopes 0.5 0.25 0.125 0.0625",
     "expected the end of the line"},
    // Weights
    {"weight a.k [4, 8]", "weight a.k [4, 0]", "the weight 'a.k' has the shape [4, 0]"},
    {"weight a.k [4, 8]", "weight a.k []", "expected the shape, a whole number"},
    {"weight a.k [4, 8]", "weight a.k [4, 8, 1]", "expected ']'"},
    {"weight a.k [4, 8]", "weight a.k [4,8]", "expected ']'"},
    {"weight a.k [4, 8]", "weight a.k [18446744073709551615, 2]", "the weight 'a.k' has the shape [18446744073709551615, 2]"},
    {"weight a.k [4, 8]", "weight a.k [2147479553, 1]", "this module counts to 2147479552 in one dimension"},
    {"weight a.k [4, 8]", "weight a.k [4, 8] ", "expected"},
    {"weight a.k [4, 8]", "weight  [4, 8]", "a weight has no name"},
    {"weight a.k [4, 8]", "weight a k [4, 8]", "the weight name 'a k' has a space in it"},
    {"weight a.k [4, 8]", "weight a,k [4, 8]", "the weight name 'a,k' has a comma in it"},
    {"weight a.k [4, 8]", "weight a\x01k [4, 8]", "the weight name 'a?k' has a control character in it"},
    {"weight a.k [4, 8]", "weight a\tk [4, 8]", "the weight name 'a?k' has a control character in it"},
    {"weight a.k [4, 8]", "weight a\xC3k [4, 8]", "a weight's name is not UTF-8"},
    {"weight a.kb [4]\n", "weight a.kb [4]\nweight a.kb [4]\n", "the weight 'a.kb' is out of order or listed twice"},
    {"weight a.k [4, 8]\nweight a.kb [4]\n", "weight a.kb [4]\nweight a.k [4, 8]\n", "the weight 'a.k' is out of order"},
    {"weight a.kb [4]\n", "", "the key bias 'a.kb' is not among the plan's weights"},
    {"weight tok [7, 8]\n", "weight tok [7, 8]\nweight zz [1]\n", "it lists the weight 'zz', which no operation uses"},
    {"weight tok [7, 8]\n", "weight tok [7, 8]\nv10 [7] = relu(v9)\n", "line 12: it is a weight's, and an operation's line comes after it"},
};

std::string Damaged(const Damage& damage) {
    std::string plan = kFullPlan;
    const size_t at = plan.find(damage.from);
    if (at == std::string::npos) return {};
    return plan.replace(at, std::string(damage.from).size(), damage.to);
}

Said Sizes(const ModuleFile& file, const std::string& plan, const cyxwiz_text_runtime_options& options, cyxwiz_text_runtime_sizes& sizes) {
    sizes = {};
    sizes.struct_bytes = sizeof(sizes);
    char words[kWords] = {};
    const int status = file.sizes_get(plan.data(), plan.size(), &options, &sizes, words, sizeof(words));
    return {status, words};
}

std::string OneWeight(const std::string& vocabulary, const std::string& width) {
    return "text plan 1: vocabulary " + vocabulary + ", scores v0 of " + width + ", longest text any, caches 0\nv0 [" + width +
           "] = tokens t, " + vocabulary + " rows\nweight t [" + vocabulary + ", " + width + "]\n";
}

// `count` attentions no score needs, each with four tables of 16 TB, the largest
// a plan may have, beside a small table and map the scores do need.
std::string LargeTables(int count) {
    const std::string attentions = std::to_string(count);
    std::string lines = "text plan 1: vocabulary 2, scores v1 of 2, longest text any, caches " + attentions +
                        "\nv0 [2097152] = tokens t, 2 rows\nv1 [2] = linear(v0) out\n";
    std::string weights;
    lines.reserve(static_cast<size_t>(count) * 320);
    weights.reserve(static_cast<size_t>(count) * 160);
    for (int i = 0; i < count; ++i) {
        const std::string name = "a" + std::to_string(1000000 + i);
        lines += "v" + std::to_string(i + 2) + " [2097152] = attention(v0) cache " + std::to_string(i) +
                 ", heads 1, key heads 1, head width 2097152, scale 1, q " + name + ".q, k " + name + ".k, v " + name + ".v, out " + name +
                 ".o\n";
        for (const char* one : {".k", ".o", ".q", ".v"}) weights += "weight " + name + one + " [2097152, 2097152]\n";
    }
    return lines + weights + "weight out [2, 2097152]\nweight t [2, 2097152]\n";
}

// `count` attentions one after the other, all of whose maps are the same table.
std::string Chain(int count, int width, int heads, const std::string& more) {
    const std::string w = std::to_string(width);
    std::string lines = "text plan 1: vocabulary 1, scores v" + std::to_string(count) + " of " + w + ", longest text any, caches " +
                        std::to_string(count) + "\nv0 [" + w + "] = tokens t, 1 rows\n";
    for (int i = 0; i < count; ++i)
        lines += "v" + std::to_string(i + 1) + " [" + w + "] = attention(v" + std::to_string(i) + ") cache " + std::to_string(i) + ", heads " +
                 std::to_string(heads) + ", key heads " + std::to_string(heads) + ", head width " + std::to_string(width / heads) +
                 ", scale 1, q m, k m, v m, out m" + more + ", window " + std::to_string(i + 1) + "\n";
    return lines + "weight m [" + w + ", " + w + "]\nweight t [1, " + w + "]\n";
}

}  // namespace

void TestDamagedPlans(const ModuleFile& file) {
    cyxwiz_text_runtime_sizes sizes = {};
    for (const std::string& plan : {kFullPlan, kSmallPlan}) {
        const Said said = Sizes(file, plan, Options(4), sizes);
        CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK && said.words.empty(), said.words);
    }
    for (const Damage& damage : kDamages) {
        const std::string plan = Damaged(damage);
        const std::string what = std::string("'") + damage.from + "' to '" + damage.to + "'";
        if (!CHECK_SAYING(!plan.empty() && plan != kFullPlan, what)) continue;
        const Said said = Sizes(file, plan, Options(4), sizes);
        CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_REFUSED, what);
        CHECK_SAYING(said.words.find(damage.reason) != std::string::npos, what + " says: " + said.words);
        CHECK_SAYING(said.words.find("The model's plan cannot be run: ") == 0, said.words);
        Model model(file);
        CHECK(model.Create(plan, Options(4)).words == said.words);
    }
    std::printf("%zu damaged plans\n", sizeof(kDamages) / sizeof(kDamages[0]));

    // Cut anywhere, or with any one character changed, a plan is refused or
    // read as another plan, which is then computed; it never ends the program
    for (size_t bytes = 0; bytes < kFullPlan.size(); ++bytes)
        CHECK(Sizes(file, kFullPlan.substr(0, bytes), Options(4), sizes).status == CYXWIZ_TEXT_RUNTIME_REFUSED);
    int computed = 0;
    for (size_t at = 0; at < kFullPlan.size(); ++at)
        for (const char c : {'\0', '\n', ' ', ',', '-', '0', '1', '2', '4', '9', 'e', 'v', '[', '\xFF'}) {
            std::string plan = kFullPlan;
            plan[at] = c;
            const int status = Sizes(file, plan, Options(4, 3), sizes).status;
            CHECK(status == CYXWIZ_TEXT_RUNTIME_REFUSED || status == CYXWIZ_TEXT_RUNTIME_OK);
            if (status != CYXWIZ_TEXT_RUNTIME_OK || plan == kFullPlan) continue;
            const cyxwiz::text_runtime::Plan read = cyxwiz::text_runtime::ReadPlan(plan);
            Model model(file);
            if (!model.Start(plan, FillWeights(read, at, {}, {0.0, 0.5}), Options(4, 3, 1))) continue;
            std::vector<float> scores;
            const int next = model.Next({0, 3, 1, 2}, 0, scores).status;
            CHECK(next == CYXWIZ_TEXT_RUNTIME_OK || next == CYXWIZ_TEXT_RUNTIME_FAILED);
            ++computed;
        }
    std::printf("%d plans with one character changed were still plans, and were computed\n", computed);
}

void TestNumbersInPlans(const ModuleFile& file) {
    // Every float comes back as the one it was written from
    const float floats[] = {1.0f,        0.1f,         9.99999975e-06f, 3.40282347e+38f, 1.17549435e-38f, 1.40129846e-45f,
                            16777216.0f, 0.707106769f, 1.5e-3f,         123456.789f};
    for (const float wanted : floats) {
        char number[64];
        std::snprintf(number, sizeof(number), "%.9g", static_cast<double>(wanted));
        for (const char* sign : {"", "-"}) {
            std::string plan = kFullPlan;
            const std::string alpha = std::string(sign) + number;
            plan.replace(plan.find("elu(v6, 0.5)"), 12, "elu(v6, " + alpha + ")");
            const float read = cyxwiz::text_runtime::ReadPlan(plan).ops[7].alpha;
            CHECK_SAYING(read == (*sign == '-' ? -wanted : wanted), alpha + " was read as " + std::to_string(read));
        }
    }
    float walk = 1.3e-38f;
    while (walk < 1e38f) {
        char number[64];
        std::snprintf(number, sizeof(number), "%.9g", static_cast<double>(walk));
        std::string plan = kFullPlan;
        plan.replace(plan.find("elu(v6, 0.5)"), 12, "elu(v6, " + std::string(number) + ")");
        CHECK(cyxwiz::text_runtime::ReadPlan(plan).ops[7].alpha == walk);
        walk *= 1.37f;
    }

    // Tables no memory holds: told in numbers, and create fails with them
    cyxwiz_text_runtime_sizes sizes = {};
    const std::string large = OneWeight("2000000", "2000000");
    Said said = Sizes(file, large, Options(4), sizes);
    CHECK_SAYING(Counted(said), said.words);
    if (!g_target.card) CHECK(sizes.weights_bytes == 16000000000000ull);
    Model model(file);
    said = model.Create(large, Options(4));
    CHECK(said.status == (g_target.card ? CYXWIZ_TEXT_RUNTIME_REFUSED : CYXWIZ_TEXT_RUNTIME_FAILED));
    CHECK_SAYING(said.words.find("16000000000000 bytes") != std::string::npos &&
                     said.words.find(g_target.card ? "in one piece" : "this computer has") != std::string::npos,
                 said.words);
    std::printf("too large: %s\n", said.words.c_str());
    // Tables whose bytes are not counted at all
    said = Sizes(file, OneWeight("2147479552", "2147479552"), Options(4), sizes);
    CHECK(said.status == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK_SAYING(said.words.find("2147479552 by 2147479552") != std::string::npos, said.words);
    // A cache no memory holds: 16 million positions of a small model
    std::string far = kFullPlan;
    far.replace(far.find("longest text 16"), 15, "longest text any");
    far.replace(far.find("v0 + position rows pos, 16 rows"), 31, "v0 + row 1 of pos");
    said = Sizes(file, far, Options(1u << 24, 16), sizes);
    CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK || (g_target.card && Counted(said)), said.words);
    // Two caches of keys and values, [4 + 4] and [8 + 8] numbers a position
    if (said.status == CYXWIZ_TEXT_RUNTIME_OK) CHECK(sizes.cache_bytes == (uint64_t{1} << 24) * (8 + 16) * 4);
    // Heads by tokens beyond 32 bits
    const std::string many_heads =
        "text plan 1: vocabulary 1, scores v1 of 1048576, longest text any, caches 1\nv0 [1048576] = tokens t, 1 rows\n"
        "v1 [1048576] = attention(v0) cache 0, heads 1048576, key heads 1, head width 1, scale 1, q q, k k, v k, out q\n"
        "weight k [1, 1048576]\nweight q [1048576, 1048576]\nweight t [1, 1048576]\n";
    said = Sizes(file, many_heads, Options(4096, 4096), sizes);
    CHECK(said.status == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK_SAYING(said.words.find("its value for a part of 4096 tokens would be 1048576 by 4096 numbers") != std::string::npos, said.words);

    // More operations than one graph holds: refused, and soon
    std::string longest = "text plan 1: vocabulary 1, scores v100000 of 1, longest text any, caches 0\nv0 [1] = tokens t, 1 rows\n";
    for (int i = 1; i <= 100000; ++i) longest += "v" + std::to_string(i) + " [1] = relu(v" + std::to_string(i - 1) + ")\n";
    longest += "weight t [1, 1]\n";
    said = Sizes(file, longest, Options(4), sizes);
    CHECK(said.status == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK_SAYING(said.words.find("too many operations for one graph") != std::string::npos, said.words);
    // Long, but not too long: computed one after the other, not one inside the other
    std::string deep = "text plan 1: vocabulary 1, scores v20000 of 1, longest text any, caches 0\nv0 [1] = tokens t, 1 rows\n";
    for (int i = 1; i <= 20000; ++i) deep += "v" + std::to_string(i) + " [1] = v" + std::to_string(i - 1) + " + v0\n";
    deep += "weight t [1, 1]\n";
    Model deep_model(file);
    if (deep_model.Start(deep, {{"t", {0.25f}}}, Options(2))) {
        std::vector<float> scores;
        said = deep_model.Next({0, 0}, 0, scores);
        CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, said.words);
        CHECK(scores[0] == 20001.0f * 0.25f);
    }
    // Hundreds of values waiting at once, of many sizes, given back in every order
    std::string wide = "text plan 1: vocabulary 1, scores v1999 of 1, longest text any, caches 0\nv0 [1] = tokens t, 1 rows\n";
    int next = 1;
    for (int i = 0; i < 666; ++i, ++next)
        wide +=
            "v" + std::to_string(next) + " [" + std::to_string(i % 97 + 1) + "] = linear(v0) w" + std::to_string(1000 + i % 97 + 1) + "\n";
    for (int i = 0; i < 666; ++i, ++next)
        wide += "v" + std::to_string(next) + " [1] = linear(v" + std::to_string((i * 251) % 666 + 1) + ") x" +
                std::to_string(1000 + ((i * 251) % 666) % 97 + 1) + "\n";
    wide += "v" + std::to_string(next) + " [1] = v667 + v668\n";
    ++next;
    for (int i = 2; i < 666; ++i, ++next)
        wide += "v" + std::to_string(next) + " [1] = v" + std::to_string(next - 1) + " + v" + std::to_string(667 + i) + "\n";
    wide += "v" + std::to_string(next) + " [1] = v" + std::to_string(next - 1) + " + v0\n";
    wide.replace(wide.find("v1999"), 5, "v" + std::to_string(next));
    wide += "weight t [1, 1]\n";
    Weights ones = {{"t", {1.0f}}};
    for (int i = 1; i <= 97; ++i) {
        const std::string name = "w" + std::to_string(1000 + i);
        wide += "weight " + name + " [" + std::to_string(i) + ", 1]\n";
        ones[name] = std::vector<float>(static_cast<size_t>(i), 1.0f);
    }
    for (int i = 1; i <= 97; ++i) {
        const std::string name = "x" + std::to_string(1000 + i);
        wide += "weight " + name + " [1, " + std::to_string(i) + "]\n";
        ones[name] = std::vector<float>(static_cast<size_t>(i), 1.0f);
    }
    Model wide_model(file);
    if (wide_model.Start(wide, ones, Options(2))) {
        double sum = 1.0;
        for (int i = 0; i < 666; ++i) sum += i % 97 + 1;
        std::vector<float> scores;
        said = wide_model.Next({0}, 0, scores);
        CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, said.words);
        CHECK(static_cast<double>(scores[0]) == sum);
    }
}

void TestSmallNumbersInPlans(const ModuleFile& file) {
    // A number too small for a 32-bit float is refused wherever one stands, and never read as 0. The smallest
    // there is, and a 0 that is written as one, are read
    struct Place {
        const char* from;
        const char* before;
        const char* after;
    };
    const Place places[] = {
        {"eps 9.99999975e-06", "eps ", ""},
        {"scale 0.707106769", "scale ", ""},
        {"eps 9.99999997e-07", "eps ", ""},
        {"base 10000", "base ", ""},
        {"soft cap 50", "soft cap ", ""},
        {"slopes 0.5", "slopes ", ""},
        {"elu(v6, 0.5)", "elu(v6, ", ")"},
    };
    cyxwiz_text_runtime_sizes sizes = {};
    for (const Place& place : places)
        for (const char* number : {"1e-46", "7e-46", "0.00000000001e-40", "9.99999999e-99", "-1e-46"}) {
            std::string plan = kFullPlan;
            plan.replace(plan.find(place.from), std::strlen(place.from), std::string(place.before) + number + place.after);
            const Said said = Sizes(file, plan, Options(4), sizes);
            CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_REFUSED, std::string(place.before) + number);
            CHECK_SAYING(said.words.find("is not 0 and below the smallest 32-bit float") != std::string::npos, said.words);
        }
    for (const char* number : {"1.40129846e-45", "-1.40129846e-45", "8e-46", "0", "-0", "0.0", "0e-99", "0.000e+10"}) {
        std::string plan = kFullPlan;
        plan.replace(plan.find("elu(v6, 0.5)"), 12, "elu(v6, " + std::string(number) + ")");
        const Said said = Sizes(file, plan, Options(4), sizes);
        CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, std::string(number) + ": " + said.words);
    }
}

void TestSizesTogether(const ModuleFile& file) {
    cyxwiz_text_runtime_sizes sizes = {};
    const auto refused = [&](const std::string& plan, const cyxwiz_text_runtime_options& options, const std::vector<const char*>& reasons) {
        const Said said = Sizes(file, plan, options, sizes);
        CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_REFUSED,
                     std::string(reasons[0]) + ": " + std::to_string(sizes.weights_bytes) + " bytes of weights, " +
                         std::to_string(sizes.cache_bytes) + " of cache, " + std::to_string(sizes.working_bytes) + " to work in");
        for (const char* reason : reasons) CHECK_SAYING(said.words.find(reason) != std::string::npos, said.words);
        Model model(file);
        CHECK(model.Create(plan, options).words == said.words);
        CHECK(model.Raw() == nullptr);
    };

    // Every table may be counted, and all of them together may not. Tables no score needs count too: they are given and held
    const std::string above = " would take more than the 64.00 TB (70368744177664 bytes) this module counts in all";
    refused(LargeTables(1), Options(4), {("its weights" + above).c_str()});
    // So many that their bytes in 64 bits come round to nothing: 2^20 tables of 2^44 bytes
    const auto start = std::chrono::steady_clock::now();
    const std::string round = LargeTables(1 << 18);
    refused(round, Options(4), {("its weights" + above).c_str()});
    std::printf("tables whose bytes come round to 0 in 64 bits: a plan of %zu bytes, %.1f s\n", round.size(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());

    // Keys and values of 16 TB each: one attention's may be counted, two attentions' with the weights may not
    CHECK(Counted(Sizes(file, Chain(1, 1 << 18, 1, ""), Options(1u << 24, 16), sizes)));
    if (!g_target.card) CHECK(sizes.cache_bytes == uint64_t{1} << 45);
    refused(Chain(2, 1 << 18, 1, ""), Options(1u << 24, 16), {("its weights and the text it holds" + above).c_str()});

    // And what it works in: for each window another table of 16 TB, a number for every head, token and key
    std::string slopes = ", distance slopes";
    for (int head = 0; head < 16; ++head) slopes += " 1";
    const std::string windows = Chain(6, 16, 16, slopes);
    if (!g_target.card)
        refused(windows, Options(1u << 24, 1u << 14), {("its weights, the text it holds and the space to work in" + above).c_str()});
    else
        CHECK(Counted(Sizes(file, windows, Options(1u << 24, 1u << 14), sizes)));

    // The numbers of one part's value, which the library underneath counts in 32 bits. As written, the value of
    // 4194304 numbers is read by an attention, so it is made for every token of a part
    const std::string wide =
        "text plan 1: vocabulary 1, scores v3 of 1, longest text any, caches 1\nv0 [1] = tokens t, 1 rows\nv1 [4194304] = linear(v0) up\n"
        "v2 [1] = linear(v1) down\nv3 [1] = attention(v2) cache 0, heads 1, key heads 1, head width 1, scale 1, q t, k t, v t, out t\n"
        "weight down [1, 4194304]\nweight t [1, 1]\nweight up [4194304, 1]\n";
    refused(wide, Options(512, 512), {"operation 1 (line 3): its value for a part of 512 tokens would be 4194304 by 512 numbers",
                                 "more than the 2147479552 this module counts in one value; a smaller longest part may do"});
    const Said one_less = Sizes(file, wide, Options(512, 511), sizes);
    CHECK_SAYING(one_less.status == CYXWIZ_TEXT_RUNTIME_OK || (g_target.card && Counted(one_less)), one_less.words);
    // Only the last token's: one row, however long the part
    std::string last = wide;
    last.replace(last.find("v3 of 1,"), 8, "v1 of 4194304,");
    CHECK(Sizes(file, last, Options(512), sizes).status == CYXWIZ_TEXT_RUNTIME_OK);
    // The keys of a part are written for every token, also where only the last one is asked for
    const std::string keys = Chain(1, 1 << 17, 2, "");
    refused(keys, Options(1u << 14, 1u << 14), {"operation 0 (line 2): its value for a part of 16384 tokens would be 131072 by 16384 numbers"});
    CHECK(Counted(Sizes(file, keys, Options(1u << 14, (1u << 14) - 1), sizes)));
}

void TestOptions(const ModuleFile& file) {
    cyxwiz_text_runtime_sizes sizes = {};
    const auto refused = [&](const cyxwiz_text_runtime_options& options, const char* reason) {
        const Said said = Sizes(file, kFullPlan, options, sizes);
        CHECK(said.status == CYXWIZ_TEXT_RUNTIME_REFUSED);
        CHECK_SAYING(said.words.find(reason) != std::string::npos, said.words);
        Model model(file);
        CHECK(model.Create(kFullPlan, options).words == said.words);
    };
    refused(Options(0), "at least one is needed");
    refused(Options(17), "the model's position tables reach 16");
    refused(Options(UINT64_MAX), "the model's position tables reach 16");
    refused(Options(4, 0, 513), "at most 512 can compute");
    cyxwiz_text_runtime_options options = Options(4);
    options.device = g_target.card ? file.device_count() : 1;
    refused(options, g_target.card ? "no graphics card " : "no device 1");
    options.device = UINT32_MAX;
    refused(options, g_target.card ? "no graphics card 4294967295" : "no device 4294967295");
    options = Options(4);
    options.struct_bytes = 0;
    refused(options, "struct_bytes is not set");
    options.struct_bytes = 16;  // ends before the positions
    refused(options, "at least one is needed");
    std::string far = kSmallPlan;
    far.replace(far.find("longest text 32"), 15, "longest text any");
    far.replace(far.find("v0 + sine positions, up to 32"), 29, "relu(v0)");
    CHECK(Sizes(file, far, Options((1u << 24) + 1), sizes).words.find("holds at most 16777216") != std::string::npos);
    CHECK(Sizes(file, far, Options(UINT64_MAX), sizes).status == CYXWIZ_TEXT_RUNTIME_REFUSED);

    // An older caller's structure without `longest_part`: the module chooses
    options = Options(16, 3);
    options.struct_bytes = 24;
    Model model(file);
    CHECK(model.Create(kFullPlan, options).status == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(model.Facts().longest_part == 16);
    // 0 threads: as many as the processor has cores
    CHECK(model.Create(kFullPlan, Options(16, 0, 0)).status == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(g_target.card ? model.Facts().threads == 0 : model.Facts().threads >= 1);
    std::printf("threads the module chooses: %u\n", model.Facts().threads);
    CHECK(model.Create(kFullPlan, Options(16, 1000)).status == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(model.Facts().longest_part == 16);
}
