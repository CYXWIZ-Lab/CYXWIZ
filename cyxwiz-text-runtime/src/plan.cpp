// Reads a plan's text, version 1.
//
// The grammar. The text is UTF-8; every line ends with one LF, the last one
// too; there is no empty line, no comment and no space that is not written
// here. [ ... ] is a part that may be missing, | a choice. A line that starts
// with '[' or holds '[...]' after a value or a weight's name means the
// character itself.
//
//   text      = header, operation lines, weight lines
//   header    = text plan 1: vocabulary <size>, scores <value> of <size>, longest text <size>|any, caches <size>
//   operation = <value> '['<size>']' = <what>          the value's number is the operation's place, from 0
//   what      = tokens <name>, <size> rows [, zeros for token <size>]
//             | <value> + position rows <name>, <size> rows
//             | <value> + sine positions, up to <size>
//             | <value> + row <size> of <name>
//             | layer norm(<value>) eps <float> [ gain <name>] [ shift <name>]
//             | rms norm(<value>) eps <float> [ gain <name>] [ shift <name>]
//             | linear(<value>) <name> [ bias <name>]
//             | leaky_relu(<value>, <float>) | elu(<value>, <float>)
//             | <activation>(<value>)
//             | <value> + <value>
//             | <value> * <value>
//             | attention(<value>) cache <size>, heads <size>, key heads <size>, head width <size>, scale <float>
//               , q <name>[ bias <name>], k <name>[ bias <name>], v <name>[ bias <name>], out <name>[ bias <name>]
//               [, gains <name> <name> eps <float>] [, rotary <size> base <float>] [, soft cap <float>]
//               [, distance slopes <float> <float> ...] [, window <size>]
//   weight    = weight <name> '['<size>']' | weight <name> '['<size>, <size>']'
//                                                       every weight once, in the order of their names' bytes
//   value     = v<size>
//   activation = relu | sigmoid | tanh | gelu_tanh | gelu | silu | mish | hard_swish | selu | squared_relu
//              | hard_sigmoid | relu6
//   size      = 0 | a digit 1-9 and digits, below 2^64
//   float     = [-] digits [.digits] [e+digits | e-digits], at most 17 digits before the exponent, two in it;
//               a 32-bit float: one above the largest, and one other than 0 that would be read as 0, are refused
//   name      = one or more characters, none of them a space, a comma or a control character
//
// A part that is off is not written: a number that means "not done" (a soft
// cap, a window or a rotary width of 0) is refused where it is written.

#include "plan.h"

#include "words.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <limits>

namespace cyxwiz::text_runtime {

namespace {

constexpr size_t kMostOps = 1'000'000;
constexpr size_t kLongestQuote = 80;

struct NamedActivation {
    std::string_view name;
    Activation activation;
};

constexpr NamedActivation kActivations[] = {
    {"relu", Activation::Relu},
    {"sigmoid", Activation::Sigmoid},
    {"tanh", Activation::Tanh},
    {"leaky_relu", Activation::LeakyRelu},
    {"elu", Activation::Elu},
    {"gelu_tanh", Activation::GeluTanh},
    {"gelu", Activation::Gelu},
    {"silu", Activation::Silu},
    {"mish", Activation::Mish},
    {"hard_swish", Activation::HardSwish},
    {"selu", Activation::Selu},
    {"squared_relu", Activation::SquaredRelu},
    {"hard_sigmoid", Activation::HardSigmoid},
    {"relu6", Activation::Relu6},
};

bool IsDigit(char c) { return c >= '0' && c <= '9'; }

bool IsControl(char c) { return static_cast<unsigned char>(c) < 0x20 || c == 0x7F; }

// `a * b`, or false when it does not fit 64 bits.
bool Product(uint64_t a, uint64_t b, uint64_t& product) {
    if (b != 0 && a > (std::numeric_limits<uint64_t>::max)() / b) return false;
    product = a * b;
    return true;
}

std::string FloatText(float value) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.9g", static_cast<double>(value));
    return text;
}

// Text that may hold anything, for a message.
std::string Shown(std::string_view text) {
    std::string shown;
    if (!IsUtf8(text)) return "text that is not UTF-8";
    size_t end = (std::min)(text.size(), kLongestQuote);
    while (end < text.size() && end > 0 && (static_cast<unsigned char>(text[end]) & 0xC0u) == 0x80u) --end;
    for (const char c : text.substr(0, end)) shown += IsControl(c) ? '?' : c;
    return "'" + shown + (end < text.size() ? "...'" : "'");
}

// Reads one line from the left. Every function either takes exactly what it
// says or throws with the place and what stands there.
class LineReader {
public:
    explicit LineReader(std::string_view line) : line_(line) {}

    bool AtEnd() const { return at_ == line_.size(); }
    std::string_view Rest() const { return line_.substr(at_); }

    bool Take(std::string_view word) {
        if (Rest().substr(0, word.size()) != word) return false;
        at_ += word.size();
        return true;
    }

    void Expect(std::string_view word) {
        if (!Take(word)) Wrong("'" + std::string(word) + "'");
    }

    void End() {
        if (!AtEnd()) Wrong("the end of the line");
    }

    uint64_t Size(const char* what) {
        const std::string_view rest = Rest();
        size_t digits = 0;
        uint64_t value = 0;
        while (digits < rest.size() && IsDigit(rest[digits])) {
            const auto digit = static_cast<uint64_t>(rest[digits] - '0');
            if (value > ((std::numeric_limits<uint64_t>::max)() - digit) / 10)
                throw Refused(std::string(what) + " is a number above the largest 64-bit one");
            value = value * 10 + digit;
            ++digits;
        }
        if (digits == 0) Wrong(std::string(what) + ", a whole number");
        if (digits > 1 && rest[0] == '0') throw Refused(std::string(what) + " is written with a zero in front");
        at_ += digits;
        return value;
    }

    float Float(const char* what) {
        const std::string_view rest = Rest();
        size_t at = 0;
        const bool negative = at < rest.size() && rest[at] == '-';
        if (negative) ++at;
        // At most 17 digits: they fit 64 bits
        uint64_t digits = 0;
        int count = 0;
        int exponent = 0;
        const auto take_digits = [&](bool fraction) {
            const size_t start = at;
            for (; at < rest.size() && IsDigit(rest[at]); ++at) {
                if (++count > 17) throw Refused(std::string(what) + " is written with more digits than a 32-bit float has");
                digits = digits * 10 + static_cast<uint64_t>(rest[at] - '0');
                if (fraction) --exponent;
            }
            if (at == start) Wrong(std::string(what) + ", a number");
        };
        take_digits(false);
        if (at < rest.size() && rest[at] == '.') {
            ++at;
            take_digits(true);
        }
        if (at < rest.size() && rest[at] == 'e') {
            ++at;
            if (at == rest.size() || (rest[at] != '+' && rest[at] != '-')) Wrong(std::string(what) + ", a number");
            const bool below = rest[at++] == '-';
            const size_t start = at;
            int power = 0;
            for (; at < rest.size() && IsDigit(rest[at]) && at - start < 2; ++at) power = power * 10 + (rest[at] - '0');
            if (at == start || (at < rest.size() && IsDigit(rest[at])))
                throw Refused(std::string(what) + " has an exponent no 32-bit float has");
            exponent += below ? -power : power;
        }
        // The nine digits a float is written with stay far from the middle
        // between two floats, so an error of a few last places of a double
        // cannot give the neighbour. No function that follows the system's
        // language for the decimal point is used.
        double value = static_cast<double>(digits);
        for (int power = exponent; power != 0;) {
            const int step = (std::min)(std::abs(power), 22);  // powers of ten up to 22 are exact
            double scale = 1.0;
            for (int i = 0; i < step; ++i) scale *= 10.0;
            value = power > 0 ? value * scale : value / scale;
            power += power > 0 ? -step : step;
        }
        if (at < rest.size() && rest[at] != ' ' && rest[at] != ',' && rest[at] != ')') Wrong(std::string(what) + ", a number");
        // The largest float written with nine digits is a little above it: up
        // to half a step more still means that float
        constexpr double kLargest = static_cast<double>((std::numeric_limits<float>::max)());
        constexpr double kHalfStep = 1.0141204801825835e31;  // 2^103
        if (value >= kLargest + kHalfStep) throw Refused(std::string(what) + " is above the largest 32-bit float");
        value = (std::min)(value, kLargest);
        const auto number = static_cast<float>(value);
        // A slope or an alpha of 0 means something else than a very small one
        if (digits != 0 && number == 0.0f) throw Refused(std::string(what) + " is not 0 and below the smallest 32-bit float");
        at_ += at;
        return negative ? -number : number;
    }

    std::string_view Name(const char* what) {
        const std::string_view rest = Rest();
        size_t end = 0;
        while (end < rest.size() && rest[end] != ' ' && rest[end] != ',') ++end;
        if (end == 0) Wrong(std::string(what) + ", a weight's name");
        at_ += end;
        return rest.substr(0, end);
    }

    int Value(const char* what) {
        if (AtEnd() || Rest()[0] != 'v') Wrong(std::string(what) + ", a value as 'v0'");
        ++at_;
        const uint64_t value = Size(what);
        if (value >= kMostOps) throw Refused(std::string(what) + " is value " + std::to_string(value) + ", which is not there");
        return static_cast<int>(value);
    }

private:
    [[noreturn]] void Wrong(const std::string& wanted) const {
        throw Refused("expected " + wanted + " at character " + std::to_string(at_ + 1) + ", found " +
                      (AtEnd() ? "the end of the line" : Shown(Rest())));
    }

    std::string_view line_;
    size_t at_ = 0;
};

class PlanReader {
public:
    explicit PlanReader(std::string_view text) : text_(text) {}

    Plan Read() {
        SplitLines();
        // Weight lines first: a name that breaks the lines it stands in is told as that, not as a broken operation
        size_t weight_lines = lines_.size();
        while (weight_lines > 1 && lines_[weight_lines - 1].substr(0, 7) == "weight ") --weight_lines;
        ReadHeader();
        for (size_t line = weight_lines; line < lines_.size(); ++line) At(line, [&] { ReadWeight(lines_[line]); });
        for (size_t line = 1; line < weight_lines; ++line)
            if (lines_[line].substr(0, 7) == "weight ")
                throw Refused("line " + std::to_string(line + 1) + ": it is a weight's, and an operation's line comes after it");
        const size_t ops = weight_lines - 1;
        if (ops == 0) throw Refused("it has no operation");
        if (ops > kMostOps) throw Refused("it has more than " + std::to_string(kMostOps) + " operations");
        if (plan_.vocabulary == 0) throw Refused("its vocabulary is empty");
        if (plan_.caches > ops)
            throw Refused("it has " + std::to_string(plan_.caches) + " caches for " + std::to_string(ops) + " operations");
        used_.assign(plan_.weights.size(), false);
        cache_used_.assign(static_cast<size_t>(plan_.caches), false);
        plan_.ops.reserve(ops);
        for (size_t i = 0; i < ops; ++i) At(i + 1, [&] { ReadOp(lines_[i + 1]); });
        CheckWhole();
        return std::move(plan_);
    }

private:
    std::string_view text_;
    std::vector<std::string_view> lines_;
    Plan plan_;
    std::vector<bool> used_;
    std::vector<bool> cache_used_;
    uint64_t longest_ = 0;

    // Runs `read` and puts the line in front of what it refuses.
    template <typename Read>
    void At(size_t line, const Read& read) const {
        try {
            read();
        } catch (const Refused& refused) {
            const bool op = line >= 1 && lines_[line].substr(0, 7) != "weight ";
            throw Refused((op ? OpName(line - 1) : "line " + std::to_string(line + 1)) + ": " + refused.what());
        }
    }

    void SplitLines() {
        if (text_.empty()) throw Refused("it is empty");
        size_t start = 0;
        while (start < text_.size()) {
            const size_t end = text_.find('\n', start);
            if (end == std::string_view::npos)
                throw Refused("line " + std::to_string(lines_.size() + 1) + ": the text ends in the middle of a line");
            lines_.push_back(text_.substr(start, end - start));
            start = end + 1;
        }
        for (size_t line = 0; line < lines_.size(); ++line) {
            const std::string_view read = lines_[line];
            if (read.empty()) throw Refused("line " + std::to_string(line + 1) + ": it is empty");
            // A weight's line is looked at with its name in view
            if (read.substr(0, 7) == "weight ") continue;
            for (size_t i = 0; i < read.size(); ++i)
                if (IsControl(read[i]))
                    throw Refused("line " + std::to_string(line + 1) + ": it has a control character (" +
                                  std::to_string(static_cast<int>(static_cast<unsigned char>(read[i]))) + ") at character " +
                                  std::to_string(i + 1));
        }
    }

    void ReadHeader() {
        At(0, [&] {
            LineReader line(lines_[0]);
            line.Expect("text plan ");
            const uint64_t version = line.Size("the version");
            // The rest of another version's first line may differ: said before it is read
            if (version != kPlanVersion)
                throw Refused("it is version " + std::to_string(version) + ", and this module reads version " +
                              std::to_string(kPlanVersion));
            line.Expect(": vocabulary ");
            plan_.vocabulary = line.Size("the vocabulary");
            line.Expect(", scores ");
            plan_.scores = line.Value("the scores");
            line.Expect(" of ");
            plan_.score_width = line.Size("the score width");
            line.Expect(", longest text ");
            if (!line.Take("any")) {
                plan_.longest_text = line.Size("the longest text");
                if (plan_.longest_text == 0) throw Refused("its longest text is 0; a plan without a limit says 'any'");
            }
            line.Expect(", caches ");
            plan_.caches = line.Size("the caches");
            line.End();
        });
    }

    void ReadWeight(std::string_view text) {
        const std::string_view rest = text.substr(7);
        const size_t bracket = rest.rfind(" [");
        const std::string_view name = rest.substr(0, bracket == std::string_view::npos ? rest.size() : bracket);
        if (name.empty()) throw Refused("a weight has no name");
        for (const char c : name) {
            const char* what = IsControl(c) ? "a control character" : c == ' ' ? "a space" : c == ',' ? "a comma" : nullptr;
            if (what != nullptr)
                throw Refused("the weight name " + Quoted(name) + " has " + what + " in it, which a plan's text cannot say");
        }
        if (!IsUtf8(name)) throw Refused("a weight's name is not UTF-8");
        LineReader line(rest.substr(name.size()));
        Weight weight;
        weight.name = std::string(name);
        line.Expect(" [");
        weight.shape.push_back(line.Size("the shape"));
        if (line.Take(", ")) weight.shape.push_back(line.Size("the shape"));
        line.Expect("]");
        line.End();

        uint64_t numbers = 1;
        for (const uint64_t dimension : weight.shape) {
            if (dimension == 0 || !Product(numbers, dimension, numbers))
                throw Refused("the weight " + Quoted(name) + " has the shape " + ShapeText(weight.shape));
            if (dimension > kMostInOneCount)
                throw Refused("the weight " + Quoted(name) + " has the shape " + ShapeText(weight.shape) +
                              "; this module counts to " + std::to_string(kMostInOneCount) + " in one dimension");
        }
        if (!plan_.weights.empty() && !(plan_.weights.back().name < weight.name))
            throw Refused("the weight " + Quoted(name) + " is out of order or listed twice");
        plan_.weights.push_back(std::move(weight));
    }

    // The weight of this name, which must have this shape.
    int Weighed(const char* what, std::string_view name, const std::vector<uint64_t>& shape) {
        const int found = plan_.FindWeight(name);
        if (found == kNoWeight) throw Refused(std::string(what) + " " + Quoted(name) + " is not among the plan's weights");
        const std::vector<uint64_t>& listed = plan_.weights[static_cast<size_t>(found)].shape;
        if (listed != shape)
            throw Refused(std::string(what) + " " + Quoted(name) + " is " + ShapeText(listed) + " and must be " + ShapeText(shape));
        used_[static_cast<size_t>(found)] = true;
        return found;
    }

    // The width of a value an operation reads.
    uint64_t WidthOf(int value) const {
        if (static_cast<size_t>(value) >= plan_.ops.size())
            throw Refused("it reads value " + std::to_string(value) + ", which is not made before it");
        return plan_.ops[static_cast<size_t>(value)].width;
    }

    void SameWidth(const Op& op) const {
        const uint64_t in = WidthOf(op.a);
        if (in != op.width)
            throw Refused("it makes " + std::to_string(op.width) + " numbers from " + std::to_string(in));
    }

    void ReadOp(std::string_view text) {
        LineReader line(text);
        Op op;
        const int out = line.Value("the value it makes");
        if (static_cast<size_t>(out) != plan_.ops.size()) throw Refused("it makes value " + std::to_string(out));
        line.Expect(" [");
        op.width = line.Size("its width");
        if (op.width == 0) throw Refused("it makes a value without width");
        if (op.width > kMostInOneCount)
            throw Refused("it makes a value " + std::to_string(op.width) + " wide; this module counts to " +
                          std::to_string(kMostInOneCount) + " in one dimension");
        line.Expect("] = ");
        const bool tokens = line.Take("tokens ");
        if (tokens != plan_.ops.empty())
            throw Refused(tokens ? "it is a second token table" : "a plan starts with the token table, and this is not one");
        if (tokens) ReadTokens(line, op);
        else if (line.Take("layer norm(")) ReadNorm(line, op, true);
        else if (line.Take("rms norm(")) ReadNorm(line, op, false);
        else if (line.Take("linear(")) ReadLinear(line, op);
        else if (line.Take("attention(")) ReadAttention(line, op);
        else if (line.Rest().size() > 1 && line.Rest()[0] == 'v' && IsDigit(line.Rest()[1])) ReadSum(line, op);
        else ReadActivation(line, op);
        line.End();
        plan_.ops.push_back(std::move(op));
    }

    void ReadTokens(LineReader& line, Op& op) {
        op.kind = Op::Kind::Tokens;
        const std::string_view table = line.Name("the token table");
        line.Expect(", ");
        op.rows = line.Size("the rows");
        line.Expect(" rows");
        if (line.Take(", zeros for token ")) {
            const uint64_t zero_row = line.Size("the token of zeros");
            if (zero_row >= op.rows) throw Refused("it gives zeros for token " + std::to_string(zero_row) + " of " + std::to_string(op.rows));
            op.zero_row = static_cast<int64_t>(zero_row);
        }
        if (op.rows != plan_.vocabulary)
            throw Refused("it has " + std::to_string(op.rows) + " rows for a vocabulary of " + std::to_string(plan_.vocabulary));
        op.weight = Weighed("the token table", table, {op.rows, op.width});
    }

    void Positions(uint64_t rows, uint64_t width) {
        uint64_t numbers = 0;
        if (rows == 0) throw Refused("it has no position");
        if (!Product(rows, width, numbers)) throw Refused("it has more positions than 64 bits can count numbers for");
        longest_ = longest_ == 0 ? rows : (std::min)(longest_, rows);
    }

    // Everything that starts with a value: positions, a row, a sum, a product
    void ReadSum(LineReader& line, Op& op) {
        op.a = line.Value("the first value");
        SameWidth(op);
        if (line.Take(" + position rows ")) {
            op.kind = Op::Kind::AddPositionRows;
            const std::string_view table = line.Name("the position table");
            line.Expect(", ");
            op.rows = line.Size("the rows");
            line.Expect(" rows");
            Positions(op.rows, op.width);
            op.weight = Weighed("the position table", table, {op.rows, op.width});
        } else if (line.Take(" + sine positions, up to ")) {
            op.kind = Op::Kind::AddSinePositions;
            op.rows = line.Size("the positions");
            Positions(op.rows, op.width);
        } else if (line.Take(" + row ")) {
            op.kind = Op::Kind::AddRow;
            op.rows = line.Size("the row");
            line.Expect(" of ");
            const std::string_view table = line.Name("the row table");
            const int found = plan_.FindWeight(table);
            if (found == kNoWeight) throw Refused("the row table " + Quoted(table) + " is not among the plan's weights");
            const std::vector<uint64_t>& shape = plan_.weights[static_cast<size_t>(found)].shape;
            if (shape.size() != 2 || op.rows >= shape[0])
                throw Refused("it adds row " + std::to_string(op.rows) + " of a table that does not have it");
            op.weight = Weighed("the row table", table, {shape[0], op.width});
        } else {
            if (line.Take(" + ")) op.kind = Op::Kind::Add;
            else {
                line.Expect(" * ");
                op.kind = Op::Kind::Multiply;
            }
            op.b = line.Value("the second value");
            if (WidthOf(op.b) != op.width) throw Refused("it joins values of two widths");
        }
    }

    void ReadNorm(LineReader& line, Op& op, bool centered) {
        op.kind = Op::Kind::Norm;
        op.centered = centered;
        op.a = line.Value("the value it reads");
        SameWidth(op);
        line.Expect(") eps ");
        op.eps = line.Float("eps");
        if (!(op.eps > 0.0f)) throw Refused("it normalises with eps " + FloatText(op.eps));
        if (line.Take(" gain ")) op.weight = Weighed("the gain", line.Name("the gain"), {op.width});
        if (line.Take(" shift ")) op.bias = Weighed("the shift", line.Name("the shift"), {op.width});
    }

    void ReadLinear(LineReader& line, Op& op) {
        op.kind = Op::Kind::Linear;
        op.a = line.Value("the value it reads");
        const uint64_t in = WidthOf(op.a);
        line.Expect(") ");
        ReadMap(line, "the weight", "the bias", op.width, in, op.weight, op.bias);
    }

    // "<name>[ bias <name>]" of a linear map
    void ReadMap(LineReader& line, const char* weight_what, const char* bias_what, uint64_t out, uint64_t in, int& weight, int& bias) {
        weight = Weighed(weight_what, line.Name(weight_what), {out, in});
        if (line.Take(" bias ")) bias = Weighed(bias_what, line.Name(bias_what), {out});
    }

    void ReadActivation(LineReader& line, Op& op) {
        op.kind = Op::Kind::Activation;
        const std::string_view rest = line.Rest();
        const std::string_view name = rest.substr(0, (std::min)(rest.find('('), rest.size()));
        const auto* found = std::find_if(std::begin(kActivations), std::end(kActivations),
                                         [&](const NamedActivation& known) { return known.name == name; });
        if (found == std::end(kActivations)) throw Refused("this module does not know the operation " + Shown(name));
        op.activation = found->activation;
        line.Expect(name);
        line.Expect("(");
        op.a = line.Value("the value it reads");
        SameWidth(op);
        if (op.activation == Activation::LeakyRelu || op.activation == Activation::Elu) {
            line.Expect(", ");
            op.alpha = line.Float("its alpha");
        }
        line.Expect(")");
    }

    void ReadAttention(LineReader& line, Op& op) {
        op.kind = Op::Kind::Attention;
        Attention& attention = op.attention;
        op.a = line.Value("the value it reads");
        SameWidth(op);
        line.Expect(") cache ");
        attention.cache = line.Size("its cache");
        line.Expect(", heads ");
        attention.heads = line.Size("its heads");
        line.Expect(", key heads ");
        attention.kv_heads = line.Size("its key heads");
        line.Expect(", head width ");
        attention.head_width = line.Size("its head width");
        line.Expect(", scale ");
        attention.scale = line.Float("its scale");
        if (attention.heads == 0 || attention.kv_heads == 0 || attention.head_width == 0 || op.width % attention.heads != 0 ||
            op.width / attention.heads != attention.head_width || attention.heads % attention.kv_heads != 0)
            throw Refused(std::to_string(attention.heads) + " heads of " + std::to_string(attention.head_width) + " with " +
                          std::to_string(attention.kv_heads) + " key heads do not fit a width of " + std::to_string(op.width));
        if (!(attention.scale > 0.0f)) throw Refused("it has the scale " + FloatText(attention.scale));
        if (attention.cache >= plan_.caches || cache_used_[static_cast<size_t>(attention.cache)])
            throw Refused("it uses cache " + std::to_string(attention.cache) + ", which is not there or is another attention's");
        cache_used_[static_cast<size_t>(attention.cache)] = true;

        const uint64_t kv_width = attention.kv_heads * attention.head_width;  // at most the width
        line.Expect(", q ");
        ReadMap(line, "the query weight", "the query bias", op.width, op.width, attention.q_weight, attention.q_bias);
        line.Expect(", k ");
        ReadMap(line, "the key weight", "the key bias", kv_width, op.width, attention.k_weight, attention.k_bias);
        line.Expect(", v ");
        ReadMap(line, "the value weight", "the value bias", kv_width, op.width, attention.v_weight, attention.v_bias);
        line.Expect(", out ");
        ReadMap(line, "the output weight", "the output bias", op.width, op.width, attention.out_weight, attention.out_bias);
        const int biases = (attention.q_bias != kNoWeight) + (attention.k_bias != kNoWeight) + (attention.v_bias != kNoWeight) +
                           (attention.out_bias != kNoWeight);
        if (biases != 0 && biases != 4) throw Refused("some of its four linear maps have a bias and some have none");

        if (line.Take(", gains ")) {
            attention.q_gain = Weighed("the query gain", line.Name("the query gain"), {attention.head_width});
            line.Expect(" ");
            attention.k_gain = Weighed("the key gain", line.Name("the key gain"), {attention.head_width});
            line.Expect(" eps ");
            attention.gain_eps = line.Float("the eps of its gains");
            if (!(attention.gain_eps > 0.0f)) throw Refused("it has gains with eps " + FloatText(attention.gain_eps));
        }
        if (line.Take(", rotary ")) {
            attention.rotary_width = line.Size("its rotary width");
            if (attention.rotary_width == 0 || attention.rotary_width % 2 != 0 || attention.rotary_width > attention.head_width)
                throw Refused("it turns " + std::to_string(attention.rotary_width) + " numbers of a head of " +
                              std::to_string(attention.head_width));
            line.Expect(" base ");
            attention.rotary_base = line.Float("its rotary base");
            if (!(attention.rotary_base > 1.0f)) throw Refused("it has the rotary base " + FloatText(attention.rotary_base));
        }
        if (line.Take(", soft cap ")) {
            attention.soft_cap = line.Float("its soft cap");
            if (!(attention.soft_cap > 0.0f)) throw Refused("it has the soft cap " + FloatText(attention.soft_cap));
        }
        if (line.Take(", distance slopes")) {
            while (line.Take(" ")) attention.distance_slopes.push_back(line.Float("a distance slope"));
            if (attention.distance_slopes.size() != attention.heads)
                throw Refused("it has " + std::to_string(attention.distance_slopes.size()) + " distance slopes for " +
                              std::to_string(attention.heads) + " heads");
        }
        if (line.Take(", window ")) {
            attention.window = line.Size("its window");
            if (attention.window == 0) throw Refused("it has a window of 0 positions");
        }
    }

    void CheckWhole() const {
        for (size_t cache = 0; cache < cache_used_.size(); ++cache)
            if (!cache_used_[cache]) throw Refused("it has a cache no attention uses, number " + std::to_string(cache));
        if (static_cast<size_t>(plan_.scores) >= plan_.ops.size())
            throw Refused("its scores are value " + std::to_string(plan_.scores) + ", which is not there");
        const uint64_t width = plan_.ops[static_cast<size_t>(plan_.scores)].width;
        if (width != plan_.score_width)
            throw Refused("its scores are " + std::to_string(width) + " wide, not " + std::to_string(plan_.score_width));
        if (plan_.longest_text != longest_)
            throw Refused("its longest text is " + (plan_.longest_text ? std::to_string(plan_.longest_text) : std::string("any")) +
                          ", and its position tables reach " + (longest_ ? std::to_string(longest_) : std::string("any")));
        for (size_t i = 0; i < used_.size(); ++i)
            if (!used_[i]) throw Refused("it lists the weight " + Quoted(plan_.weights[i].name) + ", which no operation uses");
    }
};

}  // namespace

int Plan::FindWeight(std::string_view name) const {
    const auto found = std::lower_bound(weights.begin(), weights.end(), name,
                                        [](const Weight& weight, std::string_view wanted) { return weight.name < wanted; });
    return found != weights.end() && found->name == name ? static_cast<int>(found - weights.begin()) : kNoWeight;
}

Plan ReadPlan(std::string_view text) { return PlanReader(text).Read(); }

std::string OpName(size_t op) { return "operation " + std::to_string(op) + " (line " + std::to_string(op + 2) + ")"; }

std::string ShapeText(const std::vector<uint64_t>& shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
    return text + "]";
}

std::string Quoted(std::string_view name) { return Shown(name); }

}  // namespace cyxwiz::text_runtime
