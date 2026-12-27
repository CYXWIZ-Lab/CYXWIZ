#include "split_pattern.h"

#include "unicode_text.h"

#include <algorithm>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace cyxwiz::split_pattern {

// ------------------------------------------------------------------ compiling

class Compiler {
public:
    explicit Compiler(std::string_view source) : source_(source) {}

    Pattern Build() {
        NodePtr root = Alternatives();
        if (at_ < source_.size()) Fail("a ) without its (");
        if (Shortest(*root) == 0) Fail("a pattern that matches nothing at all");
        Emit(*root);
        Add({Pattern::Step::Op::Accept});
        for (auto& set : pattern_.sets_)
            for (uint32_t code = 0; code < 128; ++code) set.ascii[code] = Folded(set, code);
        return std::move(pattern_);
    }

private:
    using Item = Pattern::Item;
    using Set = Pattern::Set;
    using Op = Pattern::Step::Op;

    struct Node;
    using NodePtr = std::unique_ptr<Node>;
    struct Node {
        enum class Kind { Take, All, Either, Repeat, Ahead, NotAhead, Atomic } kind = Kind::All;
        std::vector<NodePtr> parts;
        int set = 0;
        int least = 0, most = 0;  // Repeat; most -1: no limit
        bool lazy = false;
    };

    [[noreturn]] void Fail(const std::string& what) const {
        throw std::invalid_argument("split pattern: " + what + " at character " + std::to_string(at_ + 1) + " of " +
                                    std::string(source_));
    }

    static NodePtr Make(typename Node::Kind kind) {
        auto node = std::make_unique<Node>();
        node->kind = kind;
        return node;
    }

    bool Next(std::string_view text) {
        if (source_.substr(at_, text.size()) != text) return false;
        at_ += text.size();
        return true;
    }

    NodePtr Alternatives() {
        auto either = Make(Node::Kind::Either);
        do either->parts.push_back(Sequence());
        while (Next("|"));
        return either->parts.size() == 1 ? std::move(either->parts.front()) : std::move(either);
    }

    NodePtr Sequence() {
        auto all = Make(Node::Kind::All);
        while (at_ < source_.size() && source_[at_] != '|' && source_[at_] != ')') {
            if (Next("(?i)")) {
                any_case_ = true;  // up to the end of the group
                continue;
            }
            all->parts.push_back(Repeated(One()));
        }
        return all;
    }

    NodePtr Group(typename Node::Kind kind, bool any_case) {
        const bool outside = std::exchange(any_case_, any_case);
        NodePtr inside = Alternatives();
        if (!Next(")")) Fail("a ( without its )");
        any_case_ = outside;
        if (kind == Node::Kind::All) return inside;
        auto node = Make(kind);
        node->parts.push_back(std::move(inside));
        return node;
    }

    NodePtr One() {
        if (Next("(?:")) return Group(Node::Kind::All, any_case_);
        if (Next("(?i:")) return Group(Node::Kind::All, true);
        if (Next("(?=")) return Group(Node::Kind::Ahead, any_case_);
        if (Next("(?!")) return Group(Node::Kind::NotAhead, any_case_);
        if (Next("(?>")) return Group(Node::Kind::Atomic, any_case_);
        if (source_.substr(at_, 2) == "(?") Fail("a kind of group the Engine does not read");
        if (Next("(")) return Group(Node::Kind::All, any_case_);
        Set set;
        set.any_case = any_case_;
        if (Next("[")) {
            Class(set);
        } else if (Next(".")) {
            set.negated = true;
            set.items.push_back(Range('\n', '\n'));
        } else {
            const char c = source_[at_];
            if (c == '^' || c == '$') Fail("an anchor");
            if (c == '?' || c == '*' || c == '+' || c == '{' || c == ']' || c == '}') Fail(std::string("an unexpected ") + c);
            set.items.push_back(Character());
        }
        if (set.any_case) {
            for (const Item& item : set.items)
                if (item.kind == Item::Kind::Range && item.last >= 0x80) Fail("(?i) with a letter outside ASCII");
        }
        auto node = Make(Node::Kind::Take);
        node->set = static_cast<int>(pattern_.sets_.size());
        pattern_.sets_.push_back(std::move(set));
        return node;
    }

    static Item Range(uint32_t first, uint32_t last) {
        Item item;
        item.first = first;
        item.last = last;
        return item;
    }

    static Item Categories(uint32_t mask, bool negated) {
        Item item;
        item.kind = Item::Kind::Categories;
        item.categories = mask;
        item.negated = negated;
        return item;
    }

    uint32_t Hex(size_t least, size_t most) {
        uint32_t value = 0;
        size_t digits = 0;
        for (; digits < most && at_ < source_.size(); ++digits, ++at_) {
            const char c = source_[at_];
            const int digit = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (digit < 0) break;
            value = value * 16 + static_cast<uint32_t>(digit);
        }
        if (digits < least || value > 0x10FFFF) Fail("a character code that is not one");
        return value;
    }

    // One character or one escape, in a class or on its own.
    Item Character() {
        if (!Next("\\")) {
            const unicode::Scalar scalar = unicode::Read(source_, at_);
            if (scalar.code >= unicode::kInvalid) Fail("a byte that is not UTF-8");
            at_ += scalar.bytes;
            return Range(scalar.code, scalar.code);
        }
        if (at_ >= source_.size()) Fail("a \\ with nothing after it");
        const char c = source_[at_++];
        const auto one = [](uint32_t code) { return Range(code, code); };
        switch (c) {
            case 'r': return one('\r');
            case 'n': return one('\n');
            case 't': return one('\t');
            case 'f': return one('\f');
            case 'v': return one('\v');
            case 's':
            case 'S': {
                Item item;
                item.kind = Item::Kind::WhiteSpace;
                item.negated = c == 'S';
                return item;
            }
            case 'd':
            case 'D': return Categories(unicode::CategoryMask("Nd"), c == 'D');
            case 'w':
            case 'W':
                return Categories(unicode::CategoryMask("L") | unicode::CategoryMask("M") | unicode::CategoryMask("Nd") |
                                      unicode::CategoryMask("Pc"), c == 'W');
            case 'p':
            case 'P': {
                bool negated = c == 'P';
                if (!Next("{")) Fail("\\p without {..}");
                if (Next("^")) negated = !negated;
                const size_t end = source_.find('}', at_);
                const std::string name(source_.substr(at_, end == std::string_view::npos ? 0 : end - at_));
                const uint32_t mask = unicode::CategoryMask(name);
                if (!mask) Fail("\\p{" + name + "}, which is no general category");
                at_ = end + 1;
                return Categories(mask, negated);
            }
            case 'u': return one(Hex(4, 4));
            case 'x': {
                if (!Next("{")) return one(Hex(2, 2));
                const uint32_t code = Hex(1, 6);
                if (!Next("}")) Fail("\\x{ without its }");
                return one(code);
            }
            default: break;
        }
        if (static_cast<unsigned char>(c) >= 0x80 || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
            --at_;
            Fail(std::string("\\") + c);
        }
        return one(static_cast<unsigned char>(c));
    }

    void Class(Set& set) {
        set.negated = Next("^");
        if (source_.substr(at_, 1) == "]") Fail("a class with nothing in it");
        while (!Next("]")) {
            if (at_ >= source_.size()) Fail("a [ without its ]");
            if (source_[at_] == '[') Fail("a class inside a class");
            if (source_.substr(at_, 2) == "&&") Fail("&& in a class");
            Item item = Character();
            const bool range = source_.substr(at_, 1) == "-" && source_.substr(at_, 2) != "-]";
            if (range) {
                ++at_;
                const Item last = at_ < source_.size() ? Character() : Item{};
                if (item.kind != Item::Kind::Range || last.kind != Item::Kind::Range || last.last < item.first)
                    Fail("a range that is not one");
                item.last = last.last;
            }
            set.items.push_back(item);
        }
    }

    int Number() {
        int value = 0;
        const size_t start = at_;
        for (; at_ < source_.size() && source_[at_] >= '0' && source_[at_] <= '9'; ++at_) {
            value = value * 10 + (source_[at_] - '0');
            if (value > kMostCopies) Fail("a count above " + std::to_string(kMostCopies));
        }
        if (at_ == start) Fail("a count that is not a number");
        return value;
    }

    NodePtr Repeated(NodePtr node) {
        int least = 0, most = 0;
        bool counted = false;
        if (Next("?")) { least = 0; most = 1; }
        else if (Next("*")) { least = 0; most = -1; }
        else if (Next("+")) { least = 1; most = -1; }
        else if (Next("{")) {
            counted = true;
            least = most = Number();
            if (Next(",")) most = source_.substr(at_, 1) == "}" ? -1 : Number();
            if (!Next("}") || (most >= 0 && most < least)) Fail("a count that is not one");
        } else {
            return node;
        }
        if (most < 0 && Shortest(*node) == 0) Fail("a repeat of something that can be empty");
        auto repeat = Make(Node::Kind::Repeat);
        repeat->least = least;
        repeat->most = most;
        repeat->lazy = Next("?");
        repeat->parts.push_back(std::move(node));
        const char next = at_ < source_.size() ? source_[at_] : ' ';
        if (!repeat->lazy && !counted && next == '+') {
            ++at_;
            auto atomic = Make(Node::Kind::Atomic);
            atomic->parts.push_back(std::move(repeat));
            return atomic;
        }
        // Engines read {m,n}+ in two ways, and a repeat of a repeat is no known split
        if (next == '+' || next == '*' || next == '?' || next == '{') Fail("a repeat of a repeat");
        return repeat;
    }

    // The fewest characters a node takes.
    static int Shortest(const Node& node) {
        int length = 0;
        switch (node.kind) {
            case Node::Kind::Take: return 1;
            case Node::Kind::Ahead:
            case Node::Kind::NotAhead: return 0;
            case Node::Kind::Repeat: return node.least ? Shortest(*node.parts.front()) : 0;
            case Node::Kind::Atomic: return Shortest(*node.parts.front());
            case Node::Kind::All:
                for (const auto& part : node.parts) length = std::max(length, Shortest(*part));
                return length;
            case Node::Kind::Either:
                length = 1;
                for (const auto& part : node.parts) length = std::min(length, Shortest(*part));
                return length;
        }
        return 0;
    }

    int Here() const { return static_cast<int>(pattern_.steps_.size()); }

    int Add(Pattern::Step step) {
        if (Here() >= kMostSteps) Fail("a pattern that is too long");
        pattern_.steps_.push_back(step);
        return Here() - 1;
    }

    // A fork whose ways are filled in later: `stay` is tried first unless lazy.
    void Aim(int fork, int stay, int leave, bool lazy) {
        pattern_.steps_[fork].to = lazy ? leave : stay;
        pattern_.steps_[fork].other = lazy ? stay : leave;
    }

    void Emit(const Node& node) {
        switch (node.kind) {
            case Node::Kind::Take:
                Add({Op::Take, node.set});
                return;
            case Node::Kind::All:
                for (const auto& part : node.parts) Emit(*part);
                return;
            case Node::Kind::Either: {
                std::vector<int> ends;
                for (size_t i = 0; i < node.parts.size(); ++i) {
                    const bool last = i + 1 == node.parts.size();
                    const int fork = last ? -1 : Add({Op::Fork});
                    Emit(*node.parts[i]);
                    if (last) break;
                    ends.push_back(Add({Op::Jump}));
                    Aim(fork, fork + 1, Here(), false);
                }
                for (const int end : ends) pattern_.steps_[end].to = Here();
                return;
            }
            case Node::Kind::Repeat: {
                const Node& part = *node.parts.front();
                for (int i = 0; i < node.least; ++i) Emit(part);
                if (node.most < 0) {
                    const int fork = Add({Op::Fork});
                    Emit(part);
                    pattern_.steps_[Add({Op::Jump})].to = fork;
                    Aim(fork, fork + 1, Here(), node.lazy);
                    return;
                }
                std::vector<int> forks;
                for (int i = node.least; i < node.most; ++i) {
                    forks.push_back(Add({Op::Fork}));
                    Emit(part);
                }
                for (const int fork : forks) Aim(fork, fork + 1, Here(), node.lazy);
                return;
            }
            case Node::Kind::Ahead:
            case Node::Kind::NotAhead:
            case Node::Kind::Atomic: {
                const int start = Add({node.kind == Node::Kind::Ahead      ? Op::Ahead
                                       : node.kind == Node::Kind::NotAhead ? Op::NotAhead
                                                                           : Op::Atomic});
                Emit(*node.parts.front());
                Add({Op::Accept});
                pattern_.steps_[start].to = Here();
                return;
            }
        }
    }

    static bool Folded(const Set& set, uint32_t code) {
        if (set.HasExact(code)) return true;
        if (!set.any_case) return false;
        if (code >= 'a' && code <= 'z') return set.HasExact(code - 'a' + 'A');
        if (code >= 'A' && code <= 'Z') return set.HasExact(code - 'A' + 'a');
        return false;
    }

    static constexpr int kMostCopies = 1000;
    static constexpr int kMostSteps = 100'000;

    std::string_view source_;
    size_t at_ = 0;
    bool any_case_ = false;
    Pattern pattern_;
};

bool Pattern::Compile(std::string_view source, Pattern& pattern, std::string& error) {
    try {
        pattern = Compiler(source).Build();
        return true;
    } catch (const std::invalid_argument& reason) {
        error = reason.what();
        return false;
    }
}

// ------------------------------------------------------------------- matching

bool Pattern::Set::HasExact(uint32_t code) const {
    bool found = false;
    for (const Item& item : items) {
        bool in = false;
        switch (item.kind) {
            case Item::Kind::Range: in = code >= item.first && code <= item.last; break;
            case Item::Kind::Categories: in = item.categories >> static_cast<int>(unicode::CategoryOf(code)) & 1u; break;
            case Item::Kind::WhiteSpace: in = unicode::IsWhiteSpace(code); break;
        }
        if (in != item.negated) {
            found = true;
            break;
        }
    }
    return found != negated;
}

bool Pattern::Set::Has(uint32_t code) const {
    if (code < 128) return ascii[code];
    if (HasExact(code)) return true;
    // The two characters outside ASCII that are an ASCII letter in another case
    if (any_case && code == 0x17F) return ascii['s'];
    if (any_case && code == 0x212A) return ascii['k'];
    return false;
}

size_t Pattern::Run(std::string_view text, size_t at, int from, size_t& steps, Ways& ways) const {
    const size_t mine = ways.size();  // the forks from here on are this run's
    int step = from;
    while (true) {
        if (++steps > kMostSteps) throw std::runtime_error("split pattern: a match takes too many steps");
        const Step& now = steps_[step];
        bool dead = false;
        switch (now.op) {
            case Step::Op::Accept:
                ways.resize(mine);
                return at;
            case Step::Op::Jump: step = now.to; break;
            case Step::Op::Fork:
                ways.emplace_back(now.other, at);
                step = now.to;
                break;
            case Step::Op::Take: {
                if (at >= text.size()) {
                    dead = true;
                    break;
                }
                const unicode::Scalar scalar = unicode::Read(text, at);
                dead = !sets_[now.set].Has(scalar.code);
                at += scalar.bytes;
                ++step;
                break;
            }
            case Step::Op::Ahead:
            case Step::Op::NotAhead:
                dead = (Run(text, at, step + 1, steps, ways) == npos) == (now.op == Step::Op::Ahead);
                step = now.to;
                break;
            case Step::Op::Atomic: {
                const size_t end = Run(text, at, step + 1, steps, ways);
                dead = end == npos;
                at = end;
                step = now.to;
                break;
            }
        }
        if (!dead) continue;
        if (ways.size() == mine) return npos;
        std::tie(step, at) = ways.back();
        ways.pop_back();
    }
}

size_t Pattern::Match(std::string_view text, size_t at, Ways& ways) const {
    size_t steps = 0;
    ways.clear();
    return Run(text, at, 0, steps, ways);
}

// ------------------------------------------------------------------ splitting

namespace {

void Cut(std::string_view text, const Split& split, std::vector<std::string_view>& out) {
    struct Part { size_t start, end; bool match; };
    std::vector<Part> parts;
    Pattern::Ways ways;
    size_t open = 0;  // where the text no match has taken starts
    for (size_t at = 0; at < text.size();) {
        const size_t end = split.pattern.Match(text, at, ways);
        if (end == Pattern::npos) {
            at += unicode::Read(text, at).bytes;
            continue;
        }
        if (at > open) parts.push_back({open, at, split.invert});
        parts.push_back({at, end, !split.invert});
        open = at = end;
    }
    if (open < text.size()) parts.push_back({open, text.size(), split.invert});

    std::vector<Part> pieces;
    switch (split.behavior) {
        case Behavior::Isolated: pieces = std::move(parts); break;
        case Behavior::Removed:
            std::copy_if(parts.begin(), parts.end(), std::back_inserter(pieces), [](const Part& part) { return !part.match; });
            break;
        case Behavior::Contiguous:
            for (const Part& part : parts) {
                if (!pieces.empty() && pieces.back().match == part.match) pieces.back().end = part.end;
                else pieces.push_back(part);
            }
            break;
        case Behavior::MergedWithPrevious: {
            bool before = false;
            for (const Part& part : parts) {
                if (part.match && !before && !pieces.empty()) pieces.back().end = part.end;
                else pieces.push_back(part);
                before = part.match;
            }
            break;
        }
        case Behavior::MergedWithNext: {
            bool after = false;
            for (size_t i = parts.size(); i-- > 0;) {
                if (parts[i].match && !after && !pieces.empty()) pieces.back().start = parts[i].start;
                else pieces.push_back(parts[i]);
                after = parts[i].match;
            }
            std::reverse(pieces.begin(), pieces.end());
            break;
        }
    }
    for (const Part& piece : pieces) out.push_back(text.substr(piece.start, piece.end - piece.start));
}

}  // namespace

std::vector<std::string_view> Pieces(std::string_view text, const std::vector<Split>& splits) {
    std::vector<std::string_view> pieces;
    if (!text.empty()) pieces.push_back(text);
    for (const Split& split : splits) {
        std::vector<std::string_view> finer;
        for (const std::string_view piece : pieces) Cut(piece, split, finer);
        pieces = std::move(finer);
    }
    return pieces;
}

}  // namespace cyxwiz::split_pattern
