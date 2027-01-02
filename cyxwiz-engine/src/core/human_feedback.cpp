#include "human_feedback.h"
#include "script_text_file.h"
#include "sha256_digest.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include <stdexcept>
#include <string_view>

namespace cyxwiz::feedback {
namespace {
using Json = nlohmann::json;
constexpr size_t kMaxBytes = 64 * 1024 * 1024;
constexpr size_t kMaxPairs = 100000;
void Require(bool ok, const std::string& why) {
    if (!ok) throw std::invalid_argument(why);
}
bool Blank(std::string_view value) {
    return value.find_first_not_of(" \t\n\r") == std::string::npos;
}
std::string Field(const Json& row, const char* name) {
    Require(row.contains(name) && row.at(name).is_string(), std::string("Expected text in ") + name);
    const auto& value = row.at(name).get_ref<const std::string&>();
    Require(!Blank(value) && value.find('\0') == std::string::npos, std::string("Invalid ") + name);
    return value;
}
Choice ParseChoice(const std::string& value) {
    if (value == "c1") return Choice::First;
    if (value == "c2") return Choice::Second;
    if (value == "tie") return Choice::Tie;
    if (value == "pass") return Choice::Abstain;
    throw std::invalid_argument("Expected c1, c2, tie or pass");
}
const char* Code(Choice choice) {
    switch (choice) {
    case Choice::First:
        return "c1";
    case Choice::Second:
        return "c2";
    case Choice::Tie:
        return "tie";
    case Choice::Abstain:
        return "pass";
    default:
        throw std::invalid_argument("Save a decision first");
    }
}
Json ReviewJson(const Review& r) {
    return {{"by", r.reviewer},
            {"note", r.note},
            {"time", r.time},
            {"choice", Code(r.choice)},
            {"order", r.swapped ? Json::array({"c2", "c1"}) : Json::array({"c1", "c2"})}};
}
std::string Serialize(const Pair& p) {
    Json row = {{"version", 1},
                {"pair_id", p.id},
                {"prompt_id", p.prompt_id},
                {"prompt", p.prompt},
                {"source", p.source},
                {"template", p.format},
                {"split", Label(p.split)},
                {"candidates", Json::array({Json{{"id", "c1"}, {"text", p.first}},
                                            Json{{"id", "c2"}, {"text", p.second}}})},
                {"reviews", Json::array()}};
    for (const auto& r : p.history)
        row["reviews"].push_back(ReviewJson(r));
    return row.dump();
}
Pair Parse(const Json& row) {
    Require(row.is_object() && row.value("version", 1) == 1, "Unsupported comparison version");
    Pair p;
    p.id = Field(row, row.contains("pair_id") ? "pair_id" : "id");
    p.prompt_id = row.contains("prompt_id") ? Field(row, "prompt_id") : p.id;
    p.prompt = Field(row, "prompt");
    p.source = Field(row, "source");
    p.format = Field(row, "template");
    const auto split = Field(row, "split");
    if (split == "validation")
        p.split = Split::Validation;
    else if (split == "test")
        p.split = Split::Test;
    else
        Require(split == "train", "Choose train, validation or test for split");
    const bool ranked = row.contains("chosen") || row.contains("rejected");
    const bool saved = row.contains("candidates");
    Require(int(ranked) + int(saved) + int(row.contains("a") || row.contains("b")) == 1,
            "Use exactly one of a/b, chosen/rejected or saved candidates");
    if (saved) {
        const auto& c = row.at("candidates");
        Require(c.is_array() && c.size() == 2 && Field(c[0], "id") == "c1" && Field(c[1], "id") == "c2",
                "Invalid candidate IDs");
        p.first = Field(c[0], "text");
        p.second = Field(c[1], "text");
    } else {
        p.first = Field(row, ranked ? "chosen" : "a");
        p.second = Field(row, ranked ? "rejected" : "b");
    }
    Require(p.first != p.second, "The responses are identical");
    if (ranked) {
        Require(!row.contains("reviews"), "Do not mix chosen/rejected with a review log");
        p.history.push_back({row.contains("reviewer") ? Field(row, "reviewer") : "Imported", "",
                             row.contains("time") ? Field(row, "time") : "unknown", Choice::First, false});
    }
    if (row.contains("reviews")) {
        const auto& reviews = row.at("reviews");
        Require(reviews.is_array(), "Expected an array of reviews");
        for (const auto& r : reviews) {
            const auto& order = r.at("order");
            const bool swapped = order == Json::array({"c2", "c1"});
            Require(swapped || order == Json::array({"c1", "c2"}), "Invalid display order");
            p.history.push_back({Field(r, "by"), r.value("note", ""), Field(r, "time"),
                                 ParseChoice(Field(r, "choice")), swapped});
        }
    }
    return p;
}
} // namespace

const char* Label(Choice v) {
    switch (v) {
    case Choice::First:
    case Choice::Second:
        return "Preference";
    case Choice::Tie:
        return "Tie";
    case Choice::Abstain:
        return "Abstain";
    case Choice::Conflict:
        return "Disagreement";
    default:
        return "Pending";
    }
}
const char* Label(Split s) {
    return s == Split::Train ? "train" : s == Split::Validation ? "validation" : "test";
}

Choice Decision(const Pair& p) {
    if (p.history.empty()) return Choice::Pending;
    if (p.history.size() == 1) return p.history.front().choice;
    std::set<std::string_view> seen;
    Choice result = Choice::Abstain;
    for (auto it = p.history.rbegin(); it != p.history.rend(); ++it) {
        if (!seen.insert(it->reviewer).second || it->choice == Choice::Abstain) continue;
        if (result != Choice::Abstain && result != it->choice) return Choice::Conflict;
        result = it->choice;
    }
    return result;
}
void Summary::Replace(Split split, Choice before, Choice after) {
    const auto adjust = [&](Choice v, bool add) {
        const auto update = [add](size_t& n) {
            if (add)
                ++n;
            else if (n)
                --n;
        };
        if (v != Choice::Pending) update(saved);
        if (v == Choice::First || v == Choice::Second) update(ranked.at(static_cast<size_t>(split)));
        if (v == Choice::Tie) update(ties);
        if (v == Choice::Abstain) update(abstentions);
        if (v == Choice::Conflict) update(conflicts);
    };
    if (before != after) {
        adjust(before, false);
        adjust(after, true);
    }
}
Summary Describe(const Pairs& pairs) {
    Summary s;
    for (const auto& p : pairs)
        s.Replace(p.split, Choice::Pending, Decision(p));
    return s;
}
std::string Summary::Blocker() const {
    if (!ranked[0]) return "Add a ranked training pair.";
    if (!ranked[1]) return "Add a ranked validation pair.";
    if (!ranked[2]) return "Reserve a ranked test pair.";
    return {};
}
void Record(Pair& p, const std::string& reviewer, Choice v, const std::string& note, size_t* remaining) {
    Require(!Blank(reviewer) && reviewer.find('\0') == std::string::npos, "Enter a reviewer alias.");
    (void)Code(v);
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    Review entry{reviewer, note,
                 std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(now).count()), v,
                 p.swapped};
    const size_t bytes = remaining ? ReviewJson(entry).dump().size() + !p.history.empty() : 0;
    Require(!remaining || bytes <= *remaining,
            "Review would exceed 64 MiB. Export existing reviews and split the "
            "queue first.");
    p.history.push_back(std::move(entry));
    if (remaining) *remaining -= bytes;
}
Pairs Import(const std::string& jsonl, unsigned seed, size_t* remaining) {
    Pairs result;
    Append(result, jsonl, seed, remaining);
    return result;
}
void Append(Pairs& pairs, const std::string& jsonl, unsigned seed, size_t* remaining) {
    Require(jsonl.size() <= kMaxBytes, "Review log exceeds 64 MiB");
    Pairs out;
    std::map<std::string, std::string> groups;
    std::map<std::string, Split> prompts;
    std::set<std::string> ids;
    std::string format;
    auto check = [&](const Pair& p) {
        Require(ids.insert(p.id).second, "Repeated pair ID");
        const auto& group = groups.emplace(p.prompt_id, p.prompt).first->second;
        Require(group == p.prompt, "One prompt ID refers to different text");
        Require(prompts.emplace(p.prompt, p.split).first->second == p.split,
                "The same prompt appears in different splits");
        if (format.empty()) format = p.format;
        Require(format == p.format, "Use one template version per run");
    };
    for (const auto& p : pairs)
        check(p);
    std::mt19937 rng(seed);
    std::string_view input(jsonl);
    size_t line = 0, available = pairs.empty() || !remaining ? kMaxBytes : *remaining;
    while (!input.empty()) {
        const auto text = input.substr(0, input.find('\n'));
        input.remove_prefix(text.size() + (text.size() < input.size()));
        ++line;
        if (Blank(text)) continue;
        try {
            Require(pairs.size() + out.size() < kMaxPairs, "More than 100,000 comparisons");
            Pair p = Parse(Json::parse(text.begin(), text.end()));
            if (remaining) {
                const size_t bytes = Serialize(p).size() + 1;
                Require(bytes <= available, "Review log would exceed 64 MiB. Split the queue first.");
                available -= bytes;
            }
            check(p);
            p.swapped = (rng() & 1u) != 0;
            out.push_back(std::move(p));
        } catch (const std::exception& e) {
            throw std::invalid_argument("Comparison line " + std::to_string(line) + " - " + e.what());
        }
    }
    Require(!out.empty(), "The review queue is empty.");
    if (pairs.empty())
        pairs = std::move(out);
    else
        pairs.insert(pairs.end(), std::make_move_iterator(out.begin()), std::make_move_iterator(out.end()));
    if (remaining) *remaining = available;
}
std::string Export(const Pairs& pairs) {
    std::string out;
    for (const auto& p : pairs) {
        out += Serialize(p);
        out.push_back('\n');
        Require(out.size() <= kMaxBytes, "Export exceeds the 64 MiB import limit");
    }
    return out;
}
void Write(const std::string& path, const std::string& text) {
    std::string error;
    if (!scriptfile::WriteAtomically(path, text, &error)) throw std::runtime_error(error);
}
std::string Read(const std::string& path) {
    const auto bytes = std::filesystem::file_size(path);
    Require(bytes <= kMaxBytes, "Input exceeds 64 MiB");
    std::ifstream file(path, std::ios::binary);
    std::string text(static_cast<size_t>(bytes), '\0');
    if (!file.read(text.data(), static_cast<std::streamsize>(bytes)) || file.peek() != EOF)
        throw std::runtime_error("Cannot read the complete file.");
    return text;
}
std::string Digest(const std::string& text) {
    Sha256Hasher sha;
    std::string digest, error;
    if (!sha.Update(text, error) || !sha.Finish(digest, error)) throw std::runtime_error(error);
    return digest;
}
} // namespace cyxwiz::feedback
