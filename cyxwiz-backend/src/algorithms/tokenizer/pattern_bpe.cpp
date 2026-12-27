#include "pattern_bpe.h"

#include "unicode_text.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace cyxwiz {
namespace {

using split_pattern::Behavior;

constexpr std::pair<std::string_view, Behavior> kBehaviors[] = {
    {"isolated", Behavior::Isolated},
    {"removed", Behavior::Removed},
    {"contiguous", Behavior::Contiguous},
    {"merged_with_previous", Behavior::MergedWithPrevious},
    {"merged_with_next", Behavior::MergedWithNext},
};

uint64_t Pair(int left, int right) {
    return static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32 | static_cast<uint32_t>(right);
}

// Hands out the added tokens in `text` (`found`) and the text between them with
// its place (`between`), in order. `special_at`: whether a special token counts at a place, by its length.
template <class SpecialAt, class Found, class Between>
void VisitAdded(const std::string& text, const PatternBPE::AddedTokens& added, SpecialAt special_at, Found found,
                Between between) {
    size_t start = 0;
    for (size_t at = 0; at < text.size();) {
        const PatternBPE::Added* match = nullptr;
        if (added.starts[static_cast<unsigned char>(text[at])]) {
            for (const auto& token : added.tokens) {
                if (text.compare(at, token.text.size(), token.text) == 0 &&
                    (!token.special || special_at(at, token.text.size()))) {
                    match = &token;
                    break;
                }
            }
        }
        if (!match) {
            ++at;
            continue;
        }
        if (at > start) between(text.substr(start, at - start), start);
        found(match->id);
        start = at += match->text.size();
    }
    if (start < text.size()) between(start ? text.substr(start) : text, start);
}

}  // namespace

// Joins the pair of the lowest rank, the leftmost first, until none is left.
void PatternBPE::EncodePiece(std::string_view piece, std::vector<int>& out, Buffers& buffers) const {
    auto& [parts, joins] = buffers;
    parts.clear();
    joins.clear();
    for (const char c : piece) {
        int id = byte_ids[static_cast<unsigned char>(c)];
        if (id < 0) id = settings.unk;
        if (id < 0) continue;  // a byte the tokenizer has no token for, as its own library does
        const int place = static_cast<int>(parts.size());
        parts.push_back({id, place + 1, place - 1});
    }
    if (parts.empty()) return;
    parts.back().next = -1;

    // A joined token keeps its left place; a join waits until a neighbour changed under it
    const auto offer = [&, &parts = parts, &joins = joins](int place) {
        if (place < 0 || parts[place].next < 0) return;
        const int left = parts[place].id, right = parts[parts[place].next].id;
        const auto pair = ranks.find(Pair(left, right));
        if (pair == ranks.end()) return;
        joins.push_back({pair->second.first, place, left, right, pair->second.second});
        std::push_heap(joins.begin(), joins.end());
    };
    for (int i = 0; i + 1 < static_cast<int>(parts.size()); ++i) offer(i);
    while (!joins.empty()) {
        std::pop_heap(joins.begin(), joins.end());
        const Join join = joins.back();
        joins.pop_back();
        Part& part = parts[join.place];
        const int gone = part.next;
        if (part.id != join.left || gone < 0 || parts[gone].id != join.right) continue;
        part.id = join.result;
        part.next = parts[gone].next;
        parts[gone].id = -1;
        if (part.next >= 0) parts[part.next].previous = join.place;
        offer(part.previous);
        offer(join.place);
    }
    for (int i = 0; i >= 0; i = parts[i].next) out.push_back(parts[i].id);
}

std::vector<int> PatternBPE::Encode(const std::vector<TextPart>& parts, const std::function<void()>& check) const {
    std::string text;
    std::vector<std::pair<size_t, size_t>> allowed;  // where special tokens count: [first, last)
    for (const TextPart& part : parts) {
        const size_t first = text.size();
        text += part.text;
        if (!part.special_tokens) continue;
        if (!allowed.empty() && allowed.back().second == first) allowed.back().second = text.size();
        else allowed.push_back({first, text.size()});
    }
    const auto special_at = [&allowed](size_t at, size_t size) {
        return std::any_of(allowed.begin(), allowed.end(),
                           [&](const auto& range) { return range.first <= at && at + size <= range.second; });
    };
    std::vector<int> ids;
    Buffers buffers;
    const auto token = [&ids](int id) { ids.push_back(id); };
    VisitAdded(text, before, special_at, token, [&](const std::string& raw, size_t at) {
        // Where the normalizer changed the text its places are lost: then the whole run allows them or none of it
        const std::string normal = settings.normalizer == "nfc" ? unicode::ToNfc(raw) : raw;
        const auto special = [&, same = normal == raw, whole = special_at(at, raw.size())](size_t place, size_t size) {
            return same ? special_at(at + place, size) : whole;
        };
        VisitAdded(normal, after, special, token, [&](const std::string& between, size_t) {
            for (const std::string_view piece : split_pattern::Pieces(between, splits)) {
                if (check) check();
                EncodePiece(piece, ids, buffers);
            }
        });
    });
    return ids;
}

const BPEPatternSettings* Vocabulary::GetBPEPatternSettings() const {
    return pattern_bpe_ ? &pattern_bpe_->settings : nullptr;
}

bool Vocabulary::SetPatternBPE(const std::vector<std::string>& words, const std::vector<std::array<int, 3>>& merges,
                               const BPEPatternSettings& settings, std::string& error) {
    const auto fail = [&error](std::string reason) {
        error = std::move(reason);
        return false;
    };
    if (words.empty() || words.size() > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        merges.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        return fail("a vocabulary of " + std::to_string(words.size()) + " tokens");
    const auto known = [&words](int id) { return id >= 0 && static_cast<size_t>(id) < words.size(); };

    auto bpe = std::make_shared<PatternBPE>();
    bpe->settings = settings;
    if (settings.normalizer != "none" && settings.normalizer != "nfc")
        return fail("the normalizer \"" + settings.normalizer + "\"; the Engine has none and nfc");
    for (const auto& setting : settings.splits) {
        split_pattern::Split split;
        const auto* behavior = std::find_if(std::begin(kBehaviors), std::end(kBehaviors),
                                            [&](const auto& row) { return row.first == setting.behavior; });
        if (behavior == std::end(kBehaviors)) return fail("the split behavior \"" + setting.behavior + "\"");
        split.behavior = behavior->second;
        split.invert = setting.invert;
        if (!split_pattern::Pattern::Compile(setting.pattern, split.pattern, error)) return false;
        bpe->splits.push_back(std::move(split));
    }

    // Added tokens: the longest one wins where several start
    bpe->special.assign(words.size(), false);
    std::vector<bool> added(words.size(), false);
    for (const auto& token : settings.added_tokens) {
        if (!known(token.id) || words[token.id].empty() || added[token.id])
            return fail("the added token with id " + std::to_string(token.id));
        added[token.id] = true;
        bpe->special[token.id] = token.special;
        const std::string& text = words[token.id];
        auto& tokens = token.normalized ? bpe->after : bpe->before;
        tokens.starts.set(static_cast<unsigned char>(text.front()));
        tokens.tokens.push_back({text, token.id, token.special});
    }
    for (auto* tokens : {&bpe->before, &bpe->after})
        std::stable_sort(tokens->tokens.begin(), tokens->tokens.end(),
                         [](const auto& a, const auto& b) { return a.text.size() > b.text.size(); });
    for (const int id : {settings.pad, settings.unk, settings.bos, settings.eos})
        if (id != -1 && !known(id)) return fail("the special id " + std::to_string(id) + ", which is no token");
    for (const auto* ids : {&settings.start_tokens, &settings.end_tokens})
        for (const int id : *ids)
            if (!known(id)) return fail("the start or end token " + std::to_string(id) + ", which is no token");

    // The byte tokens; an added token stands in only for a byte that has no other
    bpe->byte_ids.fill(-1);
    for (const bool is_added : {false, true})
        for (size_t id = 0; id < words.size(); ++id)
            if (words[id].size() == 1 && added[id] == is_added)
                if (int& place = bpe->byte_ids[static_cast<unsigned char>(words[id].front())]; place < 0)
                    place = static_cast<int>(id);

    bpe->ranks.reserve(merges.size());
    for (size_t rank = 0; rank < merges.size(); ++rank) {
        const auto [left, right, result] = merges[rank];
        if (!known(left) || !known(right) || !known(result) || words[left].empty() || words[right].empty() ||
            words[result] != words[left] + words[right] ||
            !bpe->ranks.emplace(Pair(left, right), std::make_pair(static_cast<int>(rank), result)).second)
            return fail("merge " + std::to_string(rank + 1) + ", which does not join two tokens to a third");
    }

    Vocabulary candidate;
    candidate.idx_to_word_ = words;
    candidate.word_to_idx_.clear();
    candidate.word_to_idx_.reserve(words.size());
    for (const bool is_added : {true, false})  // an added token goes before an ordinary one of the same spelling
        for (size_t id = 0; id < words.size(); ++id)
            if (added[id] == is_added && !words[id].empty())
                candidate.word_to_idx_.emplace(words[id], static_cast<int>(id));
    candidate.pad_idx_ = settings.pad;
    candidate.unk_idx_ = settings.unk;
    candidate.bos_idx_ = settings.bos;
    candidate.eos_idx_ = settings.eos;
    candidate.byte_bpe_ = true;
    candidate.bpe_piece_policy_ = ByteBPEPiecePolicy::Patterns;
    candidate.bpe_merges_ = merges;
    candidate.pattern_bpe_ = std::move(bpe);
    *this = std::move(candidate);
    return true;
}

// ------------------------------------------------------------------- settings

std::string WritePatternSettings(const BPEPatternSettings& settings) {
    nlohmann::ordered_json json;
    json["normalizer"] = settings.normalizer;
    json["splits"] = nlohmann::ordered_json::array();
    for (const auto& split : settings.splits)
        json["splits"].push_back({{"pattern", split.pattern}, {"behavior", split.behavior}, {"invert", split.invert}});
    json["added_tokens"] = nlohmann::ordered_json::array();
    for (const auto& token : settings.added_tokens)
        json["added_tokens"].push_back({{"id", token.id}, {"special", token.special}, {"normalized", token.normalized}});
    json["start_tokens"] = settings.start_tokens;
    json["end_tokens"] = settings.end_tokens;
    json["pad"] = settings.pad;
    json["unk"] = settings.unk;
    json["bos"] = settings.bos;
    json["eos"] = settings.eos;
    return json.dump(-1, ' ', true);
}

bool ReadPatternSettings(const std::string& line, BPEPatternSettings& settings, std::string& error) {
    try {
        const auto json = nlohmann::json::parse(line);
        // Every key is there and no other: a newer file is not half understood
        const auto check = [](const nlohmann::json& object, std::initializer_list<const char*> keys) {
            for (const char* key : keys)
                if (!object.contains(key)) throw std::invalid_argument(std::string("no \"") + key + "\"");
            for (const auto& [key, value] : object.items())
                if (std::find_if(keys.begin(), keys.end(), [&key = key](const char* k) { return key == k; }) == keys.end())
                    throw std::invalid_argument("an unknown setting \"" + key + "\"");
        };
        check(json, {"normalizer", "splits", "added_tokens", "start_tokens", "end_tokens", "pad", "unk", "bos", "eos"});
        BPEPatternSettings read;
        read.normalizer = json["normalizer"].get<std::string>();
        for (const auto& split : json["splits"]) {
            check(split, {"pattern", "behavior", "invert"});
            read.splits.push_back({split["pattern"].get<std::string>(), split["behavior"].get<std::string>(),
                                   split["invert"].get<bool>()});
        }
        for (const auto& token : json["added_tokens"]) {
            check(token, {"id", "special", "normalized"});
            read.added_tokens.push_back({token["id"].get<int>(), token["special"].get<bool>(), token["normalized"].get<bool>()});
        }
        read.start_tokens = json["start_tokens"].get<std::vector<int>>();
        read.end_tokens = json["end_tokens"].get<std::vector<int>>();
        read.pad = json["pad"].get<int>();
        read.unk = json["unk"].get<int>();
        read.bos = json["bos"].get<int>();
        read.eos = json["eos"].get<int>();
        settings = std::move(read);
        return true;
    } catch (const std::exception& reason) {
        error = reason.what();
        return false;
    }
}

}  // namespace cyxwiz
