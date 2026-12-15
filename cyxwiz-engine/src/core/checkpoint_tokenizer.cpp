#include "checkpoint_tokenizer.h"

#include <cyxwiz/utilities.h>
#include <nlohmann/json.hpp>

#include <fstream>
#include <sstream>

namespace cyxwiz {

namespace fs = std::filesystem;

namespace {

bool WriteText(const fs::path& path, const std::string& text, std::string& error) {
    std::ofstream out(path, std::ios::binary);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!out.good()) {
        error = "cannot write " + path.string();
        return false;
    }
    return true;
}

bool ReadText(const fs::path& path, std::string& text, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        error = "cannot read " + path.string();
        return false;
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    text = buffer.str();
    return true;
}

// A label is bytes, not text: a Byte BPE token can be one byte of a UTF-8
// sequence ("\x80"), which no JSON string can carry. labels_hex keeps every
// label exactly; labels stays for readers before it, with such bytes replaced.
std::string Hex(const std::string& bytes) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string hex;
    hex.reserve(bytes.size() * 2);
    for (const unsigned char c : bytes) {
        hex.push_back(kDigits[c >> 4]);
        hex.push_back(kDigits[c & 0xf]);
    }
    return hex;
}

bool FromHex(const std::string& hex, std::string& bytes) {
    if (hex.size() % 2) return false;
    bytes.clear();
    bytes.reserve(hex.size() / 2);
    const auto digit = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < hex.size(); i += 2) {
        const int high = digit(hex[i]), low = digit(hex[i + 1]);
        if (high < 0 || low < 0) return false;
        bytes.push_back(static_cast<char>((high << 4) | low));
    }
    return true;
}

}  // namespace

std::string CheckpointTokenizer::Sha256() const {
    return vocabulary.empty() ? std::string() : Utilities::HashText(vocabulary, "sha256").sha256_hash;
}

bool WriteCheckpointTokenizer(const fs::path& checkpoint, const CheckpointTokenizer& tokenizer, std::string& error) {
    const fs::path folder = checkpoint / "tokenizer";
    std::error_code ec;
    fs::create_directories(folder, ec);
    if (ec) {
        error = "cannot create " + folder.string() + ": " + ec.message();
        return false;
    }
    nlohmann::json sequence = {
        {"version", 1},
        {"sequence_length", tokenizer.sequence_length},
        {"token_vocabulary_size", tokenizer.token_vocabulary_size},
        {"tag_vocabulary_size", tokenizer.tag_vocabulary_size},
        {"word_pad_id", tokenizer.word_pad_id},
        {"pos_pad_id", tokenizer.pos_pad_id},
        {"labels", tokenizer.labels},
    };
    std::vector<std::string> labels_hex;
    labels_hex.reserve(tokenizer.labels.size());
    for (const auto& label : tokenizer.labels) labels_hex.push_back(Hex(label));
    sequence["labels_hex"] = std::move(labels_hex);
    return WriteText(folder / "config.json", tokenizer.config_json, error) &&
           WriteText(folder / "vocab.txt", tokenizer.vocabulary, error) &&
           WriteText(folder / "sequence.json",
                     sequence.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), error);
}

std::optional<CheckpointTokenizer> ReadCheckpointTokenizer(const fs::path& checkpoint, std::string& error) {
    error.clear();
    const fs::path folder = checkpoint / "tokenizer";
    std::error_code ec;
    if (!fs::exists(folder / "vocab.txt", ec)) return std::nullopt;
    CheckpointTokenizer tokenizer;
    std::string sequence_text;
    if (!ReadText(folder / "config.json", tokenizer.config_json, error) ||
        !ReadText(folder / "vocab.txt", tokenizer.vocabulary, error) ||
        !ReadText(folder / "sequence.json", sequence_text, error))
        return std::nullopt;
    try {
        const auto sequence = nlohmann::json::parse(sequence_text);
        if (sequence.value("version", 0) != 1) {
            error = "the checkpoint's tokenizer/sequence.json has an unknown version";
            return std::nullopt;
        }
        tokenizer.sequence_length = sequence.value("sequence_length", size_t{0});
        tokenizer.token_vocabulary_size = sequence.value("token_vocabulary_size", size_t{0});
        tokenizer.tag_vocabulary_size = sequence.value("tag_vocabulary_size", size_t{0});
        tokenizer.word_pad_id = sequence.value("word_pad_id", int64_t{0});
        tokenizer.pos_pad_id = sequence.value("pos_pad_id", int64_t{0});
        tokenizer.labels = sequence.value("labels", std::vector<std::string>{});
        // Exact bytes when the writer kept them (a checkpoint of this Engine)
        if (const auto hex = sequence.find("labels_hex"); hex != sequence.end() && hex->is_array()) {
            std::vector<std::string> exact;
            exact.reserve(hex->size());
            for (const auto& item : *hex) {
                std::string label;
                if (!item.is_string() || !FromHex(item.get<std::string>(), label)) {
                    error = "the checkpoint's tokenizer/sequence.json has a labels_hex entry that is not hex";
                    return std::nullopt;
                }
                exact.push_back(std::move(label));
            }
            tokenizer.labels = std::move(exact);
        }
    } catch (const std::exception& exception) {
        error = std::string("the checkpoint's tokenizer/sequence.json cannot be read: ") + exception.what();
        return std::nullopt;
    }
    if (tokenizer.vocabulary.empty()) {
        error = "the checkpoint's tokenizer/vocab.txt is empty";
        return std::nullopt;
    }
    return tokenizer;
}

}  // namespace cyxwiz
