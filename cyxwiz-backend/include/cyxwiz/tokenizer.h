// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "api_export.h"
#include <iosfwd>
#include <cstdint>
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <unordered_map>

namespace cyxwiz {

struct SentencePieceTokenizerState;
struct PatternBPE;

// Tokenizer strategies
enum class TokenizerType {
    Whitespace,     // Split on whitespace
    Word,           // Word-level (handles punctuation)
    Character,          // Byte-level
    ByteBPE,            // Reversible byte BPE, persisted merge ranks (strategy 3)
    WordPiece,          // Greedy WordPiece with ## continuation pieces (strategy 4)
    SentencePieceBPE,   // Optional official SentencePiece BPE provider (strategy 5)
    SentencePieceUnigram // Optional official SentencePiece Unigram provider (strategy 6)
};

CYXWIZ_API bool IsSentencePieceTokenizerType(TokenizerType type);
CYXWIZ_API bool IsSentencePieceTokenizerAvailable();
CYXWIZ_API std::string SentencePieceTokenizerUnavailableMessage();

// Persisted ByteBPE piece boundary contract; fitting defaults remain v1.
//  - WhitespaceV1: every whitespace character is a piece of its own; a run of
//    anything else is one piece (up to 256 bytes).
//  - LeadingSpaceV2: as v1, but one space before a word joins the word.
//  - CodeV3: GPT-2's rule, for code and prose alike. A run of whitespace is
//    one piece, less its last space when a word follows (that space joins the
//    word); letters and underscores, digits, and punctuation never share a
//    piece. Indentation becomes one token, and "assert_eq!(" splits at "!".
//  - Patterns: the split patterns stored in the vocabulary (BPEPatternSettings).
//    For tokenizers made elsewhere; not a fitting policy.
enum class ByteBPEPiecePolicy { WhitespaceV1 = 1, LeadingSpaceV2 = 2, CodeV3 = 3, Patterns = 4 };

// Starting alphabet for strategy 3 (legacy name ByteBPE). Encoding follows artifact.
enum class BPEInitialUnit { Byte = 0, UnicodeCharacter = 1 };

// One way a text is cut before the merges.
struct BPESplitSetting {
    std::string pattern;                 // a regular expression over Unicode categories
    std::string behavior = "isolated";   // isolated, removed, contiguous, merged_with_previous, merged_with_next
    bool invert = false;                 // the pattern matches what lies between the pieces
    bool operator==(const BPESplitSetting&) const = default;
};

// A token that is looked for in the text before it is cut, such as "<|im_start|>".
struct BPEAddedToken {
    int id = 0;
    bool special = true;      // Decode leaves it out
    bool normalized = false;  // looked for after the normalizer, not before
    bool operator==(const BPEAddedToken&) const = default;
};

// What a BPE tokenizer made elsewhere does around its merges, as its own file
// states it. No tokenizer has code of its own: these settings are all there is.
struct BPEPatternSettings {
    std::string normalizer = "none";       // none or nfc
    std::vector<BPESplitSetting> splits;   // each cuts the pieces of the one before
    std::vector<BPEAddedToken> added_tokens;
    std::vector<int> start_tokens;         // what SetAddBos puts before a text; empty: bos
    std::vector<int> end_tokens;           // what SetAddEos puts after a text; empty: eos
    int pad = -1, unk = -1, bos = -1, eos = -1;  // -1: the tokenizer has none
    bool operator==(const BPEPatternSettings&) const = default;
};

// Result of tokenizing a single text
struct CYXWIZ_API TokenizedText {
    std::vector<int> token_ids;
    std::vector<std::string> tokens;
    size_t original_length = 0;
    bool truncated = false;
    bool padded = false;
};

// ============================================================================
// Vocabulary - word <-> index mapping with special tokens
// ============================================================================

class CYXWIZ_API Vocabulary {
public:
    Vocabulary();

    // Build vocabulary from a corpus
    void BuildFromDocuments(const std::vector<std::string>& documents,
                            int min_freq = 1,
                            int max_vocab_size = -1,
                            bool lowercase = true);

    // Manual vocabulary control
    void SetVocabulary(const std::vector<std::string>& words);
    int AddWord(const std::string& word);

    // Lookup
    int WordToIndex(const std::string& word) const;
    std::string IndexToWord(int index) const;
    bool HasWord(const std::string& word) const;

    // Special token indices
    int PadIndex() const { return pad_idx_; }
    int UnkIndex() const { return unk_idx_; }
    int BosIndex() const { return bos_idx_; }
    int EosIndex() const { return eos_idx_; }

    size_t Size() const { return idx_to_word_.size(); }

    // Persistence. Printable legacy word files remain supported. Tokens that
    // contain control/non-ASCII bytes use a versioned, byte-safe encoding.
    // BPE v1 uses four specials, all 256 bytes, then learned tokens. Merge
    // triples are {left, right, result}, ordered by rank. Validation is atomic.
    bool SetByteBPE(const std::vector<std::string>& words,
                    const std::vector<std::array<int, 3>>& merges);
    bool SetByteBPE(const std::vector<std::string>& words,
                    const std::vector<std::array<int, 3>>& merges, ByteBPEPiecePolicy policy);
    ByteBPEPiecePolicy GetBPEPiecePolicy() const { return bpe_piece_policy_; }
    bool SetBPE(const std::vector<std::string>& words,
                const std::vector<std::array<int, 3>>& merges, ByteBPEPiecePolicy policy,
                BPEInitialUnit unit, size_t alphabet_size);
    // A byte BPE vocabulary with ids in any order and its own settings. A word
    // is the bytes of its token; an id nobody uses has an empty word. Merge
    // triples as above. False with the reason; the vocabulary is then unchanged.
    bool SetPatternBPE(const std::vector<std::string>& words, const std::vector<std::array<int, 3>>& merges,
                       const BPEPatternSettings& settings, std::string& error);
    // The settings of a Patterns vocabulary, null for every other one.
    const BPEPatternSettings* GetBPEPatternSettings() const;
    const PatternBPE* GetPatternBPE() const { return pattern_bpe_.get(); }
    BPEInitialUnit GetBPEInitialUnit() const { return bpe_initial_unit_; }
    size_t GetBPEAlphabetSize() const { return bpe_alphabet_size_; }
    // Legacy family predicate: true for both starting alphabets of strategy 3.
    bool IsByteBPE() const { return byte_bpe_; }
    const std::vector<std::array<int, 3>>& GetBPEMerges() const { return bpe_merges_; }
    const std::map<std::pair<int, int>, std::pair<int, int>>& GetBPERanks() const {
        return bpe_ranks_;
    }
    bool LoadFromStream(std::istream& input);
    bool SaveToStream(std::ostream& output) const;
    static bool ReadTokens(std::istream& input, std::vector<std::string>& tokens);
    bool SaveToFile(const std::string& filepath) const;
    // Also reads a published model's tokenizer.json, with the tokenizer_config.json
    // next to it (IsPublishedTokenizerFile). The second form says what is wrong.
    bool LoadFromFile(const std::string& filepath);
    bool LoadFromFile(const std::string& filepath, std::string& error);

    // Get all words sorted by index
    const std::vector<std::string>& GetWords() const { return idx_to_word_; }

private:
    std::unordered_map<std::string, int> word_to_idx_;
    std::vector<std::string> idx_to_word_;

    int pad_idx_ = 0;   // [PAD]
    int unk_idx_ = 1;   // [UNK]
    int bos_idx_ = 2;   // [BOS]
    int eos_idx_ = 3;   // [EOS]

    bool byte_bpe_ = false;
    BPEInitialUnit bpe_initial_unit_ = BPEInitialUnit::Byte;
    size_t bpe_alphabet_size_ = 256;
    ByteBPEPiecePolicy bpe_piece_policy_ = ByteBPEPiecePolicy::WhitespaceV1;
    std::vector<std::array<int, 3>> bpe_merges_;
    std::map<std::pair<int, int>, std::pair<int, int>> bpe_ranks_;  // empty for Patterns
    std::shared_ptr<const PatternBPE> pattern_bpe_;
    void AddSpecialTokens();
};

// Reads the tokenizer of a published model: the text of its tokenizer.json and,
// for the padding, start and end tokens, of its tokenizer_config.json (may be
// empty). Byte-level BPE; anything the Engine cannot do the same way is refused
// by name in `error`, and `vocabulary` is then unchanged.
CYXWIZ_API bool ReadPublishedTokenizer(const std::string& tokenizer_json, const std::string& tokenizer_config_json,
                                       Vocabulary& vocabulary, std::string& error);
// A .json file that holds an object: read as a published tokenizer, never as a word list.
CYXWIZ_API bool IsPublishedTokenizerFile(const std::string& filepath);

// ============================================================================
// Tokenizer - text to integer sequences
// ============================================================================

// A piece of a text, and whether special tokens written in it count.
struct CYXWIZ_API TextPart {
    std::string text;
    bool special_tokens = true;
};

class CYXWIZ_API Tokenizer {
public:
    explicit Tokenizer(TokenizerType type = TokenizerType::Word);

    // Encode text -> token ids
    std::vector<int> Encode(const std::string& text) const;

    // The parts as one text: where two meet, the text is split and merged as if
    // it had been written in one go. Special tokens count only in the parts that
    // allow them (a chat's own markers, not what a user typed). A vocabulary
    // that does not look for special tokens encodes the joined text.
    std::vector<int> EncodeParts(const std::vector<TextPart>& parts) const;

    // Decode token ids -> text
    std::string Decode(const std::vector<int>& token_ids) const;

    // Optional provider-backed tokenizer model. Currently used for
    // SentencePiece .model bytes when CYXWIZ_HAS_SENTENCEPIECE is enabled.
    void LoadSentencePieceModelFromSerialized(const std::string& model_bytes);
    bool HasSentencePieceModel() const;

    // Batch operations
    std::vector<std::vector<int>> EncodeBatch(const std::vector<std::string>& texts) const;
    std::vector<std::string> DecodeBatch(const std::vector<std::vector<int>>& batch) const;

    // Full tokenization with metadata
    TokenizedText Tokenize(const std::string& text) const;

    // Pad a batch to uniform length
    // Returns padded batch. If max_length <= 0, uses longest sequence in batch.
    std::vector<std::vector<int>> PadBatch(const std::vector<std::vector<int>>& batch,
                                            int max_length = -1) const;

    // Train tokenizer (builds vocabulary from documents)
    void Train(const std::vector<std::string>& documents,
               int min_freq = 1,
               int max_vocab_size = -1);

    // Train in two steps, so a corpus bigger than memory trains a piece at a
    // time (TOFIX157 A4): CountTokens adds a piece's token counts to `counts`,
    // and TrainFromCounts builds the vocabulary Train builds from all of them
    // (same order, same ties). Whitespace, Word and Character only: ByteBPE,
    // WordPiece and SentencePiece throw std::invalid_argument.
    void CountTokens(const std::vector<std::string>& documents,
                     std::unordered_map<std::string, int64_t>& counts) const;
    void TrainFromCounts(const std::unordered_map<std::string, int64_t>& counts,
                         int min_freq = 1,
                         int max_vocab_size = -1);

    // Vocabulary access
    void SetVocabulary(const Vocabulary& vocab) { vocab_ = vocab; }
    Vocabulary& GetVocabulary() { return vocab_; }
    const Vocabulary& GetVocabulary() const { return vocab_; }

    // Host text-ingress cancellation. Training commits vocabulary only on success.
    void SetCancellationQuery(std::function<bool()> query) { cancellation_query_ = std::move(query); }
    void ValidateVocabulary() const;

    // Fitting only. Encoding always uses the policy stored in the vocabulary.
    void SetBPEFitPiecePolicy(ByteBPEPiecePolicy policy);
    void SetBPEFitInitialUnit(BPEInitialUnit unit);

    // Configuration
    void SetLowercase(bool v) { lowercase_ = v; }
    void SetMaxLength(int v) { max_length_ = v; }
    void SetPadding(bool v) { do_padding_ = v; }
    void SetTruncation(bool v) { do_truncation_ = v; }
    void SetAddBos(bool v) { add_bos_ = v; }
    void SetAddEos(bool v) { add_eos_ = v; }
    // Patterns vocabularies: whether "<|im_end|>" written in a text is that
    // token (the default) or ordinary characters, as text from a user should be.
    void SetSpecialTokensInText(bool v) { special_tokens_in_text_ = v; }
    bool GetSpecialTokensInText() const { return special_tokens_in_text_; }

    bool GetLowercase() const { return lowercase_; }
    int GetMaxLength() const { return max_length_; }
    bool GetPadding() const { return do_padding_; }
    bool GetTruncation() const { return do_truncation_; }
    TokenizerType GetType() const { return type_; }
    size_t GetVocabularySize() const;
    int GetPadId() const;
    int GetUnkId() const;
    int GetBosId() const;
    int GetEosId() const;

private:
    TokenizerType type_;
    BPEInitialUnit bpe_fit_initial_unit_ = BPEInitialUnit::Byte;
    ByteBPEPiecePolicy bpe_fit_piece_policy_ = ByteBPEPiecePolicy::WhitespaceV1;
    Vocabulary vocab_;
    std::shared_ptr<SentencePieceTokenizerState> sentencepiece_;

    bool lowercase_ = true;
    int max_length_ = 512;
    bool do_padding_ = true;
    bool do_truncation_ = true;
    bool add_bos_ = false;
    bool add_eos_ = false;
    bool special_tokens_in_text_ = true;

    std::function<bool()> cancellation_query_;
    void CheckCancelled() const;
    std::vector<int> PatternIds(const std::vector<TextPart>& parts) const;
    void FitLength(std::vector<int>& ids) const;  // truncation and padding
    void TrainByteBPE(const std::vector<std::string>& documents, int min_freq, int max_vocab_size);
    std::vector<std::string> SplitByteBPE(const std::string& text) const;
    void TrainWordPiece(const std::vector<std::string>& documents, int min_freq, int max_vocab_size);
    std::vector<std::string> SplitWordPiece(const std::string& text) const;

    // Split text into string tokens
    std::vector<std::string> Split(const std::string& text) const;
};

} // namespace cyxwiz
