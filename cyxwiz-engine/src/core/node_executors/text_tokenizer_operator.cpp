#include "text_tokenizer_operator.h"
#include "../sequence_length_parameter.h"
#include "../token_origin_buffer.h"
#include "../text_token_metadata.h"
#include "../materialization_memory_guard.h"
#include "../profiler_trace.h"
#include "../split_partitioning.h"
#include "text_column_utils.h"

#include <cyxwiz/tokenizer.h>

#include <arrow/api.h>
#include <arrow/builder.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace cyxwiz {

namespace {

bool IsStringLikeColumn(const std::shared_ptr<arrow::ChunkedArray>& column,
                        std::string& bad_type) {
    if (!column) {
        return false;
    }
    for (int c = 0; c < column->num_chunks(); ++c) {
        auto chunk = column->chunk(c);
        if (chunk->type_id() != arrow::Type::STRING &&
            chunk->type_id() != arrow::Type::LARGE_STRING) {
            bad_type = chunk->type()->ToString();
            return false;
        }
    }
    return true;
}

std::string BuildTokenizerMemoryPreflightMessage(
    const MaterializationMemoryEstimate& estimate,
    const MaterializationMemoryDecision& decision) {
    std::ostringstream ss;
    ss << "TextTokenizer memory preflight: risk="
       << MaterializationMemoryRiskName(decision.risk)
       << ", rows=" << estimate.rows
       << ", output_columns=" << estimate.output_features
       << ", raw=" << FormatMaterializationBytes(estimate.raw_output_bytes)
       << ", estimated_peak="
       << FormatMaterializationBytes(estimate.estimated_peak_bytes)
       << ", available="
       << FormatMaterializationBytes(decision.available_bytes)
       << ", safe_budget="
       << FormatMaterializationBytes(decision.safe_budget_bytes)
       << ". " << decision.reason
       << ". Suggestion: reduce max_length, source rows, or use a future "
          "chunked tokenization path.";
    return ss.str();
}

bool ParseTokenIdList(const std::string& text, std::vector<int>& ids) {
    ids.clear();
    const char* current = text.data();
    const char* end = text.data() + text.size();
    while (current < end) {
        while (current < end) {
            const unsigned char c = static_cast<unsigned char>(*current);
            if (std::isspace(c) || *current == ',' || *current == '[' ||
                *current == ']') {
                ++current;
            } else {
                break;
            }
        }
        if (current >= end) break;
        int value = 0;
        const auto parsed = std::from_chars(current, end, value);
        if (parsed.ec != std::errc{} || parsed.ptr == current) {
            return false;
        }
        ids.push_back(value);
        current = parsed.ptr;
    }
    return true;
}

std::string JoinTokenIds(const std::vector<int>& ids) {
    std::ostringstream out;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) out << ' ';
        out << ids[i];
    }
    return out.str();
}

arrow::Result<double> NumericValueAt(
    const std::shared_ptr<arrow::ChunkedArray>& column,
    int64_t row) {
    int64_t offset = row;
    for (int chunk_index = 0; chunk_index < column->num_chunks(); ++chunk_index) {
        const auto& chunk = column->chunk(chunk_index);
        if (offset >= chunk->length()) {
            offset -= chunk->length();
            continue;
        }
        if (chunk->IsNull(offset)) {
            return arrow::Status::Invalid("Token id column contains null");
        }
        switch (chunk->type_id()) {
            case arrow::Type::INT8:
                return static_cast<double>(
                    std::static_pointer_cast<arrow::Int8Array>(chunk)->Value(offset));
            case arrow::Type::INT16:
                return static_cast<double>(
                    std::static_pointer_cast<arrow::Int16Array>(chunk)->Value(offset));
            case arrow::Type::INT32:
                return static_cast<double>(
                    std::static_pointer_cast<arrow::Int32Array>(chunk)->Value(offset));
            case arrow::Type::INT64:
                return static_cast<double>(
                    std::static_pointer_cast<arrow::Int64Array>(chunk)->Value(offset));
            case arrow::Type::UINT8:
                return static_cast<double>(
                    std::static_pointer_cast<arrow::UInt8Array>(chunk)->Value(offset));
            case arrow::Type::UINT16:
                return static_cast<double>(
                    std::static_pointer_cast<arrow::UInt16Array>(chunk)->Value(offset));
            case arrow::Type::UINT32:
                return static_cast<double>(
                    std::static_pointer_cast<arrow::UInt32Array>(chunk)->Value(offset));
            case arrow::Type::UINT64:
                return static_cast<double>(
                    std::static_pointer_cast<arrow::UInt64Array>(chunk)->Value(offset));
            case arrow::Type::FLOAT:
                return static_cast<double>(
                    std::static_pointer_cast<arrow::FloatArray>(chunk)->Value(offset));
            case arrow::Type::DOUBLE:
                return std::static_pointer_cast<arrow::DoubleArray>(chunk)->Value(offset);
            default:
                return arrow::Status::TypeError(
                    "Token id column must be integer or floating-point, got " +
                    chunk->type()->ToString());
        }
    }
    return arrow::Status::IndexError("Token id row out of range");
}

bool IsNumericTokenIdType(arrow::Type::type type_id) {
    switch (type_id) {
        case arrow::Type::INT8:
        case arrow::Type::INT16:
        case arrow::Type::INT32:
        case arrow::Type::INT64:
        case arrow::Type::UINT8:
        case arrow::Type::UINT16:
        case arrow::Type::UINT32:
        case arrow::Type::UINT64:
        case arrow::Type::FLOAT:
        case arrow::Type::DOUBLE:
            return true;
        default:
            return false;
    }
}

bool IsTokenIdColumnType(const std::shared_ptr<arrow::ChunkedArray>& column) {
    if (!column || column->num_chunks() == 0) return false;
    for (int chunk_index = 0; chunk_index < column->num_chunks(); ++chunk_index) {
        if (!IsNumericTokenIdType(column->chunk(chunk_index)->type_id())) {
            return false;
        }
    }
    return true;
}

arrow::Result<double> NumericArrayValueAt(
    const std::shared_ptr<arrow::Array>& array,
    int64_t index) {
    if (!array) {
        return arrow::Status::Invalid("Token id list values array is null");
    }
    if (index < 0 || index >= array->length()) {
        return arrow::Status::IndexError("Token id list value index out of range");
    }
    if (array->IsNull(index)) {
        return arrow::Status::Invalid("Token id list contains null value");
    }
    switch (array->type_id()) {
        case arrow::Type::INT8:
            return static_cast<double>(
                std::static_pointer_cast<arrow::Int8Array>(array)->Value(index));
        case arrow::Type::INT16:
            return static_cast<double>(
                std::static_pointer_cast<arrow::Int16Array>(array)->Value(index));
        case arrow::Type::INT32:
            return static_cast<double>(
                std::static_pointer_cast<arrow::Int32Array>(array)->Value(index));
        case arrow::Type::INT64:
            return static_cast<double>(
                std::static_pointer_cast<arrow::Int64Array>(array)->Value(index));
        case arrow::Type::UINT8:
            return static_cast<double>(
                std::static_pointer_cast<arrow::UInt8Array>(array)->Value(index));
        case arrow::Type::UINT16:
            return static_cast<double>(
                std::static_pointer_cast<arrow::UInt16Array>(array)->Value(index));
        case arrow::Type::UINT32:
            return static_cast<double>(
                std::static_pointer_cast<arrow::UInt32Array>(array)->Value(index));
        case arrow::Type::UINT64:
            return static_cast<double>(
                std::static_pointer_cast<arrow::UInt64Array>(array)->Value(index));
        case arrow::Type::FLOAT:
            return static_cast<double>(
                std::static_pointer_cast<arrow::FloatArray>(array)->Value(index));
        case arrow::Type::DOUBLE:
            return std::static_pointer_cast<arrow::DoubleArray>(array)->Value(index);
        default:
            return arrow::Status::TypeError(
                "Token id list values must be integer or floating-point, got " +
                array->type()->ToString());
    }
}

arrow::Result<int> TokenIdFromDouble(double value, const std::string& context) {
    const double rounded = std::round(value);
    if (std::fabs(value - rounded) > 1.0e-6) {
        return arrow::Status::Invalid(context + " value must be an integer");
    }
    if (rounded < static_cast<double>(std::numeric_limits<int>::min()) ||
        rounded > static_cast<double>(std::numeric_limits<int>::max())) {
        return arrow::Status::Invalid(context + " value is outside int range");
    }
    return static_cast<int>(rounded);
}

bool IsTokenIdListColumnType(const std::shared_ptr<arrow::ChunkedArray>& column) {
    if (!column || column->num_chunks() == 0) return false;
    for (int chunk_index = 0; chunk_index < column->num_chunks(); ++chunk_index) {
        const auto& chunk = column->chunk(chunk_index);
        std::shared_ptr<arrow::DataType> value_type;
        switch (chunk->type_id()) {
            case arrow::Type::LIST:
                value_type = std::static_pointer_cast<arrow::ListType>(chunk->type())->value_type();
                break;
            case arrow::Type::LARGE_LIST:
                value_type = std::static_pointer_cast<arrow::LargeListType>(chunk->type())->value_type();
                break;
            case arrow::Type::FIXED_SIZE_LIST:
                value_type = std::static_pointer_cast<arrow::FixedSizeListType>(chunk->type())->value_type();
                break;
            default:
                return false;
        }
        if (!value_type || !IsNumericTokenIdType(value_type->id())) {
            return false;
        }
    }
    return true;
}

arrow::Result<std::vector<std::vector<int>>> ReadTokenIdListColumn(
    const std::shared_ptr<arrow::ChunkedArray>& column) {
    std::vector<std::vector<int>> rows;
    if (!column) {
        return arrow::Status::Invalid("Token id list column is null");
    }
    rows.reserve(static_cast<size_t>(column->length()));
    for (int chunk_index = 0; chunk_index < column->num_chunks(); ++chunk_index) {
        const auto& chunk = column->chunk(chunk_index);
        for (int64_t row = 0; row < chunk->length(); ++row) {
            if (chunk->IsNull(row)) {
                return arrow::Status::Invalid("Token id list column contains null row");
            }
            std::shared_ptr<arrow::Array> values;
            int64_t offset = 0;
            int64_t length = 0;
            switch (chunk->type_id()) {
                case arrow::Type::LIST: {
                    auto list = std::static_pointer_cast<arrow::ListArray>(chunk);
                    values = list->values();
                    offset = list->value_offset(row);
                    length = list->value_length(row);
                    break;
                }
                case arrow::Type::LARGE_LIST: {
                    auto list = std::static_pointer_cast<arrow::LargeListArray>(chunk);
                    values = list->values();
                    offset = list->value_offset(row);
                    length = list->value_length(row);
                    break;
                }
                case arrow::Type::FIXED_SIZE_LIST: {
                    auto list = std::static_pointer_cast<arrow::FixedSizeListArray>(chunk);
                    values = list->values();
                    length = list->list_type()->list_size();
                    offset = row * length;
                    break;
                }
                default:
                    return arrow::Status::TypeError(
                        "Token id list column must be list, large_list, or fixed_size_list");
            }
            std::vector<int> ids;
            ids.reserve(static_cast<size_t>(length));
            for (int64_t item = 0; item < length; ++item) {
                ARROW_ASSIGN_OR_RAISE(
                    const double value,
                    NumericArrayValueAt(values, offset + item));
                ARROW_ASSIGN_OR_RAISE(
                    const int id,
                    TokenIdFromDouble(value, "Token id list"));
                ids.push_back(id);
            }
            rows.push_back(std::move(ids));
        }
    }
    return rows;
}

} // namespace

bool TextTokenizerOperator::Configure(
    const std::map<std::string, std::string>& params,
    std::string& error) {

    output_mode_ = "wide";
    document_id_col_.clear();
    split_col_ = "split";
    token_ids_col_ = "token_ids";
    if (auto p=params.find("output_mode");p!=params.end()) output_mode_=p->second;
    if (auto p=params.find("document_id_col");p!=params.end()) document_id_col_=p->second;
    if (auto p=params.find("split_col");p!=params.end()) split_col_=p->second;
    if (auto p=params.find("token_ids_col");p!=params.end()) token_ids_col_=p->second;
    target_text_col_.clear();
    if (auto p=params.find("target_text_col");p!=params.end()) target_text_col_=p->second;
    rejected_text_col_.clear();
    if (auto p=params.find("rejected_text_col");p!=params.end()) rejected_text_col_=p->second;
    if (output_mode_!="wide" && output_mode_!="causal_windows" &&
        output_mode_!="decode" && output_mode_!="roundtrip") {
        error="TextTokenizer: output_mode must be wide, causal_windows, decode, or roundtrip"; return false;
    }
    text_col_.clear();
    label_col_.clear();
    vocab_file_.clear();
    bpe_piece_policy_.clear();
    bpe_initial_unit_.clear();
    max_length_ = sequence_parameter::kTokenizerLength;
    tokenizer_type_ = 1;
    lowercase_ = true;
    min_word_freq_ = 2;
    max_vocab_size_ = 10000;
    pad_value_ = 0;
    vocab_build_if_missing_ = false;
    last_vocab_size_ = 0;

    auto it = params.find("text_col");
    if ((output_mode_ != "decode") && (it == params.end() || it->second.empty())) {
        error = "TextTokenizer: 'text_col' parameter is required";
        return false;
    }
    if (it != params.end()) {
        text_col_ = it->second;
    }
    if (output_mode_ == "decode" && token_ids_col_.empty()) {
        error = "TextTokenizer: decode output_mode requires token_ids_col";
        return false;
    }

    auto lc = params.find("label_col");
    if (lc != params.end()) label_col_ = lc->second;
    auto vf = params.find("vocab_file");
    if (vf != params.end()) vocab_file_ = vf->second;
    auto vb = params.find("vocab_build_if_missing");
    if (vb != params.end() && !vb->second.empty()) {
        if (vb->second == "true" || vb->second == "1") {
            vocab_build_if_missing_ = true;
        } else if (vb->second == "false" || vb->second == "0") {
            vocab_build_if_missing_ = false;
        } else {
            error = "TextTokenizer: 'vocab_build_if_missing' must be true/false";
            return false;
        }
    }

    auto read_int = [&](const char* key, int default_value, int& out) -> bool {
        auto p = params.find(key);
        if (p == params.end() || p->second.empty()) {
            out = default_value;
            return true;
        }
        if (!sequence_parameter::ParseInteger(p->second, out)) {
            error = std::string("TextTokenizer: '") + key +
                    "' is not a valid integer: " + p->second;
            return false;
        }
        return true;
    };

    if (!read_int("max_length", sequence_parameter::kTokenizerLength, max_length_)) return false;
    if (!read_int("tokenizer_type", 1,     tokenizer_type_)) return false;
    if (!read_int("min_word_freq",  2,     min_word_freq_))  return false;
    if (!read_int("max_vocab_size", 10000, max_vocab_size_)) return false;
    if (!read_int("pad_value",      0,     pad_value_))      return false;

    if (const auto p = params.find("bpe_piece_policy"); p != params.end()) {
        bpe_piece_policy_ = p->second;
        if (tokenizer_type_ != 3 || (bpe_piece_policy_ != "whitespace_v1" &&
                                    bpe_piece_policy_ != "leading_space_v2" && bpe_piece_policy_ != "code_v3")) {
            error = "TextTokenizer: bpe_piece_policy requires ByteBPE and whitespace_v1, leading_space_v2 or code_v3";
            return false;
        }
    }
    if (const auto p = params.find("bpe_initial_unit"); p != params.end()) {
        bpe_initial_unit_ = p->second;
        if (tokenizer_type_ != 3 || (bpe_initial_unit_ != "byte" && bpe_initial_unit_ != "unicode_character")) {
            error = "TextTokenizer: bpe_initial_unit requires BPE and byte or unicode_character";
            return false;
        }
    }
    auto lcase = params.find("lowercase");
    if (lcase == params.end() || lcase->second.empty()) {
        lowercase_ = tokenizer_type_ != 3;
    } else if (lcase->second == "true") {
        lowercase_ = true;
    } else if (lcase->second == "false") {
        lowercase_ = false;
    } else {
        error = "TextTokenizer: 'lowercase' must be 'true' or 'false' (got '" +
                lcase->second + "')";
        return false;
    }

    if (max_length_ < 1) {
        error = "TextTokenizer: max_length must be >= 1 (got " +
                std::to_string(max_length_) + ")";
        return false;
    }
    if (output_mode_ == "wide" && !sequence_parameter::FitsArrowColumns(max_length_, !label_col_.empty())) {
        error = "TextTokenizer: max_length plus label_col exceeds the Arrow column limit";
        return false;
    }
    if (tokenizer_type_ < 0 || tokenizer_type_ > 6) {
        error = "TextTokenizer: tokenizer_type must be 0..6 (got " +
                std::to_string(tokenizer_type_) + ")";
        return false;
    }
    if (tokenizer_type_ == 5 || tokenizer_type_ == 6) {
        error = "TextTokenizer: SentencePiece tokenizer support is not enabled in this build; install/build the optional provider or choose a native tokenizer family";
        return false;
    }
    if (tokenizer_type_ == 3 && (lowercase_ || min_word_freq_ < 1 || max_vocab_size_ < (bpe_initial_unit_ == "byte" ? 260 : 4))) {
        error = "TextTokenizer: BPE requires lowercase=false, min_word_freq>=1 and an explicit vocabulary cap covering the alphabet plus 4 specials (byte: at least 260)";
        return false;
    }
    if (output_mode_=="causal_windows" && (document_id_col_.empty() || split_col_.empty() ||
        document_id_col_==text_col_ || split_col_==text_col_ || document_id_col_==split_col_ || !label_col_.empty())) {
        error="Causal windows require distinct text/document_id_col/split_col and no classification label_col"; return false;
    }
    if (!target_text_col_.empty() && (output_mode_!="causal_windows" || target_text_col_==text_col_ ||
        target_text_col_==document_id_col_ || target_text_col_==split_col_)) {
        error="TextTokenizer: target_text_col requires causal_windows and a column distinct from text/document_id_col/split_col"; return false;
    }
    if (!rejected_text_col_.empty() && (target_text_col_.empty() || rejected_text_col_==target_text_col_ ||
        rejected_text_col_==text_col_ || rejected_text_col_==document_id_col_ || rejected_text_col_==split_col_)) {
        error="TextTokenizer: rejected_text_col requires target_text_col and a column distinct from text/target_text_col/document_id_col/split_col"; return false;
    }
    if ((output_mode_ == "decode" || output_mode_ == "roundtrip") &&
        !label_col_.empty()) {
        error = "TextTokenizer: decode/roundtrip modes do not support label_col";
        return false;
    }
    if (pad_value_ < 0) {
        error = "TextTokenizer: pad_value must be >= 0 (got " +
                std::to_string(pad_value_) + ")";
        return false;
    }

    return true;
}

TextTokenizerOperator::TextTokenizerOperator() = default;
TextTokenizerOperator::~TextTokenizerOperator() = default;

Tokenizer TextTokenizerOperator::MakeTokenizer() const {
    TokenizerType tt = TokenizerType::Word;
    switch (tokenizer_type_) {
        case 0: tt = TokenizerType::Whitespace; break;
        case 2: tt = TokenizerType::Character; break;
        case 3: tt = TokenizerType::ByteBPE; break;
        case 4: tt = TokenizerType::WordPiece; break;
        case 5: tt = TokenizerType::SentencePieceBPE; break;
        case 6: tt = TokenizerType::SentencePieceUnigram; break;
        default: tt = TokenizerType::Word; break;
    }
    Tokenizer tokenizer(tt);
    if (bpe_piece_policy_ == "leading_space_v2")
        tokenizer.SetBPEFitPiecePolicy(ByteBPEPiecePolicy::LeadingSpaceV2);
    else if (bpe_piece_policy_ == "code_v3")
        tokenizer.SetBPEFitPiecePolicy(ByteBPEPiecePolicy::CodeV3);
    if (bpe_initial_unit_ == "unicode_character")
        tokenizer.SetBPEFitInitialUnit(BPEInitialUnit::UnicodeCharacter);
    tokenizer.SetCancellationQuery(GetCancellationQuery());
    tokenizer.SetLowercase(lowercase_);
    tokenizer.SetMaxLength(max_length_);
    tokenizer.SetPadding(true);
    tokenizer.SetTruncation(true);
    return tokenizer;
}

void TextTokenizerOperator::CheckLoadedVocabulary(const Tokenizer& tokenizer) const {
    tokenizer.ValidateVocabulary();
    if (!bpe_initial_unit_.empty()) {
        const auto expected = bpe_initial_unit_ == "byte" ? BPEInitialUnit::Byte : BPEInitialUnit::UnicodeCharacter;
        if (tokenizer.GetVocabulary().GetBPEInitialUnit() != expected)
            throw std::invalid_argument("BPE initial unit differs from vocab_file; follow the saved vocabulary or select a new file for refitting");
    }
    if (!bpe_piece_policy_.empty()) {
        const auto expected = bpe_piece_policy_ == "leading_space_v2" ? ByteBPEPiecePolicy::LeadingSpaceV2
                            : bpe_piece_policy_ == "code_v3"          ? ByteBPEPiecePolicy::CodeV3
                                                                      : ByteBPEPiecePolicy::WhitespaceV1;
        if (tokenizer.GetVocabulary().GetBPEPiecePolicy() != expected)
            throw std::invalid_argument("ByteBPE piece policy differs from vocab_file; select the artifact policy or a new vocabulary path for refitting");
    }
}

arrow::Status TextTokenizerOperator::SaveBuiltVocabulary(const Tokenizer& tokenizer) const {
    const std::filesystem::path path(vocab_file_);
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return arrow::Status::IOError(
                "TextTokenizer: failed to create vocabulary directory '" +
                path.parent_path().string() + "': " + ec.message());
        }
    }
    if (!tokenizer.GetVocabulary().SaveToFile(vocab_file_)) {
        return arrow::Status::IOError(
            "TextTokenizer: failed to save built vocab_file '" +
            vocab_file_ + "'");
    }
    spdlog::info("TextTokenizer: built and saved vocabulary '{}' with {} entries",
                 vocab_file_, tokenizer.GetVocabulary().Size());
    return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<arrow::Table>> TextTokenizerOperator::BuildWideTable(
    const std::vector<std::string>& texts, Tokenizer& tokenizer, const std::vector<int>& labels,
    const std::vector<std::string>& class_names, const sample_trace::VocabularyAudit& audit,
    const WideProgress& report_progress) {
    const auto report = [&](const std::string& stage, const std::string& message, double progress,
                            uint64_t processed, uint64_t total) {
        if (report_progress) report_progress(stage, message, progress, processed, total);
    };
    const uint64_t total_rows = static_cast<uint64_t>(texts.size());
    // Count encoded IDs before clipping. Keep at most one unbounded row
    // alive at once and leave padding to PadBatch below.
    report("Tokenizing rows", "Encoding and padding text rows", 0.40, 0, total_rows);
    std::vector<std::vector<int>> encoded;
    std::vector<uint32_t> lengths;
    try {
        const bool retain=texts.size()<=4000000;
        if (retain) lengths.reserve(texts.size());
        encoded.reserve(texts.size());
        tokenizer.SetPadding(false);
        tokenizer.SetTruncation(false);
        for (const auto& text:texts) {
            auto ids=tokenizer.Encode(text);
            if (retain) lengths.push_back(static_cast<uint32_t>(std::min<size_t>(ids.size(),UINT32_MAX)));
            const auto used=std::min<size_t>(ids.size(),max_length_);
            if (used<ids.size()) encoded.emplace_back(ids.begin(),ids.begin()+used);
            else encoded.push_back(std::move(ids));
        }
    } catch (const std::exception& e) {
        ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
        return arrow::Status::Invalid("TextTokenizer: ", e.what());
    }
    ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
    // The pad value marks where each row's tokens end (the rows' lengths):
    // the id of a real token cannot be it (TOFIX242 2.5d, Q36).
    const auto& vocabulary = tokenizer.GetVocabulary();
    if (pad_value_ != vocabulary.PadIndex() && static_cast<size_t>(pad_value_) < vocabulary.Size()) {
        return arrow::Status::Invalid(
            "TextTokenizer: pad_value ", pad_value_, " is the id of the token '", vocabulary.IndexToWord(pad_value_),
            "', so padding and that token would read the same. Set pad_value to the vocabulary's pad id (",
            vocabulary.PadIndex(), "), or to an id no token has (", vocabulary.Size(), " or more)");
    }
    auto padded = tokenizer.PadBatch(encoded, max_length_);
    ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
    if (pad_value_ != tokenizer.GetVocabulary().PadIndex()) {
        const int tokenizer_pad = tokenizer.GetVocabulary().PadIndex();
        size_t row_index = 0;
        for (auto& row : padded) {
            if ((row_index & 1023) == 0) {
                ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
            }
            for (int& id : row) {
                if (id == tokenizer_pad) {
                    id = pad_value_;
                }
            }
            ++row_index;
        }
    }

    const size_t n = padded.size();
    report("Rows tokenized", "Encoded and padded " + std::to_string(n) + " text rows", 0.55,
           static_cast<uint64_t>(n), total_rows);

    // Build wide output columns: tok_0 .. tok_{max-1}, y.
    report("Building Arrow columns", "Allocating token output columns", 0.60, 0, static_cast<uint64_t>(n));
    arrow::MemoryPool* pool = arrow::default_memory_pool();
    std::vector<std::unique_ptr<arrow::FloatBuilder>> tok_builders;
    tok_builders.reserve(max_length_);
    for (int i = 0; i < max_length_; ++i) {
        tok_builders.push_back(std::make_unique<arrow::FloatBuilder>(pool));
        ARROW_RETURN_NOT_OK(tok_builders.back()->Reserve(static_cast<int64_t>(n)));
    }
    arrow::Int32Builder label_builder(pool);
    if (!labels.empty()) {
        ARROW_RETURN_NOT_OK(label_builder.Reserve(static_cast<int64_t>(n)));
    }

    for (size_t r = 0; r < n; ++r) {
        if ((r & 1023) == 0) {
            ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
        }
        const auto& row = padded[r];
        for (int i = 0; i < max_length_; ++i) {
            const float v = (i < static_cast<int>(row.size()))
                ? static_cast<float>(row[i]) : 0.0f;
            ARROW_RETURN_NOT_OK(tok_builders[i]->Append(v));
        }
        if (!labels.empty()) {
            ARROW_RETURN_NOT_OK(label_builder.Append(labels[r]));
        }
        if ((r + 1) == n || ((r + 1) % 1024) == 0) {
            const double row_progress =
                n == 0 ? 0.90 : 0.60 + (0.30 * static_cast<double>(r + 1) /
                                        static_cast<double>(n));
            report("Building token rows", "Writing token rows to Arrow columns", row_progress,
                   static_cast<uint64_t>(r + 1), static_cast<uint64_t>(n));
        }
    }

    report("Finishing Arrow table", "Finalizing tokenized Arrow table", 0.95, static_cast<uint64_t>(n),
           static_cast<uint64_t>(n));
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    std::vector<std::shared_ptr<arrow::Field>> fields;
    const size_t columns = sequence_parameter::TokenColumns(max_length_, !label_col_.empty());
    arrays.reserve(columns);
    fields.reserve(columns);
    for (int i = 0; i < max_length_; ++i) {
        std::shared_ptr<arrow::Array> arr;
        ARROW_RETURN_NOT_OK(tok_builders[i]->Finish(&arr));
        if (!i && !lengths.empty()) {
            auto data=arr->data()->Copy();
            data->buffers[1]=std::make_shared<TokenOriginBuffer>(data->buffers[1],std::move(lengths),max_length_);
            arr=arrow::MakeArray(std::move(data));
        }
        arrays.push_back(std::move(arr));
        fields.push_back(arrow::field("tok_" + std::to_string(i), arrow::float32()));
    }
    // A label column with no rows (a streamed row group of none) still has its y.
    if (!labels.empty() || (!label_col_.empty() && n == 0)) {
        std::shared_ptr<arrow::Array> arr;
        ARROW_RETURN_NOT_OK(label_builder.Finish(&arr));
        arrays.push_back(std::move(arr));
        // The class numbers keep their names (Run Test shows them).
        fields.push_back(class_names.empty()
                             ? arrow::field("y", arrow::int32())
                             : arrow::field("y", arrow::int32(), true, ClassNamesMetadata(class_names)));
    }
    // The vocabulary the ids come from (TOFIX242 2.7e, TXT-19): the run and
    // the compile check the Embedding's rows against it.
    const auto metadata = TextTokenVocabularyMetadata(tokenizer.GetVocabulary().Size(), pad_value_);
    if (audit.Available()) metadata->Append(sample_trace::kVocabularyAuditKey, sample_trace::EncodeVocabularyAudit(audit));
    return arrow::Table::Make(arrow::schema(fields, metadata), arrays, static_cast<int64_t>(n));
}

bool TextTokenizerOperator::SupportsStreaming() const {
    if (output_mode_ != "wide") return false;
    if (!vocab_file_.empty() && std::filesystem::exists(vocab_file_)) return true;
    const auto type = MakeTokenizer().GetType();
    return type == TokenizerType::Whitespace || type == TokenizerType::Word || type == TokenizerType::Character;
}

arrow::Status TextTokenizerOperator::BeginStream(const std::shared_ptr<arrow::Schema>& schema) {
    const auto text_field = schema ? schema->GetFieldByName(text_col_) : nullptr;
    if (!text_field) {
        return arrow::Status::KeyError("TextTokenizer: text column '" + text_col_ + "' not found");
    }
    const auto text_type = text_field->type()->id();
    if (text_type != arrow::Type::STRING && text_type != arrow::Type::LARGE_STRING) {
        return arrow::Status::TypeError("TextTokenizer: text column '" + text_col_ +
                                        "' must be string/large_string, got '" + text_field->type()->ToString() + "'");
    }
    stream_string_labels_ = false;
    if (!label_col_.empty()) {
        const auto label_field = schema->GetFieldByName(label_col_);
        if (!label_field) {
            return arrow::Status::KeyError("TextTokenizer: label column '" + label_col_ + "' not found");
        }
        const auto label_type = label_field->type()->id();
        stream_string_labels_ = label_type == arrow::Type::STRING || label_type == arrow::Type::LARGE_STRING;
    }
    stream_tokenizer_ = std::make_unique<Tokenizer>(MakeTokenizer());
    stream_counts_.clear();
    stream_label_ids_.clear();
    stream_class_names_.clear();
    stream_vocab_ready_ = false;
    // Every output batch must carry the same schema. The final number
    // encoded is unknown when the first batch is written.
    stream_audit_ = {sample_trace::VocabularyAudit::Stream, 0, -1};
    if (!vocab_file_.empty() && std::filesystem::exists(vocab_file_)) {
        if (!stream_tokenizer_->GetVocabulary().LoadFromFile(vocab_file_)) {
            return arrow::Status::Invalid("TextTokenizer: failed to load vocab_file '" + vocab_file_ + "'");
        }
        try {
            CheckLoadedVocabulary(*stream_tokenizer_);
        } catch (const std::exception& e) {
            return arrow::Status::Invalid("TextTokenizer: ", e.what());
        }
        stream_vocab_ready_ = true;
        stream_audit_ = {sample_trace::VocabularyAudit::External, 0, -1};
    } else if (!vocab_file_.empty() && !vocab_build_if_missing_) {
        return arrow::Status::Invalid(
            "TextTokenizer: vocab_file '" + vocab_file_ +
            "' does not exist. Enable vocab_build_if_missing, build it from the TextTokenizer dialog, or remove vocab_file to train in memory.");
    }
    return arrow::Status::OK();
}

arrow::Status TextTokenizerOperator::FitBatch(const std::shared_ptr<arrow::Table>& batch) {
    ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
    std::string bad_type;
    if (!stream_vocab_ready_) {
        std::vector<std::string> texts;
        if (!ReadColumnAsStrings(batch->GetColumnByName(text_col_), texts, bad_type, GetCancellationQuery())) {
            ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
            return arrow::Status::TypeError("TextTokenizer: text column '" + text_col_ +
                                            "' must be string/large_string, got '" + bad_type + "'");
        }
        try {
            stream_tokenizer_->CountTokens(texts, stream_counts_);
            if (stream_audit_.kind == sample_trace::VocabularyAudit::Stream) {
                if (batch->num_rows() > (std::numeric_limits<int64_t>::max)() - stream_audit_.fitted)
                    stream_audit_ = {};
                else
                    stream_audit_.fitted += batch->num_rows();
            }
        } catch (const std::exception& e) {
            return arrow::Status::Invalid("TextTokenizer: ", e.what());
        }
    }
    if (stream_string_labels_) {
        // The classes in file order, as ReadLabelColumnAsInt numbers them over
        // the whole column.
        std::vector<int> ids;
        std::vector<std::string> names;
        if (!ReadLabelColumnAsInt(batch->GetColumnByName(label_col_), ids, names, bad_type, GetCancellationQuery())) {
            ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
            return arrow::Status::TypeError("TextTokenizer: label column '" + label_col_ +
                                            "' has unsupported type '" + bad_type + "'");
        }
        for (const auto& name : names) {
            if (stream_label_ids_.emplace(name, static_cast<int>(stream_class_names_.size())).second)
                stream_class_names_.push_back(name);
        }
    }
    return arrow::Status::OK();
}

arrow::Status TextTokenizerOperator::EndFit() {
    if (!stream_vocab_ready_) {
        try {
            stream_tokenizer_->TrainFromCounts(stream_counts_, min_word_freq_, max_vocab_size_);
            CheckLoadedVocabulary(*stream_tokenizer_);
        } catch (const std::exception& e) {
            return arrow::Status::Invalid("TextTokenizer: ", e.what());
        }
        stream_counts_.clear();
        if (!vocab_file_.empty()) ARROW_RETURN_NOT_OK(SaveBuiltVocabulary(*stream_tokenizer_));
        stream_vocab_ready_ = true;
    }
    last_vocab_size_ = stream_tokenizer_->GetVocabulary().Size();
    spdlog::info("TextTokenizer: vocabulary of {} entries counted a row group at a time, {} classes",
                 last_vocab_size_, stream_class_names_.size());
    return arrow::Status::OK();
}

arrow::Status TextTokenizerOperator::StreamLabels(const std::shared_ptr<arrow::Table>& batch,
                                                  std::vector<int>& labels) {
    labels.clear();
    if (label_col_.empty()) return arrow::Status::OK();
    std::vector<std::string> names;
    std::string bad_type;
    if (!ReadLabelColumnAsInt(batch->GetColumnByName(label_col_), labels, names, bad_type, GetCancellationQuery())) {
        ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
        return arrow::Status::TypeError("TextTokenizer: label column '" + label_col_ +
                                        "' has unsupported type '" + bad_type + "'");
    }
    if (!stream_string_labels_) return arrow::Status::OK();
    // Batch-local ids to the classes of the whole file.
    for (int& id : labels) {
        const auto found = stream_label_ids_.find(names[static_cast<size_t>(id)]);
        if (found == stream_label_ids_.end())
            return arrow::Status::Invalid("TextTokenizer: label '" + names[static_cast<size_t>(id)] +
                                          "' was not seen while counting");
        id = found->second;
    }
    return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<arrow::Table>> TextTokenizerOperator::ApplyBatch(
    const std::shared_ptr<arrow::Table>& batch) {
    if (!stream_tokenizer_ || !stream_vocab_ready_) {
        return arrow::Status::Invalid("TextTokenizer: ApplyBatch before the vocabulary is ready");
    }
    std::vector<std::string> texts;
    std::string bad_type;
    if (!ReadColumnAsStrings(batch->GetColumnByName(text_col_), texts, bad_type, GetCancellationQuery())) {
        ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
        return arrow::Status::TypeError("TextTokenizer: text column '" + text_col_ +
                                        "' must be string/large_string, got '" + bad_type + "'");
    }
    std::vector<int> labels;
    ARROW_RETURN_NOT_OK(StreamLabels(batch, labels));
    return BuildWideTable(texts, *stream_tokenizer_, labels, stream_class_names_, stream_audit_, {});
}

arrow::Status TextTokenizerOperator::EndStream() {
    stream_tokenizer_.reset();
    stream_label_ids_.clear();
    return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<arrow::Table>>
TextTokenizerOperator::Apply(const std::shared_ptr<arrow::Table>& input) {
    CYXWIZ_PROFILE_ZONE("CyxWiz TextTokenizer Materializer");

    last_vocab_size_ = 0;
    if (!input) {
        return arrow::Status::Invalid("TextTokenizer: input table is null");
    }

    auto report_progress = [&](std::string stage,
                               std::string message,
                               double progress,
                               uint64_t processed = 0,
                               uint64_t total = 0,
                               uint64_t memory = 0) {
        if (!progress_callback_) {
            return;
        }
        PipelineOperatorProgress event;
        event.stage = std::move(stage);
        event.message = std::move(message);
        event.status = "running";
        event.progress = static_cast<float>(progress);
        event.processed_items = processed;
        event.total_items = total;
        event.estimated_memory_bytes = memory;
        progress_callback_(event);
    };

    if (output_mode_ == "decode") {
        if (vocab_file_.empty()) {
            return arrow::Status::Invalid(
                "TextTokenizer: decode output_mode requires vocab_file");
        }
        Tokenizer tokenizer = MakeTokenizer();
        if (!std::filesystem::exists(vocab_file_) ||
            !tokenizer.GetVocabulary().LoadFromFile(vocab_file_)) {
            return arrow::Status::Invalid(
                "TextTokenizer: failed to load vocab_file '" + vocab_file_ +
                "' for decode");
        }
        try {
            CheckLoadedVocabulary(tokenizer);
        } catch (const std::exception& e) {
            return arrow::Status::Invalid("TextTokenizer: ", e.what());
        }
        last_vocab_size_ = tokenizer.GetVocabulary().Size();
        return DecodeTokenRows(input, tokenizer);
    }

    if (output_mode_=="causal_windows") ARROW_RETURN_NOT_OK(ValidateWindowInput(input));
    auto text_column = input->GetColumnByName(text_col_);
    if (!text_column) {
        return arrow::Status::KeyError(
            "TextTokenizer: text column '" + text_col_ + "' not found");
    }

    std::string bad_type;
    if (!IsStringLikeColumn(text_column, bad_type)) {
        return arrow::Status::TypeError(
            "TextTokenizer: text column '" + text_col_ +
            "' must be string/large_string, got '" + bad_type + "'");
    }

    const uint64_t planned_rows =
        static_cast<uint64_t>(std::max<int64_t>(0, text_column->length()));
    const uint64_t planned_output_columns = sequence_parameter::TokenColumns(max_length_, !label_col_.empty());
    const auto preflight_estimate = EstimateDenseMaterializationMemory(
        planned_rows,
        planned_output_columns,
        static_cast<uint64_t>(sizeof(float)));
    const auto preflight_decision = EvaluateMaterializationMemory(
        preflight_estimate, GetMaterializationMemoryContext());
    const std::string preflight_message = BuildTokenizerMemoryPreflightMessage(
        preflight_estimate, preflight_decision);
    uint64_t planned_cells = 0;
    if (!CheckedMulU64(planned_rows, planned_output_columns, planned_cells)) {
        planned_cells = std::numeric_limits<uint64_t>::max();
    }
    if (progress_callback_) {
        PipelineOperatorProgress event;
        event.stage = "TextTokenizer memory preflight";
        event.message = preflight_message;
        event.status = MaterializationMemoryRiskToProgressStatus(
            preflight_decision.risk);
        event.progress = 0.03f;
        event.estimated_memory_bytes = preflight_estimate.estimated_peak_bytes;
        event.memory_risk_level = MaterializationMemoryRiskName(
            preflight_decision.risk);
        event.processed_items = 0;
        event.total_items = planned_cells;
        progress_callback_(event);
    }
    if (preflight_decision.blocked) {
        return arrow::Status::CapacityError(
            "Materialization blocked: " + preflight_message);
    }
    ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));

    report_progress("Reading text",
                    "Reading text column '" + text_col_ + "'",
                    0.05,
                    0,
                    planned_rows,
                    preflight_estimate.estimated_peak_bytes);

    std::vector<std::string> texts;
    if (!ReadColumnAsStrings(
            text_column, texts, bad_type, GetCancellationQuery())) {
        ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
        return arrow::Status::TypeError(
            "TextTokenizer: text column '" + text_col_ +
            "' must be string/large_string, got '" + bad_type + "'");
    }
    const uint64_t total_rows = static_cast<uint64_t>(texts.size());
    // The vocabulary comes from the Train rows when the pipeline run marked
    // them (TOFIX178 S0-g3); every row is encoded with it.
    const std::vector<bool> fit_row = TrainRowMask(input);
    std::vector<std::string> fit_texts;
    if (!fit_row.empty()) {
        for (size_t row = 0; row < texts.size() && row < fit_row.size(); ++row)
            if (fit_row[row]) fit_texts.push_back(texts[row]);
    }
    const std::vector<std::string>& vocab_texts = fit_row.empty() ? texts : fit_texts;
    const uint64_t estimated_token_matrix_bytes =
        preflight_estimate.estimated_peak_bytes;
    report_progress("Planning token matrix",
                    "Planning " + std::to_string(total_rows) +
                    " rows x " + std::to_string(max_length_) +
                    " token columns",
                    0.15,
                    0,
                    total_rows,
                    estimated_token_matrix_bytes);

    // Build tokenizer + vocab from the corpus. Round-trip inspection checks
    // encode/decode identity for the artifact itself, so it must not pad or
    // truncate source text by the training context length.
    Tokenizer tokenizer = MakeTokenizer();
    if (output_mode_ == "roundtrip") {
        tokenizer.SetPadding(false);
        tokenizer.SetTruncation(false);
    }

    using Audit = sample_trace::VocabularyAudit;
    Audit audit{fit_row.empty() ? Audit::Unmarked : Audit::Train, static_cast<int64_t>(vocab_texts.size()),
                static_cast<int64_t>(texts.size())};
    try {
    if (!vocab_file_.empty() && std::filesystem::exists(vocab_file_)) {
        report_progress("Loading vocabulary",
                        "Loading tokenizer vocabulary from file",
                        0.20,
                        0,
                        total_rows,
                        estimated_token_matrix_bytes);
        if (!tokenizer.GetVocabulary().LoadFromFile(vocab_file_)) {
            return arrow::Status::Invalid(
                "TextTokenizer: failed to load vocab_file '" + vocab_file_ + "'");
        }
        audit.kind = Audit::External;
        audit.fitted = 0;
    } else if (!vocab_file_.empty() && vocab_build_if_missing_) {
        report_progress("Training vocabulary",
                        "Training tokenizer vocabulary before saving",
                        0.20,
                        0,
                        total_rows,
                        estimated_token_matrix_bytes);
        tokenizer.Train(vocab_texts, min_word_freq_, max_vocab_size_);
        ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
        ARROW_RETURN_NOT_OK(SaveBuiltVocabulary(tokenizer));
    } else if (!vocab_file_.empty()) {
        return arrow::Status::Invalid(
            "TextTokenizer: vocab_file '" + vocab_file_ +
            "' does not exist. Enable vocab_build_if_missing, build it from the TextTokenizer dialog, or remove vocab_file to train in memory.");
    } else {
        report_progress("Training vocabulary",
                        "Training tokenizer vocabulary in memory",
                        0.20,
                        0,
                        total_rows,
                        estimated_token_matrix_bytes);
        tokenizer.Train(vocab_texts, min_word_freq_, max_vocab_size_);
        ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
    }
    CheckLoadedVocabulary(tokenizer);
    } catch (const std::exception& e) {
        ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
        return arrow::Status::Invalid("TextTokenizer: ", e.what());
    }
    const size_t trained_vocab_size = tokenizer.GetVocabulary().Size();
    report_progress("Vocabulary ready",
                    "Tokenizer vocabulary ready with " +
                    std::to_string(trained_vocab_size) + " entries",
                    0.35,
                    total_rows,
                    total_rows,
                    estimated_token_matrix_bytes);

    if (output_mode_ == "roundtrip") {
        last_vocab_size_ = trained_vocab_size;
        return RoundTripTextRows(texts, tokenizer);
    }

    if (output_mode_=="causal_windows" && !target_text_col_.empty()) {
        auto target_column = input->GetColumnByName(target_text_col_);
        if (!target_column) return arrow::Status::KeyError("TextTokenizer: target text column '" + target_text_col_ + "' not found");
        std::vector<std::string> targets;
        if (!ReadColumnAsStrings(target_column, targets, bad_type, GetCancellationQuery())) {
            ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
            return arrow::Status::TypeError("TextTokenizer: target text column '" + target_text_col_ +
                                            "' must be string/large_string, got '" + bad_type + "'");
        }
        if (rejected_text_col_.empty()) return BuildTokenWindows(input,texts,tokenizer,&targets);
        auto rejected_column = input->GetColumnByName(rejected_text_col_);
        if (!rejected_column) return arrow::Status::KeyError("TextTokenizer: rejected text column '" + rejected_text_col_ + "' not found");
        std::vector<std::string> rejected;
        if (!ReadColumnAsStrings(rejected_column, rejected, bad_type, GetCancellationQuery())) {
            ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
            return arrow::Status::TypeError("TextTokenizer: rejected text column '" + rejected_text_col_ +
                                            "' must be string/large_string, got '" + bad_type + "'");
        }
        return BuildTokenWindows(input,texts,tokenizer,&targets,&rejected);
    }
    if (output_mode_=="causal_windows") return BuildTokenWindows(input,texts,tokenizer);

    // Class ids first (one per row), then the token rows.
    std::vector<int> labels;
    std::vector<std::string> class_names;
    if (!label_col_.empty()) {
        auto label_column = input->GetColumnByName(label_col_);
        if (!label_column) {
            return arrow::Status::KeyError(
                "TextTokenizer: label column '" + label_col_ + "' not found");
        }
        std::string lbad;
        if (!ReadLabelColumnAsInt(
                label_column, labels, class_names, lbad,
                GetCancellationQuery())) {
            ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
            return arrow::Status::TypeError(
                "TextTokenizer: label column '" + label_col_ +
                "' has unsupported type '" + lbad + "'");
        }
        if (labels.size() != texts.size()) {
            return arrow::Status::Invalid(
                "TextTokenizer: label count (" + std::to_string(labels.size()) +
                ") differs from text count (" + std::to_string(texts.size()) + ")");
        }
    }
    ARROW_ASSIGN_OR_RAISE(auto out_table, BuildWideTable(texts, tokenizer, labels, class_names, audit,
        [&](const std::string& stage, const std::string& message, double progress, uint64_t processed,
            uint64_t total) {
            report_progress(stage, message, progress, processed, total, estimated_token_matrix_bytes);
        }));
    ARROW_ASSIGN_OR_RAISE(out_table, CarryPartition(input, out_table));
    const size_t n = static_cast<size_t>(out_table->num_rows());

    spdlog::info("TextTokenizer: {} samples tokenized, vocab_size={}, "
                 "max_length={}, classes={}",
                 n, trained_vocab_size, max_length_,
                 class_names.size());
    last_vocab_size_ = trained_vocab_size;
    report_progress("Complete",
                    "TextTokenizer materialization complete",
                    1.0,
                    static_cast<uint64_t>(n),
                    static_cast<uint64_t>(n),
                    estimated_token_matrix_bytes);
    return out_table;
}

arrow::Result<std::shared_ptr<arrow::Table>>
TextTokenizerOperator::DecodeTokenRows(
    const std::shared_ptr<arrow::Table>& input,
    Tokenizer& tokenizer) {
    if (!input) {
        return arrow::Status::Invalid("TextTokenizer: input table is null");
    }

    std::vector<std::vector<int>> rows;
    if (auto id_column = input->GetColumnByName(token_ids_col_)) {
        std::string bad_type;
        if (IsStringLikeColumn(id_column, bad_type)) {
            std::vector<std::string> id_texts;
            if (!ReadColumnAsStrings(
                    id_column, id_texts, bad_type, GetCancellationQuery())) {
                return arrow::Status::TypeError(
                    "TextTokenizer: token_ids_col '" + token_ids_col_ +
                    "' must be string/large_string, got '" + bad_type + "'");
            }
            rows.reserve(id_texts.size());
            for (size_t row = 0; row < id_texts.size(); ++row) {
                if ((row & 1023) == 0) {
                    ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
                }
                std::vector<int> ids;
                if (!ParseTokenIdList(id_texts[row], ids)) {
                    return arrow::Status::Invalid(
                        "TextTokenizer: failed to parse token_ids_col '" +
                        token_ids_col_ + "' at row " + std::to_string(row));
                }
                rows.push_back(std::move(ids));
            }
        } else if (IsTokenIdListColumnType(id_column)) {
            ARROW_ASSIGN_OR_RAISE(rows, ReadTokenIdListColumn(id_column));
        } else if (IsTokenIdColumnType(id_column)) {
            rows.reserve(static_cast<size_t>(input->num_rows()));
            for (int64_t row = 0; row < input->num_rows(); ++row) {
                ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
                ARROW_ASSIGN_OR_RAISE(const double value,
                                      NumericValueAt(id_column, row));
                ARROW_ASSIGN_OR_RAISE(
                    const int id,
                    TokenIdFromDouble(value,
                                      "TextTokenizer: token id at row " +
                                          std::to_string(row)));
                rows.push_back({id});
            }
        } else {
            return arrow::Status::TypeError(
                "TextTokenizer: token_ids_col '" + token_ids_col_ +
                "' must be string, numeric, or list<numeric>, got '" +
                id_column->type()->ToString() + "'");
        }
    } else {
        std::vector<std::shared_ptr<arrow::ChunkedArray>> token_columns;
        for (int index = 0; index < max_length_; ++index) {
            auto column = input->GetColumnByName("tok_" + std::to_string(index));
            if (!column) {
                break;
            }
            if (!IsTokenIdColumnType(column)) {
                return arrow::Status::TypeError(
                    "TextTokenizer: tok_" + std::to_string(index) +
                    " must be numeric for decode");
            }
            token_columns.push_back(std::move(column));
        }
        if (token_columns.empty()) {
            return arrow::Status::KeyError(
                "TextTokenizer: decode requires token_ids_col '" + token_ids_col_ +
                "' or wide tok_0..tok_n columns");
        }
        rows.reserve(static_cast<size_t>(input->num_rows()));
        for (int64_t row = 0; row < input->num_rows(); ++row) {
            if ((row & 1023) == 0) {
                ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
            }
            std::vector<int> ids;
            ids.reserve(token_columns.size());
            for (size_t column_index = 0; column_index < token_columns.size();
                 ++column_index) {
                ARROW_ASSIGN_OR_RAISE(const double value,
                                      NumericValueAt(token_columns[column_index], row));
                ARROW_ASSIGN_OR_RAISE(
                    const int id,
                    TokenIdFromDouble(value,
                                      "TextTokenizer: tok_" +
                                          std::to_string(column_index) +
                                          " at row " + std::to_string(row)));
                ids.push_back(id);
            }
            rows.push_back(std::move(ids));
        }
    }

    arrow::StringBuilder decoded_builder;
    arrow::StringBuilder id_builder;
    ARROW_RETURN_NOT_OK(decoded_builder.Reserve(static_cast<int64_t>(rows.size())));
    ARROW_RETURN_NOT_OK(id_builder.Reserve(static_cast<int64_t>(rows.size())));
    for (size_t row = 0; row < rows.size(); ++row) {
        if ((row & 1023) == 0) {
            ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
        }
        ARROW_RETURN_NOT_OK(decoded_builder.Append(tokenizer.Decode(rows[row])));
        ARROW_RETURN_NOT_OK(id_builder.Append(JoinTokenIds(rows[row])));
    }
    std::shared_ptr<arrow::Array> decoded_array;
    std::shared_ptr<arrow::Array> id_array;
    ARROW_RETURN_NOT_OK(decoded_builder.Finish(&decoded_array));
    ARROW_RETURN_NOT_OK(id_builder.Finish(&id_array));
    auto schema = arrow::schema({
        arrow::field("decoded_text", arrow::utf8()),
        arrow::field("token_ids", arrow::utf8()),
    });
    return arrow::Table::Make(schema, {decoded_array, id_array},
                              static_cast<int64_t>(rows.size()));
}

arrow::Result<std::shared_ptr<arrow::Table>>
TextTokenizerOperator::RoundTripTextRows(
    const std::vector<std::string>& texts,
    Tokenizer& tokenizer) {
    arrow::StringBuilder input_builder;
    arrow::StringBuilder encoded_builder;
    arrow::StringBuilder decoded_builder;
    arrow::BooleanBuilder ok_builder;
    ARROW_RETURN_NOT_OK(input_builder.Reserve(static_cast<int64_t>(texts.size())));
    ARROW_RETURN_NOT_OK(encoded_builder.Reserve(static_cast<int64_t>(texts.size())));
    ARROW_RETURN_NOT_OK(decoded_builder.Reserve(static_cast<int64_t>(texts.size())));
    ARROW_RETURN_NOT_OK(ok_builder.Reserve(static_cast<int64_t>(texts.size())));

    for (size_t row = 0; row < texts.size(); ++row) {
        if ((row & 1023) == 0) {
            ARROW_RETURN_NOT_OK(CheckCancellation(GetName()));
        }
        const std::vector<int> ids = tokenizer.Encode(texts[row]);
        const std::string decoded = tokenizer.Decode(ids);
        ARROW_RETURN_NOT_OK(input_builder.Append(texts[row]));
        ARROW_RETURN_NOT_OK(encoded_builder.Append(JoinTokenIds(ids)));
        ARROW_RETURN_NOT_OK(decoded_builder.Append(decoded));
        ARROW_RETURN_NOT_OK(ok_builder.Append(decoded == texts[row]));
    }

    std::shared_ptr<arrow::Array> input_array;
    std::shared_ptr<arrow::Array> encoded_array;
    std::shared_ptr<arrow::Array> decoded_array;
    std::shared_ptr<arrow::Array> ok_array;
    ARROW_RETURN_NOT_OK(input_builder.Finish(&input_array));
    ARROW_RETURN_NOT_OK(encoded_builder.Finish(&encoded_array));
    ARROW_RETURN_NOT_OK(decoded_builder.Finish(&decoded_array));
    ARROW_RETURN_NOT_OK(ok_builder.Finish(&ok_array));

    auto schema = arrow::schema({
        arrow::field("input_text", arrow::utf8()),
        arrow::field("encoded_ids", arrow::utf8()),
        arrow::field("decoded_text", arrow::utf8()),
        arrow::field("roundtrip_ok", arrow::boolean()),
    });
    return arrow::Table::Make(
        schema,
        {input_array, encoded_array, decoded_array, ok_array},
        static_cast<int64_t>(texts.size()));
}

} // namespace cyxwiz
