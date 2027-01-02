#pragma once

#include <arrow/array.h>
#include <arrow/array/builder_binary.h>
#include <arrow/buffer.h>
#include <arrow/csv/options.h>
#include <arrow/csv/reader.h>
#include <arrow/io/api.h>
#include <arrow/record_batch.h>
#include <arrow/type.h>

#include <algorithm>
#include <cctype>
#include <functional>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyxwiz {

using CsvProgressCallback =
    std::function<bool(float, const std::string&)>;

// What Arrow says of the line or the cell it could not read ("Row #17: Expected
// 4 columns, got 5: ..."), on one line; empty when it names none.
inline std::string CsvProblemText(const std::string& arrow_error) {
    constexpr size_t kMost = 240;
    constexpr std::string_view kLine = "CSV parse error: ";
    size_t from = arrow_error.find(kLine);
    if (from != std::string::npos) from += kLine.size();
    else from = arrow_error.find("In CSV column");
    if (from == std::string::npos) return {};
    std::string text = arrow_error.substr(from, arrow_error.find_first_of("\r\n", from) - from);
    if (text.size() <= kMost) return text;
    size_t end = kMost;  // not inside a character
    while (end > 0 && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) --end;
    return text.substr(0, end) + "...";
}

inline const std::vector<std::string>& DefaultTabularMissingValueTokens() {
    // Arrow already recognizes common NULL spellings. Lowercase "na" is a
    // frequent numeric-table sentinel that is not included in every Arrow
    // release, so tabular ingestion adds it explicitly.
    static const std::vector<std::string> tokens = {"na"};
    return tokens;
}

inline std::vector<std::string> ParseMissingValueTokens(
    const std::string& comma_separated) {
    std::vector<std::string> tokens;
    size_t start = 0;
    while (start <= comma_separated.size()) {
        const size_t end = comma_separated.find(',', start);
        std::string token = comma_separated.substr(
            start, end == std::string::npos ? std::string::npos : end - start);
        const auto first = std::find_if_not(
            token.begin(), token.end(),
            [](unsigned char c) { return std::isspace(c) != 0; });
        const auto last = std::find_if_not(
            token.rbegin(), token.rend(),
            [](unsigned char c) { return std::isspace(c) != 0; }).base();
        if (first < last) {
            token = std::string(first, last);
            if (std::find(tokens.begin(), tokens.end(), token) == tokens.end()) {
                tokens.push_back(std::move(token));
            }
        }
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    return tokens;
}

// Data Input's quote character: '\0' reads quotes as ordinary characters.
inline void ApplyCsvQuoteChar(arrow::csv::ParseOptions& options, char quote_char) {
    options.quoting = quote_char != '\0';
    if (options.quoting) options.quote_char = quote_char;
}

// The node's quote_char parameter: one character; empty means no quoting;
// absent means '"'.
inline char QuoteCharFromParameter(const std::string* value) {
    if (!value) return '"';
    return value->empty() ? '\0' : value->front();
}

// Arrow has one list of the words for a missing value, and a column of texts may
// hold one of them as a text ("nan", "NA"). A column in `as_written`, whose type
// on the Data Input reads texts (TypeOfData::as_written), is a text column whatever
// its cells look like ("007"), and only an empty cell and the words of the Data
// Input's own list are missing in it.
struct TabularConvertOptions : arrow::csv::ConvertOptions {
    std::vector<std::string> as_written;
    std::vector<std::string> own_missing;
};

inline TabularConvertOptions MakeTabularCsvConvertOptions(
    const std::vector<std::string>& additional_null_values =
        DefaultTabularMissingValueTokens(),
    char decimal_point = '.',
    const std::vector<std::string>& as_written = {}) {
    TabularConvertOptions options{arrow::csv::ConvertOptions::Defaults(), as_written, additional_null_values};
    options.own_missing.emplace_back();
    options.decimal_point = decimal_point;
    for (const auto& value : additional_null_values) {
        if (!value.empty() &&
            std::find(options.null_values.begin(), options.null_values.end(), value) ==
                options.null_values.end()) {
            options.null_values.push_back(value);
        }
    }
    // If inference legitimately chooses string, configured missing tokens
    // still become null rather than surviving as literal sentinel values. With
    // columns as written the reader does that, a column at a time.
    options.strings_can_be_null = as_written.empty();
    for (const std::string& column : as_written) options.column_types[column] = arrow::utf8();
    return options;
}

inline size_t PromoteInferredCsvIntegersToDouble(
    const std::shared_ptr<arrow::Schema>& inferred_schema,
    arrow::csv::ConvertOptions& options) {
    if (!inferred_schema) return 0;

    size_t promoted = 0;
    for (const auto& field : inferred_schema->fields()) {
        if (!field || !arrow::is_integer(field->type()->id())) continue;
        options.column_types[field->name()] = arrow::float64();
        ++promoted;
    }
    return promoted;
}

inline bool CsvSourceSamplesContainDecimalValues(
    const std::string& path,
    char decimal_point,
    int64_t minimum_source_bytes = 64LL * 1024 * 1024,
    size_t sample_bytes = 256 * 1024,
    int sample_count = 12) {
    if (path.empty() || decimal_point == '\0' || sample_bytes == 0 ||
        sample_count <= 0) {
        return false;
    }

    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input.is_open()) return false;
    const std::streamoff source_size = input.tellg();
    if (source_size <= minimum_source_bytes) return false;

    auto contains_decimal_number = [decimal_point](const std::string& bytes) {
        for (size_t i = 1; i + 1 < bytes.size(); ++i) {
            if (bytes[i] != decimal_point) continue;
            const auto before = static_cast<unsigned char>(bytes[i - 1]);
            const auto after = static_cast<unsigned char>(bytes[i + 1]);
            if (std::isdigit(before) != 0 && std::isdigit(after) != 0) {
                return true;
            }
        }
        return false;
    };

    std::string sample(sample_bytes, '\0');
    for (int index = 1; index <= sample_count; ++index) {
        const std::streamoff offset =
            (source_size * index) / (sample_count + 1);
        input.clear();
        input.seekg(offset);
        if (!input.good()) continue;

        // Discard the partial record at the seek position. CSV sources with
        // embedded newlines remain safe because this scan only answers the
        // conservative question "do later source regions contain decimals?"
        std::string partial;
        std::getline(input, partial);
        input.read(sample.data(), static_cast<std::streamsize>(sample.size()));
        sample.resize(static_cast<size_t>(input.gcount()));
        if (contains_decimal_number(sample)) return true;
        sample.resize(sample_bytes);
    }
    return false;
}

// Sees every byte a CSV reader takes from its source, in order (TOFIX157: the
// source's digest while it is converted). `restart` is called each time the
// source is opened again; the bytes after it are the ones that count.
struct CsvSourceObserver {
    std::function<void()> restart;
    std::function<void(const uint8_t*, int64_t)> bytes;
};

// An input stream that hands what it reads to an observer.
class ObservedInputStream : public arrow::io::InputStream {
public:
    ObservedInputStream(std::shared_ptr<arrow::io::InputStream> input, const CsvSourceObserver* observer)
        : input_(std::move(input)), observer_(observer) {}
    arrow::Status Close() override { return input_->Close(); }
    bool closed() const override { return input_->closed(); }
    arrow::Result<int64_t> Tell() const override { return input_->Tell(); }
    arrow::Result<int64_t> Read(int64_t nbytes, void* out) override {
        ARROW_ASSIGN_OR_RAISE(const int64_t n, input_->Read(nbytes, out));
        if (n > 0) observer_->bytes(static_cast<const uint8_t*>(out), n);
        return n;
    }
    arrow::Result<std::shared_ptr<arrow::Buffer>> Read(int64_t nbytes) override {
        ARROW_ASSIGN_OR_RAISE(auto buffer, input_->Read(nbytes));
        if (buffer && buffer->size() > 0) observer_->bytes(buffer->data(), buffer->size());
        return buffer;
    }

private:
    std::shared_ptr<arrow::io::InputStream> input_;
    const CsvSourceObserver* observer_;
};

// The source as a reader reads it: observed when an observer is given.
inline std::shared_ptr<arrow::io::InputStream> ObservedCsvSource(std::shared_ptr<arrow::io::ReadableFile> file,
                                                                 const CsvSourceObserver* observer) {
    if (!observer || !observer->bytes) return file;
    if (observer->restart) observer->restart();
    return std::make_shared<ObservedInputStream>(std::move(file), observer);
}

// A table's text columns with their missing cells, each by its own list.
class MissingTextReader final : public arrow::RecordBatchReader {
public:
    MissingTextReader(std::shared_ptr<arrow::RecordBatchReader> reader, TabularConvertOptions options)
        : reader_(std::move(reader)), options_(std::move(options)) {}
    std::shared_ptr<arrow::Schema> schema() const override { return reader_->schema(); }
    arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch>* out) override {
        ARROW_RETURN_NOT_OK(reader_->ReadNext(out));
        if (!*out) return arrow::Status::OK();
        arrow::ArrayVector columns = (*out)->columns();
        for (int c = 0; c < (*out)->num_columns(); ++c) {
            const auto& written = options_.as_written;
            const bool own = std::find(written.begin(), written.end(), (*out)->column_name(c)) != written.end();
            const auto& missing = own ? options_.own_missing : options_.null_values;
            auto& column = columns[static_cast<size_t>(c)];
            if (column->type_id() == arrow::Type::STRING) {
                ARROW_ASSIGN_OR_RAISE(column, WithMissing<arrow::StringBuilder>(column, missing));
            } else if (column->type_id() == arrow::Type::BINARY) {
                ARROW_ASSIGN_OR_RAISE(column, WithMissing<arrow::BinaryBuilder>(column, missing));
            }
        }
        *out = arrow::RecordBatch::Make((*out)->schema(), (*out)->num_rows(), std::move(columns));
        return arrow::Status::OK();
    }

private:
    template <class Builder>
    static arrow::Result<std::shared_ptr<arrow::Array>> WithMissing(const std::shared_ptr<arrow::Array>& column, const std::vector<std::string>& missing) {
        const auto& cells = static_cast<const arrow::BinaryArray&>(*column);
        const auto is_missing = [&](int64_t row) { return std::find(missing.begin(), missing.end(), cells.GetView(row)) != missing.end(); };
        int64_t first = 0;
        while (first < cells.length() && !is_missing(first)) ++first;
        if (first == cells.length()) return column;
        Builder builder;
        ARROW_RETURN_NOT_OK(builder.Reserve(cells.length()));
        ARROW_RETURN_NOT_OK(builder.ReserveData(cells.total_values_length()));
        for (int64_t row = 0; row < cells.length(); ++row) {
            if (row >= first && is_missing(row))
                builder.UnsafeAppendNull();
            else
                builder.UnsafeAppend(cells.GetView(row));
        }
        return builder.Finish();
    }

    std::shared_ptr<arrow::RecordBatchReader> reader_;
    TabularConvertOptions options_;
};

inline arrow::Result<std::shared_ptr<arrow::RecordBatchReader>>
MakeStableCsvStreamingReader(
    const std::string& path,
    const arrow::csv::ReadOptions& read_options,
    const arrow::csv::ParseOptions& parse_options,
    TabularConvertOptions convert_options,
    size_t* promoted_integer_columns = nullptr,
    bool promote_inferred_integers = false,
    std::shared_ptr<arrow::io::ReadableFile>* input_source = nullptr,
    const CsvSourceObserver* observer = nullptr) {
    if (promoted_integer_columns) {
        *promoted_integer_columns = 0;
    }
    auto input_result = arrow::io::ReadableFile::Open(path);
    if (!input_result.ok()) return input_result.status();
    auto input = input_result.ValueOrDie();
    if (input_source) *input_source = input;

    auto reader_result = arrow::csv::StreamingReader::Make(
        arrow::io::default_io_context(),
        ObservedCsvSource(input, observer),
        read_options,
        parse_options,
        convert_options);
    if (!reader_result.ok()) return reader_result.status();

    const auto with_missing = [&convert_options](std::shared_ptr<arrow::RecordBatchReader> reader) {
        return convert_options.as_written.empty() ? reader : std::make_shared<MissingTextReader>(std::move(reader), convert_options);
    };
    auto reader = reader_result.ValueOrDie();
    if (!promote_inferred_integers) return with_missing(std::move(reader));

    const size_t promoted = PromoteInferredCsvIntegersToDouble(
        reader->schema(), convert_options);
    if (promoted_integer_columns) {
        *promoted_integer_columns = promoted;
    }
    if (promoted == 0) return with_missing(std::move(reader));

    // Reopen after the bounded inference block and parse the complete source
    // against the stable numeric schema. This prevents a column that starts
    // with integral values from failing when decimals appear in later blocks.
    input_result = arrow::io::ReadableFile::Open(path);
    if (!input_result.ok()) return input_result.status();
    input = input_result.ValueOrDie();
    if (input_source) *input_source = input;
    ARROW_ASSIGN_OR_RAISE(reader, arrow::csv::StreamingReader::Make(
        arrow::io::default_io_context(),
        ObservedCsvSource(input, observer),
        read_options,
        parse_options,
        convert_options));
    return with_missing(std::move(reader));
}

inline std::string MissingValueTokensSignature(
    const std::vector<std::string>& tokens) {
    std::string signature;
    for (const auto& token : tokens) {
        signature += std::to_string(token.size());
        signature += ':';
        signature += token;
        signature += ';';
    }
    return signature;
}

} // namespace cyxwiz
