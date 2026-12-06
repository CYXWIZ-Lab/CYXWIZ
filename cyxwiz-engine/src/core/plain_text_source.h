#pragma once

// A plain text file read as a table of documents (TOFIX248): one UTF-8 text
// (a .txt, a file with no extension, or the one file in a .zip) cut into
// pieces of about N characters, each ending at a line end, one row each:
// document_id (doc000001, ...), split (one label for every row) and text.
// That is the table the Tokenizer's causal windows read. The Data Input
// dialog (Apply, the Result line) and Train (PipelineExecutor) both read the
// file here, so they make the same table.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace arrow { class Table; }

namespace cyxwiz {

struct PlainTextOptions {
    int64_t max_chars = 0;       // characters used from the start; 0 = all
    int64_t piece_chars = 2000;  // characters per row; 0 = the whole text in one row
    std::string split = "train";
    bool replace_invalid = false;  // false: bytes that are not UTF-8 stop the load
    std::string zip_member;        // a .zip: the file to read; "" = its only file
    uint64_t max_text_bytes = 0;   // 0 = a quarter of the data budget (one input's share)
};

// Node parameters: text_max_chars, text_piece_chars, text_split_label,
// text_invalid_utf8 (stop | replace) and archive_member. Missing ones take
// the defaults; a bad value is an error naming the parameter.
bool ReadPlainTextOptions(const std::map<std::string, std::string>& parameters, PlainTextOptions& options,
                          std::string& error);
void WritePlainTextOptions(const PlainTextOptions& options, std::map<std::string, std::string>& parameters);
// The keys above, for removing them when the node reads another format.
const std::vector<const char*>& PlainTextParameterKeys();
// The split labels the Tokenizer accepts.
const std::vector<const char*>& PlainTextSplitLabels();

struct PlainTextSummary {
    int64_t rows = 0;
    int64_t characters_used = 0;
    int64_t characters_total = 0;
    int64_t replaced = 0;          // invalid byte sequences replaced with U+FFFD
    uint64_t text_bytes = 0;       // UTF-8 bytes of the text used
    std::string member;            // the ZIP file read ("" for a plain file)
    std::vector<std::string> first_texts;  // the first rows' text, cut short
};

struct PlainTextTable {
    std::shared_ptr<arrow::Table> table;
    PlainTextSummary summary;
};

// Reads the file and cuts it. Throws std::runtime_error ("Text file: ...").
PlainTextTable LoadPlainTextTable(const std::filesystem::path& path, const PlainTextOptions& options,
                                  const std::function<bool()>& cancelled = {});
// The same cut without the table: rows, characters and the first rows.
PlainTextSummary SummarizePlainText(const std::filesystem::path& path, const PlainTextOptions& options,
                                    size_t sample_rows = 3, const std::function<bool()>& cancelled = {});

// The same two on bytes already in memory (the tests use these).
PlainTextTable BuildPlainTextTable(std::string bytes, const PlainTextOptions& options,
                                   const std::function<bool()>& cancelled = {});
PlainTextSummary SummarizePlainTextBytes(std::string bytes, const PlainTextOptions& options, size_t sample_rows = 3,
                                         const std::function<bool()>& cancelled = {});

std::string PlainTextDocumentId(int64_t index);  // 1 -> doc000001

// Detection hints for the dialog. A ZIP by its signature; a plain text file
// by its first 64 KiB (no NUL byte, valid UTF-8).
bool IsZipFile(const std::filesystem::path& path);
bool LooksLikePlainText(const std::filesystem::path& path);

}  // namespace cyxwiz
