#include "asset_preview.h"

#include "audio_formats.h"
#include "image_formats.h"

#include "excel_table_adapter.h"
#include "../utils/hdf5_browser.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <arrow/ipc/reader.h>
#include <parquet/arrow/reader.h>
#include <parquet/file_reader.h>
#include <parquet/properties.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>

namespace cyxwiz::assets {

namespace {

std::string Extension(const std::string& path) {
    std::string ext = std::filesystem::path(path).extension().string();
    for (auto& ch : ext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return ext;
}

bool OneOf(const std::string& ext, std::initializer_list<const char*> list) {
    for (const char* item : list)
        if (ext == item) return true;
    return false;
}

// One line of a delimited file; quoted fields keep their delimiters and "" is a quote.
std::vector<std::string> SplitDelimited(const std::string& line, char delimiter) {
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (quoted) {
            if (c == '"' && i + 1 < line.size() && line[i + 1] == '"') {
                field += '"';
                ++i;
            } else if (c == '"') {
                quoted = false;
            } else {
                field += c;
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == delimiter) {
            fields.push_back(std::move(field));
            field.clear();
        } else {
            field += c;
        }
    }
    fields.push_back(std::move(field));
    return fields;
}

bool IsNumber(const std::string& text) {
    if (text.empty()) return true;  // a missing value does not make a column text
    const char* begin = text.c_str();
    char* end = nullptr;
    std::strtod(begin, &end);
    while (end && *end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    return end != begin && end && *end == '\0';
}

void StripLineEnd(std::string& line) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
}

// Count logical records, including quoted newlines and quotes crossing blocks.
// A doubled quote flips the state twice. Unquoted blocks use a bulk count.
void CountRecords(std::string_view block, bool& quoted, int64_t& records) {
    while (!block.empty()) {
        const auto quote = block.find('"');
        const auto span = block.substr(0, quote);
        if (!quoted) records += std::count(span.begin(), span.end(), '\n');
        if (quote == std::string_view::npos) break;
        quoted = !quoted;
        block.remove_prefix(quote + 1);
    }
}

FilePeek PeekDelimited(const std::string& path, char delimiter, const PeekLimits& limits) {
    FilePeek peek;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        peek.error = "Could not open the file.";
        return peek;
    }
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    const bool exact = !ec && size <= limits.exact_count_bytes;
    const auto budget = exact ? size : limits.head_bytes;
    const auto row_limit = static_cast<size_t>(std::max(0, limits.max_rows));
    std::uintmax_t bytes = 0;
    int64_t records = 0;
    int64_t skipped = 0;
    bool quoted = false;
    char last = '\n';
    std::string record;
    char buffer[1 << 16];
    auto accept = [&] {
        StripLineEnd(record);
        if (peek.columns.empty()) {
            if (record.empty()) ++skipped;
            else {
                if (record.compare(0, 3, "\xEF\xBB\xBF") == 0) record.erase(0, 3);
                peek.columns = SplitDelimited(record, delimiter);
            }
        } else {
            auto fields = SplitDelimited(record, delimiter);
            fields.resize(peek.columns.size());
            peek.rows.push_back(std::move(fields));
        }
        record.clear();
    };
    while (bytes < budget) {
        if (limits.cancel_requested && limits.cancel_requested()) return {};
        in.read(buffer, static_cast<std::streamsize>(std::min<std::uintmax_t>(sizeof(buffer), budget - bytes)));
        if (in.bad()) {
            peek.error = "Could not read the file.";
            return peek;
        }
        if (!in.gcount()) break;
        std::string_view block(buffer, static_cast<size_t>(in.gcount()));
        last = block.back();
        const auto sample = bytes < limits.head_bytes ? limits.head_bytes - bytes : 0;
        bytes += block.size();
        // Only assemble the displayed rows. Count the rest in the same pass.
        auto head = block.substr(0, static_cast<size_t>(std::min<std::uintmax_t>(sample, block.size())));
        while (!head.empty() && (peek.columns.empty() || peek.rows.size() < row_limit)) {
            const auto newline = head.find('\n');
            const auto part = head.substr(0, newline == std::string_view::npos ? head.size() : newline + 1);
            head.remove_prefix(part.size());
            block.remove_prefix(part.size());
            quoted ^= (std::count(part.begin(), part.end(), '"') % 2 != 0);
            if (newline != std::string_view::npos && !quoted) {
                record.append(part.data(), part.size() - 1);
                accept();
                ++records;
            } else {
                record.append(part);
            }
        }
        CountRecords(block, quoted, records);
        if (in.eof()) break;
    }
    const bool complete = in.eof() || (!ec && bytes == size);
    if (complete && quoted) {
        peek.error = "The file ends inside a quoted field.";
        return peek;
    }
    if (complete && last != '\n') {
        ++records;
        if (!record.empty() && bytes <= limits.head_bytes) accept();
    }
    if (peek.columns.empty()) {
        peek.error = bytes && (!complete || bytes > limits.head_bytes)
            ? "The header exceeds the preview limit." : "The file is empty.";
        return peek;
    }
    peek.table = true;
    peek.numeric.assign(peek.columns.size(), true);
    for (const auto& row : peek.rows)
        for (size_t c = 0; c < row.size(); ++c)
            if (!IsNumber(row[c])) peek.numeric[c] = false;

    const auto rows = std::max<int64_t>(0, records - skipped - 1);
    if (complete) {
        peek.total_rows = rows;
    } else if (!ec && bytes && rows > 0) {
        peek.total_rows = static_cast<int64_t>(static_cast<double>(size) * records / bytes) - skipped - 1;
        peek.rows_estimated = true;
    }
    if (!record.empty() && (!complete || bytes > limits.head_bytes))
        peek.note = "Only complete rows within the preview limit are shown.";
    peek.ok = true;
    return peek;
}

// Columns, kinds and the first rows of an Arrow table.
void FillTablePeek(const arrow::Table& table, const PeekLimits& limits, FilePeek& peek) {
    for (const auto& field : table.schema()->fields()) {
        peek.columns.push_back(field->name());
        peek.numeric.push_back(arrow::is_integer(field->type()->id()) || arrow::is_floating(field->type()->id()));
    }
    const int64_t n = std::min<int64_t>(table.num_rows(), limits.max_rows);
    for (int64_t r = 0; r < n; ++r) {
        std::vector<std::string> row;
        row.reserve(table.num_columns());
        for (int c = 0; c < table.num_columns(); ++c) {
            auto cell = table.column(c)->GetScalar(r);
            row.push_back(!cell.ok() || !(*cell)->is_valid ? std::string() : (*cell)->ToString());
        }
        peek.rows.push_back(std::move(row));
    }
    peek.table = true;
    peek.ok = true;
}

FilePeek PeekParquet(const std::string& path, const PeekLimits& limits) {
    FilePeek peek;
    auto input = arrow::io::ReadableFile::Open(path);
    if (!input.ok()) {
        peek.error = "Could not open the file.";
        return peek;
    }
    try {
        parquet::ArrowReaderProperties properties;
        properties.set_batch_size(std::max(1, limits.max_rows));
        parquet::arrow::FileReaderBuilder builder;
        auto status = builder.Open(*input);
        if (!status.ok()) {
            peek.error = "Not a readable Parquet file: " + status.message();
            return peek;
        }
        std::unique_ptr<parquet::arrow::FileReader> reader;
        status = builder.properties(properties)->Build(&reader);
        if (!status.ok()) {
            peek.error = "Not a readable Parquet file: " + status.message();
            return peek;
        }
        peek.total_rows = reader->parquet_reader()->metadata()->num_rows();
        std::shared_ptr<arrow::Schema> schema;
        if (!reader->GetSchema(&schema).ok() || !schema) {
            peek.error = "Not a readable Parquet file: no schema";
            return peek;
        }
        auto head = arrow::Table::MakeEmpty(schema);
        // Read one small batch. Report a failed read instead of showing an empty file.
        if (reader->num_row_groups() > 0 && peek.total_rows > 0 && limits.max_rows > 0) {
            const std::vector<int> first_group{0};
            auto batches = reader->GetRecordBatchReader(first_group);
            if (!batches.ok()) {
                peek.error = "Could not open Parquet rows: " + batches.status().message();
                return peek;
            }
            std::shared_ptr<arrow::RecordBatch> batch;
            status = (*batches)->ReadNext(&batch);
            if (!status.ok()) {
                peek.error = "Could not read Parquet rows: " + status.message();
                return peek;
            }
            if (batch) head = arrow::Table::FromRecordBatches({batch});
        }
        if (!head.ok()) {
            peek.error = "Could not preview Parquet rows: " + head.status().message();
            return peek;
        }
        FillTablePeek(**head, limits, peek);
    } catch (const std::exception& e) {
        peek.error = std::string("Not a readable Parquet file: ") + e.what();
        peek.ok = false;
    }
    return peek;
}

// Arrow IPC / Feather v2: the footer gives the row count, the first record
// batch the rows; an IPC stream gives its first batch only.
FilePeek PeekArrowIpc(const std::string& path, const PeekLimits& limits) {
    FilePeek peek;
    auto input = arrow::io::ReadableFile::Open(path);
    if (!input.ok()) {
        peek.error = "Could not open the file.";
        return peek;
    }
    std::shared_ptr<arrow::RecordBatch> first;
    std::shared_ptr<arrow::Schema> schema;
    auto file_reader = arrow::ipc::RecordBatchFileReader::Open(*input);
    if (file_reader.ok()) {
        schema = (*file_reader)->schema();
        auto rows = (*file_reader)->CountRows();
        if (rows.ok()) peek.total_rows = *rows;
        if ((*file_reader)->num_record_batches() > 0) {
            auto batch = (*file_reader)->ReadRecordBatch(0);
            if (!batch.ok()) {
                peek.error = "Could not read Arrow rows: " + batch.status().message();
                return peek;
            }
            first = *batch;
        }
    } else {
        auto reopened = arrow::io::ReadableFile::Open(path);
        auto stream = reopened.ok() ? arrow::ipc::RecordBatchStreamReader::Open(*reopened)
                                    : arrow::Result<std::shared_ptr<arrow::ipc::RecordBatchStreamReader>>(
                                          reopened.status());
        if (!stream.ok()) {
            peek.error = "Not a readable Arrow / Feather file: " + file_reader.status().message();
            return peek;
        }
        schema = (*stream)->schema();
        const auto status = (*stream)->ReadNext(&first);
        if (!status.ok()) {
            peek.error = "Could not read Arrow stream rows: " + status.message();
            return peek;
        }
    }
    auto head = first ? arrow::Table::FromRecordBatches({first}) : arrow::Table::MakeEmpty(schema);
    if (!head.ok()) {
        peek.error = "Not a readable Arrow / Feather file: " + head.status().message();
        return peek;
    }
    FillTablePeek(**head, limits, peek);
    return peek;
}

// The first sheet of a small workbook (the adapter reads a sheet whole).
FilePeek PeekWorkbook(const std::string& path, const PeekLimits& limits) {
    FilePeek peek;
    peek.ok = true;
    std::error_code ec;
    const std::uintmax_t size = std::filesystem::file_size(path, ec);
    if (!ec && size > limits.max_workbook_bytes) {
        peek.note = "Large workbook: rows are read when a Data Input or Data Convert opens it.";
        return peek;
    }
    ExcelTableReadOptions options;
    std::string error;
    auto table = ReadExcelTable(path, options, error);
    if (!table) {
        peek.note = "No preview: " + (error.empty() ? std::string("the workbook could not be read") : error) + ".";
        return peek;
    }
    peek.total_rows = table->num_rows();
    FillTablePeek(*table, limits, peek);
    return peek;
}

// An HDF5 file's top-level groups and datasets (metadata only).
FilePeek PeekHdf5(const std::string& path, const PeekLimits& limits) {
    FilePeek peek;
    Hdf5BrowseRequest request;
    request.group_path = "/";
    request.limit = static_cast<uint32_t>(std::max(1, limits.max_lines));
    const Hdf5BrowsePage page = HDF5Browser::BrowsePage(path, request);
    if (page.status != Hdf5TableStatus::Ok) {
        peek.ok = true;
        peek.note = "No preview: " + (page.error.empty() ? std::string("the file could not be listed") : page.error) + ".";
        return peek;
    }
    for (const auto& entry : page.entries) {
        std::string line = entry.kind == Hdf5ObjectKind::Group ? entry.name + "/" : entry.name;
        if (entry.kind == Hdf5ObjectKind::Dataset) {
            std::string shape;
            for (const auto dim : entry.dataset.shape) shape += (shape.empty() ? "" : " x ") + std::to_string(dim);
            line += "   [" + shape + "]";
            if (!entry.dataset.source_type.empty()) line += " " + entry.dataset.source_type;
        }
        peek.lines.push_back(std::move(line));
    }
    peek.more_lines = page.total_entries > page.entries.size();
    peek.line_noun = "object";
    peek.ok = true;
    return peek;
}

FilePeek PeekText(const std::string& path, const PeekLimits& limits) {
    FilePeek peek;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        peek.error = "Could not open the file.";
        return peek;
    }
    std::string line;
    char block[4096];
    std::uintmax_t remaining = limits.head_bytes;
    const auto limit = static_cast<size_t>(std::max(0, limits.max_lines));
    auto append_line = [&] {
        StripLineEnd(line);
        if (line.size() > 400) line.replace(400, std::string::npos, "...");
        peek.lines.push_back(std::move(line));
        line.clear();
    };
    while (remaining && !peek.more_lines) {
        if (limits.cancel_requested && limits.cancel_requested()) return {};
        in.read(block, static_cast<std::streamsize>(std::min<std::uintmax_t>(remaining, sizeof(block))));
        if (in.bad()) {
            peek.error = "Could not read the file.";
            return peek;
        }
        std::string_view data(block, static_cast<size_t>(in.gcount()));
        remaining -= data.size();
        while (!data.empty()) {
            if (peek.lines.size() == limit) {
                peek.more_lines = true;
                break;
            }
            const auto end = data.find('\n');
            const auto part = data.substr(0, end);
            line.append(part.substr(0, 402 - line.size()));
            if (end == std::string_view::npos) break;
            append_line();
            data.remove_prefix(end + 1);
        }
        if (in.eof()) break;
    }
    if (!remaining && !peek.more_lines) {
        std::error_code ec;
        peek.more_lines = std::filesystem::file_size(path, ec) > limits.head_bytes || ec;
    }
    if (!line.empty()) {
        if (peek.more_lines && line.size() <= 400) line += "...";
        append_line();
    }
    peek.ok = true;
    return peek;
}

std::string WithThousands(int64_t value) {
    std::string digits = std::to_string(value);
    for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<size_t>(i), ",");
    return digits;
}

}  // namespace

FileKind KindOfPath(const std::string& path, bool is_directory) {
    if (is_directory) return FileKind::Folder;
    const std::string ext = Extension(path);
    if (OneOf(ext, {".csv", ".tsv", ".tab"})) return FileKind::Table;
    if (OneOf(ext, {".xlsx", ".xls"})) return FileKind::Spreadsheet;
    if (OneOf(ext, {".parquet", ".pq", ".arrow", ".feather", ".fea", ".ipc", ".h5", ".hdf5", ".hdf"})) return FileKind::Columnar;
    if (OneOf(ext, {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf"})) return FileKind::Config;
    if (OneOf(ext, {".py", ".pyw", ".cyx"})) return FileKind::Python;
    if (ext == ".ipynb") return FileKind::Notebook;
    if (ext == ".cyxgraph") return FileKind::Graph;
    if (OneOf(ext, {".onnx", ".pt", ".pth", ".safetensors", ".bin", ".ckpt", ".checkpoint", ".gguf", ".lora"}))
        return FileKind::Model;
    if (image_formats::IsImageExtension(ext)) return FileKind::Image;
    if (audio_formats::IsAudioExtension(ext)) return FileKind::Audio;
    if (OneOf(ext, {".mp4", ".avi", ".mov", ".mkv", ".webm"})) return FileKind::Video;
    if (OneOf(ext, {".txt", ".md", ".log", ".rst"})) return FileKind::Text;
    if (OneOf(ext, {".dll", ".so", ".dylib"})) return FileKind::Plugin;
    return FileKind::Other;
}

std::string TypeLabel(const std::string& path, bool is_directory) {
    if (is_directory) return "Folder";
    std::string ext = std::filesystem::path(path).extension().string();
    if (ext.size() < 2) return "File";
    ext.erase(0, 1);
    for (auto& ch : ext) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    return ext;
}

bool PeeksAsTable(const std::string& path) {
    return OneOf(Extension(path), {".csv", ".tsv", ".tab", ".parquet", ".pq", ".arrow", ".feather", ".fea", ".ipc", ".xlsx"});
}

bool PeeksAsText(FileKind kind) {
    return kind == FileKind::Config || kind == FileKind::Python || kind == FileKind::Text;
}

bool OpensInScriptEditor(const std::string& path) {
    const FileKind kind = KindOfPath(path, false);
    return kind == FileKind::Table || kind == FileKind::Notebook || PeeksAsText(kind);
}

FilePeek PeekFile(const std::string& path, const PeekLimits& limits) {
    const std::string ext = Extension(path);
    if (ext == ".csv") return PeekDelimited(path, ',', limits);
    if (OneOf(ext, {".tsv", ".tab"})) return PeekDelimited(path, '\t', limits);
    if (OneOf(ext, {".parquet", ".pq"})) return PeekParquet(path, limits);
    if (OneOf(ext, {".arrow", ".feather", ".fea", ".ipc"})) return PeekArrowIpc(path, limits);
    if (ext == ".xlsx") return PeekWorkbook(path, limits);
    if (OneOf(ext, {".h5", ".hdf5", ".hdf"})) return PeekHdf5(path, limits);
    if (ext == ".xls") {
        FilePeek old;
        old.ok = true;
        old.note = "Only .xlsx workbooks can be previewed.";
        return old;
    }
    if (PeeksAsText(KindOfPath(path, false))) return PeekText(path, limits);
    FilePeek none;
    none.ok = true;  // nothing to show beyond the file's details
    return none;
}

std::string SummaryLine(const std::string& type_label, const std::string& size_text, const FilePeek& peek) {
    std::string line = type_label;
    if (!size_text.empty()) line += " \xC2\xB7 " + size_text;
    if (peek.ok && peek.table) {
        if (peek.total_rows >= 0)
            line += " \xC2\xB7 " + std::string(peek.rows_estimated ? "about " : "") + WithThousands(peek.total_rows) +
                    (peek.total_rows == 1 ? " row" : " rows");
        line += " \xC2\xB7 " + std::to_string(peek.columns.size()) + (peek.columns.size() == 1 ? " column" : " columns");
    } else if (peek.ok && !peek.lines.empty() && !peek.more_lines) {
        line += " \xC2\xB7 " + std::to_string(peek.lines.size()) + " " + peek.line_noun +
                (peek.lines.size() == 1 ? "" : "s");
    }
    return line;
}

}  // namespace cyxwiz::assets
