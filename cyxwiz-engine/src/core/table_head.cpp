#include "table_head.h"

#include "csv_ingestion_options.h"
#include "data_types.h"
#include "json_lines_reader.h"
#include "path_text.h"

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/reader.h>
#include <parquet/arrow/reader.h>
#include <parquet/file_reader.h>
#include <parquet/properties.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <vector>

namespace cyxwiz {

namespace {

constexpr int64_t kCsvBytes = 8 * 1024 * 1024;
constexpr int64_t kJsonBytes = 4 * 1024 * 1024;
constexpr int64_t kMostRows = 20000;
constexpr int64_t kMostCells = 4'000'000;

TableHead Refused(std::string problem) {
    TableHead head;
    head.problem = std::move(problem);
    return head;
}

int64_t FileBytes(const std::string& path) {
    std::error_code error;
    const auto bytes = std::filesystem::file_size(PathFromText(path), error);
    return error ? 0 : static_cast<int64_t>(bytes);
}

// One block of the reader the load uses.
TableHead ReadCsvHead(const TableHeadSource& source) {
    const int64_t bytes = FileBytes(source.path);
    auto read = arrow::csv::ReadOptions::Defaults();
    read.skip_rows = source.skip_rows;
    read.use_threads = false;
    // The types are those of the reader's first block: the load of some rows
    // keeps the block the reader has.
    const int64_t block = std::min<int64_t>(std::max<int64_t>(1, bytes), source.max_rows > 0 ? read.block_size : kCsvBytes);
    read.block_size = static_cast<int32_t>(block);
    read.autogenerate_column_names = !source.has_header;
    auto parse = arrow::csv::ParseOptions::Defaults();
    parse.newlines_in_values = true;
    parse.delimiter = source.format == "tsv" ? '\t' : source.delimiter;
    ApplyCsvQuoteChar(parse, source.quote_char);
    const auto reader = MakeStableCsvStreamingReader(
        source.path, read, parse,
        MakeTabularCsvConvertOptions(ParseMissingValueTokens(source.missing_value_tokens), source.decimal_point, source.as_written));
    if (!reader.ok()) return Refused("The file cannot be read as a table: " + reader.status().message());

    std::vector<std::shared_ptr<arrow::RecordBatch>> batches(1);
    if (const auto status = (*reader)->ReadNext(&batches[0]); !status.ok())
        return Refused("The rows of the file cannot be read: " + status.message());
    if (!batches[0]) batches.clear();
    const auto table = arrow::Table::FromRecordBatches((*reader)->schema(), batches);
    if (!table.ok()) return Refused("The rows of the file cannot be read: " + table.status().message());
    TableHead head;
    head.table = *table;
    if (bytes <= block) head.rows_in_all = head.table->num_rows();
    if (source.max_rows > 0 && head.table->num_rows() >= source.max_rows) {
        head.table = head.table->Slice(0, source.max_rows);
        head.rows_in_all = source.max_rows;
    }
    return head;
}

TableHead ReadJsonHead(const TableHeadSource& source) {
    if (!source.json_lines && std::filesystem::path(PathFromText(source.path)).extension() != ".jsonl")
        return Refused("A table is read from JSON Lines, one object a line (.jsonl), not from plain JSON.");
    std::ifstream in(PathFromText(source.path), std::ios::binary);
    if (!in) return Refused("Could not open the file.");
    std::string text(static_cast<size_t>(std::min(FileBytes(source.path), kJsonBytes)), '\0');
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    text.resize(static_cast<size_t>(in.gcount()));
    const bool whole = in.peek() == std::ifstream::traits_type::eof();
    if (!whole) {
        const size_t end = text.rfind('\n');
        if (end == std::string::npos) return Refused("The first row of the file is too long to look at. Apply reads it.");
        text.resize(end + 1);
    }
    TableHead head;
    head.table = ReadJsonLinesTable(std::make_shared<arrow::io::BufferReader>(arrow::Buffer::FromString(std::move(text))),
                                    source.path, false, head.problem);
    if (head.table && whole) head.rows_in_all = head.table->num_rows();
    return head;
}

}  // namespace

bool TableHead::Whole() const { return table && rows_in_all == table->num_rows(); }

bool HasTableHead(const std::string& format) {
    return format == "csv" || format == "tsv" || format == "json" || format == "parquet" || format == "feather" || format == "arrow";
}

TableHead ReadParquetHead(const std::string& path, int64_t max_rows, int groups) {
    const auto input = arrow::io::ReadableFile::Open(path);
    if (!input.ok()) return Refused("Could not open the file.");
    const auto unreadable = [](const arrow::Status& status) { return Refused("Not a readable Parquet file: " + status.message()); };
    TableHead head;
    try {
        parquet::ReaderProperties pages;
        pages.enable_buffered_stream();
        parquet::arrow::FileReaderBuilder builder;
        if (const auto status = builder.Open(*input, pages); !status.ok()) return unreadable(status);
        const auto metadata = builder.raw_reader()->metadata();
        const int in_file = metadata->num_row_groups();
        if (max_rows <= 0) max_rows = std::clamp(kMostCells / std::max(1, metadata->num_columns()), static_cast<int64_t>(ColumnSample::kSampleRows), kMostRows);
        groups = std::min(groups, in_file);
        parquet::ArrowReaderProperties properties;
        properties.set_pre_buffer(false);
        properties.set_batch_size(std::max<int64_t>(1, max_rows / std::max(1, groups)));
        std::unique_ptr<parquet::arrow::FileReader> reader;
        if (const auto status = builder.properties(properties)->Build(&reader); !status.ok()) return unreadable(status);
        std::shared_ptr<arrow::Schema> schema;
        if (const auto status = reader->GetSchema(&schema); !status.ok()) return unreadable(status);

        std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
        for (int i = 0; i < groups; ++i) {
            const auto rows = reader->GetRecordBatchReader(std::vector<int>{static_cast<int>(static_cast<int64_t>(i) * in_file / groups)});
            if (!rows.ok()) return Refused("Could not open Parquet rows: " + rows.status().message());
            std::shared_ptr<arrow::RecordBatch> batch;
            if (const auto status = (*rows)->ReadNext(&batch); !status.ok()) return Refused("Could not read Parquet rows: " + status.message());
            if (batch) batches.push_back(std::move(batch));
        }
        const auto table = arrow::Table::FromRecordBatches(schema, batches);
        if (!table.ok()) return unreadable(table.status());
        head.table = *table;
        head.rows_in_all = metadata->num_rows();
    } catch (const std::exception& e) {
        return Refused(std::string("Not a readable Parquet file: ") + e.what());
    }
    return head;
}

TableHead ReadArrowHead(const std::string& path, int64_t max_rows) {
    // Mapped: of an uncompressed file only the rows looked at are read.
    const auto input = arrow::io::MemoryMappedFile::Open(path, arrow::io::FileMode::READ);
    if (!input.ok()) return Refused("Could not open the file.");
    TableHead head;
    std::shared_ptr<arrow::RecordBatch> first;
    std::shared_ptr<arrow::Schema> schema;
    if (const auto file = arrow::ipc::RecordBatchFileReader::Open(*input); file.ok()) {
        schema = (*file)->schema();
        if (const auto rows = (*file)->CountRows(); rows.ok()) head.rows_in_all = *rows;
        if ((*file)->num_record_batches() > 0) {
            const auto batch = (*file)->ReadRecordBatch(0);
            if (!batch.ok()) return Refused("Could not read Arrow rows: " + batch.status().message());
            first = *batch;
        }
    } else {
        if (const auto status = (*input)->Seek(0); !status.ok()) return Refused("Could not open the file.");
        const auto stream = arrow::ipc::RecordBatchStreamReader::Open(*input);
        if (!stream.ok()) return Refused("Not a readable Arrow / Feather file: " + file.status().message());
        schema = (*stream)->schema();
        if (const auto status = (*stream)->ReadNext(&first); !status.ok()) return Refused("Could not read Arrow stream rows: " + status.message());
    }
    std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
    if (first) {
        batches.push_back(first->Slice(0, max_rows));
        // The reader takes the places of the cells as the file gives them.
        if (const auto status = batches.back()->ValidateFull(); !status.ok()) return Refused("The rows of the file are damaged: " + status.message());
    }
    const auto table = arrow::Table::FromRecordBatches(schema, batches);
    if (!table.ok()) return Refused("Not a readable Arrow / Feather file: " + table.status().message());
    head.table = *table;
    return head;
}

TableHead ReadTableHead(const TableHeadSource& source) {
    if (source.format == "csv" || source.format == "tsv") return ReadCsvHead(source);
    if (source.format == "json") return ReadJsonHead(source);
    if (source.format == "parquet") return ReadParquetHead(source.path, 0, 4);
    if (source.format == "feather" || source.format == "arrow") return ReadArrowHead(source.path, kMostRows);
    return Refused("A file of this type is read when it is applied.");
}

}  // namespace cyxwiz
