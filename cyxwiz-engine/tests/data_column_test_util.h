#pragma once

// Arrow columns and tables for the tests of the types of data, the pins and
// their readers: small columns from their cells, a null for a cell left out.

#include <arrow/api.h>

#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace data_columns_test {

inline int failures = 0;

inline void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

// What `run` throws; empty when it does not.
template <typename Run>
std::string Refusal(Run&& run) {
    try {
        run();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

inline bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

using Column = std::shared_ptr<arrow::ChunkedArray>;

inline void Must(const arrow::Status& status) {
    if (!status.ok()) throw std::runtime_error(status.ToString());
}

template <typename Builder>
std::shared_ptr<arrow::Array> Finished(Builder& builder) {
    std::shared_ptr<arrow::Array> made;
    Must(builder.Finish(&made));
    return made;
}

template <typename Builder, typename Value>
Column Cells(const std::vector<std::optional<Value>>& cells) {
    Builder builder;
    for (const auto& cell : cells) Must(cell ? builder.Append(*cell) : builder.AppendNull());
    return std::make_shared<arrow::ChunkedArray>(Finished(builder));
}

inline Column Texts(const std::vector<std::optional<std::string>>& cells) { return Cells<arrow::StringBuilder, std::string>(cells); }
inline Column Whole(const std::vector<std::optional<int64_t>>& cells) { return Cells<arrow::Int64Builder, int64_t>(cells); }
inline Column Reals(const std::vector<std::optional<double>>& cells) { return Cells<arrow::DoubleBuilder, double>(cells); }
inline Column Flags(const std::vector<std::optional<bool>>& cells) { return Cells<arrow::BooleanBuilder, bool>(cells); }

// A list a row; no row for a list left out.
template <typename Builder, typename Value>
Column Lists(const std::vector<std::optional<std::vector<Value>>>& cells) {
    auto values = std::make_shared<Builder>();
    arrow::ListBuilder builder(arrow::default_memory_pool(), values);
    for (const auto& cell : cells) {
        if (!cell) {
            Must(builder.AppendNull());
            continue;
        }
        Must(builder.Append());
        for (const Value value : *cell) Must(values->Append(value));
    }
    return std::make_shared<arrow::ChunkedArray>(Finished(builder));
}

// Texts held once and named by their number (pandas' category).
inline Column Names(const std::vector<std::optional<std::string>>& cells) {
    // By hand: Arrow's dictionary builder warns of unreachable code when inlined.
    std::map<std::string, int8_t> numbers;
    arrow::StringBuilder names;
    arrow::Int8Builder rows;
    for (const auto& cell : cells) {
        if (!cell) {
            Must(rows.AppendNull());
            continue;
        }
        const auto [name, added] = numbers.emplace(*cell, static_cast<int8_t>(numbers.size()));
        if (added) Must(names.Append(*cell));
        if (numbers.size() > 127) throw std::runtime_error("too many names for this helper");
        Must(rows.Append(name->second));
    }
    const auto made = arrow::DictionaryArray::FromArrays(Finished(rows), Finished(names));
    Must(made.status());
    return std::make_shared<arrow::ChunkedArray>(*made);
}

// The same cells in several chunks, an empty one among them, each a slice of
// the whole, so offsets are not 0.
inline Column InChunks(const Column& column, int64_t rows) {
    arrow::ArrayVector chunks;
    const auto whole = column->chunk(0);
    for (int64_t at = 0; at < whole->length(); at += rows) {
        chunks.push_back(whole->Slice(at, rows));
        chunks.push_back(whole->Slice(at, 0));
    }
    return std::make_shared<arrow::ChunkedArray>(std::move(chunks), column->type());
}

inline std::shared_ptr<arrow::Table> TableOf(const std::vector<std::pair<std::string, Column>>& columns) {
    arrow::FieldVector fields;
    std::vector<Column> data;
    for (const auto& [name, column] : columns) {
        fields.push_back(arrow::field(name, column->type()));
        data.push_back(column);
    }
    return arrow::Table::Make(arrow::schema(std::move(fields)), std::move(data));
}

}  // namespace data_columns_test
