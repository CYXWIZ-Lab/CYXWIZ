#pragma once

// One typed reader of numeric table columns for every tabular batcher, in
// memory and from Parquet: any of the types IsNumericBatchFeatureType takes,
// with any chunking (TOFIX222 TAB-01 / TAB-18: the in-memory multi-chunk
// reader once lacked five of the types its filter accepted, and the Parquet
// reader read only single-chunk columns and had no uint64 case; both left the
// values 0).

#include "class_label_range.h"
#include "label_column_resolver.h"

#include <arrow/api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace cyxwiz {

// Visits `count` rows of one column at their source precision, for any
// chunking: the chunk of a row is found by binary search over chunk starts.
// A row outside [0, num_rows) is left as it is.
template <typename ArrowArrayT, typename Put>
void GatherTypedColumn(const arrow::ChunkedArray& column, const int64_t* rows, size_t count, int64_t num_rows,
                       const Put& put) {
    using Value = typename ArrowArrayT::TypeClass::c_type;
    const int num_chunks = column.num_chunks();
    if (num_chunks == 1) {
        // One chunk (every in-memory CSV load, most row groups): no lookup.
        const Value* values = static_cast<const ArrowArrayT&>(*column.chunk(0)).raw_values();
        for (size_t b = 0; b < count; ++b) {
            const int64_t row = rows[b];
            if (row >= 0 && row < num_rows) put(b, values[row]);
        }
        return;
    }
    std::vector<const Value*> values(static_cast<size_t>(num_chunks));
    std::vector<int64_t> starts(static_cast<size_t>(num_chunks));
    int64_t start = 0;
    for (int c = 0; c < num_chunks; ++c) {
        const auto& chunk = column.chunk(c);
        values[static_cast<size_t>(c)] = static_cast<const ArrowArrayT&>(*chunk).raw_values();
        starts[static_cast<size_t>(c)] = start;
        start += chunk->length();
    }
    for (size_t b = 0; b < count; ++b) {
        const int64_t row = rows[b];
        if (row < 0 || row >= num_rows) continue;
        // The last chunk starting at or before `row` (empty chunks share
        // their start with the next one, so they are never picked).
        const size_t c =
            static_cast<size_t>(std::upper_bound(starts.begin(), starts.end(), row) - starts.begin()) - 1;
        put(b, values[c][row - starts[c]]);
    }
}

// A bool column (bit-packed, so no raw values) as 0 / 1: label columns only;
// IsNumericBatchFeatureType does not take bool features.
template <typename Put>
inline void GatherBoolColumn(const arrow::ChunkedArray& column, const int64_t* rows, size_t count, int64_t num_rows,
                             const Put& put) {
    std::vector<int64_t> starts;
    int64_t start = 0;
    for (const auto& chunk : column.chunks()) {
        starts.push_back(start);
        start += chunk->length();
    }
    for (size_t b = 0; b < count; ++b) {
        const int64_t row = rows[b];
        if (row < 0 || row >= num_rows || starts.empty()) continue;
        const size_t c =
            static_cast<size_t>(std::upper_bound(starts.begin(), starts.end(), row) - starts.begin()) - 1;
        const auto& values = static_cast<const arrow::BooleanArray&>(*column.chunk(static_cast<int>(c)));
        put(b, values.Value(row - starts[c]) ? 1 : 0);
    }
}

// False for a type IsNumericBatchFeatureType does not take, other than bool
// (nothing read): callers check the types first, on their own thread
// (RequireNumberColumns).
template <typename Put>
inline bool VisitNumberColumn(const arrow::ChunkedArray& column, const int64_t* rows, size_t count,
                              int64_t num_rows, const Put& put) {
    switch (column.type()->id()) {
        case arrow::Type::DOUBLE: GatherTypedColumn<arrow::DoubleArray>(column, rows, count, num_rows, put); return true;
        case arrow::Type::FLOAT: GatherTypedColumn<arrow::FloatArray>(column, rows, count, num_rows, put); return true;
        case arrow::Type::INT64: GatherTypedColumn<arrow::Int64Array>(column, rows, count, num_rows, put); return true;
        case arrow::Type::INT32: GatherTypedColumn<arrow::Int32Array>(column, rows, count, num_rows, put); return true;
        case arrow::Type::INT16: GatherTypedColumn<arrow::Int16Array>(column, rows, count, num_rows, put); return true;
        case arrow::Type::INT8: GatherTypedColumn<arrow::Int8Array>(column, rows, count, num_rows, put); return true;
        case arrow::Type::UINT64: GatherTypedColumn<arrow::UInt64Array>(column, rows, count, num_rows, put); return true;
        case arrow::Type::UINT32: GatherTypedColumn<arrow::UInt32Array>(column, rows, count, num_rows, put); return true;
        case arrow::Type::UINT16: GatherTypedColumn<arrow::UInt16Array>(column, rows, count, num_rows, put); return true;
        case arrow::Type::UINT8: GatherTypedColumn<arrow::UInt8Array>(column, rows, count, num_rows, put); return true;
        case arrow::Type::BOOL: GatherBoolColumn(column, rows, count, num_rows, put); return true;
        default: return false;
    }
}

inline bool GatherNumberColumn(const arrow::ChunkedArray& column, const int64_t* rows, size_t count,
                               int64_t num_rows, float* out, size_t stride) {
    return VisitNumberColumn(column, rows, count, num_rows,
                             [=](size_t b, auto value) { out[b * stride] = static_cast<float>(value); });
}

inline size_t TableFloatElements(size_t rows, size_t columns) {
    if (columns != 0 && rows > std::vector<float>().max_size() / columns)
        throw std::overflow_error("Table batch exceeds the Float32 buffer size limit");
    return rows * columns;
}

// Supplied roles hold targets in the original units. Both table readers
// must center those values before a Float32 cast can erase the residual.
inline void ValidateTableTargetScales(const char* batcher, size_t width, const std::vector<double>& offsets,
                                      const std::vector<double>& scales) {
    if (offsets.empty() && scales.empty()) return;
    if (offsets.size() != width || scales.size() != width)
        throw std::invalid_argument(std::string(batcher) + ": the target transform has " +
                                    std::to_string(scales.size()) + " columns, the target " + std::to_string(width));
    for (size_t i = 0; i < width; ++i) {
        if (!std::isfinite(offsets[i]) || !std::isfinite(scales[i]) || scales[i] <= 0)
            throw std::invalid_argument(std::string(batcher) + ": invalid offset or scale for target column " +
                                        std::to_string(i + 1));
    }
}

template <typename Number>
inline float TableTargetValue(const char* batcher, const std::string& name, Number value, double offset, double scale) {
    // An Int64 can still hold a residual of 1 above 2^53. Split it into
    // exactly representable pieces before subtracting a large fitted mean.
    double centered = static_cast<double>(value) - offset;
    if constexpr (std::is_integral_v<Number> && sizeof(Number) == 8) {
        if (std::abs(offset) >= 0x1p52) {
            constexpr Number base = Number{1} << 32;
            centered = (static_cast<double>(value / base) * 0x1p32 - offset) + static_cast<double>(value % base);
        }
    }
    const double scaled = centered / scale;
    if (!(std::abs(scaled) <= (std::numeric_limits<float>::max)()))
        throw std::runtime_error(std::string(batcher) + ": target column '" + name + "' exceeds Float32 range");
    const float target = static_cast<float>(scaled);
    if (centered != 0.0 && target == 0.0f)
        throw std::runtime_error(std::string(batcher) + ": target column '" + name + "' underflows Float32");
    return target;
}

// Count NaNs for the existing missing-value diagnostic. Nulls and the
// transform's width, means and positive scales were checked before gathering.
inline int64_t GatherTargetColumn(const char* batcher, const std::string& name, const arrow::ChunkedArray& column,
                                  const int64_t* rows, size_t count, int64_t num_rows, float* out, size_t stride,
                                  const std::vector<double>& offsets, const std::vector<double>& scales, size_t index) {
    const double offset = offsets.empty() ? 0.0 : offsets.at(index);
    const double scale = scales.empty() ? 1.0 : scales.at(index);
    int64_t nans = 0;
    const bool read = VisitNumberColumn(column, rows, count, num_rows, [&](size_t b, auto value) {
        if constexpr (std::is_floating_point_v<decltype(value)>) {
            if (std::isnan(value)) {
                ++nans;
                return;
            }
        }
        out[b * stride] = TableTargetValue(batcher, name, value, offset, scale);
    });
    if (!read)
        throw std::runtime_error(std::string(batcher) + ": target column '" + name + "' has type " +
                                 column.type()->ToString() + ", which training cannot read as a number");
    return nans;
}

// Nulls are checked before the gather. Return the number of NaNs for
// Parquet's per-batch missing-column diagnostic.
inline int64_t GatherClassColumn(const char* batcher, const std::string& name, const arrow::ChunkedArray& column,
                                 const int64_t* rows, size_t count, int64_t num_rows, int32_t* out) {
    int64_t nans = 0;
    const bool read = VisitNumberColumn(column, rows, count, num_rows, [&](size_t b, auto value) {
        if constexpr (std::is_floating_point_v<decltype(value)>) {
            if (std::isnan(value)) {
                ++nans;
                return;
            }
        }
        out[b] = WholeClassLabel(batcher, name, value);
    });
    if (!read)
        throw std::runtime_error(std::string(batcher) + ": label column '" + name + "' has type " +
                                 column.type()->ToString() + ", which training cannot read as a number");
    return nans;
}

// Throws, naming the column, when one of `columns` in `table` is not a number
// type the gather reads. Call it before starting worker threads: a throw
// inside a worker ends the process.
inline void RequireNumberColumns(const char* batcher, const arrow::Table& table, const std::vector<int>& columns,
                                 const char* role, bool allow_bool = false) {
    for (const int col_idx : columns) {
        if (col_idx < 0 || col_idx >= table.num_columns()) continue;
        const auto& field = table.schema()->field(col_idx);
        if (!IsNumericBatchFeatureType(field->type()) && !(allow_bool && field->type()->id() == arrow::Type::BOOL)) {
            throw std::runtime_error(std::string(batcher) + ": " + role + " column '" + field->name() +
                                     "' has type " + field->type()->ToString() +
                                     ", which training cannot read as a number");
        }
    }
}

}  // namespace cyxwiz
