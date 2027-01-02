#include "normalize_from_training.h"

#include "arrow_number.h"
#include "count_text.h"
#include "dataset_batcher.h"
#include "held_training_input.h"
#include "model_row_prediction.h"
#include "normalize_divisor.h"
#include "path_text.h"
#include "normalize_statistics.h"
#include "parquet_backed_dataset.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

const char* const kNormalizeFromTrainingNote =
    "Measured at the start of every run from the training part of the split only; validation and test use the "
    "same values. Changing the split or the steps before Normalize changes them at the next run.";

std::string NormalizeCannotMeasureWords(const std::string& why) {
    return "Normalize cannot measure this data's training rows (" + why +
           "): choose Statistics: Same for every channel and type the mean and std";
}

const char* const kNormalizeTrainingNotForAudio =
    "From the training rows is not for audio: it would count each clip's padding. Use Per bin (measured on the "
    "training clips' own frames, after a feature node) or Per clip.";

std::string NormalizeEachColumnNeedsTableWords(const std::string& data, bool images) {
    return "Per: Each column needs a table (one mean and std per feature column): this graph's data is " + data +
           (images ? ". Choose Per: One value or Each channel." : ". Choose Per: One value.");
}

std::string NormalizeMeasureRefusal(DatasetStorageKind train_storage, bool sequence_batches, bool sparse_features) {
    if (train_storage == DatasetStorageKind::AudioCached) return kNormalizeTrainingNotForAudio;
    if (sequence_batches) return NormalizeCannotMeasureWords("sequence batches of tokens");
    if (sparse_features || train_storage == DatasetStorageKind::SparseFeatureCSR)
        return NormalizeCannotMeasureWords("sparse features");
    return {};
}

namespace {

constexpr size_t kFirstItems = 64;             // Train items in the first read
constexpr size_t kValuesPerRead = 1 << 24;     // about this many values per later read
constexpr size_t kMaxItemsPerRead = 1 << 16;

std::string Now() {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &now);
#else
    localtime_r(&now, &tm);
#endif
    char text[32];
    std::strftime(text, sizeof(text), "%Y-%m-%d %H:%M", &tm);
    return text;
}

std::string Fixed4(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.4f", value);
    return text;
}

std::vector<float> ToFloats(const std::vector<double>& values) {
    std::vector<float> out;
    out.reserve(values.size());
    for (const double v : values) out.push_back(ModelInputFloat(v));
    return out;
}

// One pair over every value from per-channel moments (each channel has the
// same number of values): the mean of the variances plus the variance of
// the means, with no E[x^2] - m^2 to cancel.
void Pool(const std::vector<double>& mean, const std::vector<double>& std_dev, double& pooled_mean, double& pooled_std) {
    const double channels = static_cast<double>(mean.size());
    double m = 0.0;
    for (const double v : mean) m += v;
    m /= channels;
    double variance = 0.0;
    for (size_t c = 0; c < mean.size(); ++c) variance += std_dev[c] * std_dev[c] + (mean[c] - m) * (mean[c] - m);
    pooled_mean = m;
    pooled_std = std::sqrt(variance / channels);
}

// Mean and spread per channel, a chunk at a time: each chunk's own mean and
// sum of squared deviations (two passes over it), merged into the running
// ones (Chan et al.), so a large mean with a small spread loses nothing.
// Each channel's smallest and largest value and whether all are whole
// numbers come along (a table's columns of one kind, ColumnsOfOneKind).
struct Moments {
    std::vector<double> mean, m2, low, high;
    std::vector<char> whole;
    double count = 0.0;  // values per channel so far

    // False when a value is missing (NaN or infinite).
    bool Add(const float* data, size_t n, size_t channels) {
        if (mean.empty()) {
            mean.assign(channels, 0.0);
            m2.assign(channels, 0.0);
            low.assign(channels, std::numeric_limits<double>::infinity());
            high.assign(channels, -std::numeric_limits<double>::infinity());
            whole.assign(channels, 1);
        }
        const double k = static_cast<double>(n / channels);
        std::vector<double> chunk_mean(channels, 0.0), chunk_m2(channels, 0.0);
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(data[i])) return false;
            const size_t c = i % channels;
            const double v = data[i];
            chunk_mean[c] += v;
            low[c] = std::min(low[c], v);
            high[c] = std::max(high[c], v);
            if (whole[c] && v != std::floor(v)) whole[c] = 0;
        }
        for (double& v : chunk_mean) v /= k;
        for (size_t i = 0; i < n; ++i) {
            const double d = data[i] - chunk_mean[i % channels];
            chunk_m2[i % channels] += d * d;
        }
        const double total = count + k;
        for (size_t c = 0; c < channels; ++c) {
            const double delta = chunk_mean[c] - mean[c];
            mean[c] += delta * k / total;
            m2[c] += chunk_m2[c] + delta * delta * count * k / total;
        }
        count = total;
        return true;
    }
};

// scikit-learn's test for a constant feature (_is_constant_feature, the
// zero-variance rule of StandardScaler): a variance within the rounding of
// its own sum. Each column scales such a column by 1.
bool ConstantColumn(double mean, double variance, double count) {
    const double eps = std::numeric_limits<double>::epsilon();
    const double bound = count * eps * variance + (count * mean * eps) * (count * mean * eps);
    return variance <= bound;
}

std::string ColumnName(size_t index, const std::vector<std::string>& names) {
    return index < names.size() && !names[index].empty() ? names[index] : "column " + std::to_string(index + 1);
}

std::string Short(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.4g", value);
    return text;
}

// One value on columns whose spreads differ past kNormalizeColumnSpreadRatio:
// what to say, naming the widest and narrowest; "" when they do not (or
// fewer than two columns vary).
std::string SpreadNote(const std::vector<ColumnSpread>& columns, const std::vector<std::string>& names) {
    size_t widest = 0, narrowest = 0, varying = 0;
    for (size_t c = 0; c < columns.size(); ++c) {
        const ColumnSpread& column = columns[c];
        if (ConstantColumn(column.mean, column.std * column.std, column.count)) continue;
        if (varying == 0 || column.std > columns[widest].std) widest = c;
        if (varying == 0 || column.std < columns[narrowest].std) narrowest = c;
        ++varying;
    }
    if (varying < 2 || columns[widest].std <= kNormalizeColumnSpreadRatio * columns[narrowest].std) return {};
    return "The feature columns' spreads differ by more than " + Short(kNormalizeColumnSpreadRatio) +
           " times (std " + Short(columns[narrowest].std) + " for '" + ColumnName(narrowest, names) + "', " +
           Short(columns[widest].std) + " for '" + ColumnName(widest, names) +
           "'): one mean and std for every value leaves the narrow columns near 0 beside the wide ones. Per: Each "
           "column scales each column by its own.";
}

std::string MissingValuesWords(const std::string& unit) {
    return "The training " + (unit.empty() ? std::string("rows") : unit) +
           " Normalize sees have missing values (empty or not a number): fill them before Normalize, for example "
           "with a Missing Value step";
}

}  // namespace

ColumnsKind ColumnsOfOneKind(const std::vector<ColumnSpread>& columns) {
    if (columns.size() < kOneKindMinColumns) return ColumnsKind::Mixed;
    const bool unit = std::all_of(columns.begin(), columns.end(),
                                  [](const ColumnSpread& c) { return c.low >= 0.0 && c.high <= 1.0; });
    if (unit) return ColumnsKind::UnitRange;
    const bool bytes = std::all_of(columns.begin(), columns.end(),
                                   [](const ColumnSpread& c) { return c.whole && c.low >= 0.0 && c.high <= 255.0; });
    return bytes ? ColumnsKind::Bytes : ColumnsKind::Mixed;
}

std::string NormalizeColumnsNote(const std::vector<ColumnSpread>& columns, const std::vector<std::string>& names,
                                 bool per_column) {
    const ColumnsKind kind = ColumnsOfOneKind(columns);
    if (!per_column) return kind == ColumnsKind::Mixed ? SpreadNote(columns, names) : std::string();
    if (kind == ColumnsKind::Mixed) return {};
    return std::string("Every feature column ") +
           (kind == ColumnsKind::Bytes ? "holds whole numbers from 0 to 255" : "already lies within 0..1") +
           ", so one mean and std fits them all: Each column gives a column that is almost always the same (an "
           "image's border pixel, a flag rarely set) a tiny std, so a rare value there becomes very large. Per: One "
           "value scales them all by one mean and std.";
}

namespace {

// Welford over the values met, missing (NaN) and infinite values skipped.
struct SpreadAccumulator {
    double count = 0.0, mean = 0.0, m2 = 0.0;
    double low = std::numeric_limits<double>::infinity();
    double high = -std::numeric_limits<double>::infinity();
    bool whole = true;
    void Add(double v) {
        if (!std::isfinite(v)) return;
        count += 1.0;
        const double delta = v - mean;
        mean += delta / count;
        m2 += delta * (v - mean);
        low = std::min(low, v);
        high = std::max(high, v);
        if (whole && v != std::floor(v)) whole = false;
    }
    ColumnSpread Spread() const {
        ColumnSpread spread;
        spread.count = count;
        spread.mean = mean;
        spread.std = count > 0.0 ? std::sqrt(m2 / count) : 0.0;
        spread.low = count > 0.0 ? low : 0.0;
        spread.high = count > 0.0 ? high : 0.0;
        spread.whole = whole;
        return spread;
    }
};

bool SampleableType(arrow::Type::type id) { return IsArrowNumber(id) || id == arrow::Type::BOOL; }

// What a sample was taken from (an in-memory table, a Parquet file): watched,
// never kept alive.
struct SampleEntry {
    std::weak_ptr<const void> source;
    std::shared_ptr<const TableColumnSample> sample;
};
// By dataset and feature columns: two Data Inputs on one dataset with other
// labels or roles each keep theirs. At most kKeptSamples while their tables
// are loaded.
using SampleKey = std::pair<std::string, std::vector<std::string>>;
constexpr size_t kKeptSamples = 16;
std::mutex g_sample_mutex;
std::map<SampleKey, SampleEntry> g_samples;

std::shared_ptr<const TableColumnSample> KeptSample(const std::string& dataset, const void* source,
                                                    const std::vector<std::string>& features) {
    std::lock_guard<std::mutex> lock(g_sample_mutex);
    const auto it = g_samples.find(SampleKey{dataset, features});
    if (it != g_samples.end() && it->second.source.lock().get() == source) return it->second.sample;
    return nullptr;
}

void KeepSample(const std::string& dataset, std::weak_ptr<const void> source,
                const std::shared_ptr<const TableColumnSample>& sample) {
    std::lock_guard<std::mutex> lock(g_sample_mutex);
    // The samples of tables no longer loaded go: a dataset unloaded or
    // renamed leaves no sample behind. Past kKeptSamples the rest go too and
    // are taken again when asked for.
    // A sample of a table gone is a change the canvas's notes follow
    // (ColumnCheckSourcesGeneration); dropping samples past kKeptSamples is
    // not: they are taken again, the same.
    const bool gone = std::erase_if(g_samples, [](const auto& entry) { return entry.second.source.expired(); }) > 0;
    if (g_samples.size() >= kKeptSamples) g_samples.clear();
    g_samples[SampleKey{dataset, sample->names}] = SampleEntry{std::move(source), sample};
    if (gone) ColumnCheckSourcesChanged();
}

// Profiles kept by dataset, with the table each was taken of. At most
// kKeptSamples while their tables are loaded.
struct ProfileEntry {
    std::weak_ptr<const void> table;
    std::map<std::string, ProfiledColumnFacts> columns;
    size_t rows = 0;
};
std::map<std::string, ProfileEntry> g_profiles;

// The look at `features` from the profile kept for `source`, when it
// settles the check (KeepProfiledColumns); nullptr otherwise.
std::shared_ptr<const TableColumnSample> ProfiledSample(const std::string& dataset, const void* source,
                                                        const std::vector<std::string>& features) {
    auto sample = std::make_shared<TableColumnSample>();
    bool unit = true, unknown_whole = false;
    {
        std::lock_guard<std::mutex> lock(g_sample_mutex);
        const auto it = g_profiles.find(dataset);
        if (it == g_profiles.end() || it->second.table.lock().get() != source) return nullptr;
        sample->of = sample->rows = it->second.rows;
        for (const auto& name : features) {
            const auto column = it->second.columns.find(name);
            if (column == it->second.columns.end()) return nullptr;
            const ProfiledColumnFacts& facts = column->second;
            if (!facts.numeric || facts.count == 0 || !std::isfinite(facts.low) || !std::isfinite(facts.high) ||
                !std::isfinite(facts.mean) || !std::isfinite(facts.std))
                return nullptr;
            ColumnSpread spread;
            spread.mean = facts.mean;
            spread.std = facts.std;
            spread.low = facts.low;
            spread.high = facts.high;
            spread.count = static_cast<double>(facts.count);
            // A decimal column's values may still be whole: unknown.
            spread.whole = facts.integer;
            unit = unit && facts.low >= 0.0 && facts.high <= 1.0;
            unknown_whole = unknown_whole || (!facts.integer && facts.low >= 0.0 && facts.high <= 255.0);
            sample->columns.push_back(spread);
        }
    }
    // Whole numbers decide 0..255 only when the columns are not all 0..1.
    if (unknown_whole && !unit) return nullptr;
    sample->names = features;
    return sample;
}

}  // namespace

void KeepProfiledColumns(const std::string& dataset, const std::weak_ptr<const void>& table,
                         std::vector<ProfiledColumnFacts> columns, size_t rows) {
    if (dataset.empty() || table.expired()) return;
    ProfileEntry entry{table, {}, rows};
    for (auto& column : columns) entry.columns[column.name] = std::move(column);
    const auto same_facts = [](const ProfiledColumnFacts& a, const ProfiledColumnFacts& b) {
        return a.numeric == b.numeric && a.integer == b.integer && a.low == b.low && a.high == b.high &&
               a.mean == b.mean && a.std == b.std && a.count == b.count;
    };
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(g_sample_mutex);
        changed = std::erase_if(g_profiles, [](const auto& kept) { return kept.second.table.expired(); }) > 0;
        const auto it = g_profiles.find(dataset);
        // The same table profiled again to the same facts changes nothing.
        const bool same = it != g_profiles.end() && it->second.table.lock() == entry.table.lock() &&
                          it->second.rows == entry.rows &&
                          std::equal(it->second.columns.begin(), it->second.columns.end(), entry.columns.begin(),
                                     entry.columns.end(), [&](const auto& a, const auto& b) {
                                         return a.first == b.first && same_facts(a.second, b.second);
                                     });
        if (!same) {
            if (g_profiles.size() >= kKeptSamples && it == g_profiles.end()) g_profiles.clear();
            g_profiles[dataset] = std::move(entry);
            changed = true;
        }
    }
    if (changed) ColumnCheckSourcesChanged();
}

namespace {
std::atomic<uint64_t> g_column_check_sources{0};
}  // namespace

uint64_t ColumnCheckSourcesGeneration() {
    // What was kept of a table no longer held anywhere (unloaded, or replaced
    // by applying its Data Input again) goes, and that is a change: the notes
    // made from it no longer hold.
    bool gone = DropGoneTrainingInputTables();
    {
        std::lock_guard<std::mutex> lock(g_sample_mutex);
        gone = std::erase_if(g_samples, [](const auto& entry) { return entry.second.source.expired(); }) > 0 || gone;
        gone = std::erase_if(g_profiles, [](const auto& kept) { return kept.second.table.expired(); }) > 0 || gone;
    }
    if (gone) ColumnCheckSourcesChanged();
    return g_column_check_sources.load(std::memory_order_acquire);
}

void ColumnCheckSourcesChanged() { g_column_check_sources.fetch_add(1, std::memory_order_acq_rel); }

std::shared_ptr<const TableColumnSample> SampleTableColumns(const std::string& dataset,
                                                            const std::shared_ptr<arrow::Table>& table,
                                                            const std::vector<std::string>& features) {
    if (!table || features.empty() || table->num_rows() <= 0) return nullptr;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> columns;
    for (const auto& name : features) {
        auto column = table->GetColumnByName(name);
        if (!column || !SampleableType(column->type()->id())) return nullptr;
        columns.push_back(std::move(column));
    }
    // A profile of every row first, then a sample taken before.
    if (auto profiled = ProfiledSample(dataset, table.get(), features)) return profiled;
    if (auto kept = KeptSample(dataset, table.get(), features)) return kept;
    auto sample = std::make_shared<TableColumnSample>();
    sample->names = features;
    sample->of = static_cast<size_t>(table->num_rows());
    const size_t budget_rows = std::max<size_t>(1, kColumnSampleValues / features.size());
    const size_t stride = std::max<size_t>(1, (sample->of + budget_rows - 1) / budget_rows);
    sample->rows = (sample->of + stride - 1) / stride;
    for (const auto& column : columns) {
        SpreadAccumulator spread;
        int64_t chunk_start = 0;
        int chunk = 0;
        for (size_t row = 0; row < sample->of; row += stride) {
            const auto at = static_cast<int64_t>(row);
            while (chunk < column->num_chunks() && at >= chunk_start + column->chunk(chunk)->length())
                chunk_start += column->chunk(chunk++)->length();
            if (chunk >= column->num_chunks()) break;
            spread.Add(ArrowNumberAt(*column->chunk(chunk), at - chunk_start));
        }
        sample->columns.push_back(spread.Spread());
    }
    KeepSample(dataset, table, sample);
    return sample;
}

std::shared_ptr<const TableColumnSample> SampleParquetColumns(const std::string& dataset,
                                                              const std::shared_ptr<ParquetBackedDataset>& file,
                                                              const std::vector<std::string>& features,
                                                              bool read_file) {
    if (!file || !file->GetSchema() || features.empty() || file->GetNumRows() <= 0) return nullptr;
    for (const auto& name : features) {
        const auto field = file->GetSchema()->GetFieldByName(name);
        if (!field || !SampleableType(field->type()->id())) return nullptr;
    }
    if (auto profiled = ProfiledSample(dataset, file.get(), features)) return profiled;
    if (auto kept = KeptSample(dataset, file.get(), features)) return kept;
    if (!read_file) return nullptr;
    auto sample = std::make_shared<TableColumnSample>();
    sample->names = features;
    sample->of = static_cast<size_t>(file->GetNumRows());
    // Slices of rows spread over the whole file, at most the same number of
    // values as an in-memory table's sample.
    const size_t budget_rows = std::max<size_t>(1, kColumnSampleValues / features.size());
    std::vector<SpreadAccumulator> spreads(features.size());
    const int64_t rows =
        file->ReadSpreadValues(features, static_cast<int64_t>(budget_rows), kColumnSampleSlices, kColumnSampleBytes,
                               [&spreads](size_t column, double value) { spreads[column].Add(value); });
    if (rows <= 0) return nullptr;
    sample->rows = static_cast<size_t>(rows);
    // The lowest and highest value over the whole file, when its statistics
    // hold them: a rare value outside the rows read still counts.
    std::vector<double> low, high;
    std::vector<uint8_t> known;
    file->ColumnRanges(features, low, high, known);
    for (size_t c = 0; c < features.size(); ++c) {
        ColumnSpread spread = spreads[c].Spread();
        if (known[c]) {
            spread.low = low[c];
            spread.high = high[c];
        }
        sample->columns.push_back(spread);
    }
    KeepSample(dataset, file, sample);
    return sample;
}

bool MeasureNormalizationOnTrain(IBatcher& train, GraphPreprocessingConfig& pre, std::string& error) {
    std::vector<double> mean, std_dev;
    std::vector<ColumnSpread> spreads;  // a table's columns (rows of feature columns)
    size_t samples = 0, total = 0;
    std::string unit;
    double values_per_column = 0.0;  // rows of feature columns: the rows measured; else 0
    const std::string not_columns =
        "Per: Each column needs rows of feature columns, and these training items are not: choose Per: One value";
    pre.norm_scale_note.clear();
    if (const auto moments = train.MeasureTrainChannels()) {
        // Images: from the prepared images, as Data Studio measures them.
        if (pre.norm_per_column) {
            error = not_columns;
            return false;
        }
        mean = moments->mean;
        std_dev = moments->std_dev;
        samples = moments->items;
        total = moments->total;
        unit = train.SourceItemWord();
    } else {
        const auto items = train.TrainSourceItems();
        if (!items || items->empty()) {
            error = NormalizeCannotMeasureWords("its batches cannot be read back row by row");
            return false;
        }
        // Per value of the last axis (an image's channel, a table row's
        // feature column; One value pools them below), read a chunk of items
        // at a time.
        Moments running;
        bool rows_of_columns = false;
        size_t chunk_items = kFirstItems;
        std::vector<size_t> chunk;
        for (size_t begin = 0; begin < items->size(); begin += chunk.size()) {
            chunk.assign(items->begin() + static_cast<std::ptrdiff_t>(begin),
                         items->begin() + static_cast<std::ptrdiff_t>(std::min(items->size(), begin + chunk_items)));
            const auto batch = train.GetSourceSamples(chunk);
            // The pin it scales, where the rows come in parts.
            const BatchField* part = batch ? batch->FindField(pre.norm_part) : nullptr;
            const Tensor* values = part ? &part->values : batch ? &batch->data : nullptr;
            if (!values || values->NumElements() == 0 || values->Shape().empty()) {
                error = "Normalize could not read the training rows to measure them";
                return false;
            }
            const auto& shape = values->Shape();
            rows_of_columns = shape.size() == 2;
            if (pre.norm_per_column && !rows_of_columns) {
                error = not_columns;
                return false;
            }
            const size_t channels = shape.size() >= 2 ? shape.back() : 1;
            if (!running.mean.empty() && running.mean.size() != channels) {
                error = "Normalize found training items of different shapes";
                return false;
            }
            const float* data = values->ReadData<float>();
            const size_t n = values->NumElements();
            if (!running.Add(data, n, channels)) {
                error = MissingValuesWords(train.SourceItemWord());
                return false;
            }
            // Later chunks hold about kValuesPerRead values.
            const size_t per_item = std::max<size_t>(1, n / chunk.size());
            chunk_items = std::clamp<size_t>(kValuesPerRead / per_item, 1, kMaxItemsPerRead);
        }
        mean = running.mean;
        for (const double m2 : running.m2) std_dev.push_back(std::sqrt(std::max(0.0, m2 / running.count)));
        if (rows_of_columns) {
            values_per_column = running.count;
            for (size_t c = 0; c < mean.size(); ++c)
                spreads.push_back({mean[c], std_dev[c], running.low[c], running.high[c], running.whole[c] != 0,
                                   running.count});
        }
        samples = items->size();
        total = train.SourceSampleCount();
        unit = train.SourceItemWord();
    }
    if (mean.empty()) {
        error = "Normalize found no training " + (unit.empty() ? std::string("rows") : unit) + " to measure";
        return false;
    }
    if (std_dev.size() != mean.size()) {
        error = "Normalize needs one std for each measured mean";
        return false;
    }
    if (pre.norm_per_channel && pre.norm_channels && mean.size() != pre.norm_channels) {
        error = "Normalize expected " + std::to_string(pre.norm_channels) + " channels but the training " + unit +
                " have " + std::to_string(mean.size());
        return false;
    }
    for (size_t c = 0; c < mean.size(); ++c) {
        if (!std::isfinite(mean[c]) || !std::isfinite(std_dev[c])) {
            error = MissingValuesWords(unit);
            return false;
        }
    }
    const std::vector<std::string> names =
        values_per_column > 0.0 ? train.FeatureColumnNames() : std::vector<std::string>{};
    // Only on a table's named columns: a flattened image's pixels are not
    // feature columns.
    if (!pre.norm_per_channel && mean.size() > 1 && names.size() == mean.size() && spreads.size() == mean.size())
        pre.norm_scale_note = NormalizeColumnsNote(spreads, names, pre.norm_per_column);
    if (pre.norm_per_column) {
        // A constant column is scaled by 1 (scikit-learn's StandardScaler):
        // it becomes 0, like every centred column.
        for (size_t c = 0; c < mean.size(); ++c)
            if (ConstantColumn(mean[c], std_dev[c] * std_dev[c], values_per_column)) std_dev[c] = 1.0;
    } else if (!pre.norm_per_channel) {
        double m = mean.front(), s = std_dev.front();
        if (mean.size() > 1) Pool(mean, std_dev, m, s);
        mean = {m};
        std_dev = {s};
    }
    for (const double s : std_dev) {
        if (!(s > 0.0)) {
            error = "Every training value Normalize sees is the same (std 0): it cannot scale them";
            return false;
        }
    }
    try {
        if (pre.norm_per_channel || pre.norm_per_column) {
            auto checked_mean = ToFloats(mean);
            pre.norm_channel_std = ToFloats(std_dev);
            pre.norm_channel_mean = std::move(checked_mean);
            if (pre.norm_per_column)
                pre.norm_channel_names = names.size() == mean.size() ? names : std::vector<std::string>{};
        } else {
            const float checked_mean = ModelInputFloat(mean.front());
            pre.norm_std = ModelInputFloat(std_dev.front());
            pre.norm_mean = checked_mean;
            pre.norm_channel_mean.clear();
            pre.norm_channel_std.clear();
        }
    } catch (const std::invalid_argument& e) {
        error = std::string("Normalize cannot store the measured mean or std: ") + e.what();
        return false;
    }
    pre.norm_measured = true;
    pre.norm_measured_samples = samples;
    pre.norm_measured_total = std::max(total, samples);
    pre.norm_measured_unit = unit;
    pre.norm_measured_at = Now();
    return true;
}

void ApplyNormalization(const GraphPreprocessingConfig& pre, IBatcher& batcher) {
    const RoleTransform* current = batcher.GetRoleTransform();
    if (!current) throw std::runtime_error("the batcher has no role transform to give Normalize's values to");
    RoleTransform transform = *current;
    transform.normalize = true;
    transform.statistics = pre.norm_statistics;
    transform.norm_mean = pre.norm_mean;
    transform.norm_std = pre.norm_std;
    transform.channel_mean = pre.norm_channel_mean;
    transform.channel_std = pre.norm_channel_std;
    transform.per_column = pre.norm_per_column;
    transform.norm_columns = pre.norm_per_column ? pre.norm_channel_names : std::vector<std::string>{};
    batcher.SetRoleTransform(transform);
}

std::string NormalizationJson(const GraphPreprocessingConfig& pre) {
    if (!pre.has_normalization || pre.norm_statistics != "training" || !pre.norm_measured) return {};
    nlohmann::json j;
    j["statistics"] = "training";
    j["per_channel"] = pre.norm_per_channel;
    if (pre.norm_per_column) {
        // Only when set: one value and each channel write what they always wrote.
        j["per"] = "column";
        j["columns"] = pre.norm_channel_names;
    }
    if (pre.norm_per_channel || pre.norm_per_column) {
        j["mean"] = pre.norm_channel_mean;
        j["std"] = pre.norm_channel_std;
    } else {
        j["mean"] = std::vector<float>{pre.norm_mean};
        j["std"] = std::vector<float>{pre.norm_std};
    }
    j["measured_on"] = pre.norm_measured_samples;
    j["of"] = pre.norm_measured_total;
    j["unit"] = pre.norm_measured_unit;
    j["measured_at"] = pre.norm_measured_at;
    return j.dump();
}

namespace {

bool RefuseStatistics(std::string* error, const std::string& reason) {
    if (error) *error = reason;
    return false;
}

// A package, checkpoint and Run Test all supply the same fitted values.
// Validate the complete record before replacing any active model state.
struct MeasuredNormalization {
    bool per_channel = false;
    bool per_column = false;
    std::vector<float> means, stds;
    std::vector<std::string> columns;
    size_t samples = 0, total = 0;
    std::string unit, measured_at;

    bool Apply(GraphPreprocessingConfig& pre, std::string* error) {
        if (per_column && per_channel)
            return RefuseStatistics(error, "Normalize cannot use both table columns and image channels");
        if (means.empty() || means.size() != stds.size() || (!per_channel && !per_column && means.size() != 1) ||
            (!columns.empty() && (!per_column || columns.size() != means.size())))
            return RefuseStatistics(error, "Normalize statistics have the wrong number of values");
        if (total && samples > total)
            return RefuseStatistics(error, "Normalize measured more items than the recorded total");
        for (size_t c = 0; c < means.size(); ++c)
            if (!std::isfinite(means[c]) || !std::isfinite(stds[c]) || !(stds[c] > 0.0f))
                return RefuseStatistics(error, "Normalize statistics hold a mean or std that cannot scale (a std must be a number above 0)");

        // Keep descriptive channel names from the compiled image graph.
        // Table names instead belong to the fitted statistics themselves.
        if (!per_channel || pre.norm_per_column) pre.norm_channel_names = std::move(columns);
        pre.has_normalization = true;
        pre.norm_statistics = "training";
        pre.norm_per_channel = per_channel;
        pre.norm_per_column = per_column;
        if (per_channel || per_column) {
            pre.norm_channel_mean = std::move(means);
            pre.norm_channel_std = std::move(stds);
        } else {
            pre.norm_mean = means.front();
            pre.norm_std = stds.front();
            pre.norm_channel_mean.clear();
            pre.norm_channel_std.clear();
        }
        pre.norm_measured = true;
        pre.norm_measured_samples = samples;
        pre.norm_measured_total = total;
        pre.norm_measured_unit = std::move(unit);
        pre.norm_measured_at = std::move(measured_at);
        return true;
    }
};

}  // namespace

bool RestoreNormalization(const std::string& text, GraphPreprocessingConfig& pre, std::string* error) {
    const auto j = nlohmann::json::parse(text, nullptr, false);
    if (!j.is_object() || !j.contains("statistics") || j["statistics"] != "training" ||
        !j.contains("mean") || !j.contains("std") || !j["mean"].is_array() || !j["std"].is_array())
        return RefuseStatistics(error, "not Normalize statistics");
    MeasuredNormalization values;
    try {
        values.per_channel = j.value("per_channel", false);
        const auto per = j.value("per", std::string());
        if (!per.empty() && per != "column")
            return RefuseStatistics(error, "unknown Normalize statistics axis");
        values.per_column = per == "column";
        if (j.contains("columns")) values.columns = j["columns"].get<std::vector<std::string>>();
        const auto count = [&](const char* key) -> size_t {
            if (!j.contains(key)) return 0;
            const auto& n = j[key];
            if (!n.is_number_unsigned() || n.get<uint64_t>() > (std::numeric_limits<size_t>::max)())
                throw std::invalid_argument(std::string(key) + " must be a nonnegative integer in range");
            return n.get<size_t>();
        };
        values.samples = count("measured_on");
        values.total = count("of");
        values.unit = j.value("unit", std::string());
        values.measured_at = j.value("measured_at", std::string());
        const auto numbers = [](const nlohmann::json& list) {
            std::vector<float> out;
            out.reserve(list.size());
            for (const auto& item : list) {
                if (!item.is_number()) throw std::invalid_argument("expected numeric means and stds");
                out.push_back(ModelInputFloat(item.get<double>()));
            }
            return out;
        };
        values.means = numbers(j["mean"]);
        values.stds = numbers(j["std"]);
    } catch (const nlohmann::json::exception&) {
        return RefuseStatistics(error, "Normalize statistics have a field of the wrong type");
    } catch (const std::invalid_argument& e) {
        return RefuseStatistics(error, std::string("Invalid Normalize statistics: ") + e.what());
    }
    return values.Apply(pre, error);
}

std::optional<FittedStep> NormalizationStep(const GraphPreprocessingConfig& pre) {
    if (!pre.has_normalization || pre.norm_statistics != "training" || !pre.norm_measured) return std::nullopt;
    const auto doubles = [](const std::vector<float>& values) { return std::vector<double>(values.begin(), values.end()); };
    FittedStep step;
    step.kind = kNormalizeTrainingStatistics;
    step.node = pre.norm_node_name;
    step.fitted_on = pre.norm_measured_samples;
    const bool several = pre.norm_per_channel || pre.norm_per_column;
    step.state["mean"] = several ? doubles(pre.norm_channel_mean) : std::vector<double>{pre.norm_mean};
    step.state["std"] = several ? doubles(pre.norm_channel_std) : std::vector<double>{pre.norm_std};
    step.state["per_channel"] = {pre.norm_per_channel ? 1.0 : 0.0};
    if (pre.norm_per_column) {
        // Only when set: one value and each channel keep the step they kept.
        step.state["per_column"] = {1.0};
        if (AllUtf8(pre.norm_channel_names)) step.text["columns"] = pre.norm_channel_names;  // a checkpoint holds no other
    }
    step.state["of"] = {static_cast<double>(pre.norm_measured_total)};
    step.text["unit"] = {pre.norm_measured_unit};
    step.text["measured_at"] = {pre.norm_measured_at};
    return step;
}

bool RestoreNormalization(const FittedStep& step, GraphPreprocessingConfig& pre, std::string* error) {
    if (step.kind != kNormalizeTrainingStatistics || !step.state.count("mean") || !step.state.count("std"))
        return RefuseStatistics(error, "not Normalize statistics");
    const auto first = [&](const char* name) {
        const auto found = step.state.find(name);
        if (found == step.state.end() || found->second.empty()) return 0.0;
        if (found->second.size() != 1) throw std::invalid_argument(std::string(name) + " needs one value");
        return found->second.front();
    };
    const auto word = [&](const char* name) {
        const auto found = step.text.find(name);
        return found == step.text.end() || found->second.empty() ? std::string() : found->second.front();
    };
    MeasuredNormalization values;
    try {
        const auto flag = [&](const char* name) {
            const double value = first(name);
            if (value != 0 && value != 1) throw std::invalid_argument(std::string(name) + " must be 0 or 1");
            return value == 1;
        };
        values.per_channel = flag("per_channel");
        values.per_column = flag("per_column");
        const double total = first("of");
        // SIZE_MAX itself rounds up to 2^64 as a double on a 64-bit host.
        if (!(total >= 0 && total < std::ldexp(1.0, std::numeric_limits<size_t>::digits)) || std::trunc(total) != total)
            return RefuseStatistics(error, "Normalize item count must be a nonnegative integer in range");
        values.total = static_cast<size_t>(total);
        values.means = ToFloats(step.state.at("mean"));
        values.stds = ToFloats(step.state.at("std"));
    } catch (const std::invalid_argument& e) {
        return RefuseStatistics(error, std::string("Invalid Normalize statistics: ") + e.what());
    }
    if (const auto columns = step.text.find("columns"); columns != step.text.end()) values.columns = columns->second;
    values.samples = step.fitted_on;
    values.unit = word("unit");
    values.measured_at = word("measured_at");
    return values.Apply(pre, error);
}

std::string TakeTrainedNormalization(const GraphPreprocessingConfig& trained, GraphPreprocessingConfig& config) {
    if (trained.norm_statistics == "training" && trained.norm_measured) {
        // The model's values, whatever Normalize says today: one per channel
        // only for images with that many channels.
        const size_t kept = trained.norm_per_channel ? trained.norm_channel_mean.size() : 0;
        if (kept && config.norm_channels && kept != config.norm_channels)
            return "This model was trained on images with " + std::to_string(kept) + " channels at Normalize, but "
                   "these have " + std::to_string(config.norm_channels) + ": test it on images like the ones it "
                   "trained on";
        if (trained.norm_per_column && !config.norm_channel_names.empty() && !trained.norm_channel_names.empty()) {
            if (config.norm_channel_names.size() != trained.norm_channel_names.size())
                return "The model's Normalize values were measured on a different number of columns";
            if (const auto change = ColumnNamesChange(trained.norm_channel_names, config.norm_channel_names);
                !change.empty()) return change;
        }
        MeasuredNormalization values;
        values.per_channel = trained.norm_per_channel;
        values.per_column = trained.norm_per_column;
        if (values.per_channel || values.per_column) {
            values.means = trained.norm_channel_mean;
            values.stds = trained.norm_channel_std;
            if (values.per_column) values.columns = trained.norm_channel_names;
        } else {
            values.means = {trained.norm_mean};
            values.stds = {trained.norm_std};
        }
        values.samples = trained.norm_measured_samples;
        values.total = trained.norm_measured_total;
        values.unit = trained.norm_measured_unit;
        values.measured_at = trained.norm_measured_at;
        std::string error;
        if (!values.Apply(config, &error)) return error;
        if (config.norm_node_id < 0) config.norm_node_id = trained.norm_node_id;
        if (!config.norm_channels) config.norm_channels = trained.norm_channels;
        if (trained.norm_per_channel && config.norm_channel_names.empty())
            config.norm_channel_names = trained.norm_channel_names;
        return {};
    }
    if (config.has_normalization && config.norm_statistics == "training")
        return "This model was trained before Normalize measured from the training rows, so it keeps no measured "
               "values to test with: train it again";
    return {};
}

NormalizeRunView BuildNormalizeRunView(const GraphPreprocessingConfig* last_run, int node_id, bool images) {
    NormalizeRunView view;
    if (!last_run || !last_run->norm_measured || last_run->norm_statistics != "training" ||
        last_run->norm_node_id != node_id) {
        view.card = images ? "Not measured yet: the first run measures them before training starts (a few seconds "
                             "per 10,000 images)."
                           : "Not measured yet: the first run measures them before training starts.";
        return view;
    }
    view.measured = true;
    if (last_run->norm_per_column) {
        for (size_t c = 0; c < last_run->norm_channel_mean.size() && c < last_run->norm_channel_std.size(); ++c)
            view.rows.push_back({ColumnName(c, last_run->norm_channel_names), Fixed4(last_run->norm_channel_mean[c]),
                                 Fixed4(last_run->norm_channel_std[c])});
    } else if (last_run->norm_per_channel) {
        const size_t channels = last_run->norm_channel_mean.size();
        for (size_t c = 0; c < channels; ++c)
            view.rows.push_back({ChannelName(c, channels, last_run->norm_channel_names),
                                 Fixed4(last_run->norm_channel_mean[c]), Fixed4(last_run->norm_channel_std[c])});
    } else {
        view.rows.push_back({"All values", Fixed4(last_run->norm_mean), Fixed4(last_run->norm_std)});
    }
    const std::string unit = last_run->norm_measured_unit.empty() ? "rows" : last_run->norm_measured_unit;
    view.footer = "from " + CountText(last_run->norm_measured_samples) + " training " + unit + " of " +
                  CountText(last_run->norm_measured_total);
    if (!last_run->norm_measured_at.empty()) view.footer += " \xC2\xB7 run of " + last_run->norm_measured_at;
    view.note = last_run->norm_scale_note;
    if (view.rows.size() > kNormalizeRunRowsShown) {
        const size_t hidden = view.rows.size() - kNormalizeRunRowsShown;
        view.more = "and " + CountText(hidden) + " more " + (last_run->norm_per_column ? "column" : "channel") +
                    (hidden == 1 ? "" : "s");
    }
    return view;
}

}  // namespace cyxwiz
