#include "run_notes.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>

namespace cyxwiz {
namespace {

// Below it a run would not end sooner by an amount worth a change.
constexpr double kWaitWorthAChange = 0.10;

std::string Percent(double share) {
    char text[32];
    std::snprintf(text, sizeof(text), share < 0.0995 ? "%.2g%%" : "%.3g%%", share * 100.0);
    return text;
}

// The shortest text that reads back as the same number.
std::string NumberText(double value) {
    char text[64];
    return std::string(text, std::to_chars(text, text + sizeof(text), value).ptr);
}

}  // namespace

std::map<std::string, std::string> ChangedLoaderSettings(const LoaderSettings& settings) {
    using namespace loader_keys;
    std::map<std::string, std::string> changed;
    const LoaderSettings off;
    const auto whole = [&changed](const char* key, int value, int unset) {
        if (value != unset) changed[key] = std::to_string(value);
    };
    if (settings.rows != off.rows) changed[kRowsToUse] = settings.rows == LoaderSettings::Rows::Share ? "share" : "one_batch";
    if (settings.rows_share != off.rows_share) changed[kRowsShare] = NumberText(settings.rows_share);
    if (settings.similar_lengths) changed[kSimilarLengths] = "true";
    if (!settings.weight_column.empty()) changed[kWeightColumn] = settings.weight_column;
    whole(kRowsPerClass, settings.rows_per_class, off.rows_per_class);
    whole(kViewsPerRow, settings.views_per_row, off.views_per_row);
    if (settings.batch_by != off.batch_by) changed[kBatchBy] = "length";
    if (settings.batch_length != off.batch_length) changed[kBatchLength] = NumberText(settings.batch_length);
    whole(kBatchesPerEpoch, settings.batches_per_epoch, off.batches_per_epoch);
    whole(kValidationBatchSize, settings.validation_batch_size, off.validation_batch_size);
    whole(kStopAfterSteps, settings.stop_after_steps, off.stop_after_steps);
    whole(kStopAfterMinutes, settings.stop_after_minutes, off.stop_after_minutes);
    return changed;
}

const char* SettingThatChoosesRows(const LoaderSettings& settings) {
    if (settings.rows != LoaderSettings::Rows::All) return "Rows to use";
    if (!settings.weight_column.empty()) return "Weight column";
    if (settings.rows_per_class > 0) return "Rows per class";
    if (settings.views_per_row > 1) return "Views of a row";
    if (settings.batch_by == LoaderSettings::CountBy::Length) return "Count by: Length";
    return nullptr;
}

std::string TryRunNote(const LoaderSettings& settings) {
    if (settings.rows == LoaderSettings::Rows::OneBatch)
        return "A try on one batch, trained again and again: its scores say if the model can learn, not how good it is.";
    if (settings.rows == LoaderSettings::Rows::Share && settings.rows_share < 1.0)
        return "A try on " + Percent(settings.rows_share) + " of the Train rows: its scores are not those of the model "
               "trained on all of them.";
    return {};
}

std::string DataWaitWords(double share, const LoaderSample& made, bool can_be_ahead, int most_workers) {
    if (!(share >= 0.0)) return {};
    share = std::min(share, 1.0);
    const std::string waited =
        "The model waited for its batches " + std::to_string(std::lround(share * 100.0)) + "% of the training time";
    if (share < kWaitWorthAChange) return waited + ".";
    if (can_be_ahead && made.wait_ms < 0.0f)  // it came from no queue
        return waited + ": set Prefetch to 2, so the next batches are made while the model trains.";
    // Threads share only the columns of a table, and only while each batch is
    // converted from them: files are read once, before the first batch.
    const bool shared = made.allowed >= 0 && !made.resident && made.columns > std::max(1, made.allowed);
    if (shared && made.allowed < most_workers)
        return waited + ": raise Worker threads, so more of the table's columns are converted at once.";
    return waited + ": the data steps are slower than the model" +
           (shared ? ", and Worker threads is at its most here" : "") +
           ". Do less work on each row, or keep the prepared data in memory.";
}

}  // namespace cyxwiz
