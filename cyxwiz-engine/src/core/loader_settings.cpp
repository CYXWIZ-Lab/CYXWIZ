#include "loader_settings.h"

#include "node_value_reader.h"

#include <array>
#include <limits>
#include <utility>

namespace cyxwiz {

std::string LoaderSettingName(const std::string& key) {
    static constexpr std::pair<const char*, const char*> kNames[] = {
        {loader_keys::kRowsToUse, "Rows to use"},
        {loader_keys::kRowsShare, "Share of the rows"},
        {loader_keys::kSimilarLengths, "Similar lengths together"},
        {loader_keys::kWeightColumn, "Weight column"},
        {loader_keys::kRowsPerClass, "Rows per class"},
        {loader_keys::kViewsPerRow, "Views of a row"},
        {loader_keys::kBatchBy, "Count by"},
        {loader_keys::kBatchLength, "Length of a batch"},
        {loader_keys::kBatchesPerEpoch, "Batches an epoch"},
        {loader_keys::kValidationBatchSize, "Batch size to validate"},
        {loader_keys::kStopAfterSteps, "Stop after steps"},
        {loader_keys::kStopAfterMinutes, "Stop after minutes"},
    };
    for (const auto& [setting, name] : kNames)
        if (key == setting) return name;
    return key;
}

LoaderSettings ReadLoaderSettings(const std::map<std::string, std::string>& parameters, std::string& error) {
    LoaderSettings settings;
    NodeValueReader read{parameters};
    const auto whole = [&read](const char* key, int least, int most, int& value) {
        read.Whole(key, least, value);
        if (value > most) read.Refuse(key, std::to_string(value), "at most " + std::to_string(most));
    };
    const auto number = [&read](const char* key, bool zero, double most, const char* wanted, double& value) {
        const std::string* text = read.Find(key);
        if (!text) return;
        double given = 0.0;
        if (ReadNodeNumber(*text, given) && (given > 0.0 || (zero && given == 0.0)) && given <= most) value = given;
        else read.Refuse(key, *text, wanted);
    };

    read.Choice(loader_keys::kRowsToUse, std::array{"all", "share", "one_batch"}, settings.rows);
    number(loader_keys::kRowsShare, false, 1.0, "a share above 0 and at most 1", settings.rows_share);
    read.Flag(loader_keys::kSimilarLengths, settings.similar_lengths);
    if (const std::string* column = read.Find(loader_keys::kWeightColumn)) settings.weight_column = *column;
    whole(loader_keys::kRowsPerClass, 0, 100000, settings.rows_per_class);
    whole(loader_keys::kViewsPerRow, 1, 64, settings.views_per_row);
    read.Choice(loader_keys::kBatchBy, std::array{"rows", "length"}, settings.batch_by);
    number(loader_keys::kBatchLength, true, 1e12, "a length, 0 or more", settings.batch_length);
    whole(loader_keys::kBatchesPerEpoch, 0, std::numeric_limits<int>::max(), settings.batches_per_epoch);
    whole(loader_keys::kValidationBatchSize, 0, 100000, settings.validation_batch_size);
    whole(loader_keys::kStopAfterSteps, 0, std::numeric_limits<int>::max(), settings.stop_after_steps);
    whole(loader_keys::kStopAfterMinutes, 0, 525600, settings.stop_after_minutes);
    // The refusal starts with the setting's key; the user knows its name.
    error = read.error;
    if (const size_t key = error.find(' '); key != std::string::npos) error.replace(0, key, LoaderSettingName(error.substr(0, key)));
    return settings;
}

std::string LoaderSettingsConflict(const LoaderSettings& settings, bool balances_classes, int batch_size) {
    if (!settings.weight_column.empty() && balances_classes)
        return "Balance training classes and the Weight column '" + settings.weight_column +
               "' both say how often a row is drawn: keep one of them.";
    if (settings.rows_per_class > 0 && (balances_classes || !settings.weight_column.empty()))
        return std::string("Rows per class already gives every class of a batch the same number of rows: turn ") +
               (balances_classes ? "Balance training classes" : "the Weight column") + " off, or set Rows per class to 0.";
    if (settings.rows_per_class > 0 && settings.batch_by == LoaderSettings::CountBy::Length)
        return "Rows per class counts a batch in rows: set Count by to Rows, or Rows per class to 0.";
    if (settings.rows_per_class > 0 && batch_size < 2 * settings.rows_per_class)
        return "A batch of " + std::to_string(batch_size) + " rows has no room for two classes of " +
               std::to_string(settings.rows_per_class) + " rows each: raise the Batch size to at least " +
               std::to_string(2 * settings.rows_per_class) + ", or lower Rows per class.";
    if (settings.batch_by == LoaderSettings::CountBy::Length && settings.batch_length <= 0.0)
        return "Count by is Length, and no length is set: type how much a batch holds, in seconds for sounds or in "
               "tokens for texts.";
    return {};
}

}  // namespace cyxwiz
