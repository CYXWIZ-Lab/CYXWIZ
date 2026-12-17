#include "normalize_from_training.h"

#include "count_text.h"
#include "dataset_batcher.h"
#include "normalize_statistics.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <stdexcept>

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
    for (const double v : values) out.push_back(static_cast<float>(v));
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
struct Moments {
    std::vector<double> mean, m2;
    double count = 0.0;  // values per channel so far

    // False when a value is missing (NaN or infinite).
    bool Add(const float* data, size_t n, size_t channels) {
        if (mean.empty()) {
            mean.assign(channels, 0.0);
            m2.assign(channels, 0.0);
        }
        const double k = static_cast<double>(n / channels);
        std::vector<double> chunk_mean(channels, 0.0), chunk_m2(channels, 0.0);
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(data[i])) return false;
            chunk_mean[i % channels] += data[i];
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

std::string MissingValuesWords(const std::string& unit) {
    return "The training " + (unit.empty() ? std::string("rows") : unit) +
           " Normalize sees have missing values (empty or not a number): fill them before Normalize, for example "
           "with a Missing Value step";
}

}  // namespace

bool MeasureNormalizationOnTrain(IBatcher& train, GraphPreprocessingConfig& pre, std::string& error) {
    std::vector<double> mean, std_dev;
    size_t samples = 0, total = 0;
    std::string unit;
    if (const auto moments = train.MeasureTrainChannels()) {
        // Images: from the prepared images, as Data Studio measures them.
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
        // Per value of the last axis (an image's channel; a table row's
        // features pool to one value below), read a chunk of items at a time.
        Moments running;
        size_t chunk_items = kFirstItems;
        std::vector<size_t> chunk;
        for (size_t begin = 0; begin < items->size(); begin += chunk.size()) {
            chunk.assign(items->begin() + static_cast<std::ptrdiff_t>(begin),
                         items->begin() + static_cast<std::ptrdiff_t>(std::min(items->size(), begin + chunk_items)));
            const auto batch = train.GetSourceSamples(chunk);
            if (!batch || batch->data.NumElements() == 0 || batch->data.Shape().empty()) {
                error = "Normalize could not read the training rows to measure them";
                return false;
            }
            const auto& shape = batch->data.Shape();
            const size_t channels = shape.size() > 2 ? shape.back() : 1;
            if (!running.mean.empty() && running.mean.size() != channels) {
                error = "Normalize found training items of different shapes";
                return false;
            }
            const float* data = batch->data.ReadData<float>();
            const size_t n = batch->data.NumElements();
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
        samples = items->size();
        total = train.SourceSampleCount();
        unit = train.SourceItemWord();
    }
    if (mean.empty()) {
        error = "Normalize found no training " + (unit.empty() ? std::string("rows") : unit) + " to measure";
        return false;
    }
    if (pre.norm_per_channel && pre.norm_channels && mean.size() != pre.norm_channels) {
        error = "Normalize expected " + std::to_string(pre.norm_channels) + " channels but the training " + unit +
                " have " + std::to_string(mean.size());
        return false;
    }
    if (!pre.norm_per_channel) {
        double m = mean.front(), s = std_dev.front();
        if (mean.size() > 1) Pool(mean, std_dev, m, s);
        mean = {m};
        std_dev = {s};
    }
    for (size_t c = 0; c < mean.size(); ++c) {
        if (!std::isfinite(mean[c]) || !std::isfinite(std_dev[c])) {
            error = MissingValuesWords(unit);
            return false;
        }
    }
    for (const double s : std_dev) {
        if (!(s > 0.0)) {
            error = "Every training value Normalize sees is the same (std 0): it cannot scale them";
            return false;
        }
    }
    if (pre.norm_per_channel) {
        pre.norm_channel_mean = ToFloats(mean);
        pre.norm_channel_std = ToFloats(std_dev);
    } else {
        pre.norm_mean = static_cast<float>(mean.front());
        pre.norm_std = static_cast<float>(std_dev.front());
        pre.norm_channel_mean.clear();
        pre.norm_channel_std.clear();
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
    batcher.SetRoleTransform(transform);
}

std::string NormalizationJson(const GraphPreprocessingConfig& pre) {
    if (!pre.has_normalization || pre.norm_statistics != "training" || !pre.norm_measured) return {};
    nlohmann::json j;
    j["statistics"] = "training";
    j["per_channel"] = pre.norm_per_channel;
    if (pre.norm_per_channel) {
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

bool RestoreNormalization(const std::string& text, GraphPreprocessingConfig& pre, std::string* error) {
    const auto fail = [&](const std::string& message) {
        if (error) *error = message;
        return false;
    };
    const nlohmann::json j = nlohmann::json::parse(text, nullptr, false);
    if (!j.is_object() || j.value("statistics", "") != "training" || !j.contains("mean") || !j.contains("std") ||
        !j["mean"].is_array() || !j["std"].is_array())
        return fail("not Normalize statistics");
    std::vector<float> mean, std_dev;
    try {
        mean = j["mean"].get<std::vector<float>>();
        std_dev = j["std"].get<std::vector<float>>();
    } catch (const nlohmann::json::exception&) {
        return fail("Normalize statistics hold something other than numbers");
    }
    const bool per_channel = j.value("per_channel", false);
    if (mean.empty() || mean.size() != std_dev.size() || (!per_channel && mean.size() != 1))
        return fail("Normalize statistics have the wrong number of values");
    for (size_t c = 0; c < mean.size(); ++c)
        if (!std::isfinite(mean[c]) || !std::isfinite(std_dev[c]) || !(std_dev[c] > 0.0f))
            return fail("Normalize statistics hold a mean or std that cannot scale (a std must be a number above 0)");
    pre.has_normalization = true;
    pre.norm_statistics = "training";
    pre.norm_per_channel = per_channel;
    if (per_channel) {
        pre.norm_channel_mean = std::move(mean);
        pre.norm_channel_std = std::move(std_dev);
    } else {
        pre.norm_mean = mean.front();
        pre.norm_std = std_dev.front();
        pre.norm_channel_mean.clear();
        pre.norm_channel_std.clear();
    }
    pre.norm_measured = true;
    pre.norm_measured_samples = j.value("measured_on", size_t{0});
    pre.norm_measured_total = j.value("of", size_t{0});
    pre.norm_measured_unit = j.value("unit", std::string());
    pre.norm_measured_at = j.value("measured_at", std::string());
    return true;
}

std::optional<FittedStep> NormalizationStep(const GraphPreprocessingConfig& pre) {
    if (NormalizationJson(pre).empty()) return std::nullopt;
    const auto doubles = [](const std::vector<float>& values) { return std::vector<double>(values.begin(), values.end()); };
    FittedStep step;
    step.kind = kNormalizeTrainingStatistics;
    step.node = pre.norm_node_name;
    step.fitted_on = pre.norm_measured_samples;
    step.state["mean"] = pre.norm_per_channel ? doubles(pre.norm_channel_mean) : std::vector<double>{pre.norm_mean};
    step.state["std"] = pre.norm_per_channel ? doubles(pre.norm_channel_std) : std::vector<double>{pre.norm_std};
    step.state["per_channel"] = {pre.norm_per_channel ? 1.0 : 0.0};
    step.state["of"] = {static_cast<double>(pre.norm_measured_total)};
    step.text["unit"] = {pre.norm_measured_unit};
    step.text["measured_at"] = {pre.norm_measured_at};
    return step;
}

bool RestoreNormalization(const FittedStep& step, GraphPreprocessingConfig& pre, std::string* error) {
    if (step.kind != kNormalizeTrainingStatistics) {
        if (error) *error = "not Normalize statistics";
        return false;
    }
    const auto first = [&](const char* name) {
        const auto found = step.state.find(name);
        return found == step.state.end() || found->second.empty() ? 0.0 : found->second.front();
    };
    const auto word = [&](const char* name) {
        const auto found = step.text.find(name);
        return found == step.text.end() || found->second.empty() ? std::string() : found->second.front();
    };
    nlohmann::json j;
    j["statistics"] = "training";
    j["per_channel"] = first("per_channel") != 0.0;
    j["mean"] = step.state.count("mean") ? step.state.at("mean") : std::vector<double>{};
    j["std"] = step.state.count("std") ? step.state.at("std") : std::vector<double>{};
    j["measured_on"] = step.fitted_on;
    j["of"] = static_cast<size_t>(first("of"));
    j["unit"] = word("unit");
    j["measured_at"] = word("measured_at");
    return RestoreNormalization(j.dump(), pre, error);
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
        const int node_id = config.norm_node_id >= 0 ? config.norm_node_id : trained.norm_node_id;
        const size_t channels = config.norm_channels ? config.norm_channels : trained.norm_channels;
        const auto names = config.norm_channel_names.empty() ? trained.norm_channel_names : config.norm_channel_names;
        std::string error;
        if (!RestoreNormalization(NormalizationJson(trained), config, &error)) return error;
        config.norm_node_id = node_id;
        config.norm_channels = channels;
        config.norm_channel_names = names;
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
    if (last_run->norm_per_channel) {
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
    return view;
}

}  // namespace cyxwiz
