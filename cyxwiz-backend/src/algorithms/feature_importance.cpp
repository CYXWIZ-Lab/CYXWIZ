// Fix Windows min/max macro conflicts
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "cyxwiz/feature_importance.h"
#include "cyxwiz/portable_random.h"
#include <spdlog/spdlog.h>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <limits>
#include <stdexcept>

// Undef Windows min/max macros if they leaked through
#ifdef _WIN32
#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif
#endif

namespace cyxwiz {

// ============================================================================
// Utility Methods
// ============================================================================

std::vector<std::string> FeatureImportanceAnalyzer::GenerateFeatureNames(int n_features) {
    std::vector<std::string> names(n_features);
    for (int i = 0; i < n_features; i++) {
        names[i] = "Feature_" + std::to_string(i);
    }
    return names;
}

std::vector<int> FeatureImportanceAnalyzer::ComputeRanking(const std::vector<double>& importances) {
    std::vector<int> ranking(importances.size());
    std::iota(ranking.begin(), ranking.end(), 0);

    std::sort(ranking.begin(), ranking.end(), [&importances](int a, int b) {
        return importances[a] > importances[b];  // Descending order
    });

    return ranking;
}

void FeatureImportanceAnalyzer::NormalizeImportances(std::vector<double>& importances) {
    if (importances.empty()) return;

    double min_val = *std::min_element(importances.begin(), importances.end());
    double max_val = *std::max_element(importances.begin(), importances.end());

    // Handle negative values by shifting
    if (min_val < 0) {
        for (auto& v : importances) {
            v -= min_val;
        }
        max_val -= min_val;
        min_val = 0;
    }

    if (max_val > 1e-10) {
        for (auto& v : importances) {
            v /= max_val;
        }
    }
}

Tensor FeatureImportanceAnalyzer::CreateInputTensor(
    const std::vector<std::vector<double>>& X)
{
    if (X.empty()) {
        return Tensor({0}, DataType::Float32);
    }

    size_t n_samples = X.size();
    size_t n_features = X[0].size();

    Tensor tensor({n_samples, n_features}, DataType::Float32);
    float* data = tensor.Data<float>();

    if (!data) throw std::runtime_error("Could not prepare feature inputs");
    for (size_t i = 0; i < n_samples; i++) {
        for (size_t j = 0; j < n_features; j++) {
            data[i * n_features + j] = static_cast<float>(X[i][j]);
        }
    }

    return tensor;
}

namespace {
std::string InputError(const std::vector<std::vector<double>>& rows, const std::vector<double>& targets) {
    if (rows.empty() || rows.front().empty() || targets.empty()) return "Empty input data";
    if (rows.size() != targets.size()) return "Expected one target per input row";
    const auto width = rows.front().size();
    if (std::any_of(rows.begin(), rows.end(), [width](const auto& row) { return row.size() != width; }))
        return "Expected the same number of features in every row";
    return {};
}
}  // namespace

double FeatureImportanceAnalyzer::EvaluateModel(
    const ModelForward& forward,
    const Tensor& input,
    const std::vector<double>& y,
    const std::string& scoring)
{
    const Tensor output = forward(input);
    const size_t n_samples = y.size();
    if (output.NumElements() == 0 || output.NumElements() % n_samples != 0)
        throw std::runtime_error("Feature importance needs model scores for each input row");
    const float* output_data = output.ReadData<float>();
    if (!output_data) throw std::runtime_error("Could not read model scores");
    const size_t output_size = output.NumElements() / n_samples;

    // Unknown scoring names historically default to accuracy.
    if (scoring != "mse") {
        // Classification accuracy
        int correct = 0;
        for (size_t i = 0; i < n_samples; i++) {
            // Find predicted class (argmax)
            int pred_class = 0;
            float max_val = -std::numeric_limits<float>::infinity();

            for (size_t j = 0; j < output_size; j++) {
                float val = output_data[i * output_size + j];
                if (val > max_val) {
                    max_val = val;
                    pred_class = static_cast<int>(j);
                }
            }

            if (pred_class == static_cast<int>(y[i])) {
                correct++;
            }
        }

        return static_cast<double>(correct) / n_samples;

    } else {
        // Mean squared error (return negative so higher is still better)
        double mse = 0.0;
        for (size_t i = 0; i < n_samples; i++) {
            double pred = output_data[i * output_size];  // Assume single output
            double diff = pred - y[i];
            mse += diff * diff;
        }
        mse /= n_samples;

        return -mse;  // Negative so higher is better

    }
}

// ============================================================================
// Permutation Importance
// ============================================================================

FeatureImportanceResult FeatureImportanceAnalyzer::ComputePermutationImportance(
    const ModelForward& forward,
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    const std::vector<std::string>& feature_names,
    int n_repeats,
    const std::string& scoring,
    std::function<void(int, int)> progress_callback)
{
    FeatureImportanceResult result;
    result.method = "permutation";
    if (n_repeats <= 0) {
        result.error_message = "Expected at least one permutation repeat";
        return result;
    }

    result.error_message = InputError(X, y);
    if (!result.error_message.empty()) return result;

    int n_features = static_cast<int>(X[0].size());

    // Set feature names
    if (feature_names.empty()) {
        result.feature_names = GenerateFeatureNames(n_features);
    } else {
        result.feature_names = feature_names;
        while (result.feature_names.size() < static_cast<size_t>(n_features)) {
            result.feature_names.push_back("Feature_" + std::to_string(result.feature_names.size()));
        }
    }

    spdlog::info("Computing permutation importance for {} features, {} repeats",
                 n_features, n_repeats);

    // Compute baseline score
    result.baseline_score = EvaluateModel(forward, CreateInputTensor(X), y, scoring);
    spdlog::info("Baseline {} = {:.4f}", scoring, result.baseline_score);

    result.importances.resize(n_features, 0.0);
    result.importances_std.resize(n_features, 0.0);

    // Keep a separate tensor for each forward. A model can retain its input.
    // Shuffle only the chosen column in the tensor already needed for that pass.
    std::vector<float> column(X.size());
    std::vector<double> repeat_scores;
    repeat_scores.reserve(n_repeats);
    for (int feat = 0; feat < n_features; feat++) {
        repeat_scores.clear();
        for (int rep = 0; rep < n_repeats; rep++) {
            Tensor input = CreateInputTensor(X);
            float* values = input.Data<float>();
            for (size_t i = 0; i < X.size(); ++i) column[i] = values[i * n_features + feat];
            std::mt19937 rng(static_cast<unsigned int>(feat) * n_repeats + rep);
            portable::Shuffle(column.begin(), column.end(), rng);
            for (size_t i = 0; i < X.size(); ++i) values[i * n_features + feat] = column[i];

            double shuffled_score = EvaluateModel(forward, input, y, scoring);

            // Importance = baseline - shuffled (drop in performance)
            double importance = result.baseline_score - shuffled_score;
            repeat_scores.push_back(importance);
        }

        // Compute mean and std
        double mean = 0.0;
        for (double s : repeat_scores) {
            mean += s;
        }
        mean /= n_repeats;

        double variance = 0.0;
        for (double s : repeat_scores) {
            variance += (s - mean) * (s - mean);
        }
        variance /= n_repeats;

        result.importances[feat] = mean;
        result.importances_std[feat] = std::sqrt(variance);

        if (progress_callback) {
            progress_callback(feat + 1, n_features);
        }

        spdlog::debug("Feature {}: importance = {:.4f} +/- {:.4f}",
                     result.feature_names[feat], mean, std::sqrt(variance));
    }

    // Normalize importances
    NormalizeImportances(result.importances);

    // Compute ranking
    result.ranking = ComputeRanking(result.importances);

    result.success = true;

    spdlog::info("Permutation importance complete. Top feature: {}",
                 result.feature_names[result.ranking[0]]);

    return result;
}

// ============================================================================
// Drop-Column Importance
// ============================================================================

FeatureImportanceResult FeatureImportanceAnalyzer::ComputeDropColumnImportance(
    const ModelForward& forward,
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    const std::vector<std::string>& feature_names,
    const std::string& scoring)
{
    FeatureImportanceResult result;
    result.method = "drop_column";

    result.error_message = InputError(X, y);
    if (!result.error_message.empty()) return result;

    int n_features = static_cast<int>(X[0].size());

    // Set feature names
    if (feature_names.empty()) {
        result.feature_names = GenerateFeatureNames(n_features);
    } else {
        result.feature_names = feature_names;
    }

    while (result.feature_names.size() < static_cast<size_t>(n_features))
        result.feature_names.push_back("Feature_" + std::to_string(result.feature_names.size()));

    spdlog::info("Computing drop-column importance for {} features", n_features);

    // Compute baseline score
    result.baseline_score = EvaluateModel(forward, CreateInputTensor(X), y, scoring);

    result.importances.resize(n_features, 0.0);
    result.importances_std.resize(n_features, 0.0);

    // For each feature
    for (int feat = 0; feat < n_features; feat++) {
        Tensor input = CreateInputTensor(X);
        float* values = input.Data<float>();
        for (size_t i = 0; i < X.size(); ++i) values[i * n_features + feat] = 0.0f;
        double dropped_score = EvaluateModel(forward, input, y, scoring);

        // Importance = baseline - dropped
        result.importances[feat] = result.baseline_score - dropped_score;
    }

    // Normalize importances
    NormalizeImportances(result.importances);

    // Compute ranking
    result.ranking = ComputeRanking(result.importances);

    result.success = true;

    return result;
}

// ============================================================================
// Weight-Based Importance
// ============================================================================

FeatureImportanceResult FeatureImportanceAnalyzer::ComputeWeightImportance(
    SequentialModel& model,
    const std::vector<std::string>& feature_names)
{
    FeatureImportanceResult result;
    result.method = "weight";

    // Find the first layer with parameters (should be Linear)
    Module* first_layer = nullptr;
    for (size_t i = 0; i < model.Size(); i++) {
        Module* module = model.GetModule(i);
        if (module && module->HasParameters()) {
            first_layer = module;
            break;
        }
    }

    if (!first_layer) {
        result.success = false;
        result.error_message = "No layer with parameters found";
        return result;
    }

    // Get weights
    auto params = first_layer->GetParameters();
    auto it = params.find("weight");
    if (it == params.end()) {
        result.success = false;
        result.error_message = "No weight parameter found in first layer";
        return result;
    }

    const Tensor& weights = it->second;
    const auto& shape = weights.Shape();

    if (shape.size() != 2 || !shape[0] || !shape[1]) {
        result.success = false;
        result.error_message = "Unexpected weight shape";
        return result;
    }

    size_t out_features = shape[0];
    size_t in_features = shape[1];

    if (!feature_names.empty() && feature_names.size() != in_features) {
        result.error_message = "The model expects " + std::to_string(in_features) +
                               " input features. Select that many columns in training order.";
        return result;
    }
    spdlog::info("Computing weight importance from layer '{}' with {} input features",
                 first_layer->GetName(), in_features);

    // Set feature names
    if (feature_names.empty()) {
        result.feature_names = GenerateFeatureNames(static_cast<int>(in_features));
    } else {
        result.feature_names = feature_names;
    }

    // Compute mean absolute weight for each input feature
    result.importances.resize(in_features, 0.0);

    const float* weight_data = weights.ReadData<float>();
    if (!weight_data) {
        result.error_message = "Could not read the first layer's weights";
        return result;
    }
    for (size_t i = 0; i < out_features; ++i) {
        for (size_t j = 0; j < in_features; ++j)
            result.importances[j] += std::abs(weight_data[i * in_features + j]);
    }
    for (double& value : result.importances) value /= out_features;

    // Normalize
    NormalizeImportances(result.importances);

    // Compute ranking
    result.ranking = ComputeRanking(result.importances);

    result.success = true;

    return result;
}

} // namespace cyxwiz
