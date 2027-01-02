#pragma once

#include <cstddef>
#include <optional>
#include <string>

namespace cyxwiz {

struct TrainingRunComparisonRecord {
    std::string run_id;
    std::string run_status;
    std::string dataset_name;
    std::string preprocessing_domain;
    bool sequence_batch_enabled = false;
    std::string model_family;
    std::string primary_layer_type;
    std::string architecture_summary;
    int model_layer_count = 0;
    int epochs = 0;
    int batch_size = 0;
    float learning_rate = 0.0f;
    float train_ratio = 0.0f;
    float val_ratio = 0.0f;
    float test_ratio = 0.0f;
    size_t train_sample_count = 0;
    size_t val_sample_count = 0;
    size_t test_sample_count = 0;
    std::string train_source_name;
    std::string dev_source_name;
    std::string test_source_name;
    std::string train_origin;
    std::string dev_origin;
    std::string test_origin;
    std::string train_label_column;
    std::string dev_label_column;
    std::string test_label_column;
    std::string partition_manifest_fingerprint;
    std::string dev_schema_compatibility;
    std::string test_schema_compatibility;
    std::string dev_leakage_status;
    std::string test_leakage_status;
    std::string dev_partition_status_reason;
    std::string test_partition_status_reason;
    bool bidirectional = false;
    int hidden_size = 0;
    int num_layers = 0;
    bool save_best_checkpoint = false;
    int early_stopping_patience = 0;
    std::string checkpoint_dir;
    std::string checkpoint_used;
    bool has_validation_metrics = false;
    bool has_test_metrics = false;
    float best_val_loss = 0.0f;
    float best_val_accuracy = 0.0f;
    int best_val_loss_epoch = 0;
    int best_val_accuracy_epoch = 0;
    float final_train_loss = 0.0f;
    float final_train_accuracy = 0.0f;
    float final_test_loss = 0.0f;
    float final_test_accuracy = 0.0f;
    // The run's own measure in words where it stands in place of an accuracy
    // ("equal error rate 9.4 % at epoch 22"); empty otherwise.
    std::string val_measure;
    std::string test_measure;
    // The same for the table's order: which measure, and its values turned so
    // that more is better.
    std::string measure_key;
    std::optional<double> val_rank;
    std::optional<double> test_rank;
    float elapsed_seconds = 0.0f;
    // When the run ended, local time ("11:06"), and the epochs that ran.
    std::string finished_at;
    int epochs_run = 0;
    // The device it ran on, from its execution trace.
    std::string device_backend;  // "arrayfire_cpu"; empty when not recorded
    std::string device_name;     // "GeForce GTX 1050 Ti"
    bool device_fallback = false;  // the chosen device failed its check
    std::string try_note;  // why the scores are not the model's (TryRunNote); empty for a whole run
};

// A CSV field: quoted when it holds a comma, a quote or a line break.
inline std::string EscapeTrainingRunComparisonCsvField(
    const std::string& value) {
    bool needs_quotes = false;
    for (char c : value) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            needs_quotes = true;
            break;
        }
    }
    if (!needs_quotes) {
        return value;
    }

    std::string escaped = "\"";
    for (char c : value) {
        if (c == '"') {
            escaped += "\"\"";
        } else {
            escaped += c;
        }
    }
    escaped += '"';
    return escaped;
}

enum class TrainingRunPartitionCompatibility {
    SameManifest,
    DifferentManifest,
    Unknown
};

inline TrainingRunPartitionCompatibility CompareTrainingRunPartitions(
    const TrainingRunComparisonRecord& reference,
    const TrainingRunComparisonRecord& candidate) {
    if (reference.partition_manifest_fingerprint.empty() ||
        candidate.partition_manifest_fingerprint.empty()) {
        return TrainingRunPartitionCompatibility::Unknown;
    }
    return reference.partition_manifest_fingerprint ==
               candidate.partition_manifest_fingerprint
        ? TrainingRunPartitionCompatibility::SameManifest
        : TrainingRunPartitionCompatibility::DifferentManifest;
}

inline const char* TrainingRunPartitionCompatibilityLabel(
    TrainingRunPartitionCompatibility compatibility) {
    switch (compatibility) {
        case TrainingRunPartitionCompatibility::SameManifest:
            return "same";
        case TrainingRunPartitionCompatibility::DifferentManifest:
            return "different";
        case TrainingRunPartitionCompatibility::Unknown:
            return "unknown";
    }
    return "unknown";
}

} // namespace cyxwiz
