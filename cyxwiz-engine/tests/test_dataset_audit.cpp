#include "../src/core/audio_manifest.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/dataset_audit.h"
#include "../src/core/image_utils.h"

#include <arrow/api.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
// Last on purpose: the checks are asserts, and they must run in Release too
// (NDEBUG would compile them to nothing).
#undef NDEBUG
#include <cassert>

using namespace cyxwiz;

namespace {

namespace fs = std::filesystem;

void RequireArrowStatus(const arrow::Status& status) {
    if (!status.ok()) {
        std::cerr << status.ToString() << "\n";
        std::abort();
    }
}

template <typename T>
bool HasIssue(const DatasetAuditResult& result,
              DatasetAuditSeverity severity,
              T code) {
    for (const auto& issue : result.issues) {
        if (issue.severity == severity && issue.code == code) {
            return true;
        }
    }
    return false;
}

bool FormattedIssuesContain(const DatasetAuditResult& result,
                            const std::string& text) {
    const auto lines = FormatAuditIssueLines(result);
    for (const auto& line : lines) {
        if (line.find(text) != std::string::npos) {
            return true;
        }
    }
    return false;
}

std::shared_ptr<ArrowDataset> MakeArrowDataset() {
    arrow::DoubleBuilder feature_builder;
    arrow::DoubleBuilder varying_builder;
    arrow::StringBuilder label_builder;

    RequireArrowStatus(feature_builder.Append(1.0));
    RequireArrowStatus(feature_builder.Append(1.0));
    RequireArrowStatus(feature_builder.Append(1.0));
    RequireArrowStatus(feature_builder.Append(1.0));

    RequireArrowStatus(varying_builder.Append(0.0));
    RequireArrowStatus(varying_builder.Append(1.0));
    RequireArrowStatus(varying_builder.Append(0.0));
    RequireArrowStatus(varying_builder.Append(1.0));

    RequireArrowStatus(label_builder.Append("A"));
    RequireArrowStatus(label_builder.Append("A"));
    RequireArrowStatus(label_builder.Append("A"));
    RequireArrowStatus(label_builder.Append("B"));

    std::shared_ptr<arrow::Array> feature_array;
    std::shared_ptr<arrow::Array> varying_array;
    std::shared_ptr<arrow::Array> label_array;
    RequireArrowStatus(feature_builder.Finish(&feature_array));
    RequireArrowStatus(varying_builder.Finish(&varying_array));
    RequireArrowStatus(label_builder.Finish(&label_array));

    auto schema = arrow::schema({
        arrow::field("feature", arrow::float64()),
        arrow::field("varying", arrow::float64()),
        arrow::field("label", arrow::utf8())
    });
    std::vector<std::shared_ptr<arrow::Array>> arrays = {
        feature_array, varying_array, label_array};
    assert(feature_array && varying_array && label_array);
    auto table = arrow::Table::Make(schema, arrays, 4);
    return std::make_shared<ArrowDataset>(table, "audit_arrow");
}

std::shared_ptr<ArrowDataset> MakeDegenerateArrowDataset() {
    arrow::DoubleBuilder constant_a_builder;
    arrow::DoubleBuilder constant_b_builder;
    arrow::StringBuilder label_builder;

    for (int i = 0; i < 4; ++i) {
        RequireArrowStatus(constant_a_builder.Append(1.0));
        RequireArrowStatus(constant_b_builder.Append(2.0));
    }
    RequireArrowStatus(label_builder.Append("A"));
    RequireArrowStatus(label_builder.Append("A"));
    RequireArrowStatus(label_builder.Append("B"));
    RequireArrowStatus(label_builder.Append("B"));

    std::shared_ptr<arrow::Array> constant_a_array;
    std::shared_ptr<arrow::Array> constant_b_array;
    std::shared_ptr<arrow::Array> label_array;
    RequireArrowStatus(constant_a_builder.Finish(&constant_a_array));
    RequireArrowStatus(constant_b_builder.Finish(&constant_b_array));
    RequireArrowStatus(label_builder.Finish(&label_array));

    auto schema = arrow::schema({
        arrow::field("constant_a", arrow::float64()),
        arrow::field("constant_b", arrow::float64()),
        arrow::field("label", arrow::utf8())
    });
    std::vector<std::shared_ptr<arrow::Array>> arrays = {
        constant_a_array, constant_b_array, label_array};
    assert(constant_a_array && constant_b_array && label_array);
    auto table = arrow::Table::Make(schema, arrays, 4);
    return std::make_shared<ArrowDataset>(table, "degenerate_arrow");
}

void WriteLe16(std::ofstream& out, int16_t value) {
    out.put(static_cast<char>(value & 0xff));
    out.put(static_cast<char>((value >> 8) & 0xff));
}

void WriteLe32(std::ofstream& out, uint32_t value) {
    out.put(static_cast<char>(value & 0xff));
    out.put(static_cast<char>((value >> 8) & 0xff));
    out.put(static_cast<char>((value >> 16) & 0xff));
    out.put(static_cast<char>((value >> 24) & 0xff));
}

void WriteMonoWav16(const fs::path& path,
                    const std::vector<int16_t>& samples,
                    int sample_rate) {
    std::ofstream out(path, std::ios::binary);
    assert(out.is_open());

    const uint16_t channels = 1;
    const uint16_t bits_per_sample = 16;
    const uint32_t byte_rate = sample_rate * channels * bits_per_sample / 8;
    const uint16_t block_align = channels * bits_per_sample / 8;
    const uint32_t data_bytes = static_cast<uint32_t>(samples.size() * sizeof(int16_t));

    out.write("RIFF", 4);
    WriteLe32(out, 36 + data_bytes);
    out.write("WAVE", 4);

    out.write("fmt ", 4);
    WriteLe32(out, 16);
    WriteLe16(out, 1);
    WriteLe16(out, channels);
    WriteLe32(out, static_cast<uint32_t>(sample_rate));
    WriteLe32(out, byte_rate);
    WriteLe16(out, block_align);
    WriteLe16(out, bits_per_sample);

    out.write("data", 4);
    WriteLe32(out, data_bytes);
    for (int16_t sample : samples) {
        WriteLe16(out, sample);
    }
}

void TestTabularAudit() {
    auto dataset = MakeArrowDataset();
    float last_progress = -1.0f;
    DatasetAuditOptions options;
    options.max_numeric_samples_per_column = 2;
    options.report_progress = [&](float progress, const std::string&) {
        assert(progress >= last_progress);
        last_progress = progress;
    };
    auto result = DatasetAudit::AuditTabular(
        "audit_arrow", dataset, "label", options);

    assert(!result.HasErrors());
    assert(!result.cancelled);
    assert(last_progress == 1.0f);
    assert(result.sample_count == 4);
    assert(result.feature_count == 3);
    assert(result.class_count == 2);
    assert(HasIssue(result, DatasetAuditSeverity::Warning, "constant_column"));
    assert(HasIssue(result, DatasetAuditSeverity::Info,
                    "numeric_health_scan_sampled"));
    assert(FormatAuditSummary(result) == "Audit: 1 warning.");

    auto missing_label = DatasetAudit::AuditTabular("audit_arrow", dataset, "missing");
    assert(missing_label.HasErrors());
    assert(HasIssue(missing_label, DatasetAuditSeverity::Error, "label_column_not_found"));

    DatasetAuditOptions cancelled_options;
    cancelled_options.should_cancel = [] { return true; };
    auto cancelled = DatasetAudit::AuditTabular(
        "audit_arrow", dataset, "label", cancelled_options);
    assert(cancelled.cancelled);
}

void TestTabularDegenerateRefusal() {
    auto dataset = MakeDegenerateArrowDataset();
    auto result = DatasetAudit::AuditTabular("degenerate_arrow", dataset, "label");

    assert(result.HasErrors());
    assert(HasIssue(result, DatasetAuditSeverity::Error,
                    "too_many_degenerate_columns"));
}

void TestWideTabularAuditIsBounded() {
    constexpr int64_t kRows = 140256;
    constexpr int kColumns = 371;

    std::vector<double> values(static_cast<size_t>(kRows));
    for (int64_t row = 0; row < kRows; ++row) {
        values[static_cast<size_t>(row)] =
            static_cast<double>(row % 17);
    }
    arrow::DoubleBuilder builder;
    RequireArrowStatus(builder.AppendValues(values));
    std::shared_ptr<arrow::Array> array;
    RequireArrowStatus(builder.Finish(&array));

    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    fields.reserve(kColumns);
    arrays.reserve(kColumns);
    for (int column = 0; column < kColumns; ++column) {
        fields.push_back(arrow::field(
            "load_" + std::to_string(column), arrow::float64()));
        arrays.push_back(array);
    }
    auto table = arrow::Table::Make(
        arrow::schema(std::move(fields)), std::move(arrays), kRows);
    auto dataset = std::make_shared<ArrowDataset>(table, "wide_audit");

    float last_progress = -1.0f;
    DatasetAuditOptions options;
    options.report_progress = [&](float progress, const std::string&) {
        assert(progress >= last_progress);
        last_progress = progress;
    };
    const auto started = std::chrono::steady_clock::now();
    auto result = DatasetAudit::AuditTabular(
        "wide_audit", dataset, "", options);
    const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - started);

    assert(!result.cancelled);
    assert(!result.HasErrors());
    assert(last_progress == 1.0f);
    assert(elapsed.count() < 15);
    assert(HasIssue(result, DatasetAuditSeverity::Info,
                    "numeric_health_scan_sampled"));
}

void TestImageAudit() {
    DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = "images";
    entry.num_images = 8;
    entry.num_classes = 1;
    entry.class_names = {"cat"};

    auto result = DatasetAudit::AuditImage("images", entry);
    assert(!result.HasErrors());
    assert(result.HasWarnings());
    assert(HasIssue(result, DatasetAuditSeverity::Warning, "single_class"));
}

void TestImageSampleAudit() {
    const fs::path root = fs::temp_directory_path() / "cyxwiz_dataset_audit_image_test";
    const fs::path class_dir = root / "cat";

    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(class_dir);

    std::vector<float> pixels(4 * 4 * 3, 0.5f);
    assert(ImageUtils::SaveImage((class_dir / "valid.png").string(), pixels, 4, 4, 3));

    {
        std::ofstream bad(class_dir / "bad.png", std::ios::binary);
        bad << "not an image";
    }

    DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = root.string();
    entry.num_images = 2;
    entry.num_classes = 1;
    entry.class_names = {"cat"};

    auto result = DatasetAudit::AuditImage("images", entry);
    assert(result.HasWarnings());
    assert(HasIssue(result, DatasetAuditSeverity::Warning, "bad_image_samples") ||
           HasIssue(result, DatasetAuditSeverity::Warning, "high_bad_image_sample_ratio"));
    assert(HasIssue(result, DatasetAuditSeverity::Error, "high_bad_image_class_ratio"));
    assert(FormattedIssuesContain(result, "cat/bad.png") ||
           FormattedIssuesContain(result, "cat\\bad.png"));

    fs::remove_all(root, ec);
}

void TestAudioAudit() {
    const fs::path root = fs::temp_directory_path() / "cyxwiz_dataset_audit_audio_test";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root / "drone");
    fs::create_directories(root / "noise");
    fs::create_directories(root / "nothing");
    WriteMonoWav16(root / "drone" / "signal.wav", {0, 12000, -12000, 6000, -6000}, 16000);
    WriteMonoWav16(root / "drone" / "silent.wav", {0, 0, 0, 0, 0}, 16000);
    WriteMonoWav16(root / "drone" / "quiet.wav", {1, -1, 1, -1, 1}, 16000);
    std::ofstream(root / "drone" / "broken.wav") << "not a wave file";

    DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = root;
    LoadAudioManifest(entry);
    auto result = DatasetAudit::AuditAudio("audio", entry);
    assert(HasIssue(result, DatasetAuditSeverity::Warning, "unusable_audio_files"));
    assert(FormattedIssuesContain(result, "1 of 4 recordings cannot be used"));
    assert(FormattedIssuesContain(result, "drone/broken.wav (the file cannot be opened as audio"));
    // Silence is data: named, and not a reason to refuse the class.
    assert(HasIssue(result, DatasetAuditSeverity::Warning, "silent_audio_files"));
    assert(FormattedIssuesContain(result, "2 of 4 recordings are silent (1 all zeros, 1 below -60 dBFS RMS)"));
    assert(FormattedIssuesContain(result, "drone/silent.wav"));
    assert(FormattedIssuesContain(result, "Class 'nothing' has no recordings."));
    assert(!result.HasErrors());

    // A class the model could never learn is refused.
    std::ofstream(root / "noise" / "broken.wav") << "not a wave file";
    LoadAudioManifest(entry);
    result = DatasetAudit::AuditAudio("audio", entry);
    assert(HasIssue(result, DatasetAuditSeverity::Error, "audio_class_without_recordings"));
    assert(FormattedIssuesContain(result, "Class 'noise' has no recording that can be used (1 listed)."));

    fs::remove_all(root, ec);
}

void TestTextAudit() {
    DataRegistry::TextDatasetEntry entry;
    entry.has_labels = true;
    entry.label_column = "";
    entry.num_samples = 0;
    entry.num_classes = 0;

    auto result = DatasetAudit::AuditText("reviews", entry);
    assert(result.HasErrors());
    assert(HasIssue(result, DatasetAuditSeverity::Error, "empty_dataset"));
    assert(HasIssue(result, DatasetAuditSeverity::Warning, "missing_label_column"));
    // Loading builds no vocabulary (the Text Tokenizer node does, TOFIX129 B-8).
    assert(!HasIssue(result, DatasetAuditSeverity::Warning, "empty_vocabulary"));
}

void TestTextCsvSampleAudit() {
    const fs::path path =
        fs::temp_directory_path() / "cyxwiz_dataset_audit_text.csv";
    std::error_code ec;
    fs::remove(path, ec);

    {
        std::ofstream out(path);
        out << "text,label\n";
        out << "hello world,A\n";
        out << ",A\n";
        out << "x,B\n";
        out << "\xEF\xBF\xBD bad encoding,B\n";
    }

    DataRegistry::TextDatasetEntry entry;
    entry.source_path = path.string();
    entry.text_column = "text";
    entry.label_column = "label";
    entry.has_labels = true;
    entry.num_samples = 4;
    entry.num_classes = 2;
    entry.class_names = {"A", "B"};

    auto result = DatasetAudit::AuditText("reviews", entry);
    assert(!result.HasErrors());
    assert(HasIssue(result, DatasetAuditSeverity::Warning, "empty_text_samples"));
    assert(HasIssue(result, DatasetAuditSeverity::Warning,
                    "single_character_text_samples"));
    assert(HasIssue(result, DatasetAuditSeverity::Warning,
                    "text_encoding_replacement_markers"));
    assert(FormattedIssuesContain(result, "row 3"));

    fs::remove(path, ec);
}

void TestTextFolderSampleAudit() {
    const fs::path root =
        fs::temp_directory_path() / "cyxwiz_dataset_audit_text_folder";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root / "positive");

    {
        std::ofstream out(root / "positive" / "good.txt");
        out << "useful sample";
    }
    {
        std::ofstream out(root / "positive" / "empty.txt");
        out << "   ";
    }

    DataRegistry::TextDatasetEntry entry;
    entry.source_path = root.string();
    entry.text_column = "text";
    entry.has_labels = true;
    entry.num_samples = 2;
    entry.num_classes = 1;
    entry.class_names = {"positive"};

    auto result = DatasetAudit::AuditText("folder_reviews", entry);
    assert(HasIssue(result, DatasetAuditSeverity::Warning, "empty_text_samples"));
    assert(FormattedIssuesContain(result, "positive/empty.txt") ||
           FormattedIssuesContain(result, "positive\\empty.txt"));

    fs::remove_all(root, ec);
}

void TestTextJsonSampleAudit() {
    const fs::path path =
        fs::temp_directory_path() / "cyxwiz_dataset_audit_text.json";
    std::error_code ec;
    fs::remove(path, ec);

    {
        std::ofstream out(path);
        out << R"([{"text":"hello","label":"A"},{"text":"","label":"B"}])";
    }

    DataRegistry::TextDatasetEntry entry;
    entry.source_path = path.string();
    entry.text_column = "text";
    entry.label_column = "label";
    entry.has_labels = true;
    entry.num_samples = 2;
    entry.num_classes = 2;
    entry.class_names = {"A", "B"};

    auto result = DatasetAudit::AuditText("json_reviews", entry);
    assert(!result.HasErrors());
    assert(HasIssue(result, DatasetAuditSeverity::Warning, "empty_text_samples"));
    assert(FormattedIssuesContain(result, "item 2"));

    fs::remove(path, ec);
}

void TestTextParquetSkipsPlainTextSampleAudit() {
    DataRegistry::TextDatasetEntry entry;
    entry.source_path = "reviews.parquet";
    entry.text_column = "text";
    entry.label_column = "label";
    entry.has_labels = true;
    entry.num_samples = 2;
    entry.num_classes = 2;
    entry.class_names = {"negative", "positive"};

    auto result = DatasetAudit::AuditText("reviews_parquet_audit", entry);
    assert(!result.HasErrors());
    assert(!HasIssue(result, DatasetAuditSeverity::Warning,
                     "binary_like_text_samples"));
}

}  // namespace

int main() {
    TestTabularAudit();
    TestTabularDegenerateRefusal();
    TestWideTabularAuditIsBounded();
    TestImageAudit();
    TestImageSampleAudit();
    TestAudioAudit();
    TestTextAudit();
    TestTextCsvSampleAudit();
    TestTextFolderSampleAudit();
    TestTextJsonSampleAudit();
    TestTextParquetSkipsPlainTextSampleAudit();
    std::cout << "Dataset audit tests passed\n";
    return 0;
}
