#include "../src/core/arrow_dataset.h"
#include "../src/core/asset_preview_task.h"
#include "../src/core/async_task_manager.h"
#include "../src/core/data_input_formats.h"
#include "../src/core/data_preview_service.h"
#include "../src/core/data_registry.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/gui/data_input_capabilities.h"
#include "../src/gui/data_input_preview.h"
#include "../src/gui/data_preview_page_cache.h"
#include "../src/gui/data_preview_table_renderer.h"

#include <arrow/api.h>

#include <chrono>
#include <cstdlib>
#include <future>
#include <thread>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int checks = 0;

void Check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

std::shared_ptr<arrow::Array> FinishInt64Array(
    const std::vector<int64_t>& values) {
    arrow::Int64Builder builder;
    for (int64_t value : values) {
        auto status = builder.Append(value);
        Check(status.ok(), status.ToString());
    }
    std::shared_ptr<arrow::Array> array;
    auto status = builder.Finish(&array);
    Check(status.ok(), status.ToString());
    return array;
}

std::shared_ptr<arrow::Array> FinishNullableLabelArray() {
    arrow::StringBuilder builder;
    Check(builder.Append("a").ok(), "append label a");
    Check(builder.Append("b").ok(), "append label b");
    Check(builder.AppendNull().ok(), "append null label");
    Check(builder.Append("d").ok(), "append label d");
    Check(builder.Append("e").ok(), "append label e");
    std::shared_ptr<arrow::Array> array;
    const auto status = builder.Finish(&array);
    Check(status.ok(), status.ToString());
    return array;
}

std::shared_ptr<arrow::Table> MakePreviewTable() {
    auto schema = arrow::schema({
        arrow::field("id", arrow::int64()),
        arrow::field("value", arrow::int64()),
        arrow::field("label", arrow::utf8()),
    });
    return arrow::Table::Make(
        schema,
        {FinishInt64Array({1, 2, 3, 4, 5}),
         FinishInt64Array({10, 20, 30, 40, 50}),
         FinishNullableLabelArray()},
        5);
}

void TestPreviewSourceContract() {
    using gui::data_input::MatchesAppliedTabularPreview;
    using gui::data_input::TabularPreviewSource;
    for (const auto& [format, type] :
         std::vector<std::pair<std::string, int>>{
             {"csv", 1}, {"tsv", 2}, {"parquet", 4},
             {"feather", 7}, {"arrow", 8}, {"ipc", 8}}) {
        const TabularPreviewSource source{
            "preview." + format, type, true, ",", '.', "NA", 0, 12};
        const std::map<std::string, std::string> applied{
            {"file_path", source.path}, {"file_type", format},
            {"has_header", "true"}, {"delimiter", ","},
            {"decimal_point", "."}, {"missing_value_tokens", "NA"},
            {"skip_rows", "0"}, {"max_rows", "12"}};
        Check(MatchesAppliedTabularPreview(applied, source),
              format + ": canonical Apply settings must permit registered preview");
        auto restored = applied;
        Check(MatchesAppliedTabularPreview(restored, source),
              format + ": restored settings must retain registered preview eligibility");
        restored.erase("file_type");
        restored["type"] = format;
        Check(MatchesAppliedTabularPreview(restored, source),
              format + ": legacy format key must remain compatible");
        restored["file_type"] = "auto";
        Check(MatchesAppliedTabularPreview(restored, source),
              format + ": concrete legacy format must resolve alongside canonical auto");
        restored["type"] = "auto";
        Check(MatchesAppliedTabularPreview(restored, source),
              format + ": auto must resolve from the source extension");
        restored["file_type"] = format;
        Check(MatchesAppliedTabularPreview(restored, source),
              format + ": canonical concrete format must resolve alongside legacy auto");
        restored["file_type"] = " \t" + format + "\n";
        Check(MatchesAppliedTabularPreview(restored, source),
              format + ": normalized aliases must match effective format");
        restored["type"] = "json";
        Check(!MatchesAppliedTabularPreview(restored, source),
              format + ": conflicting concrete aliases must not reuse registered preview");
        auto changed = source;
        changed.path = "different." + format;
        Check(!MatchesAppliedTabularPreview(applied, changed), "changed path must invalidate preview");
        changed = source;
        changed.detected_type = 3;
        Check(!MatchesAppliedTabularPreview(applied, changed), "changed format must invalidate preview");
        changed = source;
        changed.has_header = false;
        Check(!MatchesAppliedTabularPreview(applied, changed), "changed header must invalidate preview");
        changed = source;
        changed.delimiter = ";";
        Check(!MatchesAppliedTabularPreview(applied, changed), "changed delimiter must invalidate preview");
        changed = source;
        changed.decimal_point = ',';
        Check(!MatchesAppliedTabularPreview(applied, changed), "changed decimal point must invalidate preview");
        changed = source;
        changed.missing_value_tokens = "null";
        Check(!MatchesAppliedTabularPreview(applied, changed), "changed null tokens must invalidate preview");
        changed = source;
        changed.skip_rows = 5;
        Check(!MatchesAppliedTabularPreview(applied, changed), "changed skip rows must invalidate preview");
        changed = source;
        changed.max_rows = 1;
        Check(!MatchesAppliedTabularPreview(applied, changed), "changed row limit must invalidate preview");
        restored = applied;
        restored["file_type"] = "unknown";
        Check(!MatchesAppliedTabularPreview(restored, source), "unknown format must fail closed");
    }
    {
        // Apply stores a source inside the project project-relative; the
        // reopened dialog holds the resolved path. They are the same source.
        const fs::path project_root = fs::temp_directory_path() / "cyxwiz_preview_project";
        const TabularPreviewSource source{
            (project_root / "data" / "preview.csv").lexically_normal().string(),
            1, true, ",", '.', "", 0, 0};
        const std::map<std::string, std::string> applied{
            {"file_path", "data/preview.csv"}, {"file_type", "csv"},
            {"has_header", "true"}, {"delimiter", ","},
            {"decimal_point", "."}, {"missing_value_tokens", ""},
            {"skip_rows", "0"}, {"max_rows", "0"}};
        Check(MatchesAppliedTabularPreview(applied, source, project_root.string()),
              "project-relative applied path must match the resolved dialog path");
        Check(!MatchesAppliedTabularPreview(applied, source,
                  (project_root / "other").string()),
              "a different project root must not match");
    }
    const TabularPreviewSource parquet{"preview.parquet", 4, true, ",", '.', "", 0, 0};
    Check(!MatchesAppliedTabularPreview({}, parquet), "unapplied source cannot reuse registered preview");
    for (const auto& [extension, type] :
         std::vector<std::pair<std::string, int>>{
             {"parquet", 4}, {"feather", 7}, {"arrow", 8}, {"ipc", 8},
             {"xlsx", 5}, {"json", 3}, {"hdf5", 6}, {"h5", 6}, {"HDF", 6}, {"unknown", 0}}) {
        for (int selected_type : {0, type}) {
            const auto rejected = gui::data_input::LoadDelimitedPreview(
                "not-opened." + extension, true, ',', selected_type);
            // JSON Lines (TOFIX143) and HDF5 (TOFIX189) load and preview once
            // applied, like Parquet.
            const bool loads = type != 5 &&
                (type != 6 || cyxwiz::data_input::kHdf5BuildAvailable);
            const auto* expected_reason = loads
                ? "Apply this source first" : "loading is not supported";
            Check(rejected.error.find(expected_reason) != std::string::npos &&
                      rejected.columns.empty() && rejected.rows.empty(),
                  extension + " (type " + std::to_string(selected_type) +
                      "): non-delimited preview must reject before file I/O; got: " + rejected.error);
        }
    }
    for (const auto* format : {"auto", "hdf5", "h5"}) {
        const TabularPreviewSource source{"not-opened.h5", 0, true, ",", '.', "", 0, 0};
        const std::map<std::string, std::string> applied{
            {"file_path", source.path}, {"file_type", format},
            {"has_header", "true"}, {"delimiter", ","},
            {"decimal_point", "."}, {"missing_value_tokens", ""},
            {"skip_rows", "0"}, {"max_rows", "0"}};
        Check(MatchesAppliedTabularPreview(applied, source) ==
                  cyxwiz::data_input::kHdf5BuildAvailable,
              "Matching saved HDF5 settings reuse the registered preview when the build loads HDF5");
    }
}

} // namespace

int main() {
    TestPreviewSourceContract();
    const std::vector<std::string> headers = {"", "duplicate", "duplicate"};
    const std::vector<cyxwiz::DataPreviewColumn> descriptors = {{"id"}, {"an unusually long column name"}};
    const gui::DataPreviewColumnNames plain(headers), detailed(descriptors);
    Check(plain.size() == 3 && plain[0].empty() && &plain[2] == &headers[2],
          "borrow Data Input headers without collapsing duplicates or copying strings");
    Check(plain.schema().empty() && detailed.schema().data() == descriptors.data(),
          "retain the original HDF5 sample statistics without creating any for plain headers");
    Check(detailed.size() == 2 && &detailed[1] == &descriptors[1].name,
          "borrow full schema names in their original order");

    gui::data_input::PreviewPageCache page_cache(2, 2);
    page_cache.PutPage(0, {{"r0"}, {"r1"}});
    page_cache.PutPage(2, {{"r2"}, {"r3"}});
    Check(page_cache.PageCount() == 2 && page_cache.RowCount() == 4,
          "preview cache should retain only configured bounded pages");
    Check(page_cache.FindRow(0) && (*page_cache.FindRow(0))[0] == "r0",
          "preview cache should resolve a row by virtual dataset index");
    page_cache.PutPage(4, {{"r4"}, {"r5"}});
    Check(page_cache.FindRow(0) != nullptr,
          "recently used preview page should survive LRU eviction");
    Check(page_cache.FindRow(2) == nullptr,
          "least-recently used preview page should be evicted");
    Check(page_cache.FindRow(5) && (*page_cache.FindRow(5))[0] == "r5",
          "new preview page should be available after eviction");
    Check(page_cache.AlignOffset(5) == 4,
          "preview row should align to its bounded page offset");

    const fs::path preambled_csv_path =
        fs::temp_directory_path() / "cyxwiz_preambled_preview.csv";
    {
        std::ofstream csv(preambled_csv_path, std::ios::binary | std::ios::trunc);
        csv << "Dataset information\n"
            << "Copyright notice\n"
            << "License terms,with,commas\n"
            << "----------------\n"
            << "class,feature_a,feature_b\n"
            << "neg,1,2\n"
            << "pos,3,4\n";
    }
    const auto preambled_preview = gui::data_input::LoadDelimitedPreview(
        preambled_csv_path.string(), true, ',', 1, 4);
    Check(preambled_preview.error.empty(),
          "preambled CSV preview should load after skipping source metadata");
    Check(preambled_preview.columns ==
              std::vector<std::string>({"class", "feature_a", "feature_b"}),
          "first row after skipped metadata should become the header");
    Check(preambled_preview.rows.size() == 2 &&
              preambled_preview.rows[0][0] == "neg" &&
              preambled_preview.rows[1][2] == "4",
          "preambled CSV preview should return data rows after the header");
    const auto over_skipped_preview = gui::data_input::LoadDelimitedPreview(
        preambled_csv_path.string(), true, ',', 1, 50);
    Check(over_skipped_preview.error.find("No tabular rows remain") !=
              std::string::npos,
          "preview should explain when skip_rows consumes the source");
    const auto auto_csv = gui::data_input::LoadDelimitedPreview(
        preambled_csv_path.string(), true, ',', 0, 4);
    Check(auto_csv.error.empty() && auto_csv.rows == preambled_preview.rows,
          "Auto CSV preview must preserve delimited source sampling");

    const fs::path tsv_path = fs::temp_directory_path() / "cyxwiz_auto_preview.tsv";
    {
        std::ofstream tsv(tsv_path);
        tsv << "first\tsecond\n1\t2\n";
    }
    const auto auto_tsv = gui::data_input::LoadDelimitedPreview(tsv_path.string(), true, ',', 0);
    Check(auto_tsv.error.empty() && auto_tsv.columns.size() == 2 &&
              auto_tsv.rows == std::vector<std::vector<std::string>>{{"1", "2"}},
          "Auto TSV preview must use tabs, not the default comma");
    fs::remove(tsv_path);

    // A folder's kind and classes (TOFIX129 B-10).
    {
        const fs::path folder = fs::temp_directory_path() / "cyxwiz_scan_folder";
        fs::remove_all(folder);
        for (const char* file : {"cat/a.jpg", "cat/b.png", "dog/c.jpg", "dog/deep/d.jpeg", "notes/readme.txt"}) {
            fs::create_directories((folder / file).parent_path());
            std::ofstream(folder / file) << "x";
        }
        const auto scan = gui::data_input::ScanFolder(folder.string());
        Check(scan.kind == gui::data_input::FolderKind::Images && scan.files == 4 &&
                  scan.class_names == std::vector<std::string>({"cat", "dog"}),
              "a folder of image class folders reads as Images with classes cat and dog");
        fs::remove_all(folder);
        fs::create_directories(folder);
        for (const char* file : {"a.wav", "b.wav", "labels.csv"}) std::ofstream(folder / file) << "x";
        const auto flat = gui::data_input::ScanFolder(folder.string());
        Check(flat.kind == gui::data_input::FolderKind::Audio && flat.files == 2 && flat.class_names.empty(),
              "a flat folder of clips reads as Audio without classes");
        Check(gui::data_input::ScanFolder((folder / "missing").string()).kind ==
                  gui::data_input::FolderKind::Unknown,
              "a missing folder is Unknown");
        fs::remove_all(folder);
    }

    // How a Data Input reads such a folder, in the dialog and for a new one
    {
        using namespace gui::data_input;
        using cyxwiz::loaders::FileCategory;
        const auto is = [](const std::optional<FolderUse>& use, FileCategory category, const char* key, int layout) {
            return use && use->category == category && std::string(use->layout_key) == key && use->layout == layout;
        };
        Check(is(UseOfFolder(FolderKind::Images, false), FileCategory::Image, "image_layout",
                 static_cast<int>(ImageLayout::ClassSubdirs)) &&
                  is(UseOfFolder(FolderKind::Images, true), FileCategory::Image, "image_layout",
                     static_cast<int>(ImageLayout::FlatWithCSV)),
              "images: class folders, or a CSV for a flat folder");
        Check(is(UseOfFolder(FolderKind::Audio, true), FileCategory::Audio, "audio_layout",
                 static_cast<int>(AudioLayout::FlatWithCSV)) &&
                  is(UseOfFolder(FolderKind::Audio, true, true), FileCategory::Audio, "audio_layout",
                     static_cast<int>(AudioLayout::NoLabels)) &&
                  is(UseOfFolder(FolderKind::Audio, false, true), FileCategory::Audio, "audio_layout",
                     static_cast<int>(AudioLayout::ClassSubdirs)),
              "recordings: noises and rooms in a flat folder need no labels");
        Check(is(UseOfFolder(FolderKind::Text, true), FileCategory::Text, "text_layout",
                 static_cast<int>(TextLayout::CorpusSubdirs)) &&
                  !UseOfFolder(FolderKind::Unknown, true),
              "texts are a corpus folder, and a folder of neither says nothing");
    }

    // The quote character (TOFIX129 B-3): a single quote groups the comma,
    // an empty quote reads quotes as text; the preview, the applied-settings
    // match and the registry load all follow it.
    const fs::path single_quote_path = fs::temp_directory_path() / "cyxwiz_single_quote.csv";
    {
        std::ofstream csv(single_quote_path, std::ios::binary | std::ios::trunc);
        csv << "text,label\n'a, b',x\n\"c\",y\n";
    }
    const auto single = gui::data_input::LoadDelimitedPreview(
        single_quote_path.string(), true, ',', 1, 0, 25, '\'');
    Check(single.error.empty() &&
              single.rows == std::vector<std::vector<std::string>>{{"a, b", "x"}, {"\"c\"", "y"}},
          "a single-quote preview groups 'a, b' and keeps double quotes as text");
    {
        std::ofstream csv(single_quote_path, std::ios::binary | std::ios::trunc);
        csv << "text,label\n\"5\" screen,x\n";
    }
    const auto unquoted = gui::data_input::LoadDelimitedPreview(
        single_quote_path.string(), true, ',', 1, 0, 25, '\0');
    Check(unquoted.error.empty() &&
              unquoted.rows == std::vector<std::vector<std::string>>{{"\"5\" screen", "x"}},
          "an empty quote character reads quotes as ordinary text");
    {
        const gui::data_input::TabularPreviewSource source{
            single_quote_path.string(), 1, true, ",", '.', "", 0, 0, '\''};
        std::map<std::string, std::string> applied{
            {"file_path", source.path}, {"file_type", "csv"}, {"has_header", "true"},
            {"delimiter", ","}, {"decimal_point", "."}, {"missing_value_tokens", ""},
            {"skip_rows", "0"}, {"max_rows", "0"}, {"quote_char", "'"}};
        Check(gui::data_input::MatchesAppliedTabularPreview(applied, source),
              "the applied quote character matches the dialog's");
        applied.erase("quote_char");
        Check(!gui::data_input::MatchesAppliedTabularPreview(applied, source),
              "a node without quote_char was applied with '\"', so a single-quote source does not match");
    }
    {
        std::ofstream csv(single_quote_path, std::ios::binary | std::ios::trunc);
        csv << "\xEF\xBB\xBFtext,label\nhello,x\n";
    }
    const auto bom = gui::data_input::LoadDelimitedPreview(single_quote_path.string(), true, ',', 1);
    Check(bom.error.empty() && bom.columns == std::vector<std::string>({"text", "label"}),
          "a UTF-8 byte order mark is not part of the first column's name");
    fs::remove(single_quote_path);

    const fs::path quoted_csv_path =
        fs::temp_directory_path() / "cyxwiz_quoted_preview.csv";
    {
        std::ofstream csv(quoted_csv_path, std::ios::binary | std::ios::trunc);
        csv << "statement,status,optional\r\n"
            << "\"Good, really \"\"good\"\"\",positive,\r\n"
            << "\"First line\nsecond line\",negative,001\r\n";
    }
    const auto quoted = gui::data_input::LoadDelimitedPreview(
        quoted_csv_path.string(), true, ',', 1);
    Check(quoted.error.empty() && quoted.rows.size() == 2,
          "quoted CSV preview should count logical records, not physical lines");
    Check(quoted.rows[0] == std::vector<std::string>({"Good, really \"good\"", "positive", ""}) &&
          quoted.rows[1] == std::vector<std::string>({"First line\nsecond line", "negative", "001"}),
          "preview must preserve quoted commas, escapes, multiline text, empty and string values");
    const auto labels = gui::data_input::ComputeLabelDistribution(
        quoted.columns, quoted.rows, "status");
    Check(labels.total == 2 && labels.values.size() == 2 &&
          labels.values[0].first == "negative" && labels.values[1].first == "positive",
          "sentiment distribution must count labels, not sentence fragments");
    const auto sample_labels = gui::data_input::ComputeLabelDistribution(
        {"status"}, {{""}, {"(empty)"}, {"(empty) (2)"}, {""}}, "status");
    Check(sample_labels.error.empty() && sample_labels.total == 4 &&
          sample_labels.values == std::vector<std::pair<std::string, size_t>>(
              {{"(empty) (3)", 2}, {"(empty)", 1}, {"(empty) (2)", 1}}),
          "empty cells must stay separate from literal labels even when the first suffix is taken");
    const auto duplicate_label = gui::data_input::ComputeLabelDistribution(
        {"status", "status"}, {{"positive", "negative"}}, "status");
    Check(duplicate_label.column == "status" && duplicate_label.total == 0 &&
          duplicate_label.values.empty() && duplicate_label.error.find("ambiguous") != std::string::npos,
          "duplicate headers must not silently summarize the first label column");
    const auto headerless = gui::data_input::LoadDelimitedPreview(
        quoted_csv_path.string(), false, ',', 1, 1, 1);
    Check(headerless.error.empty() &&
          headerless.columns == std::vector<std::string>({"Column1", "Column2", "Column3"}) &&
          headerless.rows.size() == 1 && headerless.rows.front() == quoted.rows.front(),
          "first headerless record must provide both generated column names and the first data row");
    const auto bounded = gui::data_input::LoadDelimitedPreview(
        quoted_csv_path.string(), true, ',', 1, 0, 2);
    Check(bounded.rows.size() == 1, "preview must honor its logical-record limit");
    {
        std::ofstream csv(quoted_csv_path, std::ios::trunc);
        csv << "statement,status\n\"unterminated,positive\n";
    }
    const auto malformed = gui::data_input::LoadDelimitedPreview(
        quoted_csv_path.string(), true, ',', 1);
    Check(malformed.rows.empty() && malformed.error.find("unterminated") != std::string::npos,
          "malformed quoted rows must report an error, not fabricated preview data");
    fs::remove(quoted_csv_path);

    const fs::path limited_parquet_path =
        fs::temp_directory_path() / "cyxwiz_limited_csv_cache.parquet";
    Check(cyxwiz::ParquetBackedDataset::ConvertCsvToParquet(
              preambled_csv_path.string(),
              limited_parquet_path.string(),
              true,
              ',',
              4,
              1),
          "disk-backed CSV conversion should accept a bounded row limit");
    auto limited_parquet = cyxwiz::ParquetBackedDataset::Open(
        limited_parquet_path.string(), "limited_parquet");
    Check(limited_parquet && limited_parquet->GetNumRows() == 1,
          "disk-backed CSV conversion should preserve exactly max_rows rows");

    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.UnregisterTabularDataset("preview_arrow");
    registry.UnregisterTabularDataset("preview_parquet");

    auto table = MakePreviewTable();
    Check(registry.RegisterArrowTable(table, "preview_arrow") != nullptr,
          "Arrow preview fixture should register");

    cyxwiz::DataPreviewRequest request;
    request.dataset_name = "preview_arrow";
    request.offset = 1;
    request.row_limit = 2;
    request.selected_columns = {"id", "label"};
    auto page = cyxwiz::DataPreviewService::PreviewRegisteredTabular(
        registry, request);
    Check(page.ok, page.reason);
    Check(page.status == cyxwiz::DataPreviewStatus::Ready,
          "successful preview should have Ready status");
    Check(page.backend == "Arrow", "Arrow page should report backend");
    Check(page.total_rows == 5, "Arrow total rows should be preserved");
    Check(page.offset == 1, "Arrow offset should echo request");
    Check(page.rows_returned == 2, "Arrow should return requested bounded rows");
    Check(page.has_next && page.next_offset == 3,
          "Arrow next cursor should advance by returned rows");
    Check(page.schema.size() == 2 && page.schema[0].name == "id" &&
              page.schema[1].name == "label",
          "Arrow selected schema should be ordered");
    Check(page.rows[0][0] == "2" && page.rows[0][1] == "b",
          "Arrow preview should start at offset");
    Check(page.rows[1][1] == "<null>" &&
              page.schema[1].sampled_values == 2 &&
              page.schema[1].sampled_nulls == 1,
          "preview schema should report page-local null counts");

    // Hold the original object alive to prove the cache compares registrations,
    // not just lifetime, row counts or schema. The replacement has the same headers.
    {
        gui::data_input::PreviewPageCache cached(2, 2);
        auto first = registry.GetArrowDataset(request.dataset_name);
        const auto source = [&] {
            return cyxwiz::DataPreviewService::RegisteredSource(registry, request.dataset_name);
        };
        Check(cached.CheckSource(source(), 1, &page.source), "accept the active Arrow page");
        cached.PutPage(0, {{"old"}});
        Check(!cached.NeedsSourceCheck(1) && cached.NeedsSourceCheck(2),
              "an idle catalog change requests a registration check");
        Check(cached.CheckSource(source(), 2) && cached.FindRow(0) != nullptr,
              "a catalog refresh for the same owner keeps cached rows");
        auto replacement = registry.RegisterArrowTable(table, request.dataset_name);
        Check(replacement && first != replacement, "replace table without changing schema or row count");
        auto fresh = cyxwiz::DataPreviewService::PreviewRegisteredTabular(registry, request);
        Check(fresh.ok && !cached.CheckSource(source(), 2, &fresh.source) && cached.RowCount() == 0,
              "a fresh page cannot mix with cached old rows before the catalog pump");
        Check(!cached.CheckSource(source(), 2, &page.source),
              "reject a late old page even when the preview is empty");
        Check(cached.CheckSource(source(), 3, &fresh.source), "accept replacement after invalidation");
        cached.PutPage(0, {{"fresh"}});
        first.reset();
        Check(page.source.expired(), "finished pages do not retain old Arrow datasets");
        registry.UnregisterTabularDataset(request.dataset_name);
        Check(!cached.CheckSource(source(), 4) && cached.PageCount() == 0,
              "removal retires cached rows while another reader holds the table");
        registry.RegisterArrowTable(table, request.dataset_name);
    }

    cyxwiz::DataPreviewRequest cancelled_request;
    cancelled_request.dataset_name = "preview_arrow";
    cancelled_request.row_limit = 2;
    cancelled_request.cancel_requested = []() { return true; };
    const auto cancelled = cyxwiz::DataPreviewService::PreviewRegisteredTabular(
        registry, cancelled_request);
    Check(!cancelled.ok &&
              cancelled.status == cyxwiz::DataPreviewStatus::Cancelled,
          "cooperatively cancelled preview should return typed Cancelled status");

    request.selected_columns = {"missing"};
    auto missing = cyxwiz::DataPreviewService::PreviewRegisteredTabular(
        registry, request);
    Check(!missing.ok &&
              missing.status == cyxwiz::DataPreviewStatus::InvalidRequest &&
              missing.reason.find("missing") != std::string::npos,
          "missing preview column should produce typed failure");

    const fs::path parquet_path =
        fs::temp_directory_path() / "cyxwiz_data_preview_service.parquet";
    auto arrow_dataset = registry.GetArrowDataset("preview_arrow");
    Check(arrow_dataset && arrow_dataset->ExportParquet(parquet_path.string()),
          "preview fixture should export to Parquet");
    auto parquet_dataset = cyxwiz::ParquetBackedDataset::Open(
        parquet_path.string(), "preview_parquet");
    Check(parquet_dataset != nullptr, "Parquet preview fixture should open");
    registry.RegisterParquetBacked("preview_parquet", parquet_dataset);
    auto source_match = registry.FindTabularDatasetBySourcePath(parquet_path.string());
    Check(source_match && *source_match == "preview_parquet",
           "registered Parquet source path should resolve to dataset name");
    const std::map<std::string, std::string> parquet_parameters{
        {"file_type", "PARQUET"}, {"file_path", parquet_path.string()},
        {"has_header", "true"}, {"delimiter", ","}, {"decimal_point", "."},
        {"missing_value_tokens", ""}, {"skip_rows", "0"}, {"max_rows", "0"}};
    Check(gui::data_input::MatchesAppliedTabularPreview(parquet_parameters,
              {parquet_path.string(), 4, true, ",", '.', "", 0, 0}),
          "applied canonical Parquet must reach registered paging, not CSV sampling");
    const auto binary_sample = gui::data_input::LoadDelimitedPreview(
        parquet_path.string(), true, ',', 4);
    Check(binary_sample.error.find("Apply this source first") != std::string::npos &&
              binary_sample.rows.empty(),
          "real Parquet bytes must never be parsed as a delimited preview");

    cyxwiz::DataPreviewRequest parquet_request;
    parquet_request.dataset_name = "preview_parquet";
    parquet_request.offset = 3;
    parquet_request.row_limit = 20;
    parquet_request.selected_columns = {"value"};
    auto parquet_page = cyxwiz::DataPreviewService::PreviewRegisteredTabular(
        registry, parquet_request);
    Check(parquet_page.ok, parquet_page.reason);
    Check(parquet_page.source.lock() == parquet_dataset, "Parquet page reports its actual registration");
    Check(parquet_page.backend == "Parquet", "Parquet page should report backend");
    Check(parquet_page.rows_returned == 2,
          "Parquet preview should cap at available rows");
    Check(!parquet_page.has_next && parquet_page.next_offset == 5,
          "Parquet next cursor should terminate at row count");
    Check(parquet_page.rows[0][0] == "40" &&
              parquet_page.rows[1][0] == "50",
          "Parquet preview should read only requested tail rows");

    // Exercise the same worker and main-thread delivery path as the Asset Browser.
    {
        using namespace std::chrono_literals;
        auto& manager = cyxwiz::AsyncTaskManager::Instance();
        manager.Initialize(1);
        cyxwiz::assets::PreviewTask preview;
        const auto receive = [&]() {
            const auto deadline = std::chrono::steady_clock::now() + 10s;
            while (std::chrono::steady_clock::now() < deadline) {
                manager.ProcessCompletedCallbacks();
                if (auto result = preview.TakeReady()) return std::move(*result);
                std::this_thread::sleep_for(1ms);
            }
            Check(false, "asset preview worker timed out");
            return cyxwiz::assets::PreviewResult{};
        };
        std::promise<void> release;
        auto gate = release.get_future().share();
        manager.RunAsync("preview test barrier", [gate](cyxwiz::LambdaTask&) { gate.wait(); });
        preview.Start(parquet_path.string(), "preview_parquet");
        Check(preview.Pending() && !preview.TakeReady(), "start returns before a worker is available");
        preview.Start("missing.csv", "preview_arrow");
        release.set_value();
        auto first = receive();
        Check(first.dataset_name == "preview_arrow" && first.source.lock() == arrow_dataset &&
                  first.peek.rows.size() == 5 && first.column_types.size() == 3,
              "latest selected registration supplies the rows without a disk read");
        preview.Start(parquet_path.string(), "preview_parquet");
        auto second = receive();
        Check(second.source.lock() == parquet_dataset && second.peek.rows.size() == 5,
              "registered Parquet preview reads on a worker");
        preview.Start(parquet_path.string(), "");
        auto disk = receive();
        Check(disk.dataset_name.empty() && disk.peek.ok && disk.peek.rows.size() == 5,
              "unregistered file preview from disk");
        preview.Start(parquet_path.string(), "");
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (manager.HasActiveTasks() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(1ms);
        Check(!manager.HasActiveTasks(), "old read retired before delivery");
        preview.Start("missing.csv", "");
        auto missing_file = receive();
        Check(!missing_file.peek.ok && !missing_file.peek.error.empty() && !preview.Pending(),
              "retired results cannot overwrite a new selection");
        preview.Start(parquet_path.string(), "");
        preview.Cancel();
        Check(!preview.Pending() && !preview.TakeReady(), "closing a preview retires its mailbox");
        Check(manager.Shutdown().drained, "preview worker drained");
    }

    // Sorted labels deliberately place every second class beyond the old 24-row preview.
    arrow::StringBuilder text_builder;
    arrow::StringBuilder class_builder;
    for (int row = 0; row < 60; ++row) {
        Check(text_builder.Append("Document " + std::to_string(row)).ok(), "append raw text");
        Check(class_builder.Append(row < 40 ? "class-one" : "class-two").ok(), "append class");
    }
    std::shared_ptr<arrow::Array> texts, classes;
    Check(text_builder.Finish(&texts).ok() && class_builder.Finish(&classes).ok(), "finish text fixture");
    auto text_table = arrow::Table::Make(arrow::schema({
        arrow::field("body", arrow::utf8()), arrow::field("category", arrow::utf8())}),
        {texts, classes});
    Check(registry.RegisterArrowTable(text_table, "generic_text_preview") != nullptr, "register raw text");
    cyxwiz::DataPreviewRequest text_request;
    text_request.dataset_name = "generic_text_preview";
    text_request.row_limit = 10;
    text_request.summarize_label_column = "category";
    const auto text_page = cyxwiz::DataPreviewService::PreviewRegisteredTabular(registry, text_request);
    Check(text_page.ok && text_page.rows_returned == 10 && text_page.total_rows == 60 && text_page.has_next,
          "text page must retain actual dataset extent beyond its first rows");
    Check(text_page.label_summary_complete && text_page.label_counts ==
          std::vector<std::pair<std::string, size_t>>({{"class-one", 40}, {"class-two", 20}}),
          "full class distribution must include classes absent from the first page");
    text_request.offset = 50;
    text_request.summarize_label_column.clear();
    const auto text_tail = cyxwiz::DataPreviewService::PreviewRegisteredTabular(registry, text_request);
    Check(text_tail.ok && text_tail.rows.front()[0] == "Document 50" && !text_tail.has_next &&
          text_tail.label_counts.empty(), "later text pages must navigate without recomputing full class statistics");
    text_request.offset = 0;
    text_request.summarize_label_column = "missing";
    const auto missing_label = cyxwiz::DataPreviewService::PreviewRegisteredTabular(registry, text_request);
    Check(missing_label.ok && !missing_label.label_summary_complete && !missing_label.label_summary_error.empty(),
          "invalid label column must explain missing distribution without blocking row preview");
    text_request.summarize_label_column = "category";
    int cancellation_checks = 0;
    text_request.cancel_requested = [&] { return ++cancellation_checks > 2; };
    const auto cancelled_labels = cyxwiz::DataPreviewService::PreviewRegisteredTabular(registry, text_request);
    Check(cancelled_labels.status == cyxwiz::DataPreviewStatus::Cancelled,
          "cancelled text summary must not be published as complete");
    registry.UnregisterTabularDataset("generic_text_preview");

    arrow::StringBuilder nullable_labels;
    Check(nullable_labels.AppendNull().ok() && nullable_labels.Append("<null>").ok() &&
          nullable_labels.Append("").ok() && nullable_labels.AppendNull().ok(),
          "append null, literal null marker and empty string labels");
    std::shared_ptr<arrow::Array> nullable_classes;
    Check(nullable_labels.Finish(&nullable_classes).ok(), "finish nullable labels");
    auto nullable_table = arrow::Table::Make(
        arrow::schema({arrow::field("category", arrow::utf8())}), {nullable_classes});
    Check(registry.RegisterArrowTable(nullable_table, "nullable_labels") != nullptr,
          "register nullable label fixture");
    cyxwiz::DataPreviewRequest nullable_request;
    nullable_request.dataset_name = "nullable_labels";
    nullable_request.row_limit = 1;
    nullable_request.summarize_label_column = "category";
    const auto nullable_page = cyxwiz::DataPreviewService::PreviewRegisteredTabular(registry, nullable_request);
    Check(nullable_page.ok && nullable_page.label_summary_complete &&
          nullable_page.label_counts == std::vector<std::pair<std::string, size_t>>(
              {{"<null> (2)", 2}, {"", 1}, {"<null>", 1}}),
          "full label summary must distinguish nulls, literal null markers and empty strings");
    registry.UnregisterTabularDataset("nullable_labels");

    Check(nullable_labels.AppendNull().ok(), "append null at class budget boundary");
    for (int label = 0; label < 1000; ++label) {
        Check(nullable_labels.Append(std::to_string(label)).ok(), "append unique label");
    }
    Check(nullable_labels.Finish(&nullable_classes).ok(), "finish over-budget labels");
    auto large_table = arrow::Table::Make(nullable_table->schema(), {nullable_classes});
    Check(registry.RegisterArrowTable(large_table, "large_labels") != nullptr,
          "register over-budget label fixture");
    nullable_request.dataset_name = "large_labels";
    const auto large_page = cyxwiz::DataPreviewService::PreviewRegisteredTabular(registry, nullable_request);
    Check(large_page.ok && !large_page.label_summary_complete && large_page.label_counts.empty() &&
          large_page.label_summary_error.find("1000 classes") != std::string::npos,
          "null labels count toward the class budget without blocking the row preview");
    registry.UnregisterTabularDataset("large_labels");

    cyxwiz::DataPreviewRequest unknown_request;
    unknown_request.dataset_name = "not_registered";
    auto unknown = cyxwiz::DataPreviewService::PreviewRegisteredTabular(
        registry, unknown_request);
    Check(!unknown.ok &&
              unknown.status == cyxwiz::DataPreviewStatus::Unsupported &&
              unknown.reason.find("registered tabular") != std::string::npos,
          "unknown dataset should produce unsupported reason");

    registry.UnregisterTabularDataset("preview_arrow");
    registry.UnregisterTabularDataset("preview_parquet");
    std::error_code ec;
    fs::remove(parquet_path, ec);
    limited_parquet.reset();
    fs::remove(limited_parquet_path, ec);
    fs::remove(preambled_csv_path, ec);

    // Dataset names are unique among a graph's Data Inputs (TOFIX160 P2).
    namespace di = gui::data_input;
    Check(di::UniqueDatasetName("mnist", {}) == "mnist", "a free name stays");
    Check(di::UniqueDatasetName("mnist", {"other"}) == "mnist", "another name does not matter");
    Check(di::UniqueDatasetName("mnist", {"mnist"}) == "mnist_2", "a taken name gets _2");
    Check(di::UniqueDatasetName("mnist", {"mnist", "mnist_2"}) == "mnist_3", "the next free number");

    std::cout << "Data preview service test passed: " << checks << " checks\n";
    return 0;
}
