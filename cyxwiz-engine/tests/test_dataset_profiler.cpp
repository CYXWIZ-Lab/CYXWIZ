// Dataset profiler (TOFIX134 P3.5): known numbers on a small table through
// the real query engine.

#include "../src/core/async_task_manager.h"
#include "../src/core/data_budget.h"
#include "../src/core/data_registry.h"
#include "../src/core/dataset_profiler.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/graph_compiler_dataset_hooks.h"
#include "../src/core/normalize_from_training.h"
#include "../src/gui/data_studio/profile_view.h"

#include <arrow/api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iostream>
#include <string>

using namespace cyxwiz;
namespace fs = std::filesystem;

namespace {
void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

std::shared_ptr<arrow::Table> Tracks() {
    // 10 rows: id unique, genre with "N/A" twice and one null, popularity
    // 1..9 plus 100 (an outlier), duration, release date, explicit.
    arrow::StringBuilder id, genre, date;
    arrow::Int64Builder pop;
    arrow::DoubleBuilder dur;
    arrow::BooleanBuilder expl;
    const char* genres[] = {"pop", "pop", "rap", "N/A", "pop", "rock", "N/A", "rap", "pop", nullptr};
    const int64_t pops[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 100};
    for (int i = 0; i < 10; ++i) {
        (void)id.Append("t" + std::to_string(i));
        if (genres[i]) (void)genre.Append(genres[i]);
        else (void)genre.AppendNull();
        (void)pop.Append(pops[i]);
        (void)dur.Append(2.0 + i * 0.5);
        (void)date.Append("2024-0" + std::to_string(1 + i % 9) + "-15");
        (void)expl.Append(i % 3 == 0);
    }
    std::shared_ptr<arrow::Array> a, b, c, d, e, f;
    (void)id.Finish(&a);
    (void)genre.Finish(&b);
    (void)pop.Finish(&c);
    (void)dur.Finish(&d);
    (void)date.Finish(&e);
    (void)expl.Finish(&f);
    auto schema = arrow::schema({arrow::field("track_id", arrow::utf8()), arrow::field("genre", arrow::utf8()),
                                 arrow::field("popularity", arrow::int64()), arrow::field("duration", arrow::float64()),
                                 arrow::field("release_date", arrow::utf8()), arrow::field("explicit", arrow::boolean())});
    // Two identical rows make one duplicate.
    auto t = arrow::Table::Make(schema, {a, b, c, d, e, f});
    auto extra = t->Slice(0, 1);
    return *arrow::ConcatenateTables({t, extra});
}

// 12 rows of measurements with holes (1-based rows below):
//   reading: 1..10, NaN at 11, NULL at 12
//   weight:  a 32-bit float, 2 x row, NaN at 3
//   row:     1..12
//   gone:    NaN everywhere
std::shared_ptr<arrow::Table> Readings() {
    arrow::DoubleBuilder reading, gone;
    arrow::FloatBuilder weight;
    arrow::Int64Builder row;
    for (int i = 1; i <= 12; ++i) {
        if (i == 12) (void)reading.AppendNull();
        else (void)reading.Append(i == 11 ? NAN : static_cast<double>(i));
        (void)weight.Append(i == 3 ? NAN : 2.0f * static_cast<float>(i));
        (void)row.Append(i);
        (void)gone.Append(NAN);
    }
    std::shared_ptr<arrow::Array> a, b, c, d;
    (void)reading.Finish(&a);
    (void)weight.Finish(&b);
    (void)row.Finish(&c);
    (void)gone.Finish(&d);
    return arrow::Table::Make(arrow::schema({arrow::field("reading", arrow::float64()), arrow::field("weight", arrow::float32()),
                                             arrow::field("row", arrow::int64()), arrow::field("gone", arrow::float64())}),
                              {a, b, c, d});
}

// NaN is a missing value: it is counted as one, stays out of every figure, and
// does not fail the profile (DuckDB refuses a standard deviation over it).
void CheckNanIsMissing(bool exact) {
    const std::string how = exact ? "exact" : "approximate";
    if (!exact) SetDataBudgetBytes(1);
    const DatasetProfile p = ProfileArrow(Readings());
    SetDataBudgetBytes(0);
    Check(p.ok() && p.rows == 12 && p.exact == exact, how + ": a table with NaN is profiled: " + p.error);
    const ProfiledColumn* reading = p.Find("reading");
    Check(reading->missing == 2 && reading->missing_nan == 1 && reading->facts.non_null == 10 && reading->facts.distinct <= 10,
          how + ": one NULL and one NaN are missing, 10 values left");
    Check(reading->min == 1 && reading->max == 10 && std::fabs(reading->mean - 5.5) < 1e-9 &&
              std::fabs(reading->std - std::sqrt(82.5 / 9)) < 1e-9 && reading->outliers == 0,
          how + ": range, mean, std and outliers of 1..10");
    size_t hist = 0;
    for (size_t n : reading->hist_counts) hist += n;
    Check(hist == 10, how + ": the histogram holds the 10 values");
    Check(!reading->top.empty() && std::none_of(reading->top.begin(), reading->top.end(),
                                                [](const auto& v) { return v.first.find("nan") != std::string::npos; }),
          how + ": NaN is not one of the top values");
    const ProfiledColumn* weight = p.Find("weight");
    Check(weight->missing == 1 && weight->missing_nan == 1 && weight->max == 24, how + ": a 32-bit float column too");
    Check(p.Find("row")->missing == 0 && p.Find("row")->missing_nan == 0, how + ": whole numbers have no NaN");
    const ProfiledColumn* gone = p.Find("gone");
    Check(gone->missing == 12 && gone->missing_nan == 12 && gone->facts.non_null == 0 && gone->facts.distinct == 0 && gone->top.empty(),
          how + ": a column of NaN alone is all missing");
    Check(p.MissingCells() == 15, how + ": missing cells");
    // Correlations use the rows where both values are present.
    const auto& m = p.correlation;
    Check(m.ok() && m.columns == std::vector<std::string>({"reading", "weight", "row"}), how + ": correlations: " + m.error);
    Check(m.PairRows(0, 1) == 9 && m.PairRows(0, 2) == 10 && m.PairRows(1, 2) == 11 && std::fabs(m.At(0, 1) - 1.0) < 1e-9 &&
              std::fabs(m.At(1, 2) - 1.0) < 1e-9,
          how + ": pairs without NaN move together");
}

void CheckProfileSelection() {
    auto& registry = DataRegistry::Instance();
    Check(registry.RegisterArrowTable(Tracks(), "profile_tracks") != nullptr, "register profile selection fixture");
    auto& tasks = AsyncTaskManager::Instance();
    tasks.Initialize(1);
    // On one worker, this lower-priority task runs only after the normal
    // profile job has enqueued its delivery. Keep UI callbacks pending.
    const auto wait_for_profile = [&] {
        auto signal = std::make_shared<std::promise<void>>();
        auto ready = signal->get_future();
        tasks.Submit(std::make_shared<LambdaTask>("Profile delivery barrier",
            [signal](LambdaTask& task) {
                task.MarkCompleted();
                signal->set_value();
            }), TaskPriority::Low);
        Check(ready.wait_for(std::chrono::seconds(30)) == std::future_status::ready, "profile worker did not finish");
    };
    {
        ProfileView view;
        view.SetActiveDataset("profile_tracks");
        Check(view.IsRunning(), "valid table starts a profile");
        wait_for_profile();
        bool checked_between_deliveries = false;
        tasks.PostToMainThread([&] {
            Check(view.IsRunning() && !view.Current() && view.Error().empty(),
                  "an older completion must leave the newer request pending");
            checked_between_deliveries = true;
        });
        view.Reprofile();
        wait_for_profile();
        tasks.ProcessCompletedCallbacks();
        Check(checked_between_deliveries && !view.IsRunning() && view.Current() && view.Current()->rows == 11,
              "latest request publishes its profile: " + view.Error());

        view.Reprofile();
        wait_for_profile();
        view.SetActiveDataset("");
        tasks.ProcessCompletedCallbacks();
        Check(!view.IsRunning() && !view.Current() && view.Shown().empty() && view.Error().empty(),
              "clearing the selection retires an already queued profile");
    }
    tasks.Shutdown();
    registry.UnregisterTabularDataset("profile_tracks");
}
}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / "cyxwiz_test_profiler";
    std::error_code ec;
    fs::remove_all(root, ec);
    {
        SessionQueryEngine engine((root / "attach").string());
        std::string error;
        Check(engine.AttachArrow("Spotify", 1, Tracks(), &error), "attach: " + error);
        const QueryRunner run = [&](const QueryRequest& r) { return engine.Run(r); };
        ProfileOptions options;
        options.missing_text["genre"] = {"N/A"};
        int progress_calls = 0;
        options.progress = [&](float, const std::string&) { ++progress_calls; };
        DatasetProfile p = ProfileTable("Spotify", run, options);
        Check(p.ok(), "profiled: " + p.error);
        Check(p.rows == 11 && p.columns.size() == 6 && p.exact, "11 rows, 6 columns, exact");
        Check(progress_calls > 3, "progress reported");

        const ProfiledColumn* id = p.Find("track_id");
        Check(id->facts.type == ColumnFacts::Type::Text && id->facts.distinct == 10 && id->missing == 0, "id: 10 distinct of 11 (one duplicate row)");
        const ProfiledColumn* genre = p.Find("genre");
        Check(genre->missing_text == 2 && genre->missing == 3 && genre->facts.non_null == 8, "genre: one null and two N/A are missing");
        Check(genre->facts.distinct == 3, "genre: pop, rap, rock (N/A not a value)");
        Check(!genre->top.empty() && genre->top[0].first == "pop" && genre->top[0].second == 5, "top value pop x5 (the duplicate row adds one)");
        const ProfiledColumn* pop = p.Find("popularity");
        Check(pop->numeric && pop->min == 1 && pop->max == 100 && std::fabs(pop->median - 5.0) < 1e-9, "popularity range and median");
        Check(pop->outliers == 1, "100 is the one outlier");
        size_t hist = 0;
        for (size_t n : pop->hist_counts) hist += n;
        Check(pop->hist_counts.size() == 20 && pop->hist_edges.size() == 21 && hist == 11 && pop->hist_counts.back() == 1, "histogram holds every row");
        const ProfiledColumn* date = p.Find("release_date");
        Check(date->facts.date_share == 1.0 && date->min_text == "2024-01-15" && date->max_text == "2024-09-15", "dates read as dates");
        Check(InferRole(date->facts) == ColumnRole::DateTime, "and infer as a date");
        const ProfiledColumn* expl = p.Find("explicit");
        Check(expl->facts.type == ColumnFacts::Type::Boolean && expl->facts.distinct == 2 && expl->top.size() == 2, "explicit: two values");
        Check(p.duplicates_known && p.duplicate_rows == 1, "one duplicate row");
        Check(!p.correlations.empty() && std::get<2>(p.correlations.front()) > 0.5, "popularity and duration move together");
        Check(p.MissingCells() == 3, "missing cells");
        Check(p.Facts().size() == 6, "facts for roles");

        // The profile feeds the contract.
        DatasetContract contract = BuildContract("k", p.Facts(), {{"popularity", ColumnRole::Target}}, {});
        Check(contract.Find("track_id")->role == ColumnRole::Id && contract.Find("genre")->role == ColumnRole::Category &&
                  contract.Find("popularity")->role == ColumnRole::Target, "contract from the profile");

        // Cancelled before it starts counting.
        ProfileOptions stopped;
        stopped.should_stop = [] { return true; };
        int calls = 0;
        Check(ProfileTable("Spotify", [&](const QueryRequest& r) { ++calls; return run(r); }, stopped).error ==
                  "Cancelled." && calls == 0, "pre-cancel skips even the schema query");
        Check(ProfileArrow(nullptr, stopped).error == "Cancelled.", "pre-cancel skips Arrow attachment");

        std::stop_source stop;
        ProfileOptions late;
        late.stop = stop.get_token();
        bool finished = false;
        late.progress = [&](float f, const std::string&) {
            if (f == 1.0f) finished = true;
            if (f > 0.9f) stop.request_stop();
        };
        int after_stop = 0;
        auto partial = ProfileTable("Spotify", [&](const QueryRequest& r) {
            if (late.stop.stop_requested()) ++after_stop;
            return run(r);
        }, late);
        Check(stop.stop_requested() && partial.error == "Cancelled." && !finished && !after_stop,
              "late stop cannot start another query or publish a completed profile");
        Check(ProfileArrow(Tracks(), late).error == "Cancelled.", "a stopped Workbench token skips profile setup");
        Check(!ProfileTable("Nope", run).ok(), "an unknown table is an error");

        // Exact counts hold every value (DuckDB cannot spill them all): over a
        // quarter of the data budget the profile is approximate (TOFIX154; a
        // 5 M-row table on disk ran out of memory): top values from
        // approx_top_k counted exactly, duplicate rows not counted.
        SetDataBudgetBytes(1);
        DatasetProfile approximate = ProfileTable("Spotify", run, options);
        SetDataBudgetBytes(0);
        Check(approximate.ok() && !approximate.exact && approximate.rows == 11,
              "over the budget: approximate, 11 rows (" + approximate.error + ")");
        Check(approximate.Find("genre")->facts.distinct == 3 && approximate.Find("popularity")->max == 100,
              "approximate counts of a small table are still right");
        const auto& top = approximate.Find("genre")->top;
        Check(!top.empty() && top[0].first == "pop" && top[0].second == 5, "approximate top values are counted exactly");
        Check(!approximate.duplicates_known, "an approximate profile does not count duplicate rows");

        // An approximate distinct count can come out above the values it
        // counted: here the engine answers 15 for the 11 values of track_id
        // (the first column) and for the 8 of genre that are not missing.
        const QueryRunner above = [&](const QueryRequest& r) {
            QueryResult res = engine.Run(r);
            for (const char* name : {"c0_d", "c1_d"}) {
                const int at = res.table ? res.table->schema()->GetFieldIndex(name) : -1;
                if (at < 0) continue;
                arrow::Int64Builder count;
                (void)count.Append(15);
                std::shared_ptr<arrow::Array> a;
                (void)count.Finish(&a);
                res.table = *res.table->SetColumn(at, arrow::field(name, arrow::int64()), std::make_shared<arrow::ChunkedArray>(a));
            }
            return res;
        };
        SetDataBudgetBytes(1);
        const DatasetProfile counted = ProfileTable("Spotify", above, options);
        SetDataBudgetBytes(0);
        Check(counted.ok() && counted.Find("track_id")->facts.distinct == 11 && counted.Find("genre")->facts.distinct == 8,
              "never more distinct values than values: " + counted.error);
        // An estimate limited to the values counted does not make a column an
        // ID; an exact count of as many does (genre's name says nothing).
        std::string why;
        Check(!counted.Find("genre")->facts.distinct_exact && InferRole(counted.Find("genre")->facts, &why) == ColumnRole::Text,
              "an estimated count is not unique per row: " + why);
        const DatasetProfile exact = ProfileTable("Spotify", above, options);
        Check(exact.ok() && exact.exact && exact.Find("genre")->facts.distinct_exact &&
                  InferRole(exact.Find("genre")->facts, &why) == ColumnRole::Id && why == "unique per row",
              "an exact count of a value per row is: " + exact.error + why);
    }
    CheckNanIsMissing(true);
    CheckNanIsMissing(false);
    {
        // A table in memory (a query's result) is profiled the same way, on a
        // private engine; "" texts are counted apart from missing values.
        DatasetProfile p = ProfileArrow(Tracks());
        Check(p.ok() && p.rows == 11 && p.columns.size() == 6, "in memory: 11 rows, 6 columns: " + p.error);
        Check(p.Find("popularity")->outliers == 1 && p.Find("track_id")->facts.distinct == 10, "in memory: same numbers");
        arrow::StringBuilder notes;
        for (const char* v : {"a", "", "", "b"}) (void)notes.Append(v);
        (void)notes.AppendNull();
        std::shared_ptr<arrow::Array> n;
        (void)notes.Finish(&n);
        const auto t = arrow::Table::Make(arrow::schema({arrow::field("note", arrow::utf8())}), {n});
        const auto notes_profile = ProfileArrow(t);
        const ProfiledColumn* note = notes_profile.Find("note");
        Check(note && note->empty_text == 2 && note->missing == 1 && note->facts.distinct == 3, "two empty texts, one null");
    }
    {
        // A profile of a loaded table hands its numbers to the Normalize
        // column check while that table is still the one loaded; one with
        // texts marked missing leaves that column to the rows.
        const auto tracks = Tracks();
        auto loaded = std::make_shared<std::shared_ptr<ArrowDataset>>(std::make_shared<ArrowDataset>(tracks, "tracks"));
        const auto catalog = GetGraphDatasetCatalog();
        auto installed = catalog;
        installed.arrow_dataset = [loaded](const std::string& name) {
            return name == "tracks" ? *loaded : std::shared_ptr<ArrowDataset>();
        };
        SetGraphDatasetCatalog(installed);
        const std::vector<std::string> features = {"popularity"};
        const std::weak_ptr<const void> profiled = GraphTableIdentity("tracks");
        const DatasetProfile p = ProfileArrow(tracks);
        KeepProfileForColumnCheck("tracks", profiled, p);
        const auto sample = SampleTableColumns("tracks", tracks, features);
        const ProfiledColumn* pop = p.Find("popularity");
        // The profile's std is the sample std (n - 1); a read of the rows
        // gives the population std (n): which one came back tells them apart.
        Check(sample && sample->of == 11 && pop && sample->columns[0].high == pop->max &&
                  sample->columns[0].std == pop->std && sample->columns[0].whole,
              "the column check reads the profile of the loaded table: its range, std, and whole numbers by type");

        ProfileOptions marked;
        marked.missing_text["popularity"] = {"100"};
        KeepProfileForColumnCheck("tracks", profiled, ProfileArrow(tracks, marked));
        const auto left = SampleTableColumns("tracks", tracks, features);
        Check(left && pop && left->columns[0].std != pop->std,
              "a column with texts marked missing is left to the rows");

        // Reloaded while it was profiled: another table holds the rows now.
        const std::weak_ptr<const void> before = GraphTableIdentity("tracks");
        const auto again = Tracks();
        *loaded = std::make_shared<ArrowDataset>(again, "tracks");
        KeepProfileForColumnCheck("tracks", before, p);
        const auto reread = SampleTableColumns("tracks", again, features);
        Check(reread && pop && reread->columns[0].std != pop->std,
              "a profile of a table replaced while it ran is not kept");
        SetGraphDatasetCatalog(catalog);
    }
    CheckProfileSelection();
    fs::remove_all(root, ec);
    std::cout << "dataset profiler: counts, missing texts, NaN, distinct, quartiles, outliers, histogram, top values, dates, booleans, "
                 "duplicates, correlations, contract from the profile, cancellation, tables in memory, empty texts. OK\n";
    return 0;
}
