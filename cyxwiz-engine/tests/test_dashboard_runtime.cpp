// Dashboard runtime (TOFIX134 P3.7): binding checks with rename candidates,
// widget / KPI / summary SQL run through the real engine, the automatic layout;
// a Samples widget's pages and the layout of rows that are files (TOFIX222).

#include "../src/core/dashboard/dashboard_runtime.h"
#include "../src/core/dashboard/text_words.h"

#include <arrow/api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace cyxwiz;
using namespace cyxwiz::dashboard;
namespace fs = std::filesystem;

namespace {
void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

std::shared_ptr<arrow::Table> Tracks() {
    arrow::StringBuilder id, type;
    arrow::Int64Builder pop, artist_pop;
    arrow::DoubleBuilder dur;
    for (int i = 0; i < 30; ++i) {
        (void)id.Append("t" + std::to_string(i));
        (void)type.Append(i % 3 == 0 ? "single" : i % 3 == 1 ? "album" : "compilation");
        (void)pop.Append(20 + i * 2);
        (void)artist_pop.Append(30 + i * 2 + (i % 4));
        if (i == 5) (void)dur.AppendNull();
        else (void)dur.Append(2.0 + (i % 7) * 0.4);
    }
    std::shared_ptr<arrow::Array> a, b, c, d, e;
    (void)id.Finish(&a);
    (void)type.Finish(&b);
    (void)pop.Finish(&c);
    (void)artist_pop.Finish(&d);
    (void)dur.Finish(&e);
    return arrow::Table::Make(arrow::schema({arrow::field("track_id", arrow::utf8()), arrow::field("album_type", arrow::utf8()),
                                             arrow::field("track_popularity", arrow::int64()), arrow::field("artist_popularity", arrow::int64()),
                                             arrow::field("duration", arrow::float64())}),
                              {a, b, c, d, e});
}

double D(const QueryResult& r, const std::string& col) {
    auto s = r.table->GetColumnByName(col)->GetScalar(0);
    auto x = (*s)->CastTo(arrow::float64());
    return std::static_pointer_cast<arrow::DoubleScalar>(*x)->value;
}

std::string Cell(const QueryResult& r, const std::string& col, int64_t row) {
    auto s = r.table->GetColumnByName(col)->GetScalar(row);
    return s.ok() && (*s)->is_valid ? (*s)->ToString() : "(null)";
}

const char* const kSize = "Gr\xC3\xB6\xC3\x9F" "e";  // a column with an umlaut
const char* const kSaid = "he said \"it's\"";        // one with both quotes

// 23 recordings: a class, a speaker (one with quotes), a size with ties and an empty cell.
std::shared_ptr<arrow::Table> Files() {
    arrow::StringBuilder path, cls, who;
    arrow::DoubleBuilder size;
    for (int i = 0; i < 23; ++i) {
        (void)path.Append("wavs/T\xC3\xB6ne " + std::to_string(i) + ".wav");
        (void)cls.Append(i % 2 ? "one" : "two");
        (void)who.Append(i % 3 == 0 ? "O'Neil \"Bob\"" : "J\xC3\xBCrgen");
        if (i == 7) (void)size.AppendNull();
        else (void)size.Append(i / 4);
    }
    std::shared_ptr<arrow::Array> a, b, c, d;
    (void)path.Finish(&a);
    (void)cls.Finish(&b);
    (void)who.Finish(&c);
    (void)size.Finish(&d);
    return arrow::Table::Make(arrow::schema({arrow::field("path", arrow::utf8()), arrow::field("class", arrow::utf8()),
                                             arrow::field(kSaid, arrow::utf8()), arrow::field(kSize, arrow::float64())}),
                              {a, b, c, d});
}

// The Samples widget's query: a page of rows under the filters, in an order
// that no page repeats, whatever the columns are called.
void TestSamplesQuery(const fs::path& root) {
    SessionQueryEngine engine((root / "attach").string());
    std::string error;
    Check(engine.AttachArrow("Aufnahmen \"neu\"", 1, Files(), &error), "attach: " + error);
    const std::string table = "Aufnahmen \"neu\"";
    WidgetSpec w;
    w.id = "s";
    w.type = WidgetType::Samples;
    w.samples.show = "path";
    w.samples.titles = {"class", kSaid};
    QueryRequest q = WidgetQuery(w, table, {});
    QueryResult r = engine.Run(q);
    Check(r.ok && r.table->num_rows() == 5 && D(r, kSamplesMatching) == 23, "the first page of 23: " + r.error);
    Check(r.table->num_columns() == 4 && Cell(r, "path", 0) == "wavs/T\xC3\xB6ne 0.wav" && Cell(r, kSaid, 0) == "O'Neil \"Bob\"",
          "the shown column and the titles, in the order of the data");
    Check(q.cache, "the first page is kept with the project");

    // Sorted by a column with ties and an empty cell: every row once.
    w.samples.sort = kSize;
    for (const bool descending : {false, true}) {
        w.samples.descending = descending;
        std::vector<std::string> seen;
        double before = descending ? 1e9 : -1e9;
        for (w.samples.page = 0; w.samples.page < 5; ++w.samples.page) {
            WidgetSpec with_size = w;
            with_size.samples.titles.push_back(kSize);
            q = WidgetQuery(with_size, table, {});
            r = engine.Run(q);
            Check(r.ok && r.table->num_rows() == (w.samples.page < 4 ? 5 : 3) && D(r, kSamplesMatching) == 23,
                  "page " + std::to_string(w.samples.page) + ": " + r.error);
            for (int64_t i = 0; i < r.table->num_rows(); ++i) {
                const std::string file = Cell(r, "path", i), size = Cell(r, kSize, i);
                Check(std::find(seen.begin(), seen.end(), file) == seen.end(), file + " is on one page only");
                seen.push_back(file);
                Check(size != "(null)" || seen.size() == 23, "the empty cell comes last either way");
                if (size == "(null)") continue;
                Check(descending ? std::stod(size) <= before : std::stod(size) >= before, "sorted: " + size);
                before = std::stod(size);
            }
        }
        Check(!q.cache, "pages looked through are not");
    }
    // As a number, not as its text ("10" before "9"), though the title of that name is text.
    w.samples.page = 0;
    w.samples.descending = true;
    r = engine.Run(WidgetQuery(w, table, {}));
    Check(r.ok && Cell(r, "path", 0) == "wavs/T\xC3\xB6ne 20.wav", "rows with one value keep the order of the data: " + Cell(r, "path", 0));

    // Another widget's filter: a value with quotes; its own does not filter it.
    FilterState filters;
    FilterPredicate who;
    who.field = kSaid;
    who.values = {"O'Neil \"Bob\""};
    who.source_widget = "bars";
    filters.Set(who);
    FilterPredicate own;
    own.field = "class";
    own.values = {"one"};
    own.source_widget = "s";
    filters.Set(own);
    q = WidgetQuery(w, table, filters);
    r = engine.Run(q);
    Check(r.ok && D(r, kSamplesMatching) == 8 && r.table->num_rows() == 5, "8 of the one with quotes: " + r.error);
    // View SQL: the same query with the values written in runs by itself.
    r = engine.Run({InlineParams(q.sql, q.params), {}, {table}});
    Check(r.ok && D(r, kSamplesMatching) == 8, "the SQL shown runs as it is: " + r.error);
    // Under both, seen from elsewhere.
    WidgetSpec other = w;
    other.id = "elsewhere";
    r = engine.Run(WidgetQuery(other, table, filters));
    Check(r.ok && D(r, kSamplesMatching) == 4, "both filters: " + r.error);
    // Nothing matches: no rows, no error.
    who.values = {"nobody"};
    filters.Set(who);
    r = engine.Run(WidgetQuery(w, table, filters));
    Check(r.ok && r.table->num_rows() == 0, "an empty page: " + r.error);

    // No shown column: each row's own columns, the titles and the total once.
    w.samples.show.clear();
    w.samples.titles = {"class"};
    for (const std::string& sort : {std::string(), std::string(kSize)}) {
        w.samples.sort = sort;
        r = engine.Run(WidgetQuery(w, table, {}));
        Check(r.ok && r.table->num_columns() == 5 && r.table->GetColumnByName(kSize) && !r.table->GetColumnByName("cyxwiz_row"),
              "values" + (sort.empty() ? std::string() : " sorted") + ": " + r.error);
    }
    // No titles either.
    w.samples.titles.clear();
    for (const std::string& sort : {std::string(), std::string(kSize)}) {
        w.samples.sort = sort;
        r = engine.Run(WidgetQuery(w, table, {}));
        Check(r.ok && r.table->num_columns() == 5, "every column: " + r.error);
    }
}

// What a widget's result depends on: each setting that changes its query.
void TestWidgetKey() {
    WidgetSpec w;
    w.type = WidgetType::Samples;
    w.samples = {"path", {"a", "b"}, "size"};
    const std::string key = WidgetKey(w);
    const auto differs = [&](const std::string& what, const auto& change) {
        WidgetSpec changed = w;
        change(changed);
        Check(WidgetKey(changed) != key, what + " asks again");
    };
    differs("the shown column", [](WidgetSpec& x) { x.samples.show = "text"; });
    differs("one title less", [](WidgetSpec& x) { x.samples.titles.pop_back(); });
    differs("the order", [](WidgetSpec& x) { x.samples.descending = true; });
    differs("the page", [](WidgetSpec& x) { x.samples.page = 1; });
    differs("the page's size", [](WidgetSpec& x) { x.samples.per_page = 6; });
    WidgetSpec moved = w;
    moved.at.x = 3;
    moved.title = "Hear them";
    moved.samples.folder = "elsewhere";  // where the files are is no part of the query
    Check(WidgetKey(moved) == key, "its place and its title do not");
    // A text widget: these three changed nothing until the filters did.
    WidgetSpec text;
    text.type = WidgetType::Plot;
    text.text_view = TextView::Words;
    text.text_field = "statement";
    WidgetSpec common = text, by = text, field = text;
    common.keep_stop_words = true;
    by.label_field = "class";
    field.text_field = "answer";
    Check(WidgetKey(common) != WidgetKey(text) && WidgetKey(by) != WidgetKey(text) && WidgetKey(field) != WidgetKey(text),
          "common words, the class column and the text column ask again");
}

const WidgetSpec* OfType(const std::vector<WidgetSpec>& widgets, WidgetType type) {
    for (const auto& w : widgets)
        if (w.type == type) return &w;
    return nullptr;
}

// No two cards of the 12 columns share a place, and none hangs over the edge.
bool Fits(const std::vector<WidgetSpec>& widgets) {
    std::map<std::pair<int, int>, int> taken;
    for (const auto& w : widgets)
        for (int x = w.at.x; x < w.at.x + w.at.w; ++x)
            for (int y = w.at.y; y < w.at.y + w.at.h; ++y)
                if (x >= DashboardSpec::kColumns || ++taken[{x, y}] > 1) return false;
    return true;
}

// The automatic layout of rows that are files: by the columns' types and
// roles, whatever they are called.
void TestFileLayouts(const fs::path& root) {
    arrow::StringBuilder where, word, who, copy;
    arrow::DoubleBuilder length, level, flat;
    arrow::BooleanBuilder usable;
    for (int i = 0; i < 60; ++i) {
        (void)where.Append("clips/" + std::to_string(i) + ".wav");
        (void)word.Append(i % 3 == 0 ? "yes" : i % 3 == 1 ? "no" : "stop");
        (void)who.Append(i % 4 < 2 ? "ann" : "ben");
        if (i == 9) (void)copy.Append("clips/8.wav");
        else (void)copy.AppendNull();
        (void)length.Append(0.3 + 0.013 * i);
        (void)level.Append(-30.0 + (i * 7) % 20 + 0.01 * i);
        (void)flat.Append(8000);
        (void)usable.Append(i != 20);
    }
    std::vector<std::shared_ptr<arrow::Array>> arrays(8);
    (void)where.Finish(&arrays[0]);
    (void)word.Finish(&arrays[1]);
    (void)who.Finish(&arrays[2]);
    (void)copy.Finish(&arrays[3]);
    (void)length.Finish(&arrays[4]);
    (void)level.Finish(&arrays[5]);
    (void)flat.Finish(&arrays[6]);
    (void)usable.Finish(&arrays[7]);
    std::rotate(arrays.begin(), arrays.end() - 1, arrays.end());  // yes or no comes first, and is no title
    const auto table = arrow::Table::Make(
        arrow::schema({arrow::field("ok", arrow::boolean()), arrow::field("c0", arrow::utf8()), arrow::field("c1", arrow::utf8()), arrow::field("c2", arrow::utf8()),
                       arrow::field("c3", arrow::utf8()), arrow::field("c4", arrow::float64()), arrow::field("c5", arrow::float64()),
                       arrow::field("c6", arrow::float64())}),
        arrays);
    SessionQueryEngine engine((root / "attach").string());
    std::string error;
    Check(engine.AttachArrow("clips", 1, table, &error), "attach: " + error);
    const QueryRunner run = [&](const QueryRequest& r) { return engine.Run(r); };
    const DatasetProfile profile = ProfileTable("clips", run);
    Check(profile.ok(), "profile: " + profile.error);
    const DatasetContract contract =
        BuildContract("k", profile.Facts(), {{"c1", ColumnRole::Target}}, {{"c0", ColumnRole::FilePath}, {"c3", ColumnRole::Ignore}, {"c2", ColumnRole::Category},
                                                                          {"c4", ColumnRole::Numeric}, {"c5", ColumnRole::Numeric}, {"c6", ColumnRole::Numeric}});

    DashboardSpec spec;
    const auto sounds = AutomaticWidgets(profile, contract, {{"c0", TypeOfData::Preview::Sound, ""}}, spec);
    const WidgetSpec* samples = OfType(sounds, WidgetType::Samples);
    Check(samples && samples->automatic && samples->samples.show == "c0" && samples->samples.titles == std::vector<std::string>({"c1", "c2"}) &&
              samples->samples.per_page == 5,
          "recordings: the files, titled by the class and the speaker");
    int means = 0;
    bool by_speaker = false, by_class = false, classes = false;
    std::vector<std::string> histograms;
    for (const auto& w : sounds) {
        if (w.type == WidgetType::Kpi && w.measure == Measure::Mean) ++means;
        if (w.type != WidgetType::Plot) continue;
        if (w.plot.kind == plot::Kind::Histogram) histograms.push_back(w.plot.x_column);
        const bool of_level = w.plot.kind == plot::Kind::Bar && w.plot.y_columns == std::vector<std::string>({"c5"});
        const bool of_length = w.plot.kind == plot::Kind::Bar && w.plot.y_columns == std::vector<std::string>({"c4"});
        by_speaker = by_speaker || (of_level && w.plot.x_column == "c2");
        by_class = by_class || (of_length && w.plot.x_column == "c1");
        classes = classes || (w.plot.kind == plot::Kind::Bar && w.plot.x_column == "c1" && w.plot.y_columns.empty());
    }
    Check(means == 2, "the mean of the two numbers that differ, none of the one that does not");
    Check(histograms == std::vector<std::string>({"c4", "c5"}), "each number's histogram once");
    Check(by_speaker && by_class && classes, "the level by speaker, the length by class, the classes");
    Check(!OfType(sounds, WidgetType::Missing), "an ignored column's empty cells are no missing values");
    Check(Fits(sounds), "no card covers another");
    for (const auto& w : sounds) {
        const QueryRequest q = w.type == WidgetType::Kpi ? KpiQuery(w, "clips", {}) : WidgetQuery(w, "clips", {});
        const QueryResult r = engine.Run(q);
        Check(r.ok, "every card's query runs: " + r.error + " " + q.sql);
    }

    DashboardSpec pictures_spec;
    const auto pictures = AutomaticWidgets(profile, contract, {{"c0", TypeOfData::Preview::Picture, ""}}, pictures_spec);
    samples = OfType(pictures, WidgetType::Samples);
    Check(samples && samples->samples.show == "c0" && samples->samples.per_page == 10 && Fits(pictures), "pictures: ten a page");

    // Two columns of files: the one whose files are there.
    DashboardSpec two;
    const auto there = AutomaticWidgets(profile, contract, {{"c3", TypeOfData::Preview::Sound, "none is there"}, {"c0", TypeOfData::Preview::Sound, ""}}, two);
    Check(OfType(there, WidgetType::Samples)->samples.show == "c0", "the column whose files are there");

    // Numbers and texts: the layout there was before.
    DashboardSpec plain, values;
    const auto numbers = AutomaticWidgets(profile, contract, {}, plain);
    Check(!OfType(numbers, WidgetType::Samples) && !OfType(numbers, WidgetType::Kpi) && OfType(numbers, WidgetType::Missing) && numbers.front().at.y == 0 &&
              numbers.front().at.w == 4,
          "a table without files: charts three across, no samples");
    const auto written = AutomaticWidgets(profile, contract, {{"c0", TypeOfData::Preview::Text, ""}, {"c1", TypeOfData::Preview::Value, ""}}, values);
    Check(DashboardToJson({{}, written}) == DashboardToJson({{}, numbers}), "a text column brings no samples either");
    // Added by hand they show the text, or the values.
    const SamplesSpec text = FirstSamples(profile, contract, {{"c1", TypeOfData::Preview::Value, ""}, {"c0", TypeOfData::Preview::Text, ""}});
    Check(text.show == "c0" && text.titles == std::vector<std::string>({"c1", "c2"}), "a text, titled");
    Check(FirstSamples(profile, contract, {}).show.empty() && !FirstSamples(profile, contract, {}).titles.empty(), "values, titled");
}

// A page of a large table: the time does not grow with the page's number.
void TestManyRows(const fs::path& root) {
    arrow::StringBuilder path, who;
    arrow::DoubleBuilder level;
    constexpr int kRows = 100000;
    for (int i = 0; i < kRows; ++i) {
        (void)path.Append("clips/" + std::to_string(i) + ".wav");
        (void)who.Append("speaker " + std::to_string(i % 40));
        (void)level.Append(static_cast<double>((i * 7919LL) % kRows));
    }
    std::shared_ptr<arrow::Array> a, b, c;
    (void)path.Finish(&a);
    (void)who.Finish(&b);
    (void)level.Finish(&c);
    SessionQueryEngine engine((root / "attach").string());
    std::string error;
    Check(engine.AttachArrow("many", 1,
                             arrow::Table::Make(arrow::schema({arrow::field("path", arrow::utf8()), arrow::field("who", arrow::utf8()),
                                                               arrow::field("level", arrow::float64())}),
                                                {a, b, c}),
                             &error),
          "attach: " + error);
    WidgetSpec w;
    w.id = "s";
    w.type = WidgetType::Samples;
    w.samples = {"path", {"who"}};
    FilterState filters;
    FilterPredicate one;
    one.field = "who";
    one.values = {"speaker 3"};
    one.source_widget = "bars";
    filters.Set(one);
    const auto timed = [&](const std::string& what, int page, const std::string& sort, const FilterState& under, double matching) {
        w.samples.page = page;
        w.samples.sort = sort;
        QueryRequest q = WidgetQuery(w, "many", under);
        q.cache = false;
        const auto start = std::chrono::steady_clock::now();
        const QueryResult r = engine.Run(q);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        Check(r.ok && r.table->num_rows() == 5 && D(r, kSamplesMatching) == matching, what + ": " + r.error);
        std::cout << "  " << what << ": " << ms << " ms\n";
        Check(ms < 2000, what + " is quick");
    };
    timed("the first page of 100,000 rows", 0, "", {}, kRows);
    timed("the last one", kRows / 5 - 1, "", {}, kRows);
    timed("the first one sorted", 0, "level", {}, kRows);
    timed("the last one sorted", kRows / 5 - 1, "level", {}, kRows);
    timed("one of a speaker, sorted", 3, "level", filters, kRows / 40);
}
}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / "cyxwiz_test_dashboard_runtime";
    std::error_code ec;
    fs::remove_all(root, ec);
    TestSamplesQuery(root / "samples");
    TestWidgetKey();
    TestFileLayouts(root / "files");
    TestManyRows(root / "many");
    {
        SessionQueryEngine engine((root / "attach").string());
        std::string error;
        Check(engine.AttachArrow("Spotify", 1, Tracks(), &error), "attach: " + error);
        const QueryRunner run = [&](const QueryRequest& r) { return engine.Run(r); };
        DatasetProfile profile = ProfileTable("Spotify", run);
        Check(profile.ok(), "profile: " + profile.error);
        DatasetContract contract = BuildContract("k", profile.Facts(), {{"track_popularity", ColumnRole::Target}}, {});

        // The automatic layout.
        DashboardSpec spec;
        auto autos = AutomaticWidgets(profile, contract, {}, spec);
        Check(!autos.empty() && autos[0].plot.kind == plot::Kind::Histogram && autos[0].plot.x_column == "track_popularity" &&
                  autos[0].automatic, "the target first (a number: histogram)");
        bool bar = false, matrix = false, scatter = false, id_card = false;
        for (const auto& w : autos) {
            bar = bar || (w.plot.kind == plot::Kind::Bar && w.plot.x_column == "album_type");
            matrix = matrix || w.plot.kind == plot::Kind::Matrix;
            scatter = scatter || (w.plot.kind == plot::Kind::Scatter && w.plot.y_columns == std::vector<std::string>({"track_popularity"}) &&
                                  w.plot.x_column == "artist_popularity");
            id_card = id_card || w.plot.x_column == "track_id";
        }
        Check(bar && matrix && scatter && !id_card, "category bar, correlation matrix, target by its strongest feature, no ID card");
        Check(autos[1].at.x == 4 && autos[3].at.y == 3, "three across");
        spec.widgets = autos;

        // Widget queries run through the engine, with another widget's filter.
        FilterPredicate single;
        single.field = "album_type";
        single.values = {"single"};
        single.source_widget = "bars";
        spec.filters.Set(single);
        WidgetSpec hist = autos[0];
        QueryRequest q = WidgetQuery(hist, "Spotify", spec.filters);
        Check(q.sql == "SELECT \"track_popularity\" FROM \"Spotify\" WHERE CAST(\"album_type\" AS VARCHAR) IN (?)" && q.params.size() == 1 &&
                  q.inputs == std::vector<std::string>({"Spotify"}), "histogram query: " + q.sql);
        QueryResult r = engine.Run(q);
        Check(r.ok && r.table->num_rows() == 10 && r.table->num_columns() == 1, "10 singles, only the column it needs: " + r.error);
        q = WidgetQuery(hist, "Spotify", spec.filters, 4);
        r = engine.Run(q);
        Check(r.ok && r.table->num_rows() == 4, "a reproducible sample of 4: " + r.error);
        WidgetSpec bars = autos[1];
        bars.id = "bars";
        r = engine.Run(WidgetQuery(bars, "Spotify", spec.filters));
        Check(r.ok && r.table->num_rows() == 30, "the bar chart is not filtered by its own selection");
        WidgetSpec table;
        table.id = "t";
        table.type = WidgetType::Table;
        table.columns = {"track_id"};
        table.rows = 5;
        r = engine.Run(WidgetQuery(table, "Spotify", spec.filters));
        Check(r.ok && r.table->num_rows() == 5, "table rows limited");

        // A KPI: filtered and all in one row.
        WidgetSpec kpi;
        kpi.id = "k";
        kpi.type = WidgetType::Kpi;
        kpi.measure = Measure::Mean;
        kpi.field = "track_popularity";
        r = engine.Run(KpiQuery(kpi, "Spotify", spec.filters));
        Check(r.ok && std::fabs(D(r, "value") - 47.0) < 1e-9 && std::fabs(D(r, "all_rows") - 49.0) < 1e-9, "KPI mean of singles 47, all 49: " + r.error);
        kpi.measure = Measure::MissingPct;
        kpi.field = "duration";
        r = engine.Run(KpiQuery(kpi, "Spotify", spec.filters));
        Check(r.ok && std::fabs(D(r, "all_rows") - 100.0 / 30) < 1e-9, "missing share");
        kpi.measure = Measure::Count;
        r = engine.Run(KpiQuery(kpi, "Spotify", spec.filters));
        Check(r.ok && D(r, "value") == 10 && D(r, "all_rows") == 30, "rows filtered and all");

        // Missing values per column (nulls and texts marked as missing), under the filters.
        WidgetSpec miss;
        miss.id = "m";
        miss.type = WidgetType::Missing;
        r = engine.Run(MissingQuery(miss, "Spotify", FilterState{}, {"duration", "album_type"}, {{"album_type", {"compilation"}}}));
        Check(r.ok && D(r, "rows") == 30 && D(r, "m0") == 1 && D(r, "m1") == 10, "missing: 1 null duration, 10 'compilation' as missing: " + r.error);
        r = engine.Run(MissingQuery(miss, "Spotify", spec.filters, {"duration"}, {}));
        Check(r.ok && D(r, "rows") == 10, "missing under the filters");
        // A filter that keeps no rows: the counts are NULL, read as NaN (the
        // window parsed their text with stod, which threw every frame; TOFIX157).
        {
            FilterState none;
            FilterPredicate p;
            p.field = "album_type";
            p.values = {"no such type"};
            none.Set(p);
            r = engine.Run(MissingQuery(miss, "Spotify", none, {"duration", "album_type"}, {}));
            Check(r.ok && Number(r.table, "rows") == 0 && std::isnan(Number(r.table, "m0")) && std::isnan(Number(r.table, "m1")),
                  "a filter keeping no rows: 0 rows, counts NaN (" + r.error + ")");
            Check(std::isnan(Number(r.table, "no_such_column")) && std::isnan(Number(nullptr, "rows")), "no column, no table: NaN");
        }

        // A date X counted per year, and its range filter on the year.
        {
            DatasetContract dated;
            dated.columns.push_back({"release", "date", ColumnRole::DateTime, RoleSource::Inferred, "dates", std::nullopt});
            WidgetSpec y2;
            y2.type = WidgetType::Plot;
            y2.plot.kind = plot::Kind::Histogram;
            y2.plot.x_column = "release";
            Check(CheckBinding(y2, dated, {}).state == Binding::State::RoleMismatch, "a histogram of a raw date needs numbers");
            y2.bucket = "year";
            Check(CheckBinding(y2, dated, {}).state == Binding::State::Ok, "a year-bucketed date is a number");
        }
        WidgetSpec years;
        years.id = "y";
        years.type = WidgetType::Plot;
        years.plot.kind = plot::Kind::Histogram;
        years.plot.x_column = "release";
        years.bucket = "year";
        QueryRequest yq = WidgetQuery(years, "T", FilterState{});
        Check(yq.sql == "SELECT CAST(year(TRY_CAST(\"release\" AS DATE)) AS DOUBLE) AS \"release\" FROM \"T\"", "year bucket: " + yq.sql);
        FilterState by_year;
        FilterPredicate yr;
        yr.field = "release";
        yr.op = FilterPredicate::Op::Range;
        yr.lo = 1990;
        yr.hi = 1991;
        yr.bucket = "year";
        yr.source_widget = "y";
        by_year.Set(yr);
        std::vector<QueryParam> yp;
        Check(by_year.WhereFor("other", yp) == "year(TRY_CAST(\"release\" AS DATE)) BETWEEN ? AND ?" && by_year.Text() == "release year 1990 to 1991",
              "year filter: " + by_year.Text());

        // SQL as text (View SQL, Open in Data Studio): values written in, and it runs.
        {
            std::vector<QueryParam> ps = {QueryParam::Of(std::string("it's")), QueryParam::Of(2.5), QueryParam::Of(int64_t(7))};
            Check(InlineParams("SELECT '?' AS \"a?\" WHERE x IN (?) AND y = ? AND z = ?", ps) ==
                      "SELECT '?' AS \"a?\" WHERE x IN ('it''s') AND y = 2.5 AND z = 7", "inline: quoted ? untouched, quotes doubled");
            const std::string rows_sql = FilteredRowsSql("Spotify", spec.filters);
            Check(rows_sql == "SELECT * FROM \"Spotify\" WHERE CAST(\"album_type\" AS VARCHAR) IN ('single')", "filtered rows: " + rows_sql);
            QueryRequest text;
            text.sql = rows_sql;
            r = engine.Run(text);
            Check(r.ok && r.table->num_rows() == 10, "the filtered rows SQL runs: " + r.error);
            QueryRequest kq = KpiQuery(kpi, "Spotify", spec.filters);
            text.sql = InlineParams(kq.sql, kq.params);
            r = engine.Run(text);
            Check(r.ok && D(r, "value") == 10, "a KPI's SQL as text runs the same: " + r.error);
        }

        // A query widget: its SQL reads the rows under the other widgets' filters.
        {
            WidgetSpec qw;
            qw.id = "q";
            qw.type = WidgetType::Plot;
            qw.plot.kind = plot::Kind::Bar;
            qw.plot.x_column = "album_type";
            qw.plot.y_columns = {"tracks"};
            qw.query = "SELECT album_type, count(*) AS tracks FROM Spotify GROUP BY album_type ORDER BY album_type;";
            qw.query_table = "Spotify";
            Check(qw.Fields().empty() && CheckBinding(qw, contract, {}).state == Binding::State::Ok, "a query widget's columns are its own");
            QueryRequest qq = WidgetQuery(qw, "Spotify", spec.filters);
            r = engine.Run(qq);
            Check(r.ok && r.table->num_rows() == 1 && D(r, "tracks") == 10, "query widget under the filter (10 singles): " + r.error + " / " + qq.sql);
            r = engine.Run(WidgetQuery(qw, "Spotify", FilterState{}));
            Check(r.ok && r.table->num_rows() == 3, "query widget without filters: 3 album types: " + r.error);
            qw.query = "with t as (select * from Spotify) select album_type, count(*) as tracks from t group by 1";
            r = engine.Run(WidgetQuery(qw, "Spotify", spec.filters));
            Check(r.ok && r.table->num_rows() == 1, "a query with its own WITH: " + r.error);
            qw.query = "DROP TABLE Spotify";
            r = engine.Run(WidgetQuery(qw, "Spotify", FilterState{}));
            Check(!r.ok, "a query widget cannot write");
        }

        // The summary strip.
        r = engine.Run(StripQuery("Spotify", spec.filters, profile, "track_popularity", true));
        Check(r.ok && D(r, "rows_now") == 10 && D(r, "rows_all") == 30 && D(r, "missing_now") == 0 && std::fabs(D(r, "target_now") - 47.0) < 1e-9 &&
                  std::fabs(D(r, "target_all") - 49.0) < 1e-9, "summary strip: " + r.error);
        r = engine.Run(StripQuery("Spotify", spec.filters, profile, "album_type", false));
        Check(r.ok, "summary with a category target (most frequent value): " + r.error);

        // NaN is a missing value in every count of a dashboard, as in Data
        // Studio's profile: 1, NaN, NULL, 4 has two.
        {
            arrow::DoubleBuilder values;
            (void)values.Append(1.0);
            (void)values.Append(NAN);
            (void)values.AppendNull();
            (void)values.Append(4.0);
            std::shared_ptr<arrow::Array> column;
            (void)values.Finish(&column);
            const auto readings = arrow::Table::Make(arrow::schema({arrow::field("reading", arrow::float64())}), {column});
            Check(engine.AttachArrow("Readings", 1, readings, &error), "attach NaN: " + error);
            const DatasetProfile nan_profile = ProfileTable("Readings", run);
            Check(nan_profile.ok() && nan_profile.MissingCells() == 2, "NaN: the profile counts it: " + nan_profile.error);
            r = engine.Run(MissingQuery(miss, "Readings", FilterState{}, {"reading"}, {}));
            Check(r.ok && D(r, "m0") == 2, "NaN: the Missing card counts it: " + r.error);
            r = engine.Run(StripQuery("Readings", FilterState{}, nan_profile, "", false));
            Check(r.ok && D(r, "missing_now") == 2, "NaN: the summary strip counts it: " + r.error);
            WidgetSpec share = kpi;
            share.measure = Measure::MissingPct;
            share.field = "reading";
            r = engine.Run(KpiQuery(share, "Readings", FilterState{}));
            Check(r.ok && D(r, "value") == 50.0, "NaN: the missing share counts it: " + r.error);
            // The figures are those of the values left, 1 and 4.
            const std::pair<Measure, double> figures[] = {{Measure::Sum, 5.0}, {Measure::Mean, 2.5}, {Measure::Median, 2.5},
                                                          {Measure::Min, 1.0}, {Measure::Max, 4.0},  {Measure::Distinct, 2.0}};
            for (const auto& [measure, want] : figures) {
                share.measure = measure;
                r = engine.Run(KpiQuery(share, "Readings", FilterState{}));
                Check(r.ok && D(r, "value") == want && D(r, "all_rows") == want,
                      std::string("NaN: left out of ") + MeasureLabel(measure) + ": " + r.error);
            }
            r = engine.Run(StripQuery("Readings", FilterState{}, nan_profile, "reading", true));
            Check(r.ok && D(r, "target_now") == 2.5 && D(r, "target_all") == 2.5, "NaN: left out of the target's mean: " + r.error);
            // "is missing" keeps the NaN row, "is not missing" does not.
            FilterPredicate hole;
            hole.field = "reading";
            for (const auto op : {FilterPredicate::Op::IsNull, FilterPredicate::Op::NotNull}) {
                hole.op = op;
                FilterState holes;
                holes.Set(hole);
                r = engine.Run(StripQuery("Readings", holes, nan_profile, "", false));
                const double missing = op == FilterPredicate::Op::IsNull ? 2.0 : 0.0;
                Check(r.ok && D(r, "rows_now") == 2 && D(r, "missing_now") == missing, "NaN: " + holes.Text() + ": " + r.error);
            }
            // Nor is it the most frequent value.
            arrow::DoubleBuilder repeats;
            for (const double v : {7.0, static_cast<double>(NAN), static_cast<double>(NAN)}) (void)repeats.Append(v);
            (void)repeats.Finish(&column);
            Check(engine.AttachArrow("Repeats", 1, arrow::Table::Make(readings->schema(), {column}), &error), "attach repeats: " + error);
            r = engine.Run(StripQuery("Repeats", FilterState{}, DatasetProfile{}, "reading", false));
            const std::string most = r.ok ? (*r.table->GetColumnByName("target_now")->GetScalar(0))->ToString() : r.error;
            Check(most == "7.0", "NaN: not the most frequent value: " + most);
        }

        // Bindings: fine, a missing field with a rename candidate, a type change.
        std::map<std::string, std::string> known;
        for (const auto& c : contract.columns) known[c.name] = c.type;
        Check(CheckBinding(hist, contract, known).state == Binding::State::Ok, "bound");
        WidgetSpec gone = hist;
        gone.plot.x_column = "popularity_old";
        known["popularity_old"] = "int";
        known.erase("artist_popularity");  // as if artist_popularity were new since the last bind
        Binding b = CheckBinding(gone, contract, known);
        Check(b.state == Binding::State::FieldMissing && b.field == "popularity_old" && b.rename_candidate == "artist_popularity" &&
                  b.message.find("rebind to 'artist_popularity'") != std::string::npos, "missing field with a rename candidate: " + b.message);
        WidgetSpec text_hist = hist;
        text_hist.plot.x_column = "album_type";
        b = CheckBinding(text_hist, contract, known);
        Check(b.state == Binding::State::RoleMismatch && b.field == "album_type", "a histogram on text says so: " + b.message);

        // A text column (TOFIX134 P3 text): an unnamed index, statements, a class.
        {
            const std::vector<std::pair<std::string, std::string>> notes = {
                {"I feel tired and I cannot sleep at night", "Anxiety"},
                {"Cannot sleep again, the night is long", "Anxiety"},
                {"I feel tired of the noise and the people", "Depression"},
                {"Today was a good day with friends and sun", "Normal"},
                {"Sleep came early, a good night for once", "Normal"},
                {"", "Normal"},
                {"I feel tired, so tired, and the night will not end", "Depression"},
                {"We walked by the river and talked about the week ahead", "Normal"},
                {"The exam is tomorrow and I cannot stop worrying about it at night", "Anxiety"},
                {"Feel tired and empty most mornings", "Depression"},
            };
            arrow::Int64Builder idx;
            arrow::StringBuilder statement, status;
            for (size_t i = 0; i < notes.size(); ++i) {
                (void)idx.Append(static_cast<int64_t>(i));
                (void)statement.Append(notes[i].first);
                (void)status.Append(notes[i].second);
            }
            (void)statement.AppendNull();  // a missing text
            (void)status.Append("Normal");
            (void)idx.Append(static_cast<int64_t>(notes.size()));
            std::shared_ptr<arrow::Array> a, s, l;
            (void)idx.Finish(&a);
            (void)statement.Finish(&s);
            (void)status.Finish(&l);
            auto notes_table = arrow::Table::Make(
                arrow::schema({arrow::field("C0", arrow::int64()), arrow::field("statement", arrow::utf8()), arrow::field("status", arrow::utf8())}),
                {a, s, l});
            Check(engine.AttachArrow("Notes", 1, notes_table, &error), "attach notes: " + error);
            DatasetProfile tp = ProfileTable("Notes", run);
            Check(tp.ok(), "notes profile: " + tp.error);
            DatasetContract tc = BuildContract("n", tp.Facts(), {{"status", ColumnRole::Target}}, {});
            Check(tc.Find("C0") && tc.Find("C0")->role == ColumnRole::Id, "an unnamed index column is an ID");
            Check(tc.Find("statement") && tc.Find("statement")->role == ColumnRole::Text, "the statements are text");

            DashboardSpec ts;
            auto tw = AutomaticWidgets(tp, tc, {}, ts);
            Check(tw.size() >= 3 && tw[0].type == WidgetType::Kpi && tw[0].measure == Measure::MedianWords && tw[1].measure == Measure::Vocabulary &&
                      tw[2].measure == Measure::EmptyTexts && tw[0].at.w == 4 && tw[2].at.x == 8 && tw[0].at.y == 0,
                  "the text KPIs first, a row of their own");
            const WidgetSpec* words = nullptr;
            const WidgetSpec* phrases = nullptr;
            const WidgetSpec* by_class = nullptr;
            const WidgetSpec* length = nullptr;
            const WidgetSpec* samples = nullptr;
            bool c0_card = false;
            for (const auto& w : tw) {
                if (w.text_view == TextView::Words) words = &w;
                if (w.text_view == TextView::Phrases) phrases = &w;
                if (w.text_view == TextView::WordsByClass) by_class = &w;
                if (w.text_view == TextView::Length) length = &w;
                if (w.type == WidgetType::Table) samples = &w;
                c0_card = c0_card || w.plot.x_column == "C0";
            }
            Check(words && phrases && by_class && length && samples && !c0_card, "length, words, phrases, words by class, samples; no index card");
            Check(words->plot.kind == plot::Kind::Bar && words->plot.bar_horizontal && words->plot.x_column == "word", "top words: horizontal bars");
            Check(by_class->label_field == "status" && by_class->plot.kind == plot::Kind::Heatmap, "words by the class column");
            Check(samples->columns == std::vector<std::string>({"status", "statement"}), "samples: the class, then the text");
            Check(length->at.y >= 1 && words->Fields() == std::vector<std::string>({"statement"}), "cards under the KPIs; a text widget names its text column");

            // Top words: common words left out, then kept.
            QueryResult tr = engine.Run(WidgetQuery(*words, "Notes", FilterState{}));
            Check(tr.ok && tr.table->num_rows() > 0, "top words: " + tr.error);
            auto word_at = [&](const QueryResult& q, int64_t row) {
                auto sc = q.table->column(0)->GetScalar(row);
                return (*sc)->ToString();
            };
            Check(word_at(tr, 0) == "night" || word_at(tr, 0) == "tired", "the top word is night or tired: " + word_at(tr, 0));
            bool has_the = false;
            for (int64_t i = 0; i < tr.table->num_rows(); ++i) has_the = has_the || word_at(tr, i) == "the";
            Check(!has_the, "stop words left out");
            WidgetSpec keep = *words;
            keep.keep_stop_words = true;
            tr = engine.Run(WidgetQuery(keep, "Notes", FilterState{}));
            has_the = false;
            for (int64_t i = 0; tr.ok && i < tr.table->num_rows(); ++i) has_the = has_the || word_at(tr, i) == "the";
            Check(tr.ok && has_the && (word_at(tr, 0) == "and" || word_at(tr, 0) == "the"), "kept: common words count (and, the: 7 each): " + tr.error);

            // Phrases and words by class.
            tr = engine.Run(WidgetQuery(*phrases, "Notes", FilterState{}));
            Check(tr.ok && word_at(tr, 0) == "feel tired" && D(tr, "count") == 4, "top phrase 'feel tired' x4: " + tr.error);
            tr = engine.Run(WidgetQuery(*by_class, "Notes", FilterState{}));
            Check(tr.ok && tr.table->num_columns() == 3 && tr.table->num_rows() > 0, "words by class: " + tr.error);

            // KPIs: median words, vocabulary, empty or missing texts.
            WidgetSpec k = tw[2];
            tr = engine.Run(KpiQuery(k, "Notes", FilterState{}));
            Check(tr.ok && D(tr, "value") == 2, "empty or missing texts: 2: " + tr.error);
            k = tw[0];
            tr = engine.Run(KpiQuery(k, "Notes", FilterState{}));
            Check(tr.ok && D(tr, "value") >= 8 && D(tr, "value") <= 10, "median words: " + tr.error);
            k = tw[1];
            tr = engine.Run(KpiQuery(k, "Notes", FilterState{}));
            Check(tr.ok && D(tr, "value") > 40 && D(tr, "value") < 80, "vocabulary: " + tr.error);

            // A word clicked: the texts that have it (whole words), and a length range.
            FilterState wf;
            FilterPredicate has;
            has.field = "statement";
            has.op = FilterPredicate::Op::Contains;
            has.values = {"sleep"};
            has.source_widget = words->id;
            wf.Set(has);
            Check(wf.Text() == "statement has 'sleep'", "the filter in words: " + wf.Text());
            tr = engine.Run(StripQuery("Notes", wf, tp, "", false));
            Check(tr.ok && D(tr, "rows_now") == 3, "texts with the word 'sleep': " + tr.error);
            has.values = {"feel tired"};
            wf.Set(has);
            tr = engine.Run(StripQuery("Notes", wf, tp, "", false));
            Check(tr.ok && D(tr, "rows_now") == 4, "texts with the phrase 'feel tired': " + tr.error);
            FilterPredicate longer;
            longer.field = "statement";
            longer.op = FilterPredicate::Op::Range;
            longer.bucket = "words";
            longer.lo = 10;
            longer.hi = 100;
            longer.source_widget = length->id;
            FilterState lf;
            lf.Set(longer);
            tr = engine.Run(StripQuery("Notes", lf, tp, "", false));
            Check(tr.ok && D(tr, "rows_now") == 3, "texts of 10 words or more: " + tr.error);

            // Saved and read back.
            ts.widgets = tw;
            ts.filters = wf;
            DashboardSpec back;
            std::string why;
            Check(DashboardFromJson(DashboardToJson(ts), back, &why), "text dashboard JSON: " + why);
            const WidgetSpec* bw = back.Find(words->id);
            Check(bw && bw->text_view == TextView::Words && bw->text_field == "statement" && bw->plot.bar_horizontal &&
                      back.filters.predicates.size() == 1 && back.filters.predicates[0].op == FilterPredicate::Op::Contains,
                  "text widgets and the word filter round trip");

            // The words split once and saved (owner 2026-10-05): split, then loaded; the
            // text widgets, KPIs and word filters read them and agree with splitting here.
            const fs::path words_dir = root / "words";
            const std::string key = WordsCacheKey("", "Notes", 1, "statement");
            WordsTable wt = EnsureWordsTable("Notes", "statement", key, words_dir, run);
            Check(wt.error.empty() && !wt.loaded && wt.rows == 11 && fs::exists(wt.path), "words split and saved: " + wt.error);
            wt = EnsureWordsTable("Notes", "statement", key, words_dir, run);
            Check(wt.error.empty() && wt.loaded && wt.rows == 11, "words loaded the second time");
            Check(WordsCacheKey("", "Notes", 2, "statement") != key, "new data, new key");
            Check(engine.AttachParquet(wt.name, 1, wt.path, wt.rows, &error), "attach the words: " + error);
            tr = engine.Run(TextWidgetQuery(*phrases, "Notes", FilterState{}, 0, wt.name));
            Check(tr.ok && word_at(tr, 0) == "feel tired" && D(tr, "count") == 4, "phrases from the saved words: " + tr.error);
            tr = engine.Run(TextWidgetQuery(*length, "Notes", FilterState{}, 0, wt.name));
            Check(tr.ok && tr.table->num_rows() == 11, "lengths from the saved words: " + tr.error);
            k = tw[1];
            QueryResult direct = engine.Run(KpiQuery(k, "Notes", FilterState{}));
            tr = engine.Run(KpiQuery(k, "Notes", FilterState{}, wt.name));
            Check(tr.ok && direct.ok && D(tr, "value") == D(direct, "value"), "vocabulary from the saved words: " + tr.error);
            k = tw[0];
            direct = engine.Run(KpiQuery(k, "Notes", FilterState{}));
            tr = engine.Run(KpiQuery(k, "Notes", FilterState{}, wt.name));
            Check(tr.ok && D(tr, "value") == D(direct, "value"), "median words from the saved words: " + tr.error);
            FilterState sleep;
            FilterPredicate sp;
            sp.field = "statement";
            sp.op = FilterPredicate::Op::Contains;
            sp.values = {"sleep"};
            sp.source_widget = "elsewhere";
            sleep.Set(sp);
            tr = engine.Run(TextWidgetQuery(*length, "Notes", sleep, 0, wt.name));
            Check(tr.ok && tr.table->num_rows() == 3, "a word filter over the saved words: " + tr.error);
        }
    }
    fs::remove_all(root, ec);
    std::cout << "dashboard runtime: automatic layout, widget / sample / table / KPI / summary SQL through the engine with the "
                 "cross-filter rule, binding checks with rename candidates and type changes, SQL as text with values written in, query widgets over the filtered rows, text widgets (words, phrases, by class, lengths, KPIs, word filters), pages of samples and the layout of rows that are files. OK\n";
    return 0;
}
