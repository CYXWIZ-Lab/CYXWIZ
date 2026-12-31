// The Dashboard's Samples widget without its window (dashboard_samples.h,
// sample_waves.h): what a column's cells are, the roles of a loaded set's
// index, a page of rows with the files they name, a picked value, the waves
// and how many are kept; and the session that runs its query (its pages turn
// back to the first when the rows change).

#include "audio_file_test_util.h"
#include "oracle/oracle_test.h"

#include "../src/core/async_task_manager.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/dashboard/dashboard_samples.h"
#include "../src/core/dashboard/dashboard_session.h"
#include "../src/core/dashboard/sample_waves.h"
#include "../src/core/data_registry.h"
#include "../src/core/dataset_catalog.h"
#include "../src/core/path_text.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/session_query_service.h"
#include "../src/core/sound_index.h"

#include <arrow/api.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace cyxwiz;
using namespace cyxwiz::dashboard;
using cyxwiz::test::kWav;
using cyxwiz::test::Tone;
using cyxwiz::test::WriteAudio;
using Preview = TypeOfData::Preview;
using Strings = std::vector<std::string>;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

const std::string kUmlauts = "gr\xC3\xBC\xC3\x9F" "e 'laut'.wav";

std::shared_ptr<arrow::Table> TableOf(const std::vector<std::pair<std::string, Strings>>& columns) {
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (const auto& [name, cells] : columns) {
        arrow::StringBuilder builder;
        for (const std::string& cell : cells)
            if (!(cell == "(null)" ? builder.AppendNull() : builder.Append(cell)).ok()) throw std::runtime_error("append");
        arrays.push_back(builder.Finish().ValueOrDie());
        fields.push_back(arrow::field(name, arrow::utf8()));
    }
    return arrow::Table::Make(arrow::schema(fields), arrays);
}

// The main loop's part of the task manager, until `done` or ten seconds.
bool Until(const std::function<bool()>& done) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < end) {
        AsyncTaskManager::Instance().ProcessCompletedCallbacks();
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}

QueryResult Run(const QueryRequest& request) { return SessionQueryService::Instance().RunNow(request); }

const ColumnLook* Look(const ColumnLooks& looks, const std::string& column) {
    for (const auto& look : looks)
        if (look.column == column) return &look;
    return nullptr;
}

// A loaded folder of recordings: its index is the table, and says itself what is what.
std::shared_ptr<const SoundIndex> TestLoadedSet(const fs::path& set) {
    std::printf("A loaded set's index\n");
    DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = set;
    entry.target_sr = 8000;
    LoadAudioManifest(entry);
    const auto index = BuildSoundIndex(entry);
    auto& registry = DataRegistry::Instance();
    registry.RegisterAudioDataset("T\xC3\xB6ne", entry);
    const std::string table = DataRegistry::ImageIndexName("T\xC3\xB6ne");
    registry.RegisterArrowTable(SoundIndexTable(*index), table);
    Check(SetOfIndex(table) == "T\xC3\xB6ne", "the table is known as the set's index");
    Check(SetOfIndex("T\xC3\xB6ne").empty() && SetOfIndex("other_index").empty() && SetOfIndex("_index").empty(), "and no other table is");

    const DatasetProfile profile = ProfileTable(table, Run);
    Check(profile.ok(), "it is profiled: " + profile.error);
    const SampleFiles files = FilesOf({}, table, "", "");
    Check(files.loaded_set && files.folder.empty(), "its files have their own folders");
    const ColumnLooks looks = LookAtColumns(table, profile, files.folder, Run);
    const ColumnLook* path = Look(looks, "path");
    Check(path && path->preview == Preview::Sound && path->warning.empty(), "its path column names sounds that are there");

    DatasetContract contract = BuildContract("k", profile.Facts(), {}, {{"level_db", ColumnRole::Ignore}});
    SetRolesOfIndex(contract);
    const auto role = [&](const char* column) { return contract.Find(column)->role; };
    Check(contract.Target() == std::optional<std::string>("label_name") && role("path") == ColumnRole::FilePath && role("file") == ColumnRole::Id &&
              role("seconds") == ColumnRole::Numeric && role("copy_of") == ColumnRole::Ignore,
          "its columns' roles are known, not guessed");
    Check(role("level_db") == ColumnRole::Ignore, "a role the user gave stays");

    DashboardSpec spec;
    contract = BuildContract("k", profile.Facts(), {}, {});
    SetRolesOfIndex(contract);
    const auto widgets = AutomaticWidgets(profile, contract, looks, spec);
    const WidgetSpec* samples = nullptr;
    for (const auto& w : widgets)
        if (w.type == WidgetType::Samples) samples = &w;
    Check(samples && samples->samples.show == "path" && !samples->samples.titles.empty() && samples->samples.titles[0] == "label_name",
          "the automatic layout has its recordings, titled by class");
    if (samples) {
        WidgetSpec w = *samples;
        w.samples.sort = "file";
        w.samples.per_page = 100;
        const QueryResult rows = Run(WidgetQuery(w, table, {}));
        Check(rows.ok, "the page is read: " + rows.error);
        const SamplePage page = SamplesOf(w.samples, *rows.table, Preview::Sound, contract, files);
        Check(page.matching == 3 && page.samples.size() == 3, "three recordings");
        bool named = false, all_there = true;
        for (const Sample& sample : page.samples) {
            named = named || sample.name == kUmlauts;
            all_there = all_there && sample.problem.empty() && fs::exists(PathFromText(sample.path));
        }
        Check(named && all_there, "each with its file, a name with umlauts and quotes too");
    }
    return index;
}

void TestLooks(const fs::path& root) {
    std::printf("What a table's columns are\n");
    Strings files, words, texts, numbers;
    for (int i = 0; i < 40; ++i) {
        files.push_back("wavs/" + std::to_string(i % 2) + ".wav");
        words.push_back(i % 2 ? "yes" : "no");
        texts.push_back("the quick brown fox number " + std::to_string(i) + " runs over the lazy dog");
    }
    files[39] = "wavs/gone.wav";
    WriteAudio(root / "wavs/0.wav", kWav, 8000, Tone(800, 300, 8000));
    WriteAudio(root / "wavs/1.wav", kWav, 8000, Tone(800, 300, 8000));
    DataRegistry::Instance().RegisterArrowTable(TableOf({{"file", files}, {"word", words}, {"text \"x\"", texts}}), "listed");
    const DatasetProfile profile = ProfileTable("listed", Run);
    Check(profile.ok(), "profiled: " + profile.error);
    const ColumnLooks looks = LookAtColumns("listed", profile, PathText(root), Run);
    Check(Look(looks, "file") && Look(looks, "file")->preview == Preview::Sound, "names of sounds beside the table's file");
    Check(Look(looks, "word") && Look(looks, "word")->preview == Preview::Value, "a word that repeats is a value");
    Check(Look(looks, "text \"x\"") && Look(looks, "text \"x\"")->preview == Preview::Text, "sentences are a text, a name with quotes is read");
    const ColumnLooks lost = LookAtColumns("listed", profile, PathText(root / "elsewhere"), Run);
    Check(Look(lost, "file") && Look(lost, "file")->preview == Preview::Sound && !Look(lost, "file")->warning.empty(),
          "files that are not there: said, " + (Look(lost, "file") ? Look(lost, "file")->warning : std::string()));
    Check(LookAtColumns("no such table", profile, {}, Run).empty(), "a table that is gone: nothing known, no fault");

    const std::string csv = PathText(root / "list.csv");
    Check(PathFromText(FilesOf({}, "listed", csv, "").folder) == root, "the files are beside the file the data was read from");
    SamplesSpec given;
    given.folder = PathText(root / "elsewhere");
    Check(PathFromText(FilesOf(given, "listed", csv, "").folder) == root / "elsewhere", "or where the widget says");
    given.folder = "data/clips";
    Check(PathFromText(FilesOf(given, "listed", csv, PathText(root)).folder).lexically_normal() == (root / "data/clips").lexically_normal(),
          "a folder of the project moves with it");
    DataRegistry::Instance().UnregisterTabularDataset("listed");
}

void TestPage(const fs::path& root) {
    std::printf("A page of rows\n");
    DatasetContract contract;
    contract.columns.push_back({"class", "text", ColumnRole::Target});
    contract.columns.push_back({"who", "text", ColumnRole::Category});
    contract.columns.push_back({"note", "text", ColumnRole::Text});
    contract.columns.push_back({"score", "float", ColumnRole::Target});
    const std::string folder = PathText(root), full = PathText(root / "wavs" / "full.wav");
    const auto rows = TableOf({{kSamplesMatching, Strings(4, "1204")},
                               {"file", {"wavs/a.wav", full, "(null)", "\\\\server\\share\\b.wav"}},
                               {"class", {"0", "O'Neil", "2", "3"}},
                               {"who", {"george", "", "(null)", "x"}},
                               {"note", {"n", "n", "n", "n"}}});
    SamplesSpec spec;
    spec.show = "file";
    spec.titles = {"class", "who", "note"};
    SamplePage page = SamplesOf(spec, *rows, Preview::Sound, contract, {folder, false});
    Check(page.matching == 1204 && page.samples.size() == 4, "four rows of 1,204");
    Check(PathFromText(page.samples[0].path).lexically_normal() == (root / "wavs/a.wav").lexically_normal() && page.samples[0].name == "a.wav" &&
              page.samples[0].problem.empty(),
          "a name without a folder is looked for in the files' own");
    Check(page.samples[1].path == full, "a full path stays");
    Check(page.samples[2].path.empty() && Has(page.samples[2].problem, "names no file"), "an empty cell names none, and says so");
    Check(Has(page.samples[3].problem, "another computer"), "a file of another computer is not opened by looking at a table");
    Check(SamplesOf(spec, *rows, Preview::Sound, contract, {{}, true}).samples[3].problem.empty(), "that of a loaded set is");
    const auto mixed = TableOf({{"file", {"/\\server\\share\\b.wav", "\\/server/share/b.wav", "//server/share/b.wav"}}});
    for (const Sample& sample : SamplesOf(spec, *mixed, Preview::Sound, contract, {folder, false}).samples)
        Check(Has(sample.problem, "another computer"), "however its slashes are written");
    Check(Has(SamplesOf(spec, *rows, Preview::Sound, contract, {}).samples[0].problem, "settings"), "no folder known: says where to give it");
    Check(TitleText(page.samples[0]) == "0, george, n" && TitleText(page.samples[1]) == "O'Neil, n", "titles without the empty ones");
    Check(page.samples[0].titles[0].picks && page.samples[0].titles[1].picks && !page.samples[0].titles[2].picks,
          "a class and a category can be picked, a text cannot");

    // A text column in words; without a shown column the row's values.
    spec.titles.clear();
    spec.show = "note";
    page = SamplesOf(spec, *rows, Preview::Text, contract, {});
    Check(page.samples[0].words == "n" && page.samples[0].path.empty() && TitleText(page.samples[0]).empty(), "a text has its words and no file");
    spec.show.clear();
    spec.titles = {"class"};
    page = SamplesOf(spec, *rows, Preview::Value, contract, {});
    Check(page.samples[0].values.size() == 3 && page.samples[0].values[0].column == "file" && page.samples[0].values[2].text == "n",
          "any other row has its values, the title and the total not among them");
    Strings long_text = {std::string(1999, 'a') + "\xC3\xBC and more"};
    spec.show = "note";
    spec.titles.clear();
    page = SamplesOf(spec, *TableOf({{"note", long_text}}), Preview::Text, contract, {});
    Check(page.samples[0].words == std::string(1999, 'a') + "...", "a long text ends between two letters");
    Check(SamplesOf(spec, *TableOf({{"note", {}}}), Preview::Text, contract, {}).samples.empty(), "no rows: an empty page");

    Check(PageText(spec, 400, 5) == "1 to 5 of 400" && PageText(spec, 0, 0) == "none" && PageText(spec, 1, 1) == "1 of 1", "where the page is");
    spec.page = 3;
    Check(PageText(spec, 120000, 5) == "16 to 20 of 120,000", "further on: " + PageText(spec, 120000, 5));
    Check(PagesOf(spec, 0) == 1 && PagesOf(spec, 5) == 1 && PagesOf(spec, 6) == 2, "how many there are");

    // A picked value filters the others as a chart's does.
    FilterState filters;
    const Sample::Value george{"who", "george", true}, zero{"class", "0", true};
    PickValue(filters, "s", george);
    Check(filters.predicates.size() == 1 && filters.predicates[0].Text() == "who = george" && IsPicked(filters, "s", george), "picked: " + filters.Text());
    std::vector<QueryParam> params;
    Check(filters.WhereFor("s", params).empty() && !filters.WhereFor("other", params).empty(), "it filters the others, not its own rows");
    PickValue(filters, "s", zero);
    Check(IsPicked(filters, "s", george) && IsPicked(filters, "s", zero), "a class beside a speaker");
    PickValue(filters, "s", {"who", "jackson", true});
    Check(!IsPicked(filters, "s", george) && filters.predicates.size() == 2, "another speaker in place of the first");
    PickValue(filters, "s", {"who", "jackson", true});
    PickValue(filters, "s", zero);
    Check(filters.Empty(), "picked again: all rows");
}

void TestWaves(const fs::path& root, const fs::path& set, const std::shared_ptr<const SoundIndex>& index) {
    std::printf("The waves\n");
    WriteAudio(root / "alone.wav", kWav, 8000, Tone(4000, 300, 8000, 0.5));
    const std::string in_set = PathText(index->Path(0)), alone = PathText(root / "alone.wav"), gone = PathText(root / "gone.wav");
    std::vector<std::pair<std::string, SoundFacts>> found;
    const auto keep = [&found](const std::string& file, const SoundFacts& facts) { found.emplace_back(file, facts); };
    ReadWaves({in_set, alone, gone}, index.get(), {}, keep);
    Check(found.size() == 3 && found[0].first == in_set && found[0].second.wave == index->facts[0].wave, "a loaded file's wave is the index's");
    Check(found[1].second.error.empty() && found[1].second.frames == 4000 && found[1].second.peak > 0.49f, "another is read");
    Check(found[2].second.error == "the file is not there", "one that is not there says so");
    // The index is used, not the file: what it says of a file changed since stays.
    SoundIndex changed = *index;
    changed.facts[0].peak = 0.125f;
    found.clear();
    ReadWaves({in_set}, &changed, {}, keep);
    Check(found[0].second.peak == 0.125f, "nothing is read that the index has");
    found.clear();
    ReadWaves({alone, gone}, nullptr, [] { return true; }, keep);
    Check(found.empty(), "a page that is gone is not read on");

    SampleWaves waves;
    waves.Show({in_set, alone, gone, alone}, index);
    Check(Until([&] { waves.Take(); return waves.Find(alone) && waves.Find(gone); }), "read by a task");
    Check(waves.Find(in_set) && waves.Kept() == 3, "a file named twice is kept once");
    // Pages turned: the ones shown last are kept, never more than the most.
    std::vector<std::string> many;
    for (size_t i = 0; i < SampleWaves::kKept + 20; ++i) many.push_back(PathText(set / ("no " + std::to_string(i) + ".wav")));
    waves.Show(many, nullptr);
    Check(Until([&] { waves.Take(); return waves.Find(many.back()) != nullptr; }) && waves.Kept() == SampleWaves::kKept && !waves.Find(alone),
          "the cache is bounded");
    waves.Forget();
    Check(waves.Kept() == 0, "asked again, all is read again");
}

// The session's part: a page's query runs, turns, and starts again.
void TestSession() {
    std::printf("Turning pages\n");
    Strings files, who;
    for (int i = 0; i < 12; ++i) files.push_back("f" + std::to_string(i)), who.push_back(i < 4 ? "ann" : "ben");
    DataRegistry::Instance().RegisterArrowTable(TableOf({{"file", files}, {"who", who}}), "pages");
    DatasetCatalog::Instance().Pump(std::chrono::milliseconds(0));
    const DatasetProfile profile = ProfileTable("pages", Run);
    const DatasetContract contract = BuildContract("k", profile.Facts(), {}, {});
    DashboardSpec spec;
    WidgetSpec w;
    w.id = "s";
    w.type = WidgetType::Samples;
    w.samples.show = "file";
    w.samples.titles = {"who"};
    spec.widgets.push_back(w);
    DashboardSession session;
    session.SetDataset("pages");
    const auto shows = [&](int page, const std::string& first) {
        return Until([&] {
            session.Poll(spec, contract, profile);
            const WidgetResult& r = session.ResultOf("s");
            if (r.state != WidgetResult::State::Ready || !r.table || r.table->num_rows() == 0) return false;
            if (r.samples.page != page || spec.widgets[0].samples.page != page) return false;
            return r.table->GetColumnByName("file")->GetScalar(0).ValueOrDie()->ToString() == first;
        });
    };
    SamplesSpec& s = spec.widgets[0].samples;
    Check(shows(0, "f0"), "the first page");
    s.page = 2;
    Check(shows(2, "f10") && session.ResultOf("s").table->num_rows() == 2, "the third, its last two rows");
    FilterPredicate ben;
    ben.field = "who";
    ben.values = {"ben"};
    ben.source_widget = "bars";
    spec.filters.Set(ben);
    Check(shows(0, "f4"), "a filter starts at its first page");
    s.page = 1;
    Check(shows(1, "f9"), "its second");
    const uint64_t before = session.ResultOf("s").version;
    session.RefreshAll();
    Check(Until([&] { session.Poll(spec, contract, profile); return session.ResultOf("s").version > before; }) && shows(1, "f9"),
          "asked again, the page stays");
    s.per_page = 3;
    Check(shows(0, "f4"), "pages of another length start at the first");
    s.page = 9;
    Check(shows(0, "f4"), "a page past the last is the first");
    spec.widgets.clear();
    session.Poll(spec, contract, profile);
    Check(session.ResultOf("s").table == nullptr, "a removed widget keeps nothing");
    DataRegistry::Instance().UnregisterTabularDataset("pages");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_dashboard_samples")) return 1;
    const fs::path project = fs::temp_directory_path() / "cyxwiz_dashboard_samples_test";
    std::error_code ec;
    fs::remove_all(project, ec);
    SetProjectCacheRoot(project);
    try {
        const fs::path set = project / PathFromText("T\xC3\xB6ne");
        WriteAudio(set / "yes/a.wav", kWav, 8000, Tone(4000, 440, 8000, 0.3));
        WriteAudio(set / "no" / PathFromText(kUmlauts), kWav, 8000, Tone(8000, 220, 8000, 0.6));
        WriteAudio(set / "no/b.wav", kWav, 8000, Tone(6000, 330, 8000, 0.1));
        const auto index = TestLoadedSet(set);
        TestLooks(project / "listed");
        TestPage(project);
        TestWaves(project, set, index);
        TestSession();
        DataRegistry::Instance().UnregisterAudioDataset("T\xC3\xB6ne");
    } catch (const std::exception& e) {
        Check(false, std::string("unexpected: ") + e.what());
    }
    AsyncTaskManager::Instance().Shutdown();
    SetProjectCacheRoot("");
    fs::remove_all(project, ec);
    std::printf(failures == 0 ? "[PASS] dashboard samples\n" : "[FAIL] %d check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
