// A Row Filter over recordings or pictures: which files are in no part of the
// split, by the set's index.
// Checked here: the condition's words IN and NOT IN; which nodes filter files
// and which filter a table; a condition by level, by speaker and by name takes
// its recordings out of Train, Validation and Test, in the compile's counts and
// in the batches; two filters one after the other, each with its own count; a
// graph without one reads the same rows in the same order as before, whatever is
// next to it; the prepared set is the same one with a filter and without; what
// is wrong is said at its node (no index, a wrong condition, a column that is
// not there, nothing left), and a class without files is named; a name goes on
// meaning its file when files are added; pictures the same way; the data
// pipeline leaves such a filter to training; the quiet recordings of
// examples/datasets/spoken_digits, and what Even Out the Level makes of them.
// Runs on the device CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for, Strict.

#include "audio_graph_test_util.h"

#include "../src/core/audio_clip_policy.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/batch_preview_source.h"
#include "../src/core/data_loader_facts.h"
#include "../src/core/filter_condition_sql.h"
#include "../src/core/heard_clip.h"
#include "../src/core/image_index.h"
#include "../src/core/image_split_counts.h"
#include "../src/core/leave_out.h"
#include "../src/core/media_row_filter.h"
#include "../src/core/media_row_filter_index.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/pipeline_data_steps.h"
#include "../src/core/prepared_audio_set.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/recipe_presentation.h"
#include "../src/core/sound_index.h"
#include "../src/gui/loaders/data_loader.h"

#include <arrow/api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace cyxwiz::test::audio_graph;
using Phase = cyxwiz::BatcherPhase;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

const char* const kDataset = "voices";
const Layers kSmall = {{T::Flatten, {}}, {T::Dense, kScores}};

// Registers a set of recordings and its index, as loading it in the Engine does.
void Register(const std::string& name, const Entry& entry) {
    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.RegisterAudioDataset(name, entry);
    registry.RegisterArrowTable(cyxwiz::SoundIndexTable(*cyxwiz::BuildSoundIndex(entry)), cyxwiz::DataRegistry::ImageIndexName(name));
}
void Unregister(const std::string& name) {
    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.UnregisterAudioDataset(name);
    registry.UnregisterTabularDataset(cyxwiz::DataRegistry::ImageIndexName(name));
}

// 24 recordings of three classes and two speakers; each eighth one is very
// quiet, and those are of speaker bob.
constexpr size_t kRecordings = 24;

Entry WriteVoices(const fs::path& folder) {
    const double hz[kClasses] = {300.0, 900.0, 2100.0};
    fs::create_directories(folder);
    std::ofstream list(folder / "list.csv", std::ios::binary);
    list << "file,label,speaker\n";
    for (size_t i = 0; i < kRecordings; ++i) {
        const std::string name = "takes/c" + std::string(i < 10 ? "0" : "") + std::to_string(i) + ".wav";
        const bool quiet = i % 8 == 7;
        cyxwiz::test::WriteAudio(folder / name, cyxwiz::test::kWav, kRate,
                                 cyxwiz::test::Tone(1600 + 30 * i, hz[i % kClasses] * (1.0 + 0.004 * static_cast<double>(i)), kRate,
                                                    quiet ? 0.004 : 0.4));
        list << name << "," << static_cast<char>('a' + i % kClasses) << "," << (i % 2 ? "bob" : "ann") << "\n";
    }
    list.close();
    Entry entry;
    entry.folder_path = folder;
    entry.csv_path = folder / "list.csv";
    entry.labeled_subdirs = false;
    entry.target_sr = kRate;
    entry.max_duration = kSeconds;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

// Row Filters straight after the Data Input, in this order.
Graph Filtered(const std::vector<std::pair<std::string, std::string>>& filters, const std::string& dataset = kDataset,
               const Layers& layers = kSmall) {
    Graph g = AudioGraph(dataset, layers);
    int after = 1;  // the Data Input
    for (const auto& [name, condition] : filters) {
        const int added = g.Add(T::FilterRows, name, {{"condition", condition}});
        for (auto& link : g.links)
            if (link.from_node == after && link.to_node != added) {
                link.from_node = added;
                link.from_pin = g.Node(added).outputs.at(0).id;
            }
        g.Link(after, added);
        after = added;
    }
    return g;
}

struct Parts {
    std::vector<size_t> train, val, test;
    size_t All() const { return train.size() + val.size() + test.size(); }
    bool operator==(const Parts&) const = default;
};

// The parts a run of the graph trains, validates and tests on.
Parts PartsOf(const Entry& entry, const cyxwiz::TrainingConfiguration& config, std::string* prepared = nullptr) {
    const Entry read = cyxwiz::WithoutExcludedFiles(entry, config.dataset_name, config);
    auto batcher = cyxwiz::MakeAudioTrainingBatcher(read, config, 4, cyxwiz::AudioTrainingSplit(config));
    if (prepared) {
        batcher->PrepareData();
        *prepared = batcher->PreparedSet()->Path().filename().string();
    }
    return {batcher->Part(Phase::Train), batcher->Part(Phase::Val), batcher->Part(Phase::Test)};
}

size_t CountIn(const Parts& parts, const std::vector<size_t>& rows) {
    size_t count = 0;
    for (const auto* part : {&parts.train, &parts.val, &parts.test})
        for (const size_t row : *part) count += static_cast<size_t>(std::count(rows.begin(), rows.end(), row));
    return count;
}

void TestWords() {
    std::cout << "is one of, is none of\n";
    const auto schema = arrow::schema({arrow::field("path", arrow::utf8()), arrow::field("seconds", arrow::float64()),
                                       arrow::field("clipped", arrow::boolean())});
    const auto sql = [&](const std::string& condition) {
        std::string expression, error;
        return cyxwiz::FilterConditionSql(*schema, condition, expression, error) ? expression : "refused: " + error;
    };
    Check(Has(sql("path NOT IN ('a.wav', 'it''s.wav')"), "'it''s.wav'") && !Has(sql("path NOT IN ('a.wav', 'it''s.wav')"), "refused"),
          "a list of names: " + sql("path NOT IN ('a.wav', 'it''s.wav')"));
    Check(!Has(sql("seconds in (1, 2.5)"), "refused"), "a list of numbers: " + sql("seconds in (1, 2.5)"));
    Check(Has(sql("seconds IN ('a')"), "refused") && Has(sql("path IN (3)"), "refused") && Has(sql("clipped IN (true)"), "refused") &&
              Has(sql("path IN ()"), "refused") && Has(sql("path IN ('a'"), "refused") && Has(sql("path NOT 'a'"), "refused"),
          "a list of the wrong kind, an empty one and one without an end are refused: " + sql("seconds IN ('a')"));
}

void TestPlace() {
    std::cout << "which nodes filter files\n";
    const Graph g = Filtered({{"Loud enough", "\"level_db\" >= -35"}, {"Long enough", "\"seconds\" > 0.1"}});
    const auto named = [&g](const std::string& name) -> const ::gui::MLNode& {
        return *std::find_if(g.nodes.begin(), g.nodes.end(), [&](const auto& n) { return n.name == name; });
    };
    Check(cyxwiz::ReadsMediaFiles(named("Loud enough"), g.nodes, g.links) && cyxwiz::ReadsMediaFiles(named("Long enough"), g.nodes, g.links) &&
              !cyxwiz::ReadsMediaFiles(named("Split"), g.nodes, g.links),
          "a Row Filter after a Data Input of recordings, and one after that");
    Graph table = g;
    table.Node(1).parameters["file_category"] = "tabular";
    Check(!cyxwiz::ReadsMediaFiles(named("Loud enough"), table.nodes, table.links), "not one after a table");

    // The data pipeline has no table to filter: it leaves them to training.
    nlohmann::json pipeline;
    pipeline["nodes"] = nlohmann::json::array();
    pipeline["links"] = nlohmann::json::array();
    for (const char* name : {"Data Input", "Loud enough", "Long enough"}) pipeline["nodes"].push_back({{"id", named(name).id}});
    for (const auto& [from, to] : {std::pair{"Data Input", "Loud enough"}, std::pair{"Loud enough", "Long enough"}})
        pipeline["links"].push_back({{"start_node", named(from).id}, {"end_node", named(to).id}, {"end_pin_index", 0}});
    auto of_table = pipeline;
    const auto left = cyxwiz::LeaveTrainingNodesOut(g.nodes, pipeline);
    Check(left.size() == 2 && pipeline["nodes"].size() == 1 && pipeline["links"].empty(), "the data pipeline leaves both to training");
    Check(cyxwiz::LeaveTrainingNodesOut(table.nodes, of_table).empty() && of_table["nodes"].size() == 3, "and runs those of a table");
}

void TestRecordings(const Entry& entry) {
    std::cout << "recordings\n";
    const auto plain = Compile(Filtered({}));
    Check(plain.is_valid && plain.excluded_files.empty() && plain.row_filters.empty(), "no filter leaves nothing out: " + ErrorsOf(plain));
    std::string set_before, set_after;
    const Parts whole = PartsOf(entry, plain, &set_before);
    // The rows today's split gives them, held here: 12, 6 and 6 of the 24.
    const auto labels = [&] {
        std::vector<int> of_row;
        for (const auto& row : entry.manifest->rows) of_row.push_back(row.label);
        return of_row;
    }();
    std::vector<size_t> all(kRecordings);
    std::iota(all.begin(), all.end(), size_t{0});
    const auto drawn = cyxwiz::SplitSamples(all, labels, cyxwiz::AudioTrainingSplit(plain));
    Check(whole == Parts{drawn.train, drawn.val, drawn.test} && whole.All() == kRecordings, "and the parts are the split's own");

    const std::vector<size_t> quiet = {7, 15, 23};
    const auto config = Compile(Filtered({{"Loud enough", "\"level_db\" >= -35"}}));
    Check(config.is_valid && config.excluded_files.size() == 3 && config.row_filters.size() == 1 && config.row_filters[0].read == 24 &&
              config.row_filters[0].left_out == 3 && config.row_filters[0].node == "Loud enough",
          "a condition by level leaves the three quiet ones out: " + ErrorsOf(config));
    bool told = false;
    for (const auto& issue : config.issues) told = told || (issue.level == cyxwiz::IssueLevel::Info && Has(issue.message, "3 of 24"));
    Check(told, "the compile says how many");
    const Parts loud = PartsOf(entry, config, &set_after);
    Check(loud.All() == 21 && CountIn(loud, quiet) == 0,
          "they are in no part: " + std::to_string(loud.train.size()) + " train, " + std::to_string(loud.val.size()) + " validation, " +
              std::to_string(loud.test.size()) + " test");
    const auto usable = [&] {
        std::vector<size_t> rows;
        for (const size_t row : all)
            if (std::find(quiet.begin(), quiet.end(), row) == quiet.end()) rows.push_back(row);
        return rows;
    }();
    const auto redrawn = cyxwiz::SplitSamples(usable, labels, cyxwiz::AudioTrainingSplit(config));
    Check(loud == Parts{redrawn.train, redrawn.val, redrawn.test}, "the split is drawn over the others alone");
    Check(!set_before.empty() && set_before == set_after, "the prepared set is the same file: nothing is prepared again");

    // Two filters, and a speaker.
    const auto both = Compile(Filtered({{"Ann alone", "speaker = 'ann'"}, {"Long enough", "\"seconds\" >= 0.24"}}));
    Check(both.is_valid && both.row_filters.size() == 2 && both.row_filters[0].left_out == 12 && both.row_filters[1].read == 12 &&
              both.row_filters[1].left_out == 6 && both.excluded_files.size() == 18,
          "two filters count one after the other: " + ErrorsOf(both));

    // By name, as Explore > Samples writes it.
    const std::string condition = cyxwiz::LeaveOutCondition({"takes/c03.wav", "takes/c10.wav"});
    const auto named = Compile(Filtered({{cyxwiz::kLeaveOutName, condition}}));
    Check(named.is_valid && named.excluded_files.size() == 2 && CountIn(PartsOf(entry, named), {3, 10}) == 0 &&
              PartsOf(entry, named).All() == 22,
          condition + ": " + ErrorsOf(named));

    // The last batches of an epoch hold no left-out row either, and an epoch
    // has as many as its part.
    auto batcher = cyxwiz::MakeAudioTrainingBatcher(cyxwiz::WithoutExcludedFiles(entry, kDataset, config), config, 4,
                                                    cyxwiz::AudioTrainingSplit(config));
    size_t rows = 0;
    for (batcher->Reset(); !batcher->IsEpochComplete();) rows += static_cast<size_t>(batcher->GetNextBatch().size);
    Check(rows == loud.train.size(), "an epoch reads the training part once: " + std::to_string(rows));

    // The Data Loader's screen finds the recordings behind the filter, and
    // counts the ones that are left.
    const Graph graph = Filtered({{"Loud enough", "\"level_db\" >= -35"}});
    const auto loader = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const auto& n) { return n.type == T::DataLoader; });
    cyxwiz::DataLoaderFacts facts;
    facts.Refresh(*loader, {graph.nodes, graph.links, &config, &config, {}});
    Check(facts.Facts().loaded && facts.Facts().rows == 21,
          "the Data Loader's screen counts " + std::to_string(facts.Facts().rows) + " recordings");

    // See a batch reads the same rows.
    cyxwiz::BatchPreviewRequest request;
    request.config = config;
    const auto shown = cyxwiz::MakeBatchPreviewSource(std::move(request));
    const auto go_on = [] { return false; };
    std::string why;
    std::set<int64_t> seen;
    if (shown->Open(go_on, why)) {
        cyxwiz::batch_view::PreviewBatch batch;
        size_t batches = 1;
        for (size_t number = 0; number < batches && shown->Read(number, true, batch, go_on, why); ++number) {
            batches = batch.batches;
            for (const auto id : batch.row_ids) seen.insert(static_cast<int64_t>(id));
        }
    }
    Check(seen.size() == loud.train.size() &&
              std::none_of(quiet.begin(), quiet.end(), [&](size_t row) { return seen.contains(static_cast<int64_t>(row)); }),
          "See a batch shows the " + std::to_string(seen.size()) + " recordings the run trains on " + why);

    // A run from the graph to its test.
    auto run_config = config;
    run_config.epochs = 2;
    const auto run = Train(cyxwiz::WithoutExcludedFiles(entry, kDataset, run_config), run_config, fs::temp_directory_path() / "cyxwiz_filter_run");
    Check(run.error.empty() && run.metrics.is_complete, "it trains " + run.error);
    std::error_code ignored;
    fs::remove_all(fs::temp_directory_path() / "cyxwiz_filter_run", ignored);
}

void TestRefusals(const Entry& entry) {
    std::cout << "what is wrong is said at its node\n";
    const auto errors = [](const std::string& condition) { return ErrorsOf(Compile(Filtered({{"Keep", condition}}))); };
    Check(Has(errors(""), "[Keep]"), "no condition: " + errors(""));
    Check(Has(errors("level_db >="), "[Keep]"), "half a condition: " + errors("level_db >="));
    Check(Has(errors("loudness > 3"), "no column 'loudness'"), "a column the index does not have: " + errors("loudness > 3"));
    Check(Has(errors("seconds > 100"), "[Keep]"), "nothing left: " + errors("seconds > 100"));
    const auto emptied = Compile(Filtered({{"Keep", "label_name != 'c'"}}));
    bool named = false;
    for (const auto& issue : emptied.issues) named = named || (issue.node_name == "Keep" && Has(issue.message, "'c'"));
    Check(named, "a class without a recording is named");

    cyxwiz::DataRegistry::Instance().RegisterAudioDataset("bare", entry);
    const auto bare = Compile(Filtered({{"Keep", "seconds > 0"}}, "bare"));
    Check(Has(ErrorsOf(bare), "[Keep]") && Has(ErrorsOf(bare), "index"), "a set without an index: " + ErrorsOf(bare));
    cyxwiz::DataRegistry::Instance().UnregisterAudioDataset("bare");
}

// Names survive a changed set: rows move, the file is still the one left out.
void TestChangedSet(const fs::path& root) {
    std::cout << "a set that grew\n";
    WriteVoices(root / "grown");
    cyxwiz::test::WriteAudio(root / "grown/takes/a_new.wav", cyxwiz::test::kWav, kRate, cyxwiz::test::Tone(2000, 500.0, kRate));
    std::ofstream list(root / "grown/list.csv", std::ios::binary);
    list << "file,label,speaker\ntakes/a_new.wav,a,ann\n";
    for (size_t i = 0; i < kRecordings; ++i)
        list << "takes/c" << (i < 10 ? "0" : "") << i << ".wav," << static_cast<char>('a' + i % kClasses) << "," << (i % 2 ? "bob" : "ann") << "\n";
    list << "takes/none.wav,b,bob\n";  // a file that is not there
    list.close();
    Entry entry;
    entry.folder_path = root / "grown";
    entry.csv_path = root / "grown/list.csv";
    entry.labeled_subdirs = false;
    entry.target_sr = kRate;
    entry.max_duration = kSeconds;
    cyxwiz::LoadAudioManifest(entry);
    Register("grown", entry);
    const auto config = Compile(Filtered({{cyxwiz::kLeaveOutName, cyxwiz::LeaveOutCondition({"takes/c03.wav", "takes/gone.wav"})}}, "grown"));
    const Parts parts = PartsOf(entry, config);
    size_t row = 0;
    while (row < entry.manifest->rows.size() && entry.manifest->rows[row].path != "takes/c03.wav") ++row;
    Check(config.is_valid && config.excluded_files.size() == 1 && row == 4 && CountIn(parts, {4}) == 0 && CountIn(parts, {3}) == 1 &&
              parts.All() == kRecordings,
          "the named file is out wherever its row is, and a name without a file does nothing: " + ErrorsOf(config));
    const auto all = Compile(Filtered({{"Keep", "seconds > 0"}}, "grown"));
    Check(config.row_filters.size() == 1 && config.row_filters[0].read == kRecordings + 1 && all.row_filters.size() == 1 &&
              all.row_filters[0].left_out == 0 && all.excluded_files.empty(),
          "a recording that cannot be used is no filter's doing, and not in its counts");
    Unregister("grown");
}

// The index gives a labels file's columns only while it is the file that was loaded.
void TestChangedLabels(const fs::path& root) {
    std::cout << "a labels file that was changed after it was loaded\n";
    const Entry entry = WriteVoices(root / "changed");
    std::ofstream list(root / "changed/list.csv", std::ios::binary);
    list << "file,label,speaker\n";
    for (size_t i = kRecordings; i-- > 0;)
        list << "takes/c" << (i < 10 ? "0" : "") << i << ".wav," << static_cast<char>('a' + i % kClasses) << ",ann\n";
    list.close();
    Register("changed", entry);
    const auto speaker = Compile(Filtered({{"Ann alone", "speaker = 'ann'"}}, "changed"));
    Check(!speaker.is_valid && speaker.excluded_files.empty() && Has(ErrorsOf(speaker), "[Ann alone]") && Has(ErrorsOf(speaker), "no column 'speaker'") &&
              Has(ErrorsOf(speaker), "select Apply"),
          "a filter on one of its columns says what to do: " + ErrorsOf(speaker));
    const auto loud = Compile(Filtered({{"Loud enough", "level_db >= -35"}}, "changed"));
    Check(loud.is_valid && loud.excluded_files.size() == 3, "one on what was measured works: " + ErrorsOf(loud));
    Unregister("changed");
}

void WriteBmp(const fs::path& path, int side, uint8_t shade) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    const auto le = [&out](uint32_t value, int bytes) {
        for (int b = 0; b < bytes; ++b) out.put(static_cast<char>(value >> (8 * b) & 0xFF));
    };
    const uint32_t row = static_cast<uint32_t>(side * 3 + 3) / 4 * 4;
    out << "BM";
    for (const uint32_t v : {54 + row * side, 0u, 54u, 40u, static_cast<uint32_t>(side), static_cast<uint32_t>(side)}) le(v, 4);
    le(1, 2);
    le(24, 2);
    for (int i = 0; i < 6; ++i) le(i == 1 ? row * side : 0, 4);
    for (uint32_t b = 0; b < row * side; ++b) out.put(static_cast<char>(shade + b % 7));
}

void TestPictures(const fs::path& root) {
    std::cout << "pictures\n";
    const fs::path folder = root / "pictures";
    for (int i = 0; i < 10; ++i)
        for (const char* name : {"cat", "dog"}) WriteBmp(folder / name / (std::to_string(i) + ".bmp"), i < 3 ? 8 : 16, static_cast<uint8_t>(20 + 9 * i));
    cyxwiz::DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = folder.string();
    entry.layout = 0;
    entry.num_images = 20;
    entry.num_classes = 2;
    entry.class_names = {"cat", "dog"};
    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.RegisterImageDataset("pets", entry);
    registry.RegisterArrowTable(cyxwiz::BuildImageIndex(cyxwiz::ListImageSet(entry), {}), cyxwiz::DataRegistry::ImageIndexName("pets"));

    const auto graph = [&](const std::string& condition) {
        Graph g;
        const int data = g.Add(T::DataInput, "Data Input", {{"file_category", "image"}, {"dataset_name", "pets"}, {"folder_path", folder.string()},
                                                            {"image_layout", "0"}, {"data_loaded", "true"}, {"configured", "true"}});
        const int filter = condition.empty() ? data : g.Add(T::FilterRows, "Keep", {{"condition", condition}});
        const int split = g.Add(T::DataSplit, "Split", {{"train_ratio", "0.6"}, {"val_ratio", "0.2"}, {"test_ratio", "0.2"}});
        const int loader = g.Add(T::DataLoader, "Loader", {{"batch_size", "4"}});
        const int resize = g.Add(T::Resize, "Resize", {{"width", "8"}, {"height", "8"}, {"mode", "exact"}});
        const int flat = g.Add(T::Flatten, "Flatten"), dense = g.Add(T::Dense, "Scores", {{"units", "2"}});
        const int loss = g.Add(T::CrossEntropyLoss, "Loss"), adam = g.Add(T::Adam, "Adam");
        if (filter != data) g.Link(data, filter);
        g.Link(filter, split);
        g.Link(split, loader);
        g.Link(loader, resize);
        g.Link(resize, flat);
        g.Link(flat, dense);
        g.Link(dense, loss);
        g.Link(loader, loss, 1, 1);
        g.Link(loss, adam);
        return g;
    };
    const auto plain = Compile(graph(""));
    Check(plain.is_valid && plain.image_split.known && plain.image_split.images == 20 && plain.excluded_files.empty(),
          "no filter: 20 pictures " + ErrorsOf(plain));
    const auto sized = Compile(graph("width >= 10 AND height >= 10"));
    const auto& parts = sized.image_split.parts;
    // The count itself, which also links it: it gives itself to the compiler.
    const auto counted = cyxwiz::CountImageSplit("pets", cyxwiz::AudioTrainingSplit(sized), sized.excluded_files);
    Check(sized.is_valid && sized.excluded_files.size() == 6 && sized.image_split.images == 14 && parts[0] + parts[1] + parts[2] == 14 &&
              counted.parts == parts,
          "the six small ones are in no part: " + std::to_string(parts[0]) + " train, " + std::to_string(parts[1]) + " validation, " +
              std::to_string(parts[2]) + " test " + ErrorsOf(sized));
    const auto named = Compile(graph(cyxwiz::LeaveOutCondition({cyxwiz::PathInsideFolder((folder / "dog" / "5.bmp").string(), folder.string())})));
    Check(named.is_valid && named.excluded_files.size() == 1 && fs::path(named.excluded_files[0]) == folder / "dog" / "5.bmp",
          "by its name inside the folder: " + (named.excluded_files.empty() ? ErrorsOf(named) : named.excluded_files[0]));
    registry.UnregisterImageDataset("pets");
    registry.UnregisterTabularDataset(cyxwiz::DataRegistry::ImageIndexName("pets"));
}

void TestSpokenDigits() {
    std::cout << "examples/datasets/spoken_digits\n";
    const fs::path folder = fs::path(__FILE__).parent_path().parent_path().parent_path() / "examples/datasets/spoken_digits";
    Entry entry;
    entry.folder_path = folder;
    entry.csv_path = folder / "utterances.csv";
    entry.labeled_subdirs = false;
    entry.target_sr = kRate;
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    cyxwiz::LoadAudioManifest(entry);
    Register("digits", entry);
    const auto config = Compile(Filtered({{"Filter", "\"level_db\" >= -35"}}, "digits", {{T::GlobalAvgPool, {}}, {T::Dense, {{"units", "10"}}}}));
    size_t theo = 0;
    for (const auto& file : config.excluded_files) theo += Has(file, "_theo_") ? 1 : 0;
    Check(config.is_valid && config.excluded_files.size() == 100 && theo == 100,
          "quieter than -35 dB: " + std::to_string(config.excluded_files.size()) + " recordings, " + std::to_string(theo) + " of theo " + ErrorsOf(config));
    if (config.is_valid) {
        const Parts parts = PartsOf(entry, config);
        Check(parts.All() == 300, "300 are left: " + std::to_string(parts.train.size()) + " train, " + std::to_string(parts.val.size()) +
                                      " validation, " + std::to_string(parts.test.size()) + " test");
    }

    // The level of every recording, before and after.
    cyxwiz::AudioPreprocessingConfig level;
    level.level = cyxwiz::AudioLevel{};
    double least[2] = {INFINITY, INFINITY}, most[2] = {-INFINITY, -INFINITY};
    size_t at_level = 0;
    for (size_t row = 0; row < entry.manifest->rows.size(); ++row) {
        const double before = 20.0 * std::log10(cyxwiz::HearClip(entry, {}, row).rms);
        const double after = 20.0 * std::log10(cyxwiz::HearClip(entry, level, row).rms);
        least[0] = std::min(least[0], before), most[0] = std::max(most[0], before);
        least[1] = std::min(least[1], after), most[1] = std::max(most[1], after);
        at_level += std::fabs(after + 23.0) < 0.05 ? 1 : 0;
    }
    std::printf("  the 400 levels: %.1f to %.1f dB before, %.1f to %.1f dB after; %zu at -23 dB, the others held by the peak limit\n",
                least[0], most[0], least[1], most[1], at_level);
    Check(most[1] < -22.9 && least[1] > -30.0 && least[0] < -45.0 && at_level == 396, "Even Out the Level brings them together");
    Unregister("digits");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_media_row_filter")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_media_filter_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    if (!cyxwiz::NodeMetadataRegistry::Instance().IsInitialized()) cyxwiz::NodeMetadataRegistry::Instance().Initialize();
    try {
        cyxwiz::SetProjectCacheRoot(root / "project");
        const Entry entry = WriteVoices(root / "voices");
        Register(kDataset, entry);
        TestWords();
        TestPlace();
        TestRecordings(entry);
        TestRefusals(entry);
        TestChangedSet(root);
        TestChangedLabels(root);
        TestPictures(root);
        TestSpokenDigits();
        Unregister(kDataset);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    cyxwiz::SetProjectCacheRoot("");
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::printf(failures == 0 ? "[PASS] row filters over files\n" : "[FAIL] %d check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
