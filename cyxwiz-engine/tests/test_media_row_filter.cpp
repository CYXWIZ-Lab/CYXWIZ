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
#include "../src/core/graph_run_identity.h"
#include "../src/core/heard_clip.h"
#include "../src/core/image_index.h"
#include "../src/core/image_split_counts.h"
#include "../src/core/leave_out.h"
#include "../src/core/media_row_filter.h"
#include "../src/core/media_row_filter_index.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/path_text.h"
#include "../src/core/pipeline_data_steps.h"
#include "../src/core/prepared_audio_set.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/recipe_presentation.h"
#include "../src/core/prepared_image_set.h"
#include "../src/core/sound_index.h"
#include "../src/core/training_checkpoint.h"
#include "../src/gui/loaders/data_loader.h"

#include <arrow/api.h>
#include <cyxwiz/portable_random.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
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

    // A picture that comes into the folder afterwards is in no index: no filter
    // has said anything of it, so a run with one does not take it in.
    const auto run = [&](cyxwiz::TrainingConfiguration config) {
        config.epochs = 1;
        config.checkpoint_dir = (root / "pictures_run").string();
        std::string error;
        cyxwiz::test::PinTrainingDevice();
        const auto executor = cyxwiz::ImageTrainingRecipe(entry).make(config, config.batch_size, error);
        if (!executor) return "not made: " + error;
        executor->Train(config.epochs, config.batch_size);
        const auto metrics = executor->GetMetrics();
        return metrics.terminal_status + " " + metrics.terminal_reason;
    };
    const std::string before = run(sized);
    WriteBmp(folder / "cat" / "late.bmp", 8, 99);
    const std::string filtered = run(Compile(graph("width >= 10 AND height >= 10"))), whole = run(plain);
    Check(before.starts_with("completed") && whole.starts_with("completed"), "the pictures train, also without a filter: " + before + " | " + whole);
    Check(filtered.starts_with("failed") && Has(filtered, "late.bmp") && Has(filtered, "select Apply"),
          "one that came later says what to do: " + filtered);
    registry.UnregisterImageDataset("pets");
    registry.UnregisterTabularDataset(cyxwiz::DataRegistry::ImageIndexName("pets"));
}

// The condition is the same words, but the labels file names other recordings
// for them: a run does not go on silently on other rows.
void TestResume(const fs::path& root) {
    std::cout << "a stopped run goes on\n";
    Entry entry = WriteVoices(root / "resumed");
    Register("resumed", entry);
    const Graph graph = Filtered({{"Ann alone", "speaker = 'ann'"}}, "resumed");
    const auto run = [&](int epochs, const fs::path& from) {
        auto config = Compile(graph);
        config.epochs = epochs;
        const auto now = cyxwiz::DataRegistry::Instance().CopyAudioDatasetEntry("resumed");
        return Train(cyxwiz::WithoutExcludedFiles(*now, "resumed", config), config, root / "resumed_run", [&](cyxwiz::TrainingExecutor& executor) {
                   Graph named = graph;
                   named.Node(1).parameters["folder_path"] = entry.folder_path.string();
                   auto identity = cyxwiz::GraphRunIdentity("{}", named.nodes, named.links, "");
                   identity.run_id = "filtered";
                   if (from.empty()) executor.SetRunFolder(root / "resumed_run/first");
                   else executor.SetResumeFrom(from);
                   executor.EnableResumeCheckpoints(identity, 100);
               }).metrics;
    };
    const auto first = run(1, {});
    const auto checkpoint = cyxwiz::FindRunCheckpoint(root / "resumed_run/first", cyxwiz::RunCheckpoint::LatestResume);
    Check(first.terminal_status == "completed" && checkpoint, "one epoch and its checkpoint " + first.terminal_reason);
    if (!checkpoint) return;
    const auto same = run(2, *checkpoint);
    Check(same.terminal_status == "completed", "on the same recordings it goes on " + same.terminal_reason);

    // The two speakers change places: as many recordings, and others.
    std::ofstream list(root / "resumed/list.csv", std::ios::binary);
    list << "file,label,speaker\n";
    for (size_t i = 0; i < kRecordings; ++i)
        list << "takes/c" << (i < 10 ? "0" : "") << i << ".wav," << static_cast<char>('a' + i % kClasses) << "," << (i % 2 ? "ann" : "bob") << "\n";
    list.close();
    cyxwiz::LoadAudioManifest(entry);
    Register("resumed", entry);
    const auto other = run(3, *checkpoint);
    Check(other.terminal_status == "failed" && Has(other.terminal_reason, "resume_failed") && Has(other.terminal_reason, "leave"),
          "on others it is refused: " + other.terminal_status + " " + other.terminal_reason);
    Unregister("resumed");
}

// A picture the labels file names twice is one file: what one of its rows does
// with it, the run does with both, and the counts say so.
void TestPictureListedTwice(const fs::path& root) {
    std::cout << "a picture in two rows\n";
    const fs::path folder = root / "twice";
    std::ofstream list;
    fs::create_directories(folder);
    list.open(folder / "labels.csv", std::ios::binary);
    list << "file,label\n";
    for (int i = 0; i < 12; ++i) {
        const std::string name = "p" + std::string(i < 10 ? "0" : "") + std::to_string(i) + ".bmp";
        WriteBmp(folder / name, 16, static_cast<uint8_t>(20 + 9 * i));
        list << name << "," << (i % 2 ? "cat" : "dog") << "\n";
    }
    list << "p01.bmp,dog\n";  // a cat above
    list.close();
    cyxwiz::DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = folder.string();
    entry.labels_csv = (folder / "labels.csv").string();
    entry.layout = 1;
    entry.num_images = 13;
    entry.num_classes = 2;
    entry.class_names = {"cat", "dog"};
    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.RegisterImageDataset("twice", entry);
    const auto listing = cyxwiz::ListImageSet(entry);
    registry.RegisterArrowTable(cyxwiz::BuildImageIndex(listing, {}), cyxwiz::DataRegistry::ImageIndexName("twice"));
    const auto answer = cyxwiz::FilterMediaRows("twice", {"label_name = 'dog'"});
    cyxwiz::TrainingConfiguration config;
    config.excluded_files = answer.left_out;
    const auto counted = cyxwiz::CountImageSplit("twice", cyxwiz::AudioTrainingSplit(config), config.excluded_files);
    const size_t trained = counted.parts[0] + counted.parts[1] + counted.parts[2];
    Check(answer.steps.size() == 1 && answer.steps[0].read == 13 && answer.steps[0].read - answer.steps[0].left_out == trained &&
              answer.left_out.size() == answer.steps[0].left_out,
          "the filter leaves " + std::to_string(answer.steps.empty() ? 0 : answer.steps[0].read - answer.steps[0].left_out) + " rows, the split has " +
              std::to_string(trained));
    registry.UnregisterImageDataset("twice");
}

// ---- Any condition over any index, against a slow and simple reference ----

// A cell of the reference: missing, a number, a text, or true / false.
struct Cell {
    enum class Kind { Missing, Number, Text, Truth } kind = Kind::Missing;
    double number = 0.0;
    std::string text{};
    bool truth = false;
};
struct Column {
    std::string name;
    Cell::Kind kind;
    std::vector<Cell> cells;
};

// Whether a row is kept, asked of one row at a time.
using Keeps = std::function<bool(size_t row)>;
struct Asked {
    std::string text;
    Keeps keeps;
};

std::string Quoted(const std::string& text, char quote) {
    std::string out(1, quote);
    for (const char c : text) out += c == quote ? std::string(2, c) : std::string(1, c);
    return out + quote;
}

class Conditions {
public:
    Conditions(const std::vector<Column>& columns, std::mt19937& random) : columns_(columns), random_(random) {}

    Asked Any(int depth) {
        if (depth == 0 || Draw(3) == 0) return Compared();
        Asked left = Any(depth - 1), right = Any(depth - 1);
        const bool both = Draw(2) == 0;
        // In brackets, so the text means what the reference does.
        return {"(" + left.text + (both ? " AND " : Draw(2) ? " OR " : " or ") + right.text + ")",
                [both, left = left.keeps, right = right.keeps](size_t row) { return both ? left(row) && right(row) : left(row) || right(row); }};
    }

private:
    size_t Draw(size_t below) { return static_cast<size_t>(cyxwiz::portable::Below(random_, below)); }

    std::string Name(const std::string& name) {
        const bool plain = name != "and" && name != "not" &&
                           std::all_of(name.begin(), name.end(), [](char c) { return c >= 'a' && c <= 'z'; });
        return plain && Draw(2) ? name : Quoted(name, '"');
    }

    // One of the column's own values, or one it may not have.
    Cell ValueFor(const Column& column) {
        for (int tries = 0; tries < 8; ++tries)
            if (const Cell& cell = column.cells[Draw(column.cells.size())]; cell.kind != Cell::Kind::Missing && Draw(4)) return cell;
        Cell other{column.kind};
        other.number = static_cast<double>(Draw(9)) - 4.5;
        other.text = Draw(2) ? "no such text" : "%";
        return other;
    }
    static std::string Literal(const Cell& cell) {
        if (cell.kind == Cell::Kind::Text) return Quoted(cell.text, '\'');
        if (cell.kind == Cell::Kind::Truth) return cell.truth ? "true" : "FALSE";
        char text[40];
        std::snprintf(text, sizeof(text), "%.17g", cell.number);
        return text;
    }

    Asked Compared() {
        const Column& column = columns_[Draw(columns_.size())];
        const std::string name = Name(column.name);
        const auto& cells = column.cells;
        const bool text = column.kind == Cell::Kind::Text, truth = column.kind == Cell::Kind::Truth;
        const size_t what = Draw(6);
        if (what == 0) {
            const bool empty = Draw(2) == 0;
            return {name + (empty ? " IS EMPTY" : " is not empty"), [&cells, empty](size_t row) {
                        const Cell& cell = cells[row];
                        return (cell.kind == Cell::Kind::Missing || (cell.kind == Cell::Kind::Text && cell.text.empty())) == empty;
                    }};
        }
        if (what == 1 && !truth) {
            const bool in = Draw(2) == 0;
            std::vector<Cell> listed(1 + Draw(4));
            std::string words;
            for (Cell& cell : listed) {
                cell = ValueFor(column);
                if (!std::isfinite(cell.number)) cell.number = 0.0;
                words += (words.empty() ? "(" : ", ") + Literal(cell);
            }
            return {name + (in ? " IN " : " NOT IN ") + words + ")", [&cells, in, listed](size_t row) {
                        const Cell& cell = cells[row];
                        if (cell.kind == Cell::Kind::Missing) return false;
                        return std::any_of(listed.begin(), listed.end(), [&](const Cell& one) {
                                   return cell.kind == Cell::Kind::Text ? one.text == cell.text : one.number == cell.number;
                               }) == in;
                    }};
        }
        Cell value = ValueFor(column);
        if (!std::isfinite(value.number)) value.number = 1.0;
        static constexpr const char* kOps[] = {"=", "!=", "<>", "==", "<", "<=", ">", ">="};
        const size_t op = Draw(text || truth ? 4 : 8);
        return {name + (Draw(2) ? " " : "") + kOps[op] + (Draw(2) ? " " : "") + Literal(value), [&cells, op, value](size_t row) {
                    const Cell& cell = cells[row];
                    if (cell.kind == Cell::Kind::Missing) return false;
                    const double order = cell.kind == Cell::Kind::Text    ? cell.text.compare(value.text)
                                         : cell.kind == Cell::Kind::Truth ? cell.truth - value.truth
                                         : cell.number < value.number     ? -1.0
                                                                          : cell.number > value.number;
                    switch (op) {
                        case 0: case 3: return order == 0.0;
                        case 1: case 2: return order != 0.0;
                        case 4: return order < 0.0;
                        case 5: return order <= 0.0;
                        case 6: return order > 0.0;
                        default: return order >= 0.0;
                    }
                }};
    }

    const std::vector<Column>& columns_;
    std::mt19937& random_;
};

template <typename Builder, typename Add>
std::shared_ptr<arrow::Array> Built(const Column& column, Add&& add) {
    Builder builder;
    for (const Cell& cell : column.cells) {
        const arrow::Status status = cell.kind == Cell::Kind::Missing ? builder.AppendNull() : add(builder, cell);
        if (!status.ok()) throw std::runtime_error(status.ToString());
    }
    return builder.Finish().ValueOrDie();
}

// Every rule of the condition's language, on tables a labels file can give.
void TestAgainstReference() {
    std::cout << "any condition, against each row asked alone\n";
    std::mt19937 random(20261231);
    const auto draw = [&](size_t below) { return static_cast<size_t>(cyxwiz::portable::Below(random, below)); };
    const std::vector<std::string> texts = {"",      "ann",   "Ann",    "it's",         "a, b",     "100 %", "%",       "_",
                                            "a\nb",  "a\r\n", "\xE7\x8A\xAC", "\xE3\x81\x82\xE3\x81\x84", "\"quoted\"", "12",    "012",     " ann ",
                                            "NULL",  "nan",   "--",     "'",            "/* x */",  "a;b",   "\\",      "true"};
    const std::vector<std::string> names = {"who",       "in",     "and",      "Spoken by", "say \"it\"", "\xE5\x90\x8D\xE5\x89\x8D", "a.b",
                                            "it's",      "select", "100 %",    "not"};
    auto& registry = cyxwiz::DataRegistry::Instance();
    const std::string folder = "D:\\some, folder's\\of 100 %";
    size_t asked = 0, wrong = 0, everything = 0, nothing = 0;
    for (int table = 0; table < 40; ++table) {
        const size_t rows = 1 + draw(60);
        Entry entry;
        entry.folder_path = cyxwiz::PathFromText(folder);
        auto manifest = std::make_shared<cyxwiz::AudioManifest>();
        manifest->rows.resize(rows);
        std::vector<Column> columns;
        columns.push_back({"path", Cell::Kind::Text, {}});
        for (size_t row = 0; row < rows; ++row) {
            Cell path{Cell::Kind::Text};
            path.text = texts[1 + draw(texts.size() - 1)] + "/" + std::to_string(row) + ".wav";
            std::replace(path.text.begin(), path.text.end(), '\\', '_');
            manifest->rows[row].path = path.text;
            if (draw(8) == 0) manifest->rows[row].unusable = "it cannot be read";
            columns[0].cells.push_back(std::move(path));
        }
        std::vector<std::shared_ptr<arrow::Field>> fields;
        std::vector<std::shared_ptr<arrow::Array>> arrays;
        {
            Column listed = columns[0];
            for (Cell& cell : listed.cells) cell.text = folder + "/" + cell.text;
            fields.push_back(arrow::field("path", arrow::utf8()));
            arrays.push_back(Built<arrow::StringBuilder>(listed, [](auto& b, const Cell& c) { return b.Append(c.text); }));
        }
        const size_t first_name = draw(names.size());
        for (size_t c = 0; c < 6; ++c) {
            Column column{names[(first_name + c) % names.size()], c < 2 ? Cell::Kind::Text : c < 5 ? Cell::Kind::Number : Cell::Kind::Truth, {}};
            for (size_t row = 0; row < rows; ++row) {
                Cell cell{column.kind};
                if (draw(6) == 0) cell.kind = Cell::Kind::Missing;
                cell.text = texts[draw(texts.size())];
                cell.number = c == 2 ? static_cast<double>(draw(7)) - 3.0 : static_cast<double>(draw(9)) * 0.25 - 1.0;
                if (c == 4 && draw(5) == 0) cell.number = draw(2) ? INFINITY : -INFINITY;
                if (c >= 3 && draw(6) == 0) cell.number = std::nan("");
                cell.truth = draw(2) == 0;
                column.cells.push_back(cell);
            }
            fields.push_back(arrow::field(column.name, c < 2 ? arrow::utf8() : c == 2 ? arrow::int64() : c == 3 ? arrow::float32()
                                                                              : c == 4 ? arrow::float64() : arrow::boolean()));
            arrays.push_back(c < 2    ? Built<arrow::StringBuilder>(column, [](auto& b, const Cell& v) { return b.Append(v.text); })
                             : c == 2 ? Built<arrow::Int64Builder>(column, [](auto& b, const Cell& v) { return b.Append(static_cast<int64_t>(v.number)); })
                             : c == 3 ? Built<arrow::FloatBuilder>(column, [](auto& b, const Cell& v) { return b.Append(static_cast<float>(v.number)); })
                             : c == 4 ? Built<arrow::DoubleBuilder>(column, [](auto& b, const Cell& v) { return b.Append(v.number); })
                                      : Built<arrow::BooleanBuilder>(column, [](auto& b, const Cell& v) { return b.Append(v.truth); }));
            for (Cell& cell : column.cells)
                if (cell.kind == Cell::Kind::Number && std::isnan(cell.number)) cell.kind = Cell::Kind::Missing;  // as training counts it
            columns.push_back(std::move(column));
        }
        entry.manifest = manifest;
        registry.RegisterAudioDataset("any", entry);
        registry.RegisterArrowTable(arrow::Table::Make(arrow::schema(fields), arrays), cyxwiz::DataRegistry::ImageIndexName("any"));

        Conditions conditions(columns, random);
        for (int graph = 0; graph < 25; ++graph) {
            std::vector<Asked> filters(1 + draw(3));
            std::vector<std::string> words;
            for (Asked& filter : filters) {
                filter = conditions.Any(static_cast<int>(draw(4)));
                words.push_back(filter.text);
            }
            // The reference: row by row, filter by filter.
            std::vector<size_t> read(filters.size(), 0), out(filters.size(), 0);
            std::vector<std::string> left;
            for (size_t row = 0; row < rows; ++row) {
                if (!manifest->rows[row].Usable()) continue;
                for (size_t f = 0; f < filters.size(); ++f) {
                    ++read[f];
                    if (filters[f].keeps(row)) continue;
                    ++out[f];
                    left.push_back(columns[0].cells[row].text);
                    break;
                }
            }
            const auto answer = cyxwiz::FilterMediaRows("any", words);
            bool same = answer.no_index.empty() && answer.steps.size() == filters.size() && answer.left_out == left;
            for (size_t f = 0; same && f < filters.size(); ++f)
                same = answer.steps[f].error.empty() && answer.steps[f].read == read[f] && answer.steps[f].left_out == out[f];
            ++asked;
            everything += left.empty() ? 1 : 0;
            nothing += out.back() == read.back() ? 1 : 0;
            if (!same && ++wrong <= 3) {
                std::string all = answer.no_index;
                for (size_t f = 0; f < words.size(); ++f) all += "\n      " + words[f] + (f < answer.steps.size() ? "  " + answer.steps[f].error : "");
                Check(false, "table " + std::to_string(table) + ": " + std::to_string(answer.left_out.size()) + " left out, " +
                                 std::to_string(left.size()) + " by the reference" + all);
            }
        }
    }
    Unregister("any");
    Check(wrong == 0 && everything > 20 && nothing > 20,
          std::to_string(asked) + " graphs of one to three filters: " + std::to_string(everything) + " keep everything, " +
              std::to_string(nothing) + " nothing, " + std::to_string(wrong) + " differ");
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
        TestPictureListedTwice(root);
        TestResume(root);
        TestAgainstReference();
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
