// A graph on a table with a Sound column reads the batches it read before its
// sounds were read by a pin: the rows of each batch, every text, speaker, count
// of frames and sound of the committed speech and matching-pairs examples, and of
// a file of one's own, are the recorded ones, for Train (two epochs), Validation
// and Test, with similar lengths together and without (TOFIX222). The values are
// kept as hashes:
//
//   whole numbers   which rows, texts, speakers, durations, lengths, shapes and
//                   pins' names: the same on every computer
//   decimal ones    the sound, its pitch and where there is one: the last bits
//                   are the computer's own (its processor picks the library's
//                   kernels), so they are kept per computer, known by what its
//                   ArrayFire makes of one fixed signal. On another one this is
//                   said and the values are held by the PyTorch tests instead
//                   (test_tiny_tts_example, test_recordings_batcher).
//
//   test_sound_batches_recorded            the checks
//   test_sound_batches_recorded --record   prints this computer's rows of kRecorded
//   test_sound_batches_recorded --time     how long tiny_tts's preparation and an
//                                          epoch of batches take, the first time
//                                          and with the prepared sounds kept

#include "media_set_test_util.h"
#include "oracle/training_oracle_test.h"
#include "table_file_test_util.h"

#include "../src/core/graph_compiler.h"
#include "../src/core/graph_document.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/run_pins.h"
#include "../src/core/training_checkpoint.h"
#include "../src/gui/loaders/data_loader.h"

#include <arrayfire.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef CYXWIZ_SOURCE_ROOT
#error "CYXWIZ_SOURCE_ROOT must name the repository root"
#endif

namespace fs = std::filesystem;
using Parameters = std::vector<std::pair<std::string, std::string>>;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "[PASS]" : "[FAIL]", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

const fs::path kRoot = CYXWIZ_SOURCE_ROOT;
const fs::path kTinySpeech = kRoot / "examples" / "datasets" / "tiny_speech";
fs::path work;  // this run's own folder

// --- The sets -------------------------------------------------------------

struct Recording {
    std::string file, text, speaker, durations;
};

std::vector<Recording> TinySpeech(size_t most) {
    std::ifstream in(kTinySpeech / "utterances.csv", std::ios::binary);
    std::string line;
    std::getline(in, line);  // the header
    std::vector<Recording> rows;
    while (rows.size() < most && std::getline(in, line)) {
        std::istringstream cells(line);
        Recording row;
        std::getline(cells, row.file, ',');
        std::getline(cells, row.text, ',');
        std::getline(cells, row.speaker, ',');
        std::getline(cells, row.durations, ',');
        while (!row.durations.empty() && row.durations.back() == '\r') row.durations.pop_back();
        rows.push_back(std::move(row));
    }
    return rows;
}

void CopySounds(const std::vector<Recording>& rows, const fs::path& folder) {
    for (const Recording& row : rows) {
        fs::create_directories((folder / row.file).parent_path());
        fs::copy_file(kTinySpeech / row.file, folder / row.file, fs::copy_options::overwrite_existing);
    }
}

// real_voice's settings on a small set: recordings and texts alone.
fs::path TextsAlone() {
    const fs::path folder = work / "texts_alone";
    const auto rows = TinySpeech(60);
    CopySounds(rows, folder);
    std::ofstream out(folder / "utterances.csv", std::ios::binary);
    out << "file,text\n";
    for (const Recording& row : rows) out << row.file << ',' << row.text << '\n';
    return folder / "utterances.csv";
}

// A file of one's own: capitals that are kept, durations in milliseconds and a
// column whose rows stay in one part of the split.
fs::path OwnFile() {
    const fs::path folder = work / "own_file";
    const auto rows = TinySpeech(96);
    CopySounds(rows, folder);
    std::ofstream out(folder / "recordings.csv", std::ios::binary);
    out << "session|said|who|sound|milliseconds\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        std::string text = rows[i].text, lengths;
        text[0] = static_cast<char>(text[0] - 'a' + 'A');
        std::istringstream numbers(rows[i].durations);
        for (int frames = 0; numbers >> frames;) lengths += (lengths.empty() ? "" : " ") + std::to_string(frames * 16);
        out << 's' << i / 4 << '|' << text << '|' << rows[i].speaker << '|' << rows[i].file << '|' << lengths << '\n';
    }
    return folder / "recordings.csv";
}

// --- The graphs -----------------------------------------------------------

struct Case {
    std::string name;
    std::string graph;               // under examples/cyxgraph
    std::function<fs::path()> file;  // in place of the graph's own; empty: that one
    Parameters data;                 // of the Data Input, over the graph's
    std::string pins;                // of the Data Loader, where the columns have other names
};

const std::vector<Case>& Cases() {
    static const std::vector<Case> cases = {
        {"tiny_tts", "speech/tiny_tts.cyxgraph", {}, {}, {}},
        {"tiny_tts_pitch", "speech/tiny_tts_pitch.cyxgraph", {}, {}, {}},
        {"matching_pairs_softmax", "matching_pairs/matching_pairs_softmax.cyxgraph", {}, {}, {}},
        {"matching_pairs_sigmoid", "matching_pairs/matching_pairs_sigmoid.cyxgraph", {}, {}, {}},
        {"real_voice on a small set", "speech/real_voice.cyxgraph", TextsAlone, {}, {}},
        {"a file of one's own",
         "speech/tiny_tts_pitch.cyxgraph",
         OwnFile,
         {{"delimiter", "|"},
          {"column_types", R"({"sound":"sound","said":"text","who":"category","milliseconds":"number_list"})"},
          {"column_roles", R"({"session":"group"})"},
          {"column_reading", R"({"sound":{"sample_rate":"8000"},"said":{"lower_case":"false"},"milliseconds":{"counted_in":"milliseconds"}})"}},
         "text: text(said); speaker: category(who); audio: sound(sound); durations: number_list(milliseconds) as=int32"},
    };
    return cases;
}

using Batches = std::shared_ptr<cyxwiz::PinsBatcher>;

// The graph's batches as its run reads them.
Batches Open(const Case& of, bool similar_lengths) {
    std::ifstream in(kRoot / "examples" / "cyxgraph" / of.graph, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    cyxwiz::GraphDocument graph;
    std::string error;
    if (!cyxwiz::ParseGraphDocument(text.str(), graph, error)) throw std::runtime_error(of.name + " does not load: " + error);
    std::shared_ptr<arrow::Table> table;
    for (auto& node : graph.nodes) {
        if (node.type == gui::NodeType::DataLoader) {
            node.parameters["similar_lengths"] = similar_lengths ? "true" : "false";
            if (!of.pins.empty()) node.parameters["pins"] = of.pins;
        }
        if (node.type != gui::NodeType::DataInput) continue;
        for (const auto& [key, value] : of.data) node.parameters[key] = value;
        if (of.file) node.parameters["file_path"] = cyxwiz::PathText(of.file());
        table = cyxwiz::test::LoadTableOf(node, kRoot);
    }
    const auto config = cyxwiz::GraphCompiler{}.Compile(graph.nodes, graph.links, false);
    if (!config.is_valid) throw std::runtime_error(of.name + " does not compile: " + config.error_message);
    std::shared_ptr<const cyxwiz::LabelPolicy> labels;  // none is learned
    return cyxwiz::MakePinsBatcher(config, table, "", config.batch_size, labels);
}

// --- The passes -----------------------------------------------------------

constexpr size_t kPasses = 4;
constexpr std::array<const char*, kPasses> kPassNames = {"Train, epoch 1", "Train, epoch 2", "Validation", "Test"};

struct Hashes {
    std::array<uint64_t, kPasses> whole{}, decimal{};
};

void Add(uint64_t& hash, const void* data, size_t bytes) {
    const auto* at = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i) hash = (hash ^ at[i]) * 1099511628211ull;
}

void Add(const cyxwiz::Tensor& values, uint64_t& whole, uint64_t& decimal) {
    if (!cyxwiz::TensorHasValues(values)) return;
    for (const size_t size : values.Shape()) {
        const auto wide = static_cast<uint64_t>(size);
        Add(whole, &wide, sizeof wide);
    }
    switch (values.GetDataType()) {
        case cyxwiz::DataType::Float32: Add(decimal, values.ReadData<float>(), values.NumElements() * sizeof(float)); break;
        case cyxwiz::DataType::Int32: Add(whole, values.ReadData<int32_t>(), values.NumElements() * sizeof(int32_t)); break;
        case cyxwiz::DataType::Int64: Add(whole, values.ReadData<int64_t>(), values.NumElements() * sizeof(int64_t)); break;
        default: throw std::runtime_error("a part of another type of number");
    }
}

// Epoch 2 is read before epoch 1: neither depends on what was read before.
Hashes Read(cyxwiz::PinsBatcher& batcher) {
    Hashes hashes;
    batcher.PrepareData();
    batcher.PrepareFittedSteps({}, true);
    for (const size_t pass : {size_t{1}, size_t{0}, size_t{2}, size_t{3}}) {
        uint64_t whole = 1469598103934665603ull, decimal = whole;
        if (pass < 2) {
            batcher.SetPhase(cyxwiz::BatcherPhase::Train);
            batcher.BeginEpoch(cyxwiz::TrainingEpochSeed(7, static_cast<int>(pass) + 1));
        } else {
            batcher.SetPhase(pass == 2 ? cyxwiz::BatcherPhase::Val : cyxwiz::BatcherPhase::Test);
            batcher.Reset();
        }
        size_t batches = 0;
        for (; !batcher.IsEpochComplete(); ++batches) {
            const cyxwiz::Batch batch = batcher.GetNextBatch();
            if (!batch.IsValid()) break;
            Add(whole, batch.row_ids.data(), batch.row_ids.size() * sizeof(int64_t));
            for (const auto& field : batch.fields) {
                Add(whole, field.name.data(), field.name.size());
                Add(field.values, whole, decimal);
                Add(field.lengths, whole, decimal);
            }
        }
        if (batches == 0) throw std::runtime_error(std::string(kPassNames[pass]) + " has no batch");
        hashes.whole[pass] = whole;
        hashes.decimal[pass] = decimal;
    }
    return hashes;
}

// What this computer's ArrayFire makes of one signal: a spectrum, a matrix
// product, a logarithm and a mean, as the features are made.
uint64_t ComputersOwn() {
    std::vector<float> signal(64 * 256);
    uint32_t state = 7;
    for (float& value : signal) value = static_cast<float>((state = state * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1.0f;
    std::vector<float> weights(40 * 129);
    for (float& value : weights) value = static_cast<float>((state = state * 1664525u + 1013904223u) >> 8) / 16777216.0f;
    const af::array frames(256, 64, signal.data());
    const af::array power = af::pow(af::abs(af::fftR2C<1>(frames, af::dim4(256))), 2.0);
    const af::array bands = af::log(af::matmul(af::array(40, 129, weights.data()), power) + 1e-5f);
    const af::array made = af::join(1, bands, bands - af::tile(af::mean(bands, 1), 1, 64));
    std::vector<float> host(static_cast<size_t>(made.elements()));
    made.host(host.data());
    uint64_t hash = 1469598103934665603ull;
    Add(hash, host.data(), host.size() * sizeof(float));
    return hash;
}

// --- What was recorded ----------------------------------------------------

struct Recorded {
    const char* name;
    bool similar_lengths;
    std::array<uint64_t, kPasses> whole;
};
const std::vector<Recorded> kRecorded = {
    {"tiny_tts", false, {0xb24bf6b0bec07053ull, 0x53aed31bcad4e271ull, 0xb6f05db5624c261bull, 0x979502a2b749078aull}},
    {"tiny_tts", true, {0x77eff9bd89a5a7abull, 0x5886a08a119e9b03ull, 0xb6f05db5624c261bull, 0x979502a2b749078aull}},
    {"tiny_tts_pitch", false, {0x1b5829f4b6a60e9full, 0x4e3d8b5e47a13e97ull, 0x9c2f91b8359910b7ull, 0x7717d12ee903090cull}},
    {"tiny_tts_pitch", true, {0x51ce3dee880ba07dull, 0x2bfc29f257191261ull, 0x9c2f91b8359910b7ull, 0x7717d12ee903090cull}},
    {"matching_pairs_softmax", false, {0x21661f5699ca9d55ull, 0x7701867577545d57ull, 0xbed5889321057bb6ull, 0x4e83b35e0b7db64full}},
    {"matching_pairs_softmax", true, {0xdeb1bf137cdcd9a5ull, 0xf311b0ab43d51632ull, 0xbed5889321057bb6ull, 0x4e83b35e0b7db64full}},
    {"matching_pairs_sigmoid", false, {0x21661f5699ca9d55ull, 0x7701867577545d57ull, 0xbed5889321057bb6ull, 0x4e83b35e0b7db64full}},
    {"matching_pairs_sigmoid", true, {0xdeb1bf137cdcd9a5ull, 0xf311b0ab43d51632ull, 0xbed5889321057bb6ull, 0x4e83b35e0b7db64full}},
    {"real_voice on a small set", false, {0x5f08ed1cad68bc12ull, 0xccf23d3898ba438bull, 0xf9957efb41640d8cull, 0xf372d5e793cb5daeull}},
    {"real_voice on a small set", true, {0xa4720eeb1b3daedaull, 0x1a601a89139d0d6bull, 0xf9957efb41640d8cull, 0xf372d5e793cb5daeull}},
    {"a file of one's own", false, {0x29bb424ef347d637ull, 0x8196e1ebc3255dd5ull, 0x3bfc1f21eb205df2ull, 0x00966cb370434628ull}},
    {"a file of one's own", true, {0x110ce194067a4345ull, 0x27a8cda3f128e1abull, 0x3bfc1f21eb205df2ull, 0x00966cb370434628ull}},
};

struct RecordedDecimals {
    uint64_t computer;
    const char* name;
    bool similar_lengths;
    std::array<uint64_t, kPasses> decimal;
};
const std::vector<RecordedDecimals> kRecordedDecimals = {
    {0x93137265c533bc39ull, "tiny_tts", false, {0x8759fa07440342c5ull, 0xc488e774295f6c71ull, 0xc02f7556c29ec3c9ull, 0xe0db7dbaaa9b0deeull}},
    {0x93137265c533bc39ull, "tiny_tts", true, {0xfae2d4d2c11a4061ull, 0x228eca97b1cf4211ull, 0xc02f7556c29ec3c9ull, 0xe0db7dbaaa9b0deeull}},
    {0x93137265c533bc39ull, "tiny_tts_pitch", false, {0xb17cb1c76ea9f16bull, 0x755b17dc18e9ac97ull, 0xb1ca5aede0899a48ull, 0x32174eab5b48a1c2ull}},
    {0x93137265c533bc39ull, "tiny_tts_pitch", true, {0x88e88db18eba831full, 0x05bafe0717b15a5bull, 0xb1ca5aede0899a48ull, 0x32174eab5b48a1c2ull}},
    {0x93137265c533bc39ull, "matching_pairs_softmax", false, {0x0169bfeccc3adbc5ull, 0x65fed84e8dfaabf1ull, 0x22d906c487fd6ac9ull, 0xbdf4c876c759e96eull}},
    {0x93137265c533bc39ull, "matching_pairs_softmax", true, {0x9a93349722491c6dull, 0x2a8bd2e28436e79dull, 0x22d906c487fd6ac9ull, 0xbdf4c876c759e96eull}},
    {0x93137265c533bc39ull, "matching_pairs_sigmoid", false, {0x0169bfeccc3adbc5ull, 0x65fed84e8dfaabf1ull, 0x22d906c487fd6ac9ull, 0xbdf4c876c759e96eull}},
    {0x93137265c533bc39ull, "matching_pairs_sigmoid", true, {0x9a93349722491c6dull, 0x2a8bd2e28436e79dull, 0x22d906c487fd6ac9ull, 0xbdf4c876c759e96eull}},
    {0x93137265c533bc39ull, "real_voice on a small set", false, {0xa3fe29b5fd0a8669ull, 0x2130be8b4d8c77d5ull, 0x4f860a83ff4d3059ull, 0xfb9c177d2b758287ull}},
    {0x93137265c533bc39ull, "real_voice on a small set", true, {0x1940835108989b81ull, 0xc0a135e212c80be1ull, 0x4f860a83ff4d3059ull, 0xfb9c177d2b758287ull}},
    {0x93137265c533bc39ull, "a file of one's own", false, {0x177027031b438bc7ull, 0xefd049bc7df004e7ull, 0x85226187a02d1d48ull, 0x0d7d02cba56045d3ull}},
    {0x93137265c533bc39ull, "a file of one's own", true, {0xae8b3385d1ebf3ebull, 0x119a71606a997813ull, 0x85226187a02d1d48ull, 0x0d7d02cba56045d3ull}},
};

void TestRecorded() {
    const uint64_t computer = ComputersOwn();
    const bool known = std::any_of(kRecordedDecimals.begin(), kRecordedDecimals.end(), [&](const auto& of) { return of.computer == computer; });
    if (!known)
        std::printf("  this computer's arithmetic (%016llx) has no recorded decimal values: whole numbers are compared alone\n",
                    static_cast<unsigned long long>(computer));
    for (const Case& of : Cases()) {
        for (const bool similar : {false, true}) {
            const std::string what = of.name + (similar ? ", similar lengths together" : "");
            const Hashes hashes = Read(*Open(of, similar));
            const auto whole = std::find_if(kRecorded.begin(), kRecorded.end(), [&](const auto& r) { return r.name == of.name && r.similar_lengths == similar; });
            const auto decimal = std::find_if(kRecordedDecimals.begin(), kRecordedDecimals.end(), [&](const auto& r) {
                return r.computer == computer && r.name == of.name && r.similar_lengths == similar;
            });
            Check(whole != kRecorded.end(), what + ": its batches are recorded");
            for (size_t pass = 0; pass < kPasses; ++pass) {
                if (whole != kRecorded.end())
                    Check(hashes.whole[pass] == whole->whole[pass], what + ", " + kPassNames[pass] + ": the recorded rows, texts, speakers and lengths");
                if (decimal != kRecordedDecimals.end())
                    Check(hashes.decimal[pass] == decimal->decimal[pass], what + ", " + kPassNames[pass] + ": the recorded sounds, to the last bit");
            }
        }
    }
}

void Record() {
    const uint64_t computer = ComputersOwn();
    const auto row = [](const std::array<uint64_t, kPasses>& of) {
        std::string text;
        for (const uint64_t hash : of) {
            char hex[32];
            std::snprintf(hex, sizeof hex, "%s0x%016llxull", text.empty() ? "" : ", ", static_cast<unsigned long long>(hash));
            text += hex;
        }
        return text;
    };
    // Each row at once: a case that stops loses no other one's.
    for (const Case& of : Cases())
        for (const bool similar : {false, true}) {
            const Hashes hashes = Read(*Open(of, similar)), again = Read(*Open(of, similar));
            Check(hashes.whole == again.whole && hashes.decimal == again.decimal, of.name + ": twice the same");
            const std::string start = "\"" + of.name + "\", " + (similar ? "true" : "false");
            char computers[32];
            std::snprintf(computers, sizeof computers, "0x%016llxull", static_cast<unsigned long long>(computer));
            std::printf("WHOLE    {%s, {%s}},\n", start.c_str(), row(hashes.whole).c_str());
            std::printf("DECIMAL    {%s, %s, {%s}},\n", computers, start.c_str(), row(hashes.decimal).c_str());
            std::fflush(stdout);
        }
}

void Time() {
    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };
    const Case& of = Cases()[1];
    for (const char* when : {"first", "again", "again", "again"}) {
        const auto start = Clock::now();
        const Batches batcher = Open(of, false);
        const double opened = since(start);
        const auto preparing = Clock::now();
        batcher->PrepareData();
        batcher->PrepareFittedSteps({}, true);
        const double prepared = since(preparing);
        const auto reading = Clock::now();
        batcher->SetPhase(cyxwiz::BatcherPhase::Train);
        batcher->BeginEpoch(7);
        size_t batches = 0;
        for (; !batcher->IsEpochComplete(); ++batches) (void)batcher->GetNextBatch();
        af::sync();
        std::printf("TIME %s, %s: read and compiled %.0f ms, prepared %.0f ms, %zu batches %.1f ms\n", of.name.c_str(), when, opened, prepared,
                    batches, since(reading));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_sound_batches_recorded")) return 1;
    const std::string asked = argc > 1 ? argv[1] : "";
    work = fs::temp_directory_path() / ("cyxwiz_sound_batches_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(work);
    cyxwiz::SetProjectCacheRoot(work / "project");  // the sounds are prepared here, not taken from an earlier run
    (void)cyxwiz::loaders::All();                   // the loaders install the compiler's dataset hooks
    try {
        if (asked == "--record") Record();
        else if (asked == "--time") Time();
        else TestRecorded();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(work, ignored);
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
