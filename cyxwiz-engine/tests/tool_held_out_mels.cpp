// Writes the Mels a trained speech model makes for its held-out recordings,
// beside the recordings' own (TOFIX251 251.20b): from each recording's own
// durations and pitch, as Evaluate and Run Test read them, so two runs of the
// same recordings compare frame by frame. Speak needs a pitch head; this does
// not.
//
//   tool_held_out_mels <run or checkpoint folder> <output folder>
//       [--project folder]     its cache/audio holds the prepared recordings
//       [--part test|val]      test unless given
//       [--rows N]             the first N recordings of the part
//
// The table named in the run's graph is read again (a relative path from
// the working directory). In the output folder: row<N>_made.npy and
// row<N>_recorded.npy (float32 [frames, bins], Normalize undone), and
// recordings.csv (row, recording, frames, the row's Mel loss, text). Printed: the Mel
// loss as the run counts it, and the bin-to-bin detail of both in the low (0 to
// 5/8) and the high bins (from 11/16; of 80 bins 0-50 and 55-80).
// CYXWIZ_TEST_ARRAYFIRE_BACKEND picks the device (cpu unless given).

#include "held_out_mels.h"
#include "oracle/training_oracle_test.h"
#include "table_file_test_util.h"

#include "../src/core/data_types.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/graph_document.h"
#include "../src/core/model_builder.h"
#include "../src/core/path_text.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/speak_plan.h"
#include "../src/core/training_checkpoint.h"
#include "../src/gui/loaders/data_loader.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace held_out = cyxwiz::test::held_out;

namespace {

struct Request {
    fs::path run, output, project;
    cyxwiz::BatcherPhase part = cyxwiz::BatcherPhase::Test;
    size_t rows = static_cast<size_t>(-1);
};

std::optional<Request> Read(int argc, char** argv) {
    Request request;
    std::vector<std::string> folders;
    for (int i = 1; i < argc; ++i) {
        const std::string word = argv[i];
        if (word.rfind("--", 0) != 0) {
            folders.push_back(word);
            continue;
        }
        if (++i >= argc) return std::nullopt;
        const std::string value = argv[i];
        if (word == "--project") request.project = value;
        else if (word == "--rows") request.rows = std::stoul(value);
        else if (word == "--part" && value == "val") request.part = cyxwiz::BatcherPhase::Val;
        else if (word != "--part" || value != "test") return std::nullopt;
    }
    if (folders.size() != 2 || request.rows == 0) return std::nullopt;
    request.run = folders[0];
    request.output = folders[1];
    return request;
}

// Which of the graph's losses reads the Mel it makes: the one on the audio that
// does not only train an aligner; of several, the one Mel to Audio hears.
size_t MelLoss(const cyxwiz::TrainingConfiguration& config) {
    const auto outputs = cyxwiz::TrainedMelOutputs(config);  // of the losses on the audio, in order
    std::vector<size_t> found;
    size_t next = 0;
    for (size_t i = 0; i < config.losses.size(); ++i) {
        if (config.losses[i].target_part != cyxwiz::kSpeechAudioField) continue;
        const auto& output = outputs.at(next++);
        const bool heard = config.mel_to_audio.empty() || config.mel_to_audio.front().from_pin_id == output.pin_id;
        if (!output.aligner_prior && heard) found.push_back(i);
    }
    if (found.size() != 1)
        throw std::runtime_error(std::to_string(found.size()) +
                                 " losses compare the Mel the model makes with the recordings, not one: Mel to Audio "
                                 "says which of several to read");
    return found.front();
}

// NumPy's file, version 1.0.
void WriteNpy(const fs::path& path, const std::vector<float>& values, size_t rows, size_t columns) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
                         std::to_string(columns) + "), }";
    header.append(63 - (10 + header.size()) % 64, ' ');
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    out.write("\x93NUMPY\x01\x00", 8);
    out.put(static_cast<char>(header.size() & 0xFF)).put(static_cast<char>(header.size() >> 8));
    out << header;
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!out) throw std::runtime_error("cannot write " + cyxwiz::PathText(path));
}

void Run(const Request& request) {
    std::string error;
    const auto checkpoint = cyxwiz::OpenChosenCheckpoint(request.run, error);
    if (!checkpoint) throw std::runtime_error(error);
    cyxwiz::GraphDocument graph;
    if (!cyxwiz::ParseGraphDocument(checkpoint->Identity().graph_json, graph, error))
        throw std::runtime_error(error);
    std::shared_ptr<arrow::Table> table;
    for (auto& node : graph.nodes)
        if (node.type == gui::NodeType::DataInput) table = cyxwiz::test::LoadTableOf(node);
    if (!table) throw std::runtime_error("the run's graph has no Data Input");

    auto config = cyxwiz::GraphCompiler{}.Compile(graph.nodes, graph.links, false);
    for (const auto& issue : config.issues)
        if (issue.level == cyxwiz::IssueLevel::Error) throw std::runtime_error("[" + issue.node_name + "] " + issue.message);
    const size_t mel = MelLoss(config);

    const auto& kept = checkpoint->Preparation();
    auto built = cyxwiz::BuildExecutableFromConfig(config, kept.label_policy.get());
    if (!built.ok()) throw std::runtime_error(built.error_message);
    if (!checkpoint->LoadModel(*built.model, error)) throw std::runtime_error(error);
    const auto batcher = cyxwiz::test::BatcherOf(config, config.batch_size);
    (void)batcher->PrepareFittedSteps(kept.fitted_steps, false);
    auto mels = held_out::MelsOf(*built.model, config, *batcher, request.part, mel, request.rows);
    if (mels.empty()) throw std::runtime_error("that part has no recordings");

    std::shared_ptr<arrow::ChunkedArray> texts;
    for (const cyxwiz::DataPin& pin : config.loader_pins.pins)
        if (pin.type == cyxwiz::kTextType && !pin.columns.empty()) texts = table->GetColumnByName(pin.columns.front());

    std::vector<double> losses;
    for (const auto& one : mels) losses.push_back(held_out::MeanError({one}));
    const double loss = held_out::MeanError(mels);
    held_out::UndoNormalize(mels, batcher->GetRoleTransform(), kept.fitted_steps);

    fs::create_directories(request.output);
    std::ofstream list(request.output / "recordings.csv", std::ios::binary);
    list << "row,recording,frames,mel_loss,text\n";
    for (size_t i = 0; i < mels.size(); ++i) {
        const auto& one = mels[i];
        const std::string name = "row" + std::to_string(one.row);
        WriteNpy(request.output / (name + "_made.npy"), one.made, one.frames, one.bins);
        WriteNpy(request.output / (name + "_recorded.npy"), one.recorded, one.frames, one.bins);
        std::string text = texts ? (*texts->GetScalar(static_cast<int64_t>(one.row)))->ToString() : std::string();
        for (size_t at = 0; (at = text.find('"', at)) != std::string::npos; at += 2) text.insert(at, 1, '"');
        list << one.row << ',' << batcher->SourceSampleName(one.row) << ',' << one.frames << ',' << losses[i] << ",\""
             << text << "\"\n";
    }
    if (!list) throw std::runtime_error("cannot write recordings.csv");

    const size_t bins = mels.front().bins;
    const auto low = held_out::DetailOf(mels, 0, bins * 5 / 8), high = held_out::DetailOf(mels, bins * 11 / 16, bins);
    std::printf("%s: %zu recordings, '%s'\n", cyxwiz::PathText(checkpoint->Path()).c_str(), mels.size(),
                config.losses[mel].label.c_str());
    std::printf("held-out Mel loss %.4f\n", loss);
    std::printf("detail, low bins:  recorded %.3f, made %.3f\n", low.recorded, low.made);
    std::printf("detail, high bins: recorded %.3f, made %.3f\n", high.recorded, high.made);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto request = Read(argc, argv);
        if (!request) {
            std::cerr << "usage: tool_held_out_mels <run or checkpoint folder> <output folder> [--project folder] "
                         "[--part test|val] [--rows N]\n";
            return 2;
        }
        if (!cyxwiz::test::BeginTrainingOracleTest("tool_held_out_mels")) return 1;
        cyxwiz::SetProjectCacheRoot(request->project);
        (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
        Run(*request);
    } catch (const std::exception& e) {
        std::cerr << "failed: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
