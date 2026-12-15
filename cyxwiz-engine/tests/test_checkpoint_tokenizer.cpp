// The tokenizer kept in every checkpoint (TOFIX159): written with the
// weights, read back as it was, applied to a graph's configuration the way
// the training data would, and absent for runs without a tokenizer.
#include "core/executable_model.h"
#include "core/training_checkpoint.h"
#include <cyxwiz/optimizers/sgd.h>
#include "core/checkpoint_tokenizer.h"
#include "core/model_builder.h"
#include "core/sequence_arrow_batcher.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace cyxwiz;
namespace fs = std::filesystem;

namespace {
int checks = 0;
void Require(bool ok, const std::string& why) {
    ++checks;
    if (!ok) throw std::runtime_error(why);
}

TrainingConfiguration TabularConfig() {
    TrainingConfiguration cfg;
    cfg.input_size = 4;
    cfg.output_size = 2;
    cfg.preprocessing_domain = PreprocessingDomain::Tabular;
    CompiledLayer a;
    a.type = gui::NodeType::Dense; a.node_id = 1; a.name = "Hidden"; a.units = 3;
    a.input_shape = {4}; a.output_shape = {3};
    CompiledLayer b;
    b.type = gui::NodeType::Dense; b.node_id = 2; b.name = "Output"; b.units = 2;
    b.input_shape = {3}; b.output_shape = {2};
    cfg.layers = {a, b};
    cfg.loss_type = gui::NodeType::CrossEntropyLoss;
    cfg.optimizer_type = gui::NodeType::Adam;
    return cfg;
}

// A causal language model's config as training leaves it: an Embedding, a
// TimeDistributed head and the sequence fields from the token windows.
TrainingConfiguration LanguageModelConfig() {
    TrainingConfiguration cfg;
    cfg.sequence_batch.enabled = true;
    cfg.sequence_batch.create_causal_lm_targets = true;
    cfg.sequence_batch.tokenizer_config_json =
        R"({"effective":{"lowercase":"true","max_length":8,"tokenizer_type":"3"},"source":"training_token_windows","version":"1.0"})";
    cfg.sequence_batch.tokenizer_vocabulary_artifact = "#cyxwiz-vocabulary-hex-v1\n3c7061643e\n61\n62\n63\n";
    cfg.sequence_batch.expected_token_vocabulary = {"<pad>", "a", "b", "c"};
    cfg.sequence_batch.word_pad_id = 0;
    cfg.input_size = 8;
    cfg.output_size = 4;
    CompiledLayer embedding;
    embedding.type = gui::NodeType::Embedding;
    embedding.parameters["num_embeddings"] = "4";
    CompiledLayer head;
    head.type = gui::NodeType::TimeDistributed;
    head.units = 4;
    head.parameters["units"] = "4";
    cfg.layers = {embedding, head};
    return cfg;
}
}  // namespace

int main() {
    try {
        const fs::path root = fs::temp_directory_path() / "cyxwiz_checkpoint_tokenizer_test";
        fs::remove_all(root);

        // What training keeps: the tokenizer and what it read from the data.
        const CheckpointTokenizer kept = CheckpointTokenizerFromConfig(LanguageModelConfig());
        Require(!kept.empty() && kept.sequence_length == 8 && kept.token_vocabulary_size == 4 &&
                    kept.labels.size() == 4 && kept.tag_vocabulary_size == 0,
                "a language model's tokenizer and sequence facts");
        Require(CheckpointTokenizerFromConfig(TabularConfig()).empty(), "a run without a tokenizer keeps none");

        // Saved with every checkpoint of the run, best and resume alike.
        auto built = BuildSequentialFromConfig(TabularConfig());
        Require(built.ok(), "model build");
        SequentialExecutableModel model(std::shared_ptr<SequentialModel>(std::move(built.model)));
        SGDOptimizer optimizer(0.1);
        const fs::path run = root / "train-1";
        const fs::path best = run / TrainingBestCheckpointName(1);
        std::string error;
        {
            TrainingCheckpointState state;
            state.identity.run_id = "train-1";
            state.tokenizer = kept;
            CheckpointDataSplit& split = state.preparation.data_split;
            split.known = true;
            split.train = 0.7f;
            split.val = 0.1f;
            split.test = 0.2f;
            split.stratified = true;
            split.seed = 7;
            split.excluded_files = {"D:/pets/cat/blurry.jpg"};
            state.runtime.completed_epoch = 1;
            Require(SaveTrainingCheckpoint(best, CheckpointKind::Best, model, optimizer, state, error),
                    "save best: " + error);
            state.runtime.completed_epoch = 2;
            Require(SaveTrainingCheckpoint(run / TrainingResumeCheckpointName(3, 0), CheckpointKind::Resume, model,
                                           optimizer, state, error),
                    "save the resume checkpoint after epoch 2: " + error);
        }
        for (const fs::path& checkpoint : {best, run / TrainingResumeCheckpointName(3, 0)}) {
            for (const char* file : {"config.json", "vocab.txt", "sequence.json"})
                Require(fs::exists(checkpoint / "tokenizer" / file),
                        checkpoint.filename().string() + " keeps tokenizer/" + file);
        }

        // The Data Split it trained with (Run Test reads its test part from
        // it), and the tokenizer's identity.
        {
            const auto view = OpenCheckpoint(best, error);
            Require(view.has_value(), "the best opens: " + error);
            const auto& record = view->Record();
            Require(record.split.known && record.split.train == 0.7f && record.split.val == 0.1f &&
                        record.split.test == 0.2f && record.split.stratified && record.split.seed == 7 &&
                        record.split.excluded_files == std::vector<std::string>{"D:/pets/cat/blurry.jpg"},
                    "the Data Split read back");
            Require(record.tokenizer_sha256 == kept.Sha256() && record.context == 8, "the tokenizer's identity");
        }

        // Read back as it was.
        const auto read = ReadCheckpointTokenizer(best, error);
        Require(read && error.empty(), "read back: " + error);
        Require(read->config_json == kept.config_json && read->vocabulary == kept.vocabulary &&
                    read->labels == kept.labels && read->sequence_length == 8 && read->token_vocabulary_size == 4 &&
                    read->Sha256() == kept.Sha256(),
                "the same tokenizer");

        // Applied to a freshly compiled graph (no vocabulary yet, placeholder
        // sizes): what the training data would have filled in.
        TrainingConfiguration compiled = LanguageModelConfig();
        compiled.sequence_batch.expected_token_vocabulary.clear();
        compiled.sequence_batch.tokenizer_vocabulary_artifact.clear();
        compiled.sequence_batch.tokenizer_config_json.clear();
        compiled.layers[0].parameters["num_embeddings"] = "1";
        compiled.layers[1].units = 1;
        compiled.input_size = 0;
        ApplyCheckpointTokenizer(*read, compiled);
        Require(compiled.sequence_batch.expected_token_vocabulary == kept.labels, "vocabulary applied");
        Require(compiled.sequence_batch.tokenizer_vocabulary_artifact == kept.vocabulary, "tokenizer applied");
        Require(compiled.layers[0].parameters["num_embeddings"] == "4" && compiled.layers[1].units == 4,
                "layer sizes follow the vocabulary");
        Require(compiled.input_size == 8, "sequence length applied");
        Require(compiled.generation_preview.vocabulary_artifact == kept.vocabulary &&
                    compiled.generation_preview.tokenizer_type == 3 && compiled.generation_preview.lowercase &&
                    compiled.generation_preview.context == 8,
                "generation previews decode with the same tokenizer");

        // A checkpoint without one (a tabular run) says so quietly.
        const fs::path tabular = root / "tabular" / TrainingBestCheckpointName(1);
        Require(SaveTrainingCheckpoint(tabular, CheckpointKind::Best, model, optimizer, TrainingCheckpointState{RunIdentity{"tabular"}}, error),
                "save tabular: " + error);
        Require(!ReadCheckpointTokenizer(tabular, error) && error.empty(), "none stored: no error");
        {
            const auto view = OpenCheckpoint(tabular, error);
            Require(view && !view->Record().split.known && view->Tokenizer().empty(),
                    "a checkpoint without a Data Split or a tokenizer says so: " + error);
        }
        Require(!fs::exists(tabular / "tokenizer"), "no tokenizer folder");

        // A damaged one is reported, not ignored.
        { std::ofstream(best / "tokenizer" / "sequence.json") << "{not json"; }
        Require(!ReadCheckpointTokenizer(best, error) && !error.empty(), "a damaged tokenizer is an error");
        Require(!OpenCheckpoint(best, error), "and the checkpoint holding it no longer opens (its SHA-256)");

        // Byte BPE tokens are bytes, not text: a token that is one byte of a
        // UTF-8 sequence saves, reads back exactly, and the file is still JSON.
        {
            CheckpointTokenizer bytes = kept;
            bytes.labels = {"<pad>", std::string("\x80"), std::string("a\xff" "b"), "\xc3\xa9", " "};
            bytes.token_vocabulary_size = bytes.labels.size();
            const fs::path folder = root / "bytes";
            fs::create_directories(folder);
            Require(WriteCheckpointTokenizer(folder, bytes, error), "byte labels save: " + error);
            std::ifstream in(folder / "tokenizer" / "sequence.json");
            std::stringstream text;
            text << in.rdbuf();
            const auto sequence = nlohmann::json::parse(text.str());
            Require(sequence.contains("labels_hex") && sequence["labels_hex"].size() == 5 &&
                        sequence["labels_hex"][1] == "80",
                    "labels_hex holds the exact bytes");
            const auto back = ReadCheckpointTokenizer(folder, error);
            Require(back && error.empty() && back->labels == bytes.labels, "byte labels read back exactly");
            // A sequence.json from before labels_hex (text labels only) still reads
            auto old = sequence;
            old.erase("labels_hex");
            old["labels"] = std::vector<std::string>{"<pad>", "x", "y", "z", " "};
            { std::ofstream(folder / "tokenizer" / "sequence.json") << old.dump(); }
            const auto older = ReadCheckpointTokenizer(folder, error);
            Require(older && error.empty() && older->labels == std::vector<std::string>{"<pad>", "x", "y", "z", " "},
                    "an older sequence.json reads its labels");

            // Exact labels take precedence, but malformed compatibility data
            // must still fail as it did before removing the legacy copy.
            const auto reject = [&](const nlohmann::json& broken, const char* reason) {
                { std::ofstream(folder / "tokenizer" / "sequence.json") << broken.dump(); }
                Require(!ReadCheckpointTokenizer(folder, error) && !error.empty(), reason);
            };
            auto broken = sequence;
            broken["labels"][0] = 42;
            reject(broken, "reject a malformed compatibility label alongside valid byte labels");
            broken["labels"] = nullptr;
            reject(broken, "reject a malformed compatibility label array");
            broken = sequence;
            broken["labels_hex"][0] = "3";
            reject(broken, "reject an incomplete hex byte");
            broken["labels_hex"][0] = "zy";
            reject(broken, "reject invalid hex digits");
            broken["labels_hex"][0] = false;
            reject(broken, "reject non-string byte labels");
        }

        {
            CheckpointTokenizer binary = kept;
            binary.config_json.clear();
            binary.vocabulary = std::string("a\0b\n", 4);
            binary.labels[1] = std::string("x\0y", 3);
            TrainingCheckpointState state;
            state.identity.run_id = "empty-settings";
            state.tokenizer = binary;
            const auto folder = root / "empty-settings" / TrainingBestCheckpointName(1);
            Require(SaveTrainingCheckpoint(folder, CheckpointKind::Best, model, optimizer, state, error),
                    "a tokenizer can have empty settings");
            const auto loaded = ReadCheckpointTokenizer(folder, error);
            Require(loaded && loaded->config_json.empty() && loaded->labels == binary.labels &&
                        loaded->vocabulary == binary.vocabulary, "preserve empty settings and embedded zeros");
            Require(OpenCheckpoint(folder, error).has_value(), "empty settings do not invalidate the manifest");

            const auto blocked = root / "blocked";
            fs::create_directories(blocked / "tokenizer" / "vocab.txt");
            Require(!WriteCheckpointTokenizer(blocked, kept, error) && !error.empty() &&
                        !fs::exists(blocked / "tokenizer" / "sequence.json"),
                    "a failed vocabulary write stops before sequence publication");
            Require(!ReadCheckpointTokenizer(blocked, error) && error.find("vocab.txt") != std::string::npos,
                    "a directory in place of the vocabulary is a read error");
#ifdef __linux__
            const auto full = root / "full";
            fs::create_directories(full / "tokenizer");
            if (fs::exists("/dev/full")) {
                fs::create_symlink("/dev/full", full / "tokenizer" / "config.json");
                Require(!WriteCheckpointTokenizer(full, kept, error) && !error.empty() &&
                            !fs::exists(full / "tokenizer" / "vocab.txt"),
                        "a deferred write failure stops the tokenizer save");
            }
#endif
        }

        fs::remove_all(root);
        std::cout << "checkpoint tokenizer: kept with every checkpoint, read back, applied. " << checks
                  << " checks OK\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
