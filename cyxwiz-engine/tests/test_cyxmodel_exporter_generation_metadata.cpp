#include "../src/core/training_export_metadata.h"
#include <fstream>
#include <sstream>
#include <nlohmann/json.hpp>
#include <cyxwiz/tokenizer.h>
#include "../src/core/formats/cyxmodel_format.h"
#include "../src/core/formats/cyxmodel_archive.h"
#include "../src/core/model_exporter.h"

#include <cyxwiz/sequential.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

namespace cyxwiz {

std::string ReadTreeModelArtifactType(const std::string&, std::string* error) {
    if (error) {
        error->clear();
    }
    return {};
}

} // namespace cyxwiz

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

} // namespace

int main() {
    namespace fs = std::filesystem;

    const fs::path root =
        fs::temp_directory_path() /
        "cyxwiz_cyxmodel_exporter_generation_metadata_test";
    const fs::path package_path = root / "exported_causal_lm.cyxmodel";

    fs::remove_all(root);
    fs::create_directories(root);

    cyxwiz::SequentialModel model;
    model.Add<cyxwiz::LinearModule>(4, 8, true);

    cyxwiz::ExportOptions options;
    options.format = cyxwiz::ModelFormat::CyxModel;
    options.model_name = "Exporter causal LM";
    options.include_graph = true;
    options.include_training_history = false;
    options.include_optimizer_state = false;
    options.include_sequence_assets = true;
    options.sequence_create_causal_lm_targets = true;
    options.sequence_max_sequence_length = 8;

    cyxwiz::ModelExporter exporter;
    const cyxwiz::ExportResult exported = exporter.ExportCyxModel(
        model,
        nullptr,
        nullptr,
        "{\"nodes\":[]}",
        package_path.string(),
        options);
    Check(exported.success,
          "causal LM export failed: " + exported.error_message);

    cyxwiz::formats::CyxModelFormat format;
    const cyxwiz::ProbeResult probe = format.Probe(package_path.string());
    Check(probe.valid, "probe should be valid: " + probe.error_message);
    Check(probe.model_name == "Exporter causal LM",
          "probe should preserve exported model name");
    Check(probe.model_family == "causal_lm",
          "exporter should mark causal LM model family");
    Check(probe.supports_generation,
          "exporter should mark causal LM generation support");
    Check(probe.generation_output_contract == "Float32[1,seq,vocab]",
          "exporter should mark causal LM generation output contract");
    Check(probe.sequence_create_causal_lm_targets,
          "probe should preserve causal LM target creation flag");

    // An ordinary table classifier's loss also has an ignore_index. This is
    // a label setting, not evidence of a sequence or its layout.
    cyxwiz::ExportOptions plain;
    plain.include_sequence_assets = true;
    for (const auto type : {gui::NodeType::CrossEntropyLoss, gui::NodeType::NLLLoss,
                            gui::NodeType::PreferencePairLoss}) {
        nlohmann::json graph{{"nodes", nlohmann::json::array({
            {{"type", static_cast<int>(type)}, {"parameters", {{"ignore_index", "-7"}}}}
        })}};
        const auto tabular = root / ("tabular" + std::to_string(static_cast<int>(type)) + ".cyxmodel");
        const auto result = exporter.ExportCyxModel(model, nullptr, nullptr, graph.dump(), tabular.string(), plain);
        Check(result.success, "table classifier export: " + result.error_message);
        const auto table = format.Probe(tabular.string());
        Check(table.valid && !table.has_sequence, "a loss ignore_index alone must not identify a sequence");
    }
    // A caller can supply a sequence directly, with no sequence builder on
    // the canvas. Its layout and causal targets must not be reset by a loss.
    auto direct = plain;
    direct.sequence_create_causal_lm_targets = true;
    direct.sequence_batch_first = false;
    const nlohmann::json loss_only{{"nodes", nlohmann::json::array({
        {{"type", static_cast<int>(gui::NodeType::CrossEntropyLoss)}, {"parameters", {{"ignore_index", "-7"}}}}
    })}};
    const auto explicit_path = root / "direct.cyxmodel";
    const auto causal = exporter.ExportCyxModel(model, nullptr, nullptr, loss_only.dump(),
                                               explicit_path.string(), direct);
    Check(causal.success, "direct causal export: " + causal.error_message);
    const auto metadata = format.Probe(explicit_path.string());
    Check(metadata.valid && metadata.has_sequence && metadata.sequence_create_causal_lm_targets &&
              !metadata.sequence_batch_first && metadata.sequence_target_ignore_index == -7,
          "a loss preserves explicit sequence options and supplies the effective ignore index");

    const auto sequence = root / "sequence.cyxmodel";
    const nlohmann::json sequence_graph{{"nodes", nlohmann::json::array({
        {{"type", static_cast<int>(gui::NodeType::CrossEntropyLoss)}, {"parameters", {{"ignore_index", "-7"}}}},
        {{"type", static_cast<int>(gui::NodeType::DataLoader)},
         {"parameters", {{"sequence_length", "8"}, {"ignore_index", "-3"}}}}
    })}};
    const auto sequential = exporter.ExportCyxModel(model, nullptr, nullptr, sequence_graph.dump(),
                                                     sequence.string(), plain);
    Check(sequential.success, "sequence classifier export: " + sequential.error_message);
    const auto info = format.Probe(sequence.string());
    Check(info.valid && info.has_sequence && info.sequence_tag_ignore_index == -7 &&
              info.sequence_target_ignore_index == -7,
          "the loss ignore_index wins for actual sequences regardless of node order");

    cyxwiz::Tokenizer tokenizer(cyxwiz::TokenizerType::ByteBPE);
    tokenizer.Train({"In the beginning", "And God said"}, 1, 260);
    std::ostringstream vocabulary;
    Check(tokenizer.GetVocabulary().SaveToStream(vocabulary), "BPE snapshot serialization");
    cyxwiz::TrainingConfiguration trained;
    trained.batch_size=1;trained.epochs=20;trained.dataset_name="actual_training";
    trained.input_shape={256};trained.output_size=tokenizer.GetVocabulary().Size();
    trained.learning_rate=.0003f;
    trained.optimizer_type = gui::NodeType::Lion;
    trained.dense_options = {{"beta1", 0.75}, {"beta2", 0.95}, {"weight_decay", 0.01}};
    trained.sequence_batch.enabled=true;trained.sequence_batch.create_causal_lm_targets=true;
    trained.sequence_batch.max_sequence_length=256;
    trained.sequence_batch.tokenizer_config_json=R"({"effective":{"tokenizer_type":3,"lowercase":false,"max_length":256}})";
    trained.sequence_batch.tokenizer_vocabulary_artifact=vocabulary.str();
    // Normalize's values measured on the Train part travel with the model.
    trained.preprocessing.has_normalization=true;trained.preprocessing.norm_statistics="training";
    trained.preprocessing.norm_mean=0.25f;trained.preprocessing.norm_std=0.5f;
    trained.preprocessing.norm_measured=true;trained.preprocessing.norm_measured_samples=80;
    trained.preprocessing.norm_measured_total=100;trained.preprocessing.norm_measured_unit="rows";
    auto captured=cyxwiz::TrainingExportMetadata(trained);
    trained.batch_size=99;trained.sequence_batch.tokenizer_vocabulary_artifact.clear();
    captured.include_optimizer_state=false;captured.include_training_history=false;
    const auto snapshot_path=root/"snapshot.cyxmodel";
    auto snapshot=exporter.ExportCyxModel(model,nullptr,nullptr,"{\"nodes\":[]}",snapshot_path.string(),captured);
    Check(snapshot.success,"snapshot export: "+snapshot.error_message);
    std::string saved_config,saved_vocabulary;
    Check(format.ExtractTextTokenizerAssets(snapshot_path.string(),saved_config,saved_vocabulary),"extract captured tokenizer");
    Check(saved_vocabulary==vocabulary.str(),"exact BPE bytes must survive export without a source file");
    cyxwiz::Tokenizer loaded(cyxwiz::TokenizerType::ByteBPE);
    std::istringstream input(saved_vocabulary);
    Check(loaded.GetVocabulary().LoadFromStream(input),"load BPE artifact");
    Check(loaded.Encode("In the beginning")==tokenizer.Encode("In the beginning"),"BPE token IDs must roundtrip");
    const auto assets=cyxwiz::formats::CyxModelArchive::Read(snapshot_path);
    const auto& config_bytes=assets.at("config.json");
    auto saved=nlohmann::json::parse(config_bytes.begin(),config_bytes.end());
    Check(saved["optimizer"]["type"] == "Lion" && saved["optimizer"]["options"] == trained.dense_options &&
          saved["optimizer"]["beta1"] == 0.75, "the exported file must retain the actual optimizer and settings");
    Check(saved["training"]["batch_size"]==1,"export must use captured actual batch size");
    Check(saved["data"]["dataset_name"]=="actual_training","export must retain dataset identity");
    Check(saved["training"]["loss_function"]=="CrossEntropy","export must retain loss identity");
    {
        const auto& manifest_bytes=assets.at("manifest.json");
        const auto manifest=nlohmann::json::parse(manifest_bytes.begin(),manifest_bytes.end());
        Check(manifest["metadata"]["custom"].contains("normalization"),"the model keeps Normalize's measured values");
        cyxwiz::GraphPreprocessingConfig restored;
        Check(cyxwiz::RestoreNormalization(manifest["metadata"]["custom"]["normalization"].get<std::string>(),restored)&&
                  restored.norm_mean==0.25f&&restored.norm_std==0.5f&&restored.norm_measured_samples==80,
              "Normalize's values read back from the model");
    }
    captured.text_tokenizer_vocab_path="must_not_be_read.vocab";
    auto conflict=exporter.ExportCyxModel(model,nullptr,nullptr,"{\"nodes\":[]}",(root/"conflict.cyxmodel").string(),captured);
    Check(!conflict.success,"ambiguous tokenizer source must fail");
    fs::remove_all(root);
    std::cout << "CyxModel exporter generation metadata test passed\n";
    return 0;
}
