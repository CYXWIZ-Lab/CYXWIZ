#include "../src/gui/properties_truth.h"
#include "../src/gui/properties_parameter_rules.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/paired_speech_text.h"
#include "../src/core/parameter_visibility.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

bool HasStatus(const gui::properties_truth::PropertyTruth& truth,
               gui::properties_truth::TruthStatus status) {
    for (const auto actual : truth.statuses) {
        if (actual == status) {
            return true;
        }
    }
    return false;
}

bool HasStatus(const gui::properties_truth::RawParameterTruth& truth,
               gui::properties_truth::TruthStatus status) {
    for (const auto actual : truth.statuses) {
        if (actual == status) {
            return true;
        }
    }
    return false;
}

const gui::properties_truth::RawParameterTruth* FindRaw(
    const gui::properties_truth::NodeTruthReport& report,
    const std::string& key) {
    for (const auto& raw : report.raw_parameters) {
        if (raw.key == key) {
            return &raw;
        }
    }
    return nullptr;
}

const gui::properties_truth::PropertyTruth* FindProperty(
    const gui::properties_truth::NodeTruthReport& report,
    const std::string& canonical_key) {
    for (const auto& property : report.properties) {
        if (property.canonical_key == canonical_key) {
            return &property;
        }
    }
    return nullptr;
}

gui::MLNode MakeNode(int id, gui::NodeType type, std::string name) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = std::move(name);
    return node;
}

void AddInput(gui::MLNode& node, int pin_id, std::string name) {
    gui::NodePin pin;
    pin.id = pin_id;
    pin.name = std::move(name);
    pin.is_input = true;
    node.inputs.push_back(pin);
}

void AddOutput(gui::MLNode& node, int pin_id, std::string name) {
    gui::NodePin pin;
    pin.id = pin_id;
    pin.name = std::move(name);
    pin.is_input = false;
    node.outputs.push_back(pin);
}

} // namespace

int main() {
    {
        // A node that fits saves its values itself (TOFIX253): the state
        // file is for Transform Only, every fitting node alike.
        cyxwiz::ParameterDefinition state_path;
        state_path.name = "state_path";
        for (const auto type : {gui::NodeType::FillMissingValues, gui::NodeType::StandardScaler,
                                gui::NodeType::PCANode, gui::NodeType::TFIDFVectorizer}) {
            auto node = MakeNode(100, type, "fitting node");
            node.parameters["operation_mode"] = "fit_transform";
            Check(gui::properties_rules::ShouldHideGenericParameter(node, state_path),
                  "Fit + Transform saves its values itself: no state file to pick");
            node.parameters["operation_mode"] = "transform_only";
            Check(!gui::properties_rules::ShouldHideGenericParameter(node, state_path),
                  "Transform Only shows the state file for values from elsewhere");
        }

        // Normalize: the typed values its statistics read, and no others.
        auto normalize = MakeNode(102, gui::NodeType::Normalize, "Normalize");
        cyxwiz::ParameterDefinition mean;
        mean.name = "mean";
        cyxwiz::ParameterDefinition channel_mean;
        channel_mean.name = "channel_mean";
        const auto shown = [&](const char* statistics, const cyxwiz::ParameterDefinition& param) {
            normalize.parameters["statistics"] = statistics;
            return !gui::properties_rules::ShouldHideGenericParameter(normalize, param);
        };
        Check(shown("same", mean) && !shown("same", channel_mean), "Normalize, same: one mean, no channel rows");
        Check(!shown("per_bin", mean) && !shown("per_bin", channel_mean), "Normalize, per bin: no typed values");
        Check(!shown("per_clip", mean) && !shown("per_clip", channel_mean), "Normalize, per clip: no typed values");
        Check(!shown("per_channel", mean) && shown("per_channel", channel_mean), "Normalize, per channel: the channel rows");
        Check(shown("imagenet", channel_mean), "Normalize, ImageNet: the channel rows it fills");
        cyxwiz::ParameterDefinition per;
        per.name = "per";
        Check(!shown("training", mean) && !shown("training", channel_mean) && shown("training", per),
              "Normalize, from the training rows: no typed values, one value, one per channel or one per column");
        Check(!shown("same", per), "Normalize, same: no choice of Per");
    }

    {
        // Advanced Augment shows only the chosen method's fields (TOFIX178 1.6b).
        auto augment = MakeNode(103, gui::NodeType::AdvancedAugment, "Advanced Augment");
        const auto hidden = [&](const char* name) {
            cyxwiz::ParameterDefinition param;
            param.name = name;
            return gui::properties_rules::ShouldHideGenericParameter(augment, param);
        };
        Check(!hidden("cutout_size") && !hidden("value") && hidden("severity") && hidden("policy") && !hidden("probability"),
              "cutout (the default method) shows its size and value, not the policies' fields");
        augment.parameters["method"] = "augmix";
        Check(!hidden("severity") && !hidden("mixture_width") && !hidden("chain_depth") && !hidden("alpha") &&
                  hidden("cutout_size") && hidden("magnitude_bins") && !hidden("probability") && !hidden("method"),
              "augmix shows severity, chains, depth and alpha");
        augment.parameters["method"] = "autoaugment";
        Check(!hidden("policy") && hidden("alpha") && hidden("num_ops"), "autoaugment shows its policy only");
        augment.parameters["method"] = "trivialaugment";
        Check(!hidden("magnitude_bins") && hidden("policy"), "trivialaugment shows its magnitude bins");
    }

    {
        // Gradient Boosting (TOFIX274 274.2b2): the event column and the least
        // leaf weight are fields of the objective time to event, and the
        // target and the prediction column read as the time and the risk.
        auto boosting = MakeNode(104, gui::NodeType::GradientBoostingClassifier, "Gradient Boosting");
        const auto hidden = [&](const char* name) {
            cyxwiz::ParameterDefinition param;
            param.name = name;
            return gui::properties_rules::ShouldHideGenericParameter(boosting, param);
        };
        const auto label = [&](const char* name) {
            return cyxwiz::ParameterLabelFor(boosting.type, name, boosting.parameters);
        };
        // A node with no objective learns classes (the registry's default).
        for (const char* objective : {"", "classes", "numbers"}) {
            boosting.parameters["objective"] = objective;
            const std::string with = std::string("objective '") + objective + "': ";
            Check(hidden("event_column") && hidden("min_child_weight"),
                  with + "no Event column and no Min leaf weight");
            Check(!hidden("target_col") && !hidden("prediction_col") && !hidden("min_samples_leaf") && !hidden("l2"),
                  with + "the other fields stay");
            Check(label("target_col").empty() && label("prediction_col").empty(),
                  with + "the target and the prediction column keep their labels");
        }
        boosting.parameters["objective"] = "time_to_event";
        Check(!hidden("event_column") && !hidden("min_child_weight") && !hidden("target_col") && !hidden("min_samples_leaf"),
              "time to event shows Event column and Min leaf weight");
        Check(label("target_col") == "Time column" && label("prediction_col") == "Risk column",
              "time to event names the Time column and the Risk column");
        Check(label("event_column").empty() && label("l2").empty(), "the other fields keep their labels");
        // A rule is about one node type.
        Check(cyxwiz::ParameterShownFor(gui::NodeType::DecisionTreeClassifier, "event_column", {}),
              "a parameter no rule names is shown");
        // The words for a node type's texts, where no node says which it is.
        Check(cyxwiz::ParameterShownWhen(boosting.type, "event_column") == "Objective is time to event" &&
                  cyxwiz::ParameterShownWhen(boosting.type, "min_child_weight") == "Objective is time to event",
              "the hover text of the node says when Event column shows");
        Check(cyxwiz::ParameterShownWhen(boosting.type, "target_col").empty() &&
                  cyxwiz::ParameterShownWhen(boosting.type, "l2").empty() &&
                  cyxwiz::ParameterShownWhen(gui::NodeType::DecisionTreeClassifier, "event_column").empty(),
              "a field that is always there, under one label or two, has no such words");
        // Each rule names parameters its node has, and values the controller offers.
        auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
        registry.Initialize();
        for (const auto& rule : cyxwiz::ParameterFollowRules()) {
            const auto* metadata = registry.GetMetadata(rule.type);
            Check(metadata != nullptr, std::string("a rule's node type is registered: ") + rule.parameter);
            const auto find = [&](const char* name) -> const cyxwiz::ParameterDefinition* {
                for (const auto& definition : metadata->parameters) {
                    if (definition.name == name) return &definition;
                }
                return nullptr;
            };
            const auto* follows = find(rule.follows);
            Check(find(rule.parameter) != nullptr && follows != nullptr,
                  std::string("a rule names two parameters of its node: ") + rule.parameter + ", " + rule.follows);
            for (const auto& value : rule.values) {
                Check(std::find(follows->enum_values.begin(), follows->enum_values.end(), value) !=
                          follows->enum_values.end(),
                      std::string("a rule's value is one ") + rule.follows + " offers: " + value);
            }
        }
    }

    {
        // A file parameter's patterns become the Browse dialog's filter.
        cyxwiz::ParameterDefinition model_path(
            "model_path", "file", "", "", {}, "*.cyxclassic.json; *.json");
        const auto filters = gui::properties_rules::FileParameterFilters(model_path);
        Check(filters.size() == 2 && filters[0].first == "Supported files" &&
                  filters[0].second == "cyxclassic.json,json" &&
                  filters[1].second == "*",
              "file patterns should become one Supported files filter plus All Files");
        cyxwiz::ParameterDefinition any_file("file_path", "file");
        const auto any = gui::properties_rules::FileParameterFilters(any_file);
        Check(any.size() == 1 && any[0].second == "*",
              "a file parameter without patterns should offer All Files");
    }

    {
        const auto& covered = gui::properties_truth::SpecializedTruthCoverageNodeTypes();
        // 76 tofix48 baseline nodes + RNN (tofix68 Studio RNN wiring) +
        // WordEmbeddings (TOFIX152) + Max-Abs Scaler, Quantile Transform and
        // Power Transform (TOFIX129 D2) + Hardswish and Hardsigmoid (TOFIX178 1.7) + ReLU6 (TOFIX178 1.9)
        // + Cyx Transformer Decoder (TOFIX124) + Preference Loss (DPO) + Length Regulator (TOFIX251 251.16)
        // + Cox Loss (TOFIX269 269.1) + Monotonic Alignment (TOFIX251 251.16a) + Mel to Audio (TOFIX251 251.18)
        // + SI-SDR Loss and Multi-Resolution STFT Loss (TOFIX251 251.21d).
        // Ten additional training optimizers (TOFIX260 pass 73).
        Check(covered.size() == 102,
              "the baseline should record each specialized truth-covered node");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::CoxLoss),
              "Cox Loss should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::RNN),
              "RNN should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::DataInput),
              "DataInput should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::DataOutput),
              "DataOutput should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::DataConvert),
              "DataConvert should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::DeployToNodeEditorNode),
              "DeployToNodeEditorNode should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::DataLoader),
              "DataLoader should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::DataProfiler),
              "DataProfiler should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::StandardScaler),
              "StandardScaler should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::MinMaxScaler),
              "MinMaxScaler should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::RobustScaler),
              "RobustScaler should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::LabelEncoder),
              "LabelEncoder should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::OrdinalEncoder),
              "OrdinalEncoder should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::TargetEncoder),
              "TargetEncoder should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::OutlierDetector),
              "OutlierDetector should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::TFIDFVectorizer),
              "TFIDFVectorizer should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::CountVectorizer),
              "CountVectorizer should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::TextTokenizer),
              "TextTokenizer should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::RegressionMetricsNode),
              "RegressionMetricsNode should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::Adam),
              "Adam should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::Dense),
              "Dense should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::ELU) &&
                  gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::Swish) &&
                  gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::Mish) &&
                  gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::Hardswish) &&
                  gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::Hardsigmoid) &&
                  gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::ReLU6),
              "all executable activation variants should have specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::BatchNorm),
              "BatchNorm should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::Reshape),
              "Reshape should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::LSTM),
              "LSTM should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::GRU),
              "GRU should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::NERSequenceBuilder),
              "NERSequenceBuilder should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::TokenVocabulary),
              "TokenVocabulary should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::POSVocabulary),
              "POSVocabulary should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::NERTagVocabulary),
              "NERTagVocabulary should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::SequenceTagOutput),
              "SequenceTagOutput should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::MSELoss),
              "MSELoss should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::Output),
              "Output should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::CrossEntropyLoss),
              "CrossEntropyLoss should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::ExportCSV),
              "ExportCSV should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::ExportParquet),
              "ExportParquet should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::ExportJSON),
              "ExportJSON should be in specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::TreeModelPredictor),
              "TreeModelPredictor should be in specialized truth coverage");
        Check(!gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::ExportSQL),
              "ExportSQL should stay blocked metadata, not specialized truth coverage");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::Embedding),
              "Embedding should expose its audited dialog/runtime truth contract");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::MultiHeadAttention),
              "MultiHeadAttention should expose its executable transformer contract");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::TransformerEncoder),
              "TransformerEncoder should expose its executable transformer contract");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::TransformerDecoder),
              "TransformerDecoder should expose its executable transformer contract");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::PositionalEncoding),
              "PositionalEncoding should expose its executable transformer contract");
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::CyxTransformerDecoder),
              "CyxTransformerDecoder should expose its executable transformer contract");

        // Cyx Transformer Decoder (TOFIX124): Repeat and Step Signal are
        // reported; an invalid pair is rejected by the shared policy.
        auto cyx = MakeNode(9, gui::NodeType::CyxTransformerDecoder, "Cyx Transformer Decoder");
        cyx.parameters = {{"d_model", "8"}, {"num_heads", "2"}, {"repeat", "4"}, {"step_signal", "step_embedding"}};
        auto report = gui::properties_truth::ResolveNodeTruth(cyx);
        const auto* repeat = FindProperty(report, "repeat");
        const auto* signal = FindProperty(report, "step_signal");
        const auto* contract = FindProperty(report, "transformer_contract");
        Check(repeat && repeat->effective_value == "4" && signal && signal->effective_value == "step_embedding",
              "Cyx Transformer Decoder reports Repeat and Step Signal");
        Check(contract && contract->effective_value != "rejected", "a valid looped block is accepted");
        cyx.parameters["repeat"] = "1";
        report = gui::properties_truth::ResolveNodeTruth(cyx);
        contract = FindProperty(report, "transformer_contract");
        Check(contract && contract->effective_value == "rejected" &&
                  contract->message.find("step_signal") != std::string::npos,
              "a step signal without repeat is rejected with the field named");
        auto plain = MakeNode(10, gui::NodeType::TransformerDecoder, "Transformer Decoder");
        plain.parameters = {{"d_model", "8"}, {"num_heads", "2"}};
        Check(!FindProperty(gui::properties_truth::ResolveNodeTruth(plain), "repeat"),
              "the plain decoder has no Repeat row");
    }

    {
        auto vectors = MakeNode(3, gui::NodeType::WordEmbeddings, "Word Embeddings");
        auto report = gui::properties_truth::ResolveNodeTruth(vectors);
        const auto* file = FindProperty(report, "vectors_file");
        Check(file != nullptr && HasStatus(*file, gui::properties_truth::TruthStatus::Missing),
              "WordEmbeddings pretrained without a vector file should be visible as missing");
        const auto* text = FindProperty(report, "text_col");
        Check(text != nullptr && !HasStatus(*text, gui::properties_truth::TruthStatus::Missing),
              "pretrained vectors without row vectors do not need a text column");
        vectors.parameters["source"] = "word2vec";
        report = gui::properties_truth::ResolveNodeTruth(vectors);
        Check(FindProperty(report, "vectors_file") == nullptr,
              "training does not show the vector file");
        text = FindProperty(report, "text_col");
        Check(text != nullptr && HasStatus(*text, gui::properties_truth::TruthStatus::Missing),
              "training without a text column should be visible as missing");
        vectors.parameters["source"] = "glove";
        report = gui::properties_truth::ResolveNodeTruth(vectors);
        text = FindProperty(report, "text_col");
        Check(FindProperty(report, "vectors_file") == nullptr && text != nullptr &&
                  HasStatus(*text, gui::properties_truth::TruthStatus::Missing),
              "GloVe training needs the text column too");
        vectors.parameters["source"] = "fasttext";
        report = gui::properties_truth::ResolveNodeTruth(vectors);
        text = FindProperty(report, "text_col");
        Check(FindProperty(report, "vectors_file") == nullptr && text != nullptr &&
                  HasStatus(*text, gui::properties_truth::TruthStatus::Missing),
              "fastText training needs the text column too");
        const auto* outputs = FindProperty(report, "word_embeddings_outputs");
        Check(outputs != nullptr && outputs->message.find("PipelineOperatorFactory") != std::string::npos,
              "WordEmbeddings truth should describe operator-factory routing");
    }

    {
        auto input = MakeNode(1, gui::NodeType::DataInput, "Text input");
        input.parameters["file_category"] = "text";
        input.parameters["label_column"] = "status";

        const auto report = gui::properties_truth::ResolveNodeTruth(input);
        Check(report.properties.size() == 1,
              "DataInput should expose one initial truth row");
        const auto& label = report.properties.front();
        Check(label.canonical_key == "text_label_column",
              "text DataInput should canonicalize label to text_label_column");
        Check(label.source_key == "label_column",
              "legacy label_column should be the source when canonical is missing");
        Check(label.effective_value == "status",
              "legacy label_column should resolve as effective text label");
        Check(HasStatus(label, gui::properties_truth::TruthStatus::AliasUsed),
              "legacy label_column should be tagged as alias-used");
    }

    {
        auto output = MakeNode(2, gui::NodeType::DataOutput, "Data Output");
        output.parameters["path"] = "out.parquet";
        output.parameters["format"] = " Parquet ";

        const auto report = gui::properties_truth::ResolveNodeTruth(output);
        const auto* file_path = FindProperty(report, "file_path");
        Check(file_path != nullptr,
              "DataOutput should surface output file truth");
        Check(file_path->source_key == "path",
              "DataOutput should map legacy path alias");
        Check(file_path->effective_value == "out.parquet",
              "DataOutput path alias should become effective output file");
        Check(HasStatus(*file_path,
                        gui::properties_truth::TruthStatus::AliasUsed),
              "DataOutput path alias should be marked alias-used");

        const auto* file_type = FindProperty(report, "file_type");
        Check(file_type != nullptr,
              "DataOutput should surface output format truth");
        Check(file_type->source_key == "format",
              "DataOutput should map legacy format alias");
        Check(file_type->effective_value == "parquet",
              "DataOutput format alias should normalize like runtime");
        Check(!HasStatus(*file_type,
                         gui::properties_truth::TruthStatus::Unsupported),
              "DataOutput normalized Parquet format should be supported");

        const auto* export_result = FindProperty(report, "export_result");
        Check(export_result != nullptr,
              "DataOutput should surface runtime export result truth");
        Check(export_result->message.find("ctx.output_dataset") !=
                  std::string::npos,
              "DataOutput runtime truth should explain output path result");
    }

    {
        auto output = MakeNode(2, gui::NodeType::DataOutput, "Data Output");
        output.parameters["file_type"] = "json";

        const auto report = gui::properties_truth::ResolveNodeTruth(output);
        const auto* file_path = FindProperty(report, "file_path");
        Check(file_path != nullptr,
              "DataOutput should surface optional file_path truth");
        Check(!HasStatus(*file_path,
                         gui::properties_truth::TruthStatus::Missing),
              "DataOutput missing file_path should use a default export path");

        const auto* file_type = FindProperty(report, "file_type");
        Check(file_type != nullptr,
              "DataOutput should surface file_type truth");
        Check(HasStatus(*file_type,
                        gui::properties_truth::TruthStatus::Unsupported),
              "DataOutput unsupported file_type should be visible");
    }

    {
        auto csv = MakeNode(2, gui::NodeType::ExportCSV, "Export CSV");
        csv.parameters["path"] = "rows.csv";

        const auto report = gui::properties_truth::ResolveNodeTruth(csv);
        const auto* file_path = FindProperty(report, "file_path");
        Check(file_path != nullptr,
              "ExportCSV should surface output file truth");
        Check(file_path->source_key == "path",
              "ExportCSV should map legacy path alias");
        const auto* format = FindProperty(report, "export_format");
        Check(format != nullptr && format->effective_value == "csv",
              "ExportCSV should surface fixed csv runtime format");
    }

    {
        auto json = MakeNode(2, gui::NodeType::ExportJSON, "Export JSON");

        const auto report = gui::properties_truth::ResolveNodeTruth(json);
        const auto* file_path = FindProperty(report, "file_path");
        Check(file_path != nullptr,
              "ExportJSON should surface output file truth");
        Check(!HasStatus(*file_path,
                         gui::properties_truth::TruthStatus::Missing),
              "ExportJSON missing file_path should use a default export path");
        const auto* format = FindProperty(report, "export_format");
        Check(format != nullptr && format->effective_value == "json",
              "ExportJSON should surface fixed json runtime format");
        Check(format->message.find("JSON array") != std::string::npos,
              "ExportJSON runtime truth should describe JSON array output");
    }

    {
        auto convert = MakeNode(2, gui::NodeType::DataConvert, "Convert");
        convert.parameters["output_format"] = "parquet";

        const auto report = gui::properties_truth::ResolveNodeTruth(convert);
        const auto* input_path = FindProperty(report, "input_path");
        Check(input_path != nullptr,
              "DataConvert should surface input_path truth");
        Check(HasStatus(*input_path,
                        gui::properties_truth::TruthStatus::Missing),
              "DataConvert without input_path or upstream input should be visible");
        const auto* output_path = FindProperty(report, "output_path");
        Check(output_path != nullptr,
              "DataConvert should surface output_path truth");
        Check(HasStatus(*output_path,
                        gui::properties_truth::TruthStatus::Missing),
              "DataConvert missing output_path should be visible");
    }

    {
        auto source = MakeNode(1, gui::NodeType::DataInput, "Input");
        AddOutput(source, 10, "Data");
        auto convert = MakeNode(2, gui::NodeType::DataConvert, "Convert");
        AddInput(convert, 20, "Input");
        convert.parameters["output_path"] = "converted.parquet";

        std::vector<gui::MLNode> nodes = {source, convert};
        std::vector<gui::NodeLink> links = {
            {1, 1, 10, 2, 20},
        };

        const auto report = gui::properties_truth::ResolveNodeTruth(
            nodes.back(),
            gui::properties_truth::NodeTruthContext{&nodes, &links});
        const auto* input_path = FindProperty(report, "input_path");
        Check(input_path != nullptr,
              "connected DataConvert should still surface input source truth");
        Check(!HasStatus(*input_path,
                         gui::properties_truth::TruthStatus::Missing),
              "connected DataConvert should not require input_path");
        const auto* result = FindProperty(report, "convert_result");
        Check(result != nullptr,
              "DataConvert should surface runtime conversion result truth");
        Check(result->message.find("ds_dataconvert_") != std::string::npos,
              "DataConvert runtime result should name registered dataset pattern");
    }

    {
        auto deploy = MakeNode(2, gui::NodeType::DeployToNodeEditorNode,
                               "Deploy");

        const auto report = gui::properties_truth::ResolveNodeTruth(deploy);
        const auto* name = FindProperty(report, "name");
        Check(name != nullptr,
              "DeployToNodeEditor should surface deployment name truth");
        Check(name->effective_value == "deployed_2",
              "DeployToNodeEditor should default to deployed_<node id>");
        const auto* result = FindProperty(report, "deployment_result");
        Check(result != nullptr,
              "DeployToNodeEditor should surface runtime result truth");
        Check(result->message.find("deployment_dataset") != std::string::npos,
              "DeployToNodeEditor truth should describe deployment context fields");
    }

    {
        auto profiler = MakeNode(2, gui::NodeType::DataProfiler,
                                 "Profiler");
        profiler.parameters["minimal"] = "true";

        const auto report = gui::properties_truth::ResolveNodeTruth(profiler);
        const auto* minimal = FindProperty(report, "minimal");
        Check(minimal != nullptr,
              "DataProfiler should surface minimal mode truth");
        Check(HasStatus(*minimal,
                        gui::properties_truth::TruthStatus::Unsupported),
              "DataProfiler minimal=true should be marked unsupported");
        const auto* schema = FindProperty(report, "profile_report_schema");
        Check(schema != nullptr,
              "DataProfiler should surface report schema truth");
        Check(schema->effective_value.find("null_count") != std::string::npos,
              "DataProfiler schema truth should name emitted columns");
    }

    {
        auto predictor = MakeNode(2, gui::NodeType::TreeModelPredictor,
                                  "Tree Predict");

        const auto report = gui::properties_truth::ResolveNodeTruth(predictor);
        const auto* model_path = FindProperty(report, "model_path");
        Check(model_path != nullptr,
              "TreeModelPredictor should surface model_path truth");
        Check(HasStatus(*model_path,
                        gui::properties_truth::TruthStatus::Missing),
              "TreeModelPredictor missing model_path should be visible");
        const auto* feature_cols = FindProperty(report, "feature_cols");
        Check(feature_cols != nullptr &&
                  feature_cols->effective_value == "artifact feature order",
              "TreeModelPredictor empty feature_cols should use artifact order truth");
        const auto* inference = FindProperty(report, "inference_result");
        Check(inference != nullptr,
              "TreeModelPredictor should surface inference result truth");
        Check(inference->message.find("PipelineOperatorFactory") !=
                  std::string::npos,
              "TreeModelPredictor truth should describe operator-factory routing");
    }

    {
        auto input = MakeNode(1, gui::NodeType::DataInput, "Text input");
        input.parameters["file_category"] = "text";
        input.parameters["dataset_name"] = "sentiment";
        input.parameters["text_label_column"] = "status";

        gui::properties_truth::DatasetTruthFact fact;
        fact.dataset_name = "sentiment";
        fact.backing_store = "TextDataset";
        fact.found = true;
        fact.has_labels = true;
        fact.has_label_column_metadata = true;
        fact.label_column = "status";
        fact.has_class_count = true;
        fact.class_count = 0;
        std::vector<gui::properties_truth::DatasetTruthFact> facts = {fact};

        const auto report = gui::properties_truth::ResolveNodeTruth(
            input,
            gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        Check(report.properties.size() == 2,
              "DataInput with dataset fact should expose class and label truth");
        Check(report.properties[0].canonical_key == "dataset_class_count",
              "dataset classes should be surfaced before label truth");
        Check(report.properties[0].effective_value == "0",
              "zero registered class count should be visible");
        Check(HasStatus(report.properties[0],
                        gui::properties_truth::TruthStatus::Missing),
              "labeled dataset with zero classes should be a truth issue");
        Check(report.has_issue,
              "zero-class labeled dataset should mark report as issue");
    }

    {
        // A time-to-event table: the Event column beside the Label column,
        // Missing when the loaded table lacks it.
        auto input = MakeNode(1, gui::NodeType::DataInput, "Rows");
        input.parameters["file_category"] = "tabular";
        input.parameters["dataset_name"] = "rows";
        input.parameters["label_column"] = "duration";
        input.parameters["event_column"] = "event";
        gui::properties_truth::DatasetTruthFact fact;
        fact.dataset_name = "rows";
        fact.backing_store = "ArrowDataset";
        fact.found = true;
        fact.rows = 40;
        fact.columns = {"x1", "duration", "event"};
        std::vector<gui::properties_truth::DatasetTruthFact> facts = {fact};
        auto report = gui::properties_truth::ResolveNodeTruth(
            input, gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        const auto event_row = [](const gui::properties_truth::NodeTruthReport& r) {
            for (const auto& p : r.properties)
                if (p.canonical_key == "event_column") return &p;
            return static_cast<const gui::properties_truth::PropertyTruth*>(nullptr);
        };
        const auto* row = event_row(report);
        Check(row && row->label == "Event column" && row->effective_value == "event" &&
                  !HasStatus(*row, gui::properties_truth::TruthStatus::Missing),
              "the Event column shows beside the label");
        facts[0].columns = {"x1", "duration"};
        report = gui::properties_truth::ResolveNodeTruth(
            input, gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        row = event_row(report);
        Check(row && HasStatus(*row, gui::properties_truth::TruthStatus::Missing),
              "an Event column the table lacks is Missing");
        input.parameters.erase("event_column");
        report = gui::properties_truth::ResolveNodeTruth(
            input, gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        Check(!event_row(report), "no Event column row without one");
    }

    {
        // An image folder is labelled by its class folders or labels CSV: no
        // "Label column" row, before or after loading.
        auto input = MakeNode(1, gui::NodeType::DataInput, "Image input");
        input.parameters["file_category"] = "image";
        input.parameters["dataset_name"] = "cat_dog";
        input.parameters["labels_csv"] = "cat_dog.csv";

        const auto unloaded = gui::properties_truth::ResolveNodeTruth(input, gui::properties_truth::NodeTruthContext{});
        Check(unloaded.properties.empty() && !unloaded.has_issue, "unloaded image input has no label column row");

        gui::properties_truth::DatasetTruthFact fact;
        fact.dataset_name = "cat_dog";
        fact.backing_store = "ImageDataset";
        fact.found = true;
        fact.rows = 25000;
        fact.has_labels = true;
        fact.has_class_count = true;
        fact.class_count = 2;
        std::vector<gui::properties_truth::DatasetTruthFact> facts = {fact};
        const auto report = gui::properties_truth::ResolveNodeTruth(
            input, gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        Check(report.properties.size() == 1 && report.properties[0].canonical_key == "dataset_class_count",
              "loaded image input shows its classes only");
        Check(!report.has_issue, "loaded image input with classes has no issue");
    }

    {
        // So is a folder of recordings.
        auto input = MakeNode(1, gui::NodeType::DataInput, "Audio input");
        input.parameters["file_category"] = "audio";
        input.parameters["dataset_name"] = "spoken_digits";

        const auto unloaded = gui::properties_truth::ResolveNodeTruth(input, gui::properties_truth::NodeTruthContext{});
        Check(unloaded.properties.empty() && !unloaded.has_issue, "unloaded audio input has no label column row");

        gui::properties_truth::DatasetTruthFact fact;
        fact.dataset_name = "spoken_digits";
        fact.backing_store = "AudioDataset";
        fact.found = true;
        fact.rows = 400;
        fact.has_labels = true;
        fact.has_class_count = true;
        fact.class_count = 10;
        std::vector<gui::properties_truth::DatasetTruthFact> facts = {fact};
        const auto report = gui::properties_truth::ResolveNodeTruth(
            input, gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        Check(report.properties.size() == 1 && report.properties[0].canonical_key == "dataset_class_count" &&
                  !report.has_issue,
              "loaded audio input shows its classes only, no missing label column");
    }

    {
        // A paired speech file: its columns and durations, no label column and
        // no classes. It trains through its pins: no row says it cannot; in
        // Align mode the durations pin wired is refused in Compile's words
        // (A1), and a column with an aligner in the graph too (A2).
        auto input = MakeNode(1, gui::NodeType::DataInput, "Speech input");
        input.parameters["file_category"] = "paired_speech";
        input.parameters["dataset_name"] = "speech";
        input.parameters["audio_text_col"] = "transcript";
        input.parameters["audio_durations"] = "column";
        input.parameters["audio_durations_col"] = "frames";
        input.parameters["label_column"] = "";

        const auto unloaded = gui::properties_truth::ResolveNodeTruth(input, gui::properties_truth::NodeTruthContext{});
        Check(!FindProperty(unloaded, "label_column") && !FindProperty(unloaded, "dataset_class_count"),
              "paired speech: no label column and no classes");
        const auto* category = FindProperty(unloaded, "file_category");
        const auto* text = FindProperty(unloaded, "audio_text_col");
        const auto* speaker = FindProperty(unloaded, "audio_speaker_col");
        const auto* durations = FindProperty(unloaded, "audio_durations");
        Check(category && category->effective_value == "Paired speech" && text && text->effective_value == "transcript" &&
                  speaker && speaker->effective_value == "found by its name, or none" && durations &&
                  durations->effective_value == "from the column 'frames'",
              "paired speech: the category, the picked text column, a speaker found by name, the durations' column");
        const auto* counted = FindProperty(unloaded, "audio_durations_unit");
        auto counted_input = input;
        counted_input.parameters["audio_durations_unit"] = "frames";
        counted_input.parameters["audio_durations_hop"] = "256";
        counted_input.parameters["audio_durations_rate"] = "22050";
        const auto other = gui::properties_truth::ResolveNodeTruth(counted_input, gui::properties_truth::NodeTruthContext{});
        const auto* converted = FindProperty(other, "audio_durations_unit");
        Check(counted && counted->effective_value == "this Mel's frames" && converted &&
                  converted->effective_value == "256-sample frames at 22050 Hz" &&
                  converted->message.find("converts") != std::string::npos,
              "paired speech: what the durations are counted in, and that the Engine converts them");
        Check(!FindProperty(unloaded, "paired_speech_training") && durations &&
                  !HasStatus(*durations, gui::properties_truth::TruthStatus::Unsupported) &&
                  durations->message.find("aligner") == std::string::npos,
              "paired speech: no row says it cannot train; durations from a column say nothing they cannot do");
        // Align mode: Unsupported only while the durations pin of a Data
        // Loader it reaches is wired (A1); unwired, a plain value saying a
        // Monotonic Alignment node finds them, by name when there is one.
        auto align_input = input;
        align_input.parameters["audio_durations"] = "align";
        gui::NodePin dataset;
        dataset.id = 10;
        dataset.name = "Dataset";
        align_input.outputs.push_back(dataset);
        auto loader = MakeNode(3, gui::NodeType::DataLoader, "Loader");
        loader.parameters[gui::kBatchPartsParameter] = gui::kPairedSpeechBatchParts;
        gui::NodePin partitions;
        partitions.id = 30;
        partitions.name = "Partitions";
        partitions.is_input = true;
        loader.inputs.push_back(partitions);
        for (const char* name : {"text", "speaker", "audio", "durations"}) {
            gui::NodePin pin;
            pin.id = 11 + static_cast<int>(loader.outputs.size());
            pin.name = name;
            loader.outputs.push_back(pin);
        }
        const std::vector<gui::MLNode> canvas = {align_input, MakeNode(2, gui::NodeType::Dense, "Dense"), loader};
        const std::vector<gui::NodeLink> text_only = {{3, 1, 10, 3, 30}, {1, 3, 11, 2, 21}};
        const auto align = gui::properties_truth::ResolveNodeTruth(
            align_input, gui::properties_truth::NodeTruthContext{&canvas, &text_only});
        const auto* aligned = FindProperty(align, "audio_durations");
        Check(!FindProperty(align, "audio_durations_unit"), "paired speech, Align: no durations column is counted in anything");
        Check(aligned && aligned->effective_value == "align in the Engine" &&
                  !HasStatus(*aligned, gui::properties_truth::TruthStatus::Unsupported) &&
                  aligned->message == "Align: a Monotonic Alignment node in the graph finds each character's frames "
                                      "while training; the Data Loader's durations pin gives nothing in this mode.",
              "paired speech in Align mode, durations pin unwired: a plain value saying what gives them: " +
                  (aligned ? aligned->message : std::string("(no row)")));
        {
            std::vector<gui::MLNode> with_aligner = canvas;
            with_aligner.push_back(MakeNode(4, gui::NodeType::MonotonicAlignment, "Aligner"));
            const auto named = gui::properties_truth::ResolveNodeTruth(
                align_input, gui::properties_truth::NodeTruthContext{&with_aligner, &text_only});
            const auto* by_aligner = FindProperty(named, "audio_durations");
            Check(by_aligner && !HasStatus(*by_aligner, gui::properties_truth::TruthStatus::Unsupported) &&
                      by_aligner->message == "Align: Monotonic Alignment 'Aligner' finds each character's frames "
                                             "while training; the Data Loader's durations pin gives nothing in this "
                                             "mode.",
                  "paired speech in Align mode with an aligner: a plain row naming it: " +
                      (by_aligner ? by_aligner->message : std::string("(no row)")));
            const auto column_with_aligner = gui::properties_truth::ResolveNodeTruth(
                input, gui::properties_truth::NodeTruthContext{&with_aligner, &text_only});
            const auto* both = FindProperty(column_with_aligner, "audio_durations");
            Check(both && HasStatus(*both, gui::properties_truth::TruthStatus::Unsupported) &&
                      both->message == "Monotonic Alignment 'Aligner' finds the durations, and 'Speech input' reads "
                                       "them from the column 'frames': choose Align on 'Speech input', or remove the "
                                       "Monotonic Alignment node.",
                  "durations from a column with an aligner in the graph: refused in Compile's words: " +
                      (both ? both->message : std::string("(no row)")));
        }
        const auto no_links = gui::properties_truth::ResolveNodeTruth(align_input, gui::properties_truth::NodeTruthContext{});
        Check(FindProperty(no_links, "audio_durations") &&
                  !HasStatus(*FindProperty(no_links, "audio_durations"), gui::properties_truth::TruthStatus::Unsupported),
              "paired speech in Align mode with no links known: not Unsupported");
        const std::vector<gui::NodeLink> durations_wired = {{3, 1, 10, 3, 30}, {1, 3, 11, 2, 21}, {2, 3, 14, 2, 21}};
        const auto wired = gui::properties_truth::ResolveNodeTruth(
            align_input, gui::properties_truth::NodeTruthContext{&canvas, &durations_wired});
        const auto* refused = FindProperty(wired, "audio_durations");
        Check(refused && refused->effective_value == "align in the Engine" &&
                  HasStatus(*refused, gui::properties_truth::TruthStatus::Unsupported) &&
                  refused->message == "In Align mode the durations come from a Monotonic Alignment node, not from "
                                      "'Speech input': wire the Monotonic Alignment node's Durations output where the "
                                      "durations pin goes, or choose From a column on 'Speech input'.",
              "paired speech in Align mode, its Data Loader's durations pin wired: Unsupported, in Compile's words "
              "(A1)");
        // A Data Loader it does not reach does not count.
        const std::vector<gui::NodeLink> other_loader = {{1, 3, 11, 2, 21}, {2, 3, 14, 2, 21}};
        const auto unreached = gui::properties_truth::ResolveNodeTruth(
            align_input, gui::properties_truth::NodeTruthContext{&canvas, &other_loader});
        Check(FindProperty(unreached, "audio_durations") &&
                  !HasStatus(*FindProperty(unreached, "audio_durations"), gui::properties_truth::TruthStatus::Unsupported),
              "the durations pin of a Data Loader the Data Input does not reach: not Unsupported");
        // The Data Loader's batch_parts is current, not stale.
        const auto loader_truth = gui::properties_truth::ResolveNodeTruth(
            loader, gui::properties_truth::NodeTruthContext{&canvas, &durations_wired});
        const auto parts = std::find_if(loader_truth.raw_parameters.begin(), loader_truth.raw_parameters.end(),
                                        [](const auto& raw) { return raw.key == gui::kBatchPartsParameter; });
        Check(parts != loader_truth.raw_parameters.end() &&
                  !HasStatus(*parts, gui::properties_truth::TruthStatus::Stale),
              "a Data Loader's batch_parts is not stale");
        // The pin contract the data nodes' pins are built from is current on
        // each of them, not stale.
        for (const auto type : {gui::NodeType::DataInput, gui::NodeType::DataSplit, gui::NodeType::DataLoader}) {
            auto data_node = MakeNode(9, type, "Data node");
            data_node.parameters["data_boundary_pin_contract"] = "dataset.v2";
            const auto truth = gui::properties_truth::ResolveNodeTruth(data_node, gui::properties_truth::NodeTruthContext{});
            const auto contract = std::find_if(truth.raw_parameters.begin(), truth.raw_parameters.end(),
                                               [](const auto& raw) { return raw.key == "data_boundary_pin_contract"; });
            Check(contract != truth.raw_parameters.end() &&
                      !HasStatus(*contract, gui::properties_truth::TruthStatus::Stale),
                  "the data boundary pin contract is not stale on a data node");
        }
        auto dense_node = MakeNode(10, gui::NodeType::Dense, "Dense");
        dense_node.parameters["data_boundary_pin_contract"] = "dataset.v2";
        const auto dense_truth = gui::properties_truth::ResolveNodeTruth(dense_node, gui::properties_truth::NodeTruthContext{});
        const auto stray = std::find_if(dense_truth.raw_parameters.begin(), dense_truth.raw_parameters.end(),
                                        [](const auto& raw) { return raw.key == "data_boundary_pin_contract"; });
        Check(stray != dense_truth.raw_parameters.end() && HasStatus(*stray, gui::properties_truth::TruthStatus::Stale),
              "the same key on a layer is stale");

        // What the Data Input dialog says of the source (a CyxCloud file, a
        // download's From line) is current on a Data Input only.
        for (const char* key : {"cloud_dataset_id", "cloud_size_bytes", "hub_provider", "hub_file"}) {
            for (const auto type : {gui::NodeType::DataInput, gui::NodeType::Dense}) {
                auto source_node = MakeNode(11, type, "Source node");
                source_node.parameters[key] = "value";
                const auto truth = gui::properties_truth::ResolveNodeTruth(source_node, gui::properties_truth::NodeTruthContext{});
                const auto raw = std::find_if(truth.raw_parameters.begin(), truth.raw_parameters.end(),
                                              [key](const auto& parameter) { return parameter.key == key; });
                Check(raw != truth.raw_parameters.end() &&
                          HasStatus(*raw, gui::properties_truth::TruthStatus::Stale) == (type == gui::NodeType::Dense),
                      std::string(key) + " is stale on a layer and not on a Data Input");
            }
        }

        gui::properties_truth::DatasetTruthFact fact;
        fact.dataset_name = "speech";
        fact.backing_store = "PairedSpeech";
        fact.found = true;
        fact.rows = 398;
        fact.has_class_count = true;
        std::vector<gui::properties_truth::DatasetTruthFact> facts = {fact};
        const auto loaded = gui::properties_truth::ResolveNodeTruth(
            input, gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        const auto* rows = FindProperty(loaded, "dataset_rows");
        Check(rows && rows->effective_value == "398" && !FindProperty(loaded, "dataset_class_count"),
              "paired speech loaded: its recordings, no classes");

        facts.front().found = false;
        facts.front().rows = 0;
        const auto reopened = gui::properties_truth::ResolveNodeTruth(
            input, gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        Check(!FindProperty(reopened, "dataset_rows"), "paired speech not loaded yet: no count of 0 recordings");
    }

    {
        auto input = MakeNode(1, gui::NodeType::DataInput, "Tabular input");
        input.parameters["dataset_name"] = "table";
        input.parameters["label_column"] = "missing";

        gui::properties_truth::DatasetTruthFact fact;
        fact.dataset_name = "table";
        fact.backing_store = "Arrow";
        fact.found = true;
        fact.columns = {"text", "status"};
        std::vector<gui::properties_truth::DatasetTruthFact> facts = {fact};

        const auto report = gui::properties_truth::ResolveNodeTruth(
            input,
            gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        const auto& label = report.properties.back();
        Check(label.canonical_key == "label_column",
              "tabular input should use label_column as canonical key");
        Check(HasStatus(label, gui::properties_truth::TruthStatus::Missing),
              "missing label column should be visible");
    }

    {
        auto input = MakeNode(1, gui::NodeType::DataInput, "Text input");
        input.parameters["file_category"] = "text";
        input.parameters["text_label_column"] = "status";
        input.parameters["label_column"] = "sentiment";

        const auto report = gui::properties_truth::ResolveNodeTruth(input);
        const auto& label = report.properties.front();
        Check(label.effective_value == "status",
              "canonical text label should win over alias");
        Check(HasStatus(label, gui::properties_truth::TruthStatus::Conflicting),
              "conflicting label aliases should be visible");
        Check(report.has_issue,
              "conflicting aliases should mark report as an issue");
    }

    {
        auto input = MakeNode(1, gui::NodeType::DataInput, "Input");
        input.parameters["dataset_name"] = "current";
        input.parameters["dataset"] = "legacy";

        const auto report = gui::properties_truth::ResolveNodeTruth(input);
        const auto* raw_dataset = FindRaw(report, "dataset");
        Check(raw_dataset != nullptr,
              "legacy dataset parameter should appear in raw mapping");
        Check(HasStatus(*raw_dataset, gui::properties_truth::TruthStatus::Stale),
              "redundant legacy dataset parameter should be marked stale");
        Check(raw_dataset->cleanup_allowed,
              "legacy dataset should be cleanup-safe when dataset_name is set");
        Check(raw_dataset->cleanup_reason.find("dataset_name") != std::string::npos,
              "cleanup reason should explain dataset_name precedence");
    }

    {
        auto input = MakeNode(1, gui::NodeType::DataInput, "Legacy input");
        input.parameters["dataset"] = "legacy";

        const auto report = gui::properties_truth::ResolveNodeTruth(input);
        const auto* raw_dataset = FindRaw(report, "dataset");
        Check(raw_dataset != nullptr,
              "legacy-only dataset parameter should appear in raw mapping");
        Check(raw_dataset->maps_to == "dataset_name",
              "legacy-only dataset parameter should map to canonical dataset_name");
        Check(HasStatus(*raw_dataset, gui::properties_truth::TruthStatus::AliasUsed),
              "legacy-only dataset parameter should be marked alias-used");
        Check(!raw_dataset->cleanup_allowed,
              "legacy-only dataset parameter should not be cleanup-safe");
    }

    {
        auto input = MakeNode(1, gui::NodeType::DataInput, "Legacy input");
        input.parameters["dataset"] = "legacy_text";
        input.parameters["label_column"] = "status";

        gui::properties_truth::DatasetTruthFact fact;
        fact.dataset_name = "legacy_text";
        fact.backing_store = "TextDataset";
        fact.found = true;
        fact.has_labels = true;
        fact.has_class_count = true;
        fact.class_count = 2;
        std::vector<gui::properties_truth::DatasetTruthFact> facts = {fact};

        const auto report = gui::properties_truth::ResolveNodeTruth(
            input,
            gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        const auto* classes = FindProperty(report, "dataset_class_count");
        Check(classes != nullptr,
              "legacy dataset key should still resolve dataset facts");
        Check(classes->effective_value == "2",
              "legacy dataset key should expose loaded class count");
    }

    {
        auto tfidf = MakeNode(2, gui::NodeType::TFIDFVectorizer, "TF-IDF");
        const auto report = gui::properties_truth::ResolveNodeTruth(tfidf);
        const auto* text_col = FindProperty(report, "text_col");
        Check(text_col != nullptr,
              "TF-IDF should surface required text_col truth");
        Check(HasStatus(*text_col, gui::properties_truth::TruthStatus::Missing),
              "missing TF-IDF text_col should be visible");
        const auto* width = FindProperty(report, "max_features");
        Check(width != nullptr,
              "TF-IDF width should use max_features");
        Check(width->effective_value == "2000",
              "missing TF-IDF max_features should default to 2000");
        Check(HasStatus(*width, gui::properties_truth::TruthStatus::Defaulted),
              "missing TF-IDF max_features should be marked defaulted");
    }

    {
        auto tfidf = MakeNode(2, gui::NodeType::TFIDFVectorizer, "TF-IDF");
        tfidf.parameters["max_features"] = "0";

        const auto report = gui::properties_truth::ResolveNodeTruth(tfidf);
        const auto* width = FindProperty(report, "max_features");
        Check(width != nullptr,
              "TF-IDF should surface max_features truth");
        Check(HasStatus(*width,
                        gui::properties_truth::TruthStatus::Missing),
              "invalid TF-IDF max_features should be visible");
        Check(width->message.find(">= 1") != std::string::npos,
              "invalid TF-IDF max_features should explain the lower bound");
        Check(report.has_issue,
              "invalid TF-IDF max_features should mark report as issue");
    }

    {
        auto scaler = MakeNode(2, gui::NodeType::MinMaxScaler, "MinMax");
        scaler.parameters["min"] = "2";
        scaler.parameters["max"] = "1";

        const auto report = gui::properties_truth::ResolveNodeTruth(scaler);
        const auto* max_value = FindProperty(report, "max");
        Check(max_value != nullptr,
              "MinMaxScaler should surface target max truth");
        Check(HasStatus(*max_value, gui::properties_truth::TruthStatus::Missing),
              "MinMaxScaler max <= min should be visible");
        Check(max_value->message.find("greater than min") != std::string::npos,
              "MinMaxScaler range issue should explain ordering");
        Check(report.has_issue,
              "invalid MinMaxScaler range should mark report as issue");
    }

    {
        auto robust = MakeNode(2, gui::NodeType::RobustScaler, "Robust");
        robust.parameters["quantile_min"] = "80";
        robust.parameters["quantile_max"] = "50";

        const auto report = gui::properties_truth::ResolveNodeTruth(robust);
        const auto* qmax = FindProperty(report, "quantile_max");
        Check(qmax != nullptr,
              "RobustScaler should surface upper quantile truth");
        Check(HasStatus(*qmax, gui::properties_truth::TruthStatus::Missing),
              "RobustScaler invalid quantile ordering should be visible");
        Check(qmax->message.find("greater than quantile_min") != std::string::npos,
              "RobustScaler range issue should explain ordering");
    }

    {
        auto label = MakeNode(2, gui::NodeType::LabelEncoder, "Label");

        const auto report = gui::properties_truth::ResolveNodeTruth(label);
        const auto* column = FindProperty(report, "column");
        Check(column != nullptr,
              "LabelEncoder should surface required column truth");
        Check(HasStatus(*column, gui::properties_truth::TruthStatus::Missing),
              "missing LabelEncoder column should be visible");
    }

    {
        auto ordinal = MakeNode(2, gui::NodeType::OrdinalEncoder, "Ordinal");
        ordinal.parameters["columns"] = "city";
        ordinal.parameters["categories"] = "manual";

        const auto report = gui::properties_truth::ResolveNodeTruth(ordinal);
        const auto* categories = FindProperty(report, "categories");
        Check(categories != nullptr,
              "OrdinalEncoder should surface category ordering truth");
        Check(HasStatus(*categories,
                        gui::properties_truth::TruthStatus::Unsupported),
              "unsupported OrdinalEncoder category ordering should be visible");
        Check(report.has_issue,
              "unsupported OrdinalEncoder category ordering should mark report as issue");
    }

    {
        auto target = MakeNode(2, gui::NodeType::TargetEncoder, "Target");
        target.parameters["columns"] = "city";
        target.parameters["smoothing"] = "-1";

        const auto report = gui::properties_truth::ResolveNodeTruth(target);
        const auto* target_col = FindProperty(report, "target_col");
        Check(target_col != nullptr,
              "TargetEncoder should surface required target_col truth");
        Check(HasStatus(*target_col,
                        gui::properties_truth::TruthStatus::Missing),
              "missing TargetEncoder target_col should be visible");
        const auto* smoothing = FindProperty(report, "smoothing");
        Check(smoothing != nullptr,
              "TargetEncoder should surface smoothing truth");
        Check(HasStatus(*smoothing,
                        gui::properties_truth::TruthStatus::Missing),
              "negative TargetEncoder smoothing should be visible");
    }

    {
        auto outlier = MakeNode(2, gui::NodeType::OutlierDetector, "Outlier");
        outlier.parameters["method"] = "lof";
        outlier.parameters["action"] = "winsor";

        const auto report = gui::properties_truth::ResolveNodeTruth(outlier);
        const auto* method = FindProperty(report, "method");
        Check(method != nullptr,
              "OutlierDetector should surface method truth");
        Check(HasStatus(*method,
                        gui::properties_truth::TruthStatus::Unsupported),
              "unsupported OutlierDetector method should be visible");
        const auto* action = FindProperty(report, "action");
        Check(action != nullptr,
              "OutlierDetector should surface action truth");
        Check(HasStatus(*action,
                        gui::properties_truth::TruthStatus::Unsupported),
              "unsupported OutlierDetector action should be visible");

        // The actions and rules the operator ships (TOFIX129 D7a G2) are supported.
        outlier.parameters["method"] = "modified_z";
        outlier.parameters["action"] = "remove";
        const auto shipped = gui::properties_truth::ResolveNodeTruth(outlier);
        Check(!HasStatus(*FindProperty(shipped, "method"), gui::properties_truth::TruthStatus::Unsupported) &&
                  !HasStatus(*FindProperty(shipped, "action"), gui::properties_truth::TruthStatus::Unsupported),
              "modified_z and remove are shipped OutlierDetector settings");
    }

    {
        auto count = MakeNode(2, gui::NodeType::CountVectorizer, "Count");
        count.parameters["text_col"] = "text";
        count.parameters["ngram_max"] = "4";

        const auto report = gui::properties_truth::ResolveNodeTruth(count);
        const auto* ngram_max = FindProperty(report, "ngram_max");
        Check(ngram_max != nullptr,
              "CountVectorizer should surface ngram_max truth");
        Check(HasStatus(*ngram_max,
                        gui::properties_truth::TruthStatus::Unsupported),
              "CountVectorizer ngram_max > 3 should be visible");
        const auto* binary = FindProperty(report, "binary");
        Check(binary != nullptr,
              "CountVectorizer should surface binary-count truth");
        Check(binary->effective_value == "false",
              "CountVectorizer binary should default to false");
    }

    {
        auto count = MakeNode(2, gui::NodeType::CountVectorizer, "Count");
        count.parameters["text_col"] = "text";
        count.parameters["ngram_range"] = "1,2";
        count.parameters["ngram_min"] = "3";
        count.parameters["ngram_max"] = "3";

        const auto report = gui::properties_truth::ResolveNodeTruth(count);
        const auto* ngram_min = FindProperty(report, "ngram_min");
        const auto* ngram_max = FindProperty(report, "ngram_max");
        Check(ngram_min != nullptr && ngram_min->effective_value == "1" &&
                  ngram_max != nullptr && ngram_max->effective_value == "2",
              "ngram_range should override legacy ngram_min/ngram_max in truth diagnostics");
    }

    {
        auto tokenizer = MakeNode(2, gui::NodeType::TextTokenizer, "Tokenizer");
        tokenizer.parameters["max_length"] = "128";
        const auto report = gui::properties_truth::ResolveNodeTruth(tokenizer);
        const auto& width = report.properties.front();
        Check(width.canonical_key == "max_length",
              "TextTokenizer compiled width should use max_length");
        Check(width.effective_value == "128",
              "TextTokenizer compiled width should resolve from max_length");
        Check(width.owner == gui::properties_truth::TruthOwner::Compiler,
              "TextTokenizer max_length should be compiler-owned truth");
        Check(HasStatus(width, gui::properties_truth::TruthStatus::RequiresDialog),
              "TextTokenizer remains dialog-backed for full configuration");
    }

    {
        auto metrics = MakeNode(2, gui::NodeType::RegressionMetricsNode, "Metrics");
        metrics.parameters["actual_col"] = "y";

        const auto report = gui::properties_truth::ResolveNodeTruth(metrics);
        const auto* predicted = FindProperty(report, "predicted_col");
        Check(predicted != nullptr,
              "RegressionMetrics should surface predicted_col truth");
        Check(HasStatus(*predicted,
                        gui::properties_truth::TruthStatus::Missing),
              "missing RegressionMetrics predicted_col should be visible");
        const auto* metric_list = FindProperty(report, "metrics");
        Check(metric_list != nullptr,
              "RegressionMetrics should surface metrics truth");
        Check(metric_list->effective_value == "mse,rmse,mae,r2",
              "RegressionMetrics should default to runtime metric list");
    }

    {
        auto roc = MakeNode(2, gui::NodeType::ROCCurveNode, "ROC");
        roc.parameters["actual_col"] = "label";

        const auto report = gui::properties_truth::ResolveNodeTruth(roc);
        const auto* score = FindProperty(report, "score_col");
        Check(score != nullptr,
              "ROCCurve should surface score_col truth");
        Check(HasStatus(*score, gui::properties_truth::TruthStatus::Missing),
              "missing ROCCurve score_col should be visible");
    }

    {
        auto adam = MakeNode(2, gui::NodeType::Adam, "Adam");
        adam.parameters["lr"] = "0.005";
        adam.parameters["beta1"] = "0.8";

        const auto report = gui::properties_truth::ResolveNodeTruth(adam);
        const auto* lr = FindProperty(report, "learning_rate");
        Check(lr != nullptr,
              "Adam should surface canonical learning_rate truth");
        Check(lr->source_key == "lr",
              "Adam should map legacy lr alias to learning_rate");
        Check(HasStatus(*lr, gui::properties_truth::TruthStatus::AliasUsed),
              "Adam legacy lr should be marked alias-used");
        const auto* beta1 = FindProperty(report, "beta1");
        Check(beta1 != nullptr,
              "Adam should surface runtime beta1 truth when present");
        Check(HasStatus(*beta1, gui::properties_truth::TruthStatus::OK),
              "Adam beta1 should be runtime-owned after optimizer construction applies it");
        const auto* epsilon = FindProperty(report, "epsilon");
        Check(epsilon != nullptr &&
                  HasStatus(*epsilon,
                            gui::properties_truth::TruthStatus::Defaulted),
              "Adam should expose the runtime epsilon default");
    }

    {
        using gui::properties_truth::TruthStatus;
        auto adamw = MakeNode(2, gui::NodeType::AdamW, "AdamW");
        auto rejected = [&](const std::string& key) {
            const auto report = gui::properties_truth::ResolveNodeTruth(adamw);
            const auto* setting = FindProperty(report, key);
            return setting && HasStatus(*setting, TruthStatus::Missing);
        };
        adamw.parameters = {{"lr", "1e100"}, {"epsilon", "1e-100"},
                            {"beta1", "0.9999999999"}, {"beta2", "0.99999994"}};
        Check(rejected("learning_rate"), "legacy lr must fit Float32");
        Check(rejected("epsilon"), "epsilon must stay positive in Float32");
        Check(rejected("beta1"), "beta1 rounds to 1 in Float32");
        Check(!rejected("beta2"), "Float32 just below 1 is valid");
        adamw.parameters = {{"learning_rate", "1e20"}, {"weight_decay", "1e20"}};
        Check(rejected("weight_decay"), "AdamW decay factor must fit Float32");
        adamw.parameters["learning_rate"] = "1e-21";
        Check(!rejected("weight_decay"), "AdamW accepts the corrected decay factor");
    }

    {
        auto sgd = MakeNode(2, gui::NodeType::SGD, "SGD");
        sgd.parameters["learning_rate"] = "0";
        sgd.parameters["momentum"] = "0.9";
        sgd.parameters["weight_decay"] = "0.0005";

        const auto report = gui::properties_truth::ResolveNodeTruth(sgd);
        const auto* decay = FindProperty(report, "weight_decay");
        Check(decay != nullptr && !HasStatus(*decay, gui::properties_truth::TruthStatus::Unsupported),
              "SGD weight decay is a runtime setting, not an unsupported one");
        Check(FindProperty(report, "nesterov") != nullptr && FindProperty(report, "weight_decay_exclude") != nullptr,
              "SGD should surface nesterov and weight_decay_exclude truth");
        const auto* lr = FindProperty(report, "learning_rate");
        Check(lr != nullptr,
              "SGD should surface learning_rate truth");
        Check(HasStatus(*lr, gui::properties_truth::TruthStatus::Missing),
              "SGD learning_rate <= 0 should be visible");
        const auto* momentum = FindProperty(report, "momentum");
        Check(momentum != nullptr,
              "SGD should surface runtime momentum truth when present");
        Check(HasStatus(*momentum, gui::properties_truth::TruthStatus::OK),
              "SGD momentum should be runtime-owned after optimizer construction applies it");
    }

    {
        using gui::NodeType;
        using gui::properties_truth::TruthOwner;
        using gui::properties_truth::TruthStatus;
        struct Edit {
            NodeType type;
            const char* key;
            const char* value;
            const char* invalid;
        };
        const Edit edits[] = {
            {NodeType::Adadelta, "rho", "0.88", "1"},
            {NodeType::LAMB, "weight_decay", "0.02", "-1"},
            {NodeType::Lion, "beta2", "0.995", "0.999999999"},
            {NodeType::Adamax, "epsilon", "1.23e-9", "1e-100"},
            {NodeType::RAdam, "beta1", "0.95", "nan"},
            {NodeType::Adafactor, "epsilon", "2e-7", "1e-30"},
            {NodeType::Muon, "ns_steps", "7", "2.5"},
            {NodeType::ASGD, "t0", "100", "-2"},
            {NodeType::Rprop, "min_step", "0.00002", "51"},
            {NodeType::LARS, "trust_coefficient", "0.02", "0"}
        };
        auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
        registry.Initialize();
        int node_id = 1, pin_id = 1;
        for (const auto& edit : edits) {
            const auto* metadata = registry.GetMetadata(edit.type);
            Check(metadata && gui::properties_truth::HasSpecializedTruthCoverage(edit.type),
                  "optimizer is missing its Properties contract");
            auto node = gui::CreateGraphNode(edit.type, metadata->name, node_id, pin_id);
            const auto defaults = gui::properties_truth::ResolveNodeTruth(MakeNode(2, edit.type, metadata->name));
            for (const auto& field : metadata->parameters) {
                const auto* truth = FindProperty(defaults, field.name);
                const auto where = metadata->name + "." + field.name;
                Check(truth && truth->owner == TruthOwner::Runtime && truth->quick_editable &&
                          !gui::properties_rules::ShouldHideGenericParameter(node, field),
                      where + " should be visible and editable");
                Check(HasStatus(*truth, TruthStatus::Defaulted) && truth->effective_value == field.default_value &&
                          node.parameters.at(field.name) == field.default_value,
                      where + " should agree between a new node and an omitted setting");
            }
            node.parameters[edit.key] = edit.value;
            const auto edited = gui::properties_truth::ResolveNodeTruth(node);
            const auto* setting = FindProperty(edited, edit.key);
            Check(setting && setting->effective_value == edit.value && HasStatus(*setting, TruthStatus::OK),
                  metadata->name + " should retain its edit to " + edit.key);
            node.parameters[edit.key] = edit.invalid;
            const auto rejected = gui::properties_truth::ResolveNodeTruth(node);
            const auto* invalid = FindProperty(rejected, edit.key);
            Check(invalid && HasStatus(*invalid, TruthStatus::Missing) && !invalid->message.empty(),
                  metadata->name + " should diagnose invalid " + edit.key);
            Check(!FindProperty(defaults, "weight_decay_exclude"), "no unsupported decay-exclusion field");
        }

        auto lion = MakeNode(3, NodeType::Lion, "Lion");
        lion.parameters["beta1"] = gui::properties_rules::FormatOptimizerSetting(0.99999994);
        lion.parameters["weight_decay"] = gui::properties_rules::FormatOptimizerSetting(1e-100);
        const auto report = gui::properties_truth::ResolveNodeTruth(lion);
        Check(HasStatus(*FindProperty(report, "beta1"), TruthStatus::OK),
              "the last Float32 beta below one must not be stored as one");
        Check(HasStatus(*FindProperty(report, "weight_decay"), TruthStatus::Missing),
              "a tiny nonzero decay must remain distinguishable from zero until validated");
        int parsed = 0;
        Check(!gui::properties_rules::TryParseIntStrict("2147483648", parsed) &&
                  !gui::properties_rules::TryParseIntStrict("-2147483649", parsed),
              "the integer editor must reject strtol overflow on Windows");
    }

    {
        auto adagrad = MakeNode(2, gui::NodeType::Adagrad, "Adagrad");
        adagrad.parameters["lr_decay"] = "0.1";

        const auto report = gui::properties_truth::ResolveNodeTruth(adagrad);
        const auto* epsilon = FindProperty(report, "epsilon");
        Check(epsilon != nullptr &&
                  HasStatus(*epsilon,
                            gui::properties_truth::TruthStatus::Defaulted),
              "Adagrad should expose its runtime epsilon default");
        const auto* lr_decay = FindProperty(report, "lr_decay");
        Check(lr_decay != nullptr &&
                  HasStatus(*lr_decay,
                            gui::properties_truth::TruthStatus::Unsupported),
              "legacy Adagrad lr_decay should remain visibly unsupported");
    }

    {
        auto loss = MakeNode(2, gui::NodeType::CrossEntropyLoss, "CE");
        loss.parameters["label_smoothing"] = "1.0";
        loss.parameters["class_weight"] = "balanced";

        const auto report = gui::properties_truth::ResolveNodeTruth(loss);
        const auto* smoothing = FindProperty(report, "label_smoothing");
        Check(smoothing != nullptr,
              "CrossEntropy should surface label_smoothing truth");
        Check(HasStatus(*smoothing,
                        gui::properties_truth::TruthStatus::Missing),
              "invalid CrossEntropy label_smoothing should be visible");
        const auto* class_weight = FindProperty(report, "class_weight");
        Check(class_weight != nullptr,
              "CrossEntropy should surface class_weight truth");
        // Computed from the Train counts on every path (TOFIX223 0.16).
        Check(!HasStatus(*class_weight,
                         gui::properties_truth::TruthStatus::Unsupported) &&
                  class_weight->message.find("Train part's class counts") != std::string::npos,
              "balanced CrossEntropy class_weight is supported and says where it comes from");
    }

    // A regression loss's Targets (TOFIX251 251.14): as they are by default,
    // log(1 + target) says where it applies, another value is unsupported;
    // a loss that does not read lengths has no such row.
    {
        for (const auto kind : {gui::NodeType::HuberLoss, gui::NodeType::SmoothL1Loss}) {
            auto zero = MakeNode(2, kind, "Transition width");
            zero.parameters["beta"] = "0";
            const auto report = gui::properties_truth::ResolveNodeTruth(zero);
            const auto* beta = FindProperty(report, "beta");
            Check(beta && HasStatus(*beta, gui::properties_truth::TruthStatus::Missing) ==
                              (kind == gui::NodeType::HuberLoss),
                  "SmoothL1 permits beta zero for L1, Huber requires a positive transition width");
        }
        auto loss = MakeNode(2, gui::NodeType::HuberLoss, "Durations loss");
        const auto plain = gui::properties_truth::ResolveNodeTruth(loss);
        const auto* as_is = FindProperty(plain, "targets");
        Check(as_is != nullptr && as_is->effective_value == "as_is" &&
                  HasStatus(*as_is, gui::properties_truth::TruthStatus::Defaulted),
              "Huber Loss shows Targets, as they are by default");
        Check(FindProperty(plain, "beta") != nullptr, "Huber Loss keeps its beta row after Targets");
        loss.parameters["targets"] = "log1p";
        const auto logged = gui::properties_truth::ResolveNodeTruth(loss);
        const auto* log1p = FindProperty(logged, "targets");
        Check(log1p != nullptr && !HasStatus(*log1p, gui::properties_truth::TruthStatus::Unsupported) &&
                  log1p->message.find("durations only") != std::string::npos,
              "log(1 + target) says it is for the durations only");
        loss.parameters["targets"] = "sqrt";
        const auto other_truth = gui::properties_truth::ResolveNodeTruth(loss);
        const auto* other = FindProperty(other_truth, "targets");
        Check(other != nullptr && HasStatus(*other, gui::properties_truth::TruthStatus::Unsupported),
              "another Targets value is unsupported");
        const auto ce = gui::properties_truth::ResolveNodeTruth(MakeNode(3, gui::NodeType::CrossEntropyLoss, "CE"));
        Check(FindProperty(ce, "targets") == nullptr, "Cross Entropy has no Targets row");
    }

    // A loss's Weight in the total (TOFIX251 251.15): 1 by default, a number
    // above 0, on every built-in loss.
    {
        auto loss = MakeNode(2, gui::NodeType::MSELoss, "Durations loss");
        const auto weight_truth = gui::properties_truth::ResolveNodeTruth(loss);
        const auto* weight = FindProperty(weight_truth, "loss_weight");
        Check(weight != nullptr && weight->effective_value == "1" &&
                  HasStatus(*weight, gui::properties_truth::TruthStatus::Defaulted) &&
                  weight->message.find("sum of its losses") != std::string::npos,
              "a loss shows its Weight, 1 by default, and what it weighs");
        loss.parameters["loss_weight"] = "0";
        const auto zero_truth = gui::properties_truth::ResolveNodeTruth(loss);
        const auto* zero = FindProperty(zero_truth, "loss_weight");
        Check(zero != nullptr && HasStatus(*zero, gui::properties_truth::TruthStatus::Unsupported),
              "a Weight of 0 is unsupported");
        const auto ce = gui::properties_truth::ResolveNodeTruth(MakeNode(3, gui::NodeType::CrossEntropyLoss, "CE"));
        Check(FindProperty(ce, "loss_weight") != nullptr, "Cross Entropy has a Weight row");
    }

    {
        auto loss = MakeNode(2, gui::NodeType::BCEWithLogits, "BCE logits");
        loss.parameters["pos_weight"] = "0";

        const auto report = gui::properties_truth::ResolveNodeTruth(loss);
        const auto* pos_weight = FindProperty(report, "pos_weight");
        Check(pos_weight != nullptr,
              "BCEWithLogits should surface pos_weight truth");
        Check(HasStatus(*pos_weight,
                        gui::properties_truth::TruthStatus::Missing),
              "BCEWithLogits pos_weight <= 0 should be visible");
    }

    {
        auto dense = MakeNode(2, gui::NodeType::Dense, "Dense");
        dense.parameters["units"] = "0";
        dense.parameters["activation"] = "relu";

        const auto report = gui::properties_truth::ResolveNodeTruth(dense);
        const auto* units = FindProperty(report, "units");
        Check(units != nullptr,
              "Dense should surface units truth");
        Check(HasStatus(*units, gui::properties_truth::TruthStatus::Missing),
              "Dense units <= 0 should be visible");
        const auto* activation = FindProperty(report, "activation");
        Check(activation != nullptr,
              "Dense should surface unsupported inline activation truth");
        Check(HasStatus(*activation,
                        gui::properties_truth::TruthStatus::Unsupported),
              "Dense inline activation should be marked unsupported");
    }

    {
        auto head = MakeNode(
            20, gui::NodeType::TimeDistributed, "TimeDistributed Dense");
        head.parameters["out_features"] = "7";

        const auto report = gui::properties_truth::ResolveNodeTruth(head);
        const auto* units = FindProperty(report, "units");
        Check(units != nullptr && units->effective_value == "7",
              "TimeDistributed should surface its effective per-timestep Dense width");
        Check(units->source_key == "out_features" &&
                  HasStatus(*units,
                            gui::properties_truth::TruthStatus::AliasUsed),
              "TimeDistributed should identify the legacy out_features alias");

        head.parameters["units"] = "8";
        const auto conflict = gui::properties_truth::ResolveNodeTruth(head);
        const auto* conflicting_units = FindProperty(conflict, "units");
        Check(conflicting_units != nullptr &&
                  HasStatus(*conflicting_units,
                            gui::properties_truth::TruthStatus::Conflicting) &&
                  conflict.has_issue,
              "TimeDistributed should expose conflicting width aliases as an issue");
    }

    {
        // Freezing: a mark on Frozen for every layer with weights, and on
        // When frozen for BatchNorm; an unknown statistics value is flagged.
        auto conv = MakeNode(31, gui::NodeType::Conv2D, "conv1");
        conv.parameters["frozen"] = "true";
        auto report = gui::properties_truth::ResolveNodeTruth(conv);
        const auto* frozen = FindProperty(report, "frozen");
        Check(frozen != nullptr && frozen->effective_value == "true" &&
                  HasStatus(*frozen, gui::properties_truth::TruthStatus::OK) &&
                  FindProperty(report, "frozen_statistics") == nullptr,
              "Conv2D truth marks Frozen and has no When frozen");
        auto norm = MakeNode(32, gui::NodeType::BatchNorm, "bn1");
        norm.parameters["frozen"] = "true";
        norm.parameters["frozen_statistics"] = "update";
        report = gui::properties_truth::ResolveNodeTruth(norm);
        const auto* statistics = FindProperty(report, "frozen_statistics");
        Check(statistics != nullptr && statistics->effective_value == "update" &&
                  HasStatus(*statistics, gui::properties_truth::TruthStatus::OK),
              "BatchNorm truth marks When frozen");
        norm.parameters["frozen_statistics"] = "sometimes";
        report = gui::properties_truth::ResolveNodeTruth(norm);
        statistics = FindProperty(report, "frozen_statistics");
        Check(statistics != nullptr &&
                  HasStatus(*statistics, gui::properties_truth::TruthStatus::Unsupported),
              "an unknown When frozen value is flagged");
        auto relu = MakeNode(33, gui::NodeType::ReLU, "relu");
        Check(FindProperty(gui::properties_truth::ResolveNodeTruth(relu), "frozen") == nullptr,
              "a layer without weights has no Frozen truth");
    }

    {
        auto embedding = MakeNode(21, gui::NodeType::Embedding, "Embedding");
        embedding.parameters["num_embeddings"] = "32";
        embedding.parameters["embedding_dim"] = "6";
        embedding.parameters["padding_idx"] = "0";
        embedding.parameters["max_norm"] = "2.5";
        embedding.parameters["freeze"] = "true";
        embedding.parameters["embedding_weights_file"] = "tokens.bin";
        embedding.parameters["init_mode"] = "uniform";

        const auto report = gui::properties_truth::ResolveNodeTruth(embedding);
        Check(!report.has_issue,
              "valid Embedding runtime and dialog parameters should pass truth inspection");
        const auto* vocabulary = FindProperty(report, "num_embeddings");
        const auto* dimension = FindProperty(report, "embedding_dim");
        const auto* padding = FindProperty(report, "padding_idx");
        const auto* max_norm = FindProperty(report, "max_norm");
        const auto* freeze = FindProperty(report, "freeze");
        const auto* weights = FindProperty(report, "weights_file");
        const auto* init_mode = FindProperty(report, "init_mode");
        Check(vocabulary != nullptr && vocabulary->effective_value == "32" &&
                  dimension != nullptr && dimension->effective_value == "6" &&
                  padding != nullptr && padding->effective_value == "0" &&
                  max_norm != nullptr && max_norm->effective_value == "2.5" &&
                  freeze != nullptr && freeze->effective_value == "true",
              "Embedding truth should preserve its executable numeric and freeze settings");
        Check(weights != nullptr && weights->effective_value == "tokens.bin" &&
                  weights->source_key == "embedding_weights_file" &&
                  HasStatus(*weights,
                            gui::properties_truth::TruthStatus::AliasUsed),
              "Embedding truth should read and identify the legacy weights alias");
        Check(init_mode != nullptr &&
                  HasStatus(*init_mode,
                            gui::properties_truth::TruthStatus::CompilerOnly),
              "Embedding init_mode should be identified as dialog-only starter-matrix behavior");

        embedding.parameters["padding_idx"] = "32";
        embedding.parameters["max_norm"] = "-1";
        embedding.parameters["weights_file"] = "other.bin";
        const auto invalid = gui::properties_truth::ResolveNodeTruth(embedding);
        const auto* invalid_padding = FindProperty(invalid, "padding_idx");
        const auto* invalid_norm = FindProperty(invalid, "max_norm");
        const auto* conflicting_weights = FindProperty(invalid, "weights_file");
        Check(invalid.has_issue && invalid_padding != nullptr &&
                  HasStatus(*invalid_padding,
                            gui::properties_truth::TruthStatus::Missing) &&
                  invalid_norm != nullptr &&
                  HasStatus(*invalid_norm,
                            gui::properties_truth::TruthStatus::Missing) &&
                  conflicting_weights != nullptr &&
                  HasStatus(*conflicting_weights,
                            gui::properties_truth::TruthStatus::Conflicting),
              "Embedding truth should fail closed on invalid padding, max_norm, and alias conflicts");
    }

    {
        auto encoder = MakeNode(
            22, gui::NodeType::TransformerEncoder, "Transformer Encoder");
        encoder.parameters = {{"d_model", "8"},
                              {"num_heads", "2"},
                              {"nhead", "2"},
                              {"dim_feedforward", "32"},
                              {"ff_dim", "32"},
                              {"dropout", "0.1"},
                              {"norm_first", "false"},
                              {"num_layers", "1"}};

        const auto report = gui::properties_truth::ResolveNodeTruth(encoder);
        const auto* heads = FindProperty(report, "num_heads");
        const auto* depth = FindProperty(report, "num_layers");
        const auto* contract = FindProperty(report, "transformer_contract");
        Check(!report.has_issue && heads != nullptr &&
                  heads->source_key == "num_heads" &&
                  HasStatus(*heads,
                            gui::properties_truth::TruthStatus::AliasUsed),
              "Transformer truth should preserve equal-valued legacy aliases");
        Check(depth != nullptr &&
                  HasStatus(*depth,
                            gui::properties_truth::TruthStatus::CompilerOnly),
              "legacy num_layers=1 should be visible as compatibility-only");
        Check(contract != nullptr && contract->effective_value.find("one attention block") !=
                  std::string::npos,
              "Transformer truth should disclose one block with selected-backend execution");


        const auto* ffn = FindProperty(report, "ffn_dropout");
        Check(ffn != nullptr && std::stod(ffn->effective_value)==0.0,
              "old graph FFN dropout defaults to zero");
        encoder.parameters["ffn_dropout"] = "0.25";
        const auto explicit_ffn = gui::properties_truth::ResolveNodeTruth(encoder);
        ffn = FindProperty(explicit_ffn, "ffn_dropout");
        Check(!explicit_ffn.has_issue && ffn != nullptr && std::stod(ffn->effective_value)==0.25,
              "FFN dropout must expose effective runtime value");
        encoder.parameters["ffn_dropout"] = "nan";
        Check(gui::properties_truth::ResolveNodeTruth(encoder).has_issue,
              "invalid FFN dropout cannot be executable");
        encoder.parameters.erase("ffn_dropout");
        encoder.parameters["num_layers"] = "6";
        const auto invalid = gui::properties_truth::ResolveNodeTruth(encoder);
        const auto* invalid_contract =
            FindProperty(invalid, "transformer_contract");
        Check(invalid.has_issue && invalid_contract != nullptr &&
                  HasStatus(*invalid_contract,
                            gui::properties_truth::TruthStatus::Unsupported) &&
                  invalid_contract->message.find("exactly one block") !=
                      std::string::npos,
              "Transformer truth should reject fictional internal depth");
    }

    {
        auto positional = MakeNode(
            23, gui::NodeType::PositionalEncoding, "Positional Encoding");
        positional.parameters = {{"d_model", "8"},
                                 {"max_len", "32"},
                                 {"max_length", "64"}};
        const auto report = gui::properties_truth::ResolveNodeTruth(positional);
        const auto* maximum = FindProperty(report, "max_sequence_length");
        const auto* contract = FindProperty(report, "transformer_contract");
        Check(report.has_issue && maximum != nullptr &&
                  HasStatus(*maximum,
                            gui::properties_truth::TruthStatus::Conflicting) &&
                  contract != nullptr &&
                  HasStatus(*contract,
                            gui::properties_truth::TruthStatus::Unsupported),
              "PositionalEncoding truth should expose conflicting length aliases");
    }

    {
        auto norm = MakeNode(2, gui::NodeType::BatchNorm, "BatchNorm");
        norm.parameters["epsilon"] = "0.001";
        norm.parameters["momentum"] = "0";

        const auto report = gui::properties_truth::ResolveNodeTruth(norm);
        const auto* eps = FindProperty(report, "eps");
        Check(eps != nullptr,
              "BatchNorm should surface canonical eps truth");
        Check(eps->source_key == "epsilon",
              "BatchNorm should map legacy epsilon alias to eps");
        Check(HasStatus(*eps, gui::properties_truth::TruthStatus::AliasUsed),
              "BatchNorm legacy epsilon should be marked alias-used");
        const auto* momentum = FindProperty(report, "momentum");
        Check(momentum != nullptr,
              "BatchNorm should surface momentum truth");
        Check(HasStatus(*momentum,
                        gui::properties_truth::TruthStatus::OK),
              "BatchNorm momentum=0 should remain an exact executable value");
        const auto* contract = FindProperty(
            report, "normalization_regularization_contract");
        Check(contract != nullptr &&
                  HasStatus(*contract,
                            gui::properties_truth::TruthStatus::OK),
              "BatchNorm shared construction policy should accept equal aliases and zero momentum");

        norm.parameters["eps"] = "0.01";
        const auto conflict_report =
            gui::properties_truth::ResolveNodeTruth(norm);
        contract = FindProperty(
            conflict_report, "normalization_regularization_contract");
        Check(contract != nullptr &&
                  HasStatus(*contract,
                            gui::properties_truth::TruthStatus::Unsupported),
              "BatchNorm conflicting epsilon aliases should fail executable truth");
    }

    {
        auto dropout = MakeNode(2, gui::NodeType::Dropout, "Dropout");
        dropout.parameters["rate"] = "1.0";

        const auto report = gui::properties_truth::ResolveNodeTruth(dropout);
        const auto* rate = FindProperty(report, "rate");
        Check(rate != nullptr,
              "Dropout should surface rate truth");
        Check(HasStatus(*rate, gui::properties_truth::TruthStatus::OK),
              "Dropout rate=1 should remain the executable PyTorch boundary");
        for (const char* text : {"0", "0.3", "0.99999994"}) {
            dropout.parameters["rate"] = text;
            const auto valid = gui::properties_truth::ResolveNodeTruth(dropout);
            const auto* field = FindProperty(valid, "rate");
            const auto* contract = FindProperty(valid, "normalization_regularization_contract");
            Check(field && contract && HasStatus(*field, gui::properties_truth::TruthStatus::OK) &&
                      HasStatus(*contract, gui::properties_truth::TruthStatus::OK),
                  "explicit zero and representable probabilities should remain executable");
        }
        for (const char* text : {"1e-50", "0.999999999"}) {
            dropout.parameters["rate"] = text;
            const auto invalid = gui::properties_truth::ResolveNodeTruth(dropout);
            const auto* field = FindProperty(invalid, "rate");
            const auto* contract = FindProperty(invalid, "normalization_regularization_contract");
            Check(field && contract && !HasStatus(*field, gui::properties_truth::TruthStatus::OK) &&
                      HasStatus(*contract, gui::properties_truth::TruthStatus::Unsupported) &&
                      contract->message.find("Float32") != std::string::npos,
                  "rounding a probability to a different dropout mode must be visible");
        }
    }

    {
        auto norm = MakeNode(2, gui::NodeType::LayerNorm, "LayerNorm");
        const auto automatic_report =
            gui::properties_truth::ResolveNodeTruth(norm);
        const auto* shape = FindProperty(automatic_report, "normalized_shape");
        Check(shape != nullptr &&
                  shape->effective_value == "automatic current feature width",
              "LayerNorm empty shape should display its automatic runtime meaning");
        const auto* affine =
            FindProperty(automatic_report, "elementwise_affine");
        Check(affine != nullptr && affine->effective_value == "true",
              "LayerNorm should expose its trainable affine setting");

        norm.parameters["normalized_shape"] = "4,-1";
        const auto invalid_report =
            gui::properties_truth::ResolveNodeTruth(norm);
        const auto* contract = FindProperty(
            invalid_report, "normalization_regularization_contract");
        Check(contract != nullptr &&
                  HasStatus(*contract,
                            gui::properties_truth::TruthStatus::Unsupported),
              "LayerNorm invalid trailing shape should fail executable truth");
    }

    {
        auto reshape = MakeNode(2, gui::NodeType::Reshape, "Reshape");
        const auto report = gui::properties_truth::ResolveNodeTruth(reshape);
        const auto* shape = FindProperty(report, "shape");
        Check(shape != nullptr,
              "Reshape should surface target shape truth");
        Check(shape->effective_value == "-1,256",
              "Reshape shape should default to metadata/compiler example");

        auto relu = MakeNode(3, gui::NodeType::ReLU, "ReLU");
        const auto activation_report =
            gui::properties_truth::ResolveNodeTruth(relu);
        const auto* shape_effect = FindProperty(activation_report,
                                                "shape_effect");
        Check(shape_effect != nullptr,
              "Activation nodes should surface shape-preserving truth");
        Check(shape_effect->effective_value.find("preserves") !=
                  std::string::npos,
              "Activation shape truth should explain shape preservation");
    }

    {
        auto elu = MakeNode(3, gui::NodeType::ELU, "ELU");
        elu.parameters["alpha"] = "0";
        const auto invalid = gui::properties_truth::ResolveNodeTruth(elu);
        const auto* alpha = FindProperty(invalid, "alpha");
        const auto* configuration =
            FindProperty(invalid, "dense_activation_contract");
        Check(alpha != nullptr &&
                  HasStatus(*alpha, gui::properties_truth::TruthStatus::Missing),
              "ELU should display its invalid alpha instead of omitting the property");
        Check(configuration != nullptr &&
                  HasStatus(*configuration,
                            gui::properties_truth::TruthStatus::Unsupported),
              "ELU should display the shared compiler/runtime rejection");

        auto swish = MakeNode(4, gui::NodeType::Swish, "Swish");
        const auto swish_report =
            gui::properties_truth::ResolveNodeTruth(swish);
        Check(FindProperty(swish_report, "shape_effect") != nullptr &&
                  FindProperty(swish_report,
                               "dense_activation_contract") != nullptr,
              "Swish should display shape and executable configuration truth");
    }

    {
        auto loader = MakeNode(3, gui::NodeType::DataLoader, "Loader");
        loader.parameters["pin_memory"] = "true";

        const auto report = gui::properties_truth::ResolveNodeTruth(loader);
        const auto* pin_memory = FindProperty(report, "pin_memory");
        Check(pin_memory != nullptr,
              "DataLoader should surface pin_memory truth when configured");
        Check(pin_memory->effective_value == "true",
              "DataLoader pin_memory truth should preserve configured value");
        Check(HasStatus(*pin_memory,
                        gui::properties_truth::TruthStatus::Unsupported),
              "pin_memory=true should be marked unsupported");
        Check(HasStatus(*pin_memory,
                        gui::properties_truth::TruthStatus::RequiresDialog),
              "pin_memory remains configured through the DataLoader dialog");
        Check(pin_memory->message.find("GPU host-to-device transfer") !=
                  std::string::npos,
              "pin_memory truth should describe the actual transfer scope");
        Check(pin_memory->message.find("materialization") != std::string::npos,
              "pin_memory truth should not imply materialization acceleration");
        Check(report.has_issue,
              "unsupported pin_memory should mark the truth report as issue");
    }

    {
        auto loader = MakeNode(3, gui::NodeType::DataLoader, "Balanced loader");
        loader.parameters["balance_classes"] = "true";
        loader.parameters["balance_mode"] = "weighted_sampler";
        loader.parameters["balance_target"] = "max";

        const auto report = gui::properties_truth::ResolveNodeTruth(loader);
        const auto* balance = FindProperty(report, "balance_classes");
        Check(balance != nullptr,
              "DataLoader should surface class balancing truth");
        Check(balance->effective_value == "true",
              "DataLoader class balancing should preserve configured value");
        Check(HasStatus(*balance,
                        gui::properties_truth::TruthStatus::RuntimeOnly),
              "class balancing should be marked runtime policy truth");
        Check(balance->message.find("training batchers only") !=
                  std::string::npos,
              "class balancing truth should explain train-only sampler behavior");
        Check(balance->message.find("weighted_sampler") != std::string::npos,
              "class balancing truth should include mode");
    }

    {
        auto gru = MakeNode(4, gui::NodeType::GRU, "GRU 32");
        gui::properties_truth::BackendPlacementTruthFact fact;
        fact.node_id = 4;
        fact.node_type = "GRU";
        fact.expected_backend = "CPU";
        fact.status = "cpu";
        fact.reason_code = "gru_arrayfire_cuda_probe_required";
        fact.explanation = "GRU recurrent step is expected to run on CPU.";
        std::vector<gui::properties_truth::BackendPlacementTruthFact> facts = {fact};

        const auto report = gui::properties_truth::ResolveNodeTruth(
            gru,
            gui::properties_truth::NodeTruthContext{
                nullptr, nullptr, nullptr, &facts});
        const auto* placement = FindProperty(report, "backend_placement");
        Check(placement != nullptr,
              "GRU should surface backend placement truth");
        Check(placement->effective_value == "CPU",
              "GRU placement should use compile-report expected backend");
        Check(HasStatus(*placement,
                        gui::properties_truth::TruthStatus::RuntimeOnly),
              "CPU recurrent placement should be marked runtime truth");
        Check(placement->message.find("gru_arrayfire_cuda_probe_required") !=
                  std::string::npos,
              "recurrent placement reason should be visible");
    }

    {
        auto gru = MakeNode(4, gui::NodeType::GRU, "GRU 32");
        gru.parameters["hidden_size"] = "8";
        gru.parameters["num_layers"] = "2";
        gru.parameters["bidirectional"] = "true";
        gru.parameters["return_sequences"] = "true";
        gru.parameters["dropout"] = "0.0";

        const auto report = gui::properties_truth::ResolveNodeTruth(gru);
        const auto* hidden_size = FindProperty(report, "hidden_size");
        Check(hidden_size != nullptr,
              "GRU should surface effective hidden_size truth");
        Check(hidden_size->effective_value == "8",
              "GRU hidden_size should resolve from parameters");
        Check(HasStatus(*hidden_size,
                        gui::properties_truth::TruthStatus::Conflicting),
              "stale numeric recurrent node names should be visible");
        Check(hidden_size->message.find("32") != std::string::npos,
              "hidden_size mismatch should mention the stale name width");

        const auto* return_sequences = FindProperty(report, "return_sequences");
        Check(return_sequences != nullptr,
              "GRU should surface return_sequences truth");
        Check(return_sequences->effective_value == "true",
              "return_sequences should normalize true values");

        const auto* num_layers = FindProperty(report, "num_layers");
        Check(num_layers != nullptr && num_layers->effective_value == "2",
              "GRU should surface the constructed recurrent layer count");
        const auto* bidirectional = FindProperty(report, "bidirectional");
        Check(bidirectional != nullptr &&
                  bidirectional->effective_value == "true" &&
                  HasStatus(*bidirectional,
                            gui::properties_truth::TruthStatus::RuntimeOnly),
              "bidirectional GRU should disclose its split runtime path");
        const auto* dropout = FindProperty(report, "dropout");
        Check(dropout != nullptr && dropout->effective_value == "0.0" &&
                  !HasStatus(*dropout,
                             gui::properties_truth::TruthStatus::Unsupported),
              "zero recurrent dropout should remain supported");
        const auto* hidden_output = FindProperty(report, "hidden_output");
        Check(hidden_output != nullptr &&
                  hidden_output->effective_value == "not routed" &&
                  HasStatus(*hidden_output,
                            gui::properties_truth::TruthStatus::CompilerOnly),
              "disconnected legacy Hidden pin should disclose compatibility status");
    }

    {
        auto lstm = MakeNode(40, gui::NodeType::LSTM, "LSTM 16");
        lstm.parameters["hidden_size"] = "16";
        lstm.parameters["bidirectional"] = "true";
        lstm.parameters["dropout"] = "0.25";
        AddOutput(lstm, 4001, "Output");
        AddOutput(lstm, 4002, "Hidden");
        const std::vector<gui::NodeLink> links = {
            {1, 40, 4002, 41, 4101},
        };

        const auto report = gui::properties_truth::ResolveNodeTruth(
            lstm,
            gui::properties_truth::NodeTruthContext{
                nullptr, &links, nullptr, nullptr});
        const auto* bidirectional = FindProperty(report, "bidirectional");
        Check(bidirectional != nullptr &&
                  HasStatus(*bidirectional,
                            gui::properties_truth::TruthStatus::RuntimeOnly) &&
                  bidirectional->message.find("split forward/reverse LSTM") !=
                      std::string::npos,
              "bidirectional LSTM should disclose its split runtime path");
        const auto* dropout = FindProperty(report, "dropout");
        Check(dropout != nullptr &&
                  !HasStatus(*dropout,
                             gui::properties_truth::TruthStatus::Unsupported) &&
                  dropout->message.find("with 1 layer it does nothing") != std::string::npos,
              "LSTM dropout with 1 layer should say it does nothing");
        const auto* hidden_output = FindProperty(report, "hidden_output");
        Check(hidden_output != nullptr &&
                  HasStatus(*hidden_output,
                            gui::properties_truth::TruthStatus::Unsupported) &&
                  report.has_issue,
              "connected legacy Hidden pin should be an actionable truth issue");
    }

    {
        // A token-tagging Data Input: its batches carry each sentence's
        // length, which the recurrent layers read (TOFIX242 2.5f).
        auto sentences = MakeNode(6, gui::NodeType::DataInput, "Sentences");
        sentences.parameters["file_category"] = "sequence_tagging";
        sentences.parameters["token_column"] = "tokens";
        sentences.parameters["tag_column"] = "tags";
        const auto report = gui::properties_truth::ResolveNodeTruth(sentences);
        const auto* lengths = FindProperty(report, "sequence_lengths");
        Check(lengths != nullptr && lengths->message.find("as PyTorch's packed sequences") != std::string::npos,
              "a token-tagging Data Input says the recurrent layers read each sentence up to its length");
    }

    {
        auto builder = MakeNode(5, gui::NodeType::NERSequenceBuilder,
                                "NER Sequences");
        builder.parameters["tokens_column"] = "words";
        builder.parameters["tag_column"] = "bio";
        builder.parameters["sequence_id_column"] = "sentence";
        builder.parameters["max_sequence_length"] = "-2";
        builder.parameters["min_freq"] = "2";
        builder.parameters["max_vocab_size"] = "4096";

        const auto report = gui::properties_truth::ResolveNodeTruth(builder);
        const auto* token_column = FindProperty(report, "token_column");
        Check(token_column != nullptr,
              "NERSequenceBuilder should surface token column truth");
        Check(token_column->source_key == "tokens_column",
              "NERSequenceBuilder should map tokens_column alias");
        Check(token_column->effective_value == "words",
              "NERSequenceBuilder token alias should become effective value");
        Check(HasStatus(*token_column,
                        gui::properties_truth::TruthStatus::AliasUsed),
              "NERSequenceBuilder token alias should be marked alias-used");

        const auto* sentence_id = FindProperty(report, "sentence_id_column");
        Check(sentence_id != nullptr &&
                  sentence_id->source_key == "sequence_id_column",
              "NERSequenceBuilder should map sequence_id_column alias");

        const auto* max_length = FindProperty(report, "max_sequence_length");
        Check(max_length != nullptr,
              "NERSequenceBuilder should surface max_sequence_length truth");
        Check(HasStatus(*max_length,
                        gui::properties_truth::TruthStatus::Missing),
              "negative max_sequence_length should be reported");

        const auto* min_frequency = FindProperty(report, "min_frequency");
        Check(min_frequency != nullptr &&
                  min_frequency->source_key == "min_freq",
              "NERSequenceBuilder should map min_freq alias");
        const auto* max_size = FindProperty(report, "max_size");
        Check(max_size != nullptr &&
                  max_size->source_key == "max_vocab_size",
              "NERSequenceBuilder should map max_vocab_size alias");

        const auto* raw_tokens = FindRaw(report, "tokens_column");
        Check(raw_tokens != nullptr && raw_tokens->maps_to == "token_column",
              "raw sequence token alias should map to canonical token_column");
    }

    {
        auto vocab = MakeNode(6, gui::NodeType::TokenVocabulary,
                              "Token Vocabulary");
        vocab.parameters["column"] = "words";
        vocab.parameters["min_freq"] = "0";
        vocab.parameters["max_vocab_size"] = "0";

        const auto report = gui::properties_truth::ResolveNodeTruth(vocab);
        const auto* min_frequency = FindProperty(report, "min_frequency");
        Check(min_frequency != nullptr,
              "TokenVocabulary should surface min_frequency truth");
        Check(min_frequency->source_key == "min_freq",
              "TokenVocabulary should map editor min_freq alias");
        Check(HasStatus(*min_frequency,
                        gui::properties_truth::TruthStatus::Missing),
              "TokenVocabulary min_frequency must be positive");

        const auto* max_size = FindProperty(report, "max_size");
        Check(max_size != nullptr,
              "TokenVocabulary should surface max_size truth");
        Check(max_size->effective_value == "0",
              "TokenVocabulary max_size should allow unlimited 0");
        Check(!HasStatus(*max_size,
                         gui::properties_truth::TruthStatus::Missing),
              "TokenVocabulary max_size=0 should be valid");
    }

    {
        auto tag_vocab = MakeNode(7, gui::NodeType::NERTagVocabulary,
                                  "NER Tag Vocabulary");
        tag_vocab.parameters["outside_tag"] = "NONE";
        tag_vocab.parameters["bio_scheme"] = "BILOU";

        const auto report = gui::properties_truth::ResolveNodeTruth(tag_vocab);
        const auto* outside_tag = FindProperty(report, "outside_tag");
        Check(outside_tag != nullptr,
              "NERTagVocabulary should surface outside_tag truth");
        Check(HasStatus(*outside_tag,
                        gui::properties_truth::TruthStatus::Unsupported),
              "custom outside_tag should be marked unsupported");
        Check(report.has_issue,
              "unsupported tag vocabulary values should mark report issue");

        const auto* bio_scheme = FindProperty(report, "bio_scheme");
        Check(bio_scheme != nullptr,
              "NERTagVocabulary should surface bio_scheme truth");
        Check(HasStatus(*bio_scheme,
                        gui::properties_truth::TruthStatus::Unsupported),
              "non-BIO tag schemes should be marked unsupported");
    }

    {
        auto output = MakeNode(8, gui::NodeType::SequenceTagOutput,
                               "Sequence Tags");
        output.parameters["num_tags"] = "-1";
        output.parameters["decode_scheme"] = "BILOU";

        const auto report = gui::properties_truth::ResolveNodeTruth(output);
        const auto* num_tags = FindProperty(report, "num_tags");
        Check(num_tags != nullptr,
              "SequenceTagOutput should surface num_tags truth");
        Check(HasStatus(*num_tags,
                        gui::properties_truth::TruthStatus::Missing),
              "SequenceTagOutput num_tags must be non-negative");

        const auto* decode_scheme = FindProperty(report, "decode_scheme");
        Check(decode_scheme != nullptr,
              "SequenceTagOutput should surface decode_scheme truth");
        Check(HasStatus(*decode_scheme,
                        gui::properties_truth::TruthStatus::Unsupported),
              "SequenceTagOutput should reject unsupported decode schemes");
    }

    {
        auto dense = MakeNode(1, gui::NodeType::Dense, "Dense 7");
        dense.parameters["units"] = "7";
        AddOutput(dense, 10, "Output");

        auto loss = MakeNode(2, gui::NodeType::CrossEntropyLoss, "CrossEntropy");
        AddInput(loss, 20, "Predictions");
        AddOutput(loss, 21, "Loss");

        auto output = MakeNode(3, gui::NodeType::Output, "Output");
        output.parameters["num_classes"] = "10";
        AddInput(output, 30, "Predictions");

        std::vector<gui::MLNode> nodes = {dense, loss, output};
        std::vector<gui::NodeLink> links = {
            {1, 1, 10, 2, 20},
            {2, 2, 21, 3, 30},
        };

        const auto report = gui::properties_truth::ResolveNodeTruth(
            nodes.back(),
            gui::properties_truth::NodeTruthContext{&nodes, &links});
        const auto& classes = report.properties.front();
        Check(classes.effective_value == "10",
              "Output classes should resolve from num_classes");
        Check(HasStatus(classes, gui::properties_truth::TruthStatus::Conflicting),
              "Output/Dense class mismatch should be visible");
        Check(classes.message.find("7") != std::string::npos,
              "mismatch message should include model width");
    }

    {
        // More outputs than the label's classes trains (TOFIX242 2.7f): no
        // conflict, a note. 1..3 is 3 classes; an Output of 4 is not wrong.
        auto output = MakeNode(3, gui::NodeType::Output, "Output");
        output.parameters["num_classes"] = "4";
        gui::properties_truth::DatasetTruthFact fact;
        fact.dataset_name = "grades";
        fact.found = true;
        fact.has_class_count = true;
        fact.class_count = 3;
        std::vector<gui::properties_truth::DatasetTruthFact> facts = {fact};
        const auto report = gui::properties_truth::ResolveNodeTruth(
            output, gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        const auto* classes = FindProperty(report, "num_classes");
        Check(classes && !HasStatus(*classes, gui::properties_truth::TruthStatus::Conflicting),
              "4 output classes on a label of 3 classes trains: not Conflicting");
        Check(classes && classes->message.find("never chosen") != std::string::npos,
              "more outputs than classes is noted");
        output.parameters["num_classes"] = "3";
        const auto equal = gui::properties_truth::ResolveNodeTruth(
            output, gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        Check(!HasStatus(*FindProperty(equal, "num_classes"), gui::properties_truth::TruthStatus::Conflicting),
              "3 output classes on a label of 3 classes: not Conflicting");
    }

    {
        auto output = MakeNode(3, gui::NodeType::Output, "Output");
        output.parameters["num_classes"] = "5";

        gui::properties_truth::DatasetTruthFact fact;
        fact.dataset_name = "sentiment";
        fact.backing_store = "TextDataset";
        fact.found = true;
        fact.has_class_count = true;
        fact.class_count = 7;
        std::vector<gui::properties_truth::DatasetTruthFact> facts = {fact};

        const auto report = gui::properties_truth::ResolveNodeTruth(
            output,
            gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        const auto* classes = FindProperty(report, "num_classes");
        Check(classes != nullptr,
              "Output should surface num_classes truth");
        Check(HasStatus(*classes,
                        gui::properties_truth::TruthStatus::Conflicting),
              "Output/dataset class mismatch should be visible");
        Check(classes->message.find("sentiment") != std::string::npos &&
                  classes->message.find("7") != std::string::npos,
              "dataset mismatch should include dataset name and class count");
    }

    {
        auto output = MakeNode(3, gui::NodeType::Output, "Output");
        output.parameters["num_classes"] = "10";

        gui::properties_truth::DatasetTruthFact first;
        first.dataset_name = "train";
        first.found = true;
        first.has_class_count = true;
        first.class_count = 7;

        gui::properties_truth::DatasetTruthFact second;
        second.dataset_name = "eval";
        second.found = true;
        second.has_class_count = true;
        second.class_count = 10;
        std::vector<gui::properties_truth::DatasetTruthFact> facts = {
            first, second};

        const auto report = gui::properties_truth::ResolveNodeTruth(
            output,
            gui::properties_truth::NodeTruthContext{nullptr, nullptr, &facts});
        const auto* classes = FindProperty(report, "num_classes");
        Check(classes != nullptr,
              "Output should surface num_classes truth with dataset facts");
        Check(HasStatus(*classes,
                        gui::properties_truth::TruthStatus::Conflicting),
              "ambiguous dataset class counts should be visible");
        Check(classes->message.find("different class counts") !=
                  std::string::npos,
              "ambiguous dataset class-count message should be clear");
    }

    {
        auto input = MakeNode(1, gui::NodeType::DataInput, "Text input");
        gui::properties_truth::WriteCanonicalAndAliases(
            input, "text_label_column", "status");
        Check(input.parameters["text_label_column"] == "status",
              "canonical text label should be written");
        Check(input.parameters["label_column"] == "status",
              "compat label alias should be written");

        auto output = MakeNode(2, gui::NodeType::Output, "Output");
        gui::properties_truth::WriteCanonicalAndAliases(
            output, "num_classes", "7");
        Check(output.parameters["num_classes"] == "7",
              "canonical Output num_classes should be written");

        auto export_node = MakeNode(3, gui::NodeType::DataOutput, "Data Output");
        export_node.parameters["path"] = "old.csv";
        export_node.parameters["format"] = "csv";
        gui::properties_truth::WriteCanonicalAndAliases(
            export_node, "file_path", "new.parquet");
        gui::properties_truth::WriteCanonicalAndAliases(
            export_node, "file_type", "parquet");
        Check(export_node.parameters["file_path"] == "new.parquet",
              "DataOutput canonical file_path should be written");
        Check(export_node.parameters.find("path") == export_node.parameters.end(),
              "DataOutput legacy path alias should be cleared after canonical edit");
        Check(export_node.parameters["file_type"] == "parquet",
              "DataOutput canonical file_type should be written");
        Check(export_node.parameters.find("format") == export_node.parameters.end(),
              "DataOutput legacy format alias should be cleared after canonical edit");

        auto sequence = MakeNode(4, gui::NodeType::NERSequenceBuilder,
                                 "NER Sequences");
        sequence.parameters["tokens_column"] = "words";
        sequence.parameters["min_freq"] = "2";
        gui::properties_truth::WriteCanonicalAndAliases(
            sequence, "token_column", "tokens");
        gui::properties_truth::WriteCanonicalAndAliases(
            sequence, "min_frequency", "3");
        Check(sequence.parameters["token_column"] == "tokens",
              "NERSequenceBuilder canonical token column should be written");
        Check(sequence.parameters.find("tokens_column") ==
                  sequence.parameters.end(),
              "NERSequenceBuilder token alias should be cleared");
        Check(sequence.parameters["min_frequency"] == "3",
              "canonical min_frequency should be written");
        Check(sequence.parameters.find("min_freq") == sequence.parameters.end(),
              "legacy min_freq alias should be cleared after canonical edit");
    }

    {
        auto loader = MakeNode(900, gui::NodeType::DataLoader, "Seed settings");
        auto report = gui::properties_truth::ResolveNodeTruth(loader);
        const auto* seed = FindProperty(report, "model_seed");
        Check(seed && seed->effective_value == "-1", "old graph model seed remains unset");
        loader.parameters["model_seed"] = "52";
        report = gui::properties_truth::ResolveNodeTruth(loader);
        seed = FindProperty(report, "model_seed");
        Check(seed && seed->effective_value == "52" && seed->owner == gui::properties_truth::TruthOwner::Runtime,
              "model seed is runtime-owned and distinct from data seed");
        loader.parameters["model_seed"] = "52oops";
        report = gui::properties_truth::ResolveNodeTruth(loader);
        seed = FindProperty(report, "model_seed");
        Check(seed && HasStatus(*seed, gui::properties_truth::TruthStatus::Conflicting), "invalid seed must be visible in Properties");
    }

    {
        // A "fixed" parameter (the SQL contract version) accepts only its default.
        cyxwiz::ParameterDefinition contract{"sql_contract_version", "fixed", "1", "SQL step contract version"};
        std::string error;
        Check(gui::properties_rules::ValidateParameter("1", contract, error), "fixed parameter accepts its default");
        Check(!gui::properties_rules::ValidateParameter("2", contract, error) && error.find("expected 1") != std::string::npos,
              "fixed parameter rejects another value");
        Check(!gui::properties_rules::ValidateParameter("", contract, error), "fixed parameter rejects an empty value");
    }

    {
        // A parameter the node type declares is current, not stale, without a truth rule.
        auto sql = MakeNode(950, gui::NodeType::SQLQuery, "SQL step");
        sql.parameters["query"] = "SELECT * FROM input";
        sql.parameters["leftover"] = "x";
        const std::set<std::string> declared = {"query", "input_alias", "input_aliases", "sql_contract_version"};
        gui::properties_truth::NodeTruthContext context;
        context.declared_parameters = &declared;
        const auto report = gui::properties_truth::ResolveNodeTruth(sql, context);
        const auto* query = FindRaw(report, "query");
        Check(query && HasStatus(*query, gui::properties_truth::TruthStatus::OK) && query->maps_to == "query",
              "declared parameter is not stale");
        const auto* leftover = FindRaw(report, "leftover");
        Check(leftover && HasStatus(*leftover, gui::properties_truth::TruthStatus::Stale),
              "undeclared parameter stays stale");
    }
    {
        // Image Edges shows only the rows its method reads (owner 2026-12-09).
        auto edges = MakeNode(110, gui::NodeType::ImageEdges, "Image Edges");
        const auto hidden = [&edges](const char* name) {
            cyxwiz::ParameterDefinition param;
            param.name = name;
            return gui::properties_rules::ShouldHideGenericParameter(edges, param);
        };
        Check(!hidden("threshold1") && hidden("custom_kernel") && hidden("direction") && hidden("sigma"),
              "Canny (the default) shows its thresholds, not the kernel, direction or sigma");
        edges.parameters["method"] = "custom";
        Check(!hidden("custom_kernel") && !hidden("custom_use") && !hidden("direction") && hidden("threshold1") &&
                  hidden("kernel_size") && !hidden("keep_image"),
              "a custom kernel shows its grid, how it is used and Direction");
        edges.parameters["custom_use"] = "single";
        Check(hidden("direction") && !hidden("custom_kernel"), "a kernel on its own reads no Direction");
        edges.parameters["method"] = "dog";
        Check(!hidden("sigma") && !hidden("sigma2") && hidden("kernel_size") && hidden("custom_use"),
              "DoG shows its two sigmas");
        edges.parameters["method"] = "sobel";
        Check(!hidden("direction") && !hidden("kernel_size") && hidden("sigma"), "Sobel shows direction and size");

        cyxwiz::ParameterDefinition kernel;
        kernel.name = "custom_kernel";
        kernel.type = "kernel";
        std::string error;
        Check(gui::properties_rules::ValidateParameter("-1 0 1; -2 0 2; -1 0 1", kernel, error),
              "a typed kernel is valid");
        Check(!gui::properties_rules::ValidateParameter("1 2; 3", kernel, error) &&
                  error.find("rows differ") != std::string::npos,
              "a ragged kernel names the row");
    }
    {
        // A Length Regulator's pins (TOFIX251 251.16): Durations from the
        // Data Loader, Predicted durations unwired (Speak cannot run), its
        // frames the audio pin's through the loss after it.
        auto loader = MakeNode(1, gui::NodeType::DataLoader, "Loader");
        AddOutput(loader, 11, "text");
        AddOutput(loader, 12, "durations");
        AddOutput(loader, 13, "audio");
        auto mel = MakeNode(2, gui::NodeType::MelSpectrogram, "Mel");
        AddInput(mel, 21, "Input");
        AddOutput(mel, 22, "Output");
        auto regulator = MakeNode(3, gui::NodeType::LengthRegulator, "Regulator");
        AddInput(regulator, 31, "Encodings");
        AddInput(regulator, 32, "Durations");
        AddInput(regulator, 33, "Predicted durations");
        AddOutput(regulator, 34, "Frames");
        auto loss = MakeNode(4, gui::NodeType::L1Loss, "Loss");
        AddInput(loss, 41, "Predictions");
        AddInput(loss, 42, "Targets");
        const std::vector<gui::MLNode> nodes = {loader, mel, regulator, loss};
        std::vector<gui::NodeLink> links;
        const auto link = [&](int from_node, int from_pin, int to_node, int to_pin) {
            gui::NodeLink l;
            l.id = static_cast<int>(links.size()) + 1;
            l.from_node = from_node;
            l.from_pin = from_pin;
            l.to_node = to_node;
            l.to_pin = to_pin;
            links.push_back(l);
        };
        link(1, 12, 3, 32);
        link(1, 13, 2, 21);
        link(3, 34, 4, 41);
        link(2, 22, 4, 42);
        gui::properties_truth::NodeTruthContext context;
        context.nodes = &nodes;
        context.links = &links;
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::LengthRegulator),
              "Length Regulator has truth rows of its own");
        const auto report = gui::properties_truth::ResolveNodeTruth(regulator, context);
        const auto* durations = FindProperty(report, "pin.durations");
        Check(durations && durations->message ==
                               "Training, Evaluate and Run Test: from 'Loader' (the Data Loader's durations pin).",
              "Durations row names the Data Loader");
        const auto* predicted = FindProperty(report, "pin.predicted_durations");
        Check(predicted && predicted->message == "Not wired: Speak cannot run this model." &&
                  HasStatus(*predicted, gui::properties_truth::TruthStatus::Missing),
              "Predicted durations row: not wired, Speak cannot run");
        const auto* frames = FindProperty(report, "pin.frames");
        Check(frames && frames->message == "As many as the recordings in the batch ('audio' pin); each row's own "
                                           "frames are the sum of its durations, and the layers after it mask the "
                                           "rest.",
              "Frames row names the audio pin");
    }
    {
        // A Monotonic Alignment (TOFIX251 251.16a): Means from a Time
        // Distributed, Frames from the audio pin through the Mel node, its
        // Durations into the prior Length Regulator of the same Means, whose
        // MSE Loss reads the audio pin. Then the same graph broken.
        auto loader = MakeNode(1, gui::NodeType::DataLoader, "Loader");
        AddOutput(loader, 11, "text");
        AddOutput(loader, 12, "durations");
        AddOutput(loader, 13, "audio");
        auto mel = MakeNode(2, gui::NodeType::MelSpectrogram, "Mel");
        AddInput(mel, 21, "Input");
        AddOutput(mel, 22, "Output");
        auto means = MakeNode(5, gui::NodeType::TimeDistributed, "Means");
        AddInput(means, 51, "Input");
        AddOutput(means, 52, "Output");
        auto aligner = MakeNode(6, gui::NodeType::MonotonicAlignment, "Aligner");
        AddInput(aligner, 61, "Means");
        AddInput(aligner, 62, "Frames");
        AddOutput(aligner, 63, "Durations");
        auto prior = MakeNode(7, gui::NodeType::LengthRegulator, "Prior");
        AddInput(prior, 71, "Encodings");
        AddInput(prior, 72, "Durations");
        AddInput(prior, 73, "Predicted durations");
        AddOutput(prior, 74, "Frames");
        auto loss = MakeNode(8, gui::NodeType::MSELoss, "Prior loss");
        AddInput(loss, 81, "Predictions");
        AddInput(loss, 82, "Targets");
        const std::vector<gui::MLNode> nodes = {loader, mel, means, aligner, prior, loss};
        const auto make_link = [](int id, int from_node, int from_pin, int to_node, int to_pin) {
            gui::NodeLink l;
            l.id = id;
            l.from_node = from_node;
            l.from_pin = from_pin;
            l.to_node = to_node;
            l.to_pin = to_pin;
            return l;
        };
        const gui::NodeLink audio_to_mel = make_link(1, 1, 13, 2, 21);
        const gui::NodeLink means_to_aligner = make_link(2, 5, 52, 6, 61);
        const gui::NodeLink mel_to_aligner = make_link(3, 2, 22, 6, 62);
        const gui::NodeLink means_to_prior = make_link(4, 5, 52, 7, 71);
        const gui::NodeLink durations_to_prior = make_link(5, 6, 63, 7, 72);
        const gui::NodeLink prior_to_loss = make_link(6, 7, 74, 8, 81);
        const gui::NodeLink mel_to_loss = make_link(7, 2, 22, 8, 82);
        const std::vector<gui::NodeLink> links = {audio_to_mel,   means_to_aligner, mel_to_aligner, means_to_prior,
                                                  durations_to_prior, prior_to_loss, mel_to_loss};
        gui::properties_truth::NodeTruthContext context;
        context.nodes = &nodes;
        context.links = &links;
        {
            auto sound = MakeNode(9, gui::NodeType::MelToAudio, "Sound");
            AddInput(sound, 91, "Mel");
            const auto loose = gui::properties_truth::ResolveNodeTruth(sound, context);
            const auto* none = FindProperty(loose, "pin.mel");
            Check(none && HasStatus(*none, gui::properties_truth::TruthStatus::Missing) &&
                      none->message == "Mel to Audio 'Sound' has nothing on its Mel pin: wire the layer trained against "
                                       "the Mel, or delete the node.",
                  "Mel to Audio: nothing on its Mel pin is said");
            const std::vector<gui::NodeLink> to_sound = {make_link(1, 5, 52, 9, 91)};
            gui::properties_truth::NodeTruthContext wired = context;
            wired.links = &to_sound;
            const auto heard = gui::properties_truth::ResolveNodeTruth(sound, wired);
            const auto* row = FindProperty(heard, "pin.mel");
            Check(row && row->effective_value == "Means" && HasStatus(*row, gui::properties_truth::TruthStatus::OK),
                  "Mel to Audio: the Mel row names its source");
        }
        Check(gui::properties_truth::HasSpecializedTruthCoverage(gui::NodeType::MonotonicAlignment),
              "Monotonic Alignment has truth rows of its own");
        const auto report = gui::properties_truth::ResolveNodeTruth(aligner, context);
        const auto* row_means = FindProperty(report, "pin.means");
        Check(row_means && row_means->message == "Each character's Mel mean, from 'Means'." &&
                  HasStatus(*row_means, gui::properties_truth::TruthStatus::OK),
              "aligner: the Means row names its source");
        const auto* row_frames = FindProperty(report, "pin.frames");
        Check(row_frames && row_frames->effective_value == "Mel" &&
                  HasStatus(*row_frames, gui::properties_truth::TruthStatus::OK) &&
                  row_frames->message.find("the Data Loader's audio pin through 'Mel'") != std::string::npos,
              "aligner: the Frames row names the audio pin through the Mel node: " +
                  (row_frames ? row_frames->message : std::string("(no row)")));
        const auto* row_durations = FindProperty(report, "pin.durations");
        Check(row_durations && HasStatus(*row_durations, gui::properties_truth::TruthStatus::OK) &&
                  row_durations->message.find("read by 'Prior'.") != std::string::npos,
              "aligner: the Durations row names what reads them: " +
                  (row_durations ? row_durations->message : std::string("(no row)")));
        const auto* row_alignment = FindProperty(report, "alignment");
        Check(row_alignment && HasStatus(*row_alignment, gui::properties_truth::TruthStatus::OK) &&
                  row_alignment->message ==
                      "Monotonic Alignment: the most likely path of characters over frames; no gradient flows "
                      "through it; trained by the prior loss 'Prior loss'.",
              "aligner: the design's row, naming the prior loss: " +
                  (row_alignment ? row_alignment->message : std::string("(no row)")));

        // The regulator's Durations from the aligner, named so.
        const auto regulated = gui::properties_truth::ResolveNodeTruth(prior, context);
        const auto* from_aligner = FindProperty(regulated, "pin.durations");
        Check(from_aligner && HasStatus(*from_aligner, gui::properties_truth::TruthStatus::OK) &&
                  from_aligner->message == "Training, Evaluate and Run Test: from 'Aligner' (the Monotonic "
                                           "Alignment's Durations, found while training).",
              "Length Regulator: Durations from a Monotonic Alignment, named so: " +
                  (from_aligner ? from_aligner->message : std::string("(no row)")));
        // With no regulator that can speak, the prior's Predicted durations
        // are missing (Speak cannot run the model).
        const auto* alone = FindProperty(regulated, "pin.predicted_durations");
        Check(alone && alone->effective_value == "Not wired" &&
                  HasStatus(*alone, gui::properties_truth::TruthStatus::Missing),
              "Length Regulator: the prior with nothing that speaks is missing Predicted durations: " +
                  (alone ? alone->effective_value : std::string("(no row)")));
        // With a decoder that has Predicted durations, the aligner's prior
        // needs none (never spoken).
        {
            auto head = MakeNode(9, gui::NodeType::TimeDistributed, "Duration head");
            AddInput(head, 91, "Input");
            AddOutput(head, 92, "Output");
            auto decoder = MakeNode(10, gui::NodeType::LengthRegulator, "Decoder");
            AddInput(decoder, 101, "Encodings");
            AddInput(decoder, 102, "Durations");
            AddInput(decoder, 103, "Predicted durations");
            AddOutput(decoder, 104, "Frames");
            std::vector<gui::MLNode> speaking_nodes = nodes;
            speaking_nodes.push_back(head);
            speaking_nodes.push_back(decoder);
            std::vector<gui::NodeLink> speaking_links = links;
            speaking_links.push_back(make_link(20, 9, 92, 10, 103));
            gui::properties_truth::NodeTruthContext speaking;
            speaking.nodes = &speaking_nodes;
            speaking.links = &speaking_links;
            const auto prior_report = gui::properties_truth::ResolveNodeTruth(prior, speaking);
            const auto* prior_predicted = FindProperty(prior_report, "pin.predicted_durations");
            Check(prior_predicted && prior_predicted->effective_value == "not needed" &&
                      HasStatus(*prior_predicted, gui::properties_truth::TruthStatus::OK),
                  "Length Regulator: the aligner's prior needs no Predicted durations: " +
                      (prior_predicted ? prior_predicted->effective_value : std::string("(no row)")));
        }

        // Broken: the Frames straight from the audio pin (A3), the Durations
        // read by nothing (A6), so no prior loss trains the Means (A5).
        const gui::NodeLink audio_to_aligner = make_link(3, 1, 13, 6, 62);
        const std::vector<gui::NodeLink> broken_links = {audio_to_mel, means_to_aligner, audio_to_aligner,
                                                         means_to_prior, prior_to_loss, mel_to_loss};
        gui::properties_truth::NodeTruthContext broken_context;
        broken_context.nodes = &nodes;
        broken_context.links = &broken_links;
        const auto broken = gui::properties_truth::ResolveNodeTruth(aligner, broken_context);
        const auto* raw_frames = FindProperty(broken, "pin.frames");
        Check(raw_frames && HasStatus(*raw_frames, gui::properties_truth::TruthStatus::Missing) &&
                  raw_frames->message == "Monotonic Alignment 'Aligner' aligns to the recordings' Mel frames: wire "
                                         "its Frames pin from the Data Loader's audio pin, through the Mel node.",
              "aligner: Frames without the Mel node, in Compile's words");
        const auto* unread = FindProperty(broken, "pin.durations");
        Check(unread && HasStatus(*unread, gui::properties_truth::TruthStatus::Missing) &&
                  unread->message == "Monotonic Alignment 'Aligner' finds durations that nothing reads: wire its "
                                     "Durations output to a Length Regulator.",
              "aligner: Durations read by nothing, in Compile's words");
        const auto* untrained = FindProperty(broken, "alignment");
        Check(untrained && HasStatus(*untrained, gui::properties_truth::TruthStatus::Missing) &&
                  untrained->message == "Monotonic Alignment 'Aligner' learns from its Means, and no loss trains "
                                        "them: add a Length Regulator from the same Means and these Durations into "
                                        "an MSE Loss whose Targets are the Data Loader's audio pin.",
              "aligner: no prior loss, in Compile's words");
    }
    std::cout << "Properties truth resolver tests passed\n";
    return 0;
}
