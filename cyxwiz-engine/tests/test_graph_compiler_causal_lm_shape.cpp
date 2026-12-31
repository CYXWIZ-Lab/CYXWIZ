void RunGraphCompileTaskTests();
#include "../src/core/graph_compiler.h"
#include "../src/gui/loaders/data_loader.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::loaders {

DataLoader* GetByCategory(FileCategory) {
    return nullptr;
}

DataLoader* GetByRegisteredDataset(const std::string&) {
    return nullptr;
}

FileCategory FileCategoryFromString(const std::string&) {
    return FileCategory::Tabular;
}

} // namespace cyxwiz::loaders

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

gui::NodePin Pin(int id,
                 gui::PinType type,
                 const std::string& name,
                 bool is_input,
                 bool required = true) {
    gui::NodePin pin;
    pin.id = id;
    pin.type = type;
    pin.name = name;
    pin.is_input = is_input;
    pin.is_required = required;
    return pin;
}

gui::MLNode Node(int id,
                 gui::NodeType type,
                 const std::string& name,
                 std::vector<gui::NodePin> inputs,
                 std::vector<gui::NodePin> outputs) {
    gui::MLNode node;
    node.id = id;
    node.type = type;
    node.name = name;
    node.inputs = std::move(inputs);
    node.outputs = std::move(outputs);
    return node;
}

gui::NodeLink Link(int id, int from_node, int from_pin, int to_node, int to_pin) {
    gui::NodeLink link;
    link.id = id;
    link.from_node = from_node;
    link.from_pin = from_pin;
    link.to_node = to_node;
    link.to_pin = to_pin;
    return link;
}

bool HasErrorText(const cyxwiz::TrainingConfiguration& config,
                  const std::string& text) {
    for (const auto& issue : config.issues) {
        if (issue.level == cyxwiz::IssueLevel::Error &&
            issue.message.find(text) != std::string::npos) {
            return true;
        }
    }
    return false;
}

} // namespace

int main() {
    auto data = Node(1,
                     gui::NodeType::DataInput,
                     "Token features",
                     {},
                     {Pin(101, gui::PinType::Tensor, "Data", false),
                      Pin(102, gui::PinType::Labels, "Labels", false)});
    data.parameters["dataset_name"] = "causal_lm_shape_dataset";
    data.parameters["data_loaded"] = "true";
    data.parameters["file_category"] = "tabular";
    data.parameters["shape"] = "[4]";
    data.parameters["create_causal_lm_targets"] = "true";
    data.parameters["max_sequence_length"] = "7";

    auto decoder = Node(2,
                        gui::NodeType::TransformerDecoder,
                        "Decoder",
                        {Pin(201, gui::PinType::Tensor, "Input", true)},
                        {Pin(202, gui::PinType::Tensor, "Output", false)});
    decoder.parameters["d_model"] = "4";
    decoder.parameters["num_heads"] = "2";
    decoder.parameters["dim_feedforward"] = "8";
    decoder.parameters["dropout"] = "0";

    auto head = Node(3,
                     gui::NodeType::TimeDistributed,
                     "Token Head",
                     {Pin(301, gui::PinType::Tensor, "Input", true)},
                     {Pin(302, gui::PinType::Tensor, "Output", false)});
    head.parameters["units"] = "6";

    auto output = Node(4,
                       gui::NodeType::Output,
                       "Sequence Logits",
                       {Pin(401, gui::PinType::Tensor, "Input", true)},
                       {});
    output.parameters["num_classes"] = "6";

    auto loss = Node(5,
                     gui::NodeType::CrossEntropyLoss,
                     "Token Loss",
                     {Pin(501, gui::PinType::Tensor, "Predictions", true),
                      Pin(502, gui::PinType::Labels, "Targets", true)},
                     {Pin(503, gui::PinType::Tensor, "Loss", false, false)});

    auto optimizer = Node(6,
                          gui::NodeType::Adam,
                          "Adam",
                          {},
                          {Pin(601, gui::PinType::Optimizer, "Optimizer", false)});

    const std::vector<gui::MLNode> nodes = {
        data, decoder, head, output, loss, optimizer};
    const std::vector<gui::NodeLink> links = {
        Link(1, 1, 101, 2, 201),
        Link(2, 2, 202, 3, 301),
        Link(3, 3, 302, 4, 401),
        Link(4, 3, 302, 5, 501),
        Link(5, 1, 102, 5, 502),
        Link(6, 6, 601, 5, 503),
    };

    cyxwiz::GraphCompiler compiler;
    const cyxwiz::TrainingConfiguration config =
        compiler.Compile(nodes, links, true);

    Check(config.is_valid,
          "causal LM graph should compile without shape errors: " +
              config.error_message);
    Check(config.input_shape == std::vector<size_t>({7, 4}),
          "causal LM DataInput should preserve [seq, features] shape");
    Check(config.input_size == 4,
          "causal LM input_size should be per-token feature width");
    Check(config.layers.size() == 2,
          "causal LM graph should compile decoder plus token head");
    Check(config.layers[0].input_shape == std::vector<size_t>({7, 4}),
          "decoder should receive sequence-shaped input");
    Check(config.layers[0].output_shape == std::vector<size_t>({7, 4}),
          "decoder should preserve sequence-shaped output");
    Check(config.layers[1].input_shape == std::vector<size_t>({7, 4}),
          "TimeDistributed should receive sequence-shaped input");
    Check(config.layers[1].output_shape == std::vector<size_t>({7, 6}),
          "TimeDistributed should produce [seq, vocab] output shape");
    Check(!HasErrorText(config, "TimeDistributed requires sequence input shape"),
          "causal LM graph should not report TimeDistributed shape error");

    // One ignore index for the targets, the loss and the metrics (TOFIX223
    // 0.19): the loss's ignore_index is what the batcher fills the
    // positions that are no target with.
    auto lm_nodes = nodes;
    auto lm_links = links;
    auto lm_loader = Node(91, gui::NodeType::DataLoader, "Next-token loader",
                          {Pin(911, gui::PinType::Tensor, "Input", true)},
                          {Pin(912, gui::PinType::Tensor, "Data", false)});
    lm_loader.parameters["create_causal_lm_targets"] = "true";
    lm_nodes.push_back(lm_loader);
    lm_links[0] = Link(1, 1, 101, 91, 911);
    lm_links.push_back(Link(91, 91, 912, 2, 201));
    const auto lm_default = compiler.Compile(lm_nodes, lm_links, true);
    Check(lm_default.sequence_batch.create_causal_lm_targets && lm_default.sequence_batch.target_ignore_index == -100,
          "causal LM targets default to ignore index -100");
    Check(lm_default.sequence_batch.max_sequence_length == 7, "an unset loader inherits the input length");
    {
        auto saved = lm_nodes;
        saved.front().parameters.erase("max_sequence_length");
        saved.front().parameters["sequence_max_sequence_length"] = " +0007 ";
        const auto legacy = compiler.Compile(saved, lm_links, true);
        Check(legacy.is_valid && legacy.input_shape == std::vector<size_t>{7, 4} &&
                  legacy.sequence_batch.max_sequence_length == 7,
              "legacy decimal length drives both the causal shape and batch contract");
        saved.front().parameters["sequence_max_sequence_length"] = "7steps";
        const auto rejected = compiler.Compile(saved, lm_links, true);
        Check(!rejected.is_valid && HasErrorText(rejected, "sequence_max_sequence_length must be an integer"),
              "a partial saved input length is rejected before shape inference");
    }
    for (const char* bad : {"-1", "7.5", "7steps", "2147483648", "999999999999999999999", "  ", "+"}) {
        auto invalid = lm_nodes;
        invalid.front().parameters["max_sequence_length"] = bad;
        const auto input = compiler.Compile(invalid, lm_links, true);
        Check(!input.is_valid && HasErrorText(input, "max_sequence_length must be an integer from 0"),
              std::string("reject invalid Data Input length: ") + bad);
        invalid = lm_nodes;
        invalid.back().parameters["sequence_length"] = bad;
        const auto loader = compiler.Compile(invalid, lm_links, true);
        Check(!loader.is_valid && HasErrorText(loader, "sequence_length must be an integer from 0"),
              std::string("reject invalid Data Loader alias: ") + bad);
    }
    for (const char* key : {"max_sequence_length", "sequence_length"}) {
        auto saved = lm_nodes;
        for (const char* inferred : {"0", ""}) {
            saved.back().parameters[key] = inferred;
            const auto configured = compiler.Compile(saved, lm_links, true);
            Check(configured.is_valid && configured.sequence_batch.max_sequence_length == 0,
                  "a loader can explicitly infer the length");
        }
        saved.back().parameters[key] = " +0005 ";
        const auto five = compiler.Compile(saved, lm_links, true);
        Check(five.is_valid && five.sequence_batch.max_sequence_length == 5,
              "explicit saved loader lengths preserve whitespace, plus and leading zeros");
    }
    {
        auto builder = lm_nodes;
        builder.back().type = gui::NodeType::NERSequenceBuilder;
        builder.back().parameters["max_sequence_length"] = "5tokens";
        const auto invalid = compiler.Compile(builder, lm_links, true);
        Check(!invalid.is_valid && HasErrorText(invalid, "max_sequence_length must be an integer from 0"),
              "a malformed NER sequence maximum cannot silently switch to inferred length");
    }
    {
        auto padded = lm_nodes;
        auto padding = Node(92, gui::NodeType::TextPadding, "Padding",
                            {Pin(921, gui::PinType::Tensor, "Tokens", true)},
                            {Pin(922, gui::PinType::Tensor, "Padded", false)});
        padding.parameters["max_length"] = "11";
        padded.push_back(padding);
        const auto off_path = compiler.Compile(padded, lm_links, true);
        Check(off_path.sequence_batch.max_sequence_length == 7,
              "disconnected padding does not resize the training sequence");
        auto connected = lm_links;
        connected[0] = Link(1, 1, 101, 92, 921);
        connected.push_back(Link(92, 92, 922, 91, 911));
        const auto active = compiler.Compile(padded, connected, true);
        Check(active.sequence_batch.max_sequence_length == 11, "active padding applies its length");
        for (const char* value : {"0", "11x", "2147483648"}) {
            padded.back().parameters["max_length"] = value;
            const auto invalid = compiler.Compile(padded, connected, true);
            Check(!invalid.is_valid && HasErrorText(invalid, "max_length must be an integer from 1"),
                  "active TextPadding requires a positive length");
            Check(!HasErrorText(compiler.Compile(padded, lm_links, true), "max_length must be an integer"),
                  "a disconnected padding setting cannot reject the training contract");
        }
    }
    lm_nodes[4].parameters["ignore_index"] = "0";
    const auto skip_pad = compiler.Compile(lm_nodes, lm_links, true);
    Check(skip_pad.sequence_batch.target_ignore_index == 0,
          "a Cross Entropy ignore_index of 0 is the language-model targets' ignore index (got " +
              std::to_string(skip_pad.sequence_batch.target_ignore_index) + ")");
    lm_nodes[4].type = gui::NodeType::NLLLoss;
    const auto nll_skip_pad = compiler.Compile(lm_nodes, lm_links, true);
    Check(nll_skip_pad.sequence_batch.target_ignore_index == 0,
          "an NLL Loss ignore_index of 0 is the language-model targets' ignore index too (got " +
              std::to_string(nll_skip_pad.sequence_batch.target_ignore_index) + ")");
    for (const char* invalid : {"0.5", "1tag", "2147483648", "-2147483649", "  "}) {
        auto bad = lm_nodes;
        bad[4].parameters["ignore_index"] = invalid;
        const auto rejected = compiler.Compile(bad, lm_links, true);
        Check(!rejected.is_valid && HasErrorText(rejected, "ignore_index must be a signed 32-bit integer"),
              std::string("invalid NLL padding ID must fail compilation: ") + invalid);
    }
    {
        auto next = lm_nodes;
        next[4].type = gui::NodeType::CrossEntropyLoss;
        next[4].parameters.erase("ignore_index");
        next.back().parameters["target_ignore_index"] = "-7token";
        const auto bad = compiler.Compile(next, lm_links, true);
        Check(!bad.is_valid && HasErrorText(bad, "target_ignore_index must be a signed 32-bit integer"),
              "a partial Data Loader padding ID must fail compilation");
        next.back().parameters["target_ignore_index"] = " -007 ";
        const auto valid = compiler.Compile(next, lm_links, true);
        Check(valid.is_valid && valid.sequence_batch.target_ignore_index == -7,
              "a saved decimal padding ID keeps its value");
    }

    // A Conv1D after the decoder (TOFIX251 251.20a): its window reads the
    // tokens after each one, so Compile warns; fewer steps than targets are
    // refused.
    Check(lm_default.is_valid, "the next-token graph itself compiles: " + lm_default.error_message);
    for (const auto& [kernel, stride] : {std::pair{"3", "1"}, std::pair{"1", "1"}, std::pair{"3", "2"}}) {
        auto conv_nodes = lm_nodes;
        auto conv_links = lm_links;
        conv_nodes[4].type = gui::NodeType::CrossEntropyLoss;
        auto conv = Node(7, gui::NodeType::Conv1D, "Conv", {Pin(701, gui::PinType::Tensor, "Input", true)},
                         {Pin(702, gui::PinType::Tensor, "Output", false)});
        conv.parameters = {{"filters", "4"}, {"kernel_size", kernel}, {"stride", stride}, {"padding", "same"}};
        conv_nodes.push_back(conv);
        conv_links[1] = Link(2, 2, 202, 7, 701);
        conv_links.push_back(Link(92, 7, 702, 3, 301));
        const auto convolved = compiler.Compile(conv_nodes, conv_links, true);
        const std::string name = std::string("a Conv1D of kernel ") + kernel + " and stride " + stride;
        if (std::string(stride) == "2") {
            Check(!convolved.is_valid && HasErrorText(convolved, "needs one prediction per token, but 'Conv' changes the "
                                                                 "number of steps (7 to 4)"),
                  name + " before next-token targets is refused: " + convolved.error_message);
            continue;
        }
        Check(convolved.is_valid, name + " before next-token targets compiles: " + convolved.error_message);
        const bool warned = std::any_of(convolved.issues.begin(), convolved.issues.end(), [](const auto& issue) {
            return issue.level == cyxwiz::IssueLevel::Warning && issue.node_name == "Conv" &&
                   issue.message.find("reads the tokens after each token too") != std::string::npos;
        });
        Check(warned == (std::string(kernel) == "3"), name + (warned ? " is warned" : " is not warned"));
    }

    Check(config.model_seed == -1, "old graph without model seed must remain unset");
    auto seeded_nodes = nodes;
    auto seeded_links = links;
    auto loader = Node(90, gui::NodeType::DataLoader, "Seeded loader",
        {Pin(901, gui::PinType::Tensor, "Input", true)},
        {Pin(902, gui::PinType::Tensor, "Data", false)});
    loader.parameters["seed"] = "97";
    seeded_nodes.push_back(loader);
    seeded_links[0] = Link(1, 1, 101, 90, 901);
    seeded_links.push_back(Link(90, 90, 902, 2, 201));
    for (const auto& value : {"-1", "0", "52", "2147483647"}) {
        seeded_nodes.back().parameters["model_seed"] = value;
        // Graph serialization preserves parameter strings, including the unset sentinel.
        const nlohmann::json saved = seeded_nodes.back().parameters;
        seeded_nodes.back().parameters = nlohmann::json::parse(saved.dump()).get<decltype(loader.parameters)>();
        const auto seeded = compiler.Compile(seeded_nodes, seeded_links, true);
        Check(seeded.is_valid, "seeded graph should compile: " + seeded.error_message);
        Check(seeded.model_seed == std::stoi(value) && seeded.dataloader_seed == 97,
              "model and data seeds must propagate independently");
    }
    for (const auto& value : {"-2", "2147483648", "1x", "", "1.5"}) {
        seeded_nodes.back().parameters["model_seed"] = value;
        const auto invalid = compiler.Compile(seeded_nodes, seeded_links, true);
        Check(!invalid.is_valid && HasErrorText(invalid, "Model RNG seed"), "invalid model seed must fail compilation");
    }
    // Preview settings participate in real graph compilation and parameter persistence.
    seeded_nodes.back().parameters["model_seed"] = "52";
    seeded_nodes.back().parameters["generation_preview_enabled"] = "false";
    seeded_nodes.back().parameters["generation_preview_every"] = "invalid";
    Check(compiler.Compile(seeded_nodes, seeded_links, true).is_valid,
          "disabled previews ignore their other settings");
    seeded_nodes.back().parameters["generation_preview_enabled"] = "true";
    seeded_nodes.back().parameters["generation_preview_prompt_set"] = R"([{"text":"one\ntwo"}])";
    const auto bad_preview = compiler.Compile(seeded_nodes, seeded_links, true);
    Check(!bad_preview.is_valid && HasErrorText(bad_preview, "Generation previews:"),
          "invalid enabled preview cadence must fail graph compilation");
    seeded_nodes.back().parameters["generation_preview_every"] = "20";
    const nlohmann::json saved_preview = seeded_nodes.back().parameters;
    seeded_nodes.back().parameters = nlohmann::json::parse(saved_preview.dump()).get<decltype(loader.parameters)>();
    Check(seeded_nodes.back().parameters.at("generation_preview_prompt_set") == R"([{"text":"one\ntwo"}])",
          "multi-line prompts must survive graph parameter serialization");
    const auto noncausal = compiler.Compile(seeded_nodes, seeded_links, true);
    Check(!noncausal.is_valid && HasErrorText(noncausal, "causal next-token targets"),
          "previews must reject a noncausal training contract");
    seeded_nodes.back().parameters["create_causal_lm_targets"] = "true";
    seeded_nodes.back().parameters["max_sequence_length"] = "7";
    const auto missing_artifact = compiler.Compile(seeded_nodes, seeded_links, true);
    Check(!missing_artifact.is_valid && HasErrorText(missing_artifact, "vocabulary metadata"),
          "enabled previews must reject a dataset without the training vocabulary artifact");
    // TOFIX124 B10: a Tokenizer in causal_windows mode makes the windows when
    // Train prepares the data, so the vocabulary comes from them at run time.
    {
        auto windowed_nodes = seeded_nodes;
        auto windowed_links = seeded_links;
        auto tokenizer = Node(80, gui::NodeType::TextTokenizer, "Characters",
            {Pin(801, gui::PinType::Tensor, "Input", true)},
            {Pin(802, gui::PinType::Tensor, "Output", false)});
        tokenizer.parameters["tokenizer_type"] = "2";
        tokenizer.parameters["output_mode"] = "causal_windows";
        tokenizer.parameters["text_col"] = "text";
        tokenizer.parameters["document_id_col"] = "document_id";
        tokenizer.parameters["split_col"] = "split";
        tokenizer.parameters["max_length"] = "7";
        windowed_nodes.push_back(tokenizer);
        windowed_links[0] = Link(1, 1, 101, 80, 801);
        windowed_links.push_back(Link(80, 80, 802, 90, 901));
        const auto deferred = compiler.Compile(windowed_nodes, windowed_links, true);
        const bool told = std::any_of(deferred.issues.begin(), deferred.issues.end(), [](const auto& issue) {
            return issue.level == cyxwiz::IssueLevel::Info &&
                   issue.message.find("Generation previews decode with the vocabulary 'Characters'") != std::string::npos;
        });
        Check(!HasErrorText(deferred, "Generation preview") && told,
              "previews wait for the windows an in-graph causal_windows Tokenizer makes, and say so");
        for (const char* length : {"0", "7junk", "2147483648"}) {
            windowed_nodes.back().parameters["max_length"] = length;
            const auto invalid = compiler.Compile(windowed_nodes, windowed_links, true);
            Check(!invalid.is_valid && HasErrorText(invalid, "max_length must be an integer from 1"),
                  "a malformed tokenizer context cannot match the training length by prefix");
        }
        for (bool empty : {false, true}) {
            windowed_nodes.back().parameters.erase("max_length");
            if (empty) windowed_nodes.back().parameters["max_length"] = "";
            const auto defaults = compiler.Compile(windowed_nodes, windowed_links, true);
            Check(defaults.text_preprocessing.max_length == 256 &&
                      HasErrorText(defaults, "'Characters' makes windows of 256 tokens"),
                  "missing and empty tokenizer lengths use the runtime default in preflight and previews");
        }
        windowed_nodes.back().parameters["max_length"] = " +0007 ";
        const auto saved = compiler.Compile(windowed_nodes, windowed_links, true);
        Check(saved.text_preprocessing.max_length == 7 && !HasErrorText(saved, "Generation preview context"),
              "saved tokenizer lengths use the same decimal grammar for shape and previews");
        windowed_nodes.back().parameters["max_length"] = "5";
        const auto short_windows = compiler.Compile(windowed_nodes, windowed_links, true);
        Check(!short_windows.is_valid &&
                  HasErrorText(short_windows, "'Characters' makes windows of 5 tokens, the Data Loader trains on 7"),
              "previews still refuse windows shorter than the training context");
        windowed_nodes.back().parameters["output_mode"] = "padded";
        windowed_nodes.back().parameters["max_length"] = "7";
        Check(HasErrorText(compiler.Compile(windowed_nodes, windowed_links, true), "vocabulary metadata"),
              "a Tokenizer that makes no causal windows does not stand in for the vocabulary");
        windowed_nodes.back().parameters["output_mode"] = "wide";
        windowed_nodes.back().parameters["label_col"] = "label";
        windowed_nodes.back().parameters["max_length"] = "2147483647";
        const auto overflow = compiler.Compile(windowed_nodes, windowed_links, true);
        Check(!overflow.is_valid && HasErrorText(overflow, "max_length plus label_col"),
              "a labelled tokenizer table must fit Arrow's column index range");
    }
    RunGraphCompileTaskTests();
    std::cout << "Graph compiler causal LM shape test passed\n";
    return 0;
}
