// A graph that learns matching pairs, at Compile (TOFIX222):
//
//   Data Loader (text)  -> layers -> Dense -> Paired Embeddings (A)
//   Data Loader (audio) -> layers -> Dense -> Paired Embeddings (B)
//   Paired Embeddings -> Matching Pairs Loss (Predictions)
//   Data Loader (text) -> Matching Pairs Loss (Same item)
//
// The loss finds each row of A among the batch's rows of B. What makes such a
// run teach nothing is refused here by name: a side that already holds what
// the other is made from, no other row to compare with, or a prediction that is
// not the two sides.

#include "graph_compiler.h"

#include "count_text.h"
#include "error_codes.h"
#include "graph_node_factory.h"
#include "graph_topology_utils.h"
#include "loss_node_types.h"
#include "matching_pairs.h"
#include "node_metadata_registry.h"
#include "pair_recall_collector.h"
#include "weight_match.h"

#include <algorithm>
#include <string>
#include <unordered_set>
#include <vector>

namespace cyxwiz {

namespace {

const gui::NodeLink* LinkInto(const std::vector<gui::NodeLink>& links, const gui::NodePin* pin) {
    if (!pin) return nullptr;
    const auto found =
        std::find_if(links.begin(), links.end(), [pin](const gui::NodeLink& l) { return l.to_pin == pin->id; });
    return found == links.end() ? nullptr : &*found;
}

std::string Quoted(const gui::MLNode& node) { return "'" + node.name + "'"; }

void Report(TrainingConfiguration& config, IssueLevel level, const gui::MLNode& on, std::string words,
            const char* code) {
    config.issues.push_back({level, on.id, on.name, std::move(words), code});
}

// "'Loss' (MSE Loss)"
std::string WithType(const gui::MLNode& node) {
    auto& registry = NodeMetadataRegistry::Instance();
    if (!registry.IsInitialized()) registry.Initialize();
    const NodeMetadata* metadata = registry.GetMetadata(node.type);
    return Quoted(node) + (metadata ? " (" + metadata->name + ")" : "");
}

std::string RowsText(size_t rows) { return CountText(rows) + (rows == 1 ? " row" : " rows"); }

}  // namespace

std::vector<size_t> GraphCompiler::CompilePairedEmbeddings(
    const gui::MLNode& node, const std::vector<gui::NodeLink>& links,
    const std::unordered_map<int, std::vector<size_t>>& pin_shapes, TrainingConfiguration& config) const {
    const auto refuse = [&](const std::string& words, const char* code) {
        Report(config, IssueLevel::Error, node, Quoted(node) + words, code);
    };
    PairedEmbeddingsSettings settings;
    bool usable = true;
    if (const std::string error = ReadPairedEmbeddings(node.parameters, settings); !error.empty()) {
        refuse(": " + error, errors::Compiler::InvalidParameter);
        usable = false;
    }

    // Each side: one row of numbers per sample, made by an encoder.
    std::vector<size_t> sizes;  // of the sides that are such a row, and known
    for (size_t side = 0; side < 2 && side < node.inputs.size(); ++side) {
        const gui::NodePin& pin = node.inputs[side];
        const gui::NodeLink* link = LinkInto(links, &pin);
        if (!link) continue;  // the required-input check's
        const auto part = std::find_if(config.fields.begin(), config.fields.end(), [link](const CompiledFieldPin& field) {
            return field.pin_id == link->from_pin && field.dtype != DataType::Float32;
        });
        if (part != config.fields.end()) {
            refuse(" compares what two encoders make of their parts, and " + pin.name + " gets the " + part->name +
                       " itself: put its encoder between them, such as an Embedding, a GRU and a Dense",
                   errors::Compiler::InvalidConnectivity);
            usable = false;
            continue;
        }
        const auto shape = pin_shapes.find(link->from_pin);
        if (shape == pin_shapes.end() || shape->second.empty()) continue;  // not known, or refused before
        if (shape->second.size() == 1) {
            sizes.push_back(shape->second.front());
            continue;
        }
        refuse(" reads one row of numbers per sample on " + pin.name + " and gets " +
                   weight_match::ShapeText(shape->second) +
                   (shape->second.size() == 2
                        ? ": end the steps first with a GRU, an Attentive Pool or a Global Avg Pool"
                        : ": end the image first with a Global Avg Pool or a Flatten"),
               errors::Compiler::TensorShapeMismatch);
        usable = false;
    }
    if (sizes.size() == 2 && sizes[0] != sizes[1]) {
        refuse(" compares A and B number by number, and they have " + std::to_string(sizes[0]) + " and " +
                   std::to_string(sizes[1]) + ": end both encoders with a Dense of the same size",
               errors::Compiler::TensorShapeMismatch);
        usable = false;
    }
    if (!usable || sizes.empty()) return {};
    // Two rows a sample, A's and B's; Sigmoid's bias has its own number.
    return {2, sizes.front() + (settings.form == MatchingPairsForm::Sigmoid ? 1 : 0)};
}

void GraphCompiler::CheckMatchingPairs(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                       const gui::MLNode* dataset_node, Purpose purpose,
                                       TrainingConfiguration& config) const {
    const auto refuse = [&config](const gui::MLNode& on, std::string words, const char* code) {
        Report(config, IssueLevel::Error, on, std::move(words), code);
    };

    // The loss's Predictions are a Paired Embeddings, whose form is the loss's.
    std::vector<const gui::MLNode*> losses;
    std::unordered_set<int> not_fed;  // the losses that something else feeds
    for (size_t i = 0; i < config.losses.size(); ++i) {
        CompiledLoss& compiled = config.losses[i];
        const gui::MLNode* loss = LossComparesPairs(compiled.type) ? NodeById(nodes, compiled.node_id) : nullptr;
        if (!loss) continue;
        losses.push_back(loss);
        const gui::MLNode* source = PredictionSourceOf(*loss, nodes, links);
        if (!source) continue;  // the required-input check's
        if (source->type != gui::NodeType::PairedEmbeddings) {
            not_fed.insert(loss->id);
            refuse(*loss,
                   Quoted(*loss) + " needs a Paired Embeddings before it, which takes the two encoders and holds the "
                       "learned scale; " + Quoted(*source) + " feeds it. Wire the two encoders into a Paired Embeddings, "
                       "and that into the loss",
                   errors::Compiler::InvalidConnectivity);
            continue;
        }
        PairedEmbeddingsSettings settings;
        if (!ReadPairedEmbeddings(source->parameters, settings).empty()) continue;  // refused on the layer
        const char* form = kPairFormWords[static_cast<size_t>(settings.form)];
        compiled.params[kPairFormParameter] = form;
        if (i == 0) config.loss_params[kPairFormParameter] = form;
    }

    // Nothing else reads the two rows a Paired Embeddings gives.
    std::vector<const gui::MLNode*> pairs;
    for (const CompiledGraphNode& planned : config.graph_plan.nodes) {
        if (planned.type != gui::NodeType::PairedEmbeddings) continue;
        const gui::MLNode* layer = NodeById(nodes, planned.node_id);
        if (!layer) continue;
        pairs.push_back(layer);
        std::unordered_set<int> said;
        for (const CompiledGraphEdge& edge : config.graph_plan.edges) {
            if (edge.from_node_id != layer->id) continue;
            const gui::MLNode* reader = NodeById(nodes, edge.to_node_id);
            if (!reader || LossComparesPairs(reader->type) ||
                !(config.graph_plan.IsLossNode(reader->id) || IsModelNode(*reader)) || !said.insert(reader->id).second)
                continue;
            // On the way to a loss refused above.
            const auto after = CollectReachableNodeIds(reader->id, links);
            if (std::any_of(not_fed.begin(), not_fed.end(), [&after](int loss) { return after.count(loss) > 0; }))
                continue;
            refuse(*layer,
                   Quoted(*layer) + " gives two rows of numbers per sample for a Matching Pairs Loss, and " +
                       WithType(*reader) + " reads it",
                   errors::Compiler::InvalidConnectivity);
        }
    }

    // A pair is two parts of one row, and a third says which rows are the same.
    if (!losses.empty() && dataset_node && !gui::IsPairedSpeechDataInput(*dataset_node) && config.loader_pins.Empty()) {
        refuse(*losses.front(),
               Quoted(*losses.front()) + " learns which two parts of a row belong together, such as a recording and its "
                   "text, and " + Quoted(*dataset_node) + " gives one part a row: open a table with both, or recordings "
                   "with their texts as Paired speech, and give each part its own pin on the Data Loader",
               errors::Compiler::InvalidConnectivity);
    } else if (!config.fields.empty()) {
        for (const gui::MLNode* layer : pairs) {
            const auto sides = PairSideParts(config.graph_plan, layer->id);
            std::vector<std::string> shared;
            for (const std::string& part : sides[0])
                if (std::find(sides[1].begin(), sides[1].end(), part) != sides[1].end()) shared.push_back(part);
            if (shared.empty()) continue;
            refuse(*layer,
                   "A and B of " + Quoted(*layer) + " are both made from " + PartsText(shared) + ": a pair would match by " +
                       (shared.size() == 1 ? "its " + shared.front() : "those") + " alone and teach nothing. Give each "
                       "side its own part",
                   errors::Compiler::InvalidConnectivity);
        }
        for (const CompiledLoss& compiled : config.losses) {
            const gui::MLNode* loss = LossComparesPairs(compiled.type) ? NodeById(nodes, compiled.node_id) : nullptr;
            if (!loss || !LinkInto(links, LossTargetsPin(*loss))) continue;
            // Rows of a table are the same thing by the values of any pin, two
            // recordings by what is said in them.
            const CompiledFieldPin* part = config.FieldNamed(compiled.target_part);
            if (part && (config.loader_pins.OfTable() || part->type == kTextType)) continue;
            const CompiledFieldPin* text = config.FieldOfType(kTextType);
            refuse(*loss,
                   Quoted(*loss) + " \xC2\xB7 Same item says which rows are the same thing: wire the Data Loader's " +
                       (text ? text->name : "text") + " to it",
                   errors::Compiler::InvalidConnectivity);
        }
    }

    // The rows of a batch are each other's wrong answers.
    if (losses.empty() || purpose == Purpose::ModelImport) return;
    const gui::MLNode& loss = *losses.front();
    const size_t batch = config.batch_size > 0 ? static_cast<size_t>(config.batch_size) : 0;  // 0: refused elsewhere
    const auto [train, validation, test] = config.field_rows;
    const gui::MLNode* loader = NodeById(nodes, config.field_node_id);
    const auto warn = [&](const gui::MLNode* on, std::string words) {
        Report(config, IssueLevel::Warning, on ? *on : loss, std::move(words), errors::Compiler::GenericIssue);
    };
    if (batch == 1) {
        refuse(loss,
               Quoted(loss) + " compares each row with the other rows of its batch, and the batch size is 1: there is "
                   "nothing to compare with. Set the Data Loader's batch size to 2 or more; larger is better",
               errors::Compiler::InvalidParameter);
    } else if (train == 1) {
        refuse(loss,
               Quoted(loss) + " compares each row with the other rows of its batch, and Train has 1 row: there is "
                   "nothing to compare with. Give Train more rows",
               errors::Data::InvalidSplit);
    } else if (config.drop_last && train > 0 && batch > train) {
        refuse(loader ? *loader : loss,
               "Train has " + RowsText(train) + " and the batch size is " + CountText(batch) + ": with Drop last on, no "
                   "batch is full and nothing is trained. Set the batch size to " + CountText(train) + " or less, or turn "
                   "off Drop last",
               errors::Compiler::InvalidParameter);
    } else if (batch > 1 && train % batch == 1 && !config.drop_last) {
        warn(loader, "The last Train batch has one row, which has no wrong answer to learn from: turn on Drop last on "
                     "the Data Loader");
    }
    // Beside several losses it is refused already.
    if (batch > 1 && config.grad_accum_steps > 1 && config.losses.size() == 1)
        warn(loader, "Gradient accumulation adds up the batches' gradients, and each row is still compared with its own "
                     "batch of " + CountText(batch) + " only: it does not make the task of a batch of " +
                         CountText(batch * static_cast<size_t>(config.grad_accum_steps)) + ". For that, raise the batch "
                     "size");
    constexpr size_t most = PairRecallCollector::kFirstRows.back();
    for (const auto& [part, rows] : {std::pair{"Validation", validation}, std::pair{"Test", test}}) {
        if (rows == 0 || rows > most) continue;
        warn(NodeById(nodes, config.data_split_node_id),
             std::string(part) + " has " + RowsText(rows) + ": recall@" + std::to_string(most) + " of " +
                 RowsText(rows) + " is always 100 %. Give " + part + " more rows");
    }
}

}  // namespace cyxwiz
