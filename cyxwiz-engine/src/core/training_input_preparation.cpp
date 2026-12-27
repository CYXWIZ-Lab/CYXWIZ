#include "training_input_preparation.h"
#include "training_input_graph.h"
#include "graph_label_column.h"
#include "fitted_state_link.h"

#include "materialization_memory_guard.h"
#include "node_executors/pipeline_operator_factory.h"
#include "pipeline_runtime_capabilities.h"
#include "sparse_feature_dataset.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <set>

namespace cyxwiz {

using namespace training_input;

namespace {
// A split override names a prepared field. Walk the connected producers
// backwards to resolve the column available before fitting any transforms.
std::string SourceColumn(std::string label, int feeder, const std::vector<gui::MLNode>& nodes,
                         const std::vector<gui::NodeLink>& links) {
    const NodeIndex index(nodes);
    std::set<int> seen;
    while (seen.insert(feeder).second) {
        const auto* step = index.Find(feeder);
        if (!step || IsSource(*step)) break;
        if (step->type == gui::NodeType::RenameColumns) {
            std::string original;
            for (const auto& [from, to] : ParseRenameMapping(step->parameters)) {
                if (to != label) continue;
                if (!original.empty()) return {};  // ambiguous reverse mapping
                original = from;
            }
            if (!original.empty()) label = original;
        } else if (label == "y" && (step->type == gui::NodeType::TextTokenizer ||
                                    step->type == gui::NodeType::TFIDFVectorizer ||
                                    step->type == gui::NodeType::CountVectorizer)) {
            // These operators emit their configured label as the class field y.
            label = DeclaredColumn(*step, "label_col");
            if (label.empty()) return {};
        }
        int parent = -1;
        for (const auto& link : links) {
            if (link.to_node != feeder || PinIndex(step->inputs, link.to_pin) != 0) continue;
            if (parent >= 0) return {};
            parent = link.from_node;
        }
        feeder = parent;
    }
    return label;
}
}  // namespace

std::optional<TrainingSplitPolicy> TrainingSplitPolicyOf(const std::vector<gui::MLNode>& nodes,
                                                         const std::vector<gui::NodeLink>& links) {
    const auto* split = FindTrainingSplit(nodes, links);
    if (!split) return std::nullopt;

    const auto param = [](const gui::MLNode& node, const char* key) -> std::string {
        const auto it = node.parameters.find(key);
        return it == node.parameters.end() ? std::string() : it->second;
    };
    const auto number = [&param](const gui::MLNode& node, const char* key, float fallback) {
        try {
            const std::string value = param(node, key);
            return value.empty() ? fallback : std::stof(value);
        } catch (...) {
            return fallback;
        }
    };
    TrainingSplitPolicy policy;
    policy.train = number(*split, "train_ratio", policy.train);
    policy.val = number(*split, "val_ratio", policy.val);
    policy.test = number(*split, "test_ratio", policy.test);
    policy.seed = static_cast<uint32_t>(std::max(0.0f, number(*split, "seed", 42.0f)));
    const std::string stratified = param(*split, "stratified");
    policy.stratified = stratified == "true" || stratified == "1";
    // The split's own Shuffle (on when the node does not say), as the compiler
    // reads it: the Data Loader's shuffle orders the batches and has no say.
    const std::string shuffle = param(*split, "shuffle");
    policy.shuffle = shuffle.empty() || shuffle == "true" || shuffle == "1";
    policy.label_column = DeclaredColumn(*split, "label_column");
    // A continuous loss stratifies by the target's quantile bins (the loss
    // types UsesContinuousTargetMetrics reads; a plugin loss's targets are
    // known only at compile); so does a time-to-event loss, by its time's
    // (UsesValueTargets).
    const auto downstream = CollectReachableNodeIds(split->id, links);
    for (const auto& node : nodes) {
        if (!downstream.count(node.id)) continue;
        if (node.type == gui::NodeType::MSELoss || node.type == gui::NodeType::L1Loss ||
            node.type == gui::NodeType::SmoothL1Loss || node.type == gui::NodeType::HuberLoss ||
            node.type == gui::NodeType::CoxLoss)
            policy.continuous_target = true;
    }

    const int feeder = TrainingInputFeeder(nodes, links);
    const auto ancestors = CollectAncestorNodeIds(feeder, links);
    const gui::MLNode* source_input = nullptr;
    size_t source_count = 0;
    std::string common_label;
    for (const auto& node : nodes) {
        if (!IsSource(node) || !ancestors.count(node.id)) continue;
        const auto label = DataInputLabelColumn(node);
        if (!source_count) common_label = label;
        else if (common_label != label) common_label.clear();
        ++source_count;
        source_input = &node;
    }
    if (source_count == 1) policy.training_input = source_input->id;
    if (policy.label_column.empty()) policy.label_column = common_label;
    else if (source_count == 1) policy.label_column = SourceColumn(policy.label_column, feeder, nodes, links);

    // Supplied Validation / Test inputs: a Data Input straight on pin 1 / 2
    // (the compiler refuses steps there).
    for (const auto& link : links) {
        if (link.to_node != split->id) continue;
        const int pin = PinIndex(split->inputs, link.to_pin);
        if (pin != 1 && pin != 2) continue;
        const gui::MLNode* source = FindNode(nodes, link.from_node);
        if (!source || !IsSource(*source)) return std::nullopt;
        (pin == 1 ? policy.validation_input : policy.test_input) = source->id;
        (pin == 1 ? policy.validation_label_column : policy.test_label_column) = DataInputLabelColumn(*source);
    }
    if (policy.Supplies()) {
        if (source_count != 1) return std::nullopt;
        // The compiler's shares: a supplied role takes no share of the training rows.
        if (policy.validation_input >= 0) policy.val = 0.0f;
        if (policy.test_input >= 0) policy.test = 0.0f;
        policy.train = std::max(0.0f, 1.0f - policy.val - policy.test);
        return policy;
    }
    if (!policy.stratified && !policy.shuffle) {
        // Ordered data can wait for the batcher to split it only if no
        // preceding step learns from the rows. Otherwise mark the very
        // same ordered shares before fitting and include them in the cache key.
        const bool learns = std::any_of(nodes.begin(), nodes.end(), [&](const auto& n) {
            return (n.id == feeder || ancestors.count(n.id)) && IsFitCapableNode(n.type) &&
                   !IsTransformOnly(n.parameters);
        });
        if (source_count != 1 || !learns) return std::nullopt;
    }
    return policy;
}

int TrainingInputFeeder(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    return FindTrainingFeeder(nodes, links);
}

namespace {
struct EstimatePublished {};
}  // namespace

StepMemoryEstimate EstimateFirstStepMemory(const std::vector<gui::MLNode>& nodes,
                                           const std::vector<gui::NodeLink>& links,
                                           int node,
                                           const std::shared_ptr<arrow::Table>& source_table,
                                           const MaterializationMemoryContext& memory_context) {
    StepMemoryEstimate out;
    if (!source_table) return out;
    const std::set<int> slice = Upstream(links, node);
    const gui::MLNode* first = nullptr;
    for (const auto& link : links) {
        const gui::MLNode* from = FindNode(nodes, link.from_node);
        if (!from || !IsSource(*from) || !slice.count(link.to_node)) continue;
        first = FindNode(nodes, link.to_node);
        break;
    }
    if (!first) return out;
    const auto support = ResolvePipelineRuntimeSupport(first->type);
    if (support.mode != PipelineRuntimeSupportMode::OperatorBacked) return out;
    auto op = PipelineOperatorFactory::Instance().Create(first->type);
    if (!op) return out;
    if (!op->Configure(first->parameters, out.error)) {
        out.error = "'" + first->name + "': " + out.error;
        return out;
    }
    PipelineOperatorExecutionContext context;
    context.memory = memory_context;
    op->SetExecutionContext(context);
    const auto snapshot = memory_context.snapshot_override.value_or(DetectMaterializationMemorySnapshot());
    op->SetProgressCallback([&out, first, snapshot, &memory_context](const PipelineOperatorProgress& event) {
        if (event.memory_risk_level.empty()) return;
        out.available = true;
        out.evidence = event;
        out.evidence.node_id = first->id;
        out.evidence.node_name = first->name;
        out.evidence.available_memory_bytes = snapshot.available_bytes;
        out.evidence.safe_memory_budget_bytes =
            SaturatingScaleBytes(snapshot.available_bytes, memory_context.policy.blocked_fraction);
        throw EstimatePublished{};
    });
    // A vectorizer set to Sparse publishes from its sparse path (Apply refuses
    // that setting). A step that fails before its estimate says why (a
    // missing fitted state, a bad column), instead of "no estimate".
    std::string format = first->parameters.count("output_format") ? first->parameters.at("output_format") : "";
    std::transform(format.begin(), format.end(), format.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    try {
        const arrow::Status status = format == "sparse" && op->SupportsSparseFeatureOutput()
                                         ? op->ApplySparse(source_table, "memory_estimate").status()
                                         : op->Apply(source_table).status();
        if (!status.ok() && !out.available) out.error = "'" + first->name + "': " + status.message();
    } catch (const EstimatePublished&) {
    } catch (const std::exception& error) {
        out.error = "'" + first->name + "': " + error.what();
    }
    return out;
}

}  // namespace cyxwiz
