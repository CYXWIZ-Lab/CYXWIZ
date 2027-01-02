#include "training_input_preparation.h"
#include "training_input_graph.h"
#include "graph_label_column.h"
#include "graph_node_factory.h"
#include "fitted_state_link.h"

#include "fitted_model_step.h"
#include "loss_node_types.h"
#include "materialization_memory_guard.h"
#include "node_executors/pipeline_operator_factory.h"
#include "pipeline_runtime_capabilities.h"
#include "sparse_feature_dataset.h"
#include "speaker_layers.h"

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
                                                         const std::vector<gui::NodeLink>& links, bool in_order_too) {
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
    policy.whole_classes = SplitsWholeClasses(split->parameters);
    // A continuous loss stratifies by the target's quantile bins (the loss
    // types UsesContinuousTargetMetrics reads; a plugin loss's targets are
    // known only at compile). A time-to-event loss stratifies by its event
    // column (owner D7, TOFIX272; the Data Split's wins, as at compile), so
    // each part keeps its share of events.
    bool time_to_event = false;
    // A loss whose targets are a pin of their own says nothing of the label; nor
    // does one whose targets come from such a pin through steps on it.
    const auto learns_the_label = [&](const gui::MLNode& loss) {
        int pin = loss.inputs.size() < 2 ? -1 : loss.inputs[1].id;
        for (size_t guard = 0; pin >= 0 && guard <= nodes.size(); ++guard) {
            const auto link = std::find_if(links.begin(), links.end(), [pin](const auto& l) { return l.to_pin == pin; });
            const gui::MLNode* from = link == links.end() ? nullptr : FindNode(nodes, link->from_node);
            if (!from) return true;
            if (from->type == gui::NodeType::DataLoader)
                return std::none_of(from->outputs.begin(), from->outputs.end(),
                                    [&](const auto& out) { return out.id == link->from_pin && out.type != gui::PinType::Labels; });
            pin = from->inputs.size() == 1 ? from->inputs.front().id : -1;
        }
        return true;
    };
    bool losses = false, labels_read = false;
    const auto downstream = CollectReachableNodeIds(split->id, links);
    for (const auto& node : nodes) {
        if (!downstream.count(node.id)) continue;
        if (IsBuiltInLossNodeType(node.type) ||
            std::any_of(node.outputs.begin(), node.outputs.end(), [](const auto& pin) { return pin.type == gui::PinType::Loss; })) {
            losses = true;
            labels_read = labels_read || learns_the_label(node);
        }
        if ((node.type == gui::NodeType::MSELoss || node.type == gui::NodeType::L1Loss ||
             node.type == gui::NodeType::SmoothL1Loss || node.type == gui::NodeType::HuberLoss) &&
            learns_the_label(node))
            policy.continuous_target = true;
        if (node.type == gui::NodeType::CoxLoss) time_to_event = true;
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
    // Keep together as the source names it; a name the steps make stays, so that
    // the marking says that the source has no such column.
    if (const std::string group = DeclaredColumn(*split, kSplitGroupColumnParameter); !group.empty()) {
        policy.group_column = source_count == 1 ? SourceColumn(group, feeder, nodes, links) : group;
        if (policy.group_column.empty()) policy.group_column = group;
    } else if (source_count == 1) {
        policy.group_column = GroupColumnOf(*source_input, nullptr);
    }
    if (time_to_event) {
        policy.continuous_target = false;
        policy.stratify_column = source_input ? EventColumnOf(*source_input, split) : DeclaredColumn(*split, "event_column");
    } else if (const auto model = FittedModelStepOf(nodes, links);
               model && model->kind == CrossValidationTarget::TimeToEvent) {
        // A graph that trains nothing, its time-to-event model fitted by the
        // steps (a Cox Model, Gradient Boosting, a blend of them): by the
        // Data Split's own Event column when it names one; else by its own
        // Label Column when it names one other than the model's time and
        // event (a classifier after the Split reads that label; by the time
        // it would be one group per distinct time); else by the model's event
        // column, as a Cox Loss graph is by its event column (owner D7;
        // TOFIX272 272.3).
        const std::string split_label = param(*split, "label_column");
        const bool own_label =
            !split_label.empty() && split_label != model->time_column && split_label != model->event_column;
        if (const std::string split_event = DeclaredColumn(*split, "event_column"); !split_event.empty())
            policy.stratify_column = split_event;
        else if (!own_label) {
            policy.stratify_column = model->event_column;
            // A model's event the steps make (a Rename Columns before it):
            // the Data Input's own event column, when the source has it.
            if (source_input) policy.stratify_fallback_column = EventColumnOf(*source_input, nullptr);
            policy.shares_by_model = policy.stratify_fallback_column.empty();
            if (policy.stratify_fallback_column == policy.stratify_column) policy.stratify_fallback_column.clear();
        }
    } else if (model && model->refusal.empty() && policy.label_column.empty() && !policy.whole_classes) {
        // The step fits classes or numbers, and neither the Data Split nor
        // the Data Input names a label (one they name wins): by the model's
        // target, numbers by their quantile bins (TOFIX274 274.2c). Parts of
        // whole classes still ask for a label of their own.
        policy.label_column = model->target_column;
        policy.shares_by_model = !policy.label_column.empty();
        policy.continuous_target = model->kind == CrossValidationTarget::Numbers;
    }

    // No loss reads a label and none is named: the parts have no shares to
    // keep, as at compile.
    if (losses && !labels_read && policy.label_column.empty() && policy.stratify_column.empty() && !policy.whole_classes)
        policy.stratified = false;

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
        if (policy.validation_input >= 0 && policy.test_input >= 0) policy.group_column.clear();  // no row is divided
        return policy;
    }
    if (!policy.stratified && !policy.shuffle && !policy.whole_classes && policy.group_column.empty() && !in_order_too) {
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
