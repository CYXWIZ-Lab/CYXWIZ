#include "training_input_preparation.h"
#include "training_input_graph.h"

#include "fitted_model_step.h"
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

std::optional<TrainingSplitPolicy> TrainingSplitPolicyOf(const std::vector<gui::MLNode>& nodes,
                                                         const std::vector<gui::NodeLink>& links, bool in_order_too) {
    const auto* split = FindTrainingSplit(nodes);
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
    policy.label_column = param(*split, "label_column");
    policy.whole_classes = SplitsWholeClasses(split->parameters);
    // A continuous loss stratifies by the target's quantile bins (the loss
    // types UsesContinuousTargetMetrics reads; a plugin loss's targets are
    // known only at compile). A time-to-event loss stratifies by its event
    // column (owner D7, TOFIX272; the Data Split's wins, as at compile), so
    // each part keeps its share of events.
    bool time_to_event = false;
    for (const auto& node : nodes) {
        if (node.type == gui::NodeType::MSELoss || node.type == gui::NodeType::L1Loss ||
            node.type == gui::NodeType::SmoothL1Loss || node.type == gui::NodeType::HuberLoss)
            policy.continuous_target = true;
        if (node.type == gui::NodeType::CoxLoss) time_to_event = true;
    }
    const auto ancestors = CollectAncestorNodeIds(TrainingInputFeeder(nodes, links), links);
    const gui::MLNode* last_source = nullptr;
    size_t source_count = 0;
    for (const auto& node : nodes) {
        if (!IsSource(node) || !ancestors.count(node.id)) continue;
        ++source_count;
        // Preserve the old sorted walk's choice when several sources feed the split.
        if (!last_source || node.id > last_source->id) last_source = &node;
    }
    if (policy.label_column.empty() && last_source) policy.label_column = param(*last_source, "label_column");
    if (time_to_event) {
        policy.continuous_target = false;
        policy.stratify_column = last_source ? EventColumnOf(*last_source, split) : EventColumnOf(*split, nullptr);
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
        if (const std::string split_event = EventColumnOf(*split, nullptr); !split_event.empty())
            policy.stratify_column = split_event;
        else if (!own_label) {
            policy.stratify_column = model->event_column;
            // A model's event the steps make (a Rename Columns before it):
            // the Data Input's own event column, when the source has it.
            if (last_source) policy.stratify_fallback_column = EventColumnOf(*last_source, nullptr);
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

    // Supplied Validation / Test inputs: a Data Input straight on pin 1 / 2
    // (the compiler refuses steps there).
    for (const auto& link : links) {
        if (link.to_node != split->id) continue;
        const int pin = PinIndex(split->inputs, link.to_pin);
        if (pin != 1 && pin != 2) continue;
        const gui::MLNode* source = FindNode(nodes, link.from_node);
        if (!source || !IsSource(*source)) return std::nullopt;
        (pin == 1 ? policy.validation_input : policy.test_input) = source->id;
        (pin == 1 ? policy.validation_label_column : policy.test_label_column) = param(*source, "label_column");
    }
    if (policy.Supplies()) {
        if (source_count != 1) return std::nullopt;
        policy.training_input = last_source->id;
        // The compiler's shares: a supplied role takes no share of the training rows.
        if (policy.validation_input >= 0) policy.val = 0.0f;
        if (policy.test_input >= 0) policy.test = 0.0f;
        policy.train = std::max(0.0f, 1.0f - policy.val - policy.test);
        return policy;
    }
    if (!policy.stratified && !policy.shuffle && !policy.whole_classes && !in_order_too) return std::nullopt;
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
