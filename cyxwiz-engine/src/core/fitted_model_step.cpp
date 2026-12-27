#include "fitted_model_step.h"

#include "column_list.h"
#include "combine_predictions.h"
#include "graph_topology_utils.h"
#include "loss_node_types.h"
#include "node_executors/gradient_boosting_model.h"
#include "node_executors/tree_classification_utils.h"
#include "node_metadata_registry.h"
#include "parameter_visibility.h"
#include "pipeline_runtime_capabilities.h"
#include "training_input_graph.h"

#include <algorithm>
#include <map>
#include <unordered_set>
#include <utility>

namespace cyxwiz {

namespace {

// The model steps a cross-validation can score (kFittedModelNames).
bool IsFittedModel(gui::NodeType type) {
    return type == gui::NodeType::CoxModel || type == gui::NodeType::GradientBoostingClassifier ||
           type == gui::NodeType::RandomForestClassifier || type == gui::NodeType::DecisionTreeClassifier;
}

// The step's kind as the Nodes panel and Properties name it.
std::string KindName(gui::NodeType type) {
    auto& registry = NodeMetadataRegistry::Instance();
    registry.Initialize();
    const NodeMetadata* metadata = registry.GetMetadata(type);
    return metadata ? metadata->name : std::string("model step");
}

std::string Quoted(const std::string& name) { return "'" + name + "'"; }

// "'A'", "'A' and 'B'", "'A', 'B' and 'C'".
std::string Listed(const std::vector<std::string>& words) {
    std::string text;
    for (size_t i = 0; i < words.size(); ++i)
        text += (i == 0 ? "" : i + 1 == words.size() ? " and " : ", ") + words[i];
    return text;
}

// A step before the Data Split that gives an answer.
struct AnswerStep {
    enum class Gives { Fitted, Blend, SeenEveryRow };
    const gui::MLNode* node = nullptr;
    Gives gives = Gives::Fitted;
    std::vector<std::string> columns;  // the answer first (a regression step adds its residual)
    std::vector<std::string> reads;    // the columns it names: its features, or what it blends
    std::unordered_set<int> before;    // the steps before it, and itself
    // A step with no feature list reads its columns: they are not marked as
    // model output (a cluster id is a feature by intent).
    bool read_unnamed = false;
    FittedModelMember model;           // a model step
    CombinePredictionsChoices blend;   // a Combine Predictions
};

bool IsClustering(gui::NodeType type) {
    return type == gui::NodeType::KMeansCluster || type == gui::NodeType::DBSCANCluster ||
           type == gui::NodeType::HierarchicalCluster || type == gui::NodeType::GMMCluster;
}

std::vector<std::string> AnswerColumns(gui::NodeType type, const std::string& prediction_column) {
    if (IsClustering(type)) return {"cluster_id"};
    if (type == gui::NodeType::LinearRegressionNode || type == gui::NodeType::PolynomialRegressionNode)
        return {"prediction", "residual"};
    if (!prediction_column.empty()) return {prediction_column};
    return {type == gui::NodeType::CoxModel ? "risk" : "prediction"};
}

CrossValidationTarget KindOf(gui::NodeType type, const std::string& objective) {
    switch (type) {
        case gui::NodeType::CoxModel:
            return CrossValidationTarget::TimeToEvent;
        case gui::NodeType::GradientBoostingClassifier: {
            // As the step reads it: unset is classes, and a word it does not
            // know stops its run.
            GradientBoostingObjective parsed = GradientBoostingObjective::Classes;
            ParseGradientBoostingObjective(objective, parsed);
            return parsed == GradientBoostingObjective::TimeToEvent ? CrossValidationTarget::TimeToEvent
                   : parsed == GradientBoostingObjective::Numbers   ? CrossValidationTarget::Numbers
                                                                    : CrossValidationTarget::Classes;
        }
        case gui::NodeType::LinearRegressionNode:
        case gui::NodeType::PolynomialRegressionNode:
        case gui::NodeType::SVMRegressor:
            return CrossValidationTarget::Numbers;
        default:
            return CrossValidationTarget::Classes;
    }
}

AnswerStep AnswerStepOf(const gui::MLNode& node, const IncomingNodeMap& incoming) {
    AnswerStep step;
    step.node = &node;
    step.before = CollectAncestorNodeIds(node.id, incoming);
    // Only what the node shows: an event column left from another objective is
    // not read.
    const std::map<std::string, std::string> shown = ShownParameters(node.type, node.parameters);
    const auto param = [&shown](const char* key) {
        const auto it = shown.find(key);
        return it == shown.end() ? std::string() : TrimAscii(it->second);
    };
    if (node.type == gui::NodeType::CombinePredictions) {
        step.gives = AnswerStep::Gives::Blend;
        step.blend = ReadCombinePredictionsChoices(shown);
        step.columns = {step.blend.output_col};
        step.reads = step.blend.columns;
        return step;
    }
    step.gives = IsFittedModel(node.type) ? AnswerStep::Gives::Fitted : AnswerStep::Gives::SeenEveryRow;
    step.columns = AnswerColumns(node.type, param("prediction_col"));
    step.read_unnamed = IsClustering(node.type);
    step.reads = ParseColumnList(param("feature_cols"));
    if (std::string one = param("feature_col"); !one.empty()) step.reads.push_back(std::move(one));
    step.model.node = node.id;
    step.model.name = node.name;
    step.model.model = KindName(node.type);
    step.model.kind = KindOf(node.type, param("objective"));
    step.model.target_column = param("target_col");
    if (step.model.kind == CrossValidationTarget::TimeToEvent) step.model.event_column = param("event_column");
    return step;
}

// `name` is a column of this step's answer. A classifier that learns from
// every row can add one probability column per class, "<answer>_p_<class>",
// and a Gaussian Mixture one per cluster, "probability_<k>".
bool HoldsColumn(const AnswerStep& step, const std::string& name) {
    if (std::find(step.columns.begin(), step.columns.end(), name) != step.columns.end()) return true;
    if (step.gives != AnswerStep::Gives::SeenEveryRow) return false;
    if (step.node->type == gui::NodeType::GMMCluster) return name.rfind("probability_", 0) == 0;
    return name.rfind(step.columns.front() + "_p_", 0) == 0;
}

// `later` reads a column of `answer`, a step before it: it names one, or it
// has no feature list and the column is one it then takes (never its target).
bool Uses(const AnswerStep& later, const AnswerStep& answer) {
    if (later.node == answer.node || later.before.count(answer.node->id) == 0) return false;
    if (later.reads.empty() && later.gives != AnswerStep::Gives::Blend)
        return answer.read_unnamed && !HoldsColumn(answer, later.model.target_column);
    return std::any_of(later.reads.begin(), later.reads.end(),
                       [&answer](const std::string& name) { return HoldsColumn(answer, name); });
}

// What a blend is made from, through the blends it names too: each step once,
// in the order the blends name them.
struct BlendSources {
    std::vector<const AnswerStep*> fitted;
    std::vector<const AnswerStep*> seen_every_row;
    std::vector<const AnswerStep*> blends;  // the blend itself first
};

void AddBlendSources(const AnswerStep& blend, const std::vector<AnswerStep>& steps, BlendSources& sources) {
    const auto add = [](std::vector<const AnswerStep*>& list, const AnswerStep& step) {
        if (std::find(list.begin(), list.end(), &step) != list.end()) return false;
        list.push_back(&step);
        return true;
    };
    if (!add(sources.blends, blend)) return;
    for (const std::string& name : blend.reads) {
        for (const AnswerStep& step : steps) {
            if (step.node == blend.node || blend.before.count(step.node->id) == 0 || !HoldsColumn(step, name)) continue;
            switch (step.gives) {
                case AnswerStep::Gives::Fitted:
                    add(sources.fitted, step);
                    break;
                case AnswerStep::Gives::SeenEveryRow:
                    add(sources.seen_every_row, step);
                    break;
                case AnswerStep::Gives::Blend:
                    AddBlendSources(step, steps, sources);
                    break;
            }
        }
    }
}

// "'Neighbours' (KNN Classifier)".
std::string NameAndKind(const AnswerStep& step) { return Quoted(step.node->name) + " (" + step.model.model + ")"; }

// Why the folds of `reader`'s answer would score rows it has seen, "" when
// they would not: it, or a step whose answer it reads (`walked`: each once),
// reads the answer of a step that learns from every row, or may read it under
// a name a data step between the two gave it.
std::string SeenRowsRefusal(const AnswerStep& reader, const std::vector<AnswerStep>& steps, const std::vector<gui::MLNode>& nodes,
                            const IncomingNodeMap& incoming, std::unordered_set<int>& walked) {
    if (!walked.insert(reader.node->id).second) return "";
    const std::string whose = Quoted(reader.node->name);
    for (const AnswerStep& step : steps) {
        if (step.gives != AnswerStep::Gives::SeenEveryRow || reader.before.count(step.node->id) == 0) continue;
        if (Uses(reader, step))
            return whose + " reads the answer of " + NameAndKind(step) +
                   ", a step that learns from every row, so it has seen the rows a fold holds out: take that column out of " +
                   whose + ", or use a model step that learns from the Train rows (" + kFittedModelNames + ")";
        for (const gui::MLNode& node : nodes) {
            const bool data_step = std::none_of(steps.begin(), steps.end(),
                                                [&node](const AnswerStep& other) { return other.node->id == node.id; });
            if (data_step && reader.before.count(node.id) > 0 && CollectAncestorNodeIds(node.id, incoming).count(step.node->id) > 0)
                return NameAndKind(step) + " learns from every row, the rows a fold holds out too, and " + Quoted(node.name) +
                       ", between it and " + whose + ", can pass its answer on under another name: move " +
                       Quoted(step.node->name) + " after " + whose + ", or take it out";
        }
    }
    for (const AnswerStep& step : steps)
        if (Uses(reader, step))
            if (std::string refusal = SeenRowsRefusal(step, steps, nodes, incoming, walked); !refusal.empty()) return refusal;
    return "";
}

const char* AnswerWords(CrossValidationTarget kind) {
    return kind == CrossValidationTarget::TimeToEvent ? "a risk"
           : kind == CrossValidationTarget::Numbers   ? "a number"
                                                      : "a class label";
}

// Why the blend's answer has no score, "" when it has one: its model steps
// must predict the same thing on one scale.
std::string BlendRefusal(const AnswerStep& blend, const BlendSources& sources) {
    const std::string whose = Quoted(blend.node->name);
    if (!sources.seen_every_row.empty()) {
        const FittedModelMember& seen = sources.seen_every_row.front()->model;
        return whose + " blends the answer of " + Quoted(seen.name) + " (" + seen.model +
               "), a step that learns from every row, so it has seen the rows a fold holds out: blend only model steps "
               "that learn from the Train rows (" + kFittedModelNames + ")";
    }
    for (const AnswerStep* step : sources.fitted)
        if (step->model.kind == CrossValidationTarget::Classes)
            return whose + " blends the answer of " + Quoted(step->model.name) + " (" + step->model.model +
                   "), a class label, and class labels cannot be combined: blend model steps that give a risk or a "
                   "number, or keep one model step before the Data Split";
    const FittedModelMember& first = sources.fitted.front()->model;
    for (const AnswerStep* step : sources.fitted) {
        const FittedModelMember& other = step->model;
        const std::string both = whose + " blends " + Quoted(first.name) + " and " + Quoted(other.name) + ", and ";
        if (other.kind != first.kind)
            return both + "the first gives " + AnswerWords(first.kind) + ", the other " + AnswerWords(other.kind) +
                   ": blend model steps of one objective";
        // A column one of them does not name is said as such (it is unset).
        const auto differ = [](const std::string& a, const std::string& b) { return !a.empty() && !b.empty() && a != b; };
        const char* target = first.kind == CrossValidationTarget::TimeToEvent ? "time" : "target";
        if (differ(first.target_column, other.target_column))
            return both + "they learn different " + target + " columns (" + Quoted(first.target_column) + " and " +
                   Quoted(other.target_column) + "): give them the same " + target + " column";
        if (differ(first.event_column, other.event_column))
            return both + "they learn different event columns (" + Quoted(first.event_column) + " and " +
                   Quoted(other.event_column) + "): give them the same event column";
    }
    // A model step's risk and a blend of risks are higher for a sooner event
    // already, and a number turned round is off its target's scale.
    const bool numbers = first.kind == CrossValidationTarget::Numbers;
    for (const AnswerStep* step : sources.blends) {
        const std::string named = Quoted(step->node->name);
        if (numbers && step->blend.method == "rank_average")
            return named + " gives the rank average of predicted numbers, and a rank has no scale to compare with the "
                           "target " + Quoted(first.target_column) + ": set its Combine by to mean";
        for (const std::string& turned : step->blend.lower_is_sooner)
            for (const std::vector<const AnswerStep*>* list : {&sources.fitted, &sources.blends})
                for (const AnswerStep* source : *list)
                    if (source != step && HoldsColumn(*source, turned))
                        return named + " turns the " + (numbers ? "predicted number " : "risk ") + Quoted(turned) + " round, " +
                               (numbers ? "so the blend is not on the scale of the target " + Quoted(first.target_column)
                                        : std::string("and a higher risk means the event sooner already")) +
                               ": take it out of Lower means sooner";
    }
    return "";
}

// The target of `model`, as the step's readers take it.
void DescribeTarget(const FittedModelMember& model, FittedModelStep& step) {
    step.kind = model.kind;
    if (model.kind == CrossValidationTarget::TimeToEvent) {
        step.time_column = model.target_column;
        step.event_column = model.event_column;
    } else {
        step.target_column = model.target_column;
    }
}

FittedModelStep DescribeModel(const AnswerStep& answer) {
    FittedModelStep step;
    step.node = answer.model.node;
    step.name = answer.model.name;
    step.model = answer.model.model;
    DescribeTarget(answer.model, step);
    step.risk_column = answer.columns.front();
    step.members.push_back(answer.model);
    return step;
}

FittedModelStep DescribeBlend(const AnswerStep& blend, const BlendSources& sources) {
    FittedModelStep step;
    step.node = blend.node->id;
    step.name = blend.node->name;
    step.model = KindName(blend.node->type);
    DescribeTarget(sources.fitted.front()->model, step);
    step.risk_column = blend.columns.front();
    for (const AnswerStep* source : sources.fitted) step.members.push_back(source->model);
    return step;
}

// The step a refusal describes: the first model step whose event shares the
// Data Split keeps, else the first model step, else the first step that learns
// from every row.
FittedModelStep Refused(const std::vector<AnswerStep>& steps, std::string refusal) {
    const AnswerStep* described = nullptr;
    const auto rank = [](const AnswerStep& step) {
        if (step.gives == AnswerStep::Gives::SeenEveryRow) return 1;
        return step.model.kind == CrossValidationTarget::TimeToEvent ? 3 : 2;
    };
    for (const AnswerStep& step : steps)
        if (step.gives != AnswerStep::Gives::Blend && (!described || rank(step) > rank(*described))) described = &step;
    FittedModelStep out = described ? DescribeModel(*described) : FittedModelStep{};
    out.refusal = std::move(refusal);
    return out;
}

}  // namespace

FittedModelWords FittedModelStep::Words() const {
    FittedModelWords words;
    if (IsBlend()) {
        words.fitted = "model steps";
        words.several = true;
        words.blend = name;
    } else if (!model.empty()) {
        words.fitted = model;
    }
    return words;
}

std::optional<FittedModelStep> FittedModelStepOf(const std::vector<gui::MLNode>& nodes,
                                                 const std::vector<gui::NodeLink>& links) {
    if (!training_input::FindTrainingSplit(nodes)) return std::nullopt;
    for (const auto& node : nodes) {
        if (IsBuiltInLossNodeType(node.type)) return std::nullopt;
        for (const auto& pin : node.outputs)
            if (pin.type == gui::PinType::Loss) return std::nullopt;
    }
    const int feeder = TrainingInputFeeder(nodes, links);
    if (feeder < 0) return std::nullopt;

    // The steps before the Data Split (the one that feeds it too) that give
    // an answer, in graph order.
    const IncomingNodeMap incoming = BuildIncomingNodeMap(links);
    const std::unordered_set<int> before_split = CollectAncestorNodeIds(feeder, incoming);
    std::vector<AnswerStep> steps;
    for (const auto& node : nodes)
        if (before_split.count(node.id) > 0 &&
            (IsFittedModel(node.type) || node.type == gui::NodeType::CombinePredictions ||
             PipelineStepLearnsFromEveryRow(node.type)))
            steps.push_back(AnswerStepOf(node, incoming));

    // Those no later step uses. A blend of the data's own columns gives no
    // model's answer: it is a data step.
    std::vector<const AnswerStep*> answers, seen_every_row;
    for (const AnswerStep& step : steps) {
        if (std::any_of(steps.begin(), steps.end(), [&step](const AnswerStep& later) { return Uses(later, step); }))
            continue;
        if (step.gives == AnswerStep::Gives::Fitted) {
            answers.push_back(&step);
        } else if (step.gives == AnswerStep::Gives::SeenEveryRow) {
            seen_every_row.push_back(&step);
        } else {
            BlendSources sources;
            AddBlendSources(step, steps, sources);
            if (!sources.fitted.empty()) answers.push_back(&step);
            else if (!sources.seen_every_row.empty()) seen_every_row.push_back(&step);
        }
    }

    if (answers.size() > 1) {
        std::vector<std::string> words;
        for (const AnswerStep* answer : answers)
            words.push_back(Quoted(answer->node->name) + " (column " + Quoted(answer->columns.front()) + ")");
        return Refused(steps, "the Data Split's training rows hold " + std::to_string(answers.size()) + " answers, those of " +
                                  Listed(words) +
                                  ", and cross-validation scores one: keep one model step before the Data Split, or "
                                  "combine them with a Combine Predictions node");
    }
    if (answers.size() == 1) {
        const AnswerStep& answer = *answers.front();
        const bool blend = answer.gives == AnswerStep::Gives::Blend;
        BlendSources sources;
        if (blend) AddBlendSources(answer, steps, sources);
        std::string refusal = blend ? BlendRefusal(answer, sources) : std::string();
        std::unordered_set<int> walked;
        if (refusal.empty()) refusal = SeenRowsRefusal(answer, steps, nodes, incoming, walked);
        if (!refusal.empty()) return Refused(steps, std::move(refusal));
        return blend ? DescribeBlend(answer, sources) : DescribeModel(answer);
    }
    if (seen_every_row.empty()) return std::nullopt;
    std::vector<std::string> words;
    for (const AnswerStep* step : seen_every_row) words.push_back(Quoted(step->node->name));
    const bool one = words.size() == 1;
    return Refused(steps, "the answer of " + Listed(words) + (one ? " comes from a step" : " comes from steps") +
                              " that learn" + (one ? "s" : "") +
                              " from every row, the rows a fold holds out too, so cross-validation cannot score it: use a "
                              "model step that learns from the Train rows (" + kFittedModelNames + ")");
}

}  // namespace cyxwiz
