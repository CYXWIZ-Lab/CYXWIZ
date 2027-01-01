#include "input_as_answer.h"

#include "arrow_dataset.h"
#include "arrow_number.h"
#include "column_role_exclusions.h"
#include "data_types.h"
#include "dataset_batcher.h"
#include "error_codes.h"
#include "graph_compiler_dataset_hooks.h"
#include "graph_topology_utils.h"
#include "label_column_resolver.h"
#include "loss_node_types.h"
#include "loss_prediction_form.h"
#include "model_cut_contract.h"
#include "noise_removal.h"
#include "normalize_from_training.h"
#include "run_pins.h"
#include "sequence_fusion_presentation.h"
#include "sequence_paths.h"
#include "spatial_sequential_head.h"
#include "weight_match.h"

#include <arrayfire.h>
#include <arrow/api.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

namespace cyxwiz {

namespace {

std::string Quoted(const std::string& name) { return "'" + name + "'"; }

void Report(TrainingConfiguration& config, IssueLevel level, int node, const std::string& name, std::string words,
            const char* code) {
    config.issues.push_back({level, node, name, std::move(words), code});
}

size_t Values(const std::vector<size_t>& shape) {
    size_t count = 1;
    for (const size_t size : shape) count *= size;
    return count;
}

bool ComparesProbabilities(gui::NodeType loss) {
    return loss == gui::NodeType::BCELoss || loss == gui::NodeType::BCEWithLogits;
}

// Whether the run's Normalize scales what the loss learns.
bool NormalizeScales(const TrainingConfiguration& config, const CompiledLoss& loss) {
    return config.preprocessing.has_normalization && (!config.HasFields() || config.preprocessing.norm_part == loss.target_part);
}

// Whether loss `loss` compares a row of numbers as shares.
bool ReadsShares(const TrainingConfiguration& config, const CompiledLoss& loss) {
    return ComparesProbabilities(loss.type) && !loss.target_part.empty() && loss.continuous && !NormalizeScales(config, loss);
}

// What is wrong with a column that goes from `low` to `high` under such a loss:
// compared as the model reads them, so the last bit of a scaled double is no fault.
std::string OutsideShares(const CompiledLoss& loss, const std::string& column, double low, double high) {
    if (static_cast<float>(low) >= 0.0f && static_cast<float>(high) <= 1.0f) return {};
    char range[64];
    std::snprintf(range, sizeof(range), "%g to %g", low, high);
    return Quoted(loss.label) + " compares values between 0 and 1, and the column " + Quoted(column) + " goes from " + range +
           ": choose an MSE Loss, or bring the column between 0 and 1 before the Data Split.";
}

// The run's columns that the pin `part` reads as numbers; none for pictures.
std::vector<std::string> ColumnsOfField(const TrainingConfiguration& config, const std::string& part) {
    std::vector<std::string> names;
    const auto dataset = GraphArrowDataset(config.dataset_name);
    const auto schema = dataset ? dataset->GetSchema() : nullptr;
    if (!schema) return names;
    const auto& pins = config.loader_pins.pins;
    const SetColumns set = RunSetColumns(config, *schema, config.dataset_roles.train.label_column);
    for (size_t i = 0; i < pins.size(); ++i)
        if (pins[i].name == part && pins[i].type == kNumbersType)
            for (const int at : ColumnsOfPin(pins, i, set)) names.push_back(schema->field(at)->name());
    return names;
}

// The edge that brings loss `loss` its prediction.
const CompiledGraphEdge* PredictionEdgeOf(const TrainingConfiguration& config, size_t loss) {
    const CompiledGraphPlan& plan = config.graph_plan;
    if (loss >= plan.heads.size()) return nullptr;
    for (const CompiledGraphEdge& edge : plan.edges)
        if (edge.to_node_id == plan.heads[loss].loss_node_id && edge.to_pin_id == plan.heads[loss].prediction_pin_id) return &edge;
    return nullptr;
}

// One row of what the model gives loss `loss`; null: not known.
const std::vector<size_t>* PredictedRow(const TrainingConfiguration& config, size_t loss) {
    const auto& edges = config.graph_plan.edges;
    const CompiledGraphEdge* edge = PredictionEdgeOf(config, loss);
    for (size_t guard = 0; edge && guard < edges.size(); ++guard) {
        if (const std::vector<size_t>* shape = CompiledEdgeShape(config, *edge)) return shape->empty() ? nullptr : shape;
        // An Output gives what it reads.
        const auto before = std::find_if(edges.begin(), edges.end(), [edge](const CompiledGraphEdge& e) { return e.to_node_id == edge->from_node_id; });
        edge = before == edges.end() ? nullptr : &*before;
    }
    return nullptr;
}

// One row of what loss `loss` learns; null: not known, or rows of their own length.
const std::vector<size_t>* AnswerRow(const TrainingConfiguration& config, const CompiledLoss& loss) {
    if (loss.target_padded || loss.target_made_by || loss.target_part.empty()) return nullptr;
    if (!config.HasFields()) return loss.target_part == kDataPart && !config.input_shape.empty() ? &config.input_shape : nullptr;
    const CompiledFieldPin* field = config.FieldNamed(loss.target_part);
    return field && !field->sample_shape.empty() ? &field->sample_shape : nullptr;
}

// The last layer with a size of its own on the way to loss `loss`: a Dense's
// units, a convolution's filters.
const CompiledLayer* LastSizedLayer(const TrainingConfiguration& config, size_t loss) {
    const CompiledGraphEdge* edge = PredictionEdgeOf(config, loss);
    int node = edge ? edge->from_node_id : config.layers.empty() ? -1 : config.layers.back().node_id;
    for (size_t guard = 0; node >= 0 && guard <= config.graph_plan.nodes.size(); ++guard) {
        const auto layer = std::find_if(config.layers.begin(), config.layers.end(), [node](const CompiledLayer& l) { return l.node_id == node; });
        const auto type = layer == config.layers.end() ? gui::NodeType::Output : layer->type;
        if (type == gui::NodeType::Dense || type == gui::NodeType::TimeDistributed || type == gui::NodeType::Conv2D || type == gui::NodeType::ConvTranspose2D)
            return &*layer;
        const auto before = std::find_if(config.graph_plan.edges.begin(), config.graph_plan.edges.end(),
                                         [node](const CompiledGraphEdge& e) { return e.to_node_id == node; });
        if (before == config.graph_plan.edges.end()) return nullptr;
        node = before->from_node_id;
    }
    return nullptr;
}

// What a data step's wires lead to: a layer of the model, the targets of one of `losses`.
struct StepLeads {
    bool to_model = false, to_loss = false;
};
StepLeads LeadsOf(const gui::MLNode& step, const DataAsAnswer& data, const std::vector<gui::MLNode>& nodes,
                  const std::vector<gui::NodeLink>& links) {
    StepLeads leads;
    const auto after = CollectReachableNodeIds(step.id, links);
    for (const gui::MLNode* reader : data.reach.readers) leads.to_model = leads.to_model || after.count(reader->id) > 0;
    for (const int id : data.losses) {
        const gui::MLNode* loss = NodeById(nodes, id);
        const gui::NodePin* targets = loss ? LossTargetsPin(*loss) : nullptr;
        for (const gui::NodeLink& link : links)
            if (targets && link.to_pin == targets->id && after.count(link.from_node) > 0 &&
                std::any_of(data.reach.steps.begin(), data.reach.steps.end(), [&](const gui::MLNode* s) { return s->id == link.from_node; }))
                leads.to_loss = true;
    }
    return leads;
}

}  // namespace

bool LearnsItsInput(const TrainingConfiguration& config, const CompiledLoss& loss) {
    if (loss.target_padded || loss.target_made_by || loss.target_part.empty() || LossComparesPairs(loss.type)) return false;
    if (!config.HasFields()) return loss.target_part == kDataPart;
    const CompiledFieldPin* field = config.FieldNamed(loss.target_part);
    return field && field->role == FieldRole::Input;
}

bool LearnsItsInput(const TrainingConfiguration& config) {
    return config.losses.empty() ? false : LearnsItsInput(config, config.losses.front());
}

bool MayAnswerItself(const TrainingConfiguration& config, const std::string& part) {
    const std::vector<DataPin>& pins = config.loader_pins.pins;
    const CompiledFieldPin* field = config.FieldNamed(part);
    const bool numbers = field && (field->type == kNumbersType || field->type == kNumberListType || field->type == kPictureType);
    return numbers && config.loader_pins.OfTable() &&
           std::none_of(pins.begin(), pins.end(), [&part](const DataPin& pin) { return pin.name == part && pin.from == DataPin::From::Label; });
}

bool AnswersWithRows(const TrainingConfiguration& config, const CompiledLoss& loss) {
    if (!loss.continuous || loss.target_padded || loss.target_made_by || loss.target_part.empty()) return false;
    if (!config.HasFields()) return loss.target_part == kDataPart;
    const CompiledFieldPin* field = config.FieldNamed(loss.target_part);
    return field && field->dtype == DataType::Float32 && !field->sample_shape.empty();
}

AnswerShape AnswerShapeOf(const TrainingConfiguration& config, size_t loss) {
    if (loss >= config.losses.size()) return AnswerShape::None;
    const CompiledLoss& compiled = config.losses[loss];
    if (!config.HasFields() && compiled.target_part != kDataPart) return AnswerShape::None;
    const std::vector<size_t>* predicted = PredictedRow(config, loss);
    if (config.HasFields()) {
        // A part's pictures as the batch holds them; one row of them where the
        // model ends on a Dense.
        const std::vector<size_t>* answer = AnswerRow(config, compiled);
        return answer && answer->size() == 3 && predicted && predicted->size() == 1 ? AnswerShape::Flat : AnswerShape::None;
    }
    if (!predicted || predicted->size() == 1) return AnswerShape::Flat;
    return predicted->size() == 3 && UsesSpatialSequentialInput(config) ? AnswerShape::Pictures : AnswerShape::AsTheyAre;
}

const Tensor& InTargetUnits(gui::NodeType loss, const Tensor& predictions, Tensor& storage) {
    if (loss != gui::NodeType::BCEWithLogits) return predictions;
    storage = Tensor::FromSemanticArray(af::sigmoid(predictions.GetSemanticArray()), predictions.Shape());
    return storage;
}

bool DataAsAnswer::Has(int loss) const { return std::find(losses.begin(), losses.end(), loss) != losses.end(); }

DataAsAnswer FindDataAsAnswer(const gui::MLNode& loader, const SavedPins& saved, const std::vector<gui::MLNode>& nodes,
                              const std::vector<gui::NodeLink>& links, const GraphKinds& kinds) {
    for (size_t i = 0; i < loader.outputs.size(); ++i) {
        const gui::NodePin& pin = loader.outputs[i];
        const bool label = i < saved.loader.pins.size() ? saved.loader.pins[i].from == DataPin::From::Label
                                                        : pin.type == gui::PinType::Labels;
        if (label) continue;
        DataAsAnswer found{pin.id, ReachOfPin(pin.id, nodes, links, kinds), {}};
        for (const int id : found.reach.target_losses) {
            const gui::MLNode* loss = NodeById(nodes, id);
            // Clean clips are a part of their own (CompileSoundParts), and a
            // Matching Pairs Loss compares its part with itself.
            if (!loss || IsSoundLossType(loss->type) || LossComparesPairs(loss->type) || found.Has(id) ||
                (LossReadsTargetLengths(loss->type) && ClipsWireInto(*loss, LossTargetsPin(*loss), nodes, links)))
                continue;
            found.losses.push_back(id);
        }
        if (found) return found;
    }
    return {};
}

void NeedNoLabel(const gui::MLNode& loader, const std::string& label, TrainingConfiguration& config) {
    // Windows cut from a series have their own target columns: no inputs either.
    if (config.target.IsGeneratedByGraph())
        for (const std::string& column : TrainingTargetColumns(config, TrainingLabelColumn(config, "")))
            KeepOutColumn(column, config.excluded_feature_columns);
    if (!label.empty()) KeepOutColumn(label, config.excluded_feature_columns);
    TargetContract target;
    target.required_by_objective = true;
    target.origin = TargetOrigin::Input;
    target.value_kind = TargetValueKind::Continuous;
    target.producer_node_id = loader.id;
    target.producer_node_name = loader.name;
    config.target = std::move(target);
}

void BindDataAsAnswer(const DataAsAnswer& data, const gui::MLNode& loader, const gui::MLNode& data_input,
                      const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                      TrainingConfiguration& config) {
    if (!data) return;
    const auto category = data_input.parameters.find("file_category");
    const std::string kind = category == data_input.parameters.end() ? std::string() : category->second;
    const auto on_path = [&](gui::NodeType type) {
        return std::any_of(config.graph_plan.nodes.begin(), config.graph_plan.nodes.end(), [type](const CompiledGraphNode& n) { return n.type == type; });
    };
    const bool texts = kind == "text" || IsSequenceTaggingCategory(kind) || config.sequence_batch.enabled ||
                       config.target.value_kind == TargetValueKind::TokenIds || on_path(gui::NodeType::TextTokenizer);
    const std::string rows = kind == "audio" ? "sounds" : texts ? "texts" : std::string();
    for (CompiledLoss& compiled : config.losses) {
        if (!data.Has(compiled.node_id)) continue;
        compiled.target_part = kDataPart;
        const gui::MLNode& loss = *NodeById(nodes, compiled.node_id);
        if (!rows.empty())
            Report(config, IssueLevel::Error, loss.id, loss.name,
                   Quoted(loss.name) + " learns the rows the model reads, and " + Quoted(data_input.name) + " gives " + rows +
                       ", each with a length of its own. A model gives back rows of one size: numbers and pictures. Wire " +
                       Quoted(loader.name) + "'s Labels to its Targets.",
                   errors::Compiler::InvalidConnectivity);
        else if (std::string refusal = ValuesLossRefusal(loss, compiled); !refusal.empty())
            Report(config, IssueLevel::Error, loss.id, loss.name, std::move(refusal), errors::Compiler::LabelOutputShapeMismatch);
    }
    if (!rows.empty()) return;
    if (GraphSparseDataset(config.dataset_name))
        Report(config, IssueLevel::Error, data_input.id, data_input.name,
               Quoted(data_input.name) + " is a sparse set, whose rows a loss cannot compare: load its numbers as a table.",
               errors::Compiler::InvalidConnectivity);
    // The rows are changed once, for all who read them. Normalize has no say in
    // the order: its values are what both read.
    const std::string loss = Quoted(NodeById(nodes, data.losses.front())->name);
    for (const gui::MLNode* step : data.reach.steps) {
        if (step->type == gui::NodeType::Normalize) continue;
        const StepLeads leads = LeadsOf(*step, data, nodes, links);
        if (leads.to_model == leads.to_loss) continue;
        Report(config, IssueLevel::Error, step->id, step->name,
               Quoted(step->name) + " changes the rows, and " + (leads.to_model ? loss + " reads them" : std::string("the model reads them")) +
                   " before that. The rows are changed once, for the model and for its answer: wire " +
                   (leads.to_model ? "the Targets of " + loss : std::string("the model")) + " after the last step.",
               errors::Compiler::InvalidConnectivity);
    }
}

std::string ValuesLossRefusal(const gui::MLNode& loss, const CompiledLoss& compiled) {
    const bool numbers = compiled.continuous || ComparesProbabilities(loss.type);
    if (numbers) return {};
    return Quoted(loss.name) + " does not compare numbers with numbers, and its Targets are the rows the model reads: choose an MSE, "
                               "L1, Smooth L1 or Huber Loss, or a BCE Loss where every value is between 0 and 1.";
}

void CompileAnswers(const std::vector<gui::MLNode>& nodes, TrainingConfiguration& config) {
    for (size_t i = 0; i < config.losses.size(); ++i) {
        CompiledLoss& loss = config.losses[i];
        const gui::MLNode* node = NodeById(nodes, loss.node_id);
        if (!node) continue;
        const bool own = LearnsItsInput(config, loss), probabilities = ComparesProbabilities(loss.type);
        const std::vector<size_t>* answer = AnswerRow(config, loss);
        // One number a row stays a yes or a no to a BCE, as a label's.
        const bool wide = answer && Values(*answer) > 1;
        const bool pictures = answer && answer->size() == 3;
        if (!own && !(probabilities && wide) && !(config.HasFields() && pictures && loss.continuous)) continue;
        if (probabilities) {
            loss.continuous = true;
            if (i == 0) config.target.value_kind = TargetValueKind::Continuous;
            const gui::MLNode* normalize = NodeById(nodes, config.preprocessing.norm_node_id);
            if (NormalizeScales(config, loss))
                Report(config, IssueLevel::Error, loss.node_id, node->name,
                       Quoted(node->name) + " compares values between 0 and 1, and " + Quoted(normalize ? normalize->name : "Normalize") +
                           " moves them out of that: remove it, or choose an MSE Loss.",
                       errors::Compiler::InvalidParameter);
        }
        const std::vector<size_t>* predicted = PredictedRow(config, i);
        // The numbers of a pin are checked against its columns (PinFormatRefusals).
        if (!answer || !predicted || (config.HasFields() && !pictures)) continue;
        // What the steps before the Data Split make of the columns is known when
        // they have run (ResolveTableInputSize).
        const bool columns_to_come = config.training_data_needs_pipeline_run && answer->size() == 1;
        const size_t size = Values(columns_to_come ? *predicted : *answer);
        // Rows that a first Reshape makes pictures of are compared as those.
        const bool as_pictures = answer->size() == 1 && predicted->size() == 3 && !config.HasFields() && !config.layers.empty() &&
                                 (config.layers.front().type == gui::NodeType::Reshape || config.layers.front().type == gui::NodeType::View) &&
                                 config.layers.front().output_shape == *predicted;
        if (!columns_to_come && *predicted != *answer && !(predicted->size() == 1 && Values(*predicted) == size) && !as_pictures) {
            const CompiledLayer* last = LastSizedLayer(config, i);
            const std::string needs = std::to_string(size);
            Report(config, IssueLevel::Error, last ? last->node_id : loss.node_id, last ? last->name : node->name,
                   Quoted(node->name) + " compares the model with " +
                       (pictures ? "pictures of " + weight_match::ShapeText(*answer) + " (height, width, channels), " + needs + " values"
                                 : "the " + needs + " numbers of a row") +
                       ", and " + (last ? Quoted(last->name) : std::string("the model")) + " gives " + weight_match::ShapeText(*predicted) + ": " +
                       (pictures && predicted->size() == 3
                            ? "end the model on pictures of that size, such as a Conv2D with " + std::to_string(answer->back()) +
                                  " filters, or on a Flatten and a Dense with " + needs + " units."
                            : "set the last layer's units to " + needs + "."),
                   errors::Compiler::LabelOutputShapeMismatch);
            continue;
        }
        loss.output_size = size;
        if (i == 0) config.output_size = size;
    }
}

void CheckAnswersAreShares(const TableColumnSample& sample, TrainingConfiguration& config) {
    for (const CompiledLoss& loss : config.losses) {
        if (!ReadsShares(config, loss)) continue;
        const std::vector<bool> read = ColumnsOfPart(config, config.HasFields() ? loss.target_part : std::string(), sample.names);
        for (size_t i = 0; i < read.size(); ++i) {
            const std::string outside = read[i] ? OutsideShares(loss, sample.names[i], sample.columns[i].low, sample.columns[i].high) : "";
            if (outside.empty()) continue;
            Report(config, IssueLevel::Error, loss.node_id, loss.label, outside, errors::Compiler::InvalidParameter);
            break;
        }
    }
}

std::string AnswerOutsideShares(const IBatcher& rows, const TrainingConfiguration& config) {
    for (const CompiledLoss& loss : config.losses) {
        if (!ReadsShares(config, loss) || (!config.HasFields() && config.preprocessing_domain == PreprocessingDomain::Image)) continue;
        const std::vector<std::string> columns = config.HasFields() ? ColumnsOfField(config, loss.target_part) : rows.FeatureColumnNames();
        std::string outside, error;
        // Each piece whole: one batcher can hold the rows of every part.
        const auto look = [&](const std::vector<std::shared_ptr<arrow::ChunkedArray>>& read, const std::vector<int64_t>&, std::string&) {
            for (size_t i = 0; i < read.size() && outside.empty(); ++i) {
                double low = std::numeric_limits<double>::infinity(), high = -low;
                for (const auto& chunk : read[i]->chunks())
                    for (int64_t at = 0; at < chunk->length(); ++at) {
                        const double value = ArrowNumberAt(*chunk, at);
                        low = value < low ? value : low, high = value > high ? value : high;
                    }
                outside = OutsideShares(loss, columns[i], low, high);
            }
            return outside.empty();
        };
        if (!rows.VisitPartColumns(columns, look, error) && outside.empty() && !error.empty()) throw std::runtime_error(error);
        if (!outside.empty()) return outside;
    }
    return {};
}

std::optional<size_t> ValuesThrough(const TrainingConfiguration& config, int pin, size_t loss, size_t most) {
    const CompiledGraphEdge* to_loss = PredictionEdgeOf(config, loss);
    if (!to_loss) return std::nullopt;
    // The most that flows from the pin to the prediction, where no more goes
    // through an output pin than it has values (the smallest cut is the
    // narrowest place of the model, over all its branches).
    struct Pipe {
        size_t to, left, back;  // back: the pipe the other way
    };
    std::vector<std::vector<Pipe>> pipes;
    const auto vertex = [&pipes] {
        pipes.emplace_back();
        return pipes.size() - 1;
    };
    const auto join = [&pipes](size_t from, size_t to, size_t values) {
        pipes[from].push_back({to, values, pipes[to].size()});
        pipes[to].push_back({from, 0, pipes[from].size() - 1});
    };
    std::map<int, size_t> node_in;                          // what a node reads
    std::map<std::pair<int, int>, size_t> pin_out;          // what leaves by a pin
    const size_t source = vertex();
    for (const CompiledGraphEdge& edge : config.graph_plan.edges) {
        const auto [at, fresh] = pin_out.try_emplace({edge.from_node_id, edge.from_pin_id}, 0);
        if (!fresh) continue;
        at->second = vertex();
        if (edge.from_pin_id == pin) {
            join(source, at->second, most);
            continue;
        }
        const auto [in, first] = node_in.try_emplace(edge.from_node_id, 0);
        if (first) in->second = vertex();
        size_t values = most;  // a data step hands the rows on
        const auto layer = std::find_if(config.layers.begin(), config.layers.end(), [&](const CompiledLayer& l) { return l.node_id == edge.from_node_id; });
        const std::vector<size_t>* shape = CompiledEdgeShape(config, edge);
        if (layer != config.layers.end() && layer->type == gui::NodeType::Dropout && DrawsRandom(*layer).value_or(false)) {
            values = 0;
        } else if (shape) {
            if (shape->empty() || Values(*shape) == 0) return std::nullopt;
            values = std::min(most, Values(*shape));
        } else if (layer != config.layers.end()) {
            return std::nullopt;
        }
        join(in->second, at->second, values);
    }
    for (const CompiledGraphEdge& edge : config.graph_plan.edges) {
        const auto [in, first] = node_in.try_emplace(edge.to_node_id, 0);
        if (first) in->second = vertex();
        join(pin_out.at({edge.from_node_id, edge.from_pin_id}), in->second, most);
    }
    const size_t sink = pin_out.at({to_loss->from_node_id, to_loss->from_pin_id});

    size_t through = 0;
    while (through < most) {
        std::vector<std::pair<size_t, size_t>> came_by(pipes.size(), {std::numeric_limits<size_t>::max(), 0});
        std::queue<size_t> open;
        open.push(source);
        came_by[source].first = source;
        while (!open.empty() && came_by[sink].first == std::numeric_limits<size_t>::max()) {
            const size_t at = open.front();
            open.pop();
            for (size_t i = 0; i < pipes[at].size(); ++i) {
                const Pipe& pipe = pipes[at][i];
                if (pipe.left == 0 || came_by[pipe.to].first != std::numeric_limits<size_t>::max()) continue;
                came_by[pipe.to] = {at, i};
                open.push(pipe.to);
            }
        }
        if (came_by[sink].first == std::numeric_limits<size_t>::max()) break;
        size_t more = most - through;
        for (size_t at = sink; at != source; at = came_by[at].first) more = std::min(more, pipes[came_by[at].first][came_by[at].second].left);
        for (size_t at = sink; at != source; at = came_by[at].first) {
            Pipe& pipe = pipes[came_by[at].first][came_by[at].second];
            pipe.left -= more;
            pipes[at][pipe.back].left += more;
        }
        through += more;
    }
    return through;
}

bool SameNumbers(const std::vector<DataPin>& pins, const std::string& a, const std::string& b) {
    const auto columns = [&pins](const std::string& name) -> const std::vector<std::string>* {
        const auto pin = std::find_if(pins.begin(), pins.end(), [&name](const DataPin& p) { return p.name == name; });
        return pin != pins.end() && pin->type == kNumbersType && pin->from == DataPin::From::Columns && !pin->columns.empty() ? &pin->columns : nullptr;
    };
    const std::vector<std::string>*one = columns(a), *other = columns(b);
    return one && other && one->size() == other->size() && std::is_permutation(one->begin(), one->end(), other->begin());
}

void WarnWhereInputPasses(int pin, TrainingConfiguration& config) {
    for (size_t i = 0; i < config.losses.size(); ++i) {
        const CompiledLoss& loss = config.losses[i];
        const std::vector<size_t>* row = loss.continuous ? AnswerRow(config, loss) : nullptr;
        if (!row || LossComparesPairs(loss.type)) continue;
        // The pins that bring the model this row.
        std::vector<int> from;
        if (!config.HasFields()) {
            from.push_back(pin);
        } else {
            for (const CompiledFieldPin& field : config.fields)
                if (field.role == FieldRole::Input && (field.name == loss.target_part || SameNumbers(config.loader_pins.pins, field.name, loss.target_part)))
                    from.push_back(field.pin_id);
        }
        const size_t size = config.HasFields() ? Values(*row) : loss.output_size;  // CompileAnswers
        if (std::none_of(from.begin(), from.end(), [&](int given) { return ValuesThrough(config, given, i, size).value_or(0) >= size; })) continue;
        Report(config, IssueLevel::Warning, loss.node_id, loss.label,
               Quoted(loss.label) + " asks the model for the " + std::to_string(size) + " values of its own row, and every value has a way "
                   "through: no layer between is narrower than a row, and nothing disturbs it on the way. The model can learn to copy, and "
                   "its error then says little. Give it a layer with fewer than " + std::to_string(size) +
                   " values that nothing goes around, or a Dropout before its first layer.",
               errors::Compiler::GenericIssue);
    }
}

}  // namespace cyxwiz
