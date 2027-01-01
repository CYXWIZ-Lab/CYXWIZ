#include "pins_compile.h"

#include "arrow_dataset.h"
#include "audio_features.h"
#include "classification_decision.h"
#include "column_role_exclusions.h"
#include "data_types.h"
#include "error_codes.h"
#include "graph_compiler_dataset_hooks.h"
#include "graph_node_factory.h"
#include "graph_topology_utils.h"
#include "held_training_input.h"
#include "input_as_answer.h"
#include "label_column_resolver.h"
#include "loss_node_types.h"
#include "matching_pairs.h"
#include "parquet_backed_dataset.h"
#include "paired_speech_text.h"
#include "path_text.h"
#include "role_transform.h"
#include "sequence_length_readers.h"
#include "sequence_paths.h"
#include "sound_steps_compile.h"
#include "spatial_layer_shapes.h"
#include "split_partitioning.h"
#include "training_batcher_setup.h"

#include <arrow/api.h>

#include <algorithm>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace cyxwiz {

namespace {

void Report(TrainingConfiguration& config, const gui::MLNode& on, std::string words,
            const char* code = errors::Compiler::InvalidConnectivity) {
    config.issues.push_back({IssueLevel::Error, on.id, on.name, std::move(words), code});
}

std::string Quoted(const std::string& name) { return "'" + name + "'"; }

std::string Parameter(const gui::MLNode& node, const char* key) {
    const auto it = node.parameters.find(key);
    return it == node.parameters.end() ? std::string() : it->second;
}

const gui::NodeLink* LinkInto(const std::vector<gui::NodeLink>& links, const gui::NodePin* pin) {
    if (!pin) return nullptr;
    const auto found = std::find_if(links.begin(), links.end(), [pin](const gui::NodeLink& l) { return l.to_pin == pin->id; });
    return found == links.end() ? nullptr : &*found;
}

// `link` starts at `pin`, or at nodes `pin` leads to.
bool ComesFrom(const gui::NodeLink* link, int pin, const std::vector<gui::NodeLink>& links) {
    if (!link || pin < 0) return false;
    if (link->from_pin == pin) return true;
    const std::unordered_set<int> before = CollectAncestorNodeIds(link->from_node, links);
    return std::any_of(links.begin(), links.end(),
                       [&](const gui::NodeLink& l) { return l.from_pin == pin && before.count(l.to_node) > 0; });
}

// The types a file set of this kind has: its files, and their classes.
bool FilesAre(const std::string& category, const std::string& type) {
    return (category == "image" && type == kPictureType) || (category == "audio" && type == kSoundType) ||
           (category == "text" && type == kTextType);
}

// The number columns training reads as Data; empty: they are no such columns in
// the table's order, which is how the table batchers read them.
std::vector<int> DataColumns(const std::vector<int>& columns, const arrow::Schema& schema) {
    for (size_t i = 0; i < columns.size(); ++i)
        if ((i > 0 && columns[i] <= columns[i - 1]) || !IsNumericBatchFeatureType(schema.field(columns[i])->type())) return {};
    return columns;
}

// Every row ready to be read for the pins' formats: the source itself, or what
// the steps before the Data Split made of it when that is still at hand.
std::shared_ptr<arrow::Table> TableAtHand(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                                          const TrainingConfiguration& config, const std::string& label) {
    const std::string name =
        config.training_data_needs_pipeline_run ? HeldTrainingInputTable(nodes, links) : config.dataset_name;
    const auto dataset = name.empty() ? nullptr : GraphArrowDataset(name);
    auto table = dataset ? dataset->GetArrowTable() : nullptr;
    if (table && !label.empty() && table->schema()->GetFieldIndex(label) < 0) return nullptr;
    return table;
}

// A layer that ends the steps of rows with their own lengths reads each row's
// own steps, but for the plain operations of numbers: those over the steps, or
// of a step by its place past the first, which every row has.
bool LeavesOutPaddedSteps(const CompiledLayer& layer) {
    switch (layer.type) {
        case gui::NodeType::TensorSum:
        case gui::NodeType::TensorMean:
        case gui::NodeType::TensorMax:
        case gui::NodeType::TensorMin:
        case gui::NodeType::TensorProd:
        case gui::NodeType::TensorVar:
        case gui::NodeType::TensorStd: return false;
        case gui::NodeType::TensorIndexSelect: {
            const auto picked = layer.parameters.find("indices");
            return picked != layer.parameters.end() && picked->second == "0";
        }
        default: return true;
    }
}

// What a graph is compiled for while nobody has read the sounds: a length no
// layer finds too short.
constexpr int kSecondsNotKnown = 10;

// More rows than this are read for a compile only when it is to train.
constexpr int64_t kRowsReadWhileDrawing = 200000;

}  // namespace

PinReach ReachOfPin(int pin, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                    const GraphKinds& kinds) {
    std::unordered_map<int, const gui::MLNode*> node_by_id;
    for (const auto& node : nodes) node_by_id[node.id] = &node;
    std::unordered_map<int, std::vector<const gui::NodeLink*>> links_from;  // output pin id -> its links
    for (const auto& link : links) links_from[link.from_pin].push_back(&link);

    PinReach reach;
    std::queue<const gui::NodeLink*> queue;
    std::unordered_set<int> visited;
    const auto push = [&](int from_pin) {
        if (const auto it = links_from.find(from_pin); it != links_from.end())
            for (const gui::NodeLink* link : it->second) queue.push(link);
    };
    push(pin);
    while (!queue.empty()) {
        const gui::NodeLink* link = queue.front();
        queue.pop();
        const auto found = node_by_id.find(link->to_node);
        if (found == node_by_id.end()) continue;
        const gui::MLNode& node = *found->second;
        if (kinds.loss(node)) {
            const gui::NodePin* targets = LossTargetsPin(node);
            if (targets && link->to_pin == targets->id) {
                reach.target = true;
                reach.target_losses.push_back(node.id);
            }
            continue;
        }
        // A Monotonic Alignment's Frames (TOFIX251 251.16a; design
        // section 16): the part feeds the model, but only whole frame
        // counts leave the aligner (the accepted practice of Glow-TTS,
        // VITS and Grad-TTS; Speak reads a duration head instead), so it
        // is no reader for the copy rule below. Its Means pin is a reader
        // as any other: the Frames pin is the one exception.
        if (node.type == gui::NodeType::MonotonicAlignment && node.inputs.size() > 1 &&
            link->to_pin == node.inputs[1].id) {
            reach.input = true;
            continue;
        }
        // A Pitch node's values are parts of their own (TOFIX251
        // 251.20b): it hands no audio on, and CompilePitch holds that
        // they reach a prediction through a Duration Average only, one
        // value a character (the accepted practice of FastSpeech 2 and
        // FastPitch). The copy rule's second exception.
        if (node.type == gui::NodeType::Pitch) continue;
        if (!visited.insert(node.id).second) continue;
        if (kinds.training(node)) {
            reach.metrics.push_back(&node);
            continue;
        }
        if (kinds.model(node)) {
            reach.input = true;
            reach.readers.push_back(&node);
            continue;
        }
        reach.steps.push_back(&node);
        for (const auto& out : node.outputs) push(out.id);
    }
    return reach;
}

namespace {

// A Matching Pairs Loss compares its part with itself, row by row, and
// never with the prediction (TOFIX222): the part may be what the model
// reads, and may be padded token ids. Another loss on a Paired Embeddings
// is refused for that alone (CheckMatchingPairs).
bool ComparesRows(const gui::MLNode& loss, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links) {
    const gui::MLNode* source = PredictionSourceOf(loss, nodes, links);
    return LossComparesPairs(loss.type) || (source && source->type == gui::NodeType::PairedEmbeddings);
}

// The nodes the prediction of `loss` is made of.
std::unordered_set<int> MadeFrom(const gui::MLNode& loss, const std::vector<gui::NodeLink>& links) {
    const gui::NodePin* predictions = LossPredictionsPin(loss);
    std::unordered_set<int> made_from;
    for (const auto& link : links) {
        if (!predictions || link.to_node != loss.id || link.to_pin != predictions->id) continue;
        const auto ancestors = CollectAncestorNodeIds(link.from_node, links);
        made_from.insert(ancestors.begin(), ancestors.end());
    }
    return made_from;
}

bool Gives(const PinReach& reach, const std::unordered_set<int>& made_from) {
    return std::any_of(reach.readers.begin(), reach.readers.end(),
                       [&made_from](const gui::MLNode* reader) { return made_from.count(reader->id) > 0; });
}

std::string ReadsAsTarget(const gui::MLNode& loss, const std::string& part, const std::string& what) {
    return "'" + loss.name + " \xC2\xB7 " + part + "' reads the " + what + " as its target, and its prediction is made from the ";
}

void ReportItsOwnTarget(TrainingConfiguration& config, const gui::MLNode& loss, const std::string& part, bool own_length) {
    Report(config, loss,
           ReadsAsTarget(loss, part, part) + part +
               (own_length ? ": a model gives back rows of one size, and these have a length of their own. Wire another pin to its Targets"
                           : ": a model that reads its own target learns to copy it"));
}

bool IsLabelPin(const std::vector<DataPin>& pins, const std::string& name) {
    return std::any_of(pins.begin(), pins.end(), [&name](const DataPin& pin) { return pin.from == DataPin::From::Label && pin.name == name; });
}

}  // namespace

void BindTargetParts(const std::vector<std::pair<std::string, PinReach>>& parts, const std::vector<std::vector<std::string>>& columns,
                     const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links, TrainingConfiguration& config) {
    // Each loss's target part (TOFIX251 251.15). A loss whose prediction is
    // made from its own target would learn to copy it (ruling Q12, per loss:
    // the durations may feed the model and the duration loss's targets when
    // that loss's prediction is not made from them).
    for (size_t at = 0; at < parts.size(); ++at) {
        const auto& [part, reach] = parts[at];
        for (const int loss_id : reach.target_losses) {
            const auto compiled = std::find_if(config.losses.begin(), config.losses.end(),
                                               [id = loss_id](const CompiledLoss& loss) { return loss.node_id == id; });
            const gui::MLNode& loss = *NodeById(nodes, loss_id);
            if (compiled != config.losses.end()) {
                compiled->target_part = part;
                const CompiledFieldPin* field = config.FieldNamed(part);
                compiled->target_padded = field && field->lengths_padded;
            }
            if (ComparesRows(loss, nodes, links)) continue;
            const std::unordered_set<int> made_from = MadeFrom(loss, links);
            if (Gives(reach, made_from)) {
                const CompiledFieldPin* field = config.FieldNamed(part);
                if (!MayAnswerItself(config, part)) ReportItsOwnTarget(config, loss, part, !config.loader_pins.Empty() && field && field->lengths_padded);
                continue;
            }
            // The same cells by another pin are the same answer: meant when the
            // pins hold the same row, given away by mistake when one holds more.
            for (size_t other = 0; other < parts.size(); ++other) {
                if (other == at || !Gives(parts[other].second, made_from) || SameNumbers(config.loader_pins.pins, part, parts[other].first)) continue;
                const auto both = std::find_first_of(columns[at].begin(), columns[at].end(), columns[other].begin(), columns[other].end());
                if (both == columns[at].end()) continue;
                Report(config, loss,
                       ReadsAsTarget(loss, part, "column " + Quoted(*both)) + "pin " + Quoted(parts[other].first) +
                           ", which reads that column too: a model that reads its own target learns to copy it. Take the column out of the pin " +
                           Quoted(parts[other].first));
                break;
            }
        }
    }
    for (const CompiledLoss& loss : config.losses) {
        const gui::MLNode* node = AsksBalancedClassWeights(loss) && !loss.target_part.empty() ? NodeById(nodes, loss.node_id) : nullptr;
        if (!node || IsLabelPin(config.loader_pins.pins, loss.target_part)) continue;
        Report(config, *node,
               Quoted(node->name) + " has the class weight balanced, which counts the classes of the label, and it learns the pin " + Quoted(loss.target_part) +
                   ": set its class weight to none or manual, or choose the pin's column as the label on the Data Input and wire the label's pin.",
               errors::Compiler::InvalidParameter);
    }
}

void CheckPaddedTargets(const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                        TrainingConfiguration& config) {
    // A padded target (TOFIX251 251.14): the audio and the durations train
    // into a loss that reads each row's length (LossReadsTargetLengths: MSE,
    // L1, Smooth L1 and Huber), which averages over the real steps only. Every
    // other loss, extension losses too, reads each position of its targets,
    // the padding too. The text holds token ids, classes: a class loss that
    // reads each row's length is not in this version. Each loss on its own
    // target (251.15).
    for (const CompiledLoss& compiled : config.losses) {
        if (!compiled.target_padded) continue;
        const gui::MLNode* loss = NodeById(nodes, compiled.node_id);
        const CompiledFieldPin* target = config.FieldNamed(compiled.target_part);
        if (!loss || !target || ComparesRows(*loss, nodes, links)) continue;
        const auto reduction = loss->parameters.find("reduction");
        if (!LossReadsTargetLengths(loss->type) && target->type == kNumberListType) {
            // So for lists of one length too: which those are is not known yet.
            Report(config, *loss,
                   "'" + loss->name + "' does not learn number lists, whatever their lengths, and the pin '" + target->name +
                       "' gives one a row: choose an MSE, L1, Smooth L1 or Huber Loss, or give each number a column of its own "
                       "and the pin the type Numbers");
        } else if (!LossReadsTargetLengths(loss->type)) {
            const std::string after = target->type == kSoundType ? "frames" : "own steps";
            Report(config, *loss,
                   "'" + loss->name + "' reads every position of its targets, and the " + target->name +
                       " target is padded after each row's " + after +
                       ". Losses that read each row's length: MSE, L1, Smooth L1 and Huber Loss");
        } else if (target->type == kTextType) {
            Report(config, *loss,
                   "The " + target->name + " target holds token ids, which are classes, and '" + loss->name +
                       "' would learn them as numbers: a class loss that reads each row's length is not in this "
                       "version");
        } else if (reduction != loss->parameters.end() && reduction->second == "none") {
            Report(config, *loss, "Reduction none gives a value per step; training needs one number: choose mean or sum",
                   errors::Compiler::InvalidParameter);
        }
    }
}

namespace {

// The ids and the wires of the list's pins. False: the list cannot be used, and
// `problem` says why.
bool BindPins(const std::vector<gui::NodeLink>& links, const gui::MLNode& loader, SavedPins& saved, std::string& problem) {
    std::vector<DataPin>& pins = saved.loader.pins;
    saved.wired = gui::WiredOutputs(loader, links);
    saved.wired.resize(pins.size(), false);
    for (size_t i = 0; i < pins.size(); ++i) {
        saved.ids.push_back(i < loader.outputs.size() ? loader.outputs[i].id : -1);
        // Nothing reads an unwired pin: one whose plugin is not there only keeps its place.
        if (saved.wired[i] || TypesOfData::Instance().Find(pins[i].type)) continue;
        DataPin place;
        place.name = pins[i].name;
        place.type = kNumbersType;
        place.columns = pins[i].columns;
        pins[i] = std::move(place);
    }
    problem = PinsProblem(pins);
    return problem.empty();
}

}  // namespace

SavedPins ReadSavedPins(const std::vector<gui::NodeLink>& links, const gui::MLNode& data_input,
                        const gui::MLNode& loader, const gui::MLNode* first_loss, const gui::MLNode* makes_data,
                        const std::shared_ptr<arrow::Schema>& schema, bool files, TrainingConfiguration& config) {
    SavedPins saved;
    std::string error;
    LoaderPins& list = saved.loader;
    list.set_name = config.dataset_name;
    const std::string file = GraphDatasetSourcePath(config.dataset_name).value_or(Parameter(data_input, "file_path"));
    if (!file.empty()) list.folder = PathText(PathFromText(file).parent_path());
    if (!ReadColumnTypes(Parameter(data_input, kColumnTypesParameter), list.column_types, error)) {
        Report(config, data_input, "The types chosen for the columns of " + Quoted(data_input.name) + " cannot be read: " + error,
               errors::Compiler::InvalidParameter);
        return saved;
    }
    if (!ReadColumnReading(Parameter(data_input, kColumnReadingParameter), list.readings, error)) {
        Report(config, data_input, "How the columns of " + Quoted(data_input.name) + " are read cannot be read: " + error,
               errors::Compiler::InvalidParameter);
        return saved;
    }
    const std::string text = Parameter(loader, kPinsParameter);
    if (text.empty() && list.column_types.empty()) return saved;

    const std::string& label = config.dataset_roles.train.label_column;
    const auto refuse = [&](std::string words, const char* code = errors::Compiler::InvalidConnectivity) {
        Report(config, loader, std::move(words), code);
        list.pins.clear();
        saved.named = false;
        return saved;
    };
    ColumnSettings settings;
    settings.types = list.column_types;
    settings.kept_out = config.excluded_feature_columns;
    settings.kept_out.push_back(kSplitPartitionColumn);
    settings.label = label;
    if (first_loss && IsTimeToEventLossType(first_loss->type) && !config.target.event_column.empty())
        settings.more_targets.push_back(config.target.event_column);
    // A table made by the steps before the Data Split has columns of its own.
    const bool known = schema && !config.training_data_needs_pipeline_run;
    const SetColumns set = schema ? TableColumns(*schema, settings) : SetColumns();

    if (text.empty()) {
        if (files || !schema) return saved;
        list.pins = DataAndLabels(set);
    } else if (!ParsePins(text, list.pins, error)) {
        return refuse("The pins of " + Quoted(loader.name) + " cannot be read: " + error, errors::Compiler::InvalidParameter);
    }
    if (std::string problem; !BindPins(links, loader, saved, problem))
        return refuse(std::move(problem), errors::Compiler::InvalidParameter);

    const auto& pins = list.pins;
    int label_pin = -1, data = -1;
    size_t inputs = 0;  // the wired pins that are not the label's
    for (size_t i = 0; i < pins.size(); ++i) {
        if (pins[i].from == DataPin::From::Label) {
            if (label_pin >= 0 && saved.wired[i] && saved.wired[static_cast<size_t>(label_pin)])
                return refuse("The pins " + Quoted(pins[static_cast<size_t>(label_pin)].name) + " and " + Quoted(pins[i].name) +
                              " both read the label: wire one of them to every loss that learns it.");
            if (label_pin < 0 || saved.wired[i]) label_pin = saved.ids[i] < 0 ? label_pin : static_cast<int>(i);
        } else if (saved.wired[i]) {
            ++inputs;
            data = static_cast<int>(i);
        }
    }

    if (files) {
        // Pictures, recordings and texts of a folder are read with their classes
        // by their own batchers: one input and the label.
        const std::string category = Parameter(data_input, "file_category");
        for (size_t i = 0; i < pins.size(); ++i) {
            if (!saved.wired[i] || pins[i].from == DataPin::From::Label) continue;
            if (inputs == 1 && FilesAre(category, pins[i].type)) continue;
            return refuse(inputs > 1 ? Quoted(data_input.name) + " gives its files and their classes, and " + std::to_string(inputs) +
                                           " pins of " + Quoted(loader.name) + " are wired beside the label: keep one."
                                     : "The pin " + Quoted(pins[i].name) + " of " + Quoted(loader.name) + " reads another type of data than "
                                           "the files of " + Quoted(data_input.name) + ": match the pins to the data again.");
        }
        return saved;
    }

    // Token ids and word counts are the columns of the step that made them, read
    // as Data: the pin that names the texts stands for them.
    if (makes_data && inputs == 1 && pins[static_cast<size_t>(data)].type != kNumbersType) return saved;
    if (makes_data && inputs > 1)
        return refuse("What " + Quoted(makes_data->name) + " makes of the texts leaves by one pin, and " + std::to_string(inputs) +
                      " pins of " + Quoted(loader.name) + " are wired beside the label: keep one, or take " + Quoted(makes_data->name) +
                      " out and read the texts by a pin of type Text.");

    if (known) {
        if (const auto problems = WiredPinProblems(pins, set, saved.wired); !problems.empty()) {
            for (size_t i = 1; i < problems.size(); ++i) Report(config, loader, problems[i], errors::Data::ColumnTypeMismatch);
            return refuse(problems.front(), errors::Data::ColumnTypeMismatch);
        }
    }

    // Data and Labels as they always were: the number columns in the table's order.
    bool plain = inputs == 0 || (inputs == 1 && pins[static_cast<size_t>(data)].type == kNumbersType);
    if (plain && inputs == 1) {
        const DataPin& pin = pins[static_cast<size_t>(data)];
        if (known) {
            const std::vector<int> columns = DataColumns(ColumnsOfPin(pins, static_cast<size_t>(data), set), *schema);
            // A pin that names what Labels gives is no Data: it is refused with the others.
            const bool names_answer = label_pin >= 0 && saved.wired[static_cast<size_t>(label_pin)] && std::any_of(columns.begin(), columns.end(), [&set](int at) {
                return set[static_cast<size_t>(at)].label || set[static_cast<size_t>(at)].target > 0;
            });
            plain = !columns.empty() && !names_answer;
            for (int at = 0; plain && at < schema->num_fields(); ++at) {
                const auto& field = schema->field(at);
                if (IsNumericBatchFeatureType(field->type()) && !set[static_cast<size_t>(at)].label && set[static_cast<size_t>(at)].target == 0 &&
                    std::find(columns.begin(), columns.end(), at) == columns.end())
                    KeepOutColumn(field->name(), config.excluded_feature_columns);
            }
        } else if (pin.from != DataPin::From::Together) {
            plain = false;
        } else {
            for (const DataPin& other : pins)
                for (const std::string& column : other.columns) KeepOutColumn(column, config.excluded_feature_columns);
            for (const auto& [column, type] : list.column_types)
                if (type != kNumbersType && column != label) KeepOutColumn(column, config.excluded_feature_columns);
        }
    }
    saved.named = !plain;
    if (plain) return saved;

    if (first_loss) {
        const gui::NodeLink* targets = LinkInto(links, LossTargetsPin(*first_loss));
        saved.answers_are_labels = label_pin >= 0 && ComesFrom(targets, saved.ids[static_cast<size_t>(label_pin)], links);
    }
    return saved;
}

std::vector<bool> ColumnsOfPart(const TrainingConfiguration& config, const std::string& part, const std::vector<std::string>& numbers) {
    const LoaderPins& loader = config.loader_pins;
    const std::vector<std::string>& kept_out = config.excluded_feature_columns;
    std::vector<bool> read(numbers.size());
    for (size_t i = 0; i < read.size(); ++i) read[i] = std::find(kept_out.begin(), kept_out.end(), numbers[i]) == kept_out.end();
    for (size_t pin = 0; pin < loader.pins.size(); ++pin) {
        if (loader.pins[pin].name != part) continue;
        SetColumns set;
        for (size_t i = 0; i < read.size(); ++i) {
            const auto chosen = loader.column_types.find(numbers[i]);
            set.push_back({numbers[i], chosen == loader.column_types.end() ? kNumbersType : chosen->second, SetColumn::Known::Stored, read[i]});
        }
        read.assign(read.size(), false);
        for (const int at : ColumnsOfPin(loader.pins, pin, set)) read[static_cast<size_t>(at)] = true;
    }
    return read;
}

namespace {

// What the wires behind a pin of pictures do to them: one chain of picture
// steps, then whoever reads the pin.
void ReadPictureSteps(const DataPin& pin, int pin_id, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                      const gui::MLNode& loader, const GraphKinds& kinds, const PinStepReader& read_step,
                      TrainingConfiguration& config) {
    TrainingConfiguration of_set;  // a set of pictures with these steps
    of_set.preprocessing_domain = PreprocessingDomain::Image;
    std::vector<int> steps;
    for (std::unordered_set<int> seen{pin_id}; pin_id >= 0;) {
        const gui::MLNode *step = nullptr, *beside = nullptr;
        for (const gui::NodeLink& link : links) {
            const gui::MLNode* node = link.from_pin == pin_id ? NodeById(nodes, link.to_node) : nullptr;
            if (!node || (kinds.loss(*node) && LossComparesPairs(node->type))) continue;  // it reads which picture a row has
            if (!step && IsPictureStepNode(node->type)) step = node;
            else if (!beside || node->type == gui::NodeType::Normalize) beside = node;
        }
        if (step && beside) {
            Report(config, *step, Quoted(step->name) + " changes the pictures of the pin " + Quoted(pin.name) + ", and " + Quoted(beside->name) +
                                      " reads them before that. A pin's pictures are changed once, for all who read them: wire " +
                                      Quoted(beside->name) + " after the last step, or give " + Quoted(loader.name) + " a second pin that reads " +
                                      "the same column.");
        }
        pin_id = -1;
        if (step) {
            read_step(*step, of_set);
            steps.push_back(step->id);
        } else if (beside && beside->type == gui::NodeType::Normalize) {
            of_set.preprocessing.has_normalization = true;  // the steps after it are refused
            step = beside;
        }
        if (step && !step->outputs.empty() && seen.insert(step->outputs.front().id).second) pin_id = step->outputs.front().id;
    }
    for (ValidationIssue& issue : of_set.issues) config.issues.push_back(std::move(issue));
    if (const gui::MLNode* mix = NodeById(nodes, of_set.image_mix_node_id))
        Report(config, *mix, Quoted(mix->name) + " mixes the pictures of a batch and their classes, which only a set of pictures with classes "
                             "has: choose another step.");
    if (of_set.image_preprocessing.resize_mode == ResizeMode::None)
        Report(config, loader, "The pin " + Quoted(pin.name) + " of " + Quoted(loader.name) + " gives pictures, and no Resize sets their size: "
                               "pictures of different sizes cannot share a batch. Put a Resize after the pin (64 x 64 trains fast, 224 x 224 "
                               "keeps more detail).", errors::Compiler::TensorShapeMismatch);
    config.loader_pins.pictures[pin.name] = {of_set.image_preprocessing, std::move(of_set.image_augmentation), std::move(of_set.image_cv_steps),
                                             std::move(steps)};
}

}  // namespace

namespace {

// What Compile learns of the sounds once their files are listed (`formats`; null:
// not yet): their rate, and how long the longest is. The sound of the run's own
// settings (TrainingConfiguration::audio_preprocessing) is the one a loss
// learns, else the first that is read, else the first whose steps others count.
void BindSounds(const PinFormats* formats, const std::vector<gui::MLNode>& nodes, const gui::MLNode& loader, TrainingConfiguration& config) {
    const auto& pins = config.loader_pins.pins;
    const SoundSteps* chosen = nullptr;
    int best = 3;
    for (size_t i = 0; i < pins.size(); ++i) {
        const auto found = config.loader_pins.sounds.find(pins[i].name);
        if (found == config.loader_pins.sounds.end()) continue;
        AudioPreprocessingConfig& sound = found->second.features;
        if (formats && i < formats->times.size() && formats->times[i].rate > 0) {
            const PartReader::TimeOfRows& time = formats->times[i];
            found->second.SetTime(time.rate, time.shortest, time.longest);
            const gui::MLNode* node = NodeById(nodes, sound.feature_node_id);
            const gui::MLNode& on = node ? *node : loader;
            if (std::string warning = EmptyMelBandsWarning(sound, time.rate); !warning.empty())
                config.issues.push_back({IssueLevel::Warning, on.id, on.name, std::move(warning), errors::Compiler::InvalidParameter});
        }
        const bool learned = std::any_of(config.losses.begin(), config.losses.end(), [&](const CompiledLoss& loss) { return loss.target_part == pins[i].name; });
        const int rank = learned ? 0 : config.fields[i].role != FieldRole::Unwired ? 1 : 2;
        if (rank < best) best = rank, chosen = &found->second;
    }
    if (chosen) config.audio_preprocessing = chosen->features;
}

}  // namespace

std::map<int, std::vector<size_t>> CompilePins(const SavedPins& saved, const std::vector<gui::MLNode>& nodes,
                                               const std::vector<gui::NodeLink>& links, const gui::MLNode& data_input,
                                               const gui::MLNode& loader, const GraphKinds& kinds,
                                               const std::unordered_set<int>& training_path_ids, const PinStepReader& read_step,
                                               GraphCompiler::Purpose purpose, TrainingConfiguration& config) {
    const auto& pins = saved.loader.pins;
    config.loader_pins = saved.loader;
    const std::string quoted = Quoted(loader.name);
    const std::string& label = config.dataset_roles.train.label_column;

    std::vector<std::pair<std::string, PinReach>> parts;
    std::vector<std::vector<std::string>> named;  // the columns each pin reads by name; the others of a pin are in no other
    for (size_t i = 0; i < pins.size(); ++i) {
        const DataPin& pin = pins[i];
        const auto type = TypesOfData::Instance().Find(pin.type);
        const bool is_label = pin.from == DataPin::From::Label;
        CompiledFieldPin field;
        field.name = pin.name;
        field.type = pin.type;
        field.pin_id = saved.ids[i];
        field.lengths_padded = !is_label && type->join == TypeOfData::Join::Fill;
        field.dtype = pin.stored_as.value_or(type->stored_as.front());
        // Of a text it is known before the data is there, as a model read back for use needs it.
        if (!is_label && pin.type == kTextType) field.pad_id = kSpeechTextPadId;
        const PinReach reach = field.pin_id >= 0 ? ReachOfPin(field.pin_id, nodes, links, kinds) : PinReach{};
        field.role = reach.input ? FieldRole::Input : reach.target ? FieldRole::Target : FieldRole::Unwired;
        config.fields.push_back(std::move(field));
        // A picture or a sound is no answer to copy unseen: a model may learn to make one from another view of it.
        const bool a_file = pin.type == kPictureType || pin.type == kSoundType;
        named.push_back(is_label ? std::vector<std::string>{label} : a_file ? std::vector<std::string>{} : pin.columns);
        if (is_label && std::any_of(reach.target_losses.begin(), reach.target_losses.end(), [&](int id) { return IsTimeToEventLossType(NodeById(nodes, id)->type); }))
            named.back().push_back(config.target.event_column);
        parts.emplace_back(pin.name, reach);
    }
    BindTargetParts(parts, named, nodes, links, config);
    const LabelReading reading = ReadsLabel(config);
    if (!reading.problem.empty()) Report(config, loader, reading.problem);
    for (size_t i = 0; i < pins.size(); ++i)
        if (pins[i].from == DataPin::From::Label) config.fields[i].dtype = reading.classes ? DataType::Int32 : DataType::Float32;
    CheckPaddedTargets(nodes, links, config);

    // What follows a pin: the model, a loss or a Normalize.
    std::vector<const gui::MLNode*> normalizes;
    const auto scales = [&](const gui::MLNode& node, size_t i) {
        if ((pins[i].type != kNumbersType && pins[i].type != kPictureType && pins[i].type != kSoundType) || pins[i].from == DataPin::From::Label) {
            Report(config, node, Quoted(node.name) + " scales numbers, pictures and the features of sounds, and the pin " + Quoted(pins[i].name) +
                                     " of " + quoted + " gives none of them: take it off that pin.");
        } else if (pins[i].type == kSoundType && Parameter(node, "statistics") == "per_clip") {
            Report(config, node, Quoted(node.name) + ": " + kSpeechPerClipRefusal, errors::Compiler::InvalidParameter);
        } else if (!config.preprocessing.norm_part.empty() && config.preprocessing.norm_part != pins[i].name) {
            Report(config, node, Quoted(node.name) + " scales the pin " + Quoted(pins[i].name) + ", and another Normalize scales " +
                                     Quoted(config.preprocessing.norm_part) + ": a run keeps the values of one. " +
                                     (pins[i].type == kNumbersType ? "Give both a single pin of numbers." : "Remove one of them."));
        } else {
            config.preprocessing.norm_part = pins[i].name;
        }
    };
    for (size_t i = 0; i < parts.size(); ++i) {
        const PinReach& reach = parts[i].second;
        const bool pictures = pins[i].type == kPictureType && pins[i].from != DataPin::From::Label;
        const bool sounds = pins[i].type == kSoundType && pins[i].from != DataPin::From::Label;
        // Only which picture or sound a row has is asked of it: nothing of it is read.
        const bool only_which = (pictures || sounds) && !reach.input && reach.target &&
                                std::all_of(reach.target_losses.begin(), reach.target_losses.end(),
                                            [&](int loss) { return LossComparesPairs(NodeById(nodes, loss)->type); });
        if (only_which)
            Report(config, loader, "The pin " + Quoted(pins[i].name) + " of " + quoted + " only says which rows have the same " + (sounds ? "sound" : "picture") +
                                   ", and nothing reads its " + (sounds ? "sounds: wire the pin whose sounds" : "pictures: wire the pin whose pictures") +
                                   " the model reads there instead, or set this one's type to Category.",
                   errors::Data::ColumnTypeMismatch);
        else if (pictures && config.fields[i].role != FieldRole::Unwired)
            ReadPictureSteps(pins[i], saved.ids[i], nodes, links, loader, kinds, read_step, config);
        // Also of one nothing reads: its steps may be what another pin counts.
        if (sounds && !only_which && saved.ids[i] >= 0) {
            const size_t errors = config.CountIssues(IssueLevel::Error);
            ReadSoundSteps(pins[i], saved.ids[i], nodes, links, loader, training_path_ids, read_step, config);
            if (config.fields[i].role != FieldRole::Unwired && !config.loader_pins.SoundsOf(pins[i].name) && errors == config.CountIssues(IssueLevel::Error))
                Report(config, loader, "The pin " + Quoted(pins[i].name) + " of " + quoted + ": " + SoundNodesRefusal({}));
        }
        for (const gui::MLNode* node : reach.steps) {
            if (node->type == gui::NodeType::Normalize) {
                scales(*node, i);
                normalizes.push_back(node);
            } else if (pictures && IsPictureStepNode(node->type)) {
                continue;  // ReadPictureSteps
            } else if (sounds && IsSoundStepNode(node->type)) {
                continue;  // ReadSoundSteps
            } else if (IsSoundStepNode(node->type)) {
                Report(config, *node, Quoted(node->name) + " works on sounds, and the pin " + Quoted(pins[i].name) + " of " + quoted +
                                          " gives none: take it off that pin, or set the pin's type to Sound.");
            } else if (IsPictureStepNode(node->type)) {
                Report(config, *node, Quoted(node->name) + " changes pictures, and the pin " + Quoted(pins[i].name) + " of " + quoted +
                                          " gives none: take it off that pin, or set the pin's type to Picture.");
            } else {
                Report(config, *node, Quoted(node->name) + " reads the pin " + Quoted(pins[i].name) + " of " + quoted +
                                          ", and a pin with a name goes straight to the model, to a loss or to a Normalize: remove it, or put "
                                          "it before the Data Split.");
            }
        }
        // A metric reads what the first loss learns.
        for (const gui::MLNode* metric : parts[i].second.metrics) {
            if (config.losses.empty() || config.losses.front().target_part == pins[i].name) continue;
            Report(config, *metric, Quoted(metric->name) + " measures the model against the answers of its first loss" +
                                        (config.losses.front().target_part.empty() ? std::string() : ", the pin " + Quoted(config.losses.front().target_part)) +
                                        ", and the pin " + Quoted(pins[i].name) + " is wired to it: wire that one instead.");
        }
    }
    // One before the Data Loader scales the numbers, when it is clear which.
    std::vector<size_t> numbers;
    for (size_t i = 0; i < pins.size(); ++i)
        if (config.fields[i].role == FieldRole::Input && pins[i].type == kNumbersType) numbers.push_back(i);
    for (const int id : CollectAncestorNodeIds(loader.id, links)) {
        const gui::MLNode* node = NodeById(nodes, id);
        if (!node || (node->type != gui::NodeType::Normalize && node->type != gui::NodeType::OneHotEncode)) continue;
        if (node->type == gui::NodeType::Normalize && numbers.size() == 1) scales(*node, numbers.front());
        else Report(config, *node, Quoted(node->name) + " is before " + quoted + ", which gives " + std::to_string(pins.size()) + " pins: " +
                                       (node->type == gui::NodeType::Normalize ? "put it after the pin it scales." : "remove it, a loss reads a Category pin as it is."));
    }

    // Each loss, and what its pin gives.
    for (const CompiledLoss& loss : config.losses) {
        const gui::MLNode* node = NodeById(nodes, loss.node_id);
        const CompiledFieldPin* field = config.FieldNamed(loss.target_part);
        if (!node || !field || loss.target_made_by || loss.target_padded || LossComparesPairs(loss.type)) continue;
        const std::string pin = "the pin " + Quoted(field->name) + " of " + quoted;
        const bool is_label = IsLabelPin(pins, field->name);
        const TrainingConfiguration as = AsLossReads(config, loss);
        const TargetForm form = RunTargetForm(as);
        if (IsSoundLossType(loss.type)) {
            Report(config, *node, Quoted(node->name) + " compares two sounds, and " + pin + " gives none.");
        } else if (is_label) {
            continue;  // ReadsLabel
        } else if (IsTimeToEventLossType(loss.type)) {
            Report(config, *node, Quoted(node->name) + " reads a time and whether it ended, the label and the Event column: wire the pin of the label to it.");
        } else if (form == TargetForm::OneHot) {
            Report(config, *node, Quoted(node->name) + " reads a row of numbers per class, which only a table's Data and Labels give: remove "
                                                       "the other pins of " + quoted + ", or choose Cross Entropy or Focal Loss.");
        } else if (form == TargetForm::ClassIndex && field->dtype == DataType::Float32) {
            Report(config, *node, Quoted(node->name) + " learns classes, and " + pin + " gives numbers: set the pin's type to Category.");
        } else if (form == TargetForm::Float && field->dtype != DataType::Float32) {
            Report(config, *node, Quoted(node->name) + " compares numbers, and " + pin + " gives a class number a row: set the pin's type to Numbers.");
        }
    }
    if (config.metric_sampling != MetricSampling::None)
        Report(config, loader, "The pair and triplet builders draw their rows from a table's Data and Labels, and " + quoted + " has pins of its own: "
                               "remove the other pins, or the builder.");
    if (config.sequence_batch.enabled || config.is_time_series)
        Report(config, loader, "This graph cuts its rows into windows, which have one input: give " + quoted + " the pins Data and Labels again.");

    // What a run cannot read yet, each on the node that asks for it.
    if (config.dataset_roles.dev.IsSupplied() || config.dataset_roles.test.IsSupplied()) {
        const gui::MLNode* split = NodeById(nodes, config.data_split_node_id);
        Report(config, split ? *split : loader,
               quoted + " gives pins of its own, and a Validation or Test Dataset wired to the Data Split is not read for them yet: unwire it, and "
                        "let the Data Split's ratios give the Validation and Test rows.");
    }
    if (GraphSparseDataset(config.dataset_name))
        Report(config, loader, Quoted(data_input.name) + " is a sparse set, which has one input: give " + quoted + " the pins Data and Labels again.");
    else if (!GraphArrowDataset(config.dataset_name) && GraphParquetDataset(config.dataset_name))
        Report(config, loader, Quoted(data_input.name) + " is read from the disk a piece at a time, and " + quoted + " has pins of its own, which "
                               "read a table in memory: raise the data budget in Preferences, or take fewer rows before the Data Split.");

    // What a row of each pin is.
    const auto table = TableAtHand(nodes, links, config, label);
    const bool read = table && !config.HasErrors() && (purpose == GraphCompiler::Purpose::Training || table->num_rows() <= kRowsReadWhileDrawing);
    const std::shared_ptr<const PinFormats> formats = read ? PinFormatsOf(config, table, label) : nullptr;
    if (formats) config.field_rows = formats->rows;
    if (formats && !formats->problem.empty()) Report(config, loader, formats->problem, errors::Data::ColumnTypeMismatch);
    BindSounds(formats.get(), nodes, loader, config);
    if (formats && !formats->unread.empty() && purpose == GraphCompiler::Purpose::Training) {
        const std::vector<size_t>& unread = formats->unread;
        std::string names;
        for (size_t i = 0; i < unread.size(); ++i) names += (i == 0 ? "" : i + 1 < unread.size() ? ", " : " and ") + Quoted(pins[unread[i]].name);
        const bool sounds = std::any_of(unread.begin(), unread.end(), [&](size_t pin) { return pins[pin].type == kSoundType; });
        config.issues.push_back({IssueLevel::Info, data_input.id, data_input.name,
                                 "How long the rows of the pin" + std::string(unread.size() == 1 ? " " : "s ") + names +
                                     " are is not known yet: the files that the table names have not been read" +
                                     (sounds ? ", and the shapes here are those of " + std::to_string(kSecondsNotKnown) + " seconds of sound" : "") + ". Apply on " +
                                     Quoted(data_input.name) + " reads them, and a run reads them before its first batch.",
                                 errors::Compiler::GenericIssue});
    }
    if (formats)
        for (const PinFormats::Shared& shared : formats->shared) {
            if (shared.in_several_parts == 0) continue;
            const gui::MLNode* split = NodeById(nodes, config.data_split_node_id);
            config.issues.push_back({IssueLevel::Warning, split ? split->id : loader.id, split ? split->name : loader.name,
                                     std::to_string(shared.in_several_parts) + " of the " + std::to_string(shared.things) + " " +
                                         (pins[shared.pin].type == kSoundType ? "sounds" : "pictures") + " of the pin " + Quoted(pins[shared.pin].name) +
                                         " are in more than one part of the split: Validation and Test then measure the model on what it has learned. "
                                         "Choose a column that tells them apart as the Data Split's Keep together, and its rows stay in one part.",
                                     errors::Data::InvalidSplit});
        }
    std::map<int, std::vector<size_t>> shapes;
    for (size_t i = 0; i < pins.size(); ++i) {
        CompiledFieldPin& field = config.fields[i];
        if (field.pin_id < 0) continue;
        std::vector<size_t>& shape = shapes[field.pin_id];
        // What a picture is its steps say, before the data is there too.
        if (const PictureSteps* pictures = config.loader_pins.PicturesOf(pins[i].name)) {
            const image::ImageShape one = pictures->Shape();
            shape = field.sample_shape = {one.height, one.width, one.channels};
            continue;
        }
        if (const auto format = formats ? formats->pins[i] : std::nullopt) {
            shape = field.sample_shape = RowShape(*format);
            field.lengths_padded = format->steps;
            if (format->steps && format->ids > 0) field.pad_id = static_cast<int64_t>(format->filler);
            continue;
        }
        if (const SoundSteps* sounds = config.loader_pins.SoundsOf(pins[i].name)) {
            // How long the sounds are is not known, how wide a step is their node says.
            // A run reads them first, and refuses the ones that are too short for a layer.
            const int rate = sounds->features.spec.sample_rate;
            const size_t steps = static_cast<size_t>(AudioFeatureFrames(sounds->features, rate, int64_t{kSecondsNotKnown} * rate));
            shape = field.sample_shape = {purpose == GraphCompiler::Purpose::Training ? steps : size_t{0}, AudioFeatureBins(sounds->features)};
            // The files are named by rows that the steps still make: whether they
            // can be read, and how long they are, is said before a run, not in it.
            if (field.role != FieldRole::Unwired && config.training_data_needs_pipeline_run && !table && purpose == GraphCompiler::Purpose::Training)
                Report(config, loader, "The sounds of the pin " + Quoted(pins[i].name) + " are named by rows that the steps before the Data Split still have "
                                       "to make: run the pipeline once, then train.");
            continue;
        }
        if (pins[i].from == DataPin::From::Columns && pins[i].type == kNumbersType) {
            shape = field.sample_shape = {pins[i].columns.size()};
        } else if (field.lengths_padded) {
            // One step, as for tokens of a length that is not known; none where
            // the shapes are only shown.
            shape = {purpose == GraphCompiler::Purpose::Training ? size_t{1} : size_t{0}};
        }
        const bool as_wide_as_the_data = pins[i].from == DataPin::From::Together || StepsOfTheSet(pins[i]);
        if (field.role != FieldRole::Unwired && as_wide_as_the_data && config.training_data_needs_pipeline_run && !table &&
            purpose == GraphCompiler::Purpose::Training)
            Report(config, loader, "The pin " + Quoted(pins[i].name) + " is as wide as the data, which the steps before the Data Split still have to "
                                   "make: run the pipeline once, then train.");
        if (field.role != FieldRole::Unwired && as_wide_as_the_data && formats && purpose == GraphCompiler::Purpose::Training &&
            std::find(formats->unread.begin(), formats->unread.end(), i) != formats->unread.end())
            Report(config, loader, "The pin " + Quoted(pins[i].name) + " is as wide as the longest row of the data, which is not known before the files "
                                   "that the table names are read: select Apply on " + Quoted(data_input.name) + ", then train.");
    }
    // Number lists that are all of one length are rows of one size: they may be
    // their own answer.
    for (size_t i = 0; formats && i < pins.size(); ++i) {
        if (pins[i].type != kNumberListType || !formats->pins[i] || config.fields[i].role != FieldRole::Input) continue;
        for (CompiledLoss& loss : config.losses) {
            const gui::MLNode* node = loss.target_part == pins[i].name && !LossComparesPairs(loss.type) ? NodeById(nodes, loss.node_id) : nullptr;
            if (!node || !Gives(parts[i].second, MadeFrom(*node, links))) continue;
            if (formats->pins[i]->OneLength()) loss.target_padded = false;
            else ReportItsOwnTarget(config, *node, pins[i].name, true);
        }
    }
    return shapes;
}

void CheckPinsAgainstModel(const gui::MLNode& loader, TrainingConfiguration& config) {
    const auto& pins = config.loader_pins.pins;
    const std::string& label = config.dataset_roles.train.label_column;
    const auto dataset = config.training_data_needs_pipeline_run ? nullptr : GraphArrowDataset(config.dataset_name);
    const auto table = dataset ? dataset->GetArrowTable() : nullptr;

    // The compiled rows were read for these shapes: the same formats again.
    const bool read = std::any_of(config.fields.begin(), config.fields.end(), [](const CompiledFieldPin& f) { return !f.sample_shape.empty(); });
    if (table && (read || table->num_rows() <= kRowsReadWhileDrawing) && !config.HasErrors()) {
        const auto formats = PinFormatsOf(config, table, label);
        for (size_t i = 0; i < pins.size(); ++i) {
            if (!formats->pins[i]) continue;
            for (PinRefusal& refusal : PinFormatRefusals(config, i, *formats->pins[i]))
                config.issues.push_back({IssueLevel::Error, refusal.node_id >= 0 ? refusal.node_id : loader.id,
                                         refusal.node_id >= 0 ? refusal.node_name : loader.name, std::move(refusal.words),
                                         errors::Compiler::LabelOutputShapeMismatch});
        }
        for (PinRefusal& refusal : ApartRefusals(config, formats->apart))
            Report(config, loader, std::move(refusal.words), errors::Data::RowCountMismatch);
        for (PinRefusal& refusal : AlignmentRefusals(config, formats->too_few))
            config.issues.push_back({IssueLevel::Error, refusal.node_id, refusal.node_name, std::move(refusal.words), errors::Data::RowCountMismatch});
        // The first loss's label is checked with every table's.
        for (size_t i = 1; i < config.losses.size(); ++i) {
            const CompiledLoss& loss = config.losses[i];
            if (!IsLabelPin(pins, loss.target_part) || config.dataset_roles.policy.whole_classes) continue;
            if (std::string refusal = CompileLabelRefusal(AsLossReads(config, loss), table, label); !refusal.empty())
                config.issues.push_back({IssueLevel::Error, loss.node_id, loss.label, std::move(refusal), errors::Data::ClassLabelMismatch});
        }
    }

    // Rows filled up to the longest of their batch: a layer that reads them as
    // one row of numbers would change its size with every batch.
    const SequencePaths paths = ResolveSequencePaths(config);
    for (size_t p = 0; p < pins.size(); ++p) {
        const CompiledFieldPin& field = config.fields[p];
        if (field.role != FieldRole::Input || !field.lengths_padded || StepsOfTheSet(pins[p])) continue;
        const auto type = TypesOfData::Instance().Find(field.type);
        std::string wide;
        if (type)
            for (const ShorterRows& choice : type->shorter_rows)
                if (choice.longest_of_set) wide = "set Shorter rows of the pin to \"" + choice.words + "\", or ";
        for (size_t i = 0; i < config.layers.size() && i < paths.inputs.size(); ++i) {
            const CompiledLayer& layer = config.layers[i];
            if (paths.inputs[i].origin != field.pin_id || KeepsSequenceAxis(config, i)) continue;
            if (layer.type == gui::NodeType::PairedEmbeddings) continue;  // it says so itself (matching_pairs_compile)
            if (spatial::IsGlobalPoolLayer(layer.type) ? BuildsSequencePoolModule(config, i) : ReadsAnyStepCount(config, layer.type, layer.parameters)) {
                // It gives rows of one size, and counts what fills the shorter ones up.
                if (!LeavesOutPaddedSteps(layer))
                    config.issues.push_back({IssueLevel::Warning, layer.node_id, layer.name,
                                             Quoted(layer.name) + " also reads the steps that fill up the shorter rows of the pin " + Quoted(field.name) +
                                                 ", so a row's result changes with the rows beside it. A Global Avg / Max Pool and an Attentive Pool read "
                                                 "each row's own steps only.",
                                             errors::Compiler::TensorShapeMismatch});
                continue;
            }
            config.issues.push_back({IssueLevel::Error, layer.node_id, layer.name,
                                     Quoted(layer.name) + " needs rows of one length, and each row of the pin " + Quoted(field.name) +
                                         " has its own: " + wide +
                                         "end the steps first with an LSTM, GRU or RNN (return sequences off), a Global Avg / Max Pool or an "
                                         "Attentive Pool.",
                                     errors::Compiler::TensorShapeMismatch});
            break;  // the first one says it
        }
    }
}

}  // namespace cyxwiz
