#include "run_pins.h"

#include "audio_features.h"
#include "audio_shortest_clip.h"
#include "classification_decision.h"
#include "data_types.h"
#include "label_column_resolver.h"
#include "label_policy.h"
#include "loss_node_types.h"
#include "matching_pairs.h"
#include "missing_columns.h"
#include "path_text.h"
#include "role_transform.h"
#include "sequence_paths.h"
#include "sequence_pool_layers.h"
#include "split_partitioning.h"
#include "table_row_facts.h"
#include "training_batcher_setup.h"
#include "weight_match.h"

#include <arrow/api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <list>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

const CompiledFieldPin* FieldAt(const TrainingConfiguration& config, size_t pin) {
    return pin < config.fields.size() ? &config.fields[pin] : nullptr;
}

// The label's pin that a loss learns. Another one, which nothing is wired to, says nothing.
const DataPin* LabelPin(const TrainingConfiguration& config) {
    for (const DataPin& pin : config.loader_pins.pins)
        if (pin.from == DataPin::From::Label && std::any_of(config.losses.begin(), config.losses.end(), [&pin](const CompiledLoss& loss) {
                return !loss.target_made_by && loss.target_part == pin.name;
            }))
            return &pin;
    return nullptr;
}

std::string LossName(const CompiledLoss& loss) {
    return "'" + (loss.label.empty() ? TrainingConfiguration::LossNameOf(loss.type, loss.extension_name) : loss.label) + "'";
}

// The pin as the losses read it: the label's type is theirs to say.
DataPin AsRead(const DataPin& pin, const LabelReading& reading) {
    DataPin as = pin;
    if (pin.from != DataPin::From::Label || !reading.as) return as;
    as.type = reading.classes ? kCategoryType : kNumbersType;
    as.stored_as.reset();
    if (reading.classes) as.stored_as = DataType::Int32;
    as.shorter_rows.clear();
    as.cut_after = 0;
    return as;
}

PartSource SourceOf(const TrainingConfiguration& config, const std::shared_ptr<arrow::Table>& table,
                    const SetColumns& set, size_t pin, const LabelReading& reading) {
    const auto& pins = config.loader_pins.pins;
    PartSource source;
    source.pin = AsRead(pins[pin], reading);
    source.table = table;
    source.columns = ColumnsOfPin(pins, pin, set);
    source.run = &config;
    source.folder = config.loader_pins.folder;
    if (!source.columns.empty())
        if (const auto read = config.loader_pins.readings.find(table->schema()->field(source.columns.front())->name()); read != config.loader_pins.readings.end()) {
            source.reading = read->second;
            if (const auto kept = read->second.find(kLowerCaseReading); kept != read->second.end()) source.lowercase = kept->second != "false";
        }
    const std::vector<bool> wired = WiredPins(config);
    for (size_t i = 0; i < pins.size(); ++i)
        if (i != pin) source.beside.push_back({pins[i], ColumnsOfPin(pins, i, set), wired[i]});
    return source;
}

// The readers of the unwired pins that `readers` read (PartReader::Reads), and
// that those read in turn. `of`: the parts of no pin, and the pin each is made of.
std::vector<std::unique_ptr<PartReader>> AskedOf(const TrainingConfiguration& config, const std::shared_ptr<arrow::Table>& table, const SetColumns& set,
                                                 const std::vector<std::unique_ptr<PartReader>>& readers, std::vector<std::string> names) {
    const auto& pins = config.loader_pins.pins;
    std::vector<std::unique_ptr<PartReader>> asked;
    for (const auto& reader : readers)
        for (std::string& name : reader->Reads()) names.push_back(std::move(name));
    const auto made = [&](const std::string& name) {
        const auto is = [&name](const auto& reader) { return reader->Pin().name == name; };
        return std::any_of(readers.begin(), readers.end(), is) || std::any_of(asked.begin(), asked.end(), is);
    };
    for (size_t at = 0; at < names.size(); ++at) {
        if (made(names[at])) continue;
        const auto pin = std::find_if(pins.begin(), pins.end(), [&](const DataPin& one) { return one.name == names[at]; });
        if (pin == pins.end()) continue;  // PartReaders says that it is not there
        asked.push_back(MakePartReader(SourceOf(config, table, set, static_cast<size_t>(pin - pins.begin()), {})));
        for (std::string& name : asked.back()->Reads()) names.push_back(std::move(name));
    }
    return asked;
}

// One id a row, as the classes of a set are.
bool GivesOneId(const PartReader& reader) {
    const PartFormat& format = reader.Format();
    return !format.steps && format.row.empty() && format.dtype != DataType::Float32;
}

// A pin of classes that nothing is wired to, for an order that asks for them.
std::unique_ptr<PartReader> UnwiredClasses(const TrainingConfiguration& config, const std::shared_ptr<arrow::Table>& table,
                                           const SetColumns& set, const std::vector<bool>& wired) {
    const auto& pins = config.loader_pins.pins;
    for (const bool label : {true, false})
        for (size_t i = 0; i < pins.size(); ++i) {
            if (wired[i] || pins[i].type != kCategoryType || (pins[i].from == DataPin::From::Label) != label) continue;
            PartSource source = SourceOf(config, table, set, i, {});
            if (!source.columns.empty()) return MakePartReader(source);
        }
    return nullptr;
}

// Which of `readers` (by pin position; null: not read) have rows whose steps do
// not agree, over the rows a run reads.
std::vector<PinFormats::Apart> ApartOf(const std::vector<const PartReader*>& readers, std::span<const int8_t> parts) {
    std::vector<PinFormats::Apart> apart;
    std::vector<int32_t> steps[2];
    for (size_t a = 0; a < readers.size(); ++a) {
        for (size_t b = a + 1; b < readers.size(); ++b) {
            if (!readers[a] || !readers[b] || !readers[a]->Format().steps || !readers[b]->Format().steps) continue;
            std::optional<PinFormats::Apart> found;
            ForEveryRow(parts.size(), [&](size_t first, const BatchRows& rows) {
                if (found) return;
                for (size_t k = 0; k < 2; ++k) {
                    steps[k].resize(rows.rows.size());
                    readers[k ? b : a]->Lengths(rows, steps[k].data());
                }
                for (size_t i = 0; i < rows.rows.size() && !found; ++i)
                    if (steps[0][i] != steps[1][i] && parts[first + i] >= 0 && parts[first + i] <= 2)
                        found = PinFormats::Apart{a, b, first + i, {steps[0][i], steps[1][i]}};
            });
            const PartFormat &one = readers[a]->Format(), &other = readers[b]->Format();
            const auto of_set = [](const PartReader& reader) { return reader.Shorter() && reader.Shorter()->longest_of_set; };
            if (!found && (one.multiple != other.multiple || one.above != other.above || of_set(*readers[a]) != of_set(*readers[b])))
                found = PinFormats::Apart{a, b};
            if (found) apart.push_back(*found);
        }
    }
    return apart;
}

// The pins of `readers` that hold texts, each with one of sounds, whose first
// row with more characters than frames is found, over the rows a run reads.
std::vector<PinFormats::TooFew> TooFewFrames(const std::vector<const PartReader*>& readers, std::span<const int8_t> parts) {
    std::vector<PinFormats::TooFew> found;
    const auto is = [&](size_t pin, const char* type) { return readers[pin] && readers[pin]->Pin().type == type; };
    std::vector<int32_t> characters, frames;
    for (size_t text = 0; text < readers.size(); ++text) {
        for (size_t sound = 0; is(text, kTextType) && sound < readers.size(); ++sound) {
            if (!is(sound, kSoundType)) continue;
            std::optional<PinFormats::TooFew> first;
            ForEveryRow(parts.size(), [&](size_t at, const BatchRows& rows) {
                if (first) return;
                characters.resize(rows.rows.size()), frames.resize(rows.rows.size());
                readers[text]->Lengths(rows, characters.data());
                readers[sound]->Lengths(rows, frames.data());
                for (size_t i = 0; i < rows.rows.size() && !first; ++i)
                    if (characters[i] > frames[i] && parts[at + i] >= 0 && parts[at + i] <= 2)
                        first = PinFormats::TooFew{text, sound, at + i, characters[i], frames[i], PathText(PathFromText(readers[sound]->FileOfRow(at + i)).filename())};
            });
            if (first) found.push_back(std::move(*first));
        }
    }
    return found;
}

// Two pins read step by step beside each other, and by which node.
struct ReadTogether {
    size_t first, second;
    std::string reader;
};
std::vector<ReadTogether> PinsReadTogether(const TrainingConfiguration& config) {
    std::vector<ReadTogether> pairs;
    const SequencePaths paths = ResolveSequencePaths(config);
    // The pin whose steps, all of them, an edge carries.
    const auto origin = [&](const CompiledGraphEdge& edge) -> std::optional<size_t> {
        std::optional<int> pin = edge.from_pin_id;
        if (const auto from = paths.outputs.find(edge.from_node_id); from != paths.outputs.end() && edge.from_node_id != config.field_node_id)
            pin = from->second.rule.KeepsEveryLength() ? from->second.origin : std::nullopt;
        for (size_t i = 0; pin && i < config.fields.size(); ++i)
            if (config.fields[i].pin_id == *pin && config.fields[i].lengths_padded) return i;
        return std::nullopt;
    };
    const auto add = [&](std::optional<size_t> a, std::optional<size_t> b, const std::string& reader) {
        if (a && b && *a != *b) pairs.push_back({std::min(*a, *b), std::max(*a, *b), reader});
    };
    for (const CompiledLoss& loss : config.losses) {
        if (!loss.target_padded || loss.target_made_by || LossComparesPairs(loss.type)) continue;
        for (const CompiledGraphEdge& edge : config.graph_plan.edges)
            if (edge.to_pin_id == loss.prediction_pin_id)
                for (size_t i = 0; i < config.fields.size(); ++i)
                    if (config.fields[i].name == loss.target_part) add(origin(edge), i, LossName(loss));
    }
    for (const CompiledGraphNode& node : config.graph_plan.nodes) {
        if (!sequence_pool_detail::GraphOperationKeepsSequenceAxis(node)) continue;
        std::optional<size_t> first;
        for (const CompiledGraphEdge& edge : config.graph_plan.edges) {
            if (edge.to_node_id != node.node_id) continue;
            const std::vector<size_t>* shape = CompiledEdgeShape(config, edge);
            if (!shape || shape->size() != 2) continue;
            const std::optional<size_t> of = origin(edge);
            if (first) add(first, of, "'" + node.name + "'");
            else first = of;
        }
    }
    return pairs;
}

// `items`: what each row holds, numbered from 0 (PartReader::Items).
PinFormats::Shared SharedBetweenParts(size_t pin, std::span<const uint32_t> items, std::span<const int8_t> parts) {
    std::vector<uint8_t> held_by;  // a bit a part
    for (size_t row = 0; row < items.size(); ++row) {
        if (parts[row] < 0 || parts[row] > 2) continue;  // also one whose thing could not be read
        if (items[row] >= held_by.size()) held_by.resize(items[row] + size_t{1}, 0);
        held_by[items[row]] |= static_cast<uint8_t>(1 << parts[row]);
    }
    PinFormats::Shared shared{pin};
    for (const uint8_t bits : held_by) {
        shared.things += bits != 0;
        shared.in_several_parts += (bits & (bits - 1)) != 0;
    }
    return shared;
}

}  // namespace

SetColumns RunSetColumns(const TrainingConfiguration& config, const arrow::Schema& schema, const std::string& label) {
    ColumnSettings settings;
    settings.types = config.loader_pins.column_types;
    settings.kept_out = config.excluded_feature_columns;
    settings.kept_out.push_back(kSplitPartitionColumn);
    settings.label = label;
    if (const LabelReading reading = ReadsLabel(config); reading.as) {
        settings.more_targets = TrainingTargetColumns(*reading.as, label);
        if (!settings.more_targets.empty()) settings.more_targets.erase(settings.more_targets.begin());  // the label
    }
    return TableColumns(schema, settings);
}

std::vector<bool> WiredPins(const TrainingConfiguration& config) {
    std::vector<bool> wired(config.loader_pins.pins.size(), false);
    for (size_t i = 0; i < wired.size(); ++i)
        if (const CompiledFieldPin* field = FieldAt(config, i)) wired[i] = field->role != FieldRole::Unwired;
    return wired;
}

std::vector<std::string> ColumnsNoPinReads(const TrainingConfiguration& config, const arrow::Schema& schema,
                                           const std::string& label) {
    const SetColumns set = RunSetColumns(config, schema, label);
    const std::vector<bool> wired = WiredPins(config);
    std::vector<bool> read(static_cast<size_t>(schema.num_fields()), false);
    for (size_t i = 0; i < wired.size(); ++i) {
        if (!wired[i]) continue;
        for (const int at : ColumnsOfPin(config.loader_pins.pins, i, set)) read[static_cast<size_t>(at)] = true;
    }
    std::vector<std::string> names;
    for (size_t at = 0; at < read.size(); ++at)
        if (!read[at]) names.push_back(schema.field(static_cast<int>(at))->name());
    return names;
}

TrainingConfiguration AsLossReads(const TrainingConfiguration& config, const CompiledLoss& loss) {
    TrainingConfiguration as = config;
    as.losses = {loss};
    as.loss_node_id = loss.node_id;
    as.loss_type = loss.type;
    as.loss_params = loss.params;
    as.output_size = loss.output_size;
    as.loss_extension_type_id = loss.extension_type_id;
    as.loss_extension_version = loss.extension_version;
    as.loss_extension_name = loss.extension_name;
    // The class count a graph names is its first loss's.
    if (!config.losses.empty() && loss.node_id != config.losses.front().node_id) as.preprocessing.has_onehot = false;
    as.target.required_by_objective = true;
    as.target.origin = TargetOrigin::DatasetColumn;
    as.target.value_kind = loss.continuous                    ? TargetValueKind::Continuous
                           : IsTimeToEventLossType(loss.type) ? TargetValueKind::TimeToEvent
                           : LossComparesPairs(loss.type)     ? TargetValueKind::Pairs
                                                              : TargetValueKind::Categorical;
    return as;
}

LabelReading ReadsLabel(const TrainingConfiguration& config) {
    LabelReading reading;
    const DataPin* pin = LabelPin(config);
    if (!pin) return reading;
    std::string first;
    for (const CompiledLoss& loss : config.losses) {
        if (loss.target_made_by || loss.target_part != pin->name) continue;
        TrainingConfiguration as = AsLossReads(config, loss);
        const TargetForm form = RunTargetForm(as);
        const bool classes = form == TargetForm::ClassIndex;
        if (form == TargetForm::OneHot) {
            reading.problem = LossName(loss) + " reads a row of numbers per class, which only a table's Data and Labels "
                              "give: remove the other pins, or choose Cross Entropy or Focal Loss";
        } else if (reading.as && classes != reading.classes) {
            reading.problem = first + " reads the pin '" + pin->name + "' as " + (reading.classes ? "classes" : "numbers") +
                              " and " + LossName(loss) + " as " + (classes ? "classes" : "numbers") +
                              ": give one of them a pin of its own on the Data Loader";
        }
        if (!reading.problem.empty()) return reading;
        if (!reading.as) {
            first = LossName(loss);
            reading.classes = classes;
            reading.as = std::move(as);
        } else {
            reading.as->losses.push_back(loss);
        }
    }
    return reading;
}

std::vector<int8_t> RunRowParts(const TrainingConfiguration& config, const std::shared_ptr<arrow::Table>& table,
                                const std::string& label) {
    if (table->schema()->GetFieldIndex(kSplitPartitionColumn) >= 0) {
        RequireMarksKeepGroups(config, table);
        return PartitionValues(table);
    }
    SplitPartitionOptions options = SharedSplitOptions(config, label, "Data Loader");
    const std::string unmade = "the training, validation and test split could not be prepared: ";
    if (options.group_column.empty() && options.stratified && options.stratify_column.empty() && !options.whole_classes) {
        if (label.empty())
            throw std::runtime_error(unmade + "Stratified keeps the label's shares in every part, and no label is chosen. Choose one on the "
                                              "Data Input, or turn Stratified off on the Data Split");
        // The label's shares as the loss on its pin reads it; when none does, as
        // it is stored.
        const LabelReading reading = ReadsLabel(config);
        const auto column = table->GetColumnByName(label);
        options.quantile_bins = reading.as ? UsesContinuousTargetMetrics(*reading.as) : column && arrow::is_floating(column->type()->id());
    }
    auto split = AddSplitPartitionColumn(table, options);
    if (!split.ok()) throw std::runtime_error(unmade + split.status().message());
    return PartitionValues(*split);
}

namespace {

// What a PinsBatcher of `batch_size` reads: the wired pins' readers over
// `table`, whose rows are divided by `parts` (0 Train, 1 Validation, 2 Test).
// `labels` gets the label's classes, from the Train rows; `given_labels`: a
// trained run's, in their place. Throws, saying what to do, for a pin that
// cannot be read.
PinsSource MakePinsSource(const TrainingConfiguration& config, std::shared_ptr<arrow::Table> table,
                          const std::string& label, std::vector<int8_t> parts, int batch_size,
                          std::shared_ptr<const LabelPolicy>& labels, const std::shared_ptr<const LabelPolicy>* given_labels) {
    const auto& pins = config.loader_pins.pins;
    if (const std::string problem = PinsProblem(pins); !problem.empty()) throw std::runtime_error(problem);
    const std::vector<bool> wired = WiredPins(config);
    const SetColumns set = RunSetColumns(config, *table->schema(), label);
    if (const auto problems = WiredPinProblems(pins, set, wired); !problems.empty()) throw std::runtime_error(problems.front());
    const LabelReading reading = ReadsLabel(config);
    if (!reading.problem.empty()) throw std::runtime_error(reading.problem);
    PinsSource source;
    if (reading.as && given_labels) {
        // A trained run's classes, which every label of these rows has to be one of.
        labels = *given_labels;
        if (const auto column = labels ? table->GetColumnByName(label) : nullptr) {
            LabelPass pass(labels->mode, label, labels->num_classes);
            for (const auto& chunk : column->chunks()) pass.Add(*chunk, int8_t{2});
            for (const auto& warning : pass.CheckAgainst(*labels)) spdlog::warn("Data Loader: {}", warning);
        }
    } else if (reading.as) {
        labels = TableLabelPolicy(*reading.as, table, label, parts);
        if (labels) labels = source.labels = std::make_shared<LabelPolicy>(*labels);
    }
    source.order = LoaderRowOrder(config, batch_size);
    source.normalized = config.preprocessing.has_normalization ? config.preprocessing.norm_part : std::string();
    if (labels) source.class_names = labels->AllClassNames();
    const PartReader* classes = nullptr;
    for (size_t i = 0; i < pins.size(); ++i) {
        if (!wired[i]) continue;
        PartSource part = SourceOf(config, table, set, i, reading);
        const bool is_label = pins[i].from == DataPin::From::Label;
        if (is_label && reading.as) part.classes = labels, source.label_pin = pins[i].name;
        if (pins[i].name == source.normalized)
            for (const int at : part.columns) source.column_names.push_back(table->schema()->field(at)->name());
        source.readers.push_back(MakePartReader(part));
        if (GivesOneId(*source.readers.back()) && (!classes || is_label)) classes = source.readers.back().get();
    }
    if (source.order.ReadsClasses()) {
        if (classes) source.classes_pin = classes->Pin().name;
        else source.classes = UnwiredClasses(config, table, set, wired);
    }
    std::vector<std::string> made_of;
    for (const CompiledFieldPin& field : config.fields)
        if (field.role != FieldRole::Unwired && !field.made_of.empty()) made_of.push_back(field.made_of);
    source.asked = AskedOf(config, table, set, source.readers, std::move(made_of));
    for (const CompiledFieldPin& field : config.fields) {
        if (field.role == FieldRole::Unwired || field.made_of.empty()) continue;
        std::unique_ptr<PartReader> part;
        for (const auto* of : {&source.readers, &source.asked})
            for (const auto& reader : *of)
                if (!part && reader->Pin().name == field.made_of) part = reader->MakePart(field.name);
        if (!part) throw std::runtime_error("The pin '" + field.made_of + "' gives no '" + field.name + "': compile the graph again.");
        source.readers.push_back(std::move(part));
    }
    source.table = std::move(table);
    source.check = [compiled = config](const PartReaders& readers, std::span<const int8_t> parts) {
        std::vector<const PartReader*> by_pin(compiled.loader_pins.pins.size(), nullptr);
        for (size_t i = 0; i < compiled.loader_pins.pins.size(); ++i) {
            const PartReader* reader = readers.Find(compiled.loader_pins.pins[i].name);
            if (!reader) continue;
            if (const auto refusals = PinFormatRefusals(compiled, i, reader->Format()); !refusals.empty())
                throw std::runtime_error(refusals.front().words);
            by_pin[i] = reader;
        }
        if (const auto refusals = ApartRefusals(compiled, ApartOf(by_pin, parts)); !refusals.empty())
            throw std::runtime_error(refusals.front().words);
        if (const auto refusals = AlignmentRefusals(compiled, TooFewFrames(by_pin, parts)); !refusals.empty())
            throw std::runtime_error(refusals.front().words);
        // Compile asks the same of the sounds that were read by then.
        for (const auto& [pin, sounds] : compiled.loader_pins.sounds) {
            const PartReader* reader = readers.Find(pin);
            const PartReader::TimeOfRows time = reader ? reader->Time(parts) : PartReader::TimeOfRows{};
            if (const auto refusal = RefuseShortestClip(compiled, {time.rate, time.shortest, time.longest}, "the pin '" + pin + "'", pin))
                throw std::runtime_error(refusal->message);
        }
    };
    source.parts = std::move(parts);
    return source;
}

}  // namespace

std::shared_ptr<PinsBatcher> MakePinsBatcher(const TrainingConfiguration& config, std::shared_ptr<arrow::Table> table,
                                             const std::string& label, int batch_size,
                                             std::shared_ptr<const LabelPolicy>& labels, bool whole,
                                             const std::shared_ptr<const LabelPolicy>* given_labels) {
    if (!table) throw std::runtime_error("the table '" + config.dataset_name + "' is not loaded");
    std::vector<int8_t> parts = whole ? std::vector<int8_t>(static_cast<size_t>(table->num_rows()), 0)
                                      : RunRowParts(config, table, label);
    PinsSource source = MakePinsSource(config, std::move(table), label, std::move(parts), batch_size, labels, given_labels);
    if (whole) source.parts.assign(source.parts.size(), 2);
    if (const std::string& column = config.loader.weight_column; !column.empty()) {
        std::vector<size_t> train;
        for (size_t row = 0; row < source.parts.size(); ++row)
            if (source.parts[row] == 0) train.push_back(row);
        source.weights = TableRowWeights(*source.table, column, train);
    }
    auto batcher = std::make_shared<PinsBatcher>(std::move(source));
    batcher->SetRoleTransform(BuildRoleTransform(config, labels));
    return batcher;
}

std::shared_ptr<const PinFormats> PinFormatsOf(const TrainingConfiguration& config,
                                               const std::shared_ptr<arrow::Table>& table, const std::string& label) {
    const auto& policy = config.dataset_roles.policy;
    std::string key = std::to_string(reinterpret_cast<uintptr_t>(table.get())) + "\n" + PinsText(config.loader_pins.pins) + "\n" +
                      ColumnTypesText(config.loader_pins.column_types) + "\n" + label + "\n" +
                      std::to_string(TypesOfData::Instance().Generation()) + "\n" + std::to_string(config.train_ratio) + " " +
                      std::to_string(config.val_ratio) + " " + std::to_string(config.test_ratio) + " " + std::to_string(config.split_seed) +
                      (config.stratified ? " by label" : "") + (policy.shuffle ? " mixed" : "") + (policy.whole_classes ? " apart" : "") +
                      "\n" + config.target.event_column + "\n" + config.loader_pins.folder + "\n";
    for (const auto& [name, steps] : config.loader_pins.pictures) {
        const image::ImageShape one = steps.Shape();
        key += name + " " + weight_match::ShapeText({one.height, one.width, one.channels}) + "\n";
    }
    const std::vector<bool> wired = WiredPins(config);
    for (const bool one : wired) key += one ? '1' : '0';
    for (const std::string& column : config.excluded_feature_columns) key += "\n" + column;
    key += "\n" + ColumnReadingText(config.loader_pins.readings) + "\n" + config.dataset_roles.policy.group_column;
    if (!config.loader_pins.sounds.empty()) key += "\n" + std::to_string(FilesReadSoFar());  // what is known of them
    for (const auto& [name, steps] : config.loader_pins.sounds)
        key += "\n" + name + " " + AudioFeatureText(steps.features) + (steps.features.has_augmentation ? " changed" : "") +
               (steps.features.voice_activity ? " trimmed" : "") + (steps.features.pitch ? " measured" : "");
    for (const CompiledLoss& loss : config.losses) key += "\n" + std::to_string(static_cast<int>(loss.type)) + " " + loss.extension_type_id + (loss.continuous ? " numbers " : " ") + loss.target_part;

    struct Kept {
        std::string key;
        std::weak_ptr<arrow::Table> table;
        std::shared_ptr<const PinFormats> formats;
    };
    constexpr size_t kMost = 8;
    static std::mutex mutex;
    static std::list<Kept> kept;  // the last asked for first
    {
        std::lock_guard<std::mutex> lock(mutex);
        kept.remove_if([](const Kept& one) { return one.table.expired(); });
        for (auto one = kept.begin(); one != kept.end(); ++one) {
            if (one->key != key) continue;
            kept.splice(kept.begin(), kept, one);
            return kept.front().formats;
        }
    }

    auto formats = std::make_shared<PinFormats>();
    formats->pins.resize(wired.size());
    formats->times.resize(wired.size());
    try {
        TrainingConfiguration as = config.losses.empty() ? config : AsLossReads(config, config.losses.front());
        as.losses = config.losses;
        const SetColumns set = RunSetColumns(config, *table->schema(), label);
        std::vector<size_t> at;
        std::vector<std::unique_ptr<PartReader>> readers;
        for (size_t i = 0; i < wired.size(); ++i) {
            if (!wired[i] || config.loader_pins.pins[i].from == DataPin::From::Label) continue;
            readers.push_back(MakePartReader(SourceOf(config, table, set, i, {})));
            at.push_back(i);
        }
        std::vector<const PartReader*> read;
        for (const auto& reader : readers) read.push_back(reader.get());
        // A pitch is measured on a pin that nothing else may read.
        std::vector<std::string> measured;
        for (const auto& [name, steps] : config.loader_pins.sounds)
            if (steps.features.pitch) measured.push_back(name);
        auto asked = AskedOf(config, table, set, readers, std::move(measured));
        PartReaders all(std::move(readers), static_cast<size_t>(table->num_rows()), std::move(asked));
        PartPreparation preparation;
        preparation.format_only = true;  // no value is kept, and no picture or sound read, to compile a graph
        std::vector<int8_t> parts = RunRowParts(as, table, label);
        preparation.parts = parts;
        if (!read.empty()) all.Prepare(preparation);
        std::string why;  // the run's log says it
        TakeOutRowsNotRead(all, parts, why);
        std::vector<std::string> names;
        for (const PartReader* reader : read) names.push_back(reader->Pin().name);
        RefuseRowsWithoutSteps(all, names, parts);
        for (const int8_t part : parts)
            if (part >= 0 && part <= 2) ++formats->rows[static_cast<size_t>(part)];
        const auto unread = [&all](const DataPin& pin) { return std::find(all.Unread().begin(), all.Unread().end(), pin.name) != all.Unread().end(); };
        for (size_t i = 0; i < wired.size(); ++i)
            if (unread(config.loader_pins.pins[i])) formats->unread.push_back(i);
        std::vector<const PartReader*> by_pin(wired.size(), nullptr);
        for (size_t i = 0; i < read.size(); ++i) {
            if (unread(read[i]->Pin())) continue;
            by_pin[at[i]] = read[i];
            formats->pins[at[i]] = read[i]->Format();
        }
        formats->apart = ApartOf(by_pin, parts);
        formats->too_few = TooFewFrames(by_pin, parts);
        for (size_t i = 0; i < wired.size(); ++i)
            if (const PartReader* reader = all.Find(config.loader_pins.pins[i].name)) formats->times[i] = reader->Time(parts);
        for (size_t i = 0; i < read.size(); ++i)
            if (const std::span<const uint32_t> items = unread(read[i]->Pin()) ? std::span<const uint32_t>() : read[i]->Items(); !items.empty()) formats->shared.push_back(SharedBetweenParts(at[i], items, parts));
    } catch (const MissingValuesError& e) {
        // Nothing is known of the rows. Train offers to fill numbers and to drop
        // the rows without a target; of other cells only this tells.
        formats->pins.assign(wired.size(), std::nullopt);
        const std::vector<std::string> targets = TrainingTargetColumns(config, label);
        const bool offered = std::all_of(e.Columns().begin(), e.Columns().end(), [&](const MissingColumn& column) {
            const auto field = table->schema()->GetFieldByName(column.name);
            return column.label || (field && IsNumericBatchFeatureType(field->type())) || std::find(targets.begin(), targets.end(), column.name) != targets.end();
        });
        if (!offered) formats->problem = e.what();
    } catch (const std::exception& e) {
        formats->pins.assign(wired.size(), std::nullopt);
        formats->problem = e.what();
    }
    std::lock_guard<std::mutex> lock(mutex);
    kept.push_front({std::move(key), table, formats});
    if (kept.size() > kMost) kept.pop_back();
    return formats;
}

std::vector<size_t> RowShape(const PartFormat& format) {
    std::vector<size_t> shape;
    if (format.steps) shape.push_back(format.longest);
    shape.insert(shape.end(), format.row.begin(), format.row.end());
    return shape;
}

bool StepsOfTheSet(const DataPin& pin) {
    const auto type = TypesOfData::Instance().Find(pin.type);
    const ShorterRows* shorter = type ? type->FindShorterRows(pin.shorter_rows) : nullptr;
    return shorter && shorter->longest_of_set;
}

std::vector<PinRefusal> PinFormatRefusals(const TrainingConfiguration& config, size_t pin, const PartFormat& format) {
    std::vector<PinRefusal> refusals;
    const CompiledFieldPin* field = FieldAt(config, pin);
    if (!field || field->role == FieldRole::Unwired) return refusals;
    const DataPin& of = config.loader_pins.pins[pin];
    const std::string quoted = "Pin '" + of.name + "'";
    const bool fixed = !format.steps || StepsOfTheSet(of);
    const std::vector<size_t> row = RowShape(format);
    if (fixed && of.from != DataPin::From::Label && !row.empty() && row != field->sample_shape) {
        PinRefusal refusal;
        refusal.words = quoted + " gives " + weight_match::ShapeText(row) + " a row, and the model was compiled " +
                        (field->sample_shape.empty() ? "before that was known: the steps before the Data Split make it. Run the "
                                                       "pipeline once, then compile again."
                                                     : "for " + weight_match::ShapeText(field->sample_shape) +
                                                           ": the data has changed since. Compile the graph again.");
        refusals.push_back(std::move(refusal));
        return refusals;
    }
    // An Embedding the ids reach needs a row for each.
    if (format.ids > 0 && field->role == FieldRole::Input) {
        for (const CompiledGraphEdge& edge : config.graph_plan.edges) {
            if (edge.from_pin_id != field->pin_id) continue;
            const auto layer = std::find_if(config.layers.begin(), config.layers.end(),
                                            [&edge](const CompiledLayer& l) { return l.node_id == edge.to_node_id; });
            if (layer == config.layers.end() || layer->type != gui::NodeType::Embedding) continue;
            size_t rows = 10000;  // the model builder's default
            if (const auto it = layer->parameters.find("num_embeddings"); it != layer->parameters.end()) {
                try {
                    rows = static_cast<size_t>(std::max(0LL, std::stoll(it->second)));
                } catch (const std::exception&) {
                }
            }
            if (rows >= format.ids) continue;
            refusals.push_back({"'" + layer->name + "' has " + std::to_string(rows) + " rows (num_embeddings), and the pin '" + of.name +
                                    "' gives " + std::to_string(format.ids) + " different ids: set num_embeddings to at least " +
                                    std::to_string(format.ids),
                                layer->node_id, layer->name});
        }
    }
    // What each loss reads from it, against what the model gives that loss. One
    // that compares pairs asks it only which rows are the same.
    for (const CompiledLoss& loss : config.losses) {
        if (loss.target_made_by || loss.target_part != of.name || loss.output_size == 0 || (format.steps && loss.target_padded) || LossComparesPairs(loss.type)) continue;
        if (format.steps && !format.OneLength()) {
            refusals.push_back({LossName(loss) + " was compiled for lists of one length, and the pin '" + of.name + "' now gives " +
                                    std::to_string(format.shortest) + " to " + std::to_string(format.longest) + " numbers a row: compile the graph again.",
                                loss.node_id, loss.label});
            continue;
        }
        if (UsesClassIndexTargets(loss.type) && format.ids > loss.output_size && of.from != DataPin::From::Label) {
            refusals.push_back({LossName(loss) + " learns the " + std::to_string(format.ids) + " values of the pin '" + of.name +
                                    "', and the model gives " + std::to_string(loss.output_size) + " numbers for them: set the last layer's units to " +
                                    std::to_string(format.ids),
                                loss.node_id, loss.label});
        } else if (format.dtype == DataType::Float32 && !row.empty() && row.size() < 3 && row.back() != loss.output_size && !UsesClassIndexTargets(loss.type)) {
            const std::string width = std::to_string(row.back());
            refusals.push_back({LossName(loss) + " compares the model's " + std::to_string(loss.output_size) + " numbers a row with the " + width +
                                    " of the pin '" + of.name + "': set the last layer's units to " + width,
                                loss.node_id, loss.label});
        }
    }
    return refusals;
}

std::vector<PinRefusal> ApartRefusals(const TrainingConfiguration& config, const std::vector<PinFormats::Apart>& apart) {
    std::vector<PinRefusal> refusals;
    if (apart.empty()) return refusals;
    for (const ReadTogether& pair : PinsReadTogether(config)) {
        const auto found = std::find_if(apart.begin(), apart.end(), [&](const PinFormats::Apart& a) {
            return a.first == pair.first && a.second == pair.second;
        });
        if (found == apart.end()) continue;
        const std::string first = "'" + config.fields[pair.first].name + "'", second = "'" + config.fields[pair.second].name + "'";
        std::string words = pair.reader + " reads the pins " + first + " and " + second + " step by step beside each other, and ";
        if (found->steps[0] == found->steps[1])
            words += "their shorter rows are filled up differently: choose the same Shorter rows for both.";
        else
            words += "row " + std::to_string(found->row) + " has " + std::to_string(found->steps[0]) + " steps in " + first + " and " +
                     std::to_string(found->steps[1]) + " in " + second + ": every row needs as many in the one as in the other.";
        refusals.push_back({std::move(words), -1, {}});
    }
    return refusals;
}

std::vector<PinRefusal> AlignmentRefusals(const TrainingConfiguration& config, const std::vector<PinFormats::TooFew>& too_few) {
    std::vector<PinRefusal> refusals;
    if (too_few.empty()) return refusals;
    const CompiledFieldPin* const text = config.FieldOfType(kTextType);
    for (const CompiledLayer& layer : config.layers) {
        if (layer.type != gui::NodeType::MonotonicAlignment) continue;
        const CompiledFieldPin* const sound = config.AlignedSound(layer);
        for (const PinFormats::TooFew& row : too_few) {
            if (FieldAt(config, row.text) != text || FieldAt(config, row.sound) != sound) continue;
            refusals.push_back({"row " + std::to_string(row.row) + (row.file.empty() ? "" : " ('" + row.file + "')") + " has " +
                                    std::to_string(row.characters) + " characters and " + std::to_string(row.frames) + " Mel frames, and '" + layer.name +
                                    "' gives every character at least one frame, so a recording needs at least as many frames as characters. Use a "
                                    "smaller hop length on the Mel node, or leave the row out.",
                                layer.node_id, layer.name});
        }
    }
    return refusals;
}

}  // namespace cyxwiz
