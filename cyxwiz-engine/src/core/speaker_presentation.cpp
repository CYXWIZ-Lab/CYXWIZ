#include "speaker_presentation.h"

#include "class_part_counts.h"
#include "graph_label_column.h"
#include "speaker_layers.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace cyxwiz::speaker_view {

namespace {

using audio_input_view::Row;

// Recordings: the classes are people. No compile yet: not known, classes.
bool OverPeople(const TrainingConfiguration* compiled) { return compiled && OverRecordings(*compiled); }

const CompiledLayer* LayerOf(const ::gui::MLNode& node, const TrainingConfiguration* compiled) {
    if (compiled)
        for (const CompiledLayer& layer : compiled->layers)
            if (layer.node_id == node.id) return &layer;
    return nullptr;
}

std::string Plain(float value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%g", value);
    return text;
}

void CosineDenseNotes(const ::gui::MLNode& node, const TrainingConfiguration* compiled, std::vector<SettingsNote>& notes) {
    CosineDenseSettings settings;
    try {
        settings = ResolveCosineDense(node.parameters);
    } catch (const std::invalid_argument&) {
        return;  // the setting's own row says it
    }
    if (!settings.counted) return;
    const CompiledLayer* layer = LayerOf(node, compiled);
    if (layer && layer->units > 0) {
        notes.push_back({kCosineClassesParameter, std::to_string(layer->units) + " now, from the Data Split."});
    } else if (compiled && compiled->class_parts && !compiled->class_parts->known) {
        notes.push_back({kCosineClassesParameter, "Not counted yet: " + compiled->class_parts->reason + "."});
    }
}

void DataSplitNotes(const ::gui::MLNode& node, const TrainingConfiguration* compiled, std::vector<SettingsNote>& notes) {
    const bool of_this = compiled && compiled->data_split_node_id == node.id;
    if (of_this && DeclaredColumn(node, kSplitGroupColumnParameter).empty())
        if (const std::string& group = compiled->dataset_roles.policy.group_column; !group.empty())
            notes.push_back({kSplitGroupColumnParameter, "The Data Input keeps the rows of each '" + group + "' together, so Stratified does not apply."});
    if (!SplitsWholeClasses(node.parameters)) return;
    const bool this_split = of_this && compiled->class_parts;
    if (this_split && compiled->class_parts->known)
        notes.push_back({kSplitPartsOfParameter, WholeClassPartsText(*compiled->class_parts)});
    else if (this_split)
        notes.push_back({kSplitPartsOfParameter, "The classes of each part are not known yet: " +
                                                     compiled->class_parts->reason + "."});
    notes.push_back({kSplitPartsOfParameter,
                     "Loss and accuracy need the Train classes, so Validation and Test are judged by the equal error "
                     "rate of a Pair Metrics node."});
}

void MarginNotes(const ::gui::MLNode& node, const TrainingConfiguration* compiled, std::vector<SettingsNote>& notes) {
    AngularMarginSettings settings;
    try {
        settings = ResolveAngularMargin(node.parameters);
    } catch (const std::invalid_argument&) {
        return;
    }
    if (settings.margin == 0.0f) {
        notes.push_back({kMarginGrowParameter, "No margin: this is Cross Entropy on the cosines."});
        return;
    }
    const long degrees = std::lround(settings.margin * 57.29577951f);
    notes.push_back({kMarginGrowParameter,
                     "The right class must win by " + Plain(settings.margin) + " (" + std::to_string(degrees) +
                         (degrees == 1 ? " degree" : " degrees") + "), not just win. " +
                         (OverPeople(compiled)
                              ? "This pulls one person's recordings together and pushes people apart."
                              : "This pulls the rows of one class together and pushes the classes apart.")});
}

void PairMetricsNotes(const ::gui::MLNode& node, const TrainingConfiguration* compiled, std::vector<SettingsNote>& notes) {
    const ClassWords words = ClassWordsFor(OverPeople(compiled));
    if (!ComparesEveryPair(node.parameters)) {
        notes.push_back({"threshold", std::string("Needs a threshold typed by hand, and compares only ") + words.items +
                                          " that fall in one batch."});
        return;
    }
    const std::string many = words.many, one = words.one;
    notes.push_back({kCompareParameter, "Gives the equal error rate: the threshold where the model mistakes two " + many +
                                            " for one as often as it takes one " + one +
                                            " for two. No threshold to type."});
    notes.push_back({kCompareParameter,
                     std::string("Up to 4096 ") + words.items + ", about 8 million pairs."});
}

}  // namespace

std::string EmbeddingLayerText(const TrainingConfiguration& compiled) {
    const std::string size = std::to_string(compiled.embedding_size);
    if (compiled.embedding_size == 0 || compiled.embedding_layer.find(size) != std::string::npos)
        return compiled.embedding_layer;
    return compiled.embedding_layer + " " + size;
}

std::vector<SettingsNote> SettingsNotes(const ::gui::MLNode& node, const TrainingConfiguration* compiled) {
    std::vector<SettingsNote> notes;
    switch (node.type) {
        case ::gui::NodeType::CosineDense: CosineDenseNotes(node, compiled, notes); break;
        case ::gui::NodeType::DataSplit: DataSplitNotes(node, compiled, notes); break;
        case ::gui::NodeType::AngularMarginLoss: MarginNotes(node, compiled, notes); break;
        case ::gui::NodeType::PairMetrics: PairMetricsNotes(node, compiled, notes); break;
        default: break;
    }
    return notes;
}

std::vector<Row> WhatItDoes(const ::gui::MLNode& node, const TrainingConfiguration* compiled) {
    const bool recordings = OverPeople(compiled);
    const CompiledLayer* layer = LayerOf(node, compiled);
    if (node.type == ::gui::NodeType::AttentivePool) {
        std::string gives = "Twice the channels";
        if (layer && layer->input_shape.size() == 2 && layer->output_shape.size() == 1)
            gives += ": " + std::to_string(layer->input_shape[1]) + " in, " + std::to_string(layer->output_shape[0]) + " out";
        return {{"Computes", std::string("The mean and the spread of each channel over time, where the model learns which "
                                         "moments count") + (recordings ? ": a clear vowel more than a breath." : ".")},
                {"Length", recordings ? "Only a clip's own steps, not its padding." : "Only a row's own steps, not its padding."},
                {"Gives", gives + "."}};
    }
    if (node.type == ::gui::NodeType::CosineDense) {
        const std::string input = layer && layer->input_shape.size() == 1
                                      ? "the " + std::to_string(layer->input_shape[0]) + " numbers"
                                      : std::string("the numbers before it");
        return {{"Computes", "How well the direction of " + input + " fits each class, from -1 to 1, times the scale. " +
                                 (recordings ? "How loud or long the voice is does not count."
                                             : "How large the numbers are does not count.")},
                {"Used", std::string("In training. Comparing ") + (recordings ? "voices" : "rows") +
                             " uses the numbers before it."}};
    }
    if (node.type == ::gui::NodeType::AngularMarginLoss)
        return {{"Before it", "A Cosine Dense, which also gives the scale."},
                {"Growing", std::string("A new model learns the ") + ClassWordsFor(recordings).many +
                                " first, then the margin. Validation always uses the full margin."}};
    if (node.type == ::gui::NodeType::PairMetrics) {
        std::vector<Row> rows;
        if (compiled && compiled->pair_metrics && compiled->pair_metrics_node_id == node.id)
            rows.push_back({"Embeddings", EmbeddingLayerText(*compiled) +
                                              (compiled->embedding_node_id >= 0 ? ", a layer in the middle of the graph."
                                                                                : ", the model's output.")});
        rows.push_back({"Reports", ComparesEveryPair(node.parameters)
                                       ? "Equal error rate, its threshold, detection cost (P 0.01)."
                                       : std::string("Pair accuracy at the typed threshold, and the mean ") +
                                             (ComparesByCosine(node.parameters) ? "cosine" : "distance") +
                                             " of the same-class and of the other pairs."});
        return rows;
    }
    return {};
}

}  // namespace cyxwiz::speaker_view
