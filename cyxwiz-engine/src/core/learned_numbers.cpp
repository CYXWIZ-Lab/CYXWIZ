#include "learned_numbers.h"

#include "executable_model.h"
#include "graph_compiler.h"
#include "matching_pairs.h"
#include "run_measure.h"

#include <cyxwiz/layers/paired_embeddings.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace cyxwiz {

std::vector<LearnedNumber> LearnedNumbersOf(IExecutableModel& model) {
    std::vector<LearnedNumber> out;
    for (size_t i = 0; i < model.LayerCount(); ++i) {
        auto* pairs = dynamic_cast<PairedEmbeddings*>(model.LayerModule(i));
        if (!pairs) continue;
        const auto parameters = pairs->GetParameters();
        const auto one = [&parameters](const char* name) { return parameters.at(name).AtAs<float>(0); };
        LearnedNumber scale;
        scale.key = "scale";
        scale.name = "Scale";
        scale.about = "The scale the Paired Embeddings learns: how far apart the scores of a right and a wrong partner "
                      "are. It grows as the model gets sure of its answers, and is held at " +
                      std::to_string(static_cast<int>(PairedEmbeddings::kMostScale)) + ".";
        scale.history.push_back(std::exp(one("log_scale")));
        out.push_back(std::move(scale));
        if (pairs->Form() == MatchingPairsForm::Sigmoid) {
            LearnedNumber bias;
            bias.key = "bias";
            bias.name = "Bias";
            bias.about = "The bias the Paired Embeddings learns, added to every score of its Sigmoid form: far below 0, "
                         "two rows are not partners until their score says so.";
            bias.decimals = 2;
            bias.history.push_back(one("bias"));
            out.push_back(std::move(bias));
        }
        break;
    }
    return out;
}

std::string LearnedText(const LearnedNumber& number, double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.*f", number.decimals, value);
    return text;
}

std::string LearnedStartText(double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.3g", value);
    return text;
}

void AddLearnedFigures(IExecutableModel& model, const TrainingConfiguration& config, RunMeasureValue& value) {
    const std::vector<LearnedNumber> learned = LearnedNumbersOf(model);
    if (learned.empty()) return;
    PairedEmbeddingsSettings start;
    const auto layer = std::find_if(config.layers.begin(), config.layers.end(), [](const CompiledLayer& l) {
        return l.type == gui::NodeType::PairedEmbeddings;
    });
    const bool known = layer != config.layers.end() && ReadPairedEmbeddings(layer->parameters, start).empty();
    for (const LearnedNumber& number : learned) {
        RunMeasureFigure figure;
        figure.key = number.key;
        figure.value = number.history.front();
        figure.name = number.name;
        figure.text = LearnedText(number, figure.value);
        if (known)
            figure.detail = number.key == "bias" ? "Start bias " + LearnedStartText(start.start_bias)
                                                 : "Start scale " + LearnedStartText(start.start_scale);
        value.figures.push_back(std::move(figure));
    }
}

}  // namespace cyxwiz
