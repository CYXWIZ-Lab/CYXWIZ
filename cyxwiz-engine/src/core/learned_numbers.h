#pragma once

// Single numbers a model learns that say by themselves how its training goes
// (TOFIX222): the scale of a Paired Embeddings, how far apart it puts the scores
// of a right and a wrong partner, and the bias of its Sigmoid form. The Dashboard
// shows them each epoch, Run Test once, a checkpoint keeps their history.

#include <string>
#include <vector>

namespace cyxwiz {

class IExecutableModel;
struct RunMeasureValue;
struct TrainingConfiguration;

struct LearnedNumber {
    std::string key;    // a checkpoint's: "scale"
    std::string name;   // "Scale"
    std::string about;  // what it does, for a hover
    int decimals = 1;
    // Before the first epoch, then after each epoch.
    std::vector<float> history;
};

// The model's, each with its value now as the first of its history; empty for a
// model without a Paired Embeddings.
std::vector<LearnedNumber> LearnedNumbersOf(IExecutableModel& model);

// "25.6"; where it started: "14.3", "-10".
std::string LearnedText(const LearnedNumber& number, double value);
std::string LearnedStartText(double value);

// The model's learned numbers as figures of a pass, beside where the graph's
// node starts them ("Scale", "25.6", "Start scale 14.3").
void AddLearnedFigures(IExecutableModel& model, const TrainingConfiguration& config, RunMeasureValue& value);

}  // namespace cyxwiz
