#pragma once

// An evaluation (policy_evaluation.h) written down: what was played, on which
// settings and seeds, and every episode, so it can be read elsewhere and run
// again. GUI-free; the Evaluate tab writes it, and Python can too.

#include "policy_evaluation.h"

#include <map>
#include <string>
#include <vector>

namespace cyxwiz::rl {

// Where a player came from; empty for a baseline or a policy that is not saved
struct EvaluationSource {
    std::string file;    // the .cyxmodel's name, without its folder
    std::string sha256;  // of its bytes when it was evaluated
};

struct EvaluationRecord {
    EvaluationSpec spec;
    std::vector<EvaluationSource> sources;  // by player; may be shorter
    std::vector<std::string> goals;         // the endings that mean success
    bool complete = true;                   // false: stopped, or failed
    std::vector<std::vector<EvaluatedCondition>> results;  // EvaluationOutcome::results
};

// "seen_in_training", "held_out", "not_said"
const char* EvaluationUseKey(EvaluationUse use);
// The whole record as JSON
std::string EvaluationJson(const EvaluationRecord& record);
// A row an episode: condition, use, seed, start, player, return, steps, how it ended
std::string EvaluationCsv(const EvaluationRecord& record);

}  // namespace cyxwiz::rl
