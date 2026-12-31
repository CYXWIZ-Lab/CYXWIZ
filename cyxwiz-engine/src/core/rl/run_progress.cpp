#include "policy_parts.h"
#include "run_progress.h"

#include <spdlog/spdlog.h>

#include <algorithm>

namespace cyxwiz::rl {

bool ImportOptimizerStates(const std::vector<std::pair<const char*, Optimizer*>>& optimizers,
                           const std::map<std::string, OptimizerState>& states, std::string& error) {
    for (const auto& [name, optimizer] : optimizers) {
        const auto saved = states.find(name);
        if (saved == states.end()) {
            error = std::string("the saved run has no ") + name + " optimizer";
            return false;
        }
        if (!optimizer->ImportState(saved->second, error)) return false;
    }
    return true;
}

std::optional<CopiesProgress> NoteCopies(const TrainingEnvironment& environment, const VecNormalize& normalizer,
                                         const EpisodeTermLog& terms, LoopCopies& loop, const char* learner) {
    if (!environment.save || !environment.restore || loop.save_failed) return std::nullopt;
    CopiesProgress now;
    std::string error;
    if (!environment.save(now.environment, error)) {
        loop.save_failed = true;
        spdlog::warn("{}: {} did not save its copies ({}); it is not asked again in this run, and a run that goes "
                     "on from it starts new episodes",
                     learner, environment.info.id, error);
        return std::nullopt;
    }
    now.observations = loop.observations;
    if (loop.raw_observations) now.raw_observations = *loop.raw_observations;
    now.episode_returns = loop.episode_returns;
    now.episode_lengths = loop.episode_lengths;
    now.discounted_returns = normalizer.Returns();
    now.term_sums = terms.Running();
    return now;
}

bool ContinueCopies(const TrainingEnvironment& environment, const RunProgress& progress, SplitMix64& random,
                    VecNormalize& normalizer, EpisodeTermLog& terms, const LoopCopies& loop, std::string& error) {
    bool same_copies = progress.copies.has_value() && environment.restore;
    if (same_copies) {
        const CopiesProgress& saved = *progress.copies;
        if (saved.observations.size() != loop.observations.size() ||
            (loop.raw_observations && saved.raw_observations.size() != loop.raw_observations->size()) ||
            saved.episode_returns.size() != loop.episode_returns.size() ||
            saved.episode_lengths.size() != loop.episode_lengths.size()) {
            error = "the saved run's copies are not of this environment";
            return false;
        }
        // An environment that says no (another version of its plugin wrote them) costs the run the episodes
        // its copies were in, and nothing else
        std::string why;
        if (!environment.restore(saved.environment, why)) {
            spdlog::warn("{} did not take its copies back ({}); they start new episodes", environment.info.id, why);
            same_copies = false;
        }
    }
    static const std::vector<double> none;
    if (!terms.Restore(progress.recent_terms, same_copies ? progress.copies->term_sums : none) ||
        !normalizer.RestoreReturns(progress.return_stats, same_copies ? progress.copies->discounted_returns : none)) {
        error = "the saved run's episodes are not of this environment";
        return false;
    }
    if (!same_copies) {
        if (!environment.reset(random.Next(), loop.observations.data(), error)) return false;
        if (loop.raw_observations) *loop.raw_observations = loop.observations;
        normalizer.Reset(loop.observations.data());
        return true;
    }
    const CopiesProgress& saved = *progress.copies;
    loop.observations = saved.observations;
    if (loop.raw_observations) *loop.raw_observations = saved.raw_observations;
    loop.episode_returns = saved.episode_returns;
    loop.episode_lengths = saved.episode_lengths;
    return true;
}

}  // namespace cyxwiz::rl
