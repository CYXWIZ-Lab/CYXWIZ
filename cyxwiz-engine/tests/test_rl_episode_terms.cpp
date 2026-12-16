// The episode term log: each reward term summed per copy over an episode, the
// last episodes kept, endings counted (TOFIX257 A2). No device, no plugin.

#include "core/rl/episode_terms.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace cyxwiz;

int failures = 0;
void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

bool Near(float got, double expected) { return std::abs(static_cast<double>(got) - expected) < 1e-6; }

plugin::PluginEnvironmentInfo Info(const std::vector<std::string>& terms, std::vector<std::string> endings) {
    plugin::PluginEnvironmentInfo info;
    for (const auto& name : terms) info.reward_terms.push_back({name, name + "'s note"});
    info.endings = std::move(endings);
    return info;
}

// One step of two copies: each copy's two term parts, how it ended (0 goes on, 1 terminated, 2 cut) and by what
void Step(rl::EpisodeTermLog& log, float a0, float b0, int end0, int by0, float a1, float b1, int end1, int by1) {
    float* terms = log.RewardTermsBuffer();
    int32_t* by = log.EndedByBuffer();
    terms[0] = a0;
    terms[1] = b0;
    terms[2] = a1;
    terms[3] = b1;
    if (by) {
        by[0] = by0;
        by[1] = by1;
    }
    const uint8_t terminated[2] = {static_cast<uint8_t>(end0 == 1), static_cast<uint8_t>(end1 == 1)};
    const uint8_t truncated[2] = {static_cast<uint8_t>(end0 == 2), static_cast<uint8_t>(end1 == 2)};
    log.Step(terminated, truncated);
}

void SumsPerEpisode() {
    rl::EpisodeTermLog log(Info({"forward", "cost"}, {"fell", "too_low"}), 2);
    Check(log.RewardTermsBuffer() != nullptr && log.EndedByBuffer() != nullptr, "the log gives both buffers");
    Check(log.RewardTerms().empty() && log.Endings().empty(), "nothing before an episode ends");
    Step(log, 1.0f, -0.5f, 0, -1, 2.0f, -0.25f, 0, -1);
    Check(log.RewardTerms().empty(), "still nothing while the episodes go on");
    // Copy 0 falls after two steps: forward 1 + 3, cost -0.5 - 0.5. Copy 1 goes on.
    Step(log, 3.0f, -0.5f, 1, 0, 2.0f, -0.25f, 0, -1);
    auto parts = log.RewardTerms();
    Check(parts.size() == 2 && parts[0].name == "forward" && parts[1].name == "cost" && parts[1].note == "cost's note" &&
              Near(parts[0].per_episode, 4.0) &&
              Near(parts[1].per_episode, -1.0),
          "the first episode: each term summed over its steps");
    // Copy 1 is cut after three steps: forward 6, cost -0.75. Copy 0's new episode has one step so far.
    Step(log, 10.0f, 0.0f, 0, -1, 2.0f, -0.25f, 2, -1);
    parts = log.RewardTerms();
    Check(parts.size() == 2 && Near(parts[0].per_episode, 5.0) && Near(parts[1].per_episode, -0.875),
          "two episodes: the mean of each term, a copy's next episode starting from zero");
    auto endings = log.Endings();
    Check(endings.size() == 3 && endings[0].name == rl::kEndingTimeLimit && Near(endings[0].share, 0.5) &&
              endings[1].name == "fell" && Near(endings[1].share, 0.5) && endings[2].name == "too_low" &&
              Near(endings[2].share, 0.0),
          "endings: the time limit first, then the environment's, as shares of the episodes");
    // Copy 0 ends with no reason named, and with a reason outside the list
    Step(log, 1.0f, 0.0f, 1, -1, 0.0f, 0.0f, 0, -1);
    Step(log, 1.0f, 0.0f, 1, 7, 0.0f, 0.0f, 0, -1);
    endings = log.Endings();
    Check(endings.size() == 4 && endings[3].name == rl::kEndingUnnamed && Near(endings[3].share, 0.5) &&
              Near(endings[0].share, 0.25) && Near(endings[1].share, 0.25),
          "an ending the environment did not name is counted apart");
}

void KeepsTheLastEpisodes() {
    rl::EpisodeTermLog log(Info({"a", "b"}, {}), 2, 3);
    Check(log.EndedByBuffer() == nullptr, "no endings named: no buffer for them");
    // Copy 0 ends an episode every step with a = 1, 2, 3, 4, 5; copy 1 never ends
    for (int i = 1; i <= 5; ++i) Step(log, static_cast<float>(i), 0.0f, 2, -1, 100.0f, 0.0f, 0, -1);
    const auto parts = log.RewardTerms();
    Check(parts.size() == 2 && Near(parts[0].per_episode, 4.0), "only the last three episodes count: 3, 4 and 5");
    Check(log.Endings().empty(), "no endings are reported when the environment names none");
}

void NothingNamed() {
    rl::EpisodeTermLog log(Info({}, {}), 2);
    Check(log.RewardTermsBuffer() == nullptr && log.EndedByBuffer() == nullptr, "an environment that names nothing gets no buffers");
    const uint8_t ended[2] = {1, 1};
    log.Step(ended, ended);
    Check(log.RewardTerms().empty() && log.Endings().empty(), "and nothing is reported");
}

}  // namespace

int main() {
    SumsPerEpisode();
    KeepsTheLastEpisodes();
    NothingNamed();
    if (failures == 0) std::printf("test_rl_episode_terms: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
