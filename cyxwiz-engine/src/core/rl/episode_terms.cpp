#include "episode_terms.h"

#include <algorithm>

namespace cyxwiz::rl {

EpisodeTermLog::EpisodeTermLog(const plugin::PluginEnvironmentInfo& info, size_t copies, size_t window)
    : terms_(info.reward_terms),
      endings_(info.endings),
      copies_(copies),
      window_(window),
      step_terms_(copies * info.reward_terms.size(), 0.0f),
      step_ended_by_(info.endings.empty() ? 0 : copies, -1),
      running_(copies * info.reward_terms.size(), 0.0) {}

void EpisodeTermLog::Step(const uint8_t* terminated, const uint8_t* truncated) {
    if (terms_.empty() && endings_.empty()) return;
    const size_t terms = terms_.size();
    for (size_t i = 0; i < copies_; ++i) {
        for (size_t t = 0; t < terms; ++t) running_[i * terms + t] += step_terms_[i * terms + t];
        if (!terminated[i] && !truncated[i]) continue;
        Episode episode;
        episode.terms.resize(terms);
        for (size_t t = 0; t < terms; ++t) {
            episode.terms[t] = static_cast<float>(running_[i * terms + t]);
            running_[i * terms + t] = 0.0;
        }
        if (terminated[i]) {
            // A reason outside the environment's list counts as unnamed
            const int32_t by = endings_.empty() ? -1 : step_ended_by_[i];
            const bool named = by >= 0 && static_cast<size_t>(by) < endings_.size();
            episode.ending = named ? 1 + static_cast<int>(by) : 1 + static_cast<int>(endings_.size());
        }
        recent_.push_back(std::move(episode));
        if (recent_.size() > window_) recent_.pop_front();
    }
}

bool EpisodeTermLog::Restore(std::deque<Episode> recent, const std::vector<double>& running) {
    if (recent.size() > window_ || (!running.empty() && running.size() != running_.size())) return false;
    for (const auto& episode : recent)
        if (episode.terms.size() != terms_.size() || episode.ending < 0 ||
            episode.ending > 1 + static_cast<int>(endings_.size()))
            return false;
    recent_ = std::move(recent);
    if (!running.empty()) running_ = running;
    return true;
}

std::vector<RewardTermPart> EpisodeTermLog::RewardTerms() const {
    std::vector<RewardTermPart> parts;
    if (terms_.empty() || recent_.empty()) return parts;
    parts.reserve(terms_.size());
    for (size_t t = 0; t < terms_.size(); ++t) {
        double sum = 0.0;
        for (const auto& episode : recent_) sum += episode.terms[t];
        parts.push_back({terms_[t].name, terms_[t].note, static_cast<float>(sum / static_cast<double>(recent_.size()))});
    }
    return parts;
}

std::vector<EpisodeEnding> EpisodeTermLog::Endings() const {
    std::vector<EpisodeEnding> shares;
    if (endings_.empty() || recent_.empty()) return shares;
    std::vector<size_t> counts(endings_.size() + 2, 0);
    for (const auto& episode : recent_) ++counts[static_cast<size_t>(episode.ending)];
    const auto share = [this](size_t count) {
        return static_cast<float>(static_cast<double>(count) / static_cast<double>(recent_.size()));
    };
    shares.reserve(counts.size());
    shares.push_back({kEndingTimeLimit, share(counts[0])});
    for (size_t e = 0; e < endings_.size(); ++e) shares.push_back({endings_[e], share(counts[1 + e])});
    if (counts.back() > 0) shares.push_back({kEndingUnnamed, share(counts.back())});
    return shares;
}

}  // namespace cyxwiz::rl
