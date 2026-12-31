#include "rl_playback_presentation.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace cyxwiz::rl_playback {

namespace {

constexpr const char* kBuiltinProvider = "cyxwiz.builtin:";

std::string Thousands(int64_t n) {
    std::string digits = std::to_string(n < 0 ? -n : n);
    for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<size_t>(i), ",");
    return n < 0 ? "-" + digits : digits;
}

std::string Number(double v, const char* format) {
    char text[64];
    std::snprintf(text, sizeof(text), format, v);
    return text;
}

bool StartsWith(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

}  // namespace

namespace {
// "2nd", "3rd", "11th"
std::string Ordinal(int n) {
    const int last_two = n % 100, last = n % 10;
    const char* suffix = last_two >= 11 && last_two <= 13 ? "th"
                         : last == 1                      ? "st"
                         : last == 2                      ? "nd"
                         : last == 3                      ? "rd"
                                                          : "th";
    return std::to_string(n) + suffix;
}

// Decimal, as device memory is sold
std::string Megabytes(double bytes) {
    const double mb = bytes / 1e6;
    if (mb >= 1000.0) return Number(mb / 1000.0, "%.1f") + " GB";
    return Number(std::max(1.0, std::round(mb)), "%.0f") + " MB";
}
}  // namespace

std::string OffPolicyProgress(int64_t steps, int64_t total, int64_t updates, int64_t learning_starts,
                              int policy_delay) {
    std::string text = Thousands(steps) + " of " + Thousands(total) + " steps";
    if (updates > 0) text += " \xC2\xB7 " + Thousands(updates) + (updates == 1 ? " update" : " updates");
    if (updates > 0 && policy_delay > 1)
        text += " \xC2\xB7 the policy every " + Ordinal(policy_delay) + " (" + Thousands(updates / policy_delay) + ")";
    if (learning_starts > 0)
        text += steps > learning_starts ? " \xC2\xB7 learning started at " + Thousands(learning_starts) +
                                              " (random steps before)"
                                        : " \xC2\xB7 random actions until " + Thousands(learning_starts);
    return text;
}

CardText ReplayBufferCard(int64_t size, int64_t capacity, uint64_t bytes, const std::string& place) {
    CardText card;
    if (capacity <= 0) {
        card.value = "-";
        return card;
    }
    const double fraction = std::clamp(static_cast<double>(size) / static_cast<double>(capacity), 0.0, 1.0);
    // Full only when full; a few rows are not 0 %
    const double percent = std::round(100.0 * fraction);
    card.value = size >= capacity ? "100 %"
                 : size > 0 && percent < 1.0 ? "<1 %"
                                             : Number(std::min(99.0, percent), "%.0f") + " %";
    card.detail = Thousands(size) + " of " + Thousands(capacity) + " \xC2\xB7 " +
                  Megabytes(fraction * static_cast<double>(bytes)) + " of " + Megabytes(static_cast<double>(bytes)) +
                  " on " + (place.empty() ? std::string("the device") : place);
    return card;
}

CardText Td3ExplorationCard(bool noise, float noise_std, float target_policy_noise, float target_noise_clip) {
    CardText card;
    const std::string smoothing = "targets smoothed " + Number(target_policy_noise, "%g") + ", clipped at " +
                                  Number(target_noise_clip, "%g");
    card.value = noise ? Number(noise_std, "%g") : std::string("none");
    card.detail = (noise ? std::string("Gaussian noise std") : std::string("the policy's own actions")) +
                  " \xC2\xB7 " + smoothing;
    return card;
}

CardText DqnExplorationCard(float rate, float initial_eps, float final_eps, float fraction, int64_t total_timesteps) {
    const auto percent = [](double share) { return Number(std::round(share * 1000.0) / 10.0, "%g") + " %"; };
    CardText card;
    card.value = percent(rate);
    if (!(fraction > 0.0f) || initial_eps == final_eps) {
        card.detail = "random actions now \xC2\xB7 " + percent(final_eps) + " throughout";
        return card;
    }
    const auto over =
        static_cast<int64_t>(std::llround(static_cast<double>(fraction) * static_cast<double>(total_timesteps)));
    card.detail = "random actions now \xC2\xB7 from " + percent(initial_eps) + " to " + percent(final_eps) +
                  " over " + Thousands(over) + " steps";
    return card;
}

std::string DqnLossDetail(int64_t updates_since_report, int64_t learning_starts) {
    if (updates_since_report <= 0) return "learning starts at " + Thousands(learning_starts);
    return "Huber, last " + Thousands(updates_since_report) + (updates_since_report == 1 ? " update" : " updates");
}

std::string SacEntropyDetail(bool learned, float start, float target) {
    if (!learned) return "fixed";
    return "learned (started at " + Number(start, "%g") + ") \xC2\xB7 target " + Number(target, "%g");
}

std::string OffPolicySpeedDetail(double updates_per_step) {
    if (std::fabs(updates_per_step - 1.0) < 1e-9) return "steps a second (one update each)";
    return "steps a second (" + Number(updates_per_step, "%.3g") + " updates each)";
}

std::string CriticDetail(int64_t updates_since_report, int64_t learning_starts) {
    if (updates_since_report <= 0) return "learning starts at " + Thousands(learning_starts);
    return "both Q networks, last " + Thousands(updates_since_report) +
           (updates_since_report == 1 ? " update" : " updates");
}

std::string PolicySource(const std::string& file_name, int64_t steps) {
    return (file_name.empty() ? std::string("this session's run") : file_name) + " (" + Thousands(steps) + " steps)";
}

std::string PolicyName(const std::string& file_name) {
    if (file_name.empty()) return "this session's run";
    const size_t slash = file_name.find_last_of("/\\");
    std::string name = slash == std::string::npos ? file_name : file_name.substr(slash + 1);
    const size_t dot = name.rfind('.');
    if (dot != std::string::npos && dot > 0) name.resize(dot);
    return name;
}

std::string GhostLine(bool playing, int episode, int step, double episode_return, const std::vector<double>& returns,
                      const std::string& note) {
    if (!playing) return note;
    std::string line = "Ghost \xC2\xB7 episode " + std::to_string(episode) + " \xC2\xB7 step " + std::to_string(step) +
                       " \xC2\xB7 return " + Number(episode_return, "%.1f");
    if (!returns.empty()) line += " \xC2\xB7 last " + Number(returns.back(), "%.1f");
    if (!note.empty()) line += ". " + note;
    return line;
}

std::string PolicyLine(bool has_policy, const std::string& file_name, int64_t steps, float mean_return) {
    if (!has_policy) return "None yet: Train, or load a saved policy";
    std::string line = file_name.empty() ? "From this session's run" : "From " + file_name;
    line += " \xC2\xB7 " + Thousands(steps) + " steps";
    if (std::isfinite(mean_return)) line += " \xC2\xB7 mean return " + Number(mean_return, "%.1f");
    return line;
}

std::string ActionText(const std::string& environment_id, bool discrete, const std::vector<float>& action) {
    if (action.empty()) return "None yet";
    if (discrete) {
        const int choice = static_cast<int>(std::lround(action[0]));
        if (environment_id == "CartPole-v1") return choice == 1 ? "push right" : "push left";
        return "choice " + std::to_string(choice);
    }
    std::string text = "[";
    for (size_t i = 0; i < action.size(); ++i)  // no "-0.000"
        text += (i ? ", " : "") + Number(std::fabs(action[i]) < 0.0005f ? 0.0 : action[i], "%.3f");
    return text + "]";
}

View Build(const Inputs& in) {
    View v;
    v.status = in.status;
    v.title = in.environment_id;
    v.source_line = "policy from " + in.source + (in.device.empty() ? "" : " \xC2\xB7 on " + in.device);
    switch (in.status) {
        case Status::Playing: v.status_text = "Playing"; v.primary_label = "Pause"; break;
        case Status::Paused: v.status_text = "Paused"; v.primary_label = "Resume"; break;
        case Status::Stopped: v.status_text = "Stopped"; v.primary_label = "Play policy"; break;
        case Status::Failed: v.status_text = "Failed"; v.primary_label = "Play policy"; break;
        case Status::None: v.status_text = "Not playing"; v.primary_label = "Play policy"; break;
    }
    const bool live = in.status == Status::Playing || in.status == Status::Paused;
    v.can_new_episode = live;
    v.can_stop = live;

    if (in.status != Status::None) {
        v.facts.emplace_back("Episode", std::to_string(std::max(in.episode, 1)));
        v.facts.emplace_back("Step", Thousands(in.step));
        v.facts.emplace_back("Return", Number(in.episode_return, in.discrete ? "%.0f" : "%.1f"));
        std::string last;
        for (size_t n = 0; n < in.returns.size() && n < 5; ++n)
            last += (n ? " \xC2\xB7 " : "") + Number(in.returns[in.returns.size() - 1 - n], in.discrete ? "%.0f" : "%.1f");
        v.facts.emplace_back("Last returns", last.empty() ? "None finished yet" : last);
        v.facts.emplace_back("Action", ActionText(in.environment_id, in.discrete, in.action));
    }

    if (in.shown_in_view) {
        // Any plugin's view, named by its own window title
        v.view = ViewKind::PluginView;
        const std::string name = in.view_title.empty() ? std::string("plugin's view") : in.view_title;
        v.view_note = "The " + name + " shows the copy being played.";
        v.view_link = "Show the " + name;
    } else if (StartsWith(in.environment_key, kBuiltinProvider) && in.environment_id == "CartPole-v1") {
        v.view = ViewKind::CartPole;
        v.view_note = "Drawn from the copy's state: cart position and pole angle.";
    } else if (!in.view_title.empty()) {
        // A view of its own that shows nothing now (stopped, or not started)
        v.view = ViewKind::None;
        v.view_note = "The " + in.view_title + " shows the copy while the policy plays.";
    } else {
        v.view = ViewKind::None;
        v.view_note = "This environment has no view: the numbers and the returns show how the policy does.";
    }
    if (in.status == Status::Failed && !in.message.empty()) v.view_note = in.message;
    return v;
}

std::string Duration(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0) return "\xE2\x80\x94";
    if (seconds < 59.95) {
        std::string s = Number(seconds, "%.1f");
        if (s.size() > 2 && s.compare(s.size() - 2, 2, ".0") == 0) s.resize(s.size() - 2);
        return s + " s";
    }
    const long long total = std::llround(seconds);
    if (total < 3600) return std::to_string(total / 60) + " m " + std::to_string(total % 60) + " s";
    return std::to_string(total / 3600) + " h " + std::to_string((total % 3600) / 60) + " m";
}

std::string NetworksAt(int update, int64_t steps, bool by_steps) {
    return by_steps ? "step " + Thousands(steps) : "update " + Thousands(update);
}

plugin::PluginShownCopyLabel PreviewLabel(int update, int64_t steps, bool by_steps) {
    const std::string of = NetworksAt(update, steps, by_steps);
    return {"Preview of " + of, "Training preview", {{"Networks of", of}}};
}

plugin::PluginShownCopyLabel TrainingCopyLabel(int copy) {
    return {"Training copy " + std::to_string(copy), "Training", {}, true};  // watch only: training learns from it
}

std::string PreviewOf(int update, int64_t steps, bool by_steps) {
    if (update <= 0) return by_steps ? "waiting for the next report" : "waiting for the next update";
    if (by_steps) return NetworksAt(update, steps, true);
    return "update " + Thousands(update) + " (" + Thousands(steps) + " steps)";
}

std::string PreviewEpisodes(int episodes, bool has_last_return, double last_return, int last_return_update,
                            int64_t last_return_steps, bool by_steps) {
    std::string text = episodes > 0 ? Thousands(episodes) + " played" : std::string("none played yet");
    if (has_last_return) {
        text += " \xC2\xB7 last return " + Number(last_return, "%.1f");
        if (last_return_update > 0) text += " (" + NetworksAt(last_return_update, last_return_steps, by_steps) + ")";
    }
    return text;
}

}  // namespace cyxwiz::rl_playback
