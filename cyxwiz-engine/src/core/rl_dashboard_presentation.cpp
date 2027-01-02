#include "rl_dashboard_presentation.h"

#include "rl/engine_terms.h"

#include "rl_playback_presentation.h"

#include <algorithm>
#include <cstdio>
#include <numeric>

namespace cyxwiz::rl_dashboard {

namespace {

constexpr const char* kDot = " \xC2\xB7 ";
constexpr const char* kTimes = " \xC3\x97 ";
constexpr const char* kDash = "\xE2\x80\x94";

std::string Thousands(double v) {
    const long long n = std::llround(v);
    std::string digits = std::to_string(n < 0 ? -n : n);
    std::string out;
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (digits.size() - i) % 3 == 0) out += ',';
        out += digits[i];
    }
    return n < 0 ? "-" + out : out;
}

std::string Fixed(double v, int decimals) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, v);
    return buf;
}

// "475", "0.5"
std::string Short(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%g", v);
    return buf;
}

// A loss: four decimals, or "4.3e-06" when that would read 0.0000
std::string Small(double v) {
    if (v != 0.0 && std::abs(v) < 1e-3) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.1e", v);
        return buf;
    }
    return Fixed(v, 4);
}

// "0.0123", "1.23e+03": printf's %g with this many digits
std::string General(double v, int digits) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*g", digits, v);
    return buf;
}

bool HasTarget(const RunFacts& f) { return std::isfinite(f.target); }

// A SAC, TD3 or DQN report's losses: the last one that averaged gradient steps
const Update* LastLearning(const RunFacts& f) {
    for (auto it = f.updates.rbegin(); it != f.updates.rend(); ++it)
        if (it->averaged > 0) return &*it;
    return nullptr;
}

const Update* Last(const RunFacts& f) { return f.updates.empty() ? nullptr : &f.updates.back(); }

State StateOf(const RunFacts& f) {
    if (!f.ppo) {
        const bool any = !f.script_rewards.empty() || !f.script_lengths.empty() || !f.script_policy_losses.empty();
        return any ? State::FromScript : State::NoRun;
    }
    if (f.running) {
        if (!f.waiting.empty()) return State::WaitingForGpu;
        if (f.paused) return State::Paused;
        if (!f.device.valid && f.updates.empty()) return State::Starting;
        return State::Training;
    }
    switch (f.end) {
    case End::Failed: return State::Failed;
    case End::Stopped: return State::Stopped;
    case End::Finished: {
        const Update* last = Last(f);
        return last && last->reached_target ? State::ReachedTarget : State::RanAllSteps;
    }
    case End::None: break;
    }
    return State::Starting;
}

std::string WhereLine(const rl_device::RunDevice& d, bool ended) {
    const std::string word = rl_device::BackendWord(d.effective_backend);
    std::string where = word == "CPU" ? "the CPU" : word;
    std::string inside = d.device_name;
    inside += (inside.empty() ? "" : ", ") + std::string("ArrayFire ") + word;
    where += " (" + inside + ")";
    if (d.fallback)
        where += kDot + std::string("fallback: the chosen ") + rl_device::BackendWord(d.requested_backend) + " device " +
                 std::to_string(d.requested_device_id) + " failed its check";
    const std::string policy = d.policy.empty() ? "" : kDot + d.policy + " policy";
    return std::string(ended ? "Ran on " : "Runs on ") + where + policy;
}

// The best finite value
std::optional<double> Best(std::span<const double> v) {
    std::optional<double> best;
    for (double x : v)
        if (std::isfinite(x) && (!best || x > *best)) best = x;
    return best;
}

double Mean(std::span<const double> v) {
    double s = 0;
    size_t n = 0;
    for (double x : v)
        if (std::isfinite(x)) {
            s += x;
            ++n;
        }
    return n ? s / static_cast<double>(n) : NAN;
}

}  // namespace

double TrainingSeconds(std::span<const Update> updates) {
    double seconds = 0;
    double before = 0;
    for (const Update& u : updates) {
        const double steps = u.steps - before;
        before = u.steps;
        if (u.steps_per_second > 0 && steps > 0) seconds += steps / u.steps_per_second;
    }
    return seconds;
}

std::string Duration(double seconds) { return rl_playback::Duration(seconds); }

Header BuildHeader(const RunFacts& f) {
    Header h;
    h.state = StateOf(f);
    h.pause_offered = f.paused || f.waiting.empty();
    const Update* last = Last(f);
    const double steps = last ? last->steps : 0.0;
    const std::string of_total = Thousands(steps) + " of " + Thousands(static_cast<double>(f.total_steps)) + " steps";
    const bool ended = h.state == State::ReachedTarget || h.state == State::RanAllSteps ||
                       h.state == State::Stopped || h.state == State::Failed;

    switch (h.state) {
    case State::NoRun:
        h.pill = "No run yet";
        h.hint = "Train an RL graph (Environment, Policy Head, then Value Head and PPO, or Q Head and SAC or TD3; or "
                 "Environment, Q Head and DQN) on the canvas, or report metrics from a script with "
                 "pycyxwiz.rl_update_metric. Examples: File > Open, examples/cyxgraph/rl (CartPole needs nothing else).";
        return h;
    case State::FromScript: {
        h.pill = f.script_recent ? "Reporting" : "From a script";
        h.pill_tone = f.script_recent ? Tone::Good : Tone::Info;
        const size_t n = f.script_rewards.size();
        h.beside = n == 0 ? std::string("No episodes reported yet")
                          : Thousands(static_cast<double>(n)) + (n == 1 ? " episode reported" : " episodes reported");
        return h;
    }
    case State::Starting: h.pill = "Starting"; h.pill_tone = Tone::Info; break;
    case State::WaitingForGpu: h.pill = "Waiting for the GPU"; h.pill_tone = Tone::Caution; break;
    case State::Training: h.pill = "Training"; h.pill_tone = Tone::Good; break;
    case State::Paused: h.pill = "Paused"; h.pill_tone = Tone::Caution; break;
    case State::ReachedTarget: h.pill = "Reached its target"; h.pill_tone = Tone::Info; break;
    case State::RanAllSteps: h.pill = "Ran all its steps"; h.pill_tone = Tone::Info; break;
    case State::Stopped: h.pill = "Stopped"; h.pill_tone = Tone::Caution; break;
    case State::Failed: h.pill = "Failed"; h.pill_tone = Tone::Error; break;
    }

    // Beside the pill: the update and steps; after the run, its time
    if (ended) {
        h.beside = of_total;
        if (last) h.beside += " in " + Duration(TrainingSeconds(f.updates));
    } else if (f.off_policy) {
        const OffPolicySettings& o = *f.off_policy;
        h.beside = rl_playback::OffPolicyProgress(std::llround(steps), f.total_steps, last ? last->gradient_steps : 0,
                                                  o.learning_starts, o.td3 ? o.policy_delay : 1);
    } else if (last) {
        h.beside = "Update " + Thousands(last->update) + kDot + of_total;
    } else {
        h.beside = of_total;
    }

    h.show_progress = true;
    const double fraction = f.total_steps > 0 ? std::clamp(steps / static_cast<double>(f.total_steps), 0.0, 1.0) : 0.0;
    h.progress = h.state == State::ReachedTarget || h.state == State::RanAllSteps ? 1.0 : fraction;
    h.progress_tone = ended ? h.pill_tone : Tone::Info;

    h.run_line = f.learner + " on " + f.environment + kTimes + std::to_string(f.copies);
    if (HasTarget(f)) h.run_line += kDot + std::string("stops early at a mean return of ") + Short(f.target) +
                                    " over the last 100 episodes";

    if (h.state == State::WaitingForGpu) {
        h.where_line = f.waiting;
        h.where_tone = Tone::Caution;
    } else if (f.device.valid) {
        h.where_line = WhereLine(f.device, ended);
        h.where_tone = f.device.fallback ? Tone::Caution : Tone::Faint;
    }
    h.note = f.device_note;
    h.note_tone = f.device.fallback ? Tone::Caution : Tone::Faint;

    // How it ended
    const auto ret = [&]() { return last && std::isfinite(last->mean_return) ? Fixed(last->mean_return, 1) : std::string(); };
    // Where the run was: "update 121", a SAC, TD3 or DQN run "step 30,000"
    const auto at = [&]() {
        return f.off_policy ? "step " + Thousands(last->steps) : "update " + Thousands(last->update);
    };
    switch (h.state) {
    case State::ReachedTarget:
        h.result = "Reached its target: mean return " + ret() + " over the last 100 episodes (target " + Short(f.target) +
                   ") at " + at() + "; it stopped there.";
        h.result_tone = Tone::Good;
        break;
    case State::RanAllSteps:
        h.result = "Ran all its " + Thousands(static_cast<double>(f.total_steps)) + " steps";
        if (!ret().empty()) h.result += ": mean return " + ret() + " over the last 100 episodes";
        if (HasTarget(f)) h.result += " (target " + Short(f.target) + " not reached)";
        h.result += ".";
        h.result_tone = Tone::Plain;
        break;
    case State::Stopped:
        h.result = last ? "Stopped at " + at() + ", " + of_total + "."
                        : (f.end_message.empty() ? std::string("Stopped") : f.end_message) + ", before its first update.";
        h.result_tone = Tone::Caution;
        break;
    case State::Failed:
        h.result = f.end_message.empty() ? std::string("The run failed.") : f.end_message;
        h.failed_term = rl::FindFailedTerm(f.end_message);
        if (const size_t line = h.result.find('\n'); !h.failed_term.name.empty() && line != std::string::npos) {
            h.code_words = h.result.substr(line + 1);
            h.result.resize(line);
        }
        h.result_tone = Tone::Error;
        break;
    default: break;
    }
    if (ended && f.has_policy) h.policy_line = "Its policy: Play policy shows it, Save policy... keeps it as a .cyxmodel.";

    // Run details: the codes behind the lines above
    if (f.device.valid) h.details.push_back({"Device", rl_device::DeviceRoute(f.device)});
    if (!f.compute_path.empty()) h.details.push_back({"Computes as", f.compute_path});
    if (!f.compute_record.empty()) h.details.push_back({"Expected path", f.compute_record});
    if (last && last->steps > 0 && f.off_policy) {
        // A report every so many steps; the gradient steps per environment step
        h.details.push_back({"Reports", "every " + Thousands(f.updates.front().steps) + " steps"});
        h.details.push_back({"Updates", Thousands(static_cast<double>(last->gradient_steps)) + " so far" + kDot +
                                            Short(f.off_policy->updates_per_step) + " per environment step"});
    } else if (last && last->steps > 0) {
        const long long per_update = std::llround(f.updates.front().steps);
        std::string each = Thousands(static_cast<double>(per_update)) + " steps each";
        if (f.copies > 1 && per_update % f.copies == 0)
            each += " (" + std::to_string(f.copies) + kTimes + Thousands(static_cast<double>(per_update / f.copies)) + " steps)";
        h.details.push_back({"Updates", each});
    }
    h.details.push_back({"Reference", f.reference_label.empty()
                                          ? std::string("none recorded for these settings")
                                          : f.reference_label + ", the same settings: under the Mean return chart"});
    if (!f.device_note.empty()) h.details.push_back({"Device note", f.device_note});
    return h;
}

std::vector<Card> BuildCards(const RunFacts& f) {
    std::vector<Card> cards;
    const State state = StateOf(f);
    if (state == State::NoRun) return cards;

    if (!f.ppo) {  // a script's values, as reported
        Card reward{"##kpi_reward", "Episode reward", kDash};
        reward.series = 0;
        if (!f.script_rewards.empty() && std::isfinite(f.script_rewards.back()))
            reward.value = Fixed(f.script_rewards.back(), 2);
        if (const auto best = Best(f.script_rewards))
            reward.line2 = "best " + Fixed(*best, 2) + kDot + "mean " + Fixed(Mean(f.script_rewards), 2);
        Card length{"##kpi_length", "Episode length", kDash};
        length.series = 1;
        if (!f.script_lengths.empty() && std::isfinite(f.script_lengths.back()))
            length.value = Fixed(f.script_lengths.back(), 0);
        if (std::isfinite(Mean(f.script_lengths))) length.line2 = "mean " + Fixed(Mean(f.script_lengths), 0);
        Card policy{"##kpi_policy", "Policy loss", kDash};
        policy.series = 2;
        if (!f.script_policy_losses.empty()) {
            if (std::isfinite(f.script_policy_losses.back())) policy.value = Fixed(f.script_policy_losses.back(), 4);
            policy.line2 = Thousands(static_cast<double>(f.script_policy_losses.size())) + " reported";
        }
        cards = {reward, length, policy};
        return cards;
    }

    const Update* last = Last(f);
    const bool ended = state == State::ReachedTarget || state == State::RanAllSteps || state == State::Stopped ||
                       state == State::Failed;

    // Mean return: the change over the last 10 updates, best, target, the reference here
    Card ret{"##kpi_return", "Mean return", kDash};
    ret.series = 0;
    ret.tooltip = "The mean return of the last 100 episodes, at the last update.";
    std::optional<double> best;
    for (const Update& u : f.updates)
        if (std::isfinite(u.mean_return) && (!best || u.mean_return > *best)) best = u.mean_return;
    if (last && std::isfinite(last->mean_return)) {
        ret.value = Fixed(last->mean_return, 1);
        const size_t i = f.updates.size() - 1;
        const size_t back = i >= 10 ? i - 10 : 0;
        if (back < i && std::isfinite(f.updates[back].mean_return)) {
            const double change = last->mean_return - f.updates[back].mean_return;
            ret.change = Fixed(std::abs(change), 1) +
                         (f.off_policy ? " since step " + Thousands(f.updates[back].steps)
                                       : " since update " + Thousands(f.updates[back].update));
            ret.direction = change > 0 ? 1 : change < 0 ? -1 : 0;
            ret.change_tone = change >= 0 ? Tone::Good : Tone::Caution;
        }
        ret.line2 = "best " + Fixed(best.value_or(last->mean_return), 1);
        if (HasTarget(f))
            ret.line2 += kDot + std::string("target ") + Short(f.target) + (state == State::ReachedTarget ? " reached" : "");
        if (f.reference_now && std::isfinite(*f.reference_now))
            ret.line3 = "SB3 reference here: " + Fixed(*f.reference_now, 1);
    } else {
        ret.line2 = "no episode finished yet";
    }

    Card length{"##kpi_length", "Episode length", kDash};
    length.series = 1;
    length.line2 = "mean of the last 100 episodes";
    if (last && std::isfinite(last->mean_length)) length.value = Fixed(last->mean_length, 1);

    // A SAC, TD3 or DQN run (approved boards 2): its losses and exploration,
    // the replay buffer, then the length, the speed and the time
    std::vector<Card> learner;
    if (f.off_policy) {
        const OffPolicySettings& o = *f.off_policy;
        const Update* learning = LastLearning(f);
        const long long averaged = learning ? learning->averaged : 0;
        const auto value = [&](double v, int digits) {
            return learning && std::isfinite(v) ? General(v, digits) : std::string(kDash);
        };
        if (o.dqn) {  // its loss, epsilon and the chosen actions' Q
            Card loss{"##kpi_loss", "Loss", value(learning ? learning->critic_loss : NAN, 4)};
            loss.series = 13;
            loss.line2 = rl_playback::DqnLossDetail(averaged, o.learning_starts);
            const auto eps = rl_playback::DqnExplorationCard(
                last && std::isfinite(last->exploration_rate) ? static_cast<float>(last->exploration_rate) : 0.0f,
                o.exploration_initial_eps, o.exploration_final_eps, o.exploration_fraction, f.total_steps);
            Card exploration{"##kpi_epsilon", "Exploration", eps.value};
            exploration.series = 14;
            exploration.line2 = eps.detail;
            Card q{"##kpi_q", "Mean Q", value(learning ? learning->mean_q : NAN, 4)};
            q.series = 12;
            q.line2 = "of the chosen actions";
            learner = {loss, exploration, q};
        } else {
            Card critic{"##kpi_critic", "Critic loss", value(learning ? learning->critic_loss : NAN, 4)};
            critic.series = 9;
            critic.line2 = rl_playback::CriticDetail(averaged, o.learning_starts);
            Card actor{"##kpi_actor", "Actor loss", value(learning ? learning->actor_loss : NAN, 4)};
            actor.series = 10;
            if (learning && std::isfinite(learning->mean_q)) actor.line2 = "mean Q " + General(learning->mean_q, 4);
            // Unlike averaged losses, these readings expire on the next report.
            if (last && last->policy_health) {
                const auto& h = *last->policy_health;
                const std::string batch = "Latest actor update, " + Thousands(static_cast<double>(h.rows)) + " replay rows. ";
                critic.line3 = "Mean Q gap " + General(h.critic_gap, 3);
                critic.tooltip = batch + "Q1 " + General(h.q1, 4) + ", Q2 " + General(h.q2, 4) +
                                 ". The gap averages the absolute difference on each stored action.";
                actor.line3 = Fixed(100 * h.near_limit, 1) + "% near limits";
                if (h.Concentrated()) {
                    actor.change = "Check action bias";
                    actor.change_tone = Tone::Caution;
                }
                actor.tooltip = batch + (o.td3 ? "Policy actions" : "Sampled actions") +
                                " within 1% of either normalized limit. Highest share on any one control at the lower "
                                "limit was " + Fixed(100 * h.lower, 1) + "%, upper " + Fixed(100 * h.upper, 1) + "%.";
                if (h.Concentrated())
                    actor.tooltip += " At least 95% of this batch favored one limit. Check return and replay "
                                     "before changing training settings.";
            }
            learner = {critic, actor};
            if (o.td3) {
                const auto noise = rl_playback::Td3ExplorationCard(o.action_noise, o.action_noise_std,
                                                                   o.target_policy_noise, o.target_noise_clip);
                Card exploration{"##kpi_noise", "Exploration", noise.value};
                exploration.line2 = noise.detail;
                learner.push_back(exploration);
            } else {
                Card alpha{"##kpi_alpha", "Entropy weight",
                           last && std::isfinite(last->ent_coef) ? General(last->ent_coef, 3) : std::string(kDash)};
                alpha.series = 11;
                alpha.line2 = rl_playback::SacEntropyDetail(o.ent_coef_auto, o.ent_coef_start, o.target_entropy);
                learner.push_back(alpha);
            }
        }
        const auto buffer = last ? rl_playback::ReplayBufferCard(last->buffer_size, last->buffer_capacity,
                                                                 last->buffer_bytes, o.memory_place)
                                 : rl_playback::CardText{kDash, "fills from the first step"};
        Card replay{"##kpi_buffer", "Replay buffer", buffer.value};
        replay.line2 = buffer.detail;
        learner.push_back(replay);
    }

    // Time: the updates' own time (not the time paused or waiting)
    Card time{"##kpi_time", ended ? "Total time" : "Time", kDash};
    time.tooltip = "The time the updates took; time paused or waiting for the GPU is left out.";
    if (last) {
        const double seconds = TrainingSeconds(f.updates);
        time.value = Duration(seconds);
        if (f.resumed) {  // the updates before the checkpoint it went on from count too
            time.change = "both parts together";
            time.change_tone = Tone::Faint;
            time.tooltip += " This run was resumed: the time before its checkpoint and the time since, together.";
        }
        const double average = seconds > 0 ? last->steps / seconds : 0.0;
        if (ended) {
            time.line2 = Thousands(average) + " steps/s on average";
            time.line3 = Thousands(static_cast<double>(f.updates.size())) +
                         (f.off_policy ? " reports of " : " updates of ") + Thousands(f.updates.front().steps) +
                         " steps";
        } else {
            time.line2 = Thousands(last->steps_per_second) + " steps/s now, " + Thousands(average) + " on average";
            const double left = static_cast<double>(f.total_steps) - last->steps;
            if (left > 0 && last->steps_per_second > 0) {
                time.line3 = "at most " + Duration(left / last->steps_per_second) + " for the other " + Thousands(left) +
                             " steps";
                if (HasTarget(f)) time.line3 += "; less if it reaches " + Short(f.target);
            }
        }
    } else {
        time.line2 = "no update yet";
    }

    if (f.off_policy) {
        // Speed: steps a second now and the gradient steps each
        Card speed{"##kpi_speed", "Speed", last ? Thousands(last->steps_per_second) : std::string(kDash)};
        speed.line2 = rl_playback::OffPolicySpeedDetail(f.off_policy->updates_per_step);
        cards = {ret};
        cards.insert(cards.end(), learner.begin(), learner.end());
        cards.push_back(length);
        cards.push_back(speed);
        cards.push_back(time);
        return cards;
    }

    Card updates{"##kpi_updates", "Updates", kDash};
    updates.series = 2;
    if (last) {
        updates.value = Thousands(static_cast<double>(f.updates.size()));
        updates.line2 = "policy loss " + Small(last->policy_loss) + kDot + "value loss " + Small(last->value_loss);
        updates.line3 = "approx KL " + Fixed(last->approx_kl, 4) + kDot + "clip fraction " + Fixed(last->clip_fraction, 3);
        updates.tooltip = "Entropy " + Fixed(last->entropy, 4);
        if (std::isfinite(last->explained_variance))
            updates.tooltip += kDot + std::string("explained variance ") + Fixed(last->explained_variance, 3);
        if (std::isfinite(last->action_std)) updates.tooltip += kDot + std::string("action std ") + Fixed(last->action_std, 3);
    } else {
        updates.line2 = "no update yet";
    }
    cards = {ret, length, time, updates};
    return cards;
}

ReturnParts BuildReturnParts(const RunFacts& f) {
    ReturnParts parts;
    const Update* last = Last(f);
    if (!f.ppo || !last) return parts;

    const size_t count = (std::min)(f.reward_terms.size(), last->reward_terms.size());
    if (count > 0) {
        parts.title = "Where the return comes from";
        parts.subtitle = "each reward term's part of an episode, mean of the last 100";
        std::vector<double> values(last->reward_terms.begin(), last->reward_terms.begin() + static_cast<long long>(count));
        // What the return has that no term names (an environment whose terms do not add up to its reward)
        const double named = std::accumulate(values.begin(), values.end(), 0.0);
        const bool has_return = std::isfinite(last->mean_return);
        const double other = has_return ? last->mean_return - named : 0.0;
        const bool show_other = has_return && std::abs(other) > 0.05 + 1e-3 * std::abs(last->mean_return);
        if (show_other) values.push_back(other);

        double sizes = 0, longest_gain = 0, longest_loss = 0;
        for (const double v : values) {
            sizes += std::abs(v);
            longest_gain = (std::max)(longest_gain, v);
            longest_loss = (std::max)(longest_loss, -v);
        }
        parts.zero = longest_gain + longest_loss > 0 ? longest_loss / (longest_gain + longest_loss) : 0.0;
        for (size_t i = 0; i < values.size(); ++i) {
            const double v = values[i];
            TermRow row;
            if (i < count) {
                row.name = f.reward_terms[i].name;
                row.note = f.reward_terms[i].note;
                row.series = static_cast<int>(i);
            } else {
                row.name = "other";
                row.note = "reward no term names";
                row.series = -1;
            }
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%+.1f", v);
            row.value = std::abs(v) < 0.05 ? "0.0" : buf;
            row.share = Fixed(sizes > 0 ? 100.0 * std::abs(v) / sizes : 0.0, 0) + " %";
            row.bar = v > 0 ? v / longest_gain : v < 0 ? v / longest_loss : 0.0;
            parts.rows.push_back(std::move(row));
        }
        parts.total_label = "Mean return";
        parts.total = has_return ? Fixed(last->mean_return, 1) : std::string(kDash);
    }

    if (!f.endings.empty()) {
        parts.endings_label = "How episodes ended (last 100)";
        for (const auto& ending : f.endings) parts.endings.push_back(ending.name + " " + Fixed(100.0 * ending.share, 0) + " %");
    }
    return parts;
}

TermSeries BuildTermSeries(const RunFacts& f) {
    TermSeries series;
    // A line's name is the term's; a second term of the same name gets its place beside it ("alive (2)")
    for (const auto& term : f.reward_terms) {
        std::string name = term.name;
        for (int n = 2; std::find(series.names.begin(), series.names.end(), name) != series.names.end(); ++n)
            name = term.name + " (" + std::to_string(n) + ")";
        series.names.push_back(std::move(name));
    }
    series.values.resize(series.names.size());
    for (const Update& u : f.updates) {
        if (u.reward_terms.size() < series.names.size() || series.names.empty()) continue;
        series.steps.push_back(u.steps);
        for (size_t t = 0; t < series.names.size(); ++t) series.values[t].push_back(u.reward_terms[t]);
    }
    return series;
}

std::string UpdatesCsv(std::span<const Update> updates, bool off_policy, std::span<const RewardTerm> reward_terms) {
    const auto put = [](std::string& out, double v) {
        out += ',';
        if (!std::isfinite(v)) return;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.8g", v);
        out += buf;
    };
    // A column per reward term, after the others: "reward_forward" (quoted when the name needs it)
    const auto term_columns = [&](std::string& out) {
        for (const auto& term : reward_terms) {
            std::string name = "reward_" + term.name;
            if (name.find_first_of(",\"\r\n") != std::string::npos) {
                std::string quoted = "\"";
                for (const char ch : name) {
                    if (ch == '"') quoted += '"';
                    quoted += ch;
                }
                name = quoted + "\"";
            }
            out += ',' + name;
        }
    };
    const auto term_cells = [&](std::string& out, const Update& u) {
        for (size_t t = 0; t < reward_terms.size(); ++t) put(out, t < u.reward_terms.size() ? u.reward_terms[t] : NAN);
    };
    const bool rates = std::any_of(updates.begin(), updates.end(),
                                   [](const Update& u) { return std::isfinite(u.learning_rate); });
    if (off_policy) {
        std::string out =
            "report,steps,gradient_steps,mean_return,mean_episode_length,critic_loss,actor_loss,mean_q,ent_coef,"
            "exploration_rate,buffer_size,steps_per_second,reached_target";
        term_columns(out);
        if (rates) out += ",learning_rate";
        const bool health = std::any_of(updates.begin(), updates.end(),
                                        [](const Update& u) { return u.policy_health.has_value(); });
        if (health)
            out += ",policy_rows,action_dimensions,near_limit,max_lower_fraction,max_upper_fraction,"
                   "concentrated,q1,q2,critic_gap";
        out += '\n';
        for (const Update& u : updates) {
            out += std::to_string(u.update);
            put(out, u.steps);
            put(out, static_cast<double>(u.gradient_steps));
            put(out, u.mean_return);
            put(out, u.mean_length);
            put(out, u.critic_loss);
            put(out, u.actor_loss);
            put(out, u.mean_q);
            put(out, u.ent_coef);
            put(out, u.exploration_rate);
            put(out, static_cast<double>(u.buffer_size));
            put(out, u.steps_per_second);
            out += u.reached_target ? ",1" : ",0";
            term_cells(out, u);
            if (rates) put(out, u.learning_rate);
            if (health && u.policy_health) {
                const auto& h = *u.policy_health;
                put(out, static_cast<double>(h.rows));
                put(out, static_cast<double>(h.dimensions));
                put(out, h.near_limit);
                put(out, h.lower);
                put(out, h.upper);
                put(out, h.Concentrated() ? 1 : 0);
                put(out, h.q1);
                put(out, h.q2);
                put(out, h.critic_gap);
            } else if (health) {
                out += ",,,,,,,,,";
            }
            out += '\n';
        }
        return out;
    }
    std::string out =
        "update,steps,mean_return,mean_episode_length,policy_loss,value_loss,entropy,approx_kl,clip_fraction,"
        "explained_variance,action_std,steps_per_second,reached_target";
    term_columns(out);
    if (rates) out += ",learning_rate";
    out += '\n';
    const auto cell = [&out, &put](double v) { put(out, v); };
    for (const Update& u : updates) {
        out += std::to_string(u.update);
        cell(u.steps);
        cell(u.mean_return);
        cell(u.mean_length);
        cell(u.policy_loss);
        cell(u.value_loss);
        cell(u.entropy);
        cell(u.approx_kl);
        cell(u.clip_fraction);
        cell(u.explained_variance);
        cell(u.action_std);
        cell(u.steps_per_second);
        out += u.reached_target ? ",1" : ",0";
        term_cells(out, u);
        if (rates) put(out, u.learning_rate);
        out += '\n';
    }
    return out;
}

std::string StopHelp(bool off_policy, bool keeps_checkpoints) {
    std::string text = off_policy ? "Stops after the step in progress" : "Stops after the update in progress";
    text += keeps_checkpoints ? " and saves a resume checkpoint. The policy so far stays to play or save, and Train > "
                                "Resume a run... goes on with the run."
                              : "; the policy so far stays to play or save. The run writes no resume checkpoints "
                                "(Keep resume checkpoints is 0 on its learner node), so it cannot go on later.";
    return text;
}

}  // namespace cyxwiz::rl_dashboard
