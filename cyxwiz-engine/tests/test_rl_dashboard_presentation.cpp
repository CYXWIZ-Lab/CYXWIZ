// What the RL Training Dashboard says (TOFIX129 B4-8): the header in plain
// words, the figure cards, the updates CSV. The run: CartPole-v1, PPO x 8 on
// the CPU, with the figures of a real run's updates (policy loss, value loss,
// KL and clip fraction of its update 121) on a shorter, rounder schedule.
#include "../src/core/async_task_manager.h"
#include "../src/core/rl_dashboard_presentation.h"
#include "../src/gui/rl_check_card.h"
#include "../src/plugin/environment_plugin.h"
#include "../src/plugin/registries/plugin_environment_registry.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

void Same(const std::string& got, const std::string& want, const std::string& what) {
    if (got == want) return;
    std::printf("FAIL: %s\n  got:  %s\n  want: %s\n", what.c_str(), got.c_str(), want.c_str());
    ++failures;
}

using namespace cyxwiz::rl_dashboard;

const std::string kDot = " \xC2\xB7 ";

cyxwiz::rl_device::RunDevice Cpu() {
    cyxwiz::rl_device::RunDevice d;
    d.valid = true;
    d.requested_backend = d.effective_backend = "arrayfire_cpu";
    d.device_name = "Intel";
    d.policy = "compatibility";
    return d;
}

// Twelve updates of 256 steps (8 copies x 32 steps) at 1,280 steps/s
std::vector<Update> Updates() {
    std::vector<Update> updates;
    const double returns[] = {15.25, 23.83, 30, 40, 50, 60, 70, 80, 90, 95, 99, 120.5};
    for (int i = 0; i < 12; ++i) {
        Update u;
        u.update = i + 1;
        u.steps = 256.0 * (i + 1);
        u.mean_return = u.mean_length = returns[i];
        u.policy_loss = -0.0079103484749794;
        u.value_loss = 4.308330062485766e-06;
        u.entropy = 0.6312;
        u.approx_kl = 0.0039694723673164845;
        u.clip_fraction = 0.06015624850988388;
        u.explained_variance = -0.6523266434669495;
        u.steps_per_second = 1280;
        updates.push_back(u);
    }
    return updates;
}

// The facts read the updates where they are (the panel's own list)
RunFacts Training(const std::vector<Update>& updates) {
    RunFacts f;
    f.ppo = true;
    f.environment = "CartPole-v1";
    f.copies = 8;
    f.total_steps = 30720;
    f.target = 100;
    f.running = true;
    f.device = Cpu();
    f.compute_path = "ArrayFire operations (NVIDIA provider not installed. Install the CUDA GPU pack.); Adam: ArrayFire, "
                     "per tensor; PPO sample, PPO loss, PPO GAE: ArrayFire";
    f.compute_record = "Compute path as expected on the CPU: ArrayFire runs every part.";
    f.reference_label = "SB3 2.7.1, 3 seeds";
    f.reference_now = 118.31;
    f.updates = updates;
    return f;
}

RunFacts Ended(End end, const std::vector<Update>& updates) {
    RunFacts f = Training(updates);
    f.running = false;
    f.end = end;
    f.has_policy = true;
    return f;
}

const Card* FindCard(const std::vector<Card>& cards, const std::string& id) {
    for (const Card& c : cards)
        if (c.id == id) return &c;
    return nullptr;
}

std::string Detail(const Header& h, const std::string& key) {
    for (const Row& r : h.details)
        if (r.key == key) return r.value;
    return "(none)";
}

void CheckTraining() {
    const std::vector<Update> u = Updates();
    const RunFacts f = Training(u);
    const Header h = BuildHeader(f);
    Check(h.state == State::Training, "training: state");
    Same(h.pill, "Training", "training: pill");
    Check(h.pill_tone == Tone::Good, "training: pill tone");
    Same(h.beside, "Update 12" + kDot + "3,072 of 30,720 steps", "training: beside the pill");
    Check(h.show_progress && h.progress > 0.0999 && h.progress < 0.1001, "training: a tenth of the steps");
    Check(h.progress_tone == Tone::Info, "training: progress tone");
    Same(h.run_line, "PPO on CartPole-v1 \xC3\x97 8" + kDot + "stops early at a mean return of 100 over the last 100 episodes",
         "training: run line");
    Same(h.where_line, "Runs on the CPU (Intel, ArrayFire CPU)" + kDot + "compatibility policy", "training: where");
    Check(h.result.empty() && h.policy_line.empty(), "training: no result yet");
    Same(Detail(h, "Device"), "arrayfire_cpu device 0" + kDot + "Intel" + kDot + "policy Compatibility", "details: device");
    Same(Detail(h, "Computes as"), f.compute_path, "details: compute path");
    Same(Detail(h, "Expected path"), f.compute_record, "details: the record against the expected path");
    Same(Detail(h, "Updates"), "256 steps each (8 \xC3\x97 32 steps)", "details: updates");
    Same(Detail(h, "Reference"), "SB3 2.7.1, 3 seeds, the same settings: under the Mean return chart", "details: reference");
    Same(Detail(h, "Device note"), "(none)", "details: no device note row when there is none");

    const auto cards = BuildCards(f);
    Check(cards.size() == 4, "training: four cards");
    const Card* ret = FindCard(cards, "##kpi_return");
    Check(ret != nullptr, "training: return card");
    if (ret) {
        Same(ret->value, "120.5", "return: value");
        Same(ret->change, "96.7 since update 2", "return: change over 10 updates");
        Check(ret->direction == 1 && ret->change_tone == Tone::Good, "return: up and good");
        Same(ret->line2, "best 120.5" + kDot + "target 100", "return: best and target");
        Same(ret->line3, "SB3 reference here: 118.3", "return: the reference here");
    }
    const Card* time = FindCard(cards, "##kpi_time");
    Check(time != nullptr, "training: time card");
    if (time) {
        Same(time->label, "Time", "time: label while it trains");
        Same(time->value, "2.4 s", "time: the updates' own time");
        Same(time->line2, "1,280 steps/s now, 1,280 on average", "time: speed");
        Same(time->line3, "at most 21.6 s for the other 27,648 steps; less if it reaches 100", "time: what is left");
        Check(time->change.empty(), "time: a new run has one part");
    }
    {  // a run that went on from a checkpoint: its earlier updates count in the time, and the card says so
        RunFacts resumed = f;
        resumed.resumed = true;
        const auto resumed_cards = BuildCards(resumed);
        const Card* both = FindCard(resumed_cards, "##kpi_time");
        Check(both && both->change == "both parts together" && both->direction == 0 && both->change_tone == Tone::Faint &&
                  both->value == "2.4 s" && both->tooltip.find("resumed") != std::string::npos,
              "time: a resumed run's card holds both parts and says so");
    }
    const Card* updates = FindCard(cards, "##kpi_updates");
    Check(updates != nullptr, "training: updates card");
    if (updates) {
        Same(updates->value, "12", "updates: count");
        Same(updates->line2, "policy loss -0.0079" + kDot + "value loss 4.3e-06", "updates: losses");
        Same(updates->line3, "approx KL 0.0040" + kDot + "clip fraction 0.060", "updates: KL and clip");
        Same(updates->tooltip, "Entropy 0.6312" + kDot + "explained variance -0.652", "updates: tooltip");
    }
    const Card* length = FindCard(cards, "##kpi_length");
    Check(length && length->value == "120.5" && length->line2 == "mean of the last 100 episodes", "length card");
}

void CheckEnds() {
    {  // reached its target
        std::vector<Update> u = Updates();
        RunFacts f = Ended(End::Finished, u);
        u.back().reached_target = true;
        const Header h = BuildHeader(f);
        Check(h.state == State::ReachedTarget, "target: state");
        Same(h.pill, "Reached its target", "target: pill");
        Same(h.beside, "3,072 of 30,720 steps in 2.4 s", "target: beside");
        Check(h.progress == 1.0 && h.progress_tone == Tone::Info, "target: full bar in the done tone");
        Same(h.where_line, "Ran on the CPU (Intel, ArrayFire CPU)" + kDot + "compatibility policy", "target: where, past");
        Same(h.result,
             "Reached its target: mean return 120.5 over the last 100 episodes (target 100) at update 12; it stopped there.",
             "target: result");
        Check(h.result_tone == Tone::Good, "target: result tone");
        Same(h.policy_line, "Its policy: Play policy shows it, Save policy... keeps it as a .cyxmodel.", "target: policy");
        const auto cards = BuildCards(f);
        const Card* ret = FindCard(cards, "##kpi_return");
        Check(ret && ret->line2 == "best 120.5" + kDot + "target 100 reached", "target: card says reached");
        const Card* time = FindCard(cards, "##kpi_time");
        Check(time && time->label == "Total time", "target: total time");
        if (time) {
            Same(time->line2, "1,280 steps/s on average", "target: average speed");
            Same(time->line3, "12 updates of 256 steps", "target: updates");
        }
    }
    {  // ran all its steps, no target
        std::vector<Update> u = Updates();
        RunFacts f = Ended(End::Finished, u);
        f.total_steps = 3072;
        f.target = NAN;
        const Header h = BuildHeader(f);
        Check(h.state == State::RanAllSteps, "all steps: state");
        Same(h.pill, "Ran all its steps", "all steps: pill");
        Same(h.run_line, "PPO on CartPole-v1 \xC3\x97 8", "all steps: no target in the run line");
        Same(h.result, "Ran all its 3,072 steps: mean return 120.5 over the last 100 episodes.", "all steps: result");
    }
    {  // stopped part way
        std::vector<Update> u = Updates();
        RunFacts f = Ended(End::Stopped, u);
        u.resize(5);
        f.updates = u;
        const Header h = BuildHeader(f);
        Same(h.pill, "Stopped", "stopped: pill");
        Check(h.pill_tone == Tone::Caution && h.progress_tone == Tone::Caution, "stopped: caution");
        Same(h.result, "Stopped at update 5, 1,280 of 30,720 steps.", "stopped: result");
        Check(h.progress > 0.0416 && h.progress < 0.0417, "stopped: the bar stays where it stopped");
    }
    {  // stopped while it waited for the GPU: no update, no device
        std::vector<Update> u = Updates();
        RunFacts f = Ended(End::Stopped, u);
        u.clear();
        f.updates = u;
        f.device = {};
        f.has_policy = false;
        f.end_message = "Stopped while waiting for the GPU";
        const Header h = BuildHeader(f);
        Same(h.result, "Stopped while waiting for the GPU, before its first update.", "stopped waiting: result");
        Check(h.where_line.empty() && h.policy_line.empty(), "stopped waiting: no device, no policy");
        Same(h.beside, "0 of 30,720 steps", "stopped waiting: beside");
        const auto cards = BuildCards(f);
        const Card* time = FindCard(cards, "##kpi_time");
        Check(time && time->line2 == "no update yet", "stopped waiting: no time yet");
    }
    {  // failed
        std::vector<Update> u = Updates();
        RunFacts f = Ended(End::Failed, u);
        f.end_message = "PPO training failed: out of memory";
        const Header h = BuildHeader(f);
        Same(h.pill, "Failed", "failed: pill");
        Same(h.result, "PPO training failed: out of memory", "failed: the run's words");
        Check(h.result_tone == Tone::Error && h.pill_tone == Tone::Error, "failed: error tone");
        Check(h.failed_term.name.empty() && h.code_words.empty(), "failed: no term's code is at fault");
        f.end_message = "PPO training failed: Reward 'it's tall' failed: Target height (Python bundle a.b), node.py line 13: "
                        "no 'targt'\nTraceback\n  line 13";
        const Header term = BuildHeader(f);
        Same(term.failed_term.name, "it's tall", "failed in a term's code: which");
        Check(term.failed_term.group == 1, "failed in a term's code: a reward");
        f.end_message = "SAC training failed: Observation 'lean' failed: it gave nan for copy 0 (Lean.observe in node.py).";
        Check(BuildHeader(f).failed_term.group == 0 && BuildHeader(f).failed_term.name == "lean",
              "failed in a term's code: an observation");
        Same(term.result, "PPO training failed: Reward 'it's tall' failed: Target height (Python bundle a.b), node.py line 13: "
                          "no 'targt'", "failed in a term's code: one line");
        Same(term.code_words, "Traceback\n  line 13", "failed in a term's code: Python's own words apart");
    }
}

void CheckWhileRunning() {
    {
        std::vector<Update> u = Updates();
        RunFacts f = Training(u);
        f.waiting = "Waiting for the GPU: another training run is using NVIDIA GeForce GTX 1050 Ti";
        const Header h = BuildHeader(f);
        Same(h.pill, "Waiting for the GPU", "waiting: pill");
        Same(h.where_line, f.waiting, "waiting: says why");
        Check(h.where_tone == Tone::Caution, "waiting: caution");
        Check(!h.pause_offered, "waiting: Stop only");
        f.paused = true;
        Check(BuildHeader(f).pause_offered, "paused before the wait keeps Resume");
    }
    {
        std::vector<Update> u = Updates();
        RunFacts f = Training(u);
        Check(BuildHeader(f).pause_offered, "training: Pause offered");
        f.paused = true;
        Same(BuildHeader(f).pill, "Paused", "paused: pill");
    }
    {
        std::vector<Update> u = Updates();
        RunFacts f = Training(u);
        u.clear();
        f.updates = u;
        f.device = {};
        const Header h = BuildHeader(f);
        Same(h.pill, "Starting", "starting: pill");
        Same(h.beside, "0 of 30,720 steps", "starting: beside");
        const auto cards = BuildCards(f);
        const Card* ret = FindCard(cards, "##kpi_return");
        Check(ret && ret->value == "\xE2\x80\x94" && ret->line2 == "no episode finished yet", "starting: no return yet");
    }
    {  // the chosen GPU failed its check and the run fell back to the CPU
        std::vector<Update> u = Updates();
        RunFacts f = Training(u);
        f.device.requested_backend = "arrayfire_cuda";
        f.device.fallback = true;
        f.device.error = "kernel launch failed";
        f.device_note = "Trained on the CPU: the chosen CUDA device failed its check.";
        const Header h = BuildHeader(f);
        Same(h.where_line,
             "Runs on the CPU (Intel, ArrayFire CPU)" + kDot + "fallback: the chosen CUDA device 0 failed its check" + kDot +
                 "compatibility policy",
             "fallback: where");
        Check(h.where_tone == Tone::Caution && h.note_tone == Tone::Caution, "fallback: caution");
        Same(Detail(h, "Device note"), f.device_note, "fallback: note in the details");
    }
    {  // a falling return
        std::vector<Update> u = Updates();
        RunFacts f = Training(u);
        u.back().mean_return = 10;
        const auto cards = BuildCards(f);
        const Card* ret = FindCard(cards, "##kpi_return");
        Check(ret && ret->direction == -1 && ret->change_tone == Tone::Caution && ret->change == "13.8 since update 2",
              "falling return: down and caution");
    }
    {  // no reference for these settings
        std::vector<Update> u = Updates();
        RunFacts f = Training(u);
        f.reference_label.clear();
        f.reference_now.reset();
        Same(Detail(BuildHeader(f), "Reference"), "none recorded for these settings", "no reference: details");
        const auto cards = BuildCards(f);
        const Card* ret = FindCard(cards, "##kpi_return");
        Check(ret && ret->line3.empty(), "no reference: no line");
    }
}

void CheckScriptAndEmpty() {
    RunFacts none;
    const Header h = BuildHeader(none);
    Same(h.pill, "No run yet", "no run: pill");
    Check(!h.hint.empty() && BuildCards(none).empty(), "no run: a hint, no cards");

    const std::vector<double> rewards{10, 20, 15}, lengths{100, 200, 150}, losses{0.5, 0.25};
    RunFacts s;
    s.script_rewards = rewards;
    s.script_lengths = lengths;
    s.script_policy_losses = losses;
    const Header sh = BuildHeader(s);
    Same(sh.pill, "From a script", "script: pill");
    Same(sh.beside, "3 episodes reported", "script: beside");
    Check(!sh.show_progress && sh.details.empty(), "script: no progress, no details");
    s.script_recent = true;
    Same(BuildHeader(s).pill, "Reporting", "script: reporting while values arrive");
    const auto cards = BuildCards(s);
    Check(cards.size() == 3, "script: three cards");
    if (cards.size() == 3) {
        Same(cards[0].value, "15.00", "script: last reward");
        Same(cards[0].line2, "best 20.00" + kDot + "mean 15.00", "script: best and mean");
        Same(cards[1].line2, "mean 150", "script: mean length");
        Same(cards[2].line2, "2 reported", "script: policy losses");
    }

    // A script that reported only NaN: no figure, nothing made up
    const std::vector<double> nan_rewards{NAN, NAN};
    RunFacts n;
    n.script_rewards = nan_rewards;
    const auto nan_cards = BuildCards(n);
    Check(nan_cards.size() == 3 && nan_cards[0].value == "\xE2\x80\x94" && nan_cards[0].line2.empty(),
          "script: NaN rewards show a dash, no best");
}

void CheckTimeAndCsv() {
    Same(Duration(46.5), "46.5 s", "duration: tenths");
    Same(Duration(23.0), "23 s", "duration: no .0");
    Same(Duration(115.06), "1 m 55 s", "duration: minutes");
    Same(Duration(59.96), "1 m 0 s", "duration: rounds into a minute");
    Same(Duration(7500), "2 h 5 m", "duration: hours");

    std::vector<Update> u(2);
    u[0].update = 1;
    u[0].steps = 256;
    u[0].policy_loss = -0.0136;
    u[0].value_loss = 13.5;
    u[0].entropy = 0.69;
    u[0].approx_kl = 0.0071;
    u[0].clip_fraction = 0.1;
    u[0].steps_per_second = 1280;
    u[1] = u[0];
    u[1].update = 2;
    u[1].steps = 512;
    u[1].mean_return = u[1].mean_length = 23.5;
    u[1].explained_variance = 0.25;
    u[1].reached_target = true;
    Same(UpdatesCsv(u),
         "update,steps,mean_return,mean_episode_length,policy_loss,value_loss,entropy,approx_kl,clip_fraction,"
         "explained_variance,action_std,steps_per_second,reached_target\n"
         "1,256,,,-0.0136,13.5,0.69,0.0071,0.1,,,1280,0\n"
         "2,512,23.5,23.5,-0.0136,13.5,0.69,0.0071,0.1,0.25,,1280,1\n",
         "updates CSV");
    // The learning rate is the last column, when the updates have it
    u[1].learning_rate = 0.00025;
    Same(UpdatesCsv(u),
         "update,steps,mean_return,mean_episode_length,policy_loss,value_loss,entropy,approx_kl,clip_fraction,"
         "explained_variance,action_std,steps_per_second,reached_target,learning_rate\n"
         "1,256,,,-0.0136,13.5,0.69,0.0071,0.1,,,1280,0,\n"
         "2,512,23.5,23.5,-0.0136,13.5,0.69,0.0071,0.1,0.25,,1280,1,0.00025\n",
         "updates CSV with the learning rate");
    Check(TrainingSeconds(u) > 0.3999 && TrainingSeconds(u) < 0.4001, "training seconds: each update's steps at its speed");
}

// A SAC, TD3 or DQN run: reports by step, the learner's own cards
void CheckOffPolicy() {
    // Two reports of 1,000 steps: random steps until 1,500, then 500 updates
    std::vector<Update> reports(2);
    reports[0].update = 1;
    reports[0].steps = 1000;
    reports[0].steps_per_second = 500;
    reports[0].ent_coef = 1.0;
    reports[0].buffer_size = 1000;
    reports[0].buffer_capacity = 4000;
    reports[0].buffer_bytes = 4000000;
    reports[1] = reports[0];
    reports[1].update = 2;
    reports[1].steps = 2000;
    reports[1].mean_return = reports[1].mean_length = 42.0;
    reports[1].gradient_steps = reports[1].averaged = 500;
    reports[1].critic_loss = 0.125;
    reports[1].actor_loss = -3.5;
    reports[1].mean_q = 3.25;
    reports[1].ent_coef = 0.5;
    reports[1].buffer_size = 2000;

    RunFacts f;
    f.ppo = true;
    f.learner = "SAC";
    OffPolicySettings o;
    o.learning_starts = 1500;
    o.target_entropy = -1.0f;
    o.memory_place = "the GPU";
    f.off_policy = o;
    f.environment = "InvertedPendulum-v5";
    f.total_steps = 4000;
    f.target = NAN;
    f.running = true;
    f.device = Cpu();
    f.updates = reports;

    const Header h = BuildHeader(f);
    Same(h.run_line, "SAC on InvertedPendulum-v5 \xC3\x97 1", "off-policy: the learner in the run line");
    Same(h.beside, "2,000 of 4,000 steps" + kDot + "500 updates" + kDot + "learning started at 1,500 (random steps before)",
         "off-policy: steps, updates and the random steps beside the pill");
    std::vector<Card> cards = BuildCards(f);
    std::string ids;
    for (const auto& c : cards) ids += c.id + " ";
    Same(ids, "##kpi_return ##kpi_critic ##kpi_actor ##kpi_alpha ##kpi_buffer ##kpi_length ##kpi_speed ##kpi_time ",
         "SAC: its cards in order");
    if (const Card* critic = FindCard(cards, "##kpi_critic")) {
        Same(critic->value, "0.125", "SAC: critic loss");
        Same(critic->line2, "both Q networks, last 500 updates", "SAC: what the critic loss averages");
    }
    if (const Card* actor = FindCard(cards, "##kpi_actor")) Same(actor->line2, "mean Q 3.25", "SAC: mean Q");
    if (const Card* alpha = FindCard(cards, "##kpi_alpha")) {
        Same(alpha->value, "0.5", "SAC: the last entropy weight");
        Same(alpha->line2, "learned (started at 1) \xC2\xB7 target -1", "SAC: entropy weight detail");
    }
    if (const Card* buffer = FindCard(cards, "##kpi_buffer")) Same(buffer->value, "50 %", "replay buffer: share held");
    if (const Card* speed = FindCard(cards, "##kpi_speed"))
        Same(speed->line2, "steps a second (one update each)", "off-policy: speed detail");

    // Before learning starts: no loss yet, the critic card says when it starts
    RunFacts early = f;
    const std::vector<Update> first(reports.begin(), reports.begin() + 1);
    early.updates = first;
    cards = BuildCards(early);
    if (const Card* critic = FindCard(cards, "##kpi_critic")) {
        Same(critic->value, "\xE2\x80\x94", "before learning: no critic loss");
        Same(critic->line2, "learning starts at 1,500", "before learning: when it starts");
    }

    // TD3: Exploration in place of the entropy weight
    RunFacts td3 = f;
    td3.learner = "TD3";
    td3.off_policy->td3 = true;
    cards = BuildCards(td3);
    Check(FindCard(cards, "##kpi_noise") && !FindCard(cards, "##kpi_alpha"), "TD3: exploration, no entropy weight");

    // Only the latest batch can warn. Reaching both bounds can be deliberate.
    auto samples = reports;
    samples.back().policy_health = cyxwiz::rl::PolicyHealth{64, 2, 1.0f, 0.5f, 0.5f, 2.0f, 2.0f, 0.25f};
    RunFacts probe = f;
    probe.updates = samples;
    cards = BuildCards(probe);
    const auto* balanced = FindCard(cards, "##kpi_actor");
    Check(balanced && balanced->change.empty() && balanced->line3 == "100.0% near limits" &&
              balanced->tooltip.find("Sampled actions") != std::string::npos, "SAC can reach both limits");
    probe.off_policy->td3 = true;
    samples.back().policy_health->upper = 1.0f;
    cards = BuildCards(probe);
    const auto* actor = FindCard(cards, "##kpi_actor");
    const auto* critic = FindCard(cards, "##kpi_critic");
    Check(actor && actor->change_tone == Tone::Caution && actor->change == "Check action bias" &&
              actor->line2 == "mean Q 3.25", "TD3 warns without losing mean Q");
    Check(critic && critic->line3 == "Mean Q gap 0.25" && critic->tooltip.find("Q1 2") != std::string::npos,
          "critic disagreement and values");
    const auto csv = UpdatesCsv(samples, true);
    Check(csv.find("concentrated,q1,q2,critic_gap") != std::string::npos &&
              csv.find(",64,2,1,0.5,1,1,2,2,0.25") != std::string::npos, "health samples exported");
    samples.back().policy_health.reset();
    cards = BuildCards(probe);
    actor = FindCard(cards, "##kpi_actor");
    Check(actor && actor->change.empty() && actor->line3.empty(), "no stale warning without a policy update");
    Check(UpdatesCsv(samples, true).find("critic_gap") == std::string::npos, "unchanged legacy export");
    samples.back().learning_rate = 0.00025;
    Same(UpdatesCsv(samples, true),
         "report,steps,gradient_steps,mean_return,mean_episode_length,critic_loss,actor_loss,mean_q,ent_coef,"
         "exploration_rate,buffer_size,steps_per_second,reached_target,learning_rate\n"
         "1,1000,0,,,,,,1,,1000,500,0,\n"
         "2,2000,500,42,42,0.125,-3.5,3.25,0.5,,2000,500,0,0.00025\n",
         "a report's learning rate is its last column");

    // DQN: loss, exploration and mean Q of the chosen actions
    RunFacts dqn = f;
    dqn.learner = "DQN";
    dqn.off_policy->dqn = true;
    cards = BuildCards(dqn);
    ids.clear();
    for (const auto& c : cards) ids += c.id + " ";
    Same(ids, "##kpi_return ##kpi_loss ##kpi_epsilon ##kpi_q ##kpi_buffer ##kpi_length ##kpi_speed ##kpi_time ",
         "DQN: its cards in order");
    if (const Card* loss = FindCard(cards, "##kpi_loss")) Same(loss->line2, "Huber, last 500 updates", "DQN: loss detail");

    // Stopped: by its step, not an update
    RunFacts stopped = f;
    stopped.running = false;
    stopped.end = End::Stopped;
    Same(BuildHeader(stopped).result, "Stopped at step 2,000, 2,000 of 4,000 steps.", "off-policy: stopped at its step");

    Same(UpdatesCsv(reports, true).substr(0, 39), "report,steps,gradient_steps,mean_return", "off-policy: CSV columns");

    // Stop's hover text: a run that writes checkpoints is saved where it stops and can go on
    Same(StopHelp(false, true),
         "Stops after the update in progress and saves a resume checkpoint. The policy so far stays to play or save, "
         "and Train > Resume a run... goes on with the run.",
         "stop: a PPO run that writes checkpoints");
    Same(StopHelp(true, true),
         "Stops after the step in progress and saves a resume checkpoint. The policy so far stays to play or save, "
         "and Train > Resume a run... goes on with the run.",
         "stop: a SAC, TD3 or DQN run stops after a step");
    Same(StopHelp(false, false),
         "Stops after the update in progress; the policy so far stays to play or save. The run writes no resume "
         "checkpoints (Keep resume checkpoints is 0 on its learner node), so it cannot go on later.",
         "stop: a run that writes no checkpoints");
    Same(StopHelp(true, false).substr(0, 33), "Stops after the step in progress;", "stop: off-policy without checkpoints");
}

// Where the return comes from (TOFIX257 A3): the walking task's run on screen (2026-12-14): mean
// return 1147.6 from four reward terms, 97 of the last 100 episodes cut at the step limit
void CheckReturnParts() {
    const std::string times = " \xC3\x97 ";
    const std::vector<RewardTerm> terms = {{"forward", "travel_speed" + times + "2"},
                                           {"alive", times.substr(1) + "0.2"},
                                           {"upright", "up_direction" + times + "0.2"},
                                           {"smooth", "action_rate" + times + "-0.01"}};
    const std::vector<EndingShare> endings = {{"time limit", 0.97}, {"tipped_over", 0.02}, {"too_low", 0.01}};
    std::vector<Update> u(3);
    for (int i = 0; i < 3; ++i) {
        u[i].update = i + 1;
        u[i].steps = 4096.0 * (i + 1);
        u[i].steps_per_second = 4259;
    }
    u[1].mean_return = 310.5;
    u[1].reward_terms = {250.0, 40.25, 30.5, -10.25};
    u[2].mean_return = 1147.6;
    u[2].reward_terms = {961.9, 97.2, 94.8, -6.3};
    RunFacts f;
    f.ppo = true;
    f.environment = "Go1Walk";
    f.running = true;
    f.device = Cpu();
    f.updates = u;
    f.reward_terms = terms;
    f.endings = endings;

    const ReturnParts parts = BuildReturnParts(f);
    Check(parts.Shown(), "return parts: shown for an environment that names its terms");
    Same(parts.title, "Where the return comes from", "return parts: title");
    Same(parts.subtitle, "each reward term's part of an episode, mean of the last 100", "return parts: subtitle");
    Check(parts.rows.size() == 4, "return parts: a row per term, no other row when the terms add up");
    if (parts.rows.size() == 4) {
        const auto& forward = parts.rows[0];
        const auto& smooth = parts.rows[3];
        Same(forward.name + "|" + forward.note + "|" + forward.value + "|" + forward.share,
             "forward|travel_speed" + times + "2|+961.9|83 %", "return parts: the largest term");
        Same(parts.rows[1].value + "|" + parts.rows[1].share + "|" + parts.rows[2].value + "|" + parts.rows[2].share,
             "+97.2|8 %|+94.8|8 %", "return parts: the smaller gains");
        Same(smooth.name + "|" + smooth.value + "|" + smooth.share, "smooth|-6.3|1 %", "return parts: a cost");
        Check(forward.bar == 1.0 && std::abs(parts.rows[1].bar - 97.2 / 961.9) < 1e-12 && smooth.bar == -1.0,
              "return parts: bars over the longest on their side of zero");
        Check(forward.series == 0 && smooth.series == 3, "return parts: a term's colour is its place in the list");
        Check(std::abs(parts.zero - 6.3 / (961.9 + 6.3)) < 1e-12, "return parts: zero sits where the longest loss ends");
    }
    Same(parts.total_label + " " + parts.total, "Mean return 1147.6", "return parts: the sum row is the mean return");
    Same(parts.endings_label, "How episodes ended (last 100)", "return parts: endings label");
    Check(parts.endings == std::vector<std::string>({"time limit 97 %", "tipped_over 2 %", "too_low 1 %"}),
          "return parts: each ending's share");

    // Terms that do not add up to the return: the rest is shown, never hidden
    u[2].mean_return = 1200.0;
    const ReturnParts short_parts = BuildReturnParts(f);
    Check(short_parts.rows.size() == 5 && short_parts.rows[4].name == "other" && short_parts.rows[4].value == "+52.4" &&
              short_parts.rows[4].series == -1 && short_parts.total == "1200.0",
          "return parts: reward outside the named terms gets a row of its own");
    u[2].mean_return = 1147.6;

    // Nothing but costs, and a term at zero
    u[2].reward_terms = {0.0, -4.0, -1.0, 0.0};
    u[2].mean_return = -5.0;
    const ReturnParts costs = BuildReturnParts(f);
    Check(costs.rows.size() == 4 && costs.zero == 1.0 && costs.rows[0].value == "0.0" && costs.rows[0].bar == 0.0 &&
              costs.rows[1].bar == -1.0 && costs.rows[2].bar == -0.25 && costs.rows[1].share == "80 %" &&
              costs.rows[0].share == "0 %",
          "return parts: only costs put zero at the right; a term at zero has no bar");
    u[2].reward_terms = {961.9, 97.2, 94.8, -6.3};
    u[2].mean_return = 1147.6;

    // The chart: a line per term, from the updates that have the parts
    const TermSeries series = BuildTermSeries(f);
    Check(series.names == std::vector<std::string>({"forward", "alive", "upright", "smooth"}) &&
              series.steps == std::vector<double>({8192.0, 12288.0}) && series.values.size() == 4 &&
              series.values[0] == std::vector<double>({250.0, 961.9}) &&
              series.values[3] == std::vector<double>({-10.25, -6.3}),
          "term series: by environment step, without the update before the first finished episode");

    const std::vector<RewardTerm> twins = {{"alive", ""}, {"alive", ""}, {"alive (2)", ""}, {"alive", ""}};
    f.reward_terms = twins;
    Check(BuildTermSeries(f).names == std::vector<std::string>({"alive", "alive (2)", "alive (2) (2)", "alive (3)"}),
          "term series: terms of one name get lines of their own");
    f.reward_terms = terms;

    // The CSV: a column per term after the others
    const std::string csv = UpdatesCsv(u, false, terms);
    Check(csv.find("steps_per_second,reached_target,reward_forward,reward_alive,reward_upright,reward_smooth\n") !=
              std::string::npos,
          "updates CSV: a column per reward term");
    Check(csv.find("\n1,4096,,,0,0,0,0,0,,,4259,0,,,,\n") != std::string::npos &&
              csv.find(",4259,0,961.9,97.2,94.8,-6.3\n") != std::string::npos,
          "updates CSV: the parts at each update, empty before the first finished episode");
    const std::vector<RewardTerm> odd = {{"a,b", ""}, {"say \"hi\"", ""}};
    Check(UpdatesCsv(u, true, odd).find("reached_target,\"reward_a,b\",\"reward_say \"\"hi\"\"\"\n") != std::string::npos,
          "updates CSV: a term name with a comma or a quote is quoted");

    // An environment that names nothing, and a run before its first update
    f.reward_terms = {};
    f.endings = {};
    Check(!BuildReturnParts(f).Shown() && BuildTermSeries(f).steps.empty(), "return parts: none without named terms");
    f.reward_terms = terms;
    f.updates = {};
    Check(!BuildReturnParts(f).Shown(), "return parts: none before the first update");
    // Endings without terms
    f.updates = u;
    f.reward_terms = {};
    f.endings = endings;
    const ReturnParts only_endings = BuildReturnParts(f);
    Check(only_endings.Shown() && only_endings.rows.empty() && only_endings.endings.size() == 3 &&
              only_endings.total.empty() && only_endings.title.empty() && only_endings.subtitle.empty(),
          "return parts: an environment that names only its endings shows only them, with no title about reward terms");
}

// A plugin that stops waits for a Check task that is making copies of its environment
class SlowProvider final : public cyxwiz::plugin::IEnvironmentProvider {
public:
    std::vector<cyxwiz::plugin::PluginEnvironmentInfo> GetEnvironments() override {
        cyxwiz::plugin::PluginEnvironmentInfo info;
        info.id = "Slow-v0";
        info.name = "Slow";
        info.observation = {{"State", 1}};
        info.actions = {{.low = -1.0f, .high = 1.0f}};
        return {info};
    }
    cyxwiz::plugin::PluginEnvironmentCreateResult CreateEnvironments(const std::string&,
                                                                     const std::map<std::string, std::string>&,
                                                                     int) override {
        inside = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        inside = false;
        return {nullptr, "It makes none."};
    }
    std::atomic<bool> inside{false};
};

void CheckCardLetsGoOfItsPlugin() {
    SlowProvider provider;
    auto& registry = cyxwiz::plugin::PluginEnvironmentRegistry::Instance();
    const cyxwiz::plugin::PluginEnvironments offered(provider);
    Check(registry.Register("com.example.slow", offered.Api(), nullptr).listed == 1, "the slow environment is there");
    {
        ::gui::RLCheckCard card;
        card.StopIfUses([](const std::string&) { return true; });  // no check yet: nothing to wait for
        cyxwiz::rl_rules::Page page;
        page.title = "Slow";
        page.target.key = "com.example.slow:Slow-v0";
        card.Start(page);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!provider.inside && std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        Check(provider.inside, "check card: the check makes its copies");
        card.StopIfUses([](const std::string& key) { return key.rfind("com.example.other:", 0) == 0; });
        Check(provider.inside, "check card: another plugin's stop does not wait for the check");
        card.StopIfUses([](const std::string& key) { return key.rfind("com.example.slow:", 0) == 0; });
        Check(!provider.inside, "check card: its own plugin's stop waits until the check is out of the plugin");
    }
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    registry.RemoveByPlugin("com.example.slow");
}

}  // namespace

int main() {
    CheckCardLetsGoOfItsPlugin();
    CheckReturnParts();
    CheckTraining();
    CheckEnds();
    CheckWhileRunning();
    CheckScriptAndEmpty();
    CheckTimeAndCsv();
    CheckOffPolicy();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("RL dashboard presentation passed\n");
    return EXIT_SUCCESS;
}
