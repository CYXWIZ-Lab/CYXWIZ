// Hyperparameter search logic (TOFIX178 T3) with a stand-in trial function:
// a known smooth score of the sampled values, so the search itself is what
// is tested (real trials train through RunTrial: test_trial_runner).
// - each parameter becomes a node property change of the trial;
// - Grid runs every combination, Random max_trials;
// - a failed trial is kept and the search goes on; three in a row stop it;
//   the search says why it ended (all trials, Stop, three failures);
// - no trial function, or a parameter without a node property: no start;
// - Bayesian (Gaussian process + expected improvement) beats Random on the
//   same budget, over several seeds;
// - the CSV has a row per trial and marks the best.
#include "../src/core/hyperparam_search.h"
#include "../src/core/run_measure.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

using namespace cyxwiz;

namespace {

int g_failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    if (!ok) ++g_failures;
}

constexpr int kOptimizer = 7;
constexpr int kDense = 3;

// A bowl with its floor at learning rate 0.003 (log scale) and 96 units.
float Bowl(float lr, float units) {
    const float a = (std::log10(lr) - std::log10(0.003f)) / 2.0f;
    const float b = (units - 96.0f) / 112.0f;
    return 0.2f + a * a + b * b;
}

TrialOutcome BowlTrial(const std::vector<TrialChange>& changes, const TrialCallbacks& callbacks) {
    float lr = 0.0f, units = 0.0f;
    for (const auto& c : changes) {
        if (c.node_id == kOptimizer && c.property == "learning_rate") lr = std::stof(c.value);
        if (c.node_id == kDense && c.property == "units") units = std::stof(c.value);
    }
    if (callbacks.on_epoch) callbacks.on_epoch({1, 1, 1.0f, Bowl(lr, units), 0.5f});
    TrialOutcome o;
    o.ok = true;
    o.epochs = 1;
    o.score.has_validation = true;
    o.score.val_loss = Bowl(lr, units);
    return o;
}

SearchConfig BowlConfig(SearchStrategy strategy, int trials, unsigned seed) {
    SearchConfig config;
    config.strategy = strategy;
    config.max_trials = trials;
    config.random_seed = seed;
    auto lr = SearchParameter::LogScale("learning rate", 1e-4f, 1e-1f);
    lr.node_id = kOptimizer;
    lr.property = "learning_rate";
    auto units = SearchParameter::Discrete("Dense units", 16, 256, 16);
    units.node_id = kDense;
    units.property = "units";
    config.space.parameters = {lr, units};
    return config;
}

std::vector<TrialResult> RunToEnd(HyperparamSearch& search) {
    if (!search.Start()) return {};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (search.IsRunning()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            std::fprintf(stderr, "Search did not finish within the test deadline\n");
            std::exit(EXIT_FAILURE);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return search.GetResults();
}

float BestLoss(const std::vector<TrialResult>& results) {
    float best = 1e9f;
    for (const auto& r : results)
        if (r.completed) best = std::min(best, r.val_loss);
    return best;
}

}  // namespace

int main() {
    // Completion observers can reenter result getters and can fail without
    // terminating the worker. IsRunning covers the full callback delivery.
    {
        HyperparamSearch search;
        search.SetConfig(BowlConfig(SearchStrategy::Random, 2, 3));
        search.SetTrialFunction(BowlTrial);
        bool observed = false;
        search.SetOnSearchComplete([&](const std::vector<TrialResult>& results) {
            observed = results.size() == 2 && search.GetResults().size() == 2 &&
                       search.GetBestTrialId() >= 0 && search.GetBestResult().completed;
            throw std::runtime_error("observer failure fixture");
        });
        Check(RunToEnd(search).size() == 2 && observed && search.IsComplete(),
              "completion observer can read results; its exception does not abort search");
        search.SetOnSearchComplete({});
        Check(RunToEnd(search).size() == 2, "search can restart after a throwing observer");
    }

    // Non-finite objectives never participate in winner selection, whether
    // minimizing loss or maximizing accuracy, first or later in the run.
    for (bool minimize : {true, false}) {
        for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()}) {
            HyperparamSearch search;
            auto config = BowlConfig(SearchStrategy::Random, 3, 4);
            config.minimize = minimize;
            config.objective = minimize ? "val_loss" : "val_accuracy";
            search.SetConfig(config);
            int calls = 0;
            search.SetTrialFunction([&](const std::vector<TrialChange>&, const TrialCallbacks&) {
                TrialOutcome result;
                result.ok = true;
                result.score.val_loss = result.score.val_accuracy = ++calls == 2 ? 0.5f : invalid;
                return result;
            });
            const auto results = RunToEnd(search);
            Check(results.size() == 3 && !results[0].completed && results[1].completed &&
                      !results[2].completed && search.GetBestTrialId() == 1 &&
                      results[0].error_message.find("non-finite") != std::string::npos,
                  "finite objective wins over first/later NaN or infinity");
        }
    }
    {
        HyperparamSearch search;
        search.SetConfig(BowlConfig(SearchStrategy::Random, 4, 5));
        search.SetTrialFunction([](const std::vector<TrialChange>&, const TrialCallbacks&) {
            TrialOutcome result;
            result.ok = true;
            result.score.val_loss = std::numeric_limits<float>::quiet_NaN();
            return result;
        });
        Check(RunToEnd(search).size() == 3 && search.GetBestTrialId() == -1 &&
                  search.GetEnd() == SearchEnd::Failures,
              "all-invalid objectives have no winner and follow the failed-trial policy");
    }

    // A run with its own measure: the search follows it in its direction, and
    // the CSV has it. A gain below 0 is a value like another.
    for (const char* key : {"si_sdr_gain", "eer"}) {
        const auto measure = std::make_shared<const cyxwiz::RunMeasure>(*cyxwiz::RunMeasureByKey(key));
        HyperparamSearch search;
        auto config = BowlConfig(SearchStrategy::Random, 4, 5);
        config.objective = "val_measure";
        config.minimize = !measure->higher_is_better;
        search.SetConfig(config);
        search.SetTrialFunction([measure, calls = 0](const std::vector<TrialChange>&, const TrialCallbacks&) mutable {
            const float values[] = {-2.0f, 3.0f, -5.0f};
            TrialOutcome result;
            result.ok = true;
            result.score.val_loss = 0.5f - 0.1f * static_cast<float>(calls);
            result.score.val_accuracy = result.score.train_accuracy = cyxwiz::kNoAccuracy;
            result.score.measure = measure;
            if (calls < 3) result.score.val_measure = values[calls];
            ++calls;
            return result;
        });
        const auto results = RunToEnd(search);
        const int best = search.GetBestTrialId();
        const std::string csv = SearchResultsCsv(config, results, best);
        Check(results.size() == 4 && best == (measure->higher_is_better ? 1 : 2) && !results[3].completed &&
                  results[3].error_message.find(measure->none_test) != std::string::npos &&
                  csv.find(std::string(",train_accuracy,val_") + key + ",epochs") != std::string::npos &&
                  csv.find(",0.4,,0,0,0,,3,") != std::string::npos,
              std::string("searched by ") + measure->name + " the best trial is number " + std::to_string(best + 1));
    }

    // A run whose loss counts no accuracy: searched by its loss, refused by
    // its accuracy, and none written down.
    for (const bool by_loss : {true, false}) {
        HyperparamSearch search;
        auto config = BowlConfig(SearchStrategy::Random, 2, 5);
        config.minimize = by_loss;
        config.objective = by_loss ? "val_loss" : "val_accuracy";
        search.SetConfig(config);
        search.SetTrialFunction([](const std::vector<TrialChange>&, const TrialCallbacks&) {
            TrialOutcome result;
            result.ok = true;
            result.score.val_loss = result.score.train_loss = 0.5f;
            result.score.val_accuracy = result.score.train_accuracy = cyxwiz::kNoAccuracy;
            return result;
        });
        const auto results = RunToEnd(search);
        if (by_loss)
            Check(results.size() == 2 && results[0].completed &&
                      SearchResultsCsv(config, results, 0).find("0.5,,0,0,0.5,,") != std::string::npos,
                  "a run without an accuracy is searched by its loss, and the CSV leaves its accuracies empty");
        else
            Check(results.size() == 2 && !results[0].completed && search.GetBestTrialId() == -1 &&
                      results[0].error_message.find("counts no accuracy") != std::string::npos,
                  "searching it by accuracy says why it cannot");
    }

    // Invalid scalar domains and overflowing grids are refused before sampling.
    {
        auto config = BowlConfig(SearchStrategy::Grid, 0, 1);
        auto original = config.space;
        config.space.parameters[0].min_value = std::numeric_limits<float>::quiet_NaN();
        Check(!config.space.IsValid() && config.space.GetTotalCombinations() == 0, "NaN bounds are rejected");
        config.space = original;
        config.space.parameters[1].step = 0;
        Check(!config.space.IsValid(), "zero discrete step is rejected");
        config.space.parameters[1].step = 0.5f;
        Check(!config.space.IsValid(), "fractional integer-parameter step is rejected");
        config.space.parameters[1].step = std::numeric_limits<float>::infinity();
        Check(!config.space.IsValid(), "infinite discrete step is rejected");
        config.space.parameters.clear();
        for (int i = 0; i < 16; ++i) {
            auto p = SearchParameter::Categorical("choice" + std::to_string(i), std::vector<std::string>(16, "x"));
            p.node_id = i;
            p.property = "choice";
            config.space.parameters.push_back(p);
        }
        HyperparamSearch search;
        search.SetConfig(config);
        search.SetTrialFunction(BowlTrial);
        Check(config.space.GetTotalCombinations() == 0 && config.space.IsValid() && !search.Start(),
              "overflowing grid is rejected instead of completing zero trials");
        config.strategy = SearchStrategy::Random;
        config.max_trials = 1;
        search.SetConfig(config);
        search.SetTrialFunction([](const std::vector<TrialChange>&, const TrialCallbacks&) {
            TrialOutcome outcome;
            outcome.ok = true;
            outcome.score.val_loss = 1.0f;
            return outcome;
        });
        Check(RunToEnd(search).size() == 1,
              "random sampling does not require the full Cartesian grid to fit in memory");
        config = BowlConfig(SearchStrategy::Random, 1, 1);
        config.max_time_seconds = std::numeric_limits<float>::quiet_NaN();
        search.SetConfig(config);
        Check(!search.Start(), "NaN time budget is rejected");
    }

    // An active trial sees the wall-clock deadline through cooperative cancellation;
    // expiration on the only/final trial must still report TimeLimit. The budget
    // counts from Start(), and a loaded PC can take over half a second to start the
    // search thread: the budgets here leave room for that.
    {
        HyperparamSearch search;
        auto config = BowlConfig(SearchStrategy::Random, 1, 9);
        config.max_time_seconds = 2.0f;
        search.SetConfig(config);
        bool cancelled = false;
        search.SetTrialFunction([&](const std::vector<TrialChange>&, const TrialCallbacks& callbacks) {
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            while (!callbacks.should_cancel() && std::chrono::steady_clock::now() < limit)
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            cancelled = callbacks.should_cancel();
            TrialOutcome result;
            result.error = "cancelled";
            return result;
        });
        const auto results = RunToEnd(search);
        Check(cancelled && results.size() == 1 && search.GetEnd() == SearchEnd::TimeLimit &&
                  results[0].error_message == "Search time limit reached",
              "active/final trial observes cancellation and search reports its time limit");
    }
    {
        HyperparamSearch search;
        auto config = BowlConfig(SearchStrategy::Random, 2, 9);
        config.max_time_seconds = 2.0f;
        search.SetConfig(config);
        search.SetTrialFunction(BowlTrial);
        search.SetOnTrialComplete([&](const TrialResult&) { search.Pause(); });
        Check(RunToEnd(search).size() == 1 && search.GetEnd() == SearchEnd::TimeLimit,
              "paused search includes pause time in its budget and expires without Resume");
    }
    {
        HyperparamSearch search;
        search.SetConfig(BowlConfig(SearchStrategy::Random, 2, 9));
        search.SetTrialFunction([&](const std::vector<TrialChange>&, const TrialCallbacks& callbacks) {
            search.Stop();
            Check(callbacks.should_cancel(), "manual stop reaches the active trial");
            return TrialOutcome{};
        });
        Check(RunToEnd(search).empty() && search.GetEnd() == SearchEnd::Stopped,
              "manual cancellation keeps its distinct stopped reason");
    }

    // Changes: the values as node properties, units as a whole number.
    {
        SearchSpace space = BowlConfig(SearchStrategy::Random, 1, 1).space;
        const auto changes = TrialChangesFor(space, {{"learning rate", 0.0025f}, {"Dense units", 96.0f}}, {});
        Check(changes.size() == 2 && changes[0].node_id == kOptimizer && changes[0].property == "learning_rate" &&
                  changes[0].value == "0.0025" && changes[1].node_id == kDense && changes[1].value == "96",
              "values become node property changes");
    }

    // No start without a trial function or a target.
    {
        HyperparamSearch search;
        search.SetConfig(BowlConfig(SearchStrategy::Random, 3, 1));
        Check(!search.Start(), "no trial function: no start");
        auto config = BowlConfig(SearchStrategy::Random, 3, 1);
        config.space.parameters[0].node_id = -1;
        search.SetConfig(config);
        search.SetTrialFunction(BowlTrial);
        Check(!search.Start(), "a parameter without a node property: no start");
    }

    // Grid and Random run their trials and report progress.
    {
        HyperparamSearch search;
        auto config = BowlConfig(SearchStrategy::Grid, 0, 1);
        config.space.parameters[0] = SearchParameter::Categorical("optimizer", {"Adam", "SGD"});
        config.space.parameters[0].node_id = kOptimizer;
        config.space.parameters[0].property = "learning_rate";  // stand-in: any property
        search.SetConfig(config);
        search.SetTrialFunction([](const std::vector<TrialChange>&, const TrialCallbacks&) {
            TrialOutcome o;
            o.ok = true;
            o.score.has_validation = true;
            o.score.val_loss = 1.0f;
            return o;
        });
        const auto results = RunToEnd(search);
        Check(results.size() == 2 * 16, "grid runs every combination: " + std::to_string(results.size()));

        HyperparamSearch random;
        random.SetConfig(BowlConfig(SearchStrategy::Random, 12, 3));
        random.SetTrialFunction(BowlTrial);
        int progress = 0;
        random.SetOnTrialProgress([&](int, int, float, float) { ++progress; });
        Check(RunToEnd(random).size() == 12 && progress == 12, "random runs max_trials and reports each epoch");
    }

    // Failures: kept, the search goes on; three in a row stop it.
    {
        HyperparamSearch search;
        search.SetConfig(BowlConfig(SearchStrategy::Random, 10, 5));
        int calls = 0;
        search.SetTrialFunction([&](const std::vector<TrialChange>& c, const TrialCallbacks& cb) {
            ++calls;
            if (calls == 2) {
                TrialOutcome o;
                o.error = "the changed graph does not compile";
                return o;
            }
            return BowlTrial(c, cb);
        });
        const auto results = RunToEnd(search);
        Check(results.size() == 10 && !results[1].completed && results[1].error_message.find("compile") != std::string::npos,
              "a failed trial is kept with its error and the search goes on");
        Check(search.GetEnd() == SearchEnd::AllTrials, "it ended with all its trials run");

        HyperparamSearch broken;
        broken.SetConfig(BowlConfig(SearchStrategy::Random, 10, 5));
        broken.SetTrialFunction([](const std::vector<TrialChange>&, const TrialCallbacks&) {
            TrialOutcome o;
            o.error = "the graph has no validation part to score the trial on";
            return o;
        });
        Check(RunToEnd(broken).size() == 3, "three failures in a row stop the search");
        Check(broken.GetEnd() == SearchEnd::Failures, "and it says so");

        // Stop keeps the trials done and says the search was stopped.
        HyperparamSearch stopped;
        stopped.SetConfig(BowlConfig(SearchStrategy::Random, 10, 5));
        int runs = 0;
        stopped.SetTrialFunction([&](const std::vector<TrialChange>& c, const TrialCallbacks& cb) {
            if (++runs == 3) stopped.Stop();
            return BowlTrial(c, cb);
        });
        Check(RunToEnd(stopped).size() == 3 && stopped.GetEnd() == SearchEnd::Stopped,
              "Stop keeps the trials done and ends as stopped");
    }

    // Bayesian beats Random on the same budget (mean best over seeds).
    {
        constexpr int kTrials = 18;
        float bayes_sum = 0.0f, random_sum = 0.0f;
        int bayes_wins = 0;
        for (unsigned seed = 1; seed <= 8; ++seed) {
            HyperparamSearch bayes, random;
            bayes.SetConfig(BowlConfig(SearchStrategy::Bayesian, kTrials, seed));
            random.SetConfig(BowlConfig(SearchStrategy::Random, kTrials, seed));
            bayes.SetTrialFunction(BowlTrial);
            random.SetTrialFunction(BowlTrial);
            const float b = BestLoss(RunToEnd(bayes));
            const float r = BestLoss(RunToEnd(random));
            bayes_sum += b;
            random_sum += r;
            if (b <= r) ++bayes_wins;
        }
        char line[160];
        std::snprintf(line, sizeof(line), "Bayesian beats Random: mean best excess %.4f vs %.4f, %d of 8 seeds",
                      bayes_sum / 8.0f - 0.2f, random_sum / 8.0f - 0.2f, bayes_wins);
        Check(bayes_sum < random_sum && bayes_wins >= 5, line);
    }

    // CSV: a row per trial, the best marked, a failed trial's error quoted.
    {
        SearchConfig config = BowlConfig(SearchStrategy::Random, 2, 1);
        TrialResult good;
        good.trial_id = 0;
        good.completed = true;
        good.parameters = {{"learning rate", 0.01f}, {"Dense units", 64.0f}};
        good.val_loss = 0.5f;
        TrialResult bad;
        bad.trial_id = 1;
        bad.parameters = {{"learning rate", 0.02f}, {"Dense units", 32.0f}};
        bad.error_message = "failed, badly";
        const std::string csv = SearchResultsCsv(config, {good, bad}, 0);
        Check(csv.rfind("trial,best,learning rate,Dense units,val_loss", 0) == 0, "CSV header names the parameters");
        Check(csv.find("\n1,yes,0.01,64,0.5,") != std::string::npos, "the best trial is marked");
        Check(csv.find("\"failed, badly\"") != std::string::npos, "a failed trial's error is quoted");
    }

    if (g_failures) {
        std::printf("%d hyperparameter search checks failed\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("Hyperparameter search passed\n");
    return EXIT_SUCCESS;
}
