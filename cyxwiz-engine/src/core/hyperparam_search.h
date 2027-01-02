#pragma once

#include <string>
#include <vector>
#include <map>
#include <functional>
#include <atomic>
#include <mutex>
#include <memory>
#include <thread>
#include <limits>
#include <random>
#include <chrono>

#include "trial_runner.h"

namespace cyxwiz {

// Parameter types for search space
enum class ParamType {
    Continuous,   // float range (e.g., learning_rate: 1e-5 to 1e-1)
    Discrete,     // integer range (e.g., batch_size: 16 to 128)
    Categorical,  // options list (e.g., optimizer: ["SGD", "Adam", "AdamW"])
    LogScale      // log-uniform (e.g., learning_rate with log scale)
};

// Single search parameter definition
struct SearchParameter {
    std::string name;
    ParamType type = ParamType::Continuous;

    // The node property a trial sets to the sampled value (trial_runner.h:
    // a layer's, the optimizer's, the scheduler's, the DataLoader's batch
    // size / epochs). Every parameter of a search names one.
    int node_id = -1;
    std::string property;

    // For continuous/discrete/logscale
    float min_value = 0.0f;
    float max_value = 1.0f;
    float step = 0.0f;  // 0 = continuous, >0 = discrete step

    // For categorical
    std::vector<std::string> options;

    // Current sampled value
    float current_value = 0.0f;
    std::string current_option;

    // Constructor helpers
    static SearchParameter Continuous(const std::string& name, float min, float max);
    static SearchParameter Discrete(const std::string& name, int min, int max, int step = 1);
    static SearchParameter LogScale(const std::string& name, float min, float max);
    static SearchParameter Categorical(const std::string& name, const std::vector<std::string>& options);
};

// Search space containing all parameters to optimize
struct SearchSpace {
    std::vector<SearchParameter> parameters;

    // Calculate total combinations; zero means an empty/invalid or overflowing grid.
    size_t GetTotalCombinations() const;

    // Check if search space is valid
    bool IsValid() const;

    // Clear all parameters
    void Clear();
};

// Search strategy
enum class SearchStrategy {
    Grid,      // Exhaustive grid search (all combinations)
    Random,    // Random sampling from parameter space
    Bayesian   // Gaussian process + expected improvement after a few random trials
};

// Why a search ended: all its trials ran, Stop, its time limit, or three
// failed trials in a row.
enum class SearchEnd { AllTrials, Stopped, TimeLimit, Failures };

// Result of a single trial
struct TrialResult {
    int trial_id = 0;
    std::map<std::string, float> parameters;        // Numeric parameters
    std::map<std::string, std::string> categorical_params;  // Categorical parameters

    float val_loss = std::numeric_limits<float>::max();
    float val_accuracy = 0.0f;
    float val_mae = 0.0f;   // numbers (regression)
    float val_rmse = 0.0f;
    bool regression = false;
    float train_loss = 0.0f;
    float train_accuracy = 0.0f;
    std::shared_ptr<const RunMeasure> measure;  // TrialScore's: the run's own, when it judges the run
    std::optional<float> val_measure;

    float duration_seconds = 0.0f;
    bool completed = false;
    std::string error_message;

    // For tracking
    int epochs_completed = 0;
};

// Search configuration
struct SearchConfig {
    SearchStrategy strategy = SearchStrategy::Random;
    SearchSpace space;

    // Each trial trains as Train does: the DataLoader's epochs, batch size
    // and early stopping and the graph's Data Split apply unless varied.
    int max_trials = 20;

    // "val_loss", "val_accuracy", "val_mae", or "val_measure": the run's own
    // measure (run_measure.h).
    std::string objective = "val_loss";
    bool minimize = true;  // true for loss and MAE, false for accuracy; a measure's direction

    // Resource limits
    float max_time_seconds = 3600.0f;  // Positive wall-clock budget, including pause time.

    // Seed for reproducibility (0 = random)
    unsigned int random_seed = 0;

    // Bayesian: random trials before the Gaussian process guides (0 = the
    // number of parameters + 1, at least 3).
    int initial_random_trials = 0;
};

// The objective's value for a finished trial.
float ObjectiveValue(const SearchConfig& config, const TrialResult& result);

// The node property changes a trial makes for sampled values.
std::vector<TrialChange> TrialChangesFor(const SearchSpace& space, const std::map<std::string, float>& params,
                                         const std::map<std::string, std::string>& categorical_params);

// The results as CSV: one row per trial (id, each parameter, the scores,
// seconds, the error of a failed trial), the best trial marked.
std::string SearchResultsCsv(const SearchConfig& config, const std::vector<TrialResult>& results, int best_trial_id);

/**
 * Hyperparameter Search Engine
 * Samples values for the parameters and trains each trial through the trial
 * function (the Engine's: RunTrial on Train's recipe for the graph).
 */
class HyperparamSearch {
public:
    HyperparamSearch();
    ~HyperparamSearch();

    // Configuration
    void SetConfig(const SearchConfig& config);
    const SearchConfig& GetConfig() const { return config_; }

    // Trains one trial: the node property changes, cancel and epoch callbacks.
    using TrialFunction = std::function<TrialOutcome(const std::vector<TrialChange>&, const TrialCallbacks&)>;
    void SetTrialFunction(TrialFunction trial_function) { trial_function_ = std::move(trial_function); }

    // Search control. False (with the reason logged) when the space is
    // invalid or no trial function is set.
    bool Start();
    void Stop();
    void Pause();
    void Resume();

    bool IsRunning() const { return is_running_.load(); }
    bool IsPaused() const { return is_paused_.load(); }
    bool IsComplete() const { return is_complete_.load(); }
    // Why the last search ended (AllTrials while one runs).
    SearchEnd GetEnd() const { return end_.load(); }

    // Progress
    int GetCurrentTrial() const { return current_trial_.load(); }
    int GetTotalTrials() const;
    float GetProgress() const;
    float GetElapsedSeconds() const;
    // The running trial's last finished epoch and its epoch count (0 before
    // its first epoch).
    int GetTrialEpoch() const { return trial_epoch_.load(); }
    int GetTrialEpochs() const { return trial_epochs_.load(); }

    // Results
    std::vector<TrialResult> GetResults() const;
    TrialResult GetBestResult() const;
    int GetBestTrialId() const;

    // Callbacks run on the search worker, outside result locks. Exceptions are
    // logged without aborting the search; IsRunning stays true until delivery ends.
    using TrialStartCallback = std::function<void(int trial_id, const std::map<std::string, float>& params)>;
    using TrialProgressCallback = std::function<void(int trial_id, int epoch, float loss, float accuracy)>;
    using TrialCompleteCallback = std::function<void(const TrialResult&)>;
    using SearchCompleteCallback = std::function<void(const std::vector<TrialResult>&)>;

    void SetOnTrialStart(TrialStartCallback cb) { on_trial_start_ = cb; }
    void SetOnTrialProgress(TrialProgressCallback cb) { on_trial_progress_ = cb; }
    void SetOnTrialComplete(TrialCompleteCallback cb) { on_trial_complete_ = cb; }
    void SetOnSearchComplete(SearchCompleteCallback cb) { on_search_complete_ = cb; }

private:
    void RunSearchThread();
    bool TimeLimitReached() const;
    TrialResult RunTrial(int trial_id, const std::map<std::string, float>& params,
                         const std::map<std::string, std::string>& categorical_params);

    // Strategy implementations
    std::pair<std::map<std::string, float>, std::map<std::string, std::string>>
        SampleGrid(int trial_idx);
    std::pair<std::map<std::string, float>, std::map<std::string, std::string>>
        SampleRandom();
    std::pair<std::map<std::string, float>, std::map<std::string, std::string>>
        SampleBayesian();

    SearchConfig config_;

    std::atomic<bool> is_running_{false};
    std::atomic<bool> is_paused_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> is_complete_{false};
    std::atomic<SearchEnd> end_{SearchEnd::AllTrials};
    std::atomic<int> current_trial_{0};
    std::atomic<int> trial_epoch_{0};
    std::atomic<int> trial_epochs_{0};

    mutable std::mutex results_mutex_;
    std::vector<TrialResult> results_;
    int best_trial_id_ = -1;

    std::unique_ptr<std::thread> search_thread_;
    std::chrono::steady_clock::time_point start_time_;

    // Callbacks
    TrialStartCallback on_trial_start_;
    TrialProgressCallback on_trial_progress_;
    TrialCompleteCallback on_trial_complete_;
    SearchCompleteCallback on_search_complete_;

    TrialFunction trial_function_;

    // Random number generator
    std::mt19937 rng_;
};

} // namespace cyxwiz
