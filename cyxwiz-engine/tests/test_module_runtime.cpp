// The Engine writes text with the text runtime module: the replies are those of
// the model's own layers for every setting of generation, every block form and
// activation and an example graph; the chat, the server and the import use it;
// and when it cannot be used, the reason is said and the layers write.
//
//   test_module_runtime [speed]       speed: only how fast the published model reads and writes
//     CYXWIZ_PUBLISHED_LM_DIR      also a published model: a folder with config.json and model.safetensors
//     CYXWIZ_PUBLISHED_LM_SCORES   and what PyTorch gives for it (see test_model_layout_graph)

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include "core/data_budget.h"
#include "core/debug_run_paths.h"
#include "core/executable_model.h"
#include "core/formats/cyxmodel_format.h"
#include "core/graph_training_job.h"
#include "core/language_model_chat.h"
#include "core/language_model_generation.h"
#include "core/language_model_loader.h"
#include "core/model_builder.h"
#include "core/model_exporter.h"
#include "core/model_graph_compile.h"
#include "core/model_importer.h"
#include "core/model_layout.h"
#include "core/path_text.h"
#include "core/process_memory_snapshot.h"
#include "core/published_model_import.h"
#include "core/text_runtime/module_runtime.h"
#include "core/text_runtime/text_runtime_choice.h"
#include "core/text_runtime/text_runtime_presentation.h"
#include "core/training_manager.h"
#include "core/user_folders.h"
#include "causal_lm_token_window_fixture.h"
#include "inference/local_inference_server.h"
#include "oracle/training_oracle_test.h"
#include "text_plan_models.h"
#include "text_plan_reference.h"

#include <cyxwiz/device.h>
#include <cyxwiz/device_memory.h>
#include <httplib.h>
#include <nlohmann/json.hpp>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace text_plan_models;
using cyxwiz::ModuleRuntime;
using cyxwiz::TextRuntimeChoice;
using cyxwiz::TextRuntimeNeeds;
using Json = nlohmann::json;
using Config = cyxwiz::LanguageModelGenerationConfig;
using Written = cyxwiz::LanguageModelGenerationResult;
using Stop = cyxwiz::LanguageModelGenerationStopReason;
using Tokens = std::vector<int64_t>;

constexpr double kLimit = 1e-4;  // a probability or a score of the module, against the one it must be
constexpr uint32_t kThreads = 2;  // enough to try more than one, and other work on the computer goes on

size_t g_checks = 0, g_failures = 0;

bool Check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cerr << "FAILED: " << what << "\n";
    }
    return ok;
}

// Runs one part. What it throws is a failure with the part's name, and the next one still runs.
void Try(const std::string& what, const std::function<void()>& run) {
    const size_t checks = g_checks, failures = g_failures;
    const auto start = std::chrono::steady_clock::now();
    try {
        run();
    } catch (const std::exception& thrown) {
        Check(false, what + ": " + thrown.what());
    }
    std::printf("%s: %zu checks, %zu failed (%.1f s)\n", what.c_str(), g_checks - checks, g_failures - failures,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    std::fflush(stdout);
}

std::string Short(double value) {
    char text[32];
    std::snprintf(text, sizeof text, "%.3g", value);
    return text;
}

std::string Text(const Tokens& ids) { return Json(ids).dump(); }

// What `run` throws, or empty
std::string Thrown(const std::function<void()>& run) {
    try {
        run();
    } catch (const std::exception& thrown) {
        return std::string(thrown.what()).empty() ? "no words" : thrown.what();
    }
    return {};
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// ---------------------------------------------------------------------------------------------------------------
// The log: its lines are kept, so that what it says of a choice can be checked
// ---------------------------------------------------------------------------------------------------------------

class KeptLines final : public spdlog::sinks::base_sink<std::mutex> {
public:
    struct Line {
        spdlog::level::level_enum level;
        std::string text;
    };
    std::vector<Line> Take() {
        std::lock_guard<std::mutex> lock(mutex_);
        return std::exchange(lines_, {});
    }

protected:
    void sink_it_(const spdlog::details::log_msg& message) override {
        lines_.push_back({message.level, std::string(message.payload.data(), message.payload.size())});
    }
    void flush_() override {}

private:
    std::vector<Line> lines_;
};

const auto g_log = std::make_shared<KeptLines>();

// The lines the log was given of what writes the text. They begin with the same words.
std::vector<std::string> ChoiceLines() {
    std::vector<std::string> lines;
    for (const auto& line : g_log->Take())
        if (line.level == spdlog::level::info && line.text.rfind("Text runtime: ", 0) == 0) lines.push_back(line.text);
    return lines;
}

// ---------------------------------------------------------------------------------------------------------------
// A model and its module runtime
// ---------------------------------------------------------------------------------------------------------------

TextRuntimeNeeds Needs(size_t positions) {
    TextRuntimeNeeds needs;
    needs.positions = positions;
    needs.threads = kThreads;
    return needs;
}

// The module runtime of a model, chosen as the Engine chooses it. Throws the reason when there is none.
std::shared_ptr<cyxwiz::TextRuntime> RuntimeOf(cyxwiz::SequentialModel& model, size_t positions) {
    const TextRuntimeChoice choice = cyxwiz::ChooseTextRuntime(&model, cyxwiz::WeightsOfModel(model), Needs(positions));
    if (!choice.runtime) throw std::runtime_error("no module runtime: " + choice.reason);
    return choice.runtime;
}

cyxwiz_text_runtime_facts Counters(const std::shared_ptr<cyxwiz::TextRuntime>& runtime) {
    const auto* module = dynamic_cast<const ModuleRuntime*>(runtime.get());
    if (!module) throw std::runtime_error("the runtime is not the module's");
    return module->Counters();
}

// ---------------------------------------------------------------------------------------------------------------
// The same replies
// ---------------------------------------------------------------------------------------------------------------

struct Setting {
    std::string name;
    Config config;
    uint32_t seed = 5489u;
};

// Every setting test_language_model_generation tries, for a prompt of `length` tokens
std::vector<Setting> Settings(size_t length) {
    std::vector<Setting> settings;
    const auto add = [&](const std::string& name, const std::function<void(Config&)>& set, uint32_t seed = 5489u) {
        Config config;
        config.max_new_tokens = 12;
        set(config);
        settings.push_back({name, std::move(config), seed});
    };
    const auto sampled = [](Config& c, float temperature) {
        c.sampling_mode = cyxwiz::LanguageModelSamplingMode::Multinomial;
        c.temperature = temperature;
    };
    add("greedy", [](Config&) {});
    add("greedy, without the prompt", [](Config& c) { c.include_prompt = false; });
    for (const uint32_t seed : {1u, 2u, 3u}) add("sampled, seed " + std::to_string(seed), [&](Config& c) { sampled(c, 1.0f); }, seed);
    add("sampled, temperature 8", [&](Config& c) { sampled(c, 8.0f); });
    add("sampled, temperature 0.5", [&](Config& c) { sampled(c, 0.5f); });
    add("top-k 3", [&](Config& c) { sampled(c, 4.0f), c.top_k = 3; });
    add("top-p 0.8", [&](Config& c) { sampled(c, 4.0f), c.top_p = 0.8f; });
    add("min-p 0.1", [&](Config& c) { sampled(c, 4.0f), c.min_p = 0.1f; });
    add("repetition penalty 1.3", [](Config& c) { c.repetition_penalty = 1.3f; });
    add("frequency and presence penalties", [](Config& c) { c.frequency_penalty = 0.5f, c.presence_penalty = 0.4f; });
    add("no 2 tokens twice", [](Config& c) { c.no_repeat_ngram_size = 2; });
    add("blocked tokens", [](Config& c) { c.blocked_token_ids = {0, 2, 5, 400}; });
    add("every sampling setting at once", [&](Config& c) {
        sampled(c, 3.0f);
        c.top_k = 8, c.top_p = 0.95f, c.min_p = 0.02f, c.repetition_penalty = 1.2f;
        c.frequency_penalty = 0.2f, c.presence_penalty = 0.1f, c.no_repeat_ngram_size = 3, c.blocked_token_ids = {1};
    });
    add("3 beams", [](Config& c) { c.num_beams = 3; });
    add("4 beams, an end token, a length penalty", [](Config& c) { c.num_beams = 4, c.eos_token_id = 4, c.length_penalty = 0.5f; });
    add("2 beams, penalties and a stop", [](Config& c) {
        c.num_beams = 2, c.repetition_penalty = 1.2f, c.no_repeat_ngram_size = 2, c.token_count = 9;
        c.stop_check = [](const Tokens& ids) { return ids.size() >= 6 && ids.back() % 2 == 0; };
    });
    add("fewer tokens than scores", [](Config& c) { c.token_count = 7; });
    add("an end token", [](Config& c) { c.eos_token_id = 9; });
    add("a stop", [](Config& c) { c.stop_check = [](const Tokens& ids) { return ids.size() == 5; }; });
    add("a context that ends the reply", [&](Config& c) { c.max_context_tokens = length + 7; });
    add("5 candidates kept", [&](Config& c) { sampled(c, 2.0f), c.candidates_kept = 5; });
    for (const size_t part : {0, 1, 4, 9})
        add("the prompt " + std::to_string(part) + " tokens at once", [&](Config& c) { c.prompt_tokens_at_once = part; });
    add("without the cache", [](Config& c) { c.use_kv_cache = false; });
    return settings;
}

// Three of them, for the models that are there for their layers
bool IsShort(const Setting& setting) {
    return setting.name == "greedy" || setting.name == "every sampling setting at once" || setting.name == "3 beams";
}

struct Tally {
    size_t replies = 0, steps = 0, ties = 0;
    double worst = 0.0;  // between two probabilities of a token
    std::string where = "none";
};

// A model's plan and weights, for the double-precision reference
struct Exact {
    const cyxwiz::TextPlan& plan;
    const std::map<std::string, std::vector<float>>& weights;
};

// Two beams can have exactly the same chance: without attention, the same steps in another order do. Which one comes
// first is then rounding, and no reply is the right one. So two beam replies may differ when the double-precision
// reference gives both, whole, the same summed log chance; with anything in the settings that changes a chance, never.
bool IsProvenTie(const std::string& what, const Written& layers, const Written& module, const Tokens& prompt, const Config& config, const Exact& exact, Tally& tally) {
    const Config plain;
    if (config.num_beams < 2 || config.repetition_penalty != plain.repetition_penalty || config.frequency_penalty != plain.frequency_penalty ||
        config.presence_penalty != plain.presence_penalty || config.no_repeat_ngram_size != plain.no_repeat_ngram_size || config.token_count != 0 ||
        !config.blocked_token_ids.empty() || layers.new_token_ids.size() != module.new_token_ids.size())
        return false;
    const auto summed = [&](const Tokens& reply) {
        Tokens text = prompt;
        text.insert(text.end(), reply.begin(), reply.end());
        const size_t width = exact.plan.score_width;
        const std::vector<double> scores = text_plan_reference::Run(exact.plan, exact.weights, text);
        double sum = 0.0;
        for (size_t at = prompt.size(); at < text.size(); ++at) {
            const double* row = &scores[(at - 1) * width];
            const double best = *std::max_element(row, row + width);
            double all = 0.0;
            for (size_t i = 0; i < width; ++i) all += std::exp(row[i] - best);
            sum += row[text[at]] - best - std::log(all);
        }
        return sum;
    };
    const double of_layers = summed(layers.new_token_ids), of_module = summed(module.new_token_ids);
    const bool tie = std::fabs(of_layers - of_module) <= 1e-12;
    std::printf("%s %s: the layers' reply %s has the summed log chance %.17g, the module's %s %.17g\n", tie ? "a tie," : "no tie,", what.c_str(),
                Text(layers.new_token_ids).c_str(), of_layers, Text(module.new_token_ids).c_str(), of_module);
    tally.ties += tie;
    return tie;
}

void CheckSame(const std::string& what, const Written& layers, const Written& module, bool every_candidate, Tally& tally, const std::function<bool()>& is_proven_tie = {}) {
    ++tally.replies;
    double worst = 0.0;
    const size_t steps = (std::min)(layers.steps.size(), module.steps.size());
    bool lists = true;
    for (size_t i = 0; i < steps; ++i) {
        const auto &a = layers.steps[i], &b = module.steps[i];
        lists = lists && a.step_index == b.step_index && a.input_length == b.input_length && (!every_candidate || a.candidates.size() == b.candidates.size());
        if (a.token_id != b.token_id) {
            // What a near tie looks like: the two tokens' chances, as each runtime sees them
            const auto chance = [](const auto& step, int64_t id) {
                for (const auto& candidate : step.candidates)
                    if (candidate.token_id == id) return static_cast<double>(candidate.probability);
                return 0.0;
            };
            std::cerr << what << ", token " << i << ": the layers chose " << a.token_id << " (" << chance(a, a.token_id) << ", and " << chance(a, b.token_id)
                      << " for the module's), the module " << b.token_id << " (" << chance(b, b.token_id) << ", and " << chance(b, a.token_id)
                      << " for the layers')\n";
            break;
        }
        worst = (std::max)(worst, std::fabs(static_cast<double>(a.probability) - b.probability));
        std::map<int64_t, double> chances;
        for (const auto& candidate : a.candidates) chances[candidate.token_id] = candidate.probability;
        for (const auto& candidate : b.candidates) worst = (std::max)(worst, std::fabs(chances[candidate.token_id] - candidate.probability));
        ++tally.steps;
    }
    Check((layers.token_ids == module.token_ids && layers.new_token_ids == module.new_token_ids) || (is_proven_tie && is_proven_tie()),
          what + ": the same reply, " + Text(layers.new_token_ids) + " and " + Text(module.new_token_ids));
    Check(layers.stop_reason == module.stop_reason && layers.prompt_length == module.prompt_length && layers.remaining_budget == module.remaining_budget &&
              layers.max_new_tokens == module.max_new_tokens && layers.steps.size() == module.steps.size() && lists,
          what + ": the same facts of the reply");
    Check(worst <= kLimit, what + ": the same chances of every token, at most " + Short(worst) + " apart");
    if (worst > tally.worst) tally.worst = worst, tally.where = what;
}

void CheckReplies(const std::string& label, cyxwiz::SequentialModel& layers, const Exact& exact, const Tokens& prompt, size_t positions, bool every_setting, Tally& tally) {
    const auto runtime = RuntimeOf(layers, positions);
    for (const Setting& setting : Settings(prompt.size())) {
        if (!every_setting && !IsShort(setting)) continue;
        const std::string what = label + ", " + setting.name;
        const Written from_layers = cyxwiz::GenerateTokenIdsWithReport(layers, prompt, setting.config, setting.seed);
        const Written from_module = cyxwiz::GenerateTokenIdsWithReport(*runtime, prompt, setting.config, setting.seed);
        CheckSame(what, from_layers, from_module, setting.config.num_beams == 1, tally,
                  [&] { return IsProvenTie(what, from_layers, from_module, prompt, setting.config, exact, tally); });
        Check(from_module.used_kv_cache == setting.config.use_kv_cache && from_module.reused_cache_tokens == 0 && runtime->HeldTokens().empty(),
              what + ": it used what it held, and holds nothing afterwards");
    }
    Check(Counters(runtime).allocations == 0, label + ": no memory is taken while it writes");
}

const Tokens kPrompt = {1, 4, 7, 2, 9, 3, 3, 5, 10};

void TestReplies() {
    Tally tally;
    size_t models = 0;
    for (const Case& from : Cases())
        try {
            const auto model = Make(from);
            // The first ones differ in how they know a position and in what they hold of it
            CheckReplies(model->name, model->layers, {model->plan, model->weights}, kPrompt, text_plan_cases::kLongest, models++ < 4, tally);
            Check(model->layers.SupportsIncrementalDecoding(), model->name + ": a model with a plan has a cache in its layers too");
        } catch (const std::exception& thrown) {
            Check(false, from.label + ": " + thrown.what());
        }
    std::cout << tally.replies << " replies of " << models << " models, " << tally.steps << " tokens: the chances of a token are at most " << Short(tally.worst)
              << " apart (" << tally.where << "); " << tally.ties << " ties, each proven equal in double precision\n";
    Check(tally.replies > 200, "every model and every setting was tried");
}

// The model of a graph file, with the rule's weights
struct GraphModel {
    std::unique_ptr<cyxwiz::IExecutableModel> model;
    cyxwiz::SequentialModel* layers = nullptr;
    cyxwiz::TextPlan plan;
    std::map<std::string, std::vector<float>> weights;
};

GraphModel ModelOfGraph(const fs::path& graph) {
    std::ifstream in(graph, std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(in), {}};
    cyxwiz::TrainingConfiguration config;
    std::string error;
    if (!cyxwiz::CompileModelGraph(cyxwiz::WithoutDatasetNames(text), config, error)) throw std::runtime_error("the graph does not compile: " + error);
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    if (!built.ok() || !built.model) throw std::runtime_error("the graph's model is not built: " + built.error_message);
    GraphModel made;
    made.model = std::move(built.model);
    made.model->SetTraining(false);
    made.layers = made.model->AsSequentialModel();
    if (!made.layers) throw std::runtime_error("the graph's model is no stack of layers");
    auto plan = cyxwiz::MakeTextPlan(*made.layers);
    if (!plan.made) throw std::runtime_error("no plan: " + plan.reason);
    made.plan = std::move(plan.plan);
    made.weights = GiveFilled(*made.layers, made.plan, FillsOf(made.plan), 7);
    return made;
}

void TestExampleGraph() {
    GraphModel example = ModelOfGraph(fs::path(CYXWIZ_SOURCE_ROOT) / "examples" / "cyxgraph" / "cyx_transformer_enwik8" / "cyx_transformer_enwik8.cyxgraph");
    Tokens prompt(40);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int64_t>((31 * i + 5) % example.plan.vocabulary);
    Tally tally;
    CheckReplies("the Cyx Transformer example", *example.layers, {example.plan, example.weights}, prompt, 128, true, tally);
    std::cout << "the Cyx Transformer example: " << example.plan.ops.size() << " operations, " << tally.replies << " replies, chances at most "
              << Short(tally.worst) << " apart; " << tally.ties << " ties, each proven equal in double precision\n";
}

// ---------------------------------------------------------------------------------------------------------------
// What it holds from one reply to the next
// ---------------------------------------------------------------------------------------------------------------

void TestTurns() {
    const auto model = Make(Cases()[1]);
    const auto runtime = RuntimeOf(model->layers, 60);
    Config config;
    config.max_new_tokens = 6;
    const auto fresh = [&](const Tokens& prompt) { return cyxwiz::GenerateTokenIdsWithReport(model->layers, prompt, config).new_token_ids; };

    // The first turn: one job for the prompt, one for each token after the first
    Tokens held = {7, 7, 7};  // what a caller says is held is not believed
    config.reuse_cache = nullptr;
    const Tokens wanted = fresh(kPrompt);
    config.reuse_cache = &held;
    uint64_t jobs = Counters(runtime).jobs;
    const Written first = cyxwiz::GenerateTokenIdsWithReport(*runtime, kPrompt, config);
    Check(first.new_token_ids == wanted && first.reused_cache_tokens == 0 && first.used_kv_cache, "the first turn: " + Text(first.new_token_ids));
    Check(Counters(runtime).jobs - jobs == 6, "the first turn: a job for the prompt and one for each token after the first, " +
                                                  std::to_string(Counters(runtime).jobs - jobs) + " for 6 tokens");
    Tokens text = first.token_ids;
    Check(held == Tokens(text.begin(), text.end() - 1) && runtime->HeldTokens() == held && Counters(runtime).held == held.size(),
          "the caller, the runtime and the module say the same is held: " + Text(held));

    // The next turn goes on after it
    text.insert(text.end(), {2, 8, 6});
    held = {9};
    jobs = Counters(runtime).jobs;
    const Written second = cyxwiz::GenerateTokenIdsWithReport(*runtime, text, config);
    config.reuse_cache = nullptr;
    Check(second.reused_cache_tokens == first.token_ids.size() - 1, "the second turn reads only what is new, after " + std::to_string(second.reused_cache_tokens));
    Check(second.new_token_ids == fresh(text) && Counters(runtime).jobs - jobs == 6, "the second turn: " + Text(second.new_token_ids));

    // The same prompt again: all but its last token is held, and the reply is dropped
    config.reuse_cache = &held;
    const Written again = cyxwiz::GenerateTokenIdsWithReport(*runtime, text, config);
    Check(again.reused_cache_tokens == text.size() - 1 && again.new_token_ids == second.new_token_ids, "the same turn again reads one token: " + Text(again.new_token_ids));

    // A text that leaves the held one in its middle goes on from there
    Tokens other = text;
    other[4] = 6;
    const Written changed = cyxwiz::GenerateTokenIdsWithReport(*runtime, other, config);
    config.reuse_cache = nullptr;
    Check(changed.reused_cache_tokens == 4 && changed.new_token_ids == fresh(other), "a text changed at position 4 is read from there: " + Text(changed.new_token_ids));

    // Beams go on with it as well, and say what is held
    config.reuse_cache = &held;
    config.num_beams = 3;
    other.push_back(1);
    const Written beams = cyxwiz::GenerateTokenIdsWithReport(*runtime, other, config);
    config.reuse_cache = nullptr;
    Check(beams.reused_cache_tokens == other.size() - 1 && beams.new_token_ids == fresh(other) && held == runtime->HeldTokens(),
          "beams after a turn: " + Text(beams.new_token_ids) + ", " + std::to_string(beams.reused_cache_tokens) + " held");
    config.num_beams = 1;

    // Without the cache every token reads the text whole, and the reply is the same
    config.use_kv_cache = false;
    jobs = Counters(runtime).jobs;
    const Written whole = cyxwiz::GenerateTokenIdsWithReport(*runtime, text, config);
    Check(whole.new_token_ids == second.new_token_ids && !whole.used_kv_cache && runtime->HeldTokens().empty(), "without the cache: " + Text(whole.new_token_ids));

    Check(Counters(runtime).allocations == 0, "no memory is taken after the first token, in any turn");
}

// Cancelled in the middle of a prompt: the module asks between two parts of its own
void TestCancel() {
    const auto model = Make(Cases()[2]);
    const auto files = cyxwiz::FindTextModuleFiles(cyxwiz::core::ExecutableDirectory());
    if (!Check(!files.usable.empty(), "a module file is beside this program")) return;
    cyxwiz::ModuleRuntimeSettings settings;
    settings.positions = 60;
    settings.threads = kThreads;
    settings.longest_part = 4;
    ModuleRuntime runtime(files.usable.front(), model->plan, settings, cyxwiz::WeightsOfModel(model->layers));
    Config config;
    config.max_new_tokens = 5;
    const Tokens wanted = cyxwiz::GenerateTokenIdsWithReport(model->layers, kPrompt, config).new_token_ids;
    Tokens held;
    size_t asked = 0;
    config.prompt_tokens_at_once = 2;  // the layers' alone
    config.reuse_cache = &held;
    config.should_cancel = [&] { return ++asked == 3; };  // before the prompt, then in it
    const uint64_t jobs = runtime.Counters().jobs;
    const Written stopped = cyxwiz::GenerateTokenIdsWithReport(runtime, kPrompt, config);
    Check(stopped.stop_reason == Stop::UserCancelled && stopped.new_token_ids.empty() && !stopped.used_kv_cache && asked == 3, "it stops");
    Check(runtime.Counters().jobs - jobs == 2 && runtime.HeldTokens().empty() && runtime.Counters().held == 0 && held.empty(),
          "two parts of the module's were read, and nothing is held: " + std::to_string(runtime.Counters().jobs - jobs));
    config.should_cancel = {};
    const uint64_t before = runtime.Counters().jobs;
    Check(cyxwiz::GenerateTokenIdsWithReport(runtime, kPrompt, config).new_token_ids == wanted, "the next reply is right");
    Check(runtime.Counters().jobs - before == 3 + 4, "the prompt of 9 tokens went in whole, in the module's parts of 4: " + std::to_string(runtime.Counters().jobs - before));
    // Between two beams, and a cancel that throws: no exception crosses the module
    config.num_beams = 3;
    config.reuse_cache = nullptr;
    asked = 0;
    config.should_cancel = [&] { return ++asked == 4; };
    const Written beams = cyxwiz::GenerateTokenIdsWithReport(runtime, {1, 4, 7, 2, 9, 3, 3, 5, 10, 1, 2, 3, 4, 5}, config);
    Check(beams.stop_reason == Stop::UserCancelled && runtime.HeldTokens().empty() && asked == 4, "beams are cancelled in the middle of a prompt too");
    std::vector<float> scores;
    const std::string thrown = Thrown([&] { runtime.Next(kPrompt.data(), kPrompt.size(), 0, scores, []() -> bool { throw std::runtime_error("the caller's own"); }); });
    Check(thrown == "the caller's own" && runtime.HeldTokens().empty() && runtime.Counters().held == 0, "what the cancel throws reaches the caller: " + thrown);
}

// The positions asked for are all there are
void TestFullContext() {
    const auto model = Make(Cases()[1]);
    const auto runtime = RuntimeOf(model->layers, 16);
    Config config;
    config.max_new_tokens = 40;
    config.max_context_tokens = 16;
    const Written layers = cyxwiz::GenerateTokenIdsWithReport(model->layers, kPrompt, config);
    const Written module = cyxwiz::GenerateTokenIdsWithReport(*runtime, kPrompt, config);
    Check(module.token_ids == layers.token_ids && module.token_ids.size() == 16 && module.stop_reason == Stop::MaxTokens, "a full context ends the reply");
    config.max_context_tokens = 0;
    Tokens held;
    config.reuse_cache = &held;
    const std::string words = Thrown([&] { (void)cyxwiz::GenerateTokenIdsWithReport(*runtime, kPrompt, config); });
    Check(Has(words, "16 positions") && runtime->HeldTokens().empty() && held.empty(), "past it, the words say so: " + words);
    std::vector<float> scores;
    Check(runtime->Next(kPrompt.data(), 5, 0, scores) && runtime->HeldTokens().size() == 5, "five tokens");
    const std::string after = Thrown([&] { runtime->Next(kPrompt.data(), 1, 7, scores); }), outside = Thrown([&] { runtime->Next(Tokens{99}.data(), 1, 5, scores); });
    Check(!after.empty() && !outside.empty() && runtime->HeldTokens() == Tokens(kPrompt.begin(), kPrompt.begin() + 5) && Counters(runtime).held == 5,
          "a call that is refused changes nothing: " + after + " " + outside);

    // More than a position table reaches is never asked of the module
    const auto table = Make(Cases()[0]);
    const auto bounded = RuntimeOf(table->layers, 5000);
    Check(Counters(bounded).positions == text_plan_cases::kLongest, "a runtime holds no more than the model's tables reach: " + std::to_string(Counters(bounded).positions));
}

// ---------------------------------------------------------------------------------------------------------------
// When the layers write
// ---------------------------------------------------------------------------------------------------------------

struct TemporaryFolder {
    fs::path path = fs::temp_directory_path() / ("module_runtime_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TemporaryFolder() { fs::create_directories(path); }
    ~TemporaryFolder() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

// No module runtime, one line in the log that says why, and every one of `parts` in the reason
void CheckLayers(const std::string& what, const TextRuntimeChoice& choice, const std::vector<std::string>& parts) {
    const auto lines = ChoiceLines();
    Check(!choice.runtime && !choice.reason.empty(), what + ": the layers write");
    for (const std::string& part : parts) Check(Has(choice.reason, part), what + ": the reason says \"" + part + "\": " + choice.reason);
    Check(lines.size() == 1 && Has(lines.front(), choice.reason), what + ": one line in the log says it: " + (lines.empty() ? "none" : lines.front()));
    std::cout << what << ": " << choice.reason << "\n";
}

// A model of some megabytes, for what is counted in them
void BuildLarge(cyxwiz::SequentialModel& model) {
    model.Add<cyxwiz::EmbeddingModule>(8192, 256);
    cyxwiz::TransformerBlockOptions block;
    block.position_encoding = cyxwiz::TransformerPositionEncoding::Rope;
    for (int i = 0; i < 2; ++i) model.Add<cyxwiz::TransformerDecoderModule>(256, 4, 1024, 0.0f, true, 0.0f, block);
    model.Add<cyxwiz::TimeDistributedDenseModule>(256, 8192);
    model.SetTraining(false);
}

class UnknownLayer final : public cyxwiz::Module {
public:
    cyxwiz::Tensor Forward(const cyxwiz::Tensor& input) override { return input; }
    cyxwiz::Tensor Backward(const cyxwiz::Tensor& gradient) override { return gradient; }
    std::string GetName() const override { return "Unknown layer"; }
};

// A layer that cannot even be asked what it is
class SilentLayer final : public cyxwiz::Module {
public:
    cyxwiz::Tensor Forward(const cyxwiz::Tensor& input) override { return input; }
    cyxwiz::Tensor Backward(const cyxwiz::Tensor& gradient) override { return gradient; }
    std::string GetName() const override { throw std::runtime_error("it does not say"); }
};

// An output wider than the token table: it can choose a token that the model cannot read. What the layers do with one is
// then what happens, as it was before there was a module.
void TestWiderOutput() {
    cyxwiz::SequentialModel wider;
    wider.Add<cyxwiz::EmbeddingModule>(11, 16);
    wider.Add<cyxwiz::TimeDistributedDenseModule>(16, 16);
    wider.SetTraining(false);
    const auto made = cyxwiz::MakeTextPlan(wider);
    if (!Check(made.made, "a wider output has a plan: " + made.reason)) return;
    (void)GiveFilled(wider, made.plan, FillsOf(made.plan), 5);
    const auto weights = cyxwiz::WeightsOfModel(wider);
    TextRuntimeNeeds needs = Needs(60);
    needs.tokens = 16;
    CheckLayers("an output wider than the token table", cyxwiz::ChooseTextRuntime(&wider, weights, needs), {"11", "16", "tokenizer"});

    // A tokenizer of no more than the table's tokens: the module's text is the layers'
    needs.tokens = 11;
    const auto choice = cyxwiz::ChooseTextRuntime(&wider, weights, needs);
    (void)ChoiceLines();
    if (!Check(choice.runtime != nullptr, "a tokenizer as large as the token table: " + choice.reason)) return;
    Config config;
    config.max_new_tokens = 12;
    config.token_count = needs.tokens;
    Tally tally;
    CheckSame("an output wider than the tokenizer", cyxwiz::GenerateTokenIdsWithReport(wider, kPrompt, config),
              cyxwiz::GenerateTokenIdsWithReport(*choice.runtime, kPrompt, config), true, tally);
    // The layers refuse a token the table has no row for, and say so in their words
    const std::string refused = Thrown([&] { (void)cyxwiz::GenerateTokenIdsWithReport(wider, {1, 13, 2}, config); });
    Check(Has(refused, "13") && Has(refused, "vocabulary"), "the layers refuse a token without a row: " + refused);
}

// What belongs to the model is said twice: whole when it is opened, and after "cannot run this model: " when it is
// imported. Both come from one check, so a model the one refuses is never one the other lets through.
void CheckRefused(const std::string& what, cyxwiz::SequentialModel* model, size_t tokens, size_t positions, const std::string& words, const std::string& reason) {
    TextRuntimeNeeds needs = Needs(positions);
    needs.tokens = tokens;
    const auto choice = cyxwiz::ChooseTextRuntime(model, model ? cyxwiz::WeightsOfModel(*model) : cyxwiz::TextWeights{}, needs);
    (void)ChoiceLines();
    Check(!choice.runtime && choice.reason == reason, what + ", opened: " + choice.reason);
    const auto said = cyxwiz::WhyTextRuntimeCannotRun(model, tokens, positions);
    Check(said && *said == words, what + ", imported: " + said.value_or("not told"));
}

void TestWhatBelongsToTheModel(cyxwiz::SequentialModel& layers) {
    using cyxwiz::WhyTextRuntimeCannotRun;
    CheckRefused("branches", nullptr, 11, 60, "its graph has branches",
                 "The model's graph has branches, and the text runtime runs only models whose layers follow one another.");
    cyxwiz::SequentialModel unknown;
    unknown.Add<cyxwiz::EmbeddingModule>(11, 16);
    unknown.Add<UnknownLayer>();
    unknown.Add<cyxwiz::TimeDistributedDenseModule>(16, 11);
    const std::string layer = "Unknown layer (layer 1): a text plan has no operation for this layer";
    CheckRefused("a layer without a plan", &unknown, 11, 60, layer, "The text runtime cannot run a layer of this model: " + layer);
    CheckRefused("more tokens than scores", &layers, 12, 60, "it gives scores for 11 tokens, and its tokenizer has 12",
                 "The model gives scores for 11 tokens, and its tokenizer has 12.");
    cyxwiz::SequentialModel wider;  // more scores than rows in its token table
    wider.Add<cyxwiz::EmbeddingModule>(11, 16);
    wider.Add<cyxwiz::TimeDistributedDenseModule>(16, 16);
    CheckRefused("more tokens than rows", &wider, 16, 60, "it can read 11 different tokens, and its tokenizer has 16",
                 "The model can read 11 different tokens, and its tokenizer has 16.");
    CheckRefused("no context", &layers, 11, 0, "it does not say how long its context is, and the text runtime must know how many tokens to hold",
                 "The model does not say how long its context is, and the text runtime must know how many tokens to hold.");
    Check(WhyTextRuntimeCannotRun(&layers, 11, 60) == std::string(), "as many tokens as scores and rows");
    Check(WhyTextRuntimeCannotRun(&wider, 11, 1) == std::string(), "more scores than the tokenizer has tokens, and a context of one");
    cyxwiz::SequentialModel positions;  // its own table says how long a text can be
    positions.Add<cyxwiz::EmbeddingModule>(11, 16);
    positions.Add<cyxwiz::LearnedPositionalEmbeddingModule>(16, 32);
    positions.Add<cyxwiz::TimeDistributedDenseModule>(16, 11);
    Check(WhyTextRuntimeCannotRun(&positions, 11, 0) == std::string(), "the context is the position table's: " + WhyTextRuntimeCannotRun(&positions, 11, 0).value_or("not told"));

    // What fails while it is asked is no reason against the model, and stops nothing
    cyxwiz::SequentialModel silent;
    silent.Add<cyxwiz::EmbeddingModule>(11, 16);
    silent.Add<SilentLayer>();
    std::string thrown = Thrown([&] { Check(!WhyTextRuntimeCannotRun(&silent, 11, 60), "a layer that fails when it is asked: it is not told"); });
    Check(thrown.empty(), "a layer that fails when it is asked stops nothing: " + thrown);
    thrown = Thrown([&] { Check(cyxwiz::WeightBytesOf(silent) == 0, "and its weights' memory is not told"); });
    Check(thrown.empty(), "nor does it while the weights are counted: " + thrown);
}

// The memory of a model's own weights, from its layers' settings
void TestWeightBytes(cyxwiz::SequentialModel& layers) {
    const auto held = [](cyxwiz::SequentialModel& model) {
        uint64_t bytes = 0;
        for (const auto& [name, weight] : model.GetParameters()) bytes += weight.NumBytes();
        return bytes;
    };
    Check(held(layers) > 0 && cyxwiz::WeightBytesOf(layers) == held(layers),
          "the weights' memory is what the layers hold: " + std::to_string(cyxwiz::WeightBytesOf(layers)) + " of " + std::to_string(held(layers)) + " bytes");
    cyxwiz::SequentialModel tied;
    tied.Add<cyxwiz::EmbeddingModule>(11, 16);
    tied.Add<cyxwiz::TiedOutputProjectionModule>(dynamic_cast<cyxwiz::EmbeddingModule&>(*tied.GetModule(0)), true);
    Check(cyxwiz::WeightBytesOf(tied) == (11 * 16 + 11) * 4, "a table two layers share counts once: " + std::to_string(cyxwiz::WeightBytesOf(tied)) + " bytes");
    cyxwiz::SequentialModel unknown;
    unknown.Add<cyxwiz::EmbeddingModule>(11, 16);
    unknown.Add<UnknownLayer>();
    Check(cyxwiz::WeightBytesOf(unknown) == 0, "a model without a plan: not told");
}

void TestWhatGoesWrong() {
    const auto model = Make(Cases()[1]);
    cyxwiz::SequentialModel& layers = model->layers;
    const auto weights = cyxwiz::WeightsOfModel(layers);
    (void)ChoiceLines();

    // With nothing wrong: one line in the log, with the file's name
    const TextRuntimeChoice right = cyxwiz::ChooseTextRuntime(&layers, weights, Needs(60));
    const auto lines = ChoiceLines();
    if (!Check(right.runtime && right.reason.empty() && lines.size() == 1 && Has(lines.front(), right.runtime->Facts().name),
               "the module writes, and one line in the log says it: " + right.reason + (lines.empty() ? "" : lines.front())))
        return;
    std::cout << lines.front() << "\n";

    // Its files
    const std::string ending = fs::path(right.runtime->Facts().name).extension().string();
    const fs::path fakes = CYXWIZ_FAKE_TEXT_RUNTIMES;
    TextRuntimeNeeds needs = Needs(60);
    const auto in_folder = [&](const fs::path& folder) {
        needs.folder = folder;
        return cyxwiz::ChooseTextRuntime(&layers, weights, needs);
    };
    {
        const TemporaryFolder none, broken, several;
        CheckLayers("no module file", in_folder(none.path), {"cyxwiz-text-runtime-cpu"});
        CheckLayers("no folder", in_folder(none.path / "nothing"), {"cyxwiz-text-runtime-cpu"});
        const std::string broken_name = "cyxwiz-text-runtime-cpu-broken" + ending;
        std::ofstream(broken.path / broken_name) << "this is no library";
        const TextRuntimeChoice no_library = in_folder(broken.path);
        CheckLayers("a file that is no library", no_library, {broken_name});
#if defined(_WIN32)
        Check(Has(no_library.reason, "(Windows error 193)") && !Has(no_library.reason, "%1") && cyxwiz::IsUtf8(no_library.reason),
              "what Windows says of it, as UTF-8 and without a place left for the file's name: " + no_library.reason);
#endif
        const std::string abi = "cyxwiz-text-runtime-cpu-other-abi" + ending, processor = "cyxwiz-text-runtime-cpu-other-processor" + ending,
                          plan = "cyxwiz-text-runtime-cpu-other-plan" + ending, function = "cyxwiz-text-runtime-cpu-other-function" + ending;
        CheckLayers("files of another interface, processor and plan, and one without a function", in_folder(fakes),
                    {abi, "999", processor, "this processor is not the one of the fake", plan, "77", function + ": it has no function cyxwiz_text_runtime_destroy"});
        // Beside a file that can be used, those that cannot are passed over, whatever their rank; and the best is taken
        for (const auto& entry : fs::directory_iterator(fakes))
            if (entry.path().extension() == ending) fs::copy_file(entry.path(), several.path / entry.path().filename());
        fs::copy_file(broken.path / broken_name, several.path / broken_name);
        std::ofstream(several.path / "cyxwiz-text-runtime-cpu.txt") << "not a module file";
        const auto own = cyxwiz::FindTextModuleFiles(cyxwiz::core::ExecutableDirectory());
        for (const auto& file : own.usable) fs::copy_file(cyxwiz::core::ExecutableDirectory() / file->Name(), several.path / file->Name());
        const auto choice = in_folder(several.path);
        Check(choice.runtime && choice.runtime->Facts().name == own.usable.front()->Name(), "the best file is used, and the others are passed over: " + choice.reason);
        for (const auto& file : own.usable) Check(file->Info().rank <= own.usable.front()->Info().rank, file->Name() + " does not come after a lower rank");
        size_t warnings = 0;
        for (const auto& line : g_log->Take())
            if (line.level == spdlog::level::warn) ++warnings, std::cout << "warning: " << line.text << "\n";
        Check(warnings == 4, "a file that is damaged or of another version is a warning, one for another processor is not: " + std::to_string(warnings));
        needs.folder.clear();
    }

    // The model
    cyxwiz::SequentialModel unknown;
    unknown.Add<cyxwiz::EmbeddingModule>(11, 16);
    unknown.Add<UnknownLayer>();
    unknown.Add<cyxwiz::TimeDistributedDenseModule>(16, 11);
    (void)ChoiceLines();
    CheckLayers("a layer without a plan", cyxwiz::ChooseTextRuntime(&unknown, cyxwiz::WeightsOfModel(unknown), Needs(60)), {"Unknown layer", "layer 1"});
    CheckLayers("a graph with branches", cyxwiz::ChooseTextRuntime(nullptr, weights, Needs(60)), {"branches"});
    CheckLayers("a length that is not known", cyxwiz::ChooseTextRuntime(&layers, weights, Needs(0)), {"context"});
    needs = Needs(60);
    needs.tokens = 12;
    CheckLayers("a tokenizer with more tokens than scores", cyxwiz::ChooseTextRuntime(&layers, weights, needs), {"11", "12"});
    TestWhatBelongsToTheModel(layers);
    TestWeightBytes(layers);
    needs.tokens = 11;
    Check(cyxwiz::ChooseTextRuntime(&layers, weights, needs).runtime != nullptr, "as many tokens as scores");
    (void)ChoiceLines();
    TestWiderOutput();

    // Its memory
    const auto file = cyxwiz::FindTextModuleFiles(cyxwiz::core::ExecutableDirectory()).usable.front();
    const auto sizes = ModuleRuntime::Sizes(*file, model->plan, {60, 0, kThreads});
    const uint64_t needed = sizes.weights_bytes + sizes.cache_bytes + sizes.working_bytes;
    needs = Needs(60);
    needs.free_bytes = needed - 1;
    size_t given = 0;
    const cyxwiz::TextWeights counted = [&](const cyxwiz::TextPlan& plan, const cyxwiz::TakeTextWeight& take) {
        ++given;
        weights(plan, take);
    };
    CheckLayers("too little memory", cyxwiz::ChooseTextRuntime(&layers, counted, needs), {"memory", "free"});
    Check(given == 0, "no weight is read for a model that does not fit");
    needs.free_bytes = needed;
    Check(cyxwiz::ChooseTextRuntime(&layers, counted, needs).runtime && given == 1, "just enough memory");
    (void)ChoiceLines();
    {  // Which part of it is large can be read
        cyxwiz::SequentialModel large;
        BuildLarge(large);
        const auto parts = ModuleRuntime::Sizes(*file, cyxwiz::MakeTextPlan(large).plan, {20000, 0, kThreads});
        const std::string of_weights = cyxwiz::FormatDataBytes(parts.weights_bytes), of_text = cyxwiz::FormatDataBytes(parts.cache_bytes + parts.working_bytes);
        needs = Needs(20000);
        needs.free_bytes = 50000000;
        Check(of_weights != of_text, "the two parts are not alike: " + of_weights);
        CheckLayers("a long text in little memory", cyxwiz::ChooseTextRuntime(&large, counted, needs),
                    {cyxwiz::FormatDataBytes(parts.weights_bytes + parts.cache_bytes + parts.working_bytes) + " of memory", of_weights + " for its copy of the weights",
                     of_text + " to read and hold 20000 tokens of text", cyxwiz::FormatDataBytes(50000000) + " is free"});
        Check(given == 1, "no weight is read for it");
    }

    // Its weights
    const std::string name = model->plan.weights[3].name;
    const auto with = [&](const std::function<bool(std::vector<size_t>&, std::vector<float>&)>& change) -> cyxwiz::TextWeights {
        return [&, change](const cyxwiz::TextPlan& plan, const cyxwiz::TakeTextWeight& take) {
            weights(plan, [&](const std::string& each, const std::vector<size_t>& shape, const float* numbers, size_t count) {
                std::vector<size_t> other = shape;
                std::vector<float> values(numbers, numbers + count);
                if (each == name && !change(other, values)) return;
                take(each, other, values.data(), values.size());
            });
        };
    };
    const auto choose = [&](const cyxwiz::TextWeights& source) { return cyxwiz::ChooseTextRuntime(&layers, source, Needs(60)); };
    CheckLayers("a missing weight", choose(with([](auto&, auto&) { return false; })), {name, "not given"});
    CheckLayers("a weight of another shape", choose(with([](auto& shape, auto&) { return shape.push_back(1), true; })), {name, "shape"});
    CheckLayers("a weight with too few numbers", choose(with([](auto&, auto& values) { return values.pop_back(), true; })), {name, "bytes"});
    CheckLayers("a weight that is not a number", choose(with([](auto&, auto& values) { return values[5] = NAN, true; })), {name, "not finite", "5"});
    CheckLayers("a source that fails", choose([](const auto&, const auto&) { throw std::runtime_error("The file is gone."); }), {"The file is gone."});
    CheckLayers("no package", choose(cyxwiz::WeightsOfPackage((fs::temp_directory_path() / "no such.cyxmodel").string())), {"no such"});

    // A caller that knows the reason
    CheckLayers("the caller's reason", cyxwiz::ChooseLayers("This model belongs to another."), {"This model belongs to another."});
}

// ---------------------------------------------------------------------------------------------------------------
// What the screens say
// ---------------------------------------------------------------------------------------------------------------

// A runtime that says what it is, and computes nothing
class SaidRuntime final : public cyxwiz::TextRuntime {
public:
    SaidRuntime(std::string level, uint64_t bytes) : facts_{"a file", true, std::move(level), bytes} {}
    bool Next(const int64_t*, size_t, size_t, std::vector<float>&, const std::function<bool()>&) override { throw std::logic_error("it computes nothing"); }
    const Tokens& HeldTokens() const override { return held_; }
    void Clear() override {}
    cyxwiz::TextRuntimeFacts Facts() const override { return facts_; }

private:
    cyxwiz::TextRuntimeFacts facts_;
    Tokens held_;
};

void TestWords() {
    constexpr uint64_t kMB = 1024 * 1024;
    const auto with_runtime = [](const std::string& level, uint64_t bytes, uint64_t model_bytes) {
        return cyxwiz::PresentTextRuntime({std::make_shared<SaidRuntime>(level, bytes), {}}, model_bytes);
    };
    const auto says = [](const std::string& what, const cyxwiz::TextRuntimePresentation& text, const std::string& written_by, const std::string& memory,
                         const std::string& note) {
        Check(text.written_by == written_by && text.memory == memory && text.note == note,
              what + ": \"" + text.written_by + "\", \"" + text.memory + "\", \"" + text.note + "\"");
    };
    const auto served = [](const std::string& what, const cyxwiz::TextRuntimePresentation& text, const std::string& line) {
        Check(cyxwiz::ServedTextLine(text) == line, what + ", on a server's card: \"" + cyxwiz::ServedTextLine(text) + "\"");
    };
    // A runtime: the level in the words processors are sold with, and its memory beside the model's
    says("a runtime", with_runtime("haswell", 891 * kMB, 538 * kMB), "Text runtime (CPU, AVX2)", "891 MB, beside the model's own 538 MB", "");
    says("a runtime, the model's memory not told", with_runtime("haswell", 902 * kMB, 0), "Text runtime (CPU, AVX2)", "902 MB", "");
    served("a runtime", with_runtime("haswell", 902 * kMB, 0), "Text written by: Text runtime (CPU, AVX2) \xC2\xB7 902 MB");
    Check(with_runtime("skylakex", kMB, 0).written_by == "Text runtime (CPU, AVX-512)", "the level above it");
    Check(with_runtime("x64", kMB, 0).written_by == "Text runtime (CPU, x64)", "the level every such processor has");
    Check(with_runtime("later", kMB, 0).written_by == "Text runtime (CPU, later)", "a level without other words keeps its file's");
    Check(with_runtime("", kMB, 0).written_by == "Text runtime (CPU)", "a file without a level");
    Check(with_runtime("x64", 1536 * kMB, 2048 * kMB).memory == "1.5 GB, beside the model's own 2.0 GB", "gigabytes");
    Check(with_runtime("x64", kMB, kMB - 1024).memory == "1 MB, beside the model's own 1023.0 KB", "a small model's memory is not 0 MB");
    Check(with_runtime("x64", 0, kMB).memory.empty(), "a runtime that does not tell its memory");
    served("a runtime that does not tell its memory", with_runtime("x64", 0, 0), "Text written by: Text runtime (CPU, x64)");
    // The layers: the reason whole, and no memory, because there is no second copy
    const std::string reason = "The model is elsewhere. To use it, open the model again.";
    says("the layers", cyxwiz::PresentTextRuntime({nullptr, reason}, 538 * kMB), "The model's layers", "", reason);
    served("the layers", cyxwiz::PresentTextRuntime({nullptr, reason}), "Text written by: The model's layers");
    // A model that writes no text
    says("no text", cyxwiz::PresentTextRuntime({}, 538 * kMB), "", "", "");
    served("no text", cyxwiz::PresentTextRuntime({}), "");
}

// A memory as a screen writes it, without the code that is checked: a small model's in KB, then whole MB, then GB
std::string Memory(uint64_t bytes) {
    const double kb = static_cast<double>(bytes) / 1024.0;
    std::ostringstream text;
    text << std::fixed;
    if (kb < 1024.0) text << std::setprecision(1) << kb << " KB";
    else if (kb < 1024.0 * 1024.0) text << std::setprecision(0) << kb / 1024.0 << " MB";
    else text << std::setprecision(1) << kb / (1024.0 * 1024.0) << " GB";
    return text.str();
}

uint64_t BytesHeld(const std::shared_ptr<cyxwiz::TextRuntime>& runtime) {
    const auto facts = Counters(runtime);
    return facts.weights_bytes + facts.cache_bytes + facts.working_bytes;
}

// The level of a module file, as a screen names it
std::string LevelOf(const cyxwiz::TextRuntime& runtime) {
    const std::string file = runtime.Facts().name;
    return Has(file, "-haswell.") ? "AVX2" : Has(file, "-skylakex.") ? "AVX-512" : Has(file, "-x64.") ? "x64" : "base";
}

// The rows of Details in their order, `own` being the source's, and what they say of the text
void CheckDetails(const std::string& what, const cyxwiz::LoadedLanguageModel& loaded, const std::vector<std::string>& own) {
    const auto& [runtime, reason] = loaded.text_runtime;
    std::vector<std::string> wanted{"Source", "Context", "Output", "Tokenizer", "Tokenizer hash", "Device", "Text written by"};
    if (runtime) wanted.push_back("Runtime memory");
    wanted.push_back("Model");
    wanted.insert(wanted.end(), own.begin(), own.end());
    std::vector<std::string> keys;
    std::map<std::string, std::string> values;
    for (const auto& fact : loaded.details) keys.push_back(fact.key), values[fact.key] = fact.value;
    Check(keys == wanted, what + ": the rows of Details: " + Json(keys).dump());
    std::cout << what << ": Text written by \"" << values["Text written by"] << "\", Runtime memory \"" << values["Runtime memory"] << "\"\n";
    if (!runtime) {
        Check(values["Text written by"] == "The model's layers", what + ": the layers write: " + values["Text written by"]);
        Check(!reason.empty() && loaded.notes == std::vector<std::string>{reason}, what + ": one note with the whole reason: " + Json(loaded.notes).dump());
    } else {
        const uint64_t holds = BytesHeld(runtime);
        uint64_t model_bytes = 0;
        for (const auto& [name, weight] : loaded.model->GetParameters()) model_bytes += weight.NumElements() * sizeof(float);
        Check(values["Text written by"] == "Text runtime (CPU, " + LevelOf(*runtime) + ")", what + ": the runtime writes: " + values["Text written by"]);
        Check(holds > 0 && runtime->Facts().bytes == holds, what + ": its memory is what the module counts: " + std::to_string(holds) + " bytes");
        Check(model_bytes > 0 && values["Runtime memory"] == Memory(holds) + ", beside the model's own " + Memory(model_bytes),
              what + ": its memory beside the model's " + std::to_string(model_bytes) + " bytes: " + values["Runtime memory"]);
        Check(loaded.notes.empty(), what + ": no note: " + Json(loaded.notes).dump());
    }
}

// A package, as the server's card says it
void CheckCard(const std::string& what, const std::string& package, const std::string& line, const std::string& note) {
    cyxwiz::LocalInferenceServer server;
    if (!Check(server.LoadModel(package), what + ": the server opens it: " + server.GetLastError())) return;
    const auto text = cyxwiz::PresentTextRuntime(server.GetTextRuntime());
    Check(cyxwiz::ServedTextLine(text) == line && text.note == note, what + ": \"" + cyxwiz::ServedTextLine(text) + "\", \"" + text.note + "\"");
}

// ---------------------------------------------------------------------------------------------------------------
// One after another
// ---------------------------------------------------------------------------------------------------------------

void TestOpenedAndClosed() {
    // Two models, one after the other and both at once: each writes its own text
    const auto one = Make(Cases()[1]), two = Make(Cases()[2]);
    Config config;
    config.max_new_tokens = 8;
    const auto wanted_one = cyxwiz::GenerateTokenIdsWithReport(one->layers, kPrompt, config).new_token_ids;
    const auto wanted_two = cyxwiz::GenerateTokenIdsWithReport(two->layers, kPrompt, config).new_token_ids;
    {
        auto runtime = RuntimeOf(one->layers, 60);
        Check(cyxwiz::GenerateTokenIdsWithReport(*runtime, kPrompt, config).new_token_ids == wanted_one, "the first model's reply");
        const auto other = RuntimeOf(two->layers, 60);
        Check(cyxwiz::GenerateTokenIdsWithReport(*other, kPrompt, config).new_token_ids == wanted_two, "the second model's reply");
        Check(cyxwiz::GenerateTokenIdsWithReport(*runtime, kPrompt, config).new_token_ids == wanted_one, "the first model's reply again");
        runtime = RuntimeOf(two->layers, 60);
        Check(wanted_one != wanted_two && cyxwiz::GenerateTokenIdsWithReport(*runtime, kPrompt, config).new_token_ids == wanted_two, "the second in the first one's place");
    }

    // Opened and closed 20 times: the memory is back to where the first closing left it
    cyxwiz::SequentialModel large;
    BuildLarge(large);
    Tokens prompt(100);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int64_t>(37 * i % 8192);
    std::vector<double> after;  // megabytes
    double held = 0.0;
    for (int time = 0; time < 21; ++time) {
        {
            const auto runtime = RuntimeOf(large, 512);
            Check(!cyxwiz::GenerateTokenIdsWithReport(*runtime, prompt, config).new_token_ids.empty(), "it writes");
            const auto facts = Counters(runtime);
            held = static_cast<double>(facts.weights_bytes + facts.cache_bytes + facts.working_bytes) / 1048576.0;
        }
        after.push_back(static_cast<double>(cyxwiz::DetectProcessMemorySnapshot().private_bytes) / 1048576.0);
    }
    std::cout << "opened and closed 21 times: a runtime holds " << Short(held) << " MB; the program held " << after.front() << " MB after the first closing, "
              << *std::max_element(after.begin() + 1, after.end()) << " MB at most after the others and " << after.back() << " MB after the last\n";
    Check(after.back() - after.front() < 0.1 * held, "the memory is back after 20 more openings: " + Short(after.back() - after.front()) + " MB more, and one model holds " +
                                                         Short(held) + " MB");
}

// ---------------------------------------------------------------------------------------------------------------
// Where a model is opened
// ---------------------------------------------------------------------------------------------------------------

// A package's weights are the layers' weights: the same names, shapes and order, and a token that gives zeros has a row
// of zeros, which a tied output reads too
void TestPackageWeights() {
    const TemporaryFolder folder;
    size_t tried = 0;
    for (const Case& from : Cases()) {
        if (!Has(from.label, "tied output") && !Has(from.label, "looped 3 times with a step") && !Has(from.label, "attention layer")) continue;
        ++tried;
        const auto model = Make(from);
        const std::string path = (folder.path / (model->name + ".cyxmodel")).string();
        cyxwiz::ExportOptions options;
        options.format = cyxwiz::ModelFormat::CyxModel;
        options.include_graph = options.include_training_history = options.include_optimizer_state = false;
        const auto saved = cyxwiz::ModelExporter().ExportCyxModel(model->layers, nullptr, nullptr, "{}", path, options);
        if (!Check(saved.success, model->name + " is saved: " + saved.error_message)) continue;
        // What the layers hold once they are given the package's weights
        model->layers.SetParameters(model->layers.GetParameters());
        std::map<std::string, std::vector<float>> from_layers, from_package;
        const auto into = [](auto& all) {
            return [&all](const std::string& name, const std::vector<size_t>& shape, const float* numbers, size_t count) {
                if (!all.emplace(name + Json(shape).dump(), std::vector<float>(numbers, numbers + count)).second) throw std::runtime_error(name + " was given twice");
            };
        };
        cyxwiz::WeightsOfModel(model->layers)(model->plan, into(from_layers));
        cyxwiz::WeightsOfPackage(path)(model->plan, into(from_package));
        Check(from_layers.size() == model->plan.weights.size() && from_layers == from_package, model->name + ": the package gives what the layers hold");
        const auto choice = cyxwiz::ChooseTextRuntime(&model->layers, cyxwiz::WeightsOfPackage(path), Needs(60));
        if (!Check(choice.runtime != nullptr, model->name + ": " + choice.reason)) continue;
        Tally tally;
        for (const Setting& setting : Settings(kPrompt.size()))
            if (IsShort(setting))
                CheckSame(model->name + " from its package, " + setting.name, cyxwiz::GenerateTokenIdsWithReport(model->layers, kPrompt, setting.config),
                          cyxwiz::GenerateTokenIdsWithReport(*choice.runtime, kPrompt, setting.config), false, tally);
    }
    Check(tried == 6, "three tied outputs, a looped block and two attention layers were tried: " + std::to_string(tried));
}

// The chat's settings a user can change, on a package opened as the LM Generation panel opens one
void CheckChat(const cyxwiz::LoadedLanguageModel& loaded, const std::string& name) {
    const auto& runtime = loaded.text_runtime.runtime;
    const auto encode = [&](const cyxwiz::RenderedPreviewPrompt& prompt) { return loaded.tokenizer->Encode(prompt); };
    std::vector<cyxwiz::GenerationConversationTurn> history;
    Tokens module_cache, layers_cache;
    cyxwiz::LanguageModelRunOptions layers, module;
    layers.seed = module.seed = 11;
    module.runtime = runtime.get();
    layers.reuse_cache = &layers_cache;
    module.reuse_cache = &module_cache;
    for (const auto decoding : {cyxwiz::GenerationPreviewDecoding::Greedy, cyxwiz::GenerationPreviewDecoding::Sampling, cyxwiz::GenerationPreviewDecoding::Beam}) {
        auto settings = loaded.settings;
        settings.decoding = decoding;
        settings.max_new_tokens = 12;
        const auto prompt = cyxwiz::BuildLanguageModelPrompt(settings, history, true, "Name one thing.", encode, static_cast<size_t>(settings.context));
        const std::string what = name + ", " + cyxwiz::GenerationPreviewDecodingLabel(decoding);
        if (!Check(prompt.error.empty(), what + ": " + prompt.error)) return;
        const uint64_t jobs = Counters(runtime).jobs;
        std::string streamed;
        const auto a = cyxwiz::GenerateLanguageModelReply(*loaded.model, *loaded.tokenizer, settings, "Name one thing.", prompt, layers, {}, {});
        Check(Counters(runtime).jobs == jobs, what + ": the layers write when no runtime is given");
        const auto b = cyxwiz::GenerateLanguageModelReply(*loaded.model, *loaded.tokenizer, settings, "Name one thing.", prompt, module, {},
                                                          [&](const std::string& text, size_t) { streamed = text; });
        Check(a.new_token_ids == b.new_token_ids && a.text == b.text && a.stop_reason == b.stop_reason && a.stop_text == b.stop_text,
              what + ": the same reply, " + Text(a.new_token_ids) + " and " + Text(b.new_token_ids));
        Check(Counters(runtime).jobs > jobs && b.used_kv_cache && streamed.rfind(b.text, 0) == 0,
              what + ": the module wrote it, and \"" + b.text + "\" came as it was written: \"" + streamed + "\"");
        history.push_back({"Name one thing.", a.text});
    }
    const auto prompt = cyxwiz::BuildLanguageModelPrompt(loaded.settings, {}, true, "Hi", encode, static_cast<size_t>(loaded.settings.context));
    const uint64_t jobs = Counters(runtime).jobs;
    const auto speed = cyxwiz::MeasureLanguageModelSpeed(*loaded.model, *loaded.tokenizer, loaded.settings, prompt, {}, runtime.get());
    Check(speed.cache_supported && speed.tokens > 0 && speed.cached_tokens_per_second > 0 && speed.uncached_tokens_per_second > 0 && Counters(runtime).jobs > jobs,
          name + ": the speed is measured with the module");
}

void CheckServer(const std::string& package, const cyxwiz::LoadedLanguageModel& loaded, const std::string& name) {
    cyxwiz::LocalInferenceServer server;
    (void)ChoiceLines();
    if (!Check(server.LoadModel(package), name + ": the server opens it: " + server.GetLastError())) return;
    const auto lines = ChoiceLines();
    const auto choice = server.GetTextRuntime();
    if (!Check(choice.runtime && choice.reason.empty() && lines.size() == 1, name + ": the server writes with the module: " + choice.reason)) return;
    std::cout << "the server: " << lines.front() << "\n";
    if (!Check(server.Start(0), name + ": the server starts: " + server.GetLastError())) return;
    httplib::Client client("127.0.0.1", server.GetPort());
    client.set_read_timeout(120);
    for (const bool sampled : {false, true}) {
        Json request = {{"input", "Name one thing."}, {"max_new_tokens", 12}, {"eos_token_id", -1}};
        if (sampled) request.update({{"decoding", "sampling"}, {"temperature", 1.5}, {"top_k", 20}, {"seed", 3}, {"repetition_penalty", 1.1}});
        const uint64_t jobs = Counters(choice.runtime).jobs;
        const auto response = client.Post("/v1/generate", request.dump(), "application/json");
        if (!Check(response && response->status == 200, name + ": the server answers: " + (response ? response->body : "no response"))) break;
        const Json answer = Json::parse(response->body);
        Config config;
        config.max_new_tokens = 12;
        config.token_count = loaded.tokenizer->VocabularySize();
        config.blocked_token_ids = answer.at("blocked_token_ids").get<Tokens>();
        if (sampled) {
            config.sampling_mode = cyxwiz::LanguageModelSamplingMode::Multinomial;
            config.temperature = 1.5f, config.top_k = 20, config.repetition_penalty = 1.1f;
        }
        const auto wanted = cyxwiz::GenerateTokenIdsWithReport(*loaded.model, answer.at("prompt_token_ids").get<Tokens>(), config, sampled ? 3u : 5489u);
        Check(answer.at("new_token_ids") == Json(wanted.new_token_ids), name + ": the server's reply is the layers': " + answer.at("new_token_ids").dump());
        Check(Counters(choice.runtime).jobs - jobs == 12, name + ": a job for the prompt and one for each token after the first: " +
                                                              std::to_string(Counters(choice.runtime).jobs - jobs));
    }
    server.Stop();
    server.UnloadModel();
    Check(!server.GetTextRuntime().runtime && choice.runtime.use_count() == 1, name + ": the server lets go of it with the model");
    Check(cyxwiz::ServedTextLine(cyxwiz::PresentTextRuntime(choice)) ==
              "Text written by: Text runtime (CPU, " + LevelOf(*choice.runtime) + ") \xC2\xB7 " + Memory(BytesHeld(choice.runtime)),
          name + ": the server's card: " + cyxwiz::ServedTextLine(cyxwiz::PresentTextRuntime(choice)));
}

// A package of one block whose graph has a table of `table` positions (0: none), and whose tokenizer cuts a text after
// `limit` tokens (0: never)
std::string SavePackage(const fs::path& folder, size_t table, size_t limit) {
    const std::string longest = std::to_string(table ? table : 4);
    Json graph = {{"nodes", Json::array()}, {"links", Json::array()}};
    const auto add = [&](int id, gui::NodeType type, Json parameters) {
        graph["nodes"].push_back({{"id", id}, {"type", static_cast<int>(type)}, {"name", "Node " + std::to_string(id)}, {"parameters", std::move(parameters)}});
    };
    const auto link = [&](int from, int to) { graph["links"].push_back({{"id", 100 + graph["links"].size()}, {"from_node", from}, {"to_node", to}}); };
    add(1, gui::NodeType::DataInput,
        {{"dataset_name", "small"}, {"shape", "[" + longest + "]"}, {"create_causal_lm_targets", "true"}, {"max_sequence_length", longest}});
    add(2, gui::NodeType::Embedding, {{"num_embeddings", "6"}, {"embedding_dim", "16"}});
    if (table) add(8, gui::NodeType::PositionalEncoding, {{"d_model", "16"}, {"max_sequence_length", longest}, {"encoding_type", "learned"}});
    add(3, gui::NodeType::TransformerDecoder, {{"d_model", "16"}, {"num_heads", "4"}, {"dim_feedforward", "24"}, {"dropout", "0"}, {"norm_first", "true"}});
    add(4, gui::NodeType::TimeDistributed, {{"units", "6"}});
    add(5, gui::NodeType::Output, {{"num_classes", "6"}});
    add(6, gui::NodeType::CrossEntropyLoss, Json::object());
    add(7, gui::NodeType::Adam, {{"learning_rate", "0.001"}});
    link(1, 2), link(2, table ? 8 : 3);
    if (table) link(8, 3);
    link(3, 4), link(4, 5), link(4, 6), link(1, 6), link(7, 6);

    cyxwiz::SequentialModel layers;
    layers.Add<cyxwiz::EmbeddingModule>(6, 16);
    if (table) layers.Add<cyxwiz::LearnedPositionalEmbeddingModule>(16, table);
    layers.Add<cyxwiz::TransformerDecoderModule>(16, 4, 24, 0.0f, true);
    layers.Add<cyxwiz::TimeDistributedDenseModule>(16, 6);
    layers.SetTraining(false);
    const auto made = cyxwiz::MakeTextPlan(layers);
    if (!made.made) throw std::runtime_error("no plan: " + made.reason);
    (void)GiveFilled(layers, made.plan, FillsOf(made.plan), 7);

    const fs::path vocabulary = folder / "vocab.txt";
    std::ofstream(vocabulary, std::ios::binary) << "[PAD]\n[UNK]\nhello\nworld\n";
    cyxwiz::ExportOptions options;
    options.format = cyxwiz::ModelFormat::CyxModel;
    options.include_training_history = options.include_optimizer_state = false;
    options.include_graph = options.include_tokenizer_assets = options.include_sequence_assets = options.sequence_create_causal_lm_targets = true;
    options.text_tokenizer_config_json = Json({{"method", "word"}, {"lowercase", true}, {"max_length", limit}}).dump();
    options.text_tokenizer_vocab_path = vocabulary.string();
    options.sequence_max_sequence_length = table;
    const std::string path = (folder / ("table_" + std::to_string(table) + "_limit_" + std::to_string(limit) + ".cyxmodel")).string();
    const auto saved = cyxwiz::ModelExporter().ExportCyxModel(layers, nullptr, nullptr, graph.dump(), path, options);
    if (!saved.success) throw std::runtime_error("the package is not saved: " + saved.error_message);
    return path;
}

// A server's replies are those of the layers, up to the last position a model has, and both stop at the same one
void CheckServerLengths(size_t table, size_t limit, size_t positions, size_t prompt_length, const std::vector<size_t>& replies) {
    const TemporaryFolder folder;
    const std::string what = "a table of " + std::to_string(table) + " positions and a limit of " + std::to_string(limit) + " tokens";
    const std::string package = SavePackage(folder.path, table, limit);
    cyxwiz::SequentialModel layers;
    const auto read = cyxwiz::ModelImporter().ImportCyxModel(package, layers, {});
    if (!Check(read.success, what + ": the layers are read: " + read.error_message)) return;
    layers.SetTraining(false);
    cyxwiz::LocalInferenceServer server;
    (void)ChoiceLines();
    if (!Check(server.LoadModel(package), what + ": the server opens it: " + server.GetLastError())) return;
    const TextRuntimeChoice choice = server.GetTextRuntime();
    if (positions == 0) CheckLayers(what, choice, {"how long its context is"});
    else if (!Check(choice.runtime != nullptr, what + ": the server writes with the module: " + choice.reason)) return;
    else Check(Counters(choice.runtime).positions == positions, what + ": it holds " + std::to_string(Counters(choice.runtime).positions) + " positions");
    if (!Check(server.Start(0), what + ": the server starts: " + server.GetLastError())) return;
    httplib::Client client("127.0.0.1", server.GetPort());
    client.set_read_timeout(120);
    std::string text;
    for (size_t i = 0; i < prompt_length; ++i) text += i % 3 == 0 ? "hello " : "world ";
    size_t ended = 0;
    for (const size_t count : replies) {
        const std::string each = what + ", a prompt of " + std::to_string(prompt_length) + " tokens and " + std::to_string(count) + " more";
        const auto response = client.Post("/v1/generate", Json({{"input", text}, {"max_new_tokens", count}, {"eos_token_id", -1}}).dump(), "application/json");
        if (!Check(static_cast<bool>(response), each + ": the server answers")) return;
        const Json answer = Json::parse(response->body);
        Tokens prompt;
        for (size_t i = 0; i < prompt_length; ++i) prompt.push_back(i % 3 == 0 ? 4 : 5);  // after the four special tokens
        Config config;
        config.max_new_tokens = count;
        config.token_count = 6;
        config.blocked_token_ids = {0};
        Written wanted;
        const std::string error = Thrown([&] { wanted = cyxwiz::GenerateTokenIdsWithReport(layers, prompt, config); });
        if (!error.empty()) {
            ++ended;
            Check(response->status == 500 && answer.at("error").at("type") == "server_error" && answer.at("error").at("code") == "generation_error",
                  each + ": an error, as from the layers (" + error + "): " + std::to_string(response->status) + " " + response->body);
            std::cout << each << ": " << answer.at("error").at("message").get<std::string>() << " (the layers: " << error << ")\n";
            continue;
        }
        if (!Check(response->status == 200, each + ": a reply, as from the layers: " + std::to_string(response->status) + " " + response->body)) continue;
        Check(answer.at("prompt_token_ids") == Json(prompt) && answer.at("new_token_ids") == Json(wanted.new_token_ids) && wanted.new_token_ids.size() == count,
              each + ": the reply of the layers: " + answer.at("new_token_ids").dump() + " and " + Text(wanted.new_token_ids));
        Check(answer.at("stop_reason") == cyxwiz::LanguageModelGenerationStopReasonName(wanted.stop_reason), each + ": the same end, " + answer.at("stop_reason").dump());
    }
    Check(ended == (table ? 1 : 0), what + ": only a model with a table runs out of positions");
    server.Stop();
}

void TestServerLengths() {
    // The last token written is not read, so 300 and 21 more take 320 positions. An error leaves the server ready.
    for (const size_t limit : {0, 300}) CheckServerLengths(320, limit, 320, 300, {12, 21, 22, 12});
    CheckServerLengths(0, 6, 6 + 256, 6, {12, 256});
    CheckServerLengths(0, 0, 0, 300, {12});
}

std::string FactOf(const cyxwiz::ModelFacts& facts, const std::string& name) {
    for (const auto& [key, value] : facts)
        if (key == name) return value;
    return "no fact " + name;
}

// An import says whether the text runtime can run the model, from the model as it was built. The same weights in the
// network of another layout: one with a layer the text runtime cannot run, and one with branches.
void TestImportsItCannotRun() {
    const TemporaryFolder folder;
    const fs::path weights = fs::path(CYXWIZ_PUBLISHED_LM_FIXTURES) / "published_lm_chat" / "model.safetensors";
    // The shipped layout that reads this model
    Json layout;
    std::ifstream config(weights.parent_path() / "config.json");
    const auto layouts = cyxwiz::model_layout::All();
    const auto* reads = cyxwiz::model_layout::ForModel(*layouts, std::string(std::istreambuf_iterator<char>(config), {}));
    for (const auto& file : fs::directory_iterator(fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "resources" / "model_layouts")) {
        std::ifstream shipped(file.path());
        const Json one = Json::parse(shipped);
        if (reads && one.value("name", "") == reads->name) layout = one;
    }
    if (!Check(!layout.is_null(), "a shipped layout reads the small published model")) return;
    // `change` is given the layout's nodes, and the place of the one it asks for by name
    const auto import = [&](const std::string& name, const std::string& at, const std::function<void(Json&, Json::iterator)>& change) -> std::string {
        Json changed = layout;
        Json& nodes = changed["graph"];
        change(nodes, std::find_if(nodes.begin(), nodes.end(), [&](const Json& one) { return one.value("name", "") == at; }));
        fs::create_directories(folder.path / name);
        std::ofstream(folder.path / name / "layout.json") << changed.dump();
        std::vector<std::string> problems;
        cyxwiz::model_layout::SetUserFolder(folder.path / name, &problems);
        Check(problems.empty(), name + ": the layout is read: " + Json(problems).dump());
        const auto published = cyxwiz::LookAtPublishedModel(weights);
        const std::string package = (folder.path / (name + ".cyxmodel")).string();
        std::string fact;
        const std::string error = Thrown([&] { fact = FactOf(cyxwiz::ImportPublishedModel(published, {0, package}), "Text runtime"); });
        cyxwiz::model_layout::SetUserFolder({});
        Check(error.empty(), name + ": it is imported: " + error);
        std::cout << name << ": " << fact << "\n";
        return fact;
    };
    const auto open = [&](const std::string& name) {
        cyxwiz::LanguageModelLoadRequest request;
        request.source = cyxwiz::LanguageModelLoadRequest::Source::Package;
        request.package_path = (folder.path / (name + ".cyxmodel")).string();
        return cyxwiz::LoadLanguageModel(request, {}, {});
    };

    const std::string layer = import("a layer without a plan", "model.embed_tokens", [](Json&, Json::iterator table) { (*table)["settings"]["max_norm"] = "1000"; });
    const std::string cannot = "cannot run this model: ";
    Check(layer.rfind(cannot, 0) == 0 && Has(layer, "Embedding") && Has(layer, "(layer 0)"), "the import names the layer: " + layer);
    const auto with_layer = open("a layer without a plan");
    CheckDetails("a layer without a plan", with_layer, {"Family"});
    Check(layer.size() > cannot.size() && with_layer.text_runtime.reason == "The text runtime cannot run a layer of this model: " + layer.substr(cannot.size()),
          "opened, its reason names the same layer: " + with_layer.text_runtime.reason);
    CheckCard("a layer without a plan", (folder.path / "a layer without a plan.cyxmodel").string(), "Text written by: The model's layers", with_layer.text_runtime.reason);

    const std::string branches = import("branches", "lm_head", [](Json& nodes, Json::iterator output) {
        nodes.insert(output, Json::object({{"node", "Add"}, {"name", "both"}, {"from", {"model.norm", "model.layers.1"}}}));
    });
    Check(branches == "cannot run this model: its graph has branches", "the import says that the graph has branches: " + branches);
    CheckDetails("branches", open("branches"), {"Family"});

    // A layout whose tokenizer gives no length: the package says no context, and the import asks with that length,
    // not with a tokenizer's usual one
    const std::string no_length = import("no length", "Tokens", [](Json&, Json::iterator tokenizer) { (*tokenizer)["settings"].erase("max_length"); });
    const std::string no_context = "does not say how long its context is, and the text runtime must know how many tokens to hold";
    Check(no_length == cannot + "it " + no_context, "the import says that the model has no context: " + no_length);
    std::string reason;
    const std::string refused = Thrown([&] { reason = open("no length").text_runtime.reason; });
    std::cout << "no length, opened: " << (refused.empty() ? reason : "refused: " + refused) << "\n";
    Check(refused.empty() && reason == "The model " + no_context + ".", "opened, it says the same: " + (refused.empty() ? reason : refused));
}

// A published model whose tokenizer has more tokens than the model gives scores for (tokens that were added to the
// file, and never to the weights). The import says that the text runtime cannot run it, and the screens that open the
// package do what the user pages say: the chat refuses it, and the server opens it and refuses every request.
void TestImportWithMoreTokens() {
    const TemporaryFolder folder;
    const fs::path shipped = fs::path(CYXWIZ_PUBLISHED_LM_FIXTURES) / "published_lm_chat", files = folder.path / "files";
    fs::create_directories(files);
    for (const auto& file : fs::directory_iterator(shipped))
        if (file.is_regular_file()) fs::copy_file(file.path(), files / file.path().filename());
    Json tokenizer = Json::parse(std::ifstream(shipped / "tokenizer.json"));
    for (int id = 420; id < 460; ++id) {
        Json token = tokenizer["added_tokens"].back();
        token["id"] = id, token["content"] = "<|added_" + std::to_string(id) + "|>";
        tokenizer["added_tokens"].push_back(token);
    }
    std::ofstream(files / "tokenizer.json", std::ios::binary) << tokenizer.dump();

    const auto published = cyxwiz::LookAtPublishedModel(files / "model.safetensors");
    Check(published.found && published.problem.empty(), "more tokens than scores: the import's window finds nothing wrong: " + published.problem + " " + published.remedy);
    const std::string package = (folder.path / "more tokens.cyxmodel").string();
    cyxwiz::ModelFacts facts;
    const std::string error = Thrown([&] { facts = cyxwiz::ImportPublishedModel(published, {0, package}); });
    Check(error.empty(), "more tokens than scores: it is imported: " + error);
    const std::string words = "gives scores for 448 tokens, and its tokenizer has 460";
    Check(FactOf(facts, "Text runtime") == "cannot run this model: it " + words, "the import says that it has too few scores: " + FactOf(facts, "Text runtime"));
    (void)ChoiceLines();

    cyxwiz::LanguageModelLoadRequest request;
    request.source = cyxwiz::LanguageModelLoadRequest::Source::Package;
    request.package_path = package;
    const std::string refused = Thrown([&] { (void)cyxwiz::LoadLanguageModel(request, {}, {}); });
    std::cout << "more tokens than scores, opened for the chat: " << refused << "\n";
    Check(Has(refused, "does not give next-token scores for its tokenizer"), "the chat refuses it: " + refused);

    CheckCard("more tokens than scores", package, "Text written by: The model's layers", "The model " + words + ".");
    cyxwiz::LocalInferenceServer server;
    if (!Check(server.LoadModel(package) && server.Start(0), "the server starts with it: " + server.GetLastError())) return;
    httplib::Client client("127.0.0.1", server.GetPort());
    client.set_read_timeout(120);
    const auto response = client.Post("/v1/generate", Json{{"input", "Name one thing."}, {"max_new_tokens", 4}}.dump(), "application/json");
    Check(response && response->status == 400 && Has(response->body, "generation_output_contract_error"),
          "the server refuses every request for text: " + (response ? response->body : "no response"));
}

// A small published model's folder: imported, opened from its package, served
void TestWhereModelsAreOpened() {
    const TemporaryFolder folder;
    const std::string package = (folder.path / "small.cyxmodel").string();
    const auto published = cyxwiz::LookAtPublishedModel(fs::path(CYXWIZ_PUBLISHED_LM_FIXTURES) / "published_lm_chat" / "model.safetensors");
    (void)ChoiceLines();
    const auto facts = cyxwiz::ImportPublishedModel(published, {0, package});
    auto lines = ChoiceLines();
    Check(FactOf(facts, "Text runtime") == "can run this model", "the import says that the text runtime can run it: " + FactOf(facts, "Text runtime"));
    Check(lines.empty(), "the import's check is of the weights in the layers, and no second copy is made for it: " + (lines.empty() ? "" : lines.front()));
    cyxwiz::LanguageModelLoadRequest request;
    request.source = cyxwiz::LanguageModelLoadRequest::Source::Package;
    request.package_path = package;
    const auto loaded = cyxwiz::LoadLanguageModel(request, {}, {});
    lines = ChoiceLines();
    if (!Check(loaded.text_runtime.runtime && loaded.text_runtime.reason.empty() && lines.size() == 1, "the chat's model has its module runtime: " + loaded.text_runtime.reason))
        return;
    Check(Counters(loaded.text_runtime.runtime).positions == static_cast<uint64_t>(loaded.settings.context), "it holds the model's context");
    CheckDetails("the small published model", loaded, {"Family"});
    Check(loaded.details.size() > 7 && Has(loaded.details[7].value, ", beside the model's own 43.3 KB"), "the model's own memory: 11,088 weights of 4 bytes");
    CheckChat(loaded, "the small published model");
    CheckServer(package, loaded, "the small published model");
    TestImportsItCannotRun();
    TestImportWithMoreTokens();
}

// A training checkpoint writes with the module and its own weights; the session's model is left to its layers
void TestCheckpointAndSession() {
    const TemporaryFolder folder;
    const cyxwiz::ScopedDebugRunRootOverrideForTesting debug_root(folder.path / "debug_runs");
    cyxwiz::test::PinTrainingDevice();
    const fs::path parquet = folder.path / "tokens.parquet", graph_file = folder.path / "small.cyxgraph", checkpoints = folder.path / "checkpoints";
    if (!Check(cyxwiz::test::WriteTokenWindows(CYXWIZ_SOURCE_ROOT, parquet, 0, 8), "the training data is written")) return;
    cyxwiz::GraphTrainingJobRequest job;
    Json graph = cyxwiz::test::LoadTokenWindowGraph(CYXWIZ_SOURCE_ROOT);
    for (Json& node : graph["nodes"]) {
        if (node.value("type", 0) == static_cast<int>(gui::NodeType::DataInput)) node["parameters"]["file_path"] = parquet.string();
        if (node["parameters"].contains("batch_size")) node["parameters"]["model_seed"] = "7";  // the same model in every run
    }
    job.graph_json = graph.dump();
    std::ofstream(graph_file, std::ios::binary) << job.graph_json;
    job.epochs_override = 2;
    job.checkpoint_dir_override = checkpoints.string();
    const auto trained = cyxwiz::RunGraphTrainingJob(job);
    if (!Check(trained.ok, "the small graph trains: " + trained.error)) return;
    fs::path run;
    for (const auto& entry : fs::directory_iterator(checkpoints))
        if (entry.is_directory()) run = entry.path();

    cyxwiz::LanguageModelLoadRequest request;
    request.source = cyxwiz::LanguageModelLoadRequest::Source::Checkpoint;
    request.graph_path = graph_file.string();
    request.checkpoint_path = run.string();
    (void)ChoiceLines();
    const auto loaded = cyxwiz::LoadLanguageModel(request, {}, {});
    Check(loaded.text_runtime.runtime && ChoiceLines().size() == 1, "a checkpoint's model has its module runtime: " + loaded.text_runtime.reason);
    CheckDetails("a training checkpoint", loaded, {"Weights", "Graph", "Tokenizer from", "Saved", "Validation", "Training"});
    if (loaded.text_runtime.runtime) CheckChat(loaded, "a training checkpoint");

    cyxwiz::PreparedGraphJob prepared;
    const auto refused = cyxwiz::PrepareGraphJob(job, prepared);
    auto& training = cyxwiz::TrainingManager::Instance();
    const auto session = training.LoadCheckpointForEvaluation(prepared.config, prepared.datasets[prepared.config.dataset_name], run.string());
    if (!Check(refused.error.empty() && session.success, "the session has a model: " + refused.error + session.error_message)) return;
    (void)ChoiceLines();
    request = {};
    request.source = cyxwiz::LanguageModelLoadRequest::Source::Session;
    const auto of_session = cyxwiz::LoadLanguageModel(request, {}, {});
    CheckLayers("the session's model", of_session.text_runtime, {"this session's model", "package"});
    CheckDetails("the session's model", of_session, {"Weights"});
    training.ClearTrainedModel();
}

// The device is a card: the module computes on the processor only, so the layers write
void TestOnACard() {
    const auto model = Make(Cases()[1]);
    (void)ChoiceLines();
    CheckLayers("the model is on a card", cyxwiz::ChooseTextRuntime(&model->layers, cyxwiz::WeightsOfModel(model->layers), Needs(60)), {"processor", "Preferences > Devices"});
    const TemporaryFolder folder;
    const std::string package = (folder.path / "small.cyxmodel").string();
    (void)cyxwiz::ImportPublishedModel(cyxwiz::LookAtPublishedModel(fs::path(CYXWIZ_PUBLISHED_LM_FIXTURES) / "published_lm_chat" / "model.safetensors"), {0, package});
    cyxwiz::LanguageModelLoadRequest request;
    request.source = cyxwiz::LanguageModelLoadRequest::Source::Package;
    request.package_path = package;
    (void)ChoiceLines();
    const auto loaded = cyxwiz::LoadLanguageModel(request, {}, {});
    CheckLayers("a package opened for the chat", loaded.text_runtime, {"processor"});
    CheckDetails("a package opened for the chat", loaded, {"Family"});
    cyxwiz::LocalInferenceServer server;
    Check(server.LoadModel(package), "the server opens it: " + server.GetLastError());
    CheckLayers("a package opened by the server", server.GetTextRuntime(), {"processor"});
    CheckCard("a package opened by the server", package, "Text written by: The model's layers", loaded.text_runtime.reason);
}

// ---------------------------------------------------------------------------------------------------------------
// A published model
// ---------------------------------------------------------------------------------------------------------------

// How fast, as the chat writes and with every token shown: a long prompt read, and 64 tokens written
void MeasureSpeed(const cyxwiz::LoadedLanguageModel& loaded) {
    using Clock = std::chrono::steady_clock;
    const auto encode = [&](const cyxwiz::RenderedPreviewPrompt& prompt) { return loaded.tokenizer->Encode(prompt); };
    std::string message = "Say which of these float on water:";
    for (int i = 0; i < 60; ++i) message += " a cork, a stone, a leaf, a key and a boat;";
    auto settings = loaded.settings;
    for (const bool with_module : {false, true}) {
        const std::string what = with_module ? "the module" : "the layers";
        cyxwiz::LanguageModelRunOptions options;
        options.ignore_stops = true;
        if (with_module) options.runtime = loaded.text_runtime.runtime.get();
        // The best of three: seconds of the whole reply, and from its first token to its last
        const auto best = [&](const std::string& text, int tokens, size_t& read) {
            settings.max_new_tokens = tokens;
            const auto prompt = cyxwiz::BuildLanguageModelPrompt(settings, {}, true, text, encode, static_cast<size_t>(settings.context));
            read = prompt.ids.size();
            std::pair<double, double> seconds{1e9, 1e9};
            for (int time = 0; time < 3; ++time) {
                Clock::time_point first, last;
                const auto reply = cyxwiz::GenerateLanguageModelReply(*loaded.model, *loaded.tokenizer, settings, "", prompt, options, {}, [&](const std::string&, size_t count) {
                    last = Clock::now();
                    if (count == 1) first = last;
                });
                seconds.first = (std::min)(seconds.first, reply.seconds);
                seconds.second = (std::min)(seconds.second, std::chrono::duration<double>(last - first).count());
            }
            return seconds;
        };
        size_t read = 0;
        settings.decoding = cyxwiz::GenerationPreviewDecoding::Greedy;
        const double reading = best(message, 1, read).first;
        std::cout << what << " read a prompt of " << read << " tokens: " << Short(static_cast<double>(read) / reading) << " tokens/s\n";
        for (const auto decoding : {cyxwiz::GenerationPreviewDecoding::Greedy, cyxwiz::GenerationPreviewDecoding::Sampling}) {
            settings.decoding = decoding;
            const auto [whole, after_first] = best("Tell me of the sea.", 64, read);
            std::cout << what << " write 64 tokens (" << cyxwiz::GenerationPreviewDecodingLabel(decoding) << "): " << Short(64.0 / whole) << " tokens/s with the prompt of "
                      << read << " tokens, " << Short(63.0 / after_first) << " after the first token\n";
        }
    }
}

// A published model, imported and opened from its package as a chat opens it
struct PublishedModel {
    TemporaryFolder folder;
    std::string package;
    cyxwiz::LoadedLanguageModel loaded;
};

bool OpenPublished(const fs::path& folder, PublishedModel& model) {
    const auto published = cyxwiz::LookAtPublishedModel(folder / "model.safetensors");
    if (!Check(published.found && published.problem.empty(), "the published model can be imported: " + published.problem + " " + published.remedy)) return false;
    model.package = (model.folder.path / "model.cyxmodel").string();
    (void)cyxwiz::ImportPublishedModel(published, {0, model.package});
    cyxwiz::LanguageModelLoadRequest request;
    request.source = cyxwiz::LanguageModelLoadRequest::Source::Package;
    request.package_path = model.package;
    (void)ChoiceLines();
    const auto start = std::chrono::steady_clock::now();
    model.loaded = cyxwiz::LoadLanguageModel(request, {}, {});
    std::cout << "opened in " << Short(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()) << " s\n";
    const auto lines = ChoiceLines();
    if (!Check(model.loaded.text_runtime.runtime && lines.size() == 1, "the published model has its module runtime: " + model.loaded.text_runtime.reason)) return false;
    std::cout << lines.front() << "\n";
    CheckDetails("the published model", model.loaded, {"Family"});
    return true;
}

void TestPublishedModel(const fs::path& folder, const char* scores_file) {
    PublishedModel model;
    if (!OpenPublished(folder, model)) return;
    const auto& [temporary, package, loaded] = model;
    const auto& runtime = loaded.text_runtime.runtime;
    auto& layers = *loaded.model->AsSequentialModel();
    const auto made = cyxwiz::MakeTextPlan(layers);
    const size_t width = made.plan.score_width;

    // The memory told, and the memory taken
    const auto files = cyxwiz::FindTextModuleFiles(cyxwiz::core::ExecutableDirectory());
    const auto facts = Counters(runtime);
    const auto told = ModuleRuntime::Sizes(*files.usable.front(), made.plan, {facts.positions, 0, facts.threads});
    const double said = static_cast<double>(told.weights_bytes + told.cache_bytes + told.working_bytes);
    const double holds = static_cast<double>(facts.weights_bytes + facts.cache_bytes + facts.working_bytes);
    std::cout << "told " << said / 1048576.0 << " MB (" << told.weights_bytes / 1048576.0 << " weights, " << told.cache_bytes / 1048576.0 << " for " << facts.positions
              << " positions, " << told.working_bytes / 1048576.0 << " to work in), holds " << holds / 1048576.0 << " MB\n";
    Check(std::fabs(holds - said) <= 0.1 * said, "the memory it takes is what it told");
    {  // and as the system counts it, for one more runtime that has written a reply
        const auto taken = [] { return static_cast<double>(cyxwiz::DetectProcessMemorySnapshot().private_bytes); };
        cyxwiz::FreeUnusedDeviceMemory();
        const double before = taken();
        const auto another = RuntimeOf(layers, facts.positions);
        Config config;
        config.max_new_tokens = 4;
        (void)cyxwiz::GenerateTokenIdsWithReport(*another, {1, 2, 3}, config);
        const double grew = taken() - before;
        std::cout << "the program grew by " << grew / 1048576.0 << " MB for it\n";
        Check(grew <= 1.1 * said, "the program grows by what was told: " + Short(grew / said) + " of it");
    }

    // The best token at every place of the stored texts, one token at a time
    if (!scores_file) std::cout << "PyTorch's scores: skipped (set CYXWIZ_PUBLISHED_LM_SCORES)\n";
    else {
        std::map<std::string, std::vector<float>> weights;
        cyxwiz::WeightsOfPackage(package)(made.plan, [&](const std::string& name, const std::vector<size_t>&, const float* numbers, size_t count) {
            weights[name].assign(numbers, numbers + count);
        });
        std::ifstream in(scores_file);
        const Json truth = Json::parse(in);
        size_t places = 0, as_pytorch = 0, as_layers = 0;
        double from_exact = 0.0, from_layers = 0.0, layers_from_exact = 0.0;
        for (const Json& item : truth.at("items")) {
            const auto ids = item.at("ids").get<Tokens>(), best = item.at("argmax").get<Tokens>();
            const std::vector<float> of_layers = Numbers(layers.Forward(cyxwiz::Tensor({1, ids.size()}, ids.data(), cyxwiz::DataType::Int64)));
            const std::vector<double> exact = text_plan_reference::Run(made.plan, weights, ids);
            std::vector<float> scores;
            for (size_t at = 0; at < ids.size(); ++at) {
                Check(runtime->Next(&ids[at], 1, at, scores) && scores.size() == width, "scores at every place");
                const auto place = static_cast<int64_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
                const float* row = &of_layers[at * width];
                as_pytorch += place == best.at(at);
                as_layers += place == std::max_element(row, row + width) - row;
                for (size_t i = 0; i < width; ++i) {
                    from_exact = (std::max)(from_exact, std::fabs(scores[i] - exact[at * width + i]));
                    from_layers = (std::max)(from_layers, std::fabs(static_cast<double>(scores[i]) - row[i]));
                    layers_from_exact = (std::max)(layers_from_exact, std::fabs(row[i] - exact[at * width + i]));
                }
                ++places;
            }
        }
        std::cout << "the best token at " << places << " places: PyTorch's at " << as_pytorch << ", the layers' at " << as_layers << "; scores at most " << Short(from_exact)
                  << " from double precision (the layers " << Short(layers_from_exact) << "), " << Short(from_layers) << " from the layers\n";
        Check(places > 0 && as_pytorch == places && as_layers == places, "the best token of PyTorch and of the layers at every place");
        Check(from_exact <= kLimit, "the module's scores are those of double precision: " + Short(from_exact));
        runtime->Clear();
    }
    CheckChat(loaded, "the published model");
    CheckServer(package, loaded, "the published model");

    MeasureSpeed(loaded);
}

}  // namespace

int main(int argc, char** argv) {
    spdlog::default_logger()->sinks() = {g_log};
    spdlog::set_level(spdlog::level::trace);
    Try("what the screens say", TestWords);
    const cyxwiz::Device* device = cyxwiz::Device::GetCurrentDevice();
    if (device && device->GetType() != cyxwiz::DeviceType::CPU) {
        Try("on a card", TestOnACard);
    } else if (argc > 1 && std::string(argv[1]) == "speed") {
        Try("the speed of a published model", [] {
            const char* folder = std::getenv("CYXWIZ_PUBLISHED_LM_DIR");
            PublishedModel model;
            if (Check(folder && *folder, "set CYXWIZ_PUBLISHED_LM_DIR") && OpenPublished(folder, model)) MeasureSpeed(model.loaded);
        });
    } else {
        Try("the same replies", TestReplies);
        Try("the example graph", TestExampleGraph);
        Try("from one reply to the next", TestTurns);
        Try("cancelled", TestCancel);
        Try("a full context", TestFullContext);
        Try("what goes wrong", TestWhatGoesWrong);
        Try("one after another", TestOpenedAndClosed);
        Try("a package's weights", TestPackageWeights);
        Try("where models are opened", TestWhereModelsAreOpened);
        Try("how long a server's text can be", TestServerLengths);
        Try("a checkpoint and the session's model", TestCheckpointAndSession);
        const char* folder = std::getenv("CYXWIZ_PUBLISHED_LM_DIR");
        if (folder && *folder) Try("a published model", [&] { TestPublishedModel(folder, std::getenv("CYXWIZ_PUBLISHED_LM_SCORES")); });
        else std::cout << "A published model: skipped (set CYXWIZ_PUBLISHED_LM_DIR)\n";
    }
    if (g_failures) {
        std::cerr << g_failures << " of " << g_checks << " checks failed\n";
        return 1;
    }
    std::cout << "The text runtime module in the Engine: " << g_checks << " checks\n";
    return 0;
}
