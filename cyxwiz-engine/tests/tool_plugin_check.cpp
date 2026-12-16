// cyxwiz-plugin-check: load C++ plugin folders the way the Engine does and
// check their trainable nodes (TOFIX125 P5 step 5.3, Part D8).
//
//   cyxwiz-plugin-check [--scratch] [--open <file>]... <plugin folder> [<plugin folder> ...]
//
// For each folder: read plugin.json, load the library (the build fingerprint
// is checked before the plugin is created; the library's static
// initialisers have already run), grant the permissions plugin.json declares
// for this run, initialise the plugin, list the
// nodes it registers, and for each trainable node check its output shape and
// its gradients with the node's default settings, as the Plugin Manager's
// "Check gradient" does; list its dataset formats and analytics (TOFIX181);
// create two copies of each environment it offers, reset them and step them
// with mid-range actions, every value finite (TOFIX195); list its panels
// (they are not drawn: the check has no window) and its programs (each file
// is there; none is started).
// With --open, read each file through the plugin's dataset format as Data
// Input's Apply does (the format its extension and CanLoad pick, every batch,
// the data validated), and run each of its analytics on the columns that
// analytic reads, as Explore > Plugins does.
// With --scratch, the run uses a user profile of its own (the plugin cache,
// settings and permissions), removed at the end: scripts and CI pass it.
// Exit code 0 when every folder loads, registers something (a panel counts), every node and
// environment passes, and every file opens and every analytic answers.
#include <cyxwiz/gradient_check.h>
#include "../src/core/extension_node_registry.h"
#include "../src/core/user_folders.h"
#include "../src/plugin/plugin_loader.h"
#include "../src/plugin/plugin_manager.h"
#include "../src/plugin/registries/plugin_analytics_registry.h"
#include "../src/plugin/registries/plugin_data_loader_registry.h"
#include "../src/plugin/registries/plugin_environment_registry.h"
#include "../src/plugin/registries/plugin_task_registry.h"
#include "../src/plugin/registries/plugin_panel_registry.h"
#include "../src/plugin/security/permission_store.h"

#include <arrow/api.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

long CurrentProcessId() {
#if defined(_WIN32)
    return static_cast<long>(::_getpid());
#else
    return static_cast<long>(::getpid());
#endif
}

std::string ShapeText(const std::vector<size_t>& shape) {
    std::string text;
    for (const size_t d : shape) text += (text.empty() ? "" : ", ") + std::to_string(d);
    return "[" + text + "]";
}

std::string Number(double value) {
    std::ostringstream text;
    text << std::fixed << std::setprecision(4) << value;
    return text.str();
}

bool Reads(cyxwiz::plugin::AnalyticsColumns columns, const arrow::DataType& type) {
    switch (columns) {
        case cyxwiz::plugin::AnalyticsColumns::Numeric:
            return arrow::is_integer(type.id()) || arrow::is_floating(type.id());
        case cyxwiz::plugin::AnalyticsColumns::Text:
            return arrow::is_string(type.id());
        case cyxwiz::plugin::AnalyticsColumns::Any:
            break;
    }
    return true;
}

// Each analytic of the plugin on the columns of `table` it reads (up to its
// maximum), as Explore > Plugins runs it with its default columns.
bool RunAnalytics(const std::string& plugin_id, const std::string& file_name,
                  const std::shared_ptr<arrow::Table>& table) {
    auto& analytics = cyxwiz::plugin::PluginAnalyticsRegistry::Instance();
    bool ok = true;
    for (const auto& analytic : analytics.Analytics()) {
        if (analytic.plugin_id != plugin_id) continue;
        const auto& info = analytic.info;
        std::vector<int> columns;
        std::string names;
        for (int i = 0; i < table->num_columns(); ++i) {
            if (info.max_columns > 0 && static_cast<int>(columns.size()) >= info.max_columns) break;
            if (!Reads(info.columns, *table->field(i)->type())) continue;
            columns.push_back(i);
            names += (names.empty() ? "" : ", ") + table->field(i)->name();
        }
        const int needed = std::max(1, info.min_columns);
        if (static_cast<int>(columns.size()) < needed) {
            std::cout << "  analytic " << info.name << " on " << file_name << ": not run, the file has "
                      << columns.size() << " column(s) it reads and it needs " << needed << "\n";
            continue;
        }
        auto chosen = table->SelectColumns(columns);
        if (!chosen.ok()) {
            std::cout << "  FAIL analytic " << info.name << " on " << file_name << ": " << chosen.status().message()
                      << "\n";
            ok = false;
            continue;
        }
        const auto result =
            analytics.Compute(info.analytics_id, std::make_shared<arrow::TableBatchReader>(*chosen));
        if (!result.success) {
            std::cout << "  FAIL analytic " << info.name << " on " << file_name << " (" << names
                      << "): " << result.error_message << "\n";
            ok = false;
            continue;
        }
        std::string answer;
        if (result.has_scalar) answer = Number(result.scalar_value);
        for (size_t i = 0; i < result.vector_value.size(); ++i) {
            const std::string label = i < result.vector_labels.size() ? result.vector_labels[i] : std::to_string(i + 1);
            answer += (answer.empty() ? "" : ", ") + label + " " + Number(result.vector_value[i]);
        }
        if (answer.empty()) answer = result.text_value.empty() ? "(no values)" : result.text_value;
        std::cout << "  ok   analytic " << info.name << " on " << file_name << " (" << names << "): " << answer
                  << "\n";
    }
    return ok;
}

// Reads `file` through the plugin's dataset format as Data Input's Apply
// does, then runs the plugin's analytics on it.
bool OpenThrough(const std::string& plugin_id, const fs::path& file) {
    auto& loaders = cyxwiz::plugin::PluginDataLoaderRegistry::Instance();
    std::vector<cyxwiz::plugin::PluginDataLoaderRegistry::Loader> own;
    for (const auto& loader : loaders.Loaders())
        if (loader.plugin_id == plugin_id) own.push_back(loader);
    const std::string file_name = file.filename().string();
    if (own.empty()) {
        std::cout << "  open " << file_name << ": the plugin adds no dataset format\n";
        return true;
    }
    if (!fs::is_regular_file(file)) {
        std::cout << "  FAIL open " << file_name << ": no such file (" << file.string() << ")\n";
        return false;
    }
    std::string extension = file.extension().string();
    if (!extension.empty()) extension.erase(0, 1);
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const auto by_extension = std::find_if(own.begin(), own.end(), [&](const auto& loader) {
        return std::find(loader.info.extensions.begin(), loader.info.extensions.end(), extension) !=
               loader.info.extensions.end();
    });
    if (by_extension == own.end()) {
        std::cout << "  FAIL open " << file_name << ": no dataset format of this plugin reads ." << extension
                  << " files\n";
        return false;
    }
    const std::string loader_id = loaders.LoaderForFile(file.string());
    const auto chosen = std::find_if(own.begin(), own.end(),
                                     [&](const auto& loader) { return loader.info.loader_id == loader_id; });
    if (chosen == own.end()) {
        std::cout << "  FAIL open " << file_name << ": " << by_extension->info.format_name
                  << " does not take the file (its CanLoad returned false)\n";
        return false;
    }

    auto opened = loaders.Open(loader_id, file.string());
    if (!opened.ok()) {
        std::cout << "  FAIL open " << file_name << ": " << opened.status().message() << "\n";
        return false;
    }
    std::shared_ptr<arrow::RecordBatchReader> reader = std::move(opened).ValueUnsafe();
    std::vector<std::shared_ptr<arrow::RecordBatch>> batches;
    while (true) {
        std::shared_ptr<arrow::RecordBatch> batch;
        const auto status = reader->ReadNext(&batch);
        if (!status.ok()) {
            std::cout << "  FAIL open " << file_name << ": batch " << batches.size() + 1 << ": " << status.message()
                      << "\n";
            return false;
        }
        if (!batch) break;
        batches.push_back(std::move(batch));
    }
    const auto schema = reader->schema();
    reader.reset();  // releases the plugin's stream, as Apply does before using the data
    auto table = arrow::Table::FromRecordBatches(schema, batches);
    if (!table.ok()) {
        std::cout << "  FAIL open " << file_name << ": " << table.status().message() << "\n";
        return false;
    }
    if (const auto valid = (*table)->ValidateFull(); !valid.ok()) {
        std::cout << "  FAIL open " << file_name << ": the data is not valid Arrow: " << valid.message() << "\n";
        return false;
    }
    std::string columns;
    for (const auto& field : schema->fields())
        columns += (columns.empty() ? "" : ", ") + field->name() + " (" + field->type()->ToString() + ")";
    std::cout << "  ok   open " << file_name << " as " << chosen->info.format_name << ": " << (*table)->num_rows()
              << " rows, " << (*table)->num_columns() << " columns in " << batches.size()
              << (batches.size() == 1 ? " batch" : " batches") << "\n";
    std::cout << "         columns: " << columns << "\n";
    return RunAnalytics(plugin_id, file_name, *table);
}

// An environment whose task is built in the graph has no task here, so it is not stepped: its plugin
// must offer the term kinds, and checking an empty task must give a reason, not a crash.
bool CheckTaskEnvironment(const cyxwiz::plugin::PluginEnvironmentRegistry::Environment& environment) {
    const auto& info = environment.info;
    const auto fail = [&](const std::string& why) {
        std::cout << "  FAIL environment " << info.id << ": " << why << "\n";
        return false;
    };
    auto& tasks = cyxwiz::plugin::PluginTaskRegistry::Instance();
    cyxwiz::plugin::PluginTaskDescription description;
    if (!tasks.Find(environment.plugin_id, description))
        return fail("it takes its task from the graph (task_setting), but the plugin offers no ITaskProvider");
    if (description.kinds.empty()) return fail("the plugin's ITaskProvider lists no term kinds");
    cyxwiz::plugin::PluginTaskCheck check;
    std::string error;
    if (!tasks.Check(environment.plugin_id, "{}", check, error)) return fail(error);
    if (check.fits || check.message.empty()) return fail("an empty task must not fit, and the check must say why");
    // A graph's compile cannot ask the task provider (it runs off the main thread): it refuses a task
    // through DescribeEnvironment, which so must refuse what CheckTask refuses
    cyxwiz::plugin::PluginEnvironmentRegistry::Environment described;
    std::string describe_error;
    if (cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Describe(environment.key, {{info.task_setting, "{}"}},
                                                                       described, describe_error))
        return fail("DescribeEnvironment accepts an empty task: it must refuse a task that CheckTask says does not fit");
    if (describe_error.empty()) return fail("DescribeEnvironment refuses an empty task without saying why");
    std::cout << "  ok   environment " << info.id << " (its task comes from the graph: " << description.kinds.size()
              << " term kinds, " << tasks.Models(environment.plugin_id).size() << " models; not stepped)\n";
    return true;
}

// An environment that lists quantities gives them (plugin API 1.7): every one selected, two batches of
// the same seed stepped side by side. Every value is written anew after each step and is a number, the
// two batches agree, and a whole final row is written for a copy whose episode ended in the step and
// nothing for another.
bool CheckEnvironmentQuantities(const cyxwiz::plugin::PluginEnvironmentRegistry::Environment& environment) {
    const auto& info = environment.info;  // as DescribeEnvironment gives it
    const auto fail = [&](const std::string& why) {
        std::cout << "  FAIL environment " << info.id << " quantities: " << why << "\n";
        return false;
    };
    constexpr int kCopies = 2;
    constexpr float kUntouched = -12345.5f;
    std::string error;
    std::vector<std::string> names;
    size_t width = 0;
    for (const auto& q : info.quantities) {
        names.push_back(q.name);
        width += static_cast<size_t>(q.size);
    }
    const size_t obs_size = static_cast<size_t>(info.observation_size);
    const size_t act_size = static_cast<size_t>(info.action_size);
    std::vector<float> actions(kCopies * act_size, 0.0f);
    if (!info.discrete_actions) {
        for (size_t i = 0; i < actions.size(); ++i)
            actions[i] = 0.5f * (info.action_low[i % act_size] + info.action_high[i % act_size]);
    }
    struct Side {
        std::unique_ptr<cyxwiz::plugin::EnvironmentBatch> batch;
        std::vector<float> obs, final_obs, rewards, values, final_values;
        std::vector<uint8_t> terminated, truncated;
    };
    Side sides[2];
    for (auto& side : sides) {
        side.batch = cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Create(environment.key, {}, kCopies, error);
        if (!side.batch) return fail(error);
        bool same = side.batch->Info().quantities.size() == info.quantities.size();
        for (size_t i = 0; same && i < info.quantities.size(); ++i)
            same = side.batch->Info().quantities[i].name == info.quantities[i].name &&
                   side.batch->Info().quantities[i].size == info.quantities[i].size;
        if (!same) return fail("DescribeEnvironment lists other quantities when it is asked again");
        if (!side.batch->SelectQuantities(names, error)) return fail("selecting every quantity: " + error);
        side.obs.resize(kCopies * obs_size);
        side.final_obs.resize(kCopies * obs_size);
        side.rewards.resize(kCopies);
        side.terminated.resize(kCopies);
        side.truncated.resize(kCopies);
        side.values.assign(kCopies * width, kUntouched);
        side.final_values.assign(kCopies * width, kUntouched);
        if (!side.batch->Reset(7, side.obs.data(), error)) return fail("reset: " + error);
        if (!side.batch->ReadQuantities(side.values.data(), side.final_values.data(), error))
            return fail("reading after the reset: " + error);
        for (const float v : side.values)
            if (!std::isfinite(v) || v == kUntouched) return fail("a value after the reset is not a number, or was not written");
        for (const float v : side.final_values)
            if (v != kUntouched) return fail("a reset wrote a final value (no episode has ended)");
    }
    if (sides[0].values != sides[1].values) return fail("two batches of the same seed start with different values");
    int ended = 0;
    for (int step = 0; step < 20; ++step) {
        const std::string at = "step " + std::to_string(step);
        for (auto& side : sides) {
            const cyxwiz::plugin::PluginEnvironmentStepBuffers out{side.obs.data(), side.rewards.data(), side.terminated.data(),
                                                                   side.truncated.data(), side.final_obs.data()};
            if (!side.batch->Step(actions.data(), out, error)) return fail(at + ": " + error);
            std::fill(side.values.begin(), side.values.end(), kUntouched);
            std::fill(side.final_values.begin(), side.final_values.end(), kUntouched);
            if (!side.batch->ReadQuantities(side.values.data(), side.final_values.data(), error)) return fail(at + ": " + error);
            for (const float v : side.values)
                if (!std::isfinite(v) || v == kUntouched) return fail(at + ": a value is not a number, or was not written");
            for (int i = 0; i < kCopies; ++i) {
                const bool copy_ended = side.terminated[i] || side.truncated[i];
                const std::string copy = at + ": copy " + std::to_string(i);
                size_t written = 0;
                for (size_t k = 0; k < width; ++k) {
                    const float v = side.final_values[static_cast<size_t>(i) * width + k];
                    written += v != kUntouched ? 1 : 0;
                    if (!std::isfinite(v)) return fail(copy + " got a final value that is not a number");
                }
                if (copy_ended && written != width)
                    return fail(copy + " ended and got " + std::to_string(written) + " of its " + std::to_string(width) +
                                " final numbers");
                if (!copy_ended && written > 0) return fail(copy + " goes on and its final values were written");
            }
        }
        for (int i = 0; i < kCopies; ++i) ended += (sides[0].terminated[i] || sides[0].truncated[i]) ? 1 : 0;
        if (sides[0].values != sides[1].values || sides[0].final_values != sides[1].final_values)
            return fail(at + ": two batches of the same seed gave different values");
    }
    std::cout << "  ok   environment " << info.id << " quantities (" << info.quantities.size() << " by name, " << width
              << " numbers a copy, 2 batches x 20 steps agree, " << ended << (ended == 1 ? " episode" : " episodes")
              << " ended)\n";
    return true;
}

// An environment that says it starts single copies again does (plugin API 1.7): in two batches of the
// same seed the first copy's episode is ended every third step, or the next one it goes on in. Its row gets the
// next episode's first observation, the other copy's row is left, and the two batches agree to the end.
bool CheckEnvironmentRestarts(const cyxwiz::plugin::PluginEnvironmentRegistry::Environment& environment) {
    const auto& info = environment.info;
    const auto fail = [&](const std::string& why) {
        std::cout << "  FAIL environment " << info.id << " restarts: " << why << "\n";
        return false;
    };
    constexpr int kCopies = 2;
    constexpr float kUntouched = -12345.5f;
    const size_t obs_size = static_cast<size_t>(info.observation_size), act_size = static_cast<size_t>(info.action_size);
    std::vector<float> actions(kCopies * act_size, 0.0f);
    if (!info.discrete_actions) {
        for (size_t i = 0; i < actions.size(); ++i)
            actions[i] = 0.5f * (info.action_low[i % act_size] + info.action_high[i % act_size]);
    }
    struct Side {
        std::unique_ptr<cyxwiz::plugin::EnvironmentBatch> batch;
        std::vector<float> obs, final_obs, rewards;
        std::vector<uint8_t> terminated, truncated;
        int last = 0;  // the step of the last restart
    };
    Side sides[2];
    std::string error;
    for (auto& side : sides) {
        side.batch = cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Create(environment.key, {}, kCopies, error);
        if (!side.batch) return fail(error);
        side.obs.resize(kCopies * obs_size);
        side.final_obs.resize(kCopies * obs_size);
        side.rewards.resize(kCopies);
        side.terminated.resize(kCopies);
        side.truncated.resize(kCopies);
        if (!side.batch->Reset(7, side.obs.data(), error)) return fail("reset: " + error);
    }
    int restarts = 0;
    for (int step = 1; step <= 20; ++step) {
        const std::string at = "step " + std::to_string(step);
        for (auto& side : sides) {
            const cyxwiz::plugin::PluginEnvironmentStepBuffers out{side.obs.data(), side.rewards.data(), side.terminated.data(),
                                                                   side.truncated.data(), side.final_obs.data()};
            if (!side.batch->Step(actions.data(), out, error)) return fail(at + ": " + error);
            if (step - side.last < 3 || side.terminated[0] || side.truncated[0]) continue;
            side.last = step;
            const uint8_t which[kCopies] = {1, 0};
            std::vector<float> row(kCopies * obs_size, kUntouched);
            if (!side.batch->RestartCopies(which, row.data(), error)) return fail(at + ": " + error);
            for (size_t k = 0; k < obs_size; ++k) {
                if (!std::isfinite(row[k]) || row[k] == kUntouched)
                    return fail(at + ": the restarted copy's first observation is not a number, or was not written");
                if (row[obs_size + k] != kUntouched) return fail(at + ": the row of a copy that goes on was written");
            }
            std::copy_n(row.begin(), obs_size, side.obs.begin());
            restarts += &side == &sides[0] ? 1 : 0;
        }
        if (sides[0].obs != sides[1].obs || sides[0].rewards != sides[1].rewards || sides[0].terminated != sides[1].terminated)
            return fail(at + ": two batches of the same seed gave different steps");
    }
    if (restarts == 0) {
        std::cout << "  note environment " << info.id << " restarts: not checked, its episodes end in every step\n";
        return true;
    }
    std::cout << "  ok   environment " << info.id << " restarts (one copy started again " << restarts
              << (restarts == 1 ? " time" : " times") << ", 2 batches x 20 steps agree)\n";
    return true;
}

// Two copies of the environment, reset and stepped 20 times with the middle
// of each action's range (the first choice when discrete).
bool CheckEnvironment(const cyxwiz::plugin::PluginEnvironmentRegistry::Environment& environment) {
    const auto& info = environment.info;
    if (!info.task_setting.empty()) return CheckTaskEnvironment(environment);
    const auto fail = [&](const std::string& why) {
        std::cout << "  FAIL environment " << info.id << ": " << why << "\n";
        return false;
    };
    constexpr int kCopies = 2;
    std::string error;
    auto batch = cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Create(environment.key, {}, kCopies, error);
    if (!batch) return fail(error);
    const size_t obs_size = static_cast<size_t>(info.observation_size);
    const size_t act_size = static_cast<size_t>(info.action_size);
    std::vector<float> obs(kCopies * obs_size), final_obs(kCopies * obs_size), rewards(kCopies);
    std::vector<uint8_t> terminated(kCopies), truncated(kCopies);
    std::vector<float> actions(kCopies * act_size, 0.0f);
    if (!info.discrete_actions) {
        for (size_t i = 0; i < actions.size(); ++i)
            actions[i] = 0.5f * (info.action_low[i % act_size] + info.action_high[i % act_size]);
    }
    const auto finite = [](const std::vector<float>& values) {
        return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
    };
    if (!batch->Reset(7, obs.data(), error)) return fail("reset: " + error);
    if (!finite(obs)) return fail("reset gave an observation that is not a number");
    // An environment that names its reward terms and endings writes them each step (plugin API 1.7)
    const size_t term_count = batch->Info().reward_terms.size();
    const int ending_count = static_cast<int>(batch->Info().endings.size());
    std::vector<float> terms(kCopies * term_count);
    std::vector<int32_t> ended_by(ending_count > 0 ? kCopies : 0, -1);
    const cyxwiz::plugin::PluginEnvironmentStepBuffers out{obs.data(),
                                                           rewards.data(),
                                                           terminated.data(),
                                                           truncated.data(),
                                                           final_obs.data(),
                                                           terms.empty() ? nullptr : terms.data(),
                                                           ended_by.empty() ? nullptr : ended_by.data()};
    int episodes = 0;
    for (int step = 0; step < 20; ++step) {
        const std::string at = "step " + std::to_string(step);
        if (!batch->Step(actions.data(), out, error)) return fail(at + ": " + error);
        if (!finite(obs) || !finite(rewards) || !finite(terms)) return fail(at + " gave a value that is not a number");
        for (int i = 0; i < kCopies; ++i) episodes += (terminated[i] || truncated[i]) ? 1 : 0;
        const std::string problem = cyxwiz::plugin::EnvironmentStepProblem(
            kCopies, static_cast<int>(term_count), ending_count, rewards.data(), terminated.data(),
            terms.empty() ? nullptr : terms.data(), ended_by.empty() ? nullptr : ended_by.data());
        if (!problem.empty()) return fail(at + ": " + problem);
    }
    const auto count = [](int n, const char* one, const char* many) {
        return std::to_string(n) + " " + (n == 1 ? one : many);
    };
    std::cout << "  ok   environment " << info.id << " (observes " << info.observation_size << ", "
              << (info.discrete_actions ? count(info.action_count, "choice", "choices")
                                        : count(info.action_size, "action", "actions"))
              << ", 2 copies x 20 steps, " << count(episodes, "episode", "episodes") << " ended";
    if (term_count > 0 || ending_count > 0)
        std::cout << ", " << count(static_cast<int>(term_count), "reward term", "reward terms") << " and "
                  << count(ending_count, "ending", "endings") << " by name";
    std::cout << ")\n";
    auto described = environment;  // the listing has no quantities; the batch's description does
    described.info = batch->Info();
    const bool measured = described.info.quantities.empty() || CheckEnvironmentQuantities(described);
    return (!described.info.restarts_copies || CheckEnvironmentRestarts(described)) && measured;
}

bool CheckFolder(const fs::path& folder, const std::vector<fs::path>& files) {
    std::cout << folder.string() << "\n";
    cyxwiz::plugin::PluginManifest manifest;
    std::string error;
    if (!cyxwiz::plugin::PluginLoader::ParseManifest(folder, manifest, error)) {
        std::cout << "  FAIL plugin.json: " << error << "\n";
        return false;
    }
    std::cout << "  plugin " << manifest.id << " " << manifest.version.ToString() << " (API "
              << manifest.api_version.ToString() << ")\n";

    auto& manager = cyxwiz::plugin::PluginManager::Instance();
    std::string load_error;
    if (!manager.LoadPlugin(folder, &load_error)) {
        std::cout << "  FAIL the plugin did not load: " << load_error << "\n";
        return false;
    }
    // The Engine asks the user before a plugin with a dangerous permission
    // starts; a command line cannot, so the check grants what plugin.json
    // declares for this run only (the store is never loaded or saved here).
    auto& permissions = cyxwiz::plugin::security::PermissionStore::Instance();
    const std::string version = manifest.version.ToString();
    for (const auto permission : permissions.GetUndecidedDangerous(manifest.id, version, manifest.permissions)) {
        permissions.SetDecision(manifest.id, version, permission,
                                cyxwiz::plugin::security::PermissionDecision::Allowed);
        for (const auto& name : cyxwiz::plugin::PermissionsToStrings(static_cast<uint32_t>(permission)))
            std::cout << "  permission " << name << ": granted for this check only (the Engine asks the user)\n";
    }
    if (!manager.InitializePlugin(manifest.id)) {
        const auto* loaded = manager.GetLoadedPlugin(manifest.id);
        std::cout << "  FAIL the plugin did not initialise"
                  << (loaded && !loaded->error_message.empty() ? ": " + loaded->error_message : std::string())
                  << "\n";
        manager.UnloadPlugin(manifest.id);
        return false;
    }

    auto& registry = cyxwiz::ExtensionNodeRegistry::Instance();
    bool ok = true;
    size_t nodes = 0;
    for (const auto& node : registry.All()) {
        if (node.provider_id != manifest.id) continue;
        ++nodes;
        const auto factory = registry.TensorFactory(node.type_id);
        if (!factory) {
            std::cout << "  node " << node.type_id << ": not trainable, nothing to check\n";
            continue;
        }
        std::map<std::string, std::string> settings;
        for (const auto& parameter : node.metadata.parameters) settings[parameter.name] = parameter.default_value;

        // The gradient check's batches (GradientCheckOptions::input_shapes);
        // a node that refuses one of their sample shapes is checked with the
        // others, and says which it refused and why.
        cyxwiz::GradientCheckOptions options;
        std::vector<std::vector<size_t>> accepted;
        for (const auto& batch : options.input_shapes) {
            const std::vector<size_t> sample(batch.begin() + 1, batch.end());
            const auto shape = factory->InferOutputShape(sample, settings);
            if (shape.ok) {
                accepted.push_back(batch);
            } else {
                std::cout << "  node " << node.type_id << ": refuses a " << ShapeText(sample)
                          << " input with its default settings: " << shape.error << "\n";
            }
        }
        if (accepted.empty()) {
            std::cout << "  FAIL node " << node.type_id << ": refuses every input shape the check uses\n";
            ok = false;
            continue;
        }
        options.input_shapes = accepted;
        const auto result = cyxwiz::CheckModuleGradients(
            [&](const std::vector<size_t>& input_shape) {
                std::string create_error;
                const std::vector<size_t> sample(input_shape.begin() + 1, input_shape.end());
                auto module = factory->CreateModule(sample, settings, create_error);
                if (!module && !create_error.empty()) std::cout << "  CreateModule: " << create_error << "\n";
                return module;
            },
            options);
        std::cout << (result.passed ? "  ok   node " : "  FAIL node ") << node.type_id << ": "
                  << cyxwiz::DescribeGradientCheck(result) << "\n";
        ok = ok && result.passed;
    }
    size_t formats = 0;
    for (const auto& loader : cyxwiz::plugin::PluginDataLoaderRegistry::Instance().Loaders()) {
        if (loader.plugin_id != manifest.id) continue;
        ++formats;
        std::string extensions;
        for (const auto& extension : loader.info.extensions) extensions += (extensions.empty() ? "." : ", .") + extension;
        std::cout << "  ok   dataset format " << loader.info.format_name << " (" << extensions << ")\n";
    }
    size_t analytics = 0;
    for (const auto& analytic : cyxwiz::plugin::PluginAnalyticsRegistry::Instance().Analytics()) {
        if (analytic.plugin_id != manifest.id) continue;
        ++analytics;
        std::cout << "  ok   analytic " << analytic.info.name
                  << (analytic.info.category.empty() ? std::string() : " (" + analytic.info.category + ")") << "\n";
    }
    size_t environments = 0;
    for (const auto& environment : cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Environments()) {
        if (environment.plugin_id != manifest.id) continue;
        ++environments;
        ok = CheckEnvironment(environment) && ok;
    }
    // A plugin that offers task terms needs an environment that runs the task the graph puts together
    if (cyxwiz::plugin::PluginTaskDescription described;
        cyxwiz::plugin::PluginTaskRegistry::Instance().Find(manifest.id, described)) {
        const auto& listed = cyxwiz::plugin::PluginEnvironmentRegistry::Instance().Environments();
        const bool takes_a_task = std::any_of(listed.begin(), listed.end(), [&](const auto& environment) {
            return environment.plugin_id == manifest.id && !environment.info.task_setting.empty();
        });
        if (!takes_a_task) {
            std::cout << "  FAIL the plugin offers task terms (ITaskProvider), but none of its environments takes a task "
                         "(PluginEnvironmentInfo::task_setting)\n";
            ok = false;
        }
    }
    if (const auto* loaded = manager.GetLoadedPlugin(manifest.id)) {
        for (const auto& reason : loaded->skipped_nodes) {
            std::cout << "  FAIL not added: " << reason << "\n";
            ok = false;
        }
    }
    // Panels (SDK-10): listed, not drawn. The check has no window and no
    // Engine widgets (PluginContext::GetUi() is null here).
    const size_t panels = cyxwiz::plugin::PluginPanelRegistry::Instance().CountForPlugin(manifest.id);
    if (panels > 0) {
        if (const auto* loaded = manager.GetLoadedPlugin(manifest.id); loaded && loaded->instance) {
            if (auto* provider =
                    static_cast<cyxwiz::plugin::IPanelProvider*>(loaded->instance->QueryInterface("IPanelProvider"))) {
                for (const auto& panel : provider->GetPanels())
                    std::cout << "  ok   panel " << panel.panel_id << " (" << panel.title << "), not drawn here\n";
            }
        }
    }
    // Programs it brings: listed, not started.
    size_t programs = 0;
    if (const auto* loaded = manager.GetLoadedPlugin(manifest.id)) {
        programs = loaded->programs.size();
        if (programs > 0 && !cyxwiz::plugin::HasPermission(manifest.permissions,
                                                           cyxwiz::plugin::PluginPermission::SystemCommands) &&
            std::all_of(loaded->programs.begin(), loaded->programs.end(),
                        [](const auto& program) { return program.used_by.empty(); })) {
            std::cout << "  FAIL it brings programs that nothing can start: plugin.json does not declare the "
                         "SystemCommands permission, and no program names a plugin in \"used_by\"\n";
            ok = false;
        }
        for (const auto& program : loaded->programs) {
            if (program.entry.empty()) {
                std::cout << "  note program " << program.id << " (" << program.name << ") is not for this system\n";
                continue;
            }
            std::error_code ec;
            const std::u8string entry(program.entry.begin(), program.entry.end());
            const bool there = fs::is_regular_file(folder / fs::path(entry), ec);
            std::cout << (there ? "  ok   program " : "  FAIL program ") << program.id << " (" << program.name << "), "
                      << (there ? "not started here" : "its file " + program.entry + " is missing") << "\n";
            ok = ok && there;
        }
    }
    if (nodes + formats + analytics + environments + panels + programs == 0) {
        std::cout << "  FAIL the plugin registered no nodes, dataset formats, analytics, environments or panels, and "
                     "brings no programs\n";
        ok = false;
    }
    for (const auto& file : files) ok = OpenThrough(manifest.id, file) && ok;
    manager.UnloadPlugin(manifest.id);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<fs::path> folders;
    std::vector<fs::path> files;
    bool scratch = false;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--open" && i + 1 < argc) {
            files.push_back(fs::absolute(argv[++i]));
        } else if (argument == "--scratch") {
            scratch = true;
        } else if (argument.rfind("--", 0) == 0) {
            folders.clear();
            break;
        } else {
            folders.push_back(fs::absolute(argument));
        }
    }
    if (folders.empty()) {
        std::cout << "usage: cyxwiz-plugin-check [--scratch] [--open <file>]... <plugin folder> [<plugin folder> ...]\n"
                     "  --open <file>  read the file through the plugin's dataset format and run its analytics\n"
                     "  --scratch      use a user profile of its own for this run (removed at the end), so the\n"
                     "                 user's plugin cache, settings and permissions are not touched\n";
        return 2;
    }
    // Loading a plugin copies its library into the user's plugin cache and
    // reads and writes plugin settings. A scripted check (the SDK check, CI)
    // must leave the user's folders as they were.
    std::optional<cyxwiz::ScopedUserFoldersOverrideForTesting> scratch_profile;
    fs::path scratch_root;
    if (scratch) {
        std::error_code ec;
        const fs::path temp = fs::temp_directory_path(ec);
        if (ec || temp.empty()) {
            std::cout << "FAIL --scratch: no temporary folder (" << ec.message() << ")\n";
            return EXIT_FAILURE;
        }
        // Profiles an earlier run could not remove (a library still mapped
        // when it ended) go once they are a day old.
        const auto day_ago = fs::file_time_type::clock::now() - std::chrono::hours(24);
        for (const auto& entry : fs::directory_iterator(temp, ec)) {
            std::error_code item_ec;
            if (entry.path().filename().string().rfind("cyxwiz-plugin-check-", 0) == 0 &&
                entry.is_directory(item_ec) && entry.last_write_time(item_ec) < day_ago && !item_ec) {
                fs::remove_all(entry.path(), item_ec);
            }
        }
        scratch_root = temp / ("cyxwiz-plugin-check-" + std::to_string(CurrentProcessId()));
        fs::create_directories(scratch_root, ec);
        scratch_profile.emplace(scratch_root);
        std::cout << "user profile for this run: " << scratch_root.string() << "\n";
    }
    bool ok = true;
    for (const auto& folder : folders) ok = CheckFolder(folder, files) && ok;
    std::cout << (ok ? "cyxwiz-plugin-check: all plugins pass\n" : "cyxwiz-plugin-check: FAILED\n");
    if (scratch) {
        scratch_profile.reset();
        std::error_code ec;
        fs::remove_all(scratch_root, ec);  // what cannot go now goes with a later run's day-old cleanup
    }
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
