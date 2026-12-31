// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// Environments of a C++ plugin (plugin API 1.9). Derive from
// IEnvironmentProvider (and, optional, IEnvironmentRulesProvider,
// IEnvironmentEvaluationProvider, ITaskProvider): this file makes of it the
// functions the Engine calls (plugin/environment_api.h). A batch that also
// derives from IEnvironmentBatchState offers its copies' state
// (plugin/environment_state_api.h).

// A plugin that is only environments:
//
//     class Ovens final : public cyxwiz::plugin::IEnvironmentProvider { ... };
//     CYXWIZ_ENVIRONMENT_PLUGIN(Ovens)
//
// The class may take an EnvironmentHost to know its folder and to write in the
// Engine's log. Such a plugin needs no rebuild for a later Engine of
// plugin API 1, and any compiler of the Engine's system may build it.
//
// A plugin that also has panels or nodes (an IPlugin):
//
//     PluginEnvironments environments_{*this};
//     void* QueryInterface(const char* name) override {
//         if (void* it = environments_.QueryInterface(name)) return it;
//         ...
//
// This file, and the classes and structs it takes, are the plugin's side
// only: nothing of them crosses to the Engine, and later SDKs may change
// them. An exception one of your functions throws becomes the reason the
// Engine shows. (Changing one of them: give it an inline namespace of its own.
// Where a system joins functions of one name, those of a plugin built with the
// old layout must not meet the Engine's.)

#include "environment_api.h"
#include "environment_state_api.h"
#include "environment_world_api.h"
#include "interfaces/i_environment_batch_world.h"
#include "environment_text.h"
#include "interfaces/i_environment_batch_state.h"
#include "interfaces/i_environment_evaluation_provider.h"
#include "interfaces/i_environment_provider.h"
#include "interfaces/i_environment_rules_provider.h"
#include "interfaces/i_task_provider.h"

#include <concepts>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace cyxwiz::plugin {
namespace CYXWIZ_OWN_COPY door {

inline void Say(const CyxwizText* words, std::string_view line) {
    if (words && words->write && !line.empty()) words->write(words->to, line.data(), line.size());
}
inline int32_t Refuse(const CyxwizText* words, std::string_view why) {
    Say(words, why);
    return CYXWIZ_REFUSED;
}
template <class T> int32_t Answer(const CyxwizText* words, const T& answer) {
    Say(words, text::Writer::Text(answer));
    return CYXWIZ_DONE;
}

// Runs one of the Engine's calls; an exception is the reason it is refused
template <class Call> int32_t Run(const CyxwizText* words, Call&& call) noexcept {
    try {
        return call();
    } catch (const std::exception& thrown) {
        return Refuse(words, thrown.what());
    } catch (...) {
        return Refuse(words, "it threw something that is not a std::exception");
    }
}

template <class Question, class Call> int32_t Read(const char* with, const CyxwizText* words, Call&& call) {
    Question question;
    std::string why;
    if (!text::Reader::Read(with ? with : "{}", question, why)) return Refuse(words, "the Engine's question: " + why);
    return call(question);
}

// The functions of one batch
class Batch {
public:
    static int32_t Make(IEnvironmentBatch* batch, const CyxwizEnvironmentBatch** out) {
        const auto release = [](IEnvironmentBatch* b) { b->Release(); };
        std::unique_ptr<IEnvironmentBatch, decltype(release)> held(batch, release);
        auto made = std::make_unique<Batch>(batch);
        *out = &made.release()->table_;
        static_cast<void>(held.release());
        return CYXWIZ_DONE;
    }

    explicit Batch(IEnvironmentBatch* batch) : batch_(batch), state_(StateOf(batch)) {
#ifdef __cpp_rtti
        if (auto* source = dynamic_cast<IEnvironmentBatchWorld*>(batch)) {
            const auto text = source->TrainingWorld();
            if (!text.empty() && text.size() <= CYXWIZ_ENVIRONMENT_WORLD_LIMIT)
                world_ = {sizeof(CyxwizEnvironmentWorld), text.data(), text.size()};
        }
#endif
        table_ = {sizeof(CyxwizEnvironmentBatch), this, batch->Count(), batch->ObservationSize(), batch->ActionSize(),
                  batch->RewardTermCount(), batch->EndingCount(), 0, &Reset, &Step, &Restart, &ReadQuantities, &Ask,
                  &Extension, &Release};
    }

private:
    static Batch& Of(void* self) { return *static_cast<Batch*>(self); }

    static int32_t Reset(void* self, uint64_t seed, float* observations, const CyxwizText* words) {
        return Run(words, [&] {
            auto& batch = *Of(self).batch_;
            return batch.Reset(seed, observations) ? CYXWIZ_DONE : Refuse(words, batch.LastError());
        });
    }
    static int32_t Step(void* self, const CyxwizEnvironmentStep* step, const CyxwizText* words) {
        return Run(words, [&] {
            PluginEnvironmentStepBuffers out;
            out.observations = step->observations;
            out.rewards = step->rewards;
            out.terminated = step->terminated;
            out.truncated = step->truncated;
            out.final_observations = step->final_observations;
            out.reward_terms = step->reward_terms;
            out.ended_by = step->ended_by;
            auto& batch = *Of(self).batch_;
            return batch.Step(step->actions, out) ? CYXWIZ_DONE : Refuse(words, batch.LastError());
        });
    }
    static int32_t Restart(void* self, const uint8_t* which, float* observations, const CyxwizText* words) {
        return Run(words, [&] {
            auto& batch = *Of(self).batch_;
            return batch.RestartCopies(which, observations) ? CYXWIZ_DONE : Refuse(words, batch.LastError());
        });
    }
    static int32_t ReadQuantities(void* self, float* values, float* final_values, const CyxwizText* words) {
        return Run(words, [&] {
            auto& batch = *Of(self).batch_;
            return batch.ReadQuantities(values, final_values) ? CYXWIZ_DONE : Refuse(words, batch.LastError());
        });
    }
    static int32_t Ask(void* self, const char* question, const char* with, const CyxwizText* words) {
        return Run(words, [&]() -> int32_t {
            auto& batch = *Of(self).batch_;
            const std::string_view what = question;
            if (what == "stats") return Answer(words, text::Stats{batch.Stats()});
            if (what == "select_quantities")
                return Read<text::BatchQuestion>(with, words, [&](const text::BatchQuestion& q) {
                    if (!batch.SelectQuantities(q.names)) return Refuse(words, batch.LastError());
                    return Answer(words, text::Selected{batch.QuantityWidth()});
                });
            if (what == "show" || what == "show_ghost")  // false: there is no picture
                return Read<text::BatchQuestion>(with, words, [&](const text::BatchQuestion& q) {
                    const bool shown = what == "show" ? batch.ShowCopy(q.copy) : batch.ShowCopyAsGhost(q.copy, q.name);
                    return shown ? CYXWIZ_DONE : CYXWIZ_UNKNOWN;
                });
            if (what == "label")
                return Read<PluginShownCopyLabel>(with, words, [&](const PluginShownCopyLabel& label) {
                    batch.LabelShownCopy(label);
                    return CYXWIZ_DONE;
                });
            return CYXWIZ_UNKNOWN;
        });
    }
    // The copies' state: of a batch that is an IEnvironmentBatchState and says it can
    static IEnvironmentBatchState* StateOf(IEnvironmentBatch* batch) {
#ifdef __cpp_rtti
        auto* state = dynamic_cast<IEnvironmentBatchState*>(batch);
        return state && state->CanSaveState() ? state : nullptr;
#else
        static_cast<void>(batch);
        return nullptr;  // built without run-time type information: no state is offered
#endif
    }
    static int32_t SaveState(void* self, const CyxwizBytes* bytes, const CyxwizText* words) {
        return Run(words, [&] {
            Batch& it = Of(self);
            std::vector<uint8_t> state;
            if (!it.state_->SaveState(state)) return Refuse(words, it.batch_->LastError());
            if (bytes && bytes->write && !state.empty()) bytes->write(bytes->to, state.data(), state.size());
            return CYXWIZ_DONE;
        });
    }
    static int32_t RestoreState(void* self, const uint8_t* bytes, uint64_t size, const CyxwizText* words) {
        return Run(words, [&] {
            Batch& it = Of(self);
            return it.state_->RestoreState(bytes, static_cast<size_t>(size)) ? CYXWIZ_DONE
                                                                             : Refuse(words, it.batch_->LastError());
        });
    }
    static const void* Extension(void* self, const char* name) {
        if (name && std::string_view(name) == CYXWIZ_ENVIRONMENT_WORLD_NAME)
            return Of(self).world_.data ? &Of(self).world_ : nullptr;
        static const CyxwizEnvironmentState state{sizeof(CyxwizEnvironmentState), &SaveState, &RestoreState};
        return Of(self).state_ && name && std::string_view(name) == CYXWIZ_ENVIRONMENT_STATE_NAME ? &state : nullptr;
    }
    static void Release(void* self) {
        const std::unique_ptr<Batch> batch(&Of(self));
        Run(nullptr, [&] {
            batch->batch_->Release();
            return CYXWIZ_DONE;
        });
    }

    IEnvironmentBatch* batch_;
    IEnvironmentBatchState* state_;  // null: it does not save its copies
    CyxwizEnvironmentWorld world_{};
    CyxwizEnvironmentBatch table_{};
};

}  // namespace door

// What the Engine gives a plugin that is only environments. Keep a copy in
// your object: it works for as long as that object lives.
class CYXWIZ_OWN_COPY EnvironmentHost {
public:
    explicit EnvironmentHost(const CyxwizEnvironmentHost* host) : host_(host) {}

    // The plugin's own folder (plugin.json's). Read your files from here, not
    // from beside the running library: that one is a copy.
    std::filesystem::path Folder() const {
        const std::string_view utf8 = host_->folder;
        return std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
    }

    // A line in the Engine's log, from any thread
    void LogDebug(const std::string& line) const { host_->log(host_->self, 0, line.c_str()); }
    void LogInfo(const std::string& line) const { host_->log(host_->self, 1, line.c_str()); }
    void LogWarn(const std::string& line) const { host_->log(host_->self, 2, line.c_str()); }
    void LogError(const std::string& line) const { host_->log(host_->self, 3, line.c_str()); }

private:
    const CyxwizEnvironmentHost* host_;
};

// The functions the Engine calls, over your classes. They must live as long
// as this object.
class CYXWIZ_OWN_COPY PluginEnvironments {
public:
    // Null: not offered
    explicit PluginEnvironments(IEnvironmentProvider* environments, IEnvironmentRulesProvider* rules = nullptr,
                                IEnvironmentEvaluationProvider* evaluation = nullptr, ITaskProvider* tasks = nullptr)
        : environments_(environments), rules_(rules), evaluation_(evaluation), tasks_(tasks) {}
    // One object that is all of them it derives from
    template <std::derived_from<IEnvironmentProvider> Plugin>
    explicit PluginEnvironments(Plugin& plugin)
        : PluginEnvironments(&plugin, As<IEnvironmentRulesProvider>(plugin), As<IEnvironmentEvaluationProvider>(plugin),
                             As<ITaskProvider>(plugin)) {}
    PluginEnvironments(const PluginEnvironments&) = delete;
    PluginEnvironments& operator=(const PluginEnvironments&) = delete;
    virtual ~PluginEnvironments() = default;

    const CyxwizEnvironmentApi* Api() const { return &table_; }

    // The answer of IPlugin::QueryInterface to the environments' name; null for another
    void* QueryInterface(const char* name) {
        return name && std::string_view(name) == CYXWIZ_ENVIRONMENT_API_NAME ? &table_ : nullptr;
    }

protected:
    // The Engine is done with it: no batch and no call is left
    virtual void Closed() {}

private:
    template <class Interface, class Plugin> static Interface* As(Plugin& plugin) {
        if constexpr (std::derived_from<Plugin, Interface>) return &plugin;
        else return nullptr;
    }

    static int32_t Ask(void* self, const char* question, const char* with, const CyxwizText* words) {
        return door::Run(words, [&] { return static_cast<PluginEnvironments*>(self)->Reply(question, with, words); });
    }
    static int32_t Create(void* self, const char* with, const CyxwizEnvironmentBatch** batch, const CyxwizText* words) {
        return door::Run(words, [&] {
            return door::Read<text::Question>(with, words, [&](const text::Question& q) {
                IEnvironmentProvider* environments = static_cast<PluginEnvironments*>(self)->environments_;
                if (!environments) return door::Refuse(words, "This plugin has no environments.");
                const auto made = environments->CreateEnvironments(q.environment, q.settings, q.count);
                return made.batch ? door::Batch::Make(made.batch, batch) : door::Refuse(words, made.error);
            });
        });
    }
    static const void* Extension(void*, const char*) { return nullptr; }
    static void Close(void* self) {
        door::Run(nullptr, [&] {
            static_cast<PluginEnvironments*>(self)->Closed();
            return CYXWIZ_DONE;
        });
    }

    int32_t Reply(std::string_view question, const char* with, const CyxwizText* words) {
        if (question == "environments")
            return environments_ ? door::Answer(words, text::EnvironmentList{environments_->GetEnvironments()})
                                 : CYXWIZ_UNKNOWN;
        if (question == "tasks") return tasks_ ? door::Answer(words, tasks_->DescribeTasks()) : CYXWIZ_UNKNOWN;
        if (question == "task_models")
            return tasks_ ? door::Answer(words, text::TaskModels{tasks_->GetTaskModels()}) : CYXWIZ_UNKNOWN;
        return door::Read<text::Question>(with, words, [&](const text::Question& q) -> int32_t {
            // Fills an answer, or says why not
            const auto fill = [&]<class T>(T answer, auto&& call) {
                std::string why;
                return call(answer, why) ? door::Answer(words, answer) : door::Refuse(words, why);
            };
            if (question == "describe" && environments_)
                return fill(PluginEnvironmentInfo{}, [&](auto& info, auto& why) {
                    if (!environments_->DescribeEnvironment(q.environment, q.settings, info, why)) return false;
                    why = text::UnwritableLimits(info);
                    return why.empty();
                });
            if (question == "rules" && rules_)
                return fill(PluginEnvironmentRules{}, [&](auto& rules, auto& why) {
                    return rules_->DescribeRules(q.environment, q.settings, rules, why);
                });
            if (question == "evaluation" && evaluation_)
                return fill(PluginEnvironmentEvaluation{}, [&](auto& evaluation, auto& why) {
                    return evaluation_->DescribeEvaluation(q.environment, q.settings, evaluation, why);
                });
            if (question == "coverage" && evaluation_)
                return fill(PluginTrainingCoverage{}, [&](auto& coverage, auto& why) {
                    return evaluation_->CompareWithTraining(q.environment, q.trained, q.played, coverage, why);
                });
            if (question == "check_task" && tasks_) return door::Answer(words, tasks_->CheckTask(q.task));
            if (question == "write_task_file" && tasks_) {
                std::string why;
                return tasks_->WriteTaskFile(q.task, q.path, why) ? CYXWIZ_DONE : door::Refuse(words, why);
            }
            if (question == "read_task_file" && tasks_)
                return fill(text::Question{}, [&](auto& read, auto& why) { return tasks_->ReadTaskFile(q.path, read.task, why); });
            return CYXWIZ_UNKNOWN;
        });
    }

    IEnvironmentProvider* environments_;
    IEnvironmentRulesProvider* rules_;
    IEnvironmentEvaluationProvider* evaluation_;
    ITaskProvider* tasks_;
    CyxwizEnvironmentApi table_{CYXWIZ_ENVIRONMENT_API_VERSION, sizeof(CyxwizEnvironmentApi), this, &Ask, &Create,
                                &Extension, &Close};
};

namespace CYXWIZ_OWN_COPY door {

// A plugin that is only environments: the object and its functions, from the
// Engine's start of it to its close
template <class Plugin> class EnvironmentPlugin final : public PluginEnvironments {
public:
    static const CyxwizEnvironmentApi* Start(const CyxwizEnvironmentHost* host) noexcept {
        const EnvironmentHost engine(host);
        try {
            auto plugin = Construct(engine);
            return (new EnvironmentPlugin(std::move(plugin)))->Api();
        } catch (const std::exception& thrown) {
            host->log(host->self, 3, thrown.what());
        } catch (...) {
            host->log(host->self, 3, "its class threw something that is not a std::exception");
        }
        return nullptr;
    }

private:
    explicit EnvironmentPlugin(std::unique_ptr<Plugin> plugin) : PluginEnvironments(*plugin), plugin_(std::move(plugin)) {}
    static std::unique_ptr<Plugin> Construct(const EnvironmentHost& engine) {
        if constexpr (std::is_constructible_v<Plugin, EnvironmentHost>) return std::make_unique<Plugin>(engine);
        else return std::make_unique<Plugin>();
    }
    void Closed() override { delete this; }

    std::unique_ptr<Plugin> plugin_;
};

}  // namespace door
}  // namespace cyxwiz::plugin

#if defined(_WIN32)
#define CYXWIZ_ENVIRONMENT_PLUGIN_EXPORT extern "C" __declspec(dllexport)
#else
#define CYXWIZ_ENVIRONMENT_PLUGIN_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// In one source file of a plugin that is only environments. Class derives from
// IEnvironmentProvider, and from the optional ones it offers.
#define CYXWIZ_ENVIRONMENT_PLUGIN(Class)                                                                       \
    CYXWIZ_ENVIRONMENT_PLUGIN_EXPORT const CyxwizEnvironmentApi* CyxwizEnvironmentPlugin1(                     \
        const CyxwizEnvironmentHost* host) {                                                                   \
        return ::cyxwiz::plugin::door::EnvironmentPlugin<Class>::Start(host);                                  \
    }
