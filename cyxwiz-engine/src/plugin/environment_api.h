/* SPDX-License-Identifier: Apache-2.0
 * Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE). */
/* How the Engine and a plugin's environments talk to each other. FROZEN: this
 * is version 1, and nothing in it changes. A plugin built with it keeps
 * loading in every later Engine of plugin API 1, whatever compiler or C++
 * library either was built with. */

/* In C++, do not write against this file: derive from IEnvironmentProvider
 * and include plugin/environment_plugin.h, which does all of it. This file is
 * for that header, for the Engine, and for other languages.
 *
 * Two kinds of thing cross:
 *
 *   Descriptions are text: UTF-8 JSON, with the keys plugin/environment_text.h
 *   lists. A key is only ever added and never changes its meaning. A reader
 *   ignores the keys it does not know, and a missing key (or null) has the
 *   default that file gives.
 *
 *   Steps are plain numbers in the caller's memory (CyxwizEnvironmentStep).
 *
 * All text is UTF-8, both ways: also a reason, a line for the log, a path. An
 * answer that is not is refused.
 *
 * How it grows without changing:
 *   - a new question to `ask`; who does not know it returns CYXWIZ_UNKNOWN;
 *   - a new key in a description, or beside the keys named with a question;
 *   - a new field at the end of CyxwizEnvironmentStep, whose `size` says how
 *     much of it the caller has;
 *   - a new set of functions, by name, from `extension`.
 * A version 2, if it is ever needed, is a new file with new names beside this
 * one, and version 1 keeps working.
 *
 * Every function is called with a `self` of the same struct, returns one of the
 * CYXWIZ_* results where it returns an int32_t, and lets no C++ exception out.
 */
#ifndef CYXWIZ_ENVIRONMENT_API_H
#define CYXWIZ_ENVIRONMENT_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CYXWIZ_ENVIRONMENT_API_VERSION 1

/** What a call came to: done. The text, if any, is the answer. */
#define CYXWIZ_DONE 1
/** What a call came to: not done. The text says why, for people. Any value that is none of these three is read as
 * this one. */
#define CYXWIZ_REFUSED 0
/** What a call came to: not a question this side knows, or an optional part it does not offer. No text. */
#define CYXWIZ_UNKNOWN (-1)

/** Where a function puts its text. It calls write(to, text, size) once or
 * several times and the pieces are joined; `size` is in bytes, and no
 * terminating zero is needed. The receiver copies during the call, so no
 * memory ever has to be freed by the other side. */
typedef struct CyxwizText {
    void* to;
    void (*write)(void* to, const char* text, uint64_t size);
} CyxwizText;

/** One step of every copy. Buffers are the caller's, flat and row-major, one
 * row for each copy. */
typedef struct CyxwizEnvironmentStep {
    uint64_t size;             /**< bytes of this struct the caller has: all of these, or more in a later Engine */
    const float* actions;      /**< [count x action_size]; a choice is its index */
    float* observations;       /**< [count x observation_size]; of an ended copy: its next episode's first */
    float* rewards;            /**< [count] */
    uint8_t* terminated;       /**< [count] 1: the episode reached a terminal state */
    uint8_t* truncated;        /**< [count] 1: it was cut (step limit), and was not terminated */
    float* final_observations; /**< [count x observation_size]; ended copies only: what they ended on */
    float* reward_terms;       /**< [count x reward_terms]; null: not wanted, or the environment names none */
    int32_t* ended_by;         /**< [count] of a terminated copy its ending's index, else -1; null: as above */
} CyxwizEnvironmentStep;

/** Copies of one environment, from `create` to `release`. One thread at a time
 * calls it. No function is null: what it does not do returns CYXWIZ_UNKNOWN
 * (`extension`: null). */
typedef struct CyxwizEnvironmentBatch {
    uint64_t size; /**< bytes of this struct the plugin has */
    void* self;
    int32_t count;
    int32_t observation_size;
    int32_t action_size;
    int32_t reward_terms; /**< how many a step writes for each copy; 0: none are named */
    int32_t endings;      /**< the largest index `ended_by` can have, plus one; 0: none are named */
    int32_t reserved;     /**< 0; copies with another value are refused */

    /** Starts every copy. Copy i's randomness comes from (seed, i) alone.
     * `observations` is [count x observation_size]. */
    int32_t (*reset)(void* self, uint64_t seed, float* observations, const CyxwizText* text);

    /** One action for each copy, one step of each copy. A copy whose episode
     * ends starts its next one in the same call. */
    int32_t (*step)(void* self, const CyxwizEnvironmentStep* step, const CyxwizText* text);

    /** After a step, at most once: ends the episode of each copy with
     * which[i] != 0 that went on in it, and writes the first observation of its
     * next one; the other rows are left. CYXWIZ_UNKNOWN: it cannot
     * ("restarts_copies" is false). */
    int32_t (*restart)(void* self, const uint8_t* which, float* observations, const CyxwizText* text);

    /** After a reset or a step: the quantities the question "select_quantities"
     * chose. `values` is [count x width] now; `final_values` (or null) is what
     * the copies that ended in the last step ended on, other rows left. */
    int32_t (*read_quantities)(void* self, float* values, float* final_values, const CyxwizText* text);

    /** Between steps. `with` is a JSON object. Every question is optional.
     *
     * - "select_quantities", with {"names": [...]}, once, before the first
     *   reset. Answer: {"width": numbers for each copy}.
     * - "stats", with {}. Answer: {"stats": [{"label", "value", "note"}]}.
     * - "show", with {"copy": i}: shows copy i in the plugin's view from now
     *   on; -1 stops.
     * - "show_ghost", with {"copy": i, "name": "..."}: shows it see-through
     *   beside the shown one; -1 stops.
     * - "label", with {"subtitle", "status", "rows": [["name", "value"]],
     *   "watch_only"}: how the view names the shown copy. */
    int32_t (*ask)(void* self, const char* question, const char* with, const CyxwizText* text);

    /** A set of functions added later, by name: a struct that starts with its
     * size as a uint64_t and lives as long as the batch. Null: not offered. */
    const void* (*extension)(void* self, const char* name);

    /** Ends it, once, on any thread; nothing of it is used after. */
    void (*release)(void* self);
} CyxwizEnvironmentBatch;

/** What a plugin offers. It lives, unchanged, until `close`. No function is null. */
typedef struct CyxwizEnvironmentApi {
    uint32_t version; /**< CYXWIZ_ENVIRONMENT_API_VERSION */
    uint32_t size;    /**< bytes of this struct the plugin has */
    void* self;

    /** `with` is a JSON object. "settings" below maps a setting's key to its
     * value as text; one that is missing is at its default.
     *
     * - "environments", with {}. Answer: {"environments": [an environment, ...]}.
     * - "describe", with {"environment": id, "settings": {}}. Answer: an
     *   environment, as these settings make it.
     *
     * These are optional:
     *
     * - "rules", with the same as "describe". Answer: its rules in words.
     * - "evaluation", with the same. Answer: how to test a policy.
     * - "coverage", with {"environment": id, "trained": {}, "played": {}}.
     *   Answer: {"covered": bool, "trained_on": "..."}.
     * - "tasks", with {}. Answer: what the plugin's tasks are made of.
     * - "task_models", with {}. Answer: {"models": [{"reference", "label"}]}.
     * - "check_task", with {"task": "..."}. Answer: the task checked against
     *   its model.
     * - "write_task_file", with {"task": "...", "path": "..."}.
     * - "read_task_file", with {"path": "..."}. Answer: {"task": "..."}.
     *
     * Threads: `ask`, `create` and `extension` are called from any thread,
     * several at once, and while batches step on others. Only the task
     * questions (the last five) come one at a time. */
    int32_t (*ask)(void* self, const char* question, const char* with, const CyxwizText* text);

    /** {"environment": id, "settings": {}, "count": copies}. Done: *batch is the
     * copies. A setting it cannot use is refused, not ignored. */
    int32_t (*create)(void* self, const char* with, const CyxwizEnvironmentBatch** batch, const CyxwizText* text);

    /** As a batch's, living until `close`. */
    const void* (*extension)(void* self, const char* name);

    /** Ends it, once, on any thread: every batch is released, and nothing calls
     * it any more.
     * Not called for a plugin that is an IPlugin, which the Engine destroys. */
    void (*close)(void* self);
} CyxwizEnvironmentApi;

/** What the Engine gives a plugin that is only environments. It and its text
 * live until `close` returns, or until the start below has returned null: what
 * the library still does after that, as it is unloaded, must not use them. */
typedef struct CyxwizEnvironmentHost {
    uint64_t size;          /**< bytes of this struct the Engine has */
    void* self;
    const char* plugin_api; /**< the plugin API it provides, "1.9.0" */
    const char* folder;     /**< the plugin's own folder, UTF-8: its models are there, not beside the running
                                 library, which is a copy */
    /** A line in the Engine's log: 0 debug, 1 information, 2 warning, 3 error. From any thread. */
    void (*log)(void* self, int32_t level, const char* text);
    const void* (*extension)(void* self, const char* name);
} CyxwizEnvironmentHost;

/** The name of the one function a plugin that is only environments exports, a
 * CyxwizEnvironmentPluginFunction. It exports nothing else, so this file is
 * all the Engine and the plugin have to agree on. */
#define CYXWIZ_ENVIRONMENT_PLUGIN_SYMBOL "CyxwizEnvironmentPlugin1"
/** Starts the plugin and gives what it offers. Null: it cannot start; it has
 * logged why. It may be called again in the same loaded library, also before
 * the `close` of an earlier start (whose last copies still run): what belongs
 * to a start is kept behind its `self`, not in a static variable. */
typedef const CyxwizEnvironmentApi* (*CyxwizEnvironmentPluginFunction)(const CyxwizEnvironmentHost* host);

/** A plugin that also has panels or nodes (an IPlugin) answers its
 * QueryInterface for this name with a const CyxwizEnvironmentApi*. */
#define CYXWIZ_ENVIRONMENT_API_NAME "cyxwiz.environment.1"

#ifdef __cplusplus
}
#endif

/* The freeze, held by the compiler on every system the Engine runs on. */
#if defined(__cplusplus)
#define CYXWIZ_FROZEN(what) static_assert(what, "plugin/environment_api.h is frozen: its layout must not change")
#else
#define CYXWIZ_FROZEN(what) _Static_assert(what, "plugin/environment_api.h is frozen: its layout must not change")
#endif
CYXWIZ_FROZEN(sizeof(void*) == 8);
CYXWIZ_FROZEN(sizeof(CyxwizText) == 16 && offsetof(CyxwizText, write) == 8);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentStep, actions) == 8 && offsetof(CyxwizEnvironmentStep, observations) == 16);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentStep, rewards) == 24 && offsetof(CyxwizEnvironmentStep, terminated) == 32);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentStep, truncated) == 40 &&
              offsetof(CyxwizEnvironmentStep, final_observations) == 48);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentStep, reward_terms) == 56 && offsetof(CyxwizEnvironmentStep, ended_by) == 64);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentBatch, self) == 8 && offsetof(CyxwizEnvironmentBatch, count) == 16);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentBatch, observation_size) == 20 &&
              offsetof(CyxwizEnvironmentBatch, action_size) == 24);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentBatch, reward_terms) == 28 && offsetof(CyxwizEnvironmentBatch, endings) == 32);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentBatch, reset) == 40 && offsetof(CyxwizEnvironmentBatch, step) == 48);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentBatch, restart) == 56 &&
              offsetof(CyxwizEnvironmentBatch, read_quantities) == 64);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentBatch, ask) == 72 && offsetof(CyxwizEnvironmentBatch, extension) == 80);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentBatch, release) == 88 && sizeof(CyxwizEnvironmentBatch) == 96);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentApi, size) == 4 && offsetof(CyxwizEnvironmentApi, self) == 8);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentApi, ask) == 16 && offsetof(CyxwizEnvironmentApi, create) == 24);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentApi, extension) == 32 && offsetof(CyxwizEnvironmentApi, close) == 40);
CYXWIZ_FROZEN(sizeof(CyxwizEnvironmentApi) == 48);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentHost, plugin_api) == 16 && offsetof(CyxwizEnvironmentHost, folder) == 24);
CYXWIZ_FROZEN(offsetof(CyxwizEnvironmentHost, log) == 32 && offsetof(CyxwizEnvironmentHost, extension) == 40);
#undef CYXWIZ_FROZEN

#endif /* CYXWIZ_ENVIRONMENT_API_H */
