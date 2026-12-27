/* SPDX-License-Identifier: Apache-2.0
 * Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE). */
/* A batch's own state: its copies in the middle of their episodes, as bytes,
 * so that a training that was stopped goes on later exactly where it was.
 *
 * It is one of the sets of functions plugin/environment_api.h grows by. A
 * batch that offers it answers its `extension` for
 * CYXWIZ_ENVIRONMENT_STATE_NAME with a const CyxwizEnvironmentState*. A batch
 * that does not answers null, and a training that goes on later then starts
 * its copies' episodes anew: each loses at most the episode it was in.
 *
 * In C++, do not write against this file: derive your batch from
 * IEnvironmentBatchState as well
 * (plugin/interfaces/i_environment_batch_state.h), and
 * plugin/environment_plugin.h does all of it.
 *
 * FROZEN, like the file it adds to: nothing in version 1 of this set changes.
 * A version 2, if it is ever needed, is another name beside this one.
 */
#ifndef CYXWIZ_ENVIRONMENT_STATE_API_H
#define CYXWIZ_ENVIRONMENT_STATE_API_H

#include "environment_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/** The name a batch's `extension` is asked with. */
#define CYXWIZ_ENVIRONMENT_STATE_NAME "cyxwiz.environment.state.1"

/** Where a function puts bytes that are not text: as CyxwizText. It calls
 * write(to, bytes, size) once or several times and the pieces are joined. The
 * receiver copies during the call, so no memory ever has to be freed by the
 * other side. */
typedef struct CyxwizBytes {
    void* to;
    void (*write)(void* to, const uint8_t* bytes, uint64_t size);
} CyxwizBytes;

/** A batch's state functions. They are called with the batch's `self`, by the
 * thread that steps it, between steps, and return one of the CYXWIZ_* results.
 * No function is null. */
typedef struct CyxwizEnvironmentState {
    uint64_t size; /**< bytes of this struct the plugin has */

    /** After a reset or a step that was done: every copy as it is now, in
     * bytes that only this plugin reads. What the plugin's view shows (the
     * shown copy, its label) is not part of them. */
    int32_t (*save)(void* self, const CyxwizBytes* bytes, const CyxwizText* text);

    /** Bytes `save` gave, for a batch made with the same question (the
     * environment, its settings, the count), new or already stepped. Done:
     * every copy goes on as the saved one would have, so the next step gives
     * the numbers it would have given. Refused (bytes of another version of
     * the plugin or of other settings, or damaged ones): the text says why,
     * and the batch must be reset before it is stepped. */
    int32_t (*restore)(void* self, const uint8_t* bytes, uint64_t size, const CyxwizText* text);
} CyxwizEnvironmentState;

#ifdef __cplusplus
}
#endif

/* The freeze, held by the compiler on every system the Engine runs on. */
#if defined(__cplusplus)
#define CYXWIZ_STATE_FROZEN(what) \
    static_assert(what, "plugin/environment_state_api.h is frozen: its layout must not change")
#else
#define CYXWIZ_STATE_FROZEN(what) \
    _Static_assert(what, "plugin/environment_state_api.h is frozen: its layout must not change")
#endif
CYXWIZ_STATE_FROZEN(sizeof(CyxwizBytes) == 16 && offsetof(CyxwizBytes, write) == 8);
CYXWIZ_STATE_FROZEN(offsetof(CyxwizEnvironmentState, save) == 8 && offsetof(CyxwizEnvironmentState, restore) == 16);
CYXWIZ_STATE_FROZEN(sizeof(CyxwizEnvironmentState) == 24);
#undef CYXWIZ_STATE_FROZEN

#endif /* CYXWIZ_ENVIRONMENT_STATE_API_H */
