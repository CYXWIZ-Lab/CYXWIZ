/* SPDX-License-Identifier: Apache-2.0
 * Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
 * Optional batch extension. A borrowed UTF-8 description of the world as
 * copied into this batch. Valid until release. Omit secrets and local paths.
 * The Engine saves it verbatim for the plugin's player. No callbacks.
 */
#ifndef CYXWIZ_ENVIRONMENT_WORLD_API_H
#define CYXWIZ_ENVIRONMENT_WORLD_API_H
#include "environment_api.h"
#define CYXWIZ_ENVIRONMENT_WORLD_NAME "cyxwiz.environment.world.v1"
#define CYXWIZ_ENVIRONMENT_WORLD_LIMIT 1048576u
typedef struct CyxwizEnvironmentWorld {
    uint64_t size;
    const char* data;
    uint64_t length;
} CyxwizEnvironmentWorld;
#endif
