/* A plugin that is only environments, in C: plugin/environment_api.h is all it
 * shares with the Engine. A cart on a rail is pushed back to the middle. */
#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#include "plugin/environment_api.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

#define LIMIT 50

static const CyxwizEnvironmentHost* engine;
static int batches; /* that are not released */

typedef struct Rail {
    CyxwizEnvironmentBatch functions;
    uint64_t seed;
    float* place;
    int* steps;
    int* episodes;
} Rail;

static void say(const CyxwizText* text, const char* words) { text->write(text->to, words, strlen(words)); }

/* Copy i's start in its episode, from (seed, i, episode) alone: -0.5 to 0.5 */
static float start(const Rail* rail, int i) {
    uint64_t x = rail->seed * 0x9E3779B97F4A7C15u + (uint64_t)i * 0xBF58476D1CE4E5B9u + (uint64_t)rail->episodes[i];
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9u;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBu;
    x ^= x >> 31;
    return (float)(x % 1001) / 1000.0f - 0.5f;
}

static int32_t reset(void* self, uint64_t seed, float* observations, const CyxwizText* text) {
    Rail* rail = (Rail*)self;
    (void)text;
    rail->seed = seed;
    for (int i = 0; i < rail->functions.count; ++i) {
        rail->steps[i] = rail->episodes[i] = 0;
        observations[i] = rail->place[i] = start(rail, i);
    }
    return CYXWIZ_DONE;
}

static int32_t step(void* self, const CyxwizEnvironmentStep* s, const CyxwizText* text) {
    Rail* rail = (Rail*)self;
    for (int i = 0; i < rail->functions.count; ++i) {
        const float push = s->actions[i];
        if (!isfinite(push)) {
            say(text, "A push that is not a number.");
            return CYXWIZ_REFUSED;
        }
        rail->place[i] += 0.1f * (push < -1.0f ? -1.0f : push > 1.0f ? 1.0f : push);
        rail->steps[i] += 1;
        s->rewards[i] = 1.0f - fabsf(rail->place[i]);
        s->terminated[i] = fabsf(rail->place[i]) > 1.0f;
        s->truncated[i] = !s->terminated[i] && rail->steps[i] >= LIMIT;
        if (s->reward_terms) {
            s->reward_terms[2 * i] = 1.0f;
            s->reward_terms[2 * i + 1] = -fabsf(rail->place[i]);
        }
        if (s->ended_by) s->ended_by[i] = s->terminated[i] ? 0 : -1;
        if (s->terminated[i] || s->truncated[i]) {
            s->final_observations[i] = rail->place[i];
            rail->episodes[i] += 1;
            rail->steps[i] = 0;
            rail->place[i] = start(rail, i);
        }
        s->observations[i] = rail->place[i];
    }
    return CYXWIZ_DONE;
}

static int32_t restart(void* self, const uint8_t* which, float* observations, const CyxwizText* text) {
    (void)self, (void)which, (void)observations, (void)text;
    return CYXWIZ_UNKNOWN;
}
static int32_t read_quantities(void* self, float* values, float* final_values, const CyxwizText* text) {
    (void)self, (void)values, (void)final_values, (void)text;
    return CYXWIZ_UNKNOWN;
}
static int32_t ask_batch(void* self, const char* question, const char* with, const CyxwizText* text) {
    (void)self, (void)question, (void)with, (void)text;
    return CYXWIZ_UNKNOWN;
}
static const void* extension(void* self, const char* name) {
    (void)self, (void)name;
    return NULL;
}
static void release(void* self) {
    Rail* rail = (Rail*)self;
    free(rail->place);
    free(rail->steps);
    free(rail->episodes);
    free(rail);
    --batches;
}

/* A later key ("colour") is one the Engine of today does not know */
#define RAIL                                                                                                    \
    "{\"id\":\"Rail-v0\",\"name\":\"Rail\",\"category\":\"C\",\"colour\":[{\"red\":1}],"                        \
    "\"observation\":[{\"name\":\"Place\",\"unit\":\"m\"}],"                                                     \
    "\"actions\":[{\"name\":\"Push\",\"low\":-1,\"high\":1}],\"max_episode_steps\":50,"                          \
    "\"reward_terms\":[{\"name\":\"there\"},{\"name\":\"away\"}],\"endings\":[\"left the rail\"]}"

static int32_t ask(void* self, const char* question, const char* with, const CyxwizText* text) {
    (void)self, (void)with;
    if (strcmp(question, "environments") == 0) {
        say(text, "{\"environments\":[" RAIL "]}");
        return CYXWIZ_DONE;
    }
    if (strcmp(question, "describe") == 0) {
        say(text, RAIL);
        return CYXWIZ_DONE;
    }
    return CYXWIZ_UNKNOWN;
}

static int32_t create(void* self, const char* with, const CyxwizEnvironmentBatch** batch, const CyxwizText* text) {
    const char* count = strstr(with, "\"count\":");
    const int copies = count ? atoi(count + 8) : 0;
    Rail* rail = copies > 0 ? (Rail*)calloc(1, sizeof(Rail)) : NULL;
    (void)self;
    if (!rail) {
        say(text, "How many copies?");
        return CYXWIZ_REFUSED;
    }
    rail->functions = (CyxwizEnvironmentBatch){sizeof(CyxwizEnvironmentBatch), rail, copies, 1, 1, 2, 1, 0, reset, step,
                                               restart, read_quantities, ask_batch, extension, release};
    rail->place = (float*)calloc((size_t)copies, sizeof(float));
    rail->steps = (int*)calloc((size_t)copies, sizeof(int));
    rail->episodes = (int*)calloc((size_t)copies, sizeof(int));
    ++batches;
    *batch = &rail->functions;
    return CYXWIZ_DONE;
}

/* Writes "closed" and the batches left, none, into its folder */
static void close_all(void* self) {
    char path[1024];
    FILE* file;
    (void)self;
    snprintf(path, sizeof(path), "%s/closed.txt", engine->folder);
    file = fopen(path, "w");
    if (!file) return;
    fprintf(file, "closed %d", batches);
    fclose(file);
}

static const CyxwizEnvironmentApi functions = {
    CYXWIZ_ENVIRONMENT_API_VERSION, sizeof(CyxwizEnvironmentApi), NULL, ask, create, extension, close_all};

EXPORT const CyxwizEnvironmentApi* CyxwizEnvironmentPlugin1(const CyxwizEnvironmentHost* host) {
    engine = host;
    host->log(host->self, 1, host->folder);
    return &functions;
}
