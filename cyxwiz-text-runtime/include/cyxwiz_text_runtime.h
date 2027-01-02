#ifndef CYXWIZ_TEXT_RUNTIME_H
#define CYXWIZ_TEXT_RUNTIME_H

/* The text runtime module: a library of its own that computes a language
 * model's scores from a plan and the model's weights.
 *
 * One file is one part: a device family (the processor, or one kind of
 * graphics card) and, for the processor, one processor level. Every file
 * exports the functions below under the same names, so a program loads the
 * file it wants by name and asks it. Nothing here names a model or a family
 * of models.
 *
 * The rules of the interface:
 *  - Plain C types only. No exception leaves a function.
 *  - Memory taken on one side is freed on that side: the module copies what
 *    it keeps, and writes results into memory of the caller's.
 *  - A structure starts with `struct_bytes`, set by the caller to the size it
 *    was compiled with. The module writes no field beyond that size. An older
 *    file of the same ABI knows fewer fields and writes only those, so a caller
 *    sets a structure to zeros before it sets `struct_bytes`.
 *  - A function that can fail returns a status and writes its words, for a
 *    user, into `words` (UTF-8, at most `words_bytes` bytes with the ending
 *    zero, cut at a whole character). `words` may be null.
 *  - Sizes and counts are 64-bit. The module checks for itself every count
 *    that it, or the library inside it, holds in a smaller type.
 *  - One caller at a time for one runtime. Two runtimes may be used by two
 *    threads at once.
 *  - What the module can check beforehand it refuses, or fails, with words.
 *    Two things it cannot: when the system gives the library inside no thread,
 *    or not the few bytes it asks for, that library ends the program. When it
 *    says why, its words go to the log, or to the standard error output when
 *    no log is set; it does not always say why.
 *  - An error of a graphics card's driver closes that file for the rest of the
 *    program: every later call that needs a card is FAILED and says to start
 *    the program again. What is held may still be destroyed. A card that has
 *    no memory left for what is held, or for what the library takes to compute,
 *    is no such error: that call alone is FAILED, with the numbers. But a
 *    driver that says so of a job it was given, or of a program it builds for
 *    the card, leaves the library half way, and closes the file as well.
 *  - The file for graphics cards sets three variables in the environment of the
 *    program, once, before the library inside starts Vulkan:
 *    GGML_VK_DISABLE_F16, GGML_VK_DISABLE_COOPMAT and GGML_VK_DISABLE_COOPMAT2,
 *    each to 1. With them that library computes in 32-bit floats.
 *  - A file whose cyxwiz_text_runtime_abi() is not CYXWIZ_TEXT_RUNTIME_ABI is
 *    asked nothing else. A file whose info says it is not usable on this
 *    computer is asked nothing but abi and info.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CYXWIZ_TEXT_RUNTIME_ABI 1u

#if defined(CYXWIZ_TEXT_RUNTIME_BUILD)
#  if defined(_WIN32)
#    define CYXWIZ_TEXT_RUNTIME_API __declspec(dllexport)
#  else
#    define CYXWIZ_TEXT_RUNTIME_API __attribute__((visibility("default")))
#  endif
#else
#  define CYXWIZ_TEXT_RUNTIME_API
#endif

/* What a function says. */
#define CYXWIZ_TEXT_RUNTIME_OK 0
/* `cancel` said to stop. Nothing is held. */
#define CYXWIZ_TEXT_RUNTIME_CANCELLED 1
/* An argument was refused before any work. Nothing changed. */
#define CYXWIZ_TEXT_RUNTIME_REFUSED 2
/* It failed while working. create: no runtime was made. next: nothing is held. */
#define CYXWIZ_TEXT_RUNTIME_FAILED 3

/* The only type of weight ABI 1 takes: 32-bit floats. */
#define CYXWIZ_TEXT_RUNTIME_FLOAT32 0u

typedef struct cyxwiz_text_runtime cyxwiz_text_runtime;

uint32_t CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_abi(void);

typedef struct cyxwiz_text_runtime_info {
    uint64_t struct_bytes;
    /* The device family, in lower case: "cpu", or "vulkan" for graphics cards. */
    char part[32];
    /* The processor level this file was built for; empty when the part has none. */
    char level[32];
    /* Among the files of one part, the usable one with the highest rank is the best. */
    uint32_t rank;
    /* 1: this computer can run this file. */
    uint32_t usable;
    /* When not usable: what this computer lacks. */
    char why_not[160];
    /* The version of the plan's text it reads. */
    uint32_t plan_version;
    uint32_t reserved;
    /* The library inside and its version, for a log. */
    char library[96];
} cyxwiz_text_runtime_info;

/* Never fails for a structure of at least 8 bytes; a smaller or null one is REFUSED. Starts nothing of a graphics card's. */
int CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_info_get(cyxwiz_text_runtime_info* info);

/* cyxwiz_text_runtime_device::kind */
#define CYXWIZ_TEXT_RUNTIME_KIND_NOT_TOLD 0u
/* A card with memory of its own. */
#define CYXWIZ_TEXT_RUNTIME_KIND_CARD 1u
/* Graphics built in, which use the computer's memory. */
#define CYXWIZ_TEXT_RUNTIME_KIND_BUILT_IN 2u

/* cyxwiz_text_runtime_device::known */
#define CYXWIZ_TEXT_RUNTIME_KNOWS_NUMBERS 1u /* vendor_id, device_id */
#define CYXWIZ_TEXT_RUNTIME_KNOWS_UUID 2u
#define CYXWIZ_TEXT_RUNTIME_KNOWS_LUID 4u
#define CYXWIZ_TEXT_RUNTIME_KNOWS_PCI 8u

typedef struct cyxwiz_text_runtime_device {
    uint64_t struct_bytes;
    char name[128];
    /* Bytes of memory the device has, and has free now; 0 when it cannot be told.
     * Of a graphics card: its own memory, and what its driver would still give
     * this program. Of graphics built in: the part of the computer's memory the
     * driver lets them use, and no more free than the computer has free. Free is
     * never above what there is. Another program may take it at any moment. When
     * it can be told and nothing is free, free_bytes is 1. */
    uint64_t memory_bytes;
    uint64_t free_bytes;
    /* Which hardware a graphics card is, for a program that knows its cards by
     * another way. `known` has a bit for each of the fields below `kind` that
     * hold something; the others are 0, all of them when this file cannot tell
     * with certainty which card this is. The processor has none of it. */
    uint32_t known;
    uint32_t kind;
    /* The numbers of its maker and of the model, as on the PCI bus. */
    uint32_t vendor_id;
    uint32_t device_id;
    unsigned char uuid[16];
    /* Windows' own number of the card while it runs. */
    unsigned char luid[8];
    uint32_t pci_domain;
    uint32_t pci_bus;
    uint32_t pci_device;
    uint32_t pci_function;
} cyxwiz_text_runtime_device;

/* Devices of this part; 0 when there is none, or none can be told. The first
 * question about a graphics card starts the driver's Vulkan, and the file then
 * stays loaded until the program ends. */
uint32_t CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_device_count(void);
/* REFUSED for a number that is not below the count, with the reason when there is no device at all. */
int CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_device_get(uint32_t index, cyxwiz_text_runtime_device* device,
                                                           char* words, uint64_t words_bytes);

/* Where the module's and its library's messages go: for the whole file, set
 * before a runtime is made, null to stop. The library inside writes some of a
 * graphics card's failures to the standard error output itself, also when a log
 * is set. level: 0 detail, 1 note, 2 warning, 3 error. `log` may be called by any thread that is inside a call of this
 * interface, and is not called after that call returns. It must call nothing
 * of this interface but cyxwiz_text_runtime_set_log(). */
typedef void (*cyxwiz_text_runtime_log)(int level, const char* text, void* user);
void CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_set_log(cyxwiz_text_runtime_log log, void* user);

typedef struct cyxwiz_text_runtime_options {
    uint64_t struct_bytes;
    /* Which device of this part, below cyxwiz_text_runtime_device_count(). */
    uint32_t device;
    /* Threads that compute; 0: the module chooses. A graphics card uses none. */
    uint32_t threads;
    /* The most positions held at once. Above 0, and at most the plan's longest text when it has one. */
    uint64_t positions;
    /* The most tokens computed as one job; a longer text given to one next() is read in parts. 0: the module chooses. */
    uint64_t longest_part;
} cyxwiz_text_runtime_options;

typedef struct cyxwiz_text_runtime_sizes {
    uint64_t struct_bytes;
    /* Bytes the runtime will hold in the device's memory: the weights, the
     * cache of `positions` positions, and the space it works in. The
     * processor's memory is the computer's. */
    uint64_t weights_bytes;
    uint64_t cache_bytes;
    uint64_t working_bytes;
    /* Of a graphics card: bytes it will hold in the computer's memory beside
     * those at most, for the list of operations and for numbers on their way
     * to the card and back. Weights, and the numbers each part begins with, are
     * sent in pieces of at most 16 MB, and the largest piece is among these
     * bytes. Where the processor can write into the card's memory itself it
     * holds that much less. 0 for the processor, which has nothing beside. */
    uint64_t computer_bytes;
} cyxwiz_text_runtime_sizes;

/* What a runtime of this plan and these options will hold, told before any
 * of it is taken. `plan` is the plan's text, `plan_bytes` long (no ending
 * zero is needed). A plan this file cannot run is REFUSED, with the
 * operation and the reason; so is one whose numbers of one part need a larger
 * piece of memory than the graphics card gives at once, with both sizes.
 * Working the sizes out takes, and gives back, a description of the plan's
 * operations: nothing of the size of the weights or the cache. */
int CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_sizes_get(const char* plan, uint64_t plan_bytes,
                                                          const cyxwiz_text_runtime_options* options,
                                                          cyxwiz_text_runtime_sizes* sizes,
                                                          char* words, uint64_t words_bytes);

/* Makes a runtime: reads and checks the plan, takes the memory
 * cyxwiz_text_runtime_sizes_get() told. Memory that cannot be taken is
 * FAILED, with the bytes asked; of a graphics card also with what it has and
 * has free. A model that is larger than that fails before anything is taken.
 * The driver may still refuse a piece when others were taken: then all of them
 * are given back. `*runtime` is null unless OK. */
int CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_create(const char* plan, uint64_t plan_bytes,
                                                       const cyxwiz_text_runtime_options* options,
                                                       cyxwiz_text_runtime** runtime,
                                                       char* words, uint64_t words_bytes);

/* Gives one weight the plan names, once, in any order. `shape` is the plan's
 * shape of it (`dimensions` numbers); `numbers` holds `bytes` bytes in the
 * order that shape reads, the last dimension changing fastest: number (i, j)
 * of a [rows, columns] weight is at i * columns + j. The numbers are copied.
 * REFUSED, and nothing changes: a name the plan does not have, a weight given
 * before, another shape, type or count of bytes, a number that is not finite,
 * a runtime that is ready. FAILED when a graphics card has no memory left for
 * the numbers on their way to it: unless that closed the file, as its words
 * say, the weight may be given again. */
int CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_weight(cyxwiz_text_runtime* runtime, const char* name,
                                                       const uint64_t* shape, uint32_t dimensions,
                                                       uint32_t type, const void* numbers, uint64_t bytes,
                                                       char* words, uint64_t words_bytes);

/* After the last weight. REFUSED when a weight is missing, with its name.
 * On a graphics card it computes made-up tokens: one token against a cache that
 * is full and against few positions, a short part, the longest part, and every
 * part for which the library inside takes the most memory on the side. The last
 * two go through the model only until each kind of operation has come once. The
 * driver builds the card's programs for these parts now.
 * It builds others when a part of another kind first comes (2 to 64 tokens, or
 * another stretch of the cache), which takes time once. What the driver keeps
 * for itself, of its programs and for the descriptions of jobs, is told
 * nowhere here. FAILED when the card cannot, or has no memory for it; unless
 * that closed the file, as its words say, it may be asked again.
 * Nothing is held after it, and it is not among the jobs of the facts.
 * A runtime that is ready takes no memory of its own in
 * cyxwiz_text_runtime_next(), and on a graphics card the library inside takes
 * none of the card's. It takes and gives back a little of the computer's for the
 * bookkeeping of each job: a few bytes, on a graphics card a few kilobytes. */
int CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_ready(cyxwiz_text_runtime* runtime, char* words, uint64_t words_bytes);

/* Not 0: stop. */
typedef int (*cyxwiz_text_runtime_cancel)(void* user);

/* `count` tokens sit at positions `at`, `at + 1`, ... What was held from
 * `at` on is dropped; afterwards `at + count` positions are held. `scores`
 * gets the scores of the token after the last one: `scores_count` numbers,
 * which is the plan's score width.
 * REFUSED, and nothing changes: a runtime that is not ready, no token, `at`
 * above what is held, more positions than the options gave, a token outside
 * the plan's vocabulary, another count of scores.
 * `cancel` (may be null) is asked between the parts of a long text, never
 * while a part is computed.
 * FAILED: also when a score is not a finite number. */
int CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_next(cyxwiz_text_runtime* runtime, const int64_t* tokens,
                                                     uint64_t count, uint64_t at, float* scores,
                                                     uint64_t scores_count, cyxwiz_text_runtime_cancel cancel,
                                                     void* cancel_user, char* words, uint64_t words_bytes);

/* Positions held; 0 for null. */
uint64_t CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_held(const cyxwiz_text_runtime* runtime);
/* Holds nothing afterwards. Keeps its memory. An error of a graphics card's
 * driver goes to the log, and the next call says it. */
void CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_clear(cyxwiz_text_runtime* runtime);

typedef struct cyxwiz_text_runtime_facts {
    uint64_t struct_bytes;
    /* Bytes held now, as in cyxwiz_text_runtime_sizes. */
    uint64_t weights_bytes;
    uint64_t cache_bytes;
    uint64_t working_bytes;
    /* Jobs given to the device since the runtime was made: one for each part read. */
    uint64_t jobs;
    /* Times the module took memory from the system or the device since
     * ready(). The library's few bytes for each job are not counted. */
    uint64_t allocations;
    uint64_t positions;
    uint64_t held;
    uint64_t vocabulary;
    uint64_t score_width;
    uint64_t longest_part;
    /* Of the processor that compute; 0 on a graphics card. */
    uint32_t threads;
    uint32_t device;
    /* As in cyxwiz_text_runtime_sizes: at most. */
    uint64_t computer_bytes;
} cyxwiz_text_runtime_facts;

int CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_facts_get(const cyxwiz_text_runtime* runtime,
                                                          cyxwiz_text_runtime_facts* facts);

/* Frees everything the runtime holds. Null is allowed. What the numbers for a
 * graphics card passed through, at most 16 MB of the computer's memory, the
 * library may keep for the next model. */
void CYXWIZ_TEXT_RUNTIME_API cyxwiz_text_runtime_destroy(cyxwiz_text_runtime* runtime);

#ifdef __cplusplus
}
#endif

#endif /* CYXWIZ_TEXT_RUNTIME_H */
