#pragma once

// Stands between the file for graphics cards and the system's Vulkan. It counts the memory the file, and the library inside
// it, take of it, and can answer as a driver does that is in trouble, without putting a card into it.

#include "module_file.h"

#include <cstdint>
#include <functional>

namespace driver {

// Called before the file's first question about a card, and then for the rest of the program. False where this program
// cannot stand there (it can on Windows).
bool StandBetween(const ModuleFile& file);
// Whether it does.
bool Stands();

// Memory the file has taken of Vulkan.
struct Memory {
    uint64_t times = 0;  // that a piece was taken, ever
    // Bytes held now: the tables of the card's work, and the pieces numbers pass through on their way to them and back
    uint64_t tables = 0;
    uint64_t passing = 0;
};
Memory Taken();

// Jobs given to the cards, ever: each is one the file can wait for.
uint64_t Jobs();

// Only the next `pieces` pieces of memory are given; a negative number: all of them.
void GiveOnly(int64_t pieces);
// Pieces that were not given since.
uint64_t NotGiven();
// As if other programs had all of every card's memory.
void FillCards(bool full);
// As if no card took a buffer above this many bytes. Before the file's first question only.
void LimitBuffers(uint64_t bytes);
// As if the cards of this maker's shared this many bytes in a group of work. Before the file's first question only.
void LimitShared(uint32_t vendor_id, uint64_t bytes);

// From now on every job is answered as by a card that was lost, or by a driver that had no memory for it. The cards never
// see them.
enum class Answer { CardLost, NoMemory };
void FailJobs(Answer answer);
// The next program that is built for a card is not: the driver has no memory for it. `meanwhile` is called before the
// answer, by the thread that waits for it.
void FailBuild(const std::function<void()>& meanwhile);

}  // namespace driver
