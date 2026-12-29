// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// Optional: a batch that saves its copies in the middle of their episodes and
// takes them back. A training that is stopped, or cut off, and goes on later
// then continues as if it had never stopped. Without it the copies start new
// episodes, and each loses at most the one it was in.
//
// Derive your batch from this class as well as from IEnvironmentBatch:
//
//     class OvenBatch final : public cyxwiz::plugin::IEnvironmentBatch,
//                             public cyxwiz::plugin::IEnvironmentBatchState { ... };
//
// plugin/environment_plugin.h finds it by its type (run-time type information,
// which every compiler has on unless it is told otherwise; a plugin built
// without it offers no state).
//
// What to save: everything a later Step depends on. Each copy's simulation
// state, where it is in its episode (its steps, what it adds up), its random
// stream, what it drew for this episode, and what the batch keeps over the
// episodes (a curriculum's level). Not the view: which copy is shown, and how
// it is labelled.
//
// The bytes are yours. Start them with a version number of your own and
// refuse what you do not know: they come back to the plugin version that
// wrote them, on the same kind of computer, or to another one that must say
// no. A refusal costs the user nothing but the episodes the copies were in.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cyxwiz::plugin {

class IEnvironmentBatchState {
public:
    // False: this batch cannot (something in it is not saved), and it is not
    // asked for its state. Asked once, when the batch is made.
    virtual bool CanSaveState() const { return true; }

    // After a Reset, a Step, a RestartCopies or a RestoreState that returned
    // true: every copy as it is now, in at least one byte (the Engine counts
    // a save without bytes as failed). False: IEnvironmentBatch::LastError
    // says why.
    virtual bool SaveState(std::vector<uint8_t>& state) = 0;

    // Bytes SaveState gave (never none), for a batch made with the same
    // environment, settings and count; this batch may be new or already
    // stepped. They are the Engine's: read them during the call only. True:
    // every copy goes on as the saved one would have, so the next Step gives
    // the numbers it would have given. False (LastError says why): the batch
    // is Reset before it is stepped again.
    virtual bool RestoreState(const uint8_t* state, size_t size) = 0;

protected:
    ~IEnvironmentBatchState() = default;
};

}  // namespace cyxwiz::plugin
