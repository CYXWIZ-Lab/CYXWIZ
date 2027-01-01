// own_work.h - whether this computer's owner uses the card that the node lends. Nobody is
// offered a card that is busy, and a peak or a video does not make it busy.
#pragma once

#include "core/card_use.h"

#include <cstdint>
#include <deque>

namespace cyxwiz::servernode::core {

class OwnWork {
public:
    static constexpr std::int64_t kBusyAfter = 3 * 60, kFreeAfter = 5 * 60;  // seconds
    static constexpr float kMuch = 0.25f;  // of the card: less than this is a desktop, and no work

    // What was used since the look before, about every ten seconds
    void Saw(const CardUse& use, std::int64_t now);
    // The counters did not answer. After so long that says nothing of the owner's work any more
    void SawNothing(std::int64_t now) {
        if (missing_ == 0 || now < missing_) missing_ = now;
        if (now - missing_ >= kFreeAfter) Forget();
    }
    // Nobody's card is looked at any more
    void Forget() { *this = {}; }

    std::int64_t Since() const { return busy_ ? since_ : 0; }  // when the work began that keeps the card busy; 0: it is free
    float Use() const { return others_; }                      // the owner's programs, in the last half minute

private:
    std::deque<CardUse> looks_;
    // turning_: since when it is the other way round; missing_: since when the counters are silent
    std::int64_t last_ = 0, turning_ = 0, since_ = 0, missing_ = 0;
    float others_ = 0.0f;
    bool busy_ = false;
};

}  // namespace cyxwiz::servernode::core
