#include "core/own_work.h"

namespace cyxwiz::servernode::core {

void OwnWork::Saw(const CardUse& use, std::int64_t now) {
    if (now < last_ || now - last_ > 60) {  // it slept, or its clock was set: nobody saw the time between
        looks_.clear();
        turning_ = 0;
    }
    last_ = now;
    missing_ = 0;
    looks_.push_back(use);
    if (looks_.size() > 3) looks_.pop_front();
    float node = 0.0f;
    others_ = 0.0f;
    for (const auto& look : looks_) {
        node += look.node / static_cast<float>(looks_.size());
        others_ += look.others / static_cast<float>(looks_.size());
    }
    // Beside a job a game gets half of the card and would take all of it: what counts is the
    // half of what the job leaves
    const bool works = others_ >= kMuch && others_ >= 0.5f * (1.0f - node);
    const bool turns = busy_ ? others_ < kMuch : works;
    if (!turns) {
        turning_ = 0;
    } else if (turning_ == 0) {
        turning_ = now;
    } else if (now - turning_ >= (busy_ ? kFreeAfter : kBusyAfter)) {
        if (!busy_) since_ = turning_;
        busy_ = !busy_;
        turning_ = 0;
    }
}

}  // namespace cyxwiz::servernode::core
