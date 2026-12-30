#pragma once

// Text is written through this interface: tokens go in, the scores of the
// token that follows come out. A caller knows nothing of the layers, or of
// the library, that compute them.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyxwiz {

struct TextRuntimeFacts {
    std::string name;
    // False: every call computes all the positions again.
    bool keeps_positions = false;
};

// One caller at a time.
class TextRuntime {
public:
    virtual ~TextRuntime() = default;

    // `count` tokens sit at positions `at`, `at + 1`, ... `at` is at most
    // Held(); what was held from `at` on is dropped. `scores` gets the scores
    // of the token after the last one.
    // False: `cancel` said to stop, and nothing is held.
    // Throws with words for a user. A call that is refused for its arguments
    // (no token, a position after Held()) changes nothing; after any other
    // failure nothing is held.
    virtual bool Next(const int64_t* tokens, size_t count, size_t at, std::vector<float>& scores,
                      const std::function<bool()>& cancel = {}) = 0;

    // Positions held: the next call may continue there.
    virtual size_t Held() const = 0;
    virtual void Clear() = 0;
    virtual TextRuntimeFacts Facts() const = 0;
};

}  // namespace cyxwiz
