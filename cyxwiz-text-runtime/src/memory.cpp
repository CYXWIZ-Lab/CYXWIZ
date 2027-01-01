#include "memory.h"

#include "words.h"

#include <cstring>
#include <limits>
#include <new>

namespace cyxwiz::text_runtime {

void Block::Take(size_t bytes, const char* what, MemoryCount& count, Fresh fresh) {
    Free();
    if (bytes == 0) return;
    void* taken = nullptr;
    if (bytes <= static_cast<size_t>((std::numeric_limits<std::ptrdiff_t>::max)()))
        taken = ::operator new(bytes, std::align_val_t{kAlignment}, std::nothrow);
    if (taken == nullptr)
        throw Failed("This computer could not give " + BytesText(bytes) + " of memory for " + what + ".");
    ++count.taken;
    data_ = static_cast<char*>(taken);
    bytes_ = bytes;
    if (fresh == Fresh::Zeros) std::memset(data_, 0, bytes);
}

void Block::Free() {
    if (data_ != nullptr) ::operator delete(data_, std::align_val_t{kAlignment});
    data_ = nullptr;
    bytes_ = 0;
}

}  // namespace cyxwiz::text_runtime
