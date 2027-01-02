#pragma once

// Every byte of a runtime that grows with the model, taken in one way and counted.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace cyxwiz::text_runtime {

// Something went wrong while working, in words for a user. Never leaves the module.
class Failed : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Where vectors of the widest instructions like to start, and a cache line.
inline constexpr size_t kAlignment = 64;

// `bytes` up to the next multiple of `alignment`, a power of 2.
inline constexpr size_t Aligned(size_t bytes, size_t alignment = kAlignment) { return (bytes + (alignment - 1)) & ~(alignment - 1); }

// How often memory was taken from the system.
struct MemoryCount {
    uint64_t taken = 0;
};

// What a piece of memory holds when it is taken.
enum class Fresh {
    // Every byte is written, so its pages are really there and the first use takes nothing.
    Zeros,
    // Whatever was there: for a piece that is written whole before it is read.
    Anything,
};

// A piece of memory.
class Block {
public:
    Block() = default;
    ~Block() { Free(); }
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;

    // Frees what it had and takes `bytes`. Throws Failed with `what` and the
    // bytes when the system has none.
    void Take(size_t bytes, const char* what, MemoryCount& count, Fresh fresh = Fresh::Zeros);
    void Free();

    char* Data() const { return data_; }
    size_t Bytes() const { return bytes_; }

private:
    char* data_ = nullptr;
    size_t bytes_ = 0;
};

}  // namespace cyxwiz::text_runtime
