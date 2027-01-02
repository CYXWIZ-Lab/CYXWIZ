#pragma once

// What the library's Vulkan part works out for itself when it computes, worked out once more beforehand: it tells neither
// how much memory of a card it takes on the side, nor whether its attention in one piece fits a card, and where something
// does not fit it ends the program or gives wrong numbers. Each function here names the one of ggml-vulkan.cpp it follows;
// whoever moves the pin compares the two. Numbers in, numbers out: nothing of Vulkan's or the library's is called.

#include <cstdint>
#include <vector>

namespace cyxwiz::text_runtime {

// What the library goes by of a card. As it stands: what every driver gives at least.
struct CardLimits {
    uint32_t maker = 0;      // its number on the PCI bus
    bool built_in = false;   // shares the computer's memory
    bool amd_gcn = false;    // AMD's older kind, which works in groups of 64 only
    bool one_tile = false;   // one size of tile for products
    uint32_t subgroup = 1;
    uint32_t cores = 0;      // 0: it cannot be told
    uint32_t attention_cores = 16;
    uint64_t shared_bytes = 16384;  // that one group of work shares
    uint64_t table_bytes = uint64_t{1} << 27;   // of a table an operation reads or writes
    uint64_t buffer_bytes = uint64_t{1} << 30;  // of one piece of memory
};

inline constexpr uint32_t kAmd = 0x1002;
inline constexpr uint32_t kIntel = 0x8086;
inline constexpr uint32_t kNvidia = 0x10de;
inline constexpr uint32_t kApple = 0x106b;

// Cores of Intel's cards, which their driver does not tell; 0: not in the library's list.
uint32_t CoresOfIntel(uint32_t device_id);

// The head widths the library's attention in one piece computes on this card, whatever the part: true at their place.
// Where the memory one group of work shares is too small it starts the work all the same, and anything may come of it.
std::vector<bool> JoinedHeads(const CardLimits& limits);

// Whether the library opens a card that shares this much. It throws for a card whose groups of work cannot share its smallest
// product of every type of number, in 32-bit floats (ggml_vk_load_shaders(), ggml_vk_matmul_shmem_support()).
inline constexpr uint64_t kLeastSharedBytes = (32 + 32) * (32 + 1) * 4 + 8 * 1024;
inline bool SharesEnough(const CardLimits& limits) { return limits.shared_bytes >= kLeastSharedBytes; }

// Whether a table is larger than what the card takes as one, which is never 2^32 bytes or more. The library does not ask that of a
// card whose programs can count past 32 bits. But then it cuts the first table of a product into pieces that may begin where the
// card takes no table (ggml_vk_mul_mat()), and its other programs still count in 32 bits.
inline bool TableTooLarge(const CardLimits& limits, uint64_t bytes) { return bytes > limits.table_bytes; }

// The three buffers the library takes beside those it is given. Each is made anew, larger, when an operation needs more.
struct SideBuffers {
    uint64_t x = 0;
    uint64_t y = 0;
    uint64_t split = 0;
};
// And one of this size for every runtime.
inline constexpr uint64_t kSideBytesAlways = 1024;

// The largest of both.
SideBuffers Larger(const SideBuffers& a, const SideBuffers& b);

// What one operation makes it take: a softmax of `rows` rows; a product of {inner, columns} and {inner, rows} tables,
// `batches` of them; an attention in one piece, of a head width that JoinedHeads() has.
SideBuffers SideOfSoftMax(uint64_t columns, uint64_t rows);
SideBuffers SideOfProduct(const CardLimits& limits, uint64_t inner, uint64_t columns, uint64_t rows, uint64_t batches);
SideBuffers SideOfAttention(const CardLimits& limits, uint64_t head_width, uint64_t heads, uint64_t key_heads, uint64_t rows, uint64_t keys);

// The parts an operation may take the most for, when its rows are the tokens of a part of at most `longest` and its keys are
// at most `most`, a multiple of `step`: none of those left out makes it take more. The largest of each is among them.
std::vector<uint64_t> TokensToTry(const CardLimits& limits, uint64_t longest);
std::vector<uint64_t> KeysToTry(const CardLimits& limits, uint64_t most, uint64_t step);

}  // namespace cyxwiz::text_runtime
