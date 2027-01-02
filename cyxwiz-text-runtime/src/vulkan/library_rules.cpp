#include "library_rules.h"

#include <algorithm>

namespace cyxwiz::text_runtime {

namespace {

constexpr uint64_t kFloat = 4;
constexpr uint64_t kFourFloats = 16;

uint64_t Parts(uint64_t count, uint64_t size) { return (count + (size - 1)) / size; }

// How the library cuts up one attention: get_fa_tuning_params_scalar(), for 32-bit floats and keys of 32 bits.
struct AttentionCut {
    uint32_t group = 0;   // invocations that share memory
    uint32_t rows = 0;    // computed by one group
    uint32_t keys = 0;    // looked at together
    bool copies = false;  // the keys of a block are read into the shared memory first
    uint32_t filler = 0;  // groups of four floats it shares for nothing, so that fewer groups run at once
};

// ggml_vk_flash_attn_scalar_shmem_support(), and what it leaves out: the filler, which has one place at least.
uint64_t SharedBytes(const AttentionCut& cut, uint64_t head_width) {
    const uint64_t vectors = head_width / 4 + 1;
    return cut.group * (kFloat + kFourFloats) + uint64_t{cut.keys} * (cut.rows + 1) * kFloat + cut.rows * vectors * kFourFloats +
           (cut.copies ? cut.keys * vectors : 1) * kFourFloats + (std::max)(cut.filler, 1u) * kFourFloats;
}

AttentionCut CutOf(const CardLimits& limits, uint64_t head_width, uint64_t rows, uint64_t keys) {
    const bool amd = limits.maker == kAmd;
    const bool newer_amd = amd && !limits.amd_gcn;
    const uint32_t subgroup = limits.maker == kIntel ? 32 : newer_amd && rows < 4 ? 32 : limits.subgroup;
    const uint64_t widest_whole = newer_amd && !limits.built_in && rows > 8 ? 128 : 64;
    const bool split_rows = rows >= 4 && head_width > widest_whole;
    const bool odd = (head_width & 8) != 0;
    const bool fewer_rows = odd || keys < 1024 || limits.maker == kIntel;

    AttentionCut cut;
    cut.group = subgroup * (subgroup > 32 && (rows < 4 || head_width < (split_rows ? 64u : 128u)) ? 2 : 4);
    if (rows == 1) {
        cut.rows = 1;
        cut.keys = 64;
    } else {
        if (split_rows) cut.rows = rows <= 4 ? 4 : rows <= 8 || fewer_rows ? 8 : 16;
        else
            cut.rows = rows == 2 ? 2 : rows <= 4 || fewer_rows ? 4 : 8;
        cut.keys = odd ? 64 : 32;
    }
    cut.copies = limits.maker == kNvidia && head_width < 256;
    if (!fewer_rows && SharedBytes(cut, head_width) - kFourFloats > limits.shared_bytes) cut.rows /= 2;
    if (amd && limits.shared_bytes == 65536) {
        if (newer_amd && rows >= 64 && head_width <= 128) cut.filler = (head_width <= 64 ? 26 : 30) * 64;
        if (!newer_amd && rows <= 8 && head_width >= 256) cut.filler = (rows < 4 ? 14 : 26) * 64;
    }
    return cut;
}

// ggml_vk_guess_matmul_pipeline(), and the sizes of tile ggml_vk_load_shaders() leaves in use: rows and columns one group computes.
uint64_t TileOf(const CardLimits& limits, uint64_t columns, uint64_t rows) {
    // What a group of the two larger ones shares
    const bool large = limits.maker != kAmd && limits.maker != kIntel && !limits.one_tile && limits.shared_bytes >= 256 * 33 * kFloat;
    const bool middle = limits.shared_bytes >= 128 * 33 * kFloat;
    if ((!limits.one_tile && (std::min)(columns, rows) <= 32) || (!middle && !large)) return 32;
    return (middle && (std::min)(columns, rows) <= 64) || !large ? 64 : 128;
}

// ggml_vk_guess_split_k(): in how many pieces the sums of a product are worked out.
uint64_t PiecesOfProduct(const CardLimits& limits, uint64_t inner, uint64_t columns, uint64_t rows) {
    const uint64_t tile = TileOf(limits, columns, rows);
    if (limits.cores == 0 || columns < tile || rows < tile || inner < 2048) return 1;
    const uint64_t tiles = Parts(columns, tile) * Parts(rows, tile);
    uint64_t pieces = tiles <= limits.cores / 2 ? limits.cores / tiles : tiles <= uint64_t{limits.cores} * 2 / 3 ? 3 : 1;
    pieces = (std::min)(pieces, uint64_t{8});
    // Each is a multiple of 256 long, and none is empty
    while (pieces > 1 && Parts(Parts(inner, pieces), 256) * 256 * (pieces - 1) >= inner) --pieces;
    return pieces;
}

}  // namespace

// ggml_vk_intel_shader_core_count()
uint32_t CoresOfIntel(uint32_t device_id) {
    switch (device_id) {
        case 0x56A6: return 6;
        case 0x5693: case 0x56A5: case 0x56B1: return 8;
        case 0x5697: case 0xB080: return 12;
        case 0x5692: case 0x56B3: case 0xE212: return 16;
        case 0xE20C: return 18;
        case 0xE20B: case 0xE211: return 20;
        case 0x56A2: return 24;
        case 0x5691: case 0x56A1: return 28;
        case 0x56A0: case 0x5690: return 32;
        default: return 0;
    }
}

std::vector<bool> JoinedHeads(const CardLimits& limits) {
    // Four rows of a head's queries, the fewest it shares for many tokens, are 16 bytes for each of its numbers
    std::vector<bool> widths(static_cast<size_t>(limits.shared_bytes / 16 + 1), false);
    for (uint64_t width = 8; width < widths.size(); width += 8) {
        // One part of each kind it cuts in its own way. Where one row does not fit, it goes on with none, and divides by that
        bool fits = true;
        for (const uint64_t rows : {1, 2, 3, 4, 8, 16, 64})
            for (const uint64_t keys : {1, 1024}) {
                const AttentionCut cut = CutOf(limits, width, rows, keys);
                fits = fits && cut.rows != 0 && SharedBytes(cut, width) <= limits.shared_bytes;
            }
        widths[static_cast<size_t>(width)] = fits;
    }
    return widths;
}

SideBuffers Larger(const SideBuffers& a, const SideBuffers& b) {
    return {(std::max)(a.x, b.x), (std::max)(a.y, b.y), (std::max)(a.split, b.split)};
}

// ggml_vk_soft_max(): the sums of groups of 512 columns, twice, when there are more columns than one group counts
SideBuffers SideOfSoftMax(uint64_t columns, uint64_t rows) {
    if (columns <= 16384) return {};
    const uint64_t sums = Parts(columns, 512) * rows * kFloat;
    return {sums, sums, 0};
}

// ggml_vk_mul_mat() and ggml_vk_mul_mat_q_f16(): the product once for each piece of its sums
SideBuffers SideOfProduct(const CardLimits& limits, uint64_t inner, uint64_t columns, uint64_t rows, uint64_t batches) {
    // A table too large for one look is computed some columns at a time instead
    if (batches == 1 && inner * columns * kFloat > limits.table_bytes) return {};
    const uint64_t pieces = PiecesOfProduct(limits, inner, columns, rows);
    return {0, 0, pieces > 1 ? columns * rows * batches * kFloat * pieces : 0};
}

// ggml_vk_flash_attn()
SideBuffers SideOfAttention(const CardLimits& limits, uint64_t head_width, uint64_t heads, uint64_t key_heads, uint64_t rows, uint64_t keys) {
    // Heads that share their keys are computed together when there are few rows
    const uint64_t sharing = heads / key_heads;
    const bool together = rows <= 8 && sharing > 1 && sharing <= (std::min)(CutOf(limits, head_width, 512, keys).rows, 32u);
    const AttentionCut cut = CutOf(limits, head_width, together ? sharing : rows, keys);

    SideBuffers side;
    uint64_t pieces = 1;  // of the keys, each worked out by itself
    const uint64_t wanted = uint64_t{limits.attention_cores} * 2;
    if (!together) pieces = (std::max)(wanted / (Parts(rows, cut.rows) * heads), uint64_t{1});
    else if (rows <= cut.rows) pieces = (std::max)(wanted / (rows * key_heads), uint64_t{1});
    if (pieces > 1) pieces = Parts(keys, Parts((std::max)(keys / pieces, uint64_t{1}), cut.keys) * cut.keys);
    if (pieces > 1) side.split = (head_width + 2) * kFloat * heads * rows * pieces;

    // Which blocks of a large mask are all of one kind, in 2 bits each
    const uint64_t block = uint64_t{cut.keys} * 16;
    if (rows >= 32 && keys * rows > 32768 && keys >= block) side.y = Parts(keys, block) * Parts(rows, cut.rows) * kFloat;
    return side;
}

std::vector<uint64_t> TokensToTry(const CardLimits& limits, uint64_t longest) {
    std::vector<uint64_t> tokens;
    // An attention is split while there are no more groups of rows than cores, and takes the most when the last group is full:
    // above 16 rows a group has 4, 8 or 16. A product is, in tiles of 32, 64 or 128 rows, while there are at most two of them for
    // three cores
    const uint64_t fine = Parts(uint64_t{limits.attention_cores} * 16, 32) * 32;
    const uint64_t far = (std::min)(longest, (std::max)(uint64_t{limits.cores} * 128, fine));
    for (uint64_t count = 1; count <= far; count += count < 16 ? 1 : count < fine ? 4 : 32) tokens.push_back(count);
    if (tokens.back() != longest) tokens.push_back(longest);
    return tokens;
}

std::vector<uint64_t> KeysToTry(const CardLimits& limits, uint64_t most, uint64_t step) {
    std::vector<uint64_t> keys;
    // Where the keys are cut, with more of them the pieces get longer and not more. A product's are cut evenly at 2048 and at
    // some size below twice that; an attention's, in up to two pieces for each core of 64 keys each. From 1024 on it is cut in another way
    const uint64_t far = (std::max)(uint64_t{4096}, 1024 + uint64_t{limits.attention_cores} * 2 * 65);
    for (uint64_t count = step; count <= (std::min)(most, far); count += step) keys.push_back(count);
    if (keys.empty() || keys.back() != most) keys.push_back(most);
    return keys;
}

}  // namespace cyxwiz::text_runtime
