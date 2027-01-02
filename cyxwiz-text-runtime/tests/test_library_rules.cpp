// What is worked out beforehand of the library's Vulkan part (src/vulkan/library_rules.h), against numbers worked out by hand
// from its source. It needs no card, so it is tested everywhere.

#include "checks.h"
#include "library_rules.h"
#include "tests.h"

#include <string>
#include <vector>

namespace module = cyxwiz::text_runtime;

namespace {

// Three cards, as their drivers describe them: one of NVIDIA's with 6 cores, Intel's built in, and one of AMD's.
module::CardLimits Nvidia() {
    module::CardLimits limits;
    limits.maker = module::kNvidia;
    limits.subgroup = 32;
    limits.cores = limits.attention_cores = 6;
    limits.shared_bytes = 49152;
    limits.table_bytes = 4294967295;
    limits.buffer_bytes = 0xffe00000;
    return limits;
}

module::CardLimits Intel() {
    module::CardLimits limits;
    limits.maker = module::kIntel;
    limits.built_in = true;
    limits.subgroup = 32;
    limits.shared_bytes = 32768;
    limits.table_bytes = 1073741820;
    limits.buffer_bytes = uint64_t{1} << 32;
    return limits;
}

module::CardLimits Amd() {
    module::CardLimits limits;
    limits.maker = module::kAmd;
    limits.subgroup = 64;
    limits.cores = limits.attention_cores = 40;
    limits.shared_bytes = 32768;
    limits.table_bytes = 4294967295;
    limits.buffer_bytes = uint64_t{1} << 32;
    return limits;
}

void CheckSide(const module::SideBuffers& side, uint64_t x, uint64_t y, uint64_t split) {
    CHECK_SAYING(side.x == x && side.y == y && side.split == split,
                 std::to_string(side.x) + ", " + std::to_string(side.y) + ", " + std::to_string(side.split) + " and not " + std::to_string(x) + ", " +
                     std::to_string(y) + ", " + std::to_string(split));
}

}  // namespace

void TestLibraryRules() {
    // ---- Heads too wide for one piece
    // 32-bit floats, 8 rows and 32 keys at once, groups of 128: 128 * 20 + 32 * 9 * 4 + 8 * (head / 4 + 1) * 16 + 16 + 16 bytes
    const std::vector<bool> intel = module::JoinedHeads(Intel());
    CHECK(intel[8] && intel[64] && intel[128] && intel[256] && intel[896]);  // 896: 2560 + 1152 + 28800 + 32 = 32544
    CHECK(!intel[904] && !intel[960] && !intel[1024]);                       // 1024: 8 * 257 * 16 alone is above 32768
    CHECK(!intel[0] && !intel[4] && !intel[12] && !intel[100]);
    // NVIDIA's keys are read into the shared memory first when a head is narrower than 256. One token looks at 64 of them:
    // 128 * 20 + 64 * 2 * 4 + (head / 4 + 1) * 16 + 64 * (head / 4 + 1) * 16 + 16
    const std::vector<bool> nvidia = module::JoinedHeads(Nvidia());
    CHECK(nvidia[128] && nvidia[160]);                  // 160: 2560 + 512 + 656 + 41984 + 16 = 45728
    CHECK(!nvidia[176] && !nvidia[192] && !nvidia[248]);  // 176: 2560 + 512 + 720 + 46080 + 16 = 49888
    CHECK(nvidia[256] && nvidia[1024] && nvidia[1408]);
    CHECK(!nvidia[1472] && !nvidia[2048]);
    // The least a driver may give: 16384 bytes
    const std::vector<bool> least = module::JoinedHeads(module::CardLimits());
    CHECK(least[8] && least[64] && !least[512] && !least[1024]);
    for (const std::vector<bool>* const widths : {&intel, &nvidia, &least})
        for (size_t width = 0; width < widths->size(); ++width)
            if (width % 8 != 0) CHECK(!(*widths)[width]);

    // ---- Tables of more than a card takes as one: at most 2^32 - 1 bytes, the most its driver can say, and 1 GB on some
    constexpr uint64_t kFar = uint64_t{1} << 32;
    module::CardLimits widest;
    widest.table_bytes = kFar - 1;
    CHECK(!module::TableTooLarge(widest, kFar - 4) && module::TableTooLarge(widest, kFar));
    // The first table of a product too, here of 262144 rows of 4096
    CHECK(module::TableTooLarge(widest, uint64_t{262144} * 4096 * 4));
    // The smallest wide softmax of more than 65535 rows
    CHECK(module::TableTooLarge(widest, uint64_t{16385} * 65536 * 4));
    module::CardLimits narrow;
    narrow.table_bytes = uint64_t{1} << 30;
    CHECK(!module::TableTooLarge(narrow, narrow.table_bytes) && module::TableTooLarge(narrow, narrow.table_bytes + 4));

    // ---- What a card must share to be opened: the least a driver may say is too little
    module::CardLimits sharing;
    sharing.shared_bytes = 16384;
    CHECK(module::kLeastSharedBytes == 16640 && !module::SharesEnough(sharing));
    sharing.shared_bytes = 16639;
    CHECK(!module::SharesEnough(sharing));
    sharing.shared_bytes = 16640;
    CHECK(module::SharesEnough(sharing));

    // ---- What a softmax takes on the side: a sum for each 512 columns of a row, twice, above 16384 columns
    CheckSide(module::SideOfSoftMax(16384, 100), 0, 0, 0);
    CheckSide(module::SideOfSoftMax(16385, 100), 33 * 100 * 4, 33 * 100 * 4, 0);

    // ---- A product: computed in pieces when it has few tiles for the cores and 2048 numbers to add up
    CheckSide(module::SideOfProduct(Nvidia(), 2047, 64, 64, 1), 0, 0, 0);
    CheckSide(module::SideOfProduct(Nvidia(), 2048, 64, 31, 1), 0, 0, 0);
    // One tile for 6 cores: 6 pieces of 342 numbers, rounded to 512, leave none for the last ones; 4 pieces do
    CheckSide(module::SideOfProduct(Nvidia(), 2048, 64, 64, 2), 0, 0, 64 * 64 * 4 * 2 * 4);
    // 2 tiles of 128: 3 pieces of 683 numbers, rounded to 768, and the last one has 512
    CheckSide(module::SideOfProduct(Nvidia(), 2048, 128, 256, 1), 0, 0, 128 * 256 * 4 * 3);
    CheckSide(module::SideOfProduct(Nvidia(), 2048, 4096, 256, 1), 0, 0, 0);  // 64 tiles
    CheckSide(module::SideOfProduct(Intel(), 4096, 64, 64, 1), 0, 0, 0);      // its cores are not known
    // A table too large for one look is not cut this way
    CheckSide(module::SideOfProduct(Nvidia(), uint64_t{1} << 25, 32, 32, 1), 0, 0, 0);

    // ---- An attention in one piece: cut by its keys when it has fewer groups of rows than twice the cores
    // One token, 4 heads, 12 groups wanted: 3 pieces of 128 keys at least, of (64 + 2) * 4 bytes for each head
    CheckSide(module::SideOfAttention(Nvidia(), 64, 4, 4, 1, 384), 0, 0, 66 * 4 * 4 * 3);
    CheckSide(module::SideOfAttention(Nvidia(), 64, 4, 4, 1, 64), 0, 0, 0);
    // 8 heads for 4 key heads, one token: 2 rows of each at once, 12 / (1 * 4) = 3 pieces
    CheckSide(module::SideOfAttention(Nvidia(), 64, 8, 4, 1, 384), 0, 0, 66 * 4 * 8 * 3);
    // Many rows: nothing is cut, and the mask is looked through in blocks of 32 * 16 keys and 8 rows, 4 bytes each
    CheckSide(module::SideOfAttention(Nvidia(), 64, 8, 8, 512, 2048), 0, 4 * 4 * 64, 0);
    CheckSide(module::SideOfAttention(Nvidia(), 64, 8, 8, 512, 960), 0, 4 * 2 * 128, 0);  // below 1024 keys 4 rows at once
    CheckSide(module::SideOfAttention(Nvidia(), 64, 8, 8, 31, 2048), 0, 0, 0);

    // ---- The parts that are tried are enough: no other one takes more
    for (const module::CardLimits& limits : {Nvidia(), Intel(), Amd()})
        for (const uint64_t longest : {1, 5, 100, 512})
            for (const uint64_t most : {64, 1088, 8192})
                for (const uint64_t heads : {1, 2, 8}) {
                    const auto take = [&](uint64_t tokens, uint64_t keys) {
                        const module::SideBuffers by_steps =
                            module::Larger(module::SideOfProduct(limits, keys, 64, tokens, heads), module::SideOfSoftMax(keys, tokens * heads));
                        return module::Larger(module::SideOfAttention(limits, 64, heads, (heads + 1) / 2, tokens, keys), by_steps);
                    };
                    module::SideBuffers told;
                    for (const uint64_t tokens : module::TokensToTry(limits, longest))
                        for (const uint64_t keys : module::KeysToTry(limits, most, 64)) told = module::Larger(told, take(tokens, keys));
                    bool enough = true;
                    for (uint64_t tokens = 1; tokens <= longest; ++tokens)
                        for (uint64_t keys = 64; keys <= most; keys += 64) {
                            const module::SideBuffers needed = take(tokens, keys);
                            enough = enough && needed.x <= told.x && needed.y <= told.y && needed.split <= told.split;
                        }
                    CHECK_SAYING(enough, std::to_string(limits.maker) + ", parts of " + std::to_string(longest) + ", " + std::to_string(most) +
                                             " keys, " + std::to_string(heads) + " heads");
                }
}
