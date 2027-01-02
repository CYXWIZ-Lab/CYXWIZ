// What only the file for graphics cards has: the cards it lists, the memory it
// takes of them, and what it says when one fails.

#include "card_memory.h"
#include "card_steps.h"
#include "checks.h"
#include "driver.h"
#include "large_plan.h"
#include "model.h"
#include "plain_runtime.h"
#include "sample_plans.h"
#include "tests.h"
#include "words.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace module = cyxwiz::text_runtime;

void TestWhichCard(const ModuleFile& file) {
    const std::vector<SeenCard> seen = SeeCards();
    const cyxwiz_text_runtime_device device = Device(file, g_target.device);
    std::printf("known %u, kind %u, maker %04x, model %04x, PCI %04x:%02x:%02x.%x\n", device.known, device.kind, device.vendor_id, device.device_id,
                device.pci_domain, device.pci_bus, device.pci_device, device.pci_function);
    // Only of two with one name can it be uncertain which is which
    if (device.known == 0 && std::count_if(seen.begin(), seen.end(), [&](const SeenCard& card) { return card.name == device.name; }) > 1) {
        checks::NotTested("which hardware this card is: another one has its name");
        return;
    }
    if (!CHECK((device.known & CYXWIZ_TEXT_RUNTIME_KNOWS_UUID) != 0 && (device.known & CYXWIZ_TEXT_RUNTIME_KNOWS_NUMBERS) != 0)) return;
    const auto found = std::find_if(seen.begin(), seen.end(), [&](const SeenCard& card) {
        return std::equal(card.uuid.begin(), card.uuid.end(), std::begin(device.uuid), std::end(device.uuid));
    });
    if (!CHECK(found != seen.end())) return;
    CHECK_SAYING(found->name == device.name, found->name + " and " + device.name);
    CHECK(found->kind == device.kind && found->vendor_id == device.vendor_id && found->device_id == device.device_id);
    CHECK(((device.known & CYXWIZ_TEXT_RUNTIME_KNOWS_LUID) != 0) == !found->luid.empty());
    if (!found->luid.empty()) CHECK(std::equal(found->luid.begin(), found->luid.end(), std::begin(device.luid), std::end(device.luid)));
    CHECK(((device.known & CYXWIZ_TEXT_RUNTIME_KNOWS_PCI) != 0) == !found->pci.empty());
    const uint32_t pci[4] = {device.pci_domain, device.pci_bus, device.pci_device, device.pci_function};
    if (!found->pci.empty()) CHECK(std::equal(found->pci.begin(), found->pci.end(), std::begin(pci), std::end(pci)));
    // A card's memory is the one large piece of its own; built in, it is no more than there is of both kinds
    if (device.kind == CYXWIZ_TEXT_RUNTIME_KIND_CARD)
        CHECK(device.memory_bytes == found->own_memory);
    else
        CHECK(device.memory_bytes <= found->shared_memory);
    CHECK(device.free_bytes > 0 && device.free_bytes <= device.memory_bytes);
    // No other number is the same card
    for (uint32_t other = 0; other < file.device_count(); ++other)
        if (other != g_target.device) CHECK(std::memcmp(Device(file, other).uuid, device.uuid, sizeof(device.uuid)) != 0);
}

void TestCardMemory(const ModuleFile& file) {
    bool told = false;
    Used(file, told);
    if (!told) {
        checks::NotTested("the memory taken of this card: its driver does not tell");
        return;
    }
    const auto options = Options(2000, 256);
    const auto read = [](Model& model) {
        std::vector<float> scores;
        CHECK(model.Next(std::vector<int64_t>(600, 1), 0, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
        for (uint64_t at = 600; at < 640; ++at) CHECK(model.Next({2}, at, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
    };
    // What the driver of a card that is built in adds for itself once the first long texts are described to it, asked by nobody:
    // 147 KB at most, measured on one of Intel's; without first jobs of many pieces it was 786 KB. A card of its own added nothing
    const uint64_t drivers_own = Device(file, g_target.device).kind == CYXWIZ_TEXT_RUNTIME_KIND_BUILT_IN ? 256 * 1024 : 0;
    bool first = true;  // not compared: what the driver keeps for a card in use comes with it
    for (const int width : {256, 256, 512}) {
        const std::string plan = LargePlan(6, width, 4000);
        const Weights weights = FillWeights(module::ReadPlan(plan), 4, {}, {0.0, 0.05});
        cyxwiz_text_runtime_sizes sizes = {};
        CHECK(Sizes(file, plan, options, sizes).status == CYXWIZ_TEXT_RUNTIME_OK);
        const uint64_t before = Settled(file, told);
        const double process_before = Megabytes(ProcessBytes());
        {
            Model model(file);
            if (!CHECK(model.Start(plan, weights, options))) return;
            const uint64_t ready = Used(file, told) - before;
            const double process_ready = Megabytes(ProcessBytes()) - process_before;
            const uint64_t times = driver::Taken().times;
            read(model);
            if (driver::Stands()) CHECK(driver::Taken().times == times);
            const uint64_t taken = Used(file, told) - before;
            const double process_taken = Megabytes(ProcessBytes()) - process_before;
            // Nothing of the card's is taken by a text, neither by the module nor by the library inside
            if (!first)
                CHECK_SAYING(taken <= ready + drivers_own,
                             std::to_string(taken) + " bytes after reading, and " + std::to_string(ready) + " when ready");
            std::printf("told %.2f MB (weights %.2f, cache %.2f, working space %.2f); the driver says %.2f when ready, %.2f after reading\n",
                        Megabytes(All(sizes)), Megabytes(sizes.weights_bytes), Megabytes(sizes.cache_bytes), Megabytes(sizes.working_bytes),
                        Megabytes(ready), Megabytes(taken));
            if (!first)
                CHECK_SAYING(std::abs(static_cast<double>(taken) - static_cast<double>(All(sizes))) <= 0.1 * static_cast<double>(All(sizes)),
                             std::to_string(taken) + " bytes taken, " + std::to_string(All(sizes)) + " told");
            const cyxwiz_text_runtime_facts facts = model.Facts();
            CHECK(facts.weights_bytes + facts.cache_bytes + facts.working_bytes == All(sizes));
            CHECK(facts.allocations == 0);
            CHECK(std::abs(static_cast<double>(facts.computer_bytes) - static_cast<double>(sizes.computer_bytes)) <=
                  0.1 * static_cast<double>(sizes.computer_bytes));
            std::printf("beside it %.2f MB in the computer's memory, %.2f told; the process took %.2f when ready, %.2f after reading\n",
                        Megabytes(facts.computer_bytes), Megabytes(sizes.computer_bytes), process_ready, process_taken);
        }
        const uint64_t after = Used(file, told);
        const uint64_t later = Settled(file, told);
        std::printf("closed: %.2f MB more than before, and %.2f after the card's next work\n", Megabytes(after) - Megabytes(before),
                    Megabytes(later) - Megabytes(before));
        if (!first) CHECK_SAYING(later <= before + (uint64_t{1} << 20), std::to_string(later) + " bytes, and " + std::to_string(before) + " before");
        first = false;
    }

    // Opened and closed twenty times more
    const std::string plan = LargePlan(4, 256, 4000);
    const Weights weights = FillWeights(module::ReadPlan(plan), 4, {}, {0.0, 0.1});
    std::vector<uint64_t> after;
    for (int time = 0; time < 21; ++time) {
        {
            Model model(file);
            if (!CHECK(model.Start(plan, weights, options))) return;
            read(model);
        }
        after.push_back(Used(file, told));
    }
    const uint64_t most = *std::max_element(after.begin() + 1, after.end());
    std::printf("20 times more: the card at %llu bytes after the first and at most %llu later\n", static_cast<unsigned long long>(after.front()),
                static_cast<unsigned long long>(most));
    CHECK(most <= after.front());
}

void TestCardTooSmall(const ModuleFile& file) {
    bool told = false;
    const uint64_t before = Used(file, told);
    const cyxwiz_text_runtime_device device = Device(file, g_target.device);
    const auto refused = [&](const std::string& plan, const char* what) {
        cyxwiz_text_runtime_sizes sizes = {};
        const Said counted = Sizes(file, plan, Options(64, 32), sizes);
        CHECK_SAYING(counted.status == CYXWIZ_TEXT_RUNTIME_OK, counted.words);  // its bytes are told all the same
        Model model(file);
        const Said said = model.Create(plan, Options(64, 32));
        CHECK(said.status == CYXWIZ_TEXT_RUNTIME_FAILED && model.Raw() == nullptr);
        CHECK_SAYING(Has(said.words, "needs " + module::BytesText(All(sizes)) + " of memory") &&
                         Has(said.words, std::string(device.name) + " has " + module::BytesText(device.memory_bytes)) &&
                         Has(said.words, " of it free now"),
                     said.words);
        std::printf("%s: %s\n", what, said.words.c_str());
        if (told) CHECK(Used(file, told) == before);
        return All(sizes);
    };
    // A layer of this width is 576 MB
    const auto layers = static_cast<int>(device.memory_bytes / (uint64_t{576} << 20)) + 2;
    CHECK(refused(LargePlan(layers, 4096, 50), "larger than the card") > device.memory_bytes);
    // Between what is free and what there is: 36 MB a layer
    const uint64_t between = device.free_bytes + (device.memory_bytes - device.free_bytes) / 2;
    const uint64_t layer = uint64_t{36} << 20;
    if (device.memory_bytes - device.free_bytes > 8 * layer)
        CHECK(refused(LargePlan(static_cast<int>(between / layer), 1024, 50), "larger than what is free") < device.memory_bytes);
    else
        checks::NotTested("a model that the card would have room for if no other program used it: almost all of it is free");
    // And the card is as good as before
    Model model(file);
    CHECK(model.Start(kSmallPlan, FillWeights(module::ReadPlan(kSmallPlan), 1, {}), Options(8)));
}

void TestFullCard(const ModuleFile& file) {
    if (!driver::Stands()) {
        checks::NotTested("a card of whose memory nothing is free (tested on Windows)");
        return;
    }
    driver::FillCards(true);
    // 0 says that a driver does not tell; this one does
    CHECK(Device(file, g_target.device).free_bytes == 1);
    const driver::Memory before = driver::Taken();
    Model model(file);
    const Said said = model.Create(kSmallPlan, Options(8));
    CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_FAILED && Has(said.words, ", 0 bytes of it free now."), said.words);
    CHECK(driver::Taken().times == before.times);
    std::printf("%s\n", said.words.c_str());
    driver::FillCards(false);
    CHECK(model.Create(kSmallPlan, Options(8)).status == CYXWIZ_TEXT_RUNTIME_OK);
}

namespace {

// One attention between a table of tokens and the scores.
std::string OneAttention(int width, int heads, int key_heads, bool slopes) {
    const int head = width / heads;
    const std::string w = std::to_string(width);
    const std::string keys = std::to_string(head * key_heads);
    std::string slope_words;
    for (int i = 0; slopes && i < heads; ++i) slope_words += (i == 0 ? ", distance slopes " : " ") + std::string("0.0009765625");
    return "text plan 1: vocabulary 7, scores v2 of 7, longest text any, caches 1\nv0 [" + w + "] = tokens t, 7 rows\nv1 [" + w +
           "] = attention(v0) cache 0, heads " + std::to_string(heads) + ", key heads " + std::to_string(key_heads) + ", head width " +
           std::to_string(head) + ", scale 0.125, q a, k b, v c, out d" + slope_words + "\nv2 [7] = linear(v1) t\nweight a [" + w + ", " + w +
           "]\nweight b [" + keys + ", " + w + "]\nweight c [" + keys + ", " + w + "]\nweight d [" + w + ", " + w + "]\nweight t [7, " + w + "]\n";
}

// Four attentions one behind the other, of which the third is unlike those before it and takes the most on the side.
std::string UnlikeAttentions() {
    const auto line = [](int number, const char* heads, const char* of) {
        const std::string n = std::to_string(number);
        return "v" + n + " [128] = attention(v" + std::to_string(number - 1) + ") cache " + std::to_string(number - 1) + ", " + heads +
               ", scale 0.125, q a, k b" + of + ", v c" + of + ", out d\n";
    };
    const char* const two = "heads 2, key heads 1, head width 64";
    return "text plan 1: vocabulary 7, scores v5 of 7, longest text any, caches 4\nv0 [128] = tokens t, 7 rows\n" + line(1, two, "2") +
           line(2, two, "2") + line(3, "heads 1, key heads 1, head width 128", "1") + line(4, two, "2") +
           "v5 [7] = linear(v4) t\nweight a [128, 128]\nweight b1 [128, 128]\nweight b2 [64, 128]\nweight c1 [128, 128]\n"
           "weight c2 [64, 128]\nweight d [128, 128]\nweight t [7, 128]\n";
}

std::vector<int64_t> SomeText(size_t count) {
    std::vector<int64_t> text(count);
    for (size_t i = 0; i < count; ++i) text[i] = static_cast<int64_t>((i * i + 3 * i) % 7);
    return text;
}

}  // namespace

void TestAllTakenWhenReady(const ModuleFile& file) {
    if (!driver::Stands()) {
        checks::NotTested("each piece of a card's memory that is taken (counted on Windows)");
        return;
    }
    const struct {
        const char* what;
        std::string plan;
        cyxwiz_text_runtime_options options;
    } samples[] = {{"heads that share keys", LargePlan(2, 128, 300), Options(2048, 512)},
                   {"one wide head", OneAttention(128, 1, 1, false), Options(1100, 300)},
                   {"four heads", OneAttention(256, 4, 1, false), Options(4096, 512)},
                   {"attentions that are unlike", UnlikeAttentions(), Options(1100, 300)},
                   {"step by step", OneAttention(128, 2, 1, true), Options(4096, 256)},
                   {"step by step, many keys", OneAttention(16, 1, 1, true), Options(17000, 64)},
                   {"wide maps", OneAttention(2048, 16, 16, false), Options(200, 200)}};
    for (const auto& sample : samples) {
        const module::Plan plan = module::ReadPlan(sample.plan);
        const Weights weights = FillWeights(plan, 4, {}, {0.0, 0.05});
        cyxwiz_text_runtime_sizes sizes = {};
        const Said counted = Sizes(file, sample.plan, sample.options, sizes);
        CHECK_SAYING(counted.status == CYXWIZ_TEXT_RUNTIME_OK, counted.words);
        const driver::Memory before = driver::Taken();
        Model model(file);
        if (!CHECK(model.Start(sample.plan, weights, sample.options))) continue;
        const driver::Memory ready = driver::Taken();
        const uint64_t taken = ready.tables - before.tables;
        std::printf("%s: %llu bytes of the card's memory told, %llu taken when ready\n", sample.what, static_cast<unsigned long long>(All(sizes)),
                    static_cast<unsigned long long>(taken));
        // A driver gives a buffer a little more than was asked
        CHECK(taken <= All(sizes) + 8 * 1024 && taken + All(sizes) / 50 + 1024 >= All(sizes));

        // Parts of many lengths, at many places of the cache: none makes anybody take more
        const uint64_t positions = sample.options.positions;
        const std::vector<int64_t> text = SomeText(static_cast<size_t>(positions));
        std::vector<float> scores;
        CHECK(model.Next(text, 0, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
        // Each place is before the last one: what is held reaches there
        std::vector<uint64_t> ends = {positions, positions - 70, 4096, 2112, 2048, 1100, 1024, 960, 512, 256, 130, 64, 20};
        std::sort(ends.rbegin(), ends.rend());
        uint64_t took = 0;
        std::string which;
        for (const uint64_t end : ends)
            for (const uint64_t tokens : {1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 20, 28, 31, 32, 33, 63, 64, 65, 96, 128, 129, 192, 256, 300, 511, 512}) {
                if (end > positions || tokens > end || tokens > sample.options.longest_part) continue;
                const std::vector<int64_t> part(text.begin(), text.begin() + static_cast<std::ptrdiff_t>(tokens));
                const uint64_t times = driver::Taken().times;
                const Said said = model.Next(part, end - tokens, scores);
                CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, said.words);
                if (driver::Taken().times == times) continue;
                ++took;
                which += ", " + std::to_string(tokens) + " up to position " + std::to_string(end);
            }
        CHECK_SAYING(took == 0 && driver::Taken().times == ready.times, "more was taken by a whole text, or by parts of these tokens" + which);
    }
}

void TestWideHeads(const ModuleFile& file) {
    const std::vector<SeenCard> seen = SeeCards();
    const std::string name = Device(file, g_target.device).name;
    const auto card = std::find_if(seen.begin(), seen.end(), [&](const SeenCard& one) { return one.name == name; });
    if (!CHECK(card != seen.end())) return;
    // How long a part is when it is left open says how the attention is computed: in one piece, or step by step
    const auto in_one_piece = [&](int width) {
        Model model(file);
        const Said said = model.Create(OneAttention(width, 1, 1, false), Options(1100));
        CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, said.words);
        return model.Raw() != nullptr && model.Facts().longest_part == 512;
    };
    int widest = 0;
    int too_wide = 0;    // the first one above it
    int between = 0;     // the last one below it that does not fit all the same
    std::vector<int> not_joined;
    for (int width = 64; width <= 4096; width += width < 320 ? 8 : 64) {
        if (!in_one_piece(width)) {
            not_joined.push_back(width);
            if (too_wide == 0) too_wide = width;
            continue;
        }
        if (too_wide != 0) between = not_joined.back();
        widest = width;
        too_wide = 0;
        // Four queries are the least a group shares. One that cannot fit is not computed: nobody knows what the card would do
        if (!CHECK_SAYING(uint64_t{4} * static_cast<uint64_t>(width / 4 + 1) * 16 <= card->shared_by_a_group, std::to_string(width))) return;
    }
    std::string words;
    for (const int width : not_joined) words += width < widest ? " " + std::to_string(width) : "";
    std::printf("the card's groups share %llu bytes; of the heads tried, 64 to 4096 wide, these are computed step by step:%s and from %d on\n",
                static_cast<unsigned long long>(card->shared_by_a_group), words.c_str(), too_wide);
    if (!CHECK(widest >= 64 && too_wide > 0)) return;
    for (const int width : {widest, too_wide, between}) {
        if (width == 0) continue;
        const std::string text_plan = OneAttention(width, 1, 1, false);
        const module::Plan plan = module::ReadPlan(text_plan);
        // Tokens far apart, so that the scores are large and each sees few of the others
        const Weights weights = FillWeights(plan, 4, {{"t", {0.0, 0.5}}}, {0.0, 1.0 / std::sqrt(width)});
        const std::vector<int64_t> text = SomeText(1060);
        const std::vector<std::vector<double>> wanted = PlainScores(plan, weights, text);
        Model model(file);
        if (!CHECK(model.Start(text_plan, weights, Options(1100, 64)))) continue;
        double farthest = 0.0;
        const auto read = [&](size_t at, size_t tokens) {
            std::vector<float> scores;
            const auto from = text.begin() + static_cast<std::ptrdiff_t>(at);
            const Said said = model.Next({from, from + static_cast<std::ptrdiff_t>(tokens)}, at, scores);
            CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, said.words);
            farthest = (std::max)(farthest, Farthest(scores, wanted[at + tokens - 1]));
        };
        // Parts of every kind the library cuts in its own way, before and after the first 1024 keys
        size_t at = 0;
        for (const size_t tokens : {1, 2, 3, 4, 8, 20, 64, 800, 64, 40, 1, 2, 4, 8, 20, 1}) {
            read(at, tokens);
            at += tokens;
        }
        const auto [least, most] = std::minmax_element(wanted.back().begin(), wanted.back().end());
        std::printf("head width %d, %s: farthest score %.1e, of scores from %.1f to %.1f\n", width, width == widest ? "in one piece" : "step by step",
                    farthest, *least, *most);
        CHECK(farthest <= kClose);
    }
}

void TestClearIsShort(const ModuleFile& file) {
    const std::string plan = LargePlan(32, 128, 50);
    Model model(file);
    if (!CHECK(model.Start(plan, FillWeights(module::ReadPlan(plan), 4, {}, {0.0, 0.1}), Options(2048, 256)))) return;
    const uint64_t cache = model.Facts().cache_bytes;
    for (const size_t tokens : {20, 2048}) {
        double least = HUGE_VAL;
        uint64_t jobs = 0;
        std::vector<float> scores;
        for (int time = 0; time < 5; ++time) {
            CHECK(model.Next(SomeText(tokens), 0, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
            const uint64_t before = driver::Jobs();
            const auto start = std::chrono::steady_clock::now();
            model.Clear();
            least = (std::min)(least, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            jobs = driver::Jobs() - before;
            CHECK(model.Held() == 0);
        }
        std::printf("%zu positions of 32 layers dropped (a cache of %.0f MB): %llu jobs for the card, %.2f ms\n", tokens, Megabytes(cache),
                    static_cast<unsigned long long>(jobs), least);
        // The card is waited for once, not once for the keys and once for the values of each layer
        if (driver::Stands()) CHECK_SAYING(jobs <= 1, std::to_string(jobs));
    }
}

void TestLongParts(const ModuleFile& file) {
    // A card takes 65535 groups of work at a time. With a row for each group the library ends the program when a part has
    // more, so such a part is refused
    const std::string attention = "cache 0, heads 1, key heads 1, head width 8, scale 0.35, q a, k a, v a, out a\n";
    const std::string weights_read = "weight a [8, 8]\nweight t [7, 8]\n";
    const std::string head = "longest text any, caches 1\nv0 [8] = tokens t, 7 rows\n";
    const std::string with_norm = "text plan 1: vocabulary 7, scores v3 of 7, " + head + "v1 [8] = rms norm(v0) eps 9.99999975e-06\n" +
                                  "v2 [8] = attention(v1) " + attention + "v3 [7] = linear(v2) t\n" + weights_read;
    cyxwiz_text_runtime_sizes sizes = {};
    Said said = Sizes(file, with_norm, Options(70000, 65536), sizes);
    CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_REFUSED && Has(said.words, "operation 1 (line 3) has more rows, tokens or heads than "),
                 said.words);
    said = Sizes(file, with_norm, Options(70000, 65535), sizes);
    CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, said.words);

    // Without one each group computes more than a row, and a part of any length gives what short ones give
    const std::string plan = "text plan 1: vocabulary 7, scores v2 of 7, " + head + "v1 [8] = attention(v0) " + attention +
                             "v2 [7] = linear(v1) t\n" + weights_read;
    const Weights weights = FillWeights(module::ReadPlan(plan), 4, {}, {0.0, 0.5});
    std::vector<int64_t> text(70000);
    for (size_t i = 0; i < text.size(); ++i) text[i] = i < 65535 ? 1 : 2 + static_cast<int64_t>(i % 5);
    std::vector<float> wanted;
    for (const uint64_t part : {512, 70000}) {
        Model model(file);
        if (!CHECK(model.Start(plan, weights, Options(70000, part)))) return;
        std::vector<float> scores;
        said = model.Next(text, 0, scores);
        CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, said.words);
        if (wanted.empty()) wanted = scores;
        CHECK(Farthest(scores, {wanted.begin(), wanted.end()}) <= kClose);
    }
}

void TestCardsInTurn(const ModuleFile& file) {
    const uint32_t count = file.device_count();
    // Two on every card, all open at the same time and read in turn
    const module::Plan plan = module::ReadPlan(kFullPlan);
    const std::vector<int64_t> text = {1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5};
    struct Opened {
        std::unique_ptr<Model> model;
        std::vector<std::vector<double>> wanted;
    };
    std::vector<Opened> opened;
    for (uint32_t i = 0; i < 2 * count; ++i) {
        const Weights weights = FillWeights(plan, 20 + i, {}, {0.0, 0.5});
        auto options = Options(16, 3);
        options.device = i % count;
        opened.push_back({std::make_unique<Model>(file), PlainScores(plan, weights, text)});
        CHECK(opened.back().model->Start(kFullPlan, weights, options));
        CHECK(opened.back().model->Facts().device == options.device);
    }
    const auto read = [&](const Opened& one, size_t at, size_t tokens) {
        std::vector<float> scores;
        const Said said = one.model->Next({text.begin() + static_cast<std::ptrdiff_t>(at), text.begin() + static_cast<std::ptrdiff_t>(at + tokens)},
                                          at, scores);
        CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, said.words);
        CHECK(Farthest(scores, one.wanted[at + tokens - 1]) <= kClose);
    };
    for (const Opened& one : opened) read(one, 0, 7);
    for (size_t at = 7; at < text.size(); ++at)
        for (const Opened& one : opened) read(one, at, 1);
    // One is closed, the others go on
    opened.erase(opened.begin());
    for (const Opened& one : opened) read(one, 4, 5);
    std::printf("%u cards, two models on each\n", count);
}
