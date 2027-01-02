#include "checks.h"
#include "model.h"
#include "plan.h"
#include "sample_plans.h"
#include "tests.h"
#include "words.h"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace module = cyxwiz::text_runtime;

bool Has(const std::string& text, const char* words) { return text.find(words) != std::string::npos; }

// A structure of the interface at the end of which other memory of the caller's lies.
template <typename Structure>
struct Cut {
    explicit Cut(uint64_t bytes) : memory(sizeof(Structure) + 64, static_cast<unsigned char>(0xAB)) {
        std::memcpy(memory.data(), &bytes, sizeof(bytes));
    }
    Structure* Get() { return reinterpret_cast<Structure*>(memory.data()); }
    // Nothing from `bytes` on was written.
    bool Untouched(uint64_t bytes) const {
        for (size_t i = static_cast<size_t>(bytes); i < memory.size(); ++i)
            if (memory[i] != 0xAB) return false;
        return true;
    }
    std::vector<unsigned char> memory;
};

}  // namespace

void TestAbiAndInfo(const ModuleFile& file, const std::string& part, const std::string& level) {
    CHECK(file.abi() == CYXWIZ_TEXT_RUNTIME_ABI);
    CHECK(file.abi() == 1);

    CHECK(file.info_get(nullptr) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    for (const uint64_t bytes : {uint64_t{0}, uint64_t{7}}) {
        Cut<cyxwiz_text_runtime_info> small(bytes);
        CHECK(file.info_get(small.Get()) == CYXWIZ_TEXT_RUNTIME_REFUSED);
        CHECK(small.Untouched(8));
    }
    // Every size a caller may have been compiled with: only fields that fit whole are written
    for (uint64_t bytes = 8; bytes <= sizeof(cyxwiz_text_runtime_info); ++bytes) {
        Cut<cyxwiz_text_runtime_info> cut(bytes);
        CHECK(file.info_get(cut.Get()) == CYXWIZ_TEXT_RUNTIME_OK);
        CHECK_SAYING(cut.Untouched(bytes), std::to_string(bytes) + " bytes");
        CHECK(cut.Get()->struct_bytes == bytes);
        const bool whole = bytes >= offsetof(cyxwiz_text_runtime_info, level);
        CHECK((std::strncmp(cut.Get()->part, part.c_str(), part.size() + 1) == 0) == whole);
    }
    // A caller of a later version, with more fields than this file knows
    Cut<cyxwiz_text_runtime_info> later(sizeof(cyxwiz_text_runtime_info) + 32);
    CHECK(file.info_get(later.Get()) == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(later.Untouched(sizeof(cyxwiz_text_runtime_info)));

    cyxwiz_text_runtime_info info = {};
    info.struct_bytes = sizeof(info);
    info.reserved = 77;
    CHECK(file.info_get(&info) == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(std::string(info.part) == part);
    CHECK(std::string(info.level) == level);
    CHECK(info.rank >= 1);
    CHECK(info.usable <= 1);
    CHECK((info.why_not[0] == '\0') == (info.usable == 1));
    CHECK(info.plan_version == 1);
    CHECK(info.reserved == 0);
    CHECK(Has(info.library, "ggml "));
    std::printf("%s, level '%s': rank %u, usable %u, '%s', %s\n", info.part, info.level, info.rank, info.usable, info.why_not, info.library);
}

void TestRanks() {
    uint32_t last = 0;
    bool usable = true;
    for (const char* level : {"x64", "haswell", "skylakex"}) {
        std::string why;
        const auto file = ModuleFile::Load(level, why);
        if (file == nullptr) continue;  // a build for another kind of processor has other files
        cyxwiz_text_runtime_info info = {};
        info.struct_bytes = sizeof(info);
        CHECK(file->info_get(&info) == CYXWIZ_TEXT_RUNTIME_OK);
        CHECK(info.rank > last);
        last = info.rank;
        // Each level needs what the one before it needs, and more
        CHECK(usable || info.usable == 0);
        usable = info.usable == 1;
        if (std::string(level) == "x64") CHECK(info.usable == 1);
        if (info.usable == 0) CHECK(Has(info.why_not, "this processor has no "));
    }
}

void TestNotUsable(const ModuleFile& file) {
    char words[256] = {};
    const auto refused = [&](int status) {
        const std::string said = words;
        words[0] = '\0';
        return CHECK(status == CYXWIZ_TEXT_RUNTIME_REFUSED) &&
               CHECK_SAYING(Has(said, "is not for this computer") && Has(said, "this processor has no "), said);
    };
    CHECK(file.device_count() == 0);
    cyxwiz_text_runtime_device device = {};
    device.struct_bytes = sizeof(device);
    refused(file.device_get(0, &device, words, sizeof(words)));
    const cyxwiz_text_runtime_options options = Options(4);
    cyxwiz_text_runtime_sizes sizes = {};
    sizes.struct_bytes = sizeof(sizes);
    refused(file.sizes_get(kSmallPlan.data(), kSmallPlan.size(), &options, &sizes, words, sizeof(words)));
    CHECK(sizes.weights_bytes == 0 && sizes.cache_bytes == 0 && sizes.working_bytes == 0);
    auto* runtime = reinterpret_cast<cyxwiz_text_runtime*>(&sizes);
    refused(file.create(kSmallPlan.data(), kSmallPlan.size(), &options, &runtime, words, sizeof(words)));
    CHECK(runtime == nullptr);
    const uint64_t shape[2] = {4, 0};
    const float numbers[4] = {};
    refused(file.weight(nullptr, "g", shape, 1, 0, numbers, sizeof(numbers), words, sizeof(words)));
    refused(file.ready(nullptr, words, sizeof(words)));
    const int64_t token = 0;
    float scores[5] = {};
    refused(file.next(nullptr, &token, 1, 0, scores, 5, nullptr, nullptr, words, sizeof(words)));
    cyxwiz_text_runtime_facts facts = {};
    facts.struct_bytes = sizeof(facts);
    CHECK(file.facts_get(nullptr, &facts) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(file.held(nullptr) == 0);
    file.clear(nullptr);
    file.set_log(nullptr, nullptr);
    file.destroy(nullptr);
    // Without a place for words
    CHECK(file.ready(nullptr, nullptr, 0) == CYXWIZ_TEXT_RUNTIME_REFUSED);
}

void TestInterface(const ModuleFile& file) {
    char words[256] = {};
    const uint32_t count = file.device_count();
    CHECK(g_target.card ? count > g_target.device : count == 1);
    CHECK(file.device_count() == count);
    cyxwiz_text_runtime_device device = {};
    device.struct_bytes = sizeof(device);
    CHECK(file.device_get(g_target.device, &device, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(words[0] == '\0');
    CHECK(device.name[0] != '\0' && std::memchr(device.name, 0, sizeof(device.name)) != nullptr);
    CHECK(device.memory_bytes > (uint64_t{1} << 28));
    CHECK(g_target.card ? device.free_bytes <= device.memory_bytes : device.free_bytes < device.memory_bytes);
    if (!g_target.card) {
        // Nothing of a graphics card's is said of the processor, and the places for it are written
        std::memset(&device.known, 0xAB, sizeof(device) - offsetof(cyxwiz_text_runtime_device, known));
        CHECK(file.device_get(0, &device, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_OK);
        const std::vector<unsigned char> nothing(sizeof(device) - offsetof(cyxwiz_text_runtime_device, known), static_cast<unsigned char>(0));
        CHECK(std::memcmp(&device.known, nothing.data(), nothing.size()) == 0);
    }
    std::printf("device '%s', %llu bytes, %llu free\n", device.name, static_cast<unsigned long long>(device.memory_bytes),
                static_cast<unsigned long long>(device.free_bytes));
    for (const uint32_t wrong : {count, UINT32_MAX}) {
        CHECK(file.device_get(wrong, &device, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
        CHECK_SAYING(Has(words, g_target.card ? ("no graphics card " + std::to_string(wrong)).c_str() : "no such device"), words);
    }
    CHECK(file.device_get(g_target.device, nullptr, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    for (uint64_t bytes = 8; bytes <= sizeof(device); bytes += 4) {
        Cut<cyxwiz_text_runtime_device> cut(bytes);
        CHECK(file.device_get(g_target.device, cut.Get(), nullptr, 0) == CYXWIZ_TEXT_RUNTIME_OK);
        CHECK(cut.Untouched(bytes));
        // All the fields that fit whole are the ones a caller with the whole structure gets
        if (bytes >= offsetof(cyxwiz_text_runtime_device, free_bytes))
            CHECK(std::string(cut.Get()->name) == device.name && cut.Get()->memory_bytes == device.memory_bytes);
    }
    // A caller of a later version
    Cut<cyxwiz_text_runtime_device> later_device(sizeof(device) + 32);
    CHECK(file.device_get(g_target.device, later_device.Get(), nullptr, 0) == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(later_device.Untouched(sizeof(device)));

    // Null pointers everywhere
    const cyxwiz_text_runtime_options options = Options(8);
    cyxwiz_text_runtime_sizes sizes = {};
    sizes.struct_bytes = sizeof(sizes);
    cyxwiz_text_runtime* runtime = nullptr;
    const char* const plan = kSmallPlan.data();
    const uint64_t bytes = kSmallPlan.size();
    CHECK(file.sizes_get(nullptr, bytes, &options, &sizes, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(Has(words, "No plan"));
    CHECK(file.sizes_get(plan, bytes, nullptr, &sizes, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(Has(words, "No options"));
    CHECK(file.sizes_get(plan, bytes, &options, nullptr, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(Has(words, "sizes"));
    CHECK(file.sizes_get(plan, 0, &options, &sizes, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(Has(words, "empty"));
    CHECK(file.create(nullptr, bytes, &options, &runtime, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(file.create(plan, bytes, nullptr, &runtime, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(file.create(plan, bytes, &options, nullptr, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(Has(words, "no place for the runtime"));
    CHECK(file.create(plan, bytes, &options, &runtime, nullptr, 0) == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(runtime != nullptr);
    cyxwiz_text_runtime* const made = runtime;
    CHECK(file.create(plan, bytes - 1, &options, &runtime, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(runtime == nullptr);
    runtime = made;

    const uint64_t shape[2] = {5, 4};
    const std::vector<float> numbers(20, 0.5f);
    CHECK(file.weight(nullptr, "tok", shape, 2, 0, numbers.data(), 80, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(file.weight(runtime, nullptr, shape, 2, 0, numbers.data(), 80, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(Has(words, "no name"));
    CHECK(file.weight(runtime, "tok", nullptr, 2, 0, numbers.data(), 80, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(Has(words, "no shape"));
    CHECK(file.weight(runtime, "tok", shape, 2, 0, nullptr, 80, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(Has(words, "without its numbers"));
    CHECK(file.weight(runtime, "tok", shape, 2, 0, numbers.data(), 80, nullptr, 0) == CYXWIZ_TEXT_RUNTIME_OK);
    const uint64_t gain[1] = {4};
    CHECK(file.weight(runtime, "g", gain, 1, 0, numbers.data(), 16, nullptr, 0) == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(file.ready(nullptr, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(file.ready(runtime, nullptr, 0) == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(file.ready(runtime, nullptr, 0) == CYXWIZ_TEXT_RUNTIME_OK);  // once more changes nothing

    const int64_t tokens[2] = {1, 2};
    float scores[5] = {};
    CHECK(file.next(nullptr, tokens, 2, 0, scores, 5, nullptr, nullptr, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(file.next(runtime, nullptr, 2, 0, scores, 5, nullptr, nullptr, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(Has(words, "No token"));
    CHECK(file.next(runtime, tokens, 2, 0, nullptr, 5, nullptr, nullptr, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(Has(words, "place for the scores"));
    CHECK(file.next(runtime, tokens, 2, 0, scores, 5, nullptr, nullptr, nullptr, 0) == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(file.held(runtime) == 2);
    CHECK(file.held(nullptr) == 0);

    cyxwiz_text_runtime_facts facts = {};
    facts.struct_bytes = sizeof(facts);
    CHECK(file.facts_get(nullptr, &facts) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(file.facts_get(runtime, nullptr) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    for (uint64_t cut_bytes = 8; cut_bytes <= sizeof(facts); cut_bytes += 4) {
        Cut<cyxwiz_text_runtime_facts> cut(cut_bytes);
        CHECK(file.facts_get(runtime, cut.Get()) == CYXWIZ_TEXT_RUNTIME_OK);
        CHECK(cut.Untouched(cut_bytes));
    }
    CHECK(file.facts_get(runtime, &facts) == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(facts.positions == 8 && facts.held == 2 && facts.vocabulary == 5 && facts.score_width == 5);
    CHECK(facts.longest_part == 8 && facts.threads == (g_target.card ? 0u : 2u) && facts.device == g_target.device && facts.jobs == 1);
    CHECK((facts.computer_bytes != 0) == g_target.card);
    Cut<cyxwiz_text_runtime_facts> later_facts(sizeof(facts) + 32);
    CHECK(file.facts_get(runtime, later_facts.Get()) == CYXWIZ_TEXT_RUNTIME_OK && later_facts.Untouched(sizeof(facts)));
    for (uint64_t cut_bytes = 8; cut_bytes <= sizeof(sizes); cut_bytes += 4) {
        Cut<cyxwiz_text_runtime_sizes> cut(cut_bytes);
        CHECK(file.sizes_get(plan, bytes, &options, cut.Get(), nullptr, 0) == CYXWIZ_TEXT_RUNTIME_OK);
        CHECK(cut.Untouched(cut_bytes));
    }
    Cut<cyxwiz_text_runtime_sizes> later_sizes(sizeof(sizes) + 32);
    CHECK(file.sizes_get(plan, bytes, &options, later_sizes.Get(), nullptr, 0) == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(later_sizes.Untouched(sizeof(sizes)) && (later_sizes.Get()->computer_bytes != 0) == g_target.card);
    file.clear(nullptr);
    file.clear(runtime);
    CHECK(file.held(runtime) == 0);
    file.destroy(runtime);
    file.destroy(nullptr);

    // The log: told what is made, by the module, and silent once it is taken away
    struct Heard {
        int count = 0;
        int errors = 0;
    } heard;
    const auto hear = [](int level, const char* text, void* user) {
        auto* const to = static_cast<Heard*>(user);
        ++to->count;
        if (level >= 3 || text == nullptr) ++to->errors;
    };
    file.set_log(hear, &heard);
    {
        Model model(file);
        CHECK(model.Create(kSmallPlan, options).status == CYXWIZ_TEXT_RUNTIME_OK);
    }
    CHECK(heard.count >= 1 && heard.errors == 0);
    file.set_log(nullptr, nullptr);
    const int before = heard.count;
    {
        Model model(file);
        CHECK(model.Create(kSmallPlan, options).status == CYXWIZ_TEXT_RUNTIME_OK);
    }
    CHECK(heard.count == before);
}

void TestWords(const ModuleFile& file) {
    Model model(file);
    CHECK(model.Create(kSmallPlan, Options(8)).status == CYXWIZ_TEXT_RUNTIME_OK);
    // One, two, three and four bytes a character
    const std::string name = "a\xC3\xB6\xE2\x82\xAC\xF0\x9F\x98\x80z";
    const uint64_t shape[1] = {1};
    const float number = 0.0f;
    const auto ask = [&](char* words, uint64_t bytes) {
        return file.weight(model.Raw(), name.c_str(), shape, 1, 0, &number, 4, words, bytes);
    };
    char whole[kWords] = {};
    CHECK(ask(whole, sizeof(whole)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    const std::string all = whole;
    CHECK_SAYING(Has(all, name.c_str()) && Has(all, "not in the plan"), all);
    for (uint64_t bytes = 1; bytes <= all.size() + 2; ++bytes) {
        std::vector<char> words(static_cast<size_t>(bytes) + 8, '\x7F');
        CHECK(ask(words.data(), bytes) == CYXWIZ_TEXT_RUNTIME_REFUSED);
        const std::string said = words.data();
        CHECK(said.size() < bytes && all.compare(0, said.size(), said) == 0);
        CHECK_SAYING(module::IsUtf8(said), std::to_string(bytes) + " bytes");
        CHECK(said.size() + 4 >= bytes || said == all);  // no more is cut than one character
        for (size_t i = static_cast<size_t>(bytes); i < words.size(); ++i) CHECK(words[i] == '\x7F');
    }
    char untouched = '\x7F';
    CHECK(ask(&untouched, 0) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(untouched == '\x7F');

    CHECK(module::IsUtf8("") && module::IsUtf8("plain") && module::IsUtf8(name));
    for (const char* wrong : {"\x80", "\xC3", "\xC0\xAF", "\xE0\x80\xAF", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xF8\x88\x80\x80\x80", "\xE2\x82"})
        CHECK(!module::IsUtf8(wrong));
    CHECK(module::BytesText(0) == "0 bytes" && module::BytesText(1) == "1 byte");
    CHECK(module::BytesText(1610612736) == "1.50 GB (1610612736 bytes)");
}
