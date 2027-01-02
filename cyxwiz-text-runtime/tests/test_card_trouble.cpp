// A card in trouble, and a driver told to behave in an odd way: each in a program of its own, because Vulkan is started once
// in a program and the file does not open again after an error.

#include "card_steps.h"
#include "checks.h"
#include "driver.h"
#include "large_plan.h"
#include "model.h"
#include "plain_runtime.h"
#include "sample_plans.h"
#include "tests.h"
#include "words.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <string>
#include <thread>
#include <vector>

namespace module = cyxwiz::text_runtime;

int FailInDriver(const ModuleFile& file) {
    // The library throws an error when it is told to use a card that is not there
    SetVariable("GGML_VK_VISIBLE_DEVICES", "99");
    Heard heard;
    file.set_log(Hear, &heard);
    // What the file is, it tells without the driver
    const size_t loaded = LoadedFiles();
    cyxwiz_text_runtime_info info = {};
    info.struct_bytes = sizeof(info);
    CHECK(file.info_get(&info) == CYXWIZ_TEXT_RUNTIME_OK && info.usable == 1);
    CHECK_SAYING(heard.text.empty(), heard.text);
    CHECK(LoadedFiles() == loaded);
    std::string first;
    const auto failed = [&](int status, const char* words) {
        CHECK_SAYING(status == CYXWIZ_TEXT_RUNTIME_FAILED, words);
        CHECK_SAYING(Has(words, "until this program is started again") && Has(words, "Invalid Vulkan device index"), words);
        if (first.empty()) first = words;
        CHECK(first == words);  // the same each time
    };
    char words[kWords] = {};
    for (int time = 0; time < 2; ++time) {
        CHECK(file.device_count() == 0);
        CHECK(loaded == 0 || LoadedFiles() > loaded);
        cyxwiz_text_runtime_device device = {};
        device.struct_bytes = sizeof(device);
        failed(file.device_get(0, &device, words, sizeof(words)), words);
        const auto options = Options(8);
        cyxwiz_text_runtime_sizes sizes = {};
        const Said said = Sizes(file, kSmallPlan, options, sizes);
        failed(said.status, said.words.c_str());
        cyxwiz_text_runtime* runtime = nullptr;
        failed(file.create(kSmallPlan.data(), kSmallPlan.size(), &options, &runtime, words, sizeof(words)), words);
        CHECK(runtime == nullptr);
        file.destroy(runtime);
    }
    CHECK_SAYING(heard.errors == 1 && Has(heard.text, first), heard.text);
    std::printf("%s\n", first.c_str());
    return checks::g_failed == 0 ? 0 : 1;
}

int ComputeIn32Bits(const ModuleFile& file) {
    // Set by a user to what reads as "off": the library looks only at whether they are there, the module says what it does.
    // Not the one for 16-bit floats: being there it would do the module's work, and this could not fail
    SetVariable("GGML_VK_DISABLE_COOPMAT", "0");
    Heard heard;
    file.set_log(Hear, &heard);
    const uint32_t count = file.device_count();
    CHECK(count > 0);
    CHECK_SAYING(heard.warnings == 1 && Has(heard.text, "GGML_VK_DISABLE_COOPMAT is '0'"), heard.text);
    // The library's own line about each card
    size_t lines = 0;
    for (size_t at = heard.text.find("| fp16: "); at != std::string::npos; at = heard.text.find("| fp16: ", at + 1), ++lines)
        CHECK_SAYING(heard.text[at + 8] == '0', heard.text);
    CHECK_SAYING(lines == count, heard.text);
    for (size_t at = 0; at < heard.text.size();) {
        const size_t end = heard.text.find('\n', at);
        if (Has(heard.text.substr(at, end - at), "fp16: ")) std::printf("%s\n", heard.text.substr(at, end - at).c_str());
        at = end + 1;
    }
    TestCardsInTurn(file);
    CHECK(heard.warnings == 1);  // said once
    file.set_log(nullptr, nullptr);
    return checks::g_failed == 0 ? 0 : 1;
}

namespace {

// A file that closed at the first question lists no card either, and each test of every card would pass.
bool HasCards(const ModuleFile& file) {
    char words[kWords] = {};
    cyxwiz_text_runtime_device device = {};
    device.struct_bytes = sizeof(device);
    file.device_get(0, &device, words, sizeof(words));
    return CHECK_SAYING(file.device_count() > 0, words);
}

}  // namespace

int TakeSmallPieces(const ModuleFile& file) {
    // A card that gives no piece above 2 MB, and a library that likes pieces of 1 MB
    SetVariable("GGML_VK_FORCE_MAX_BUFFER_SIZE", "2097152");
    SetVariable("GGML_VK_FORCE_MAX_ALLOCATION_SIZE", "2097152");
    SetVariable("GGML_VK_SUBALLOCATION_BLOCK_SIZE", "1048576");
    if (!HasCards(file)) return 1;
    for (g_target.device = 0; g_target.device < file.device_count(); ++g_target.device) {
        const std::string text_plan = LargePlan(3, 256, 300);  // a table of 512 KB, and 7 MB in all
        const module::Plan plan = module::ReadPlan(text_plan);
        const Weights weights = FillWeights(plan, 4, {}, {0.0, 0.1});
        Model model(file);
        CHECK(model.Start(text_plan, weights, Options(256, 8)));
        const std::vector<int64_t> text = {7, 3, 299, 0, 42, 42, 8, 100, 250, 11};
        std::vector<float> scores;
        CHECK(model.Next(text, 0, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
        CHECK(Farthest(scores, PlainScores(plan, weights, text).back()) <= kClose);

        // The numbers of a part of 512 tokens are more than one such piece. The weights and the cache were taken by then,
        // and are given back
        bool told = false;
        const uint64_t before = Settled(file, told);
        Model wide(file);
        Said said = wide.Create(text_plan, Options(512, 512));
        for (int time = 0; time < 20; ++time) CHECK(wide.Create(text_plan, Options(512, 512)).words.substr(0, 40) == said.words.substr(0, 40));
        CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_FAILED && Has(said.words, " could not give ") && Has(said.words, " bytes) of memory for ") &&
                         Has(said.words, " of it free now"),
                     said.words);
        std::printf("%s\n", said.words.c_str());
        const uint64_t after = Settled(file, told);
        if (told) CHECK_SAYING(after <= before + (uint64_t{1} << 20), std::to_string(after) + " bytes, and " + std::to_string(before) + " before");
        // And so is this table
        said = wide.Create(LargePlan(1, 1024, 50), Options(4));
        CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_REFUSED && Has(said.words, "the weight 'l100.") && Has(said.words, " takes in one piece"),
                     said.words);
        CHECK(model.Next({5}, text.size(), scores).status == CYXWIZ_TEXT_RUNTIME_OK);
    }
    return checks::g_failed == 0 ? 0 : 1;
}

int TakeOfSmallCard(const ModuleFile& file) {
    if (!CHECK(driver::Stands())) return 1;
    // No buffer above 2 MB, and the card says so
    constexpr uint64_t kMost = uint64_t{2} << 20;
    driver::LimitBuffers(kMost);
    if (!HasCards(file)) return 1;
    for (g_target.device = 0; g_target.device < file.device_count(); ++g_target.device) {
        const std::string plan = LargePlan(3, 256, 300);
        cyxwiz_text_runtime_sizes sizes = {};
        // Refused already where the sizes are told, with both numbers, and nothing was taken
        const driver::Memory before = driver::Taken();
        const Said said = Sizes(file, plan, Options(512, 512), sizes);
        CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_REFUSED && Has(said.words, " bytes) in one piece, and ") &&
                         Has(said.words, "gives at most " + module::BytesText(kMost) + " at once"),
                     said.words);
        std::printf("%s\n", said.words.c_str());
        Model model(file);
        CHECK(model.Create(plan, Options(512, 512)).words == said.words && model.Raw() == nullptr);
        CHECK(driver::Taken().times == before.times);
        // What fits is computed
        CHECK(model.Start(plan, FillWeights(module::ReadPlan(plan), 4, {}, {0.0, 0.1}), Options(64, 8)));
    }
    return checks::g_failed == 0 ? 0 : 1;
}

int GiveNoCardMemory(const ModuleFile& file) {
    if (!CHECK(driver::Stands())) return 1;
    // A card of its own lets the processor write into a small part of its memory, until that is full. Without it, weights and
    // inputs go to the card through a piece of memory that has to be taken too
    SetVariable("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", "1");
    if (!HasCards(file)) return 1;
    const std::string text_plan = LargePlan(2, 64, 50);
    const module::Plan plan = module::ReadPlan(text_plan);
    const Weights weights = FillWeights(plan, 4, {}, {0.0, 0.3});
    const std::vector<int64_t> text = {7, 3, 49, 0, 42, 42, 8, 10, 25, 11};
    for (g_target.device = 0; g_target.device < file.device_count(); ++g_target.device) {
        const std::string name = Device(file, g_target.device).name;
        // Each piece of memory the call wants is not given once. Gives how many there were
        const auto refuse_each = [&](const char* what, const std::function<Said()>& call) {
            int pieces = 0;
            std::string words;
            for (;; ++pieces) {
                driver::GiveOnly(pieces);
                const Said said = call();
                const uint64_t not_given = driver::NotGiven();
                driver::GiveOnly(-1);
                if (not_given == 0 || pieces > 1000) {
                    CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, said.words);
                    break;
                }
                CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_FAILED && Has(said.words, name + " could not give ") &&
                                 Has(said.words, "; it has " + module::BytesText(Device(file, g_target.device).memory_bytes) + ", ") &&
                                 Has(said.words, " of it free now"),
                             said.words);
                words = said.words;
            }
            std::printf("%s: %d pieces of the card's memory, each not given once%s%s\n", what, pieces, pieces > 0 ? "; " : "", words.c_str());
            return pieces;
        };

        Model model(file);
        const driver::Memory before = driver::Taken();
        const int taken = refuse_each("create", [&] {
            const Said said = model.Create(text_plan, Options(1200, 32));
            CHECK((model.Raw() != nullptr) == (said.status == CYXWIZ_TEXT_RUNTIME_OK));
            if (model.Raw() == nullptr) CHECK(driver::Taken().tables == before.tables);
            return said;
        });
        if (!CHECK(taken >= 4) || model.Raw() == nullptr) continue;  // the weights, the cache, the inputs and the numbers of one part
        size_t given = 0;
        refuse_each("the weights", [&] {
            for (; given < plan.weights.size(); ++given) {
                const module::Weight& weight = plan.weights[given];
                const Said said = model.Give(weight.name, weight.shape, weights.at(weight.name));
                if (said.status != CYXWIZ_TEXT_RUNTIME_OK) return said;
            }
            return Said{CYXWIZ_TEXT_RUNTIME_OK, {}};
        });
        CHECK(refuse_each("ready", [&] {
                  const Said said = model.Ready();
                  CHECK(model.Held() == 0 && model.Facts().jobs == 0);
                  return said;
              }) > 0);

        // Nothing more is wanted, and the scores are as good as ever
        std::vector<float> scores;
        const std::vector<std::vector<double>> wanted = PlainScores(plan, weights, text);
        driver::GiveOnly(0);
        for (size_t at = 0; at < text.size(); ++at) {
            const Said said = model.Next({text[at]}, at, scores);
            CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, said.words);
            CHECK(Farthest(scores, wanted[at]) <= kClose);
        }
        CHECK(model.Next(text, 0, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
        CHECK(Farthest(scores, wanted.back()) <= kClose);
        CHECK(driver::NotGiven() == 0);
        driver::GiveOnly(-1);
    }
    return checks::g_failed == 0 ? 0 : 1;
}

int ShareLittle(const ModuleFile& file) {
    const std::vector<SeenCard> seen = SeeCards();
    if (!CHECK(driver::Stands() && !seen.empty())) return 1;
    // The least a driver may say, and too little for the library: it throws while it opens such a card
    driver::LimitShared(seen.front().vendor_id, 16384);
    if (!HasCards(file)) return 1;
    const std::string plan = LargePlan(1, 64, 50);
    for (const int round : {0, 1})  // the card that is refused first, and the others after it
        for (g_target.device = 0; g_target.device < file.device_count(); ++g_target.device) {
            const cyxwiz_text_runtime_device device = Device(file, g_target.device);
            if ((device.vendor_id == seen.front().vendor_id) != (round == 0)) continue;
            Model model(file);
            if (round != 0) {
                CHECK(model.Start(plan, FillWeights(module::ReadPlan(plan), 4, {}, {0.0, 0.1}), Options(64, 8)));
                std::printf("%s computes\n", device.name);
                continue;
            }
            const Said said = model.Create(plan, Options(64, 8));
            CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_REFUSED && Has(said.words, device.name) && Has(said.words, "16.00 KB"), said.words);
            cyxwiz_text_runtime_sizes sizes = {};
            CHECK(Sizes(file, plan, Options(64, 8), sizes).words == said.words);
            std::printf("%s\n", said.words.c_str());
        }
    return checks::g_failed == 0 ? 0 : 1;
}

namespace {

int FailAtWork(const ModuleFile& file, driver::Answer answer) {
    if (!CHECK(driver::Stands())) return 1;
    Heard heard;
    file.set_log(Hear, &heard);
    const uint64_t before = driver::Taken().tables;
    {
        // One that computes, and one that is still given its weights
        const module::Plan plan = module::ReadPlan(kFullPlan);
        const Weights weights = FillWeights(plan, 4, {}, {0.0, 0.5});
        Model ready(file);
        CHECK(ready.Start(kFullPlan, weights, Options(16, 4)));
        Model waiting(file);
        CHECK(waiting.Create(kFullPlan, Options(16, 4)).status == CYXWIZ_TEXT_RUNTIME_OK);
        const auto give = [&](size_t number) {
            const module::Weight& weight = plan.weights[number];
            return waiting.Give(weight.name, weight.shape, weights.at(weight.name));
        };
        CHECK(give(0).status == CYXWIZ_TEXT_RUNTIME_OK);
        std::vector<float> scores;
        CHECK(ready.Next({1, 2, 3, 4, 5, 6, 0}, 0, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
        CHECK(ready.Held() == 7 && heard.errors == 0);

        driver::FailJobs(answer);
        // At an earlier position: the rows that are dropped are made zeros first, which a card of its own does as a job
        const Said first = ready.Next({1, 2}, 3, scores);
        CHECK_SAYING(first.status == CYXWIZ_TEXT_RUNTIME_FAILED && Has(first.words, "until this program is started again"), first.words);
        CHECK(ready.Held() == 0);
        CHECK(ready.Facts().held == 0 && ready.Facts().weights_bytes > 0);
        // Nothing asks the card again, and all say the same
        CHECK(ready.Next({1}, 0, scores).words == first.words);
        ready.Clear();
        CHECK(ready.Held() == 0);
        const Said weight = give(1);
        CHECK_SAYING(weight.status == CYXWIZ_TEXT_RUNTIME_FAILED && weight.words == first.words, weight.words);
        CHECK(waiting.Held() == 0);
        Model another(file);
        CHECK(another.Create(kSmallPlan, Options(4)).words == first.words && another.Raw() == nullptr);
        CHECK(file.device_count() == 0);
        // Once from the error itself; a clear has nowhere else to say it
        CHECK_SAYING(Has(heard.text, first.words), heard.text);
        std::printf("%s\n", first.words.c_str());
    }
    const uint64_t after = driver::Taken().tables;
    CHECK_SAYING(after == before, std::to_string(after) + " bytes of the card's memory are still held, and " + std::to_string(before) + " before");
    file.set_log(nullptr, nullptr);
    return checks::g_failed == 0 ? 0 : 1;
}

}  // namespace

int LoseCard(const ModuleFile& file) { return FailAtWork(file, driver::Answer::CardLost); }

int RefuseJob(const ModuleFile& file) { return FailAtWork(file, driver::Answer::NoMemory); }

int FailToBuild(const ModuleFile& file) {
    if (!CHECK(driver::Stands()) || !HasCards(file)) return 1;
    using namespace std::chrono_literals;
    const std::string other = LargePlan(2, 64, 50);
    const module::Plan plan = module::ReadPlan(kFullPlan);
    const Weights weights = FillWeights(plan, 4, {}, {0.0, 0.5});
    Model writing(file);
    CHECK(writing.Start(other, FillWeights(module::ReadPlan(other), 4, {}, {0.0, 0.1}), Options(128, 8)));
    Model first(file);
    Model second(file);  // wants the same programs as the first
    for (Model* const model : {&first, &second}) {
        CHECK(model->Create(kFullPlan, Options(16, 4)).status == CYXWIZ_TEXT_RUNTIME_OK);
        CHECK(model->GiveAll(plan, weights).status == CYXWIZ_TEXT_RUNTIME_OK);
    }

    std::atomic<bool> fails{false};
    std::atomic<int> written{0};
    int written_meanwhile = 0;
    std::promise<void> building;
    driver::FailBuild([&] {
        fails = true;
        building.set_value();
        const int before = written;
        std::this_thread::sleep_for(1s);  // in which the second one comes to where it wants the program too
        written_meanwhile = written - before;
    });
    // One that only writes has all its programs, and need not wait while another one's are built
    std::vector<float> scores;
    for (uint64_t at = 0; at < 60; ++at) CHECK(writing.Next({1}, at, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
    CHECK(!fails);
    std::promise<Said> ends[3];
    std::vector<std::thread> threads;
    threads.emplace_back([&] { ends[0].set_value(first.Ready()); });
    threads.emplace_back([&] {
        building.get_future().wait();
        ends[1].set_value(second.Ready());
    });
    threads.emplace_back([&] {
        Said said;
        while ((said = writing.Next({1}, 60, scores)).status == CYXWIZ_TEXT_RUNTIME_OK) ++written;
        ends[2].set_value(said);
    });
    const auto limit = std::chrono::steady_clock::now() + 60s;
    std::string words;
    for (std::promise<Said>& end : ends) {
        std::future<Said> said = end.get_future();
        if (!CHECK_SAYING(said.wait_until(limit) == std::future_status::ready, "runtime " + std::to_string(&end - ends) + " still waits")) {
            // Nothing ends that thread, and a program that returned would wait for it
            std::fflush(stdout);
            std::_Exit(1);
        }
        const Said one = said.get();
        if (words.empty()) words = one.words;
        CHECK_SAYING(one.status == CYXWIZ_TEXT_RUNTIME_FAILED && one.words == words && Has(words, "until this program is started again"),
                     one.words);
    }
    for (std::thread& thread : threads) thread.join();
    std::printf("%s\n%d tokens of another runtime were written meanwhile\n", words.c_str(), written_meanwhile);
    CHECK(written_meanwhile > 0);
    return checks::g_failed == 0 ? 0 : 1;
}

int SendThroughMemory(const ModuleFile& file) {
    SetVariable("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", "1");
    TestHeldBesideCard(file);
    return checks::g_failed == 0 ? 0 : 1;
}

void TestOnesOwnPrograms(uint32_t cards) {
    std::vector<std::string> modes = {"--driver-error", "--32-bits", "--small-pieces"};
    if (driver::Stands()) {
        modes.insert(modes.end(), {"--small-card", "--no-card-memory", "--small-groups"});
        for (uint32_t number = 0; number < cards; ++number) {
            modes.push_back("--lost-card --device " + std::to_string(number));
            modes.push_back("--refused-job --device " + std::to_string(number));
            modes.push_back("--failed-build --device " + std::to_string(number));
            modes.push_back("--through-memory --device " + std::to_string(number));
        }
    } else {
        checks::NotTested("a card that gives no memory, or is lost at work (tested on Windows)");
    }
    for (const std::string& mode : modes) {
        std::string said;
        const int ended = RunItself("vulkan " + mode, said);
        std::printf("%s%s", said.c_str(), said.empty() || said.back() != '\n' ? "\n" : "");
        CHECK_SAYING(ended == 0, mode + " ended with " + std::to_string(ended));
    }
}
