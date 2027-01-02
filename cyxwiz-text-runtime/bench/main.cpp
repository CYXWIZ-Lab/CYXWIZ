// How fast a module file reads a prompt and writes tokens, and what memory it takes.
//
// The weights are made up by the rule of the fixed cases, so the text means
// nothing; the work is that of a trained model of the same plan.

#include "cases.h"
#include "large_plan.h"
#include "model.h"
#include "module_file.h"
#include "plan.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr const char* kUsage =
    "usage: cyxwiz-text-runtime-bench --module <level, vulkan or file> (--plan <file> | --make <layers> <width> <vocabulary>)\n"
    "       [--device <n>] [--positions <n>] [--prompt <n>] [--write <n>] [--threads <n>] [--part <n>] [--times <n>]\n"
    "       [--save-plan <file>]\n";

struct Asked {
    std::string module = "x64";
    std::string plan;
    std::string save_plan;
    uint64_t positions = 0;  // 0: as many as the prompt and the written tokens need
    uint64_t prompt = 256;
    uint64_t write = 64;
    uint64_t longest_part = 0;
    uint64_t times = 3;
    uint32_t threads = 0;
    uint32_t device = 0;
};

uint64_t Whole(const std::string& text) {
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    if (text.empty() || text[0] == '-' || *end != '\0') throw std::runtime_error("'" + text + "' is not a whole number");
    return value;
}

Asked Read(int count, char** arguments) {
    Asked asked;
    int at = 1;
    const auto next = [&] {
        if (at >= count) throw std::runtime_error("the last argument needs a value");
        return std::string(arguments[at++]);
    };
    while (at < count) {
        const std::string what = next();
        if (what == "--module")
            asked.module = next();
        else if (what == "--plan") {
            const std::string path = next();
            std::ifstream file(path, std::ios::binary);
            if (!file) throw std::runtime_error(path + " cannot be opened");
            std::ostringstream text;
            text << file.rdbuf();
            asked.plan = text.str();
        } else if (what == "--make") {
            const auto layers = static_cast<int>(Whole(next()));
            const auto width = static_cast<int>(Whole(next()));
            asked.plan = LargePlan(layers, width, static_cast<int>(Whole(next())));
        } else if (what == "--save-plan")
            asked.save_plan = next();
        else if (what == "--positions")
            asked.positions = Whole(next());
        else if (what == "--prompt")
            asked.prompt = Whole(next());
        else if (what == "--write")
            asked.write = Whole(next());
        else if (what == "--threads")
            asked.threads = static_cast<uint32_t>(Whole(next()));
        else if (what == "--device")
            asked.device = static_cast<uint32_t>((std::min)(Whole(next()), uint64_t{UINT32_MAX}));
        else if (what == "--part")
            asked.longest_part = Whole(next());
        else if (what == "--times")
            asked.times = Whole(next());
        else
            throw std::runtime_error("'" + what + "' is not known");
    }
    if (asked.plan.empty()) throw std::runtime_error("a plan is needed");
    if (asked.prompt == 0 || asked.times == 0) throw std::runtime_error("a prompt and one time at least are needed");
    if (asked.positions == 0) asked.positions = asked.prompt + asked.write;
    if (asked.positions < asked.prompt + asked.write)
        throw std::runtime_error("the prompt and the written tokens do not fit the positions");
    return asked;
}

// Numbers of a size that keeps what is computed finite: gains and shifts near 1 and 0.1, tables and maps by their width.
std::map<std::string, Fill> Fills(const cyxwiz::text_runtime::Plan& plan) {
    std::map<std::string, Fill> fills;
    for (const cyxwiz::text_runtime::Weight& weight : plan.weights)
        fills[weight.name] =
            weight.shape.size() == 1 ? Fill{1.0, 0.1} : Fill{0.0, 1.0 / std::sqrt(static_cast<double>(weight.shape.back()))};
    return fills;
}

double Megabytes(uint64_t bytes) { return static_cast<double>(bytes) / 1048576.0; }

double Seconds(std::chrono::steady_clock::time_point from) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
}

void Good(const Said& said) {
    if (said.status != CYXWIZ_TEXT_RUNTIME_OK) throw std::runtime_error(said.words);
}

int Bench(const Asked& asked) {
    if (!asked.save_plan.empty()) {
        std::ofstream file(asked.save_plan, std::ios::binary);
        file << asked.plan;
        if (!file.flush()) throw std::runtime_error(asked.save_plan + " cannot be written");
    }
    std::string why;
    const bool is_path = asked.module.find_first_of("/\\.") != std::string::npos;
    const auto file = is_path ? ModuleFile::LoadPath(asked.module, why) : ModuleFile::Load(asked.module, why);
    if (file == nullptr) throw std::runtime_error(asked.module + " cannot be loaded: " + why);
    cyxwiz_text_runtime_info info = {};
    info.struct_bytes = sizeof(info);
    file->info_get(&info);
    std::printf("module    %s%s%s, %s\n", info.part, info.level[0] != '\0' ? ", level " : "", info.level, info.library);
    g_target.device = asked.device;
    char words[kWords] = {};
    cyxwiz_text_runtime_device device = {};
    device.struct_bytes = sizeof(device);
    Good({file->device_get(asked.device, &device, words, sizeof(words)), words});
    std::printf("device    %u, %s, %.0f MB, %.0f free\n", asked.device, device.name, Megabytes(device.memory_bytes), Megabytes(device.free_bytes));

    const auto options = Options(asked.positions, asked.longest_part, asked.threads);
    cyxwiz_text_runtime_sizes sizes = {};
    sizes.struct_bytes = sizeof(sizes);
    Good({file->sizes_get(asked.plan.data(), asked.plan.size(), &options, &sizes, words, sizeof(words)), words});
    Model model(*file);
    auto start = std::chrono::steady_clock::now();
    Good(model.Create(asked.plan, options));
    const double created = Seconds(start);
    const cyxwiz::text_runtime::Plan plan = cyxwiz::text_runtime::ReadPlan(asked.plan);
    double given = 0.0;
    {
        const Weights weights = FillWeights(plan, 1, Fills(plan));
        start = std::chrono::steady_clock::now();
        Good(model.GiveAll(plan, weights));
        Good(model.Ready());
        given = Seconds(start);
    }
    cyxwiz_text_runtime_facts facts = model.Facts();
    std::printf("made in   %.3f s, weights and ready in %.3f s\n", created, given);
    std::printf("told      weights %.2f, cache %.2f, working space %.2f MB, and %.2f MB in the computer's memory beside a card's\n",
                Megabytes(sizes.weights_bytes), Megabytes(sizes.cache_bytes), Megabytes(sizes.working_bytes), Megabytes(sizes.computer_bytes));
    std::printf("held      weights %.2f, cache %.2f, working space %.2f MB, and %.2f\n", Megabytes(facts.weights_bytes),
                Megabytes(facts.cache_bytes), Megabytes(facts.working_bytes), Megabytes(facts.computer_bytes));
    Good({file->device_get(asked.device, &device, words, sizeof(words)), words});
    std::printf("free      %.0f MB on the device now\n", Megabytes(device.free_bytes));
    std::printf("reads     %llu positions in parts of %llu tokens, %u threads\n", static_cast<unsigned long long>(facts.positions),
                static_cast<unsigned long long>(facts.longest_part), facts.threads);

    std::vector<int64_t> prompt(static_cast<size_t>(asked.prompt));
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int64_t>((i * 7919 + 13) % plan.vocabulary);
    std::vector<double> prompt_seconds;
    std::vector<double> write_seconds;
    std::vector<float> scores;
    for (uint64_t time = 0; time < asked.times; ++time) {
        start = std::chrono::steady_clock::now();
        Good(model.Next(prompt, 0, scores));
        prompt_seconds.push_back(Seconds(start));
        start = std::chrono::steady_clock::now();
        for (uint64_t i = 0; i < asked.write; ++i) {
            const auto best = std::max_element(scores.begin(), scores.end()) - scores.begin();
            Good(model.Next({static_cast<int64_t>(best)}, asked.prompt + i, scores));
        }
        write_seconds.push_back(Seconds(start));
    }
    const auto told = [](const char* what, uint64_t tokens, std::vector<double> seconds) {
        std::sort(seconds.begin(), seconds.end());
        const auto speed = [&](double one) { return static_cast<double>(tokens) / one; };
        std::printf("%-9s %llu tokens, %zu times: best %.1f, middle %.1f, worst %.1f tokens a second\n", what,
                    static_cast<unsigned long long>(tokens), seconds.size(), speed(seconds.front()), speed(seconds[seconds.size() / 2]),
                    speed(seconds.back()));
    };
    told("prompt", asked.prompt, prompt_seconds);
    if (asked.write > 0) told("writing", asked.write, write_seconds);
    facts = model.Facts();
    std::printf("jobs      %llu, memory taken while computing %llu times\n", static_cast<unsigned long long>(facts.jobs),
                static_cast<unsigned long long>(facts.allocations));
    return 0;
}

}  // namespace

int main(int count, char** arguments) {
    if (count < 2) {
        std::printf("%s", kUsage);
        return 2;
    }
    try {
        return Bench(Read(count, arguments));
    } catch (const std::exception& error) {
        std::printf("%s\n%s", error.what(), kUsage);
        return 1;
    }
}
