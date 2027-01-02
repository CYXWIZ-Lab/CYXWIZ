// The text runtime module gives the scores of a model's own layers, for every
// block form, activation and layer a plan can say: a text read whole, one
// token at a time, or again from an earlier position, at long positions, and
// for a published model when this PC has one. It also keeps the fixed cases
// that the module's own tests read what the model and the reference give.
//
//   test_text_runtime_module                     every check
//     --modules <folder>                         the module files of this folder, not those beside this program
//     --write-plan <file>                        also writes the published model's plan as text
//   test_text_runtime_module --write-cases <folder>   writes the fixed cases, and checks only them

#include "core/executable_model.h"
#include "core/language_model_chat.h"
#include "core/language_model_loader.h"
#include "core/published_model_import.h"
#include "core/text_runtime/module_runtime.h"
#include "core/user_folders.h"
#include "text_plan_models.h"
#include "text_plan_reference.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace text_plan_models;
using text_plan_reference::Weights;
using Tokens = std::vector<int64_t>;

constexpr double kLimit = 1e-4;       // the module, or the layers, against the scores they must give
// The module against itself, when the same text is read another way (whole, one token at a time, an earlier
// position anew): on the small cases. The two ways add the same numbers in another order, so they differ by
// rounding, and both are as close to double precision. The largest difference measured is 2.6e-5, and this is
// twice that. A published model has longer sums and more layers: its limit is measured, see RoundingOf().
constexpr double kSameLimit = 5e-5;
constexpr double kShows = 1e-3;       // a case's scores move at least this much when a setting of its plan is another

size_t g_checks = 0, g_failures = 0;

// What is being checked, for the message when something throws or ends the program
std::string g_checking = "the start";

bool Check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cerr << "FAILED: " << what << "\n";
    }
    return ok;
}

// Runs one part or case. What it throws is a failure with the case's name, and the next one still runs.
void Try(const std::string& what, const std::function<void()>& run) {
    g_checking = what;
    try {
        run();
    } catch (const std::exception& thrown) {
        Check(false, g_checking + ": " + thrown.what());
    }
}

std::string Short(double value) {
    char text[32];
    std::snprintf(text, sizeof text, "%.3g", value);
    return text;
}

// ---------------------------------------------------------------------------------------------------------------
// The order of a weight's numbers
// ---------------------------------------------------------------------------------------------------------------

void CheckOrder() {
    // A linear map from 3 numbers to 2: its weight is [2, 3] in the plan, and each number of it is another one.
    // Given the three unit vectors, the layer's outputs are the weight's columns.
    cyxwiz::SequentialModel model;
    model.Add<cyxwiz::EmbeddingModule>(5, 3);
    model.Add<cyxwiz::TimeDistributedDenseModule>(3, 2, false);
    const auto made = cyxwiz::MakeTextPlan(model);
    if (!Check(made.made && made.plan.weights.size() == 2 && made.plan.weights[1].shape == std::vector<size_t>({2, 3}),
               "the plan's shape of a linear map from 3 numbers to 2 is [2, 3]: " + made.reason))
        return;
    const std::vector<float> weight = {1, 2, 4, 8, 16, 32}, units = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    auto& linear = *model.GetModule(1);
    linear.SetParameters({{"weight", WeightOf({2, 3}, weight)}});
    linear.SetTraining(false);
    const std::vector<float> outputs = Numbers(linear.Forward(cyxwiz::Tensor({1, 3, 3}, units.data())));
    bool right = outputs.size() == 6;
    for (size_t r = 0; right && r < 2; ++r)
        for (size_t c = 0; c < 3; ++c) right = right && outputs[c * 2 + r] == weight[r * 3 + c];
    Check(right, "number (r, c) of a weight, at r * columns + c, joins input c to output r of the layer");
    Check(Numbers(linear.GetParameters().at("weight")) == weight, "a weight read back from a layer has the order it was given in");
}

// ---------------------------------------------------------------------------------------------------------------
// Scores held against each other
// ---------------------------------------------------------------------------------------------------------------

// The layers' scores at every position of a text: [tokens, score width]
std::vector<float> LayerScores(Model& model, const Tokens& tokens) {
    const cyxwiz::Tensor scores = model.layers.Forward(cyxwiz::Tensor({1, tokens.size()}, tokens.data(), cyxwiz::DataType::Int64));
    if (scores.Shape() != std::vector<size_t>({1, tokens.size(), model.plan.score_width})) throw std::runtime_error("the layers give scores of another shape");
    return Numbers(scores);
}

// Rows of scores held against the rows they must be
struct Difference {
    double limit = kLimit;  // the largest difference allowed, and how close two best tokens are a tie
    double worst = 0.0;
    size_t rows = 0;
    size_t other_best = 0;  // rows whose best token is another one, and not for a tie

    template <typename Got, typename Wanted>
    void Add(const Got* got, const Wanted* wanted, size_t width) {
        size_t best = 0, wanted_best = 0;
        for (size_t i = 0; i < width; ++i) {
            const double apart = std::fabs(static_cast<double>(got[i]) - static_cast<double>(wanted[i]));
            worst = std::isfinite(apart) ? (std::max)(worst, apart) : static_cast<double>(INFINITY);
            if (got[i] > got[best]) best = i;
            if (wanted[i] > wanted[wanted_best]) wanted_best = i;
        }
        ++rows;
        if (best != wanted_best && !(static_cast<double>(wanted[wanted_best]) - static_cast<double>(wanted[best]) < limit)) ++other_best;
    }
    bool Within() const { return rows > 0 && worst <= limit && other_best == 0; }
    std::string Words() const {
        return "the largest difference is " + Short(worst) + " (at most " + Short(limit) + "), and " + std::to_string(other_best) + " of " + std::to_string(rows) +
               " positions have another best token";
    }
};

// ---------------------------------------------------------------------------------------------------------------
// The fixed cases
// ---------------------------------------------------------------------------------------------------------------

constexpr size_t kScored[] = {0, 5, 11};  // positions of the text whose scores a file holds

struct Worst {
    double difference = 0.0;
    std::string where = "none";
    void Take(double value, const std::string& place) {
        if (value > difference) difference = value, where = place;
    }
};

// What a plan with one setting changed is called, and that plan
std::vector<std::pair<std::string, TextPlan>> OtherSettings(const TextPlan& plan) {
    using Kind = TextPlanOp::Kind;
    std::vector<std::pair<std::string, TextPlan>> others;
    // The same change in every operation of a kind: a runtime that does not know a setting ignores it everywhere
    const auto other = [&](const std::string& what, Kind kind, const std::function<bool(TextPlanOp&)>& change) {
        TextPlan changed = plan;
        bool any = false;
        for (TextPlanOp& op : changed.ops)
            if (op.kind == kind) any = change(op) || any;
        if (any) others.emplace_back(what, std::move(changed));
    };
    for (int i = 0; i <= static_cast<int>(TextPlanActivation::Relu6); ++i) {
        const auto activation = static_cast<TextPlanActivation>(i);
        other(std::string("the activation ") + cyxwiz::TextPlanActivationName(activation), Kind::Activation, [&](TextPlanOp& op) {
            if (op.activation == activation) return false;
            op.activation = activation;
            op.alpha = activation == TextPlanActivation::LeakyRelu ? 0.01f : activation == TextPlanActivation::Elu ? 1.0f : 0.0f;
            return true;
        });
    }
    other("another activation number", Kind::Activation, [](TextPlanOp& op) {
        op.alpha *= 1.5f;
        return op.alpha != 0.0f;
    });
    other("the zero row left out", Kind::Tokens, [](TextPlanOp& op) { return std::exchange(op.zero_row, -1) != -1; });
    other("another row of the step table", Kind::AddRow, [](TextPlanOp& op) { return std::exchange(op.rows, size_t{0}) != 0; });
    other("the other kind of norm", Kind::Norm, [](TextPlanOp& op) {
        op.centered = !op.centered;
        return true;
    });
    other("a tenth of the norms' eps", Kind::Norm, [](TextPlanOp& op) {
        // An eps of 1e-5 beside a mean square near 1 is below what single precision scores can show
        if (op.eps < 5e-4f) return false;
        op.eps /= 10.0f;
        return true;
    });
    const auto attention = [&](const std::string& what, const std::function<bool(cyxwiz::TextPlanAttention&)>& change) {
        other(what, Kind::Attention, [&](TextPlanOp& op) { return change(op.attention); });
    };
    attention("no window", [](auto& a) { return std::exchange(a.window, size_t{0}) != 0; });
    attention("a window one longer", [](auto& a) { return a.window != 0 && ++a.window != 0; });
    attention("no soft cap", [](auto& a) { return std::exchange(a.soft_cap, 0.0f) != 0.0f; });
    attention("no distance slopes", [](auto& a) { return !std::exchange(a.distance_slopes, {}).empty(); });
    attention("the distance slopes in another order", [](auto& a) {
        std::reverse(a.distance_slopes.begin(), a.distance_slopes.end());
        return !a.distance_slopes.empty();
    });
    attention("no rotary", [](auto& a) { return std::exchange(a.rotary_width, size_t{0}) != 0; });
    // A turned width of 2 has the angle position * base^0, which no base changes
    attention("another rotary base", [](auto& a) {
        a.rotary_base *= 2.0f;
        return a.rotary_width > 2;
    });
    attention("another scale", [](auto& a) {
        a.scale *= 1.1f;
        return true;
    });
    return others;
}

std::vector<std::string> Lines(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    for (size_t end; (end = text.find('\n', start)) != std::string::npos; start = end + 1) lines.push_back(text.substr(start, end - start));
    if (start < text.size()) lines.push_back(text.substr(start) + " (no line end)");
    return lines;
}

// A case's text read the way the module's tests read it: its seed, fills and tokens alone must give its scores again,
// so a line that says something else than what the scores were made with is not written
void CheckReadsBack(const std::string& text, const TextPlan& plan) {
    uint64_t seed = 0;
    Weights weights;
    Tokens tokens;
    std::vector<double> scores;
    size_t rows = 0;
    for (const std::string& line : Lines(text)) {
        std::istringstream in(line);
        std::string word, colon;
        in >> word;
        if (word == "plan") break;
        if (word == "seed") in >> seed;
        if (word == "fill") {
            Fill fill;
            in >> fill.name >> fill.offset >> fill.amplitude;
            const auto weight = std::find_if(plan.weights.begin(), plan.weights.end(), [&](const auto& listed) { return listed.name == fill.name; });
            if (weight == plan.weights.end()) throw std::runtime_error("its text fills " + fill.name + ", which the plan does not have");
            weights[fill.name] = Filled(fill, CountOf(weight->shape), seed);
        }
        if (word == "tokens") {
            size_t count = 0;
            in >> count >> colon;
            for (int64_t token; in >> token;) tokens.push_back(token);
            if (tokens.size() != count) throw std::runtime_error("its text has another count of tokens than it says");
            scores = text_plan_reference::Run(plan, weights, tokens);
        }
        if (word == "scores") {
            size_t position = 0;
            in >> position >> colon;
            for (size_t i = 0; i < plan.score_width; ++i) {
                double score = NAN;
                in >> score;
                if (!(std::fabs(score - scores.at(position * plan.score_width + i)) <= 1e-12))
                    throw std::runtime_error("its text, read back, does not give its scores at position " + std::to_string(position));
            }
            ++rows;
        }
    }
    if (rows != std::size(kScored)) throw std::runtime_error("its text has " + std::to_string(rows) + " lines of scores");
}

// The case's file. Fails, with the case's name in the caller's message, when the layers and the reference do not agree
// or the case cannot tell its settings from others.
std::string CaseText(Model& model, Worst& layers_worst, Worst& least_shown) {
    const TextPlan& plan = model.plan;
    const Tokens& tokens = text_plan_cases::kTokens;
    const size_t width = plan.score_width;
    const std::vector<double> reference = text_plan_reference::Run(plan, model.weights, tokens);
    const std::vector<float> layers = LayerScores(model, tokens);
    Difference difference;
    for (size_t position = 0; position < tokens.size(); ++position) difference.Add(&layers[position * width], &reference[position * width], width);
    layers_worst.Take(difference.worst, model.name);
    if (!difference.Within()) throw std::runtime_error("the layers do not give the reference's scores: " + difference.Words());
    for (const size_t position : kScored) {
        std::vector<double> row(&reference[position * width], &reference[position * width] + width);
        std::partial_sort(row.begin(), row.begin() + 2, row.end(), std::greater<>());
        if (row[0] - row[1] < 10 * kLimit) throw std::runtime_error("two best tokens at position " + std::to_string(position) + " are too close to tell apart");
    }
    for (const auto& [what, other] : OtherSettings(plan)) {
        const std::vector<double> scores = text_plan_reference::Run(other, model.weights, tokens);
        double moved = 0.0;
        for (const size_t position : kScored)
            for (size_t i = 0; i < width; ++i) moved = (std::max)(moved, std::fabs(scores[position * width + i] - reference[position * width + i]));
        if (least_shown.where == "none" || moved < least_shown.difference) least_shown = {moved, model.name + " with " + what};
        if (moved < kShows) throw std::runtime_error("its scores do not show " + what + ": they move by " + Short(moved));
    }

    char number[64];
    std::string text = "text runtime case 1\nname " + model.name + "\nseed " + std::to_string(model.seed) + "\n";
    for (const Fill& fill : model.fills) {
        std::snprintf(number, sizeof number, " %.9g %.9g\n", static_cast<double>(fill.offset), static_cast<double>(fill.amplitude));
        text += "fill " + fill.name + number;
    }
    text += "tokens " + std::to_string(tokens.size()) + " :";
    for (const int64_t token : tokens) text += " " + std::to_string(token);
    text += "\n";
    for (const size_t position : kScored) {
        text += "scores " + std::to_string(position) + " :";
        for (size_t i = 0; i < width; ++i) {
            std::snprintf(number, sizeof number, " %.17g", reference[position * width + i]);
            text += number;
        }
        text += "\n";
    }
    text += "plan\n" + model.plan_text;
    CheckReadsBack(text, plan);
    return text;
}

// Where a file differs from what this program would write, or empty. Scores may differ by 1e-6: the math libraries of
// two systems differ in the last bits.
std::string Differs(const std::string& file, const std::string& wanted) {
    const std::vector<std::string> has = Lines(file), wants = Lines(wanted);
    for (size_t i = 0; i < (std::max)(has.size(), wants.size()); ++i) {
        const std::string line = "line " + std::to_string(i + 1) + " is ";
        if (i >= has.size()) return line + "missing: \"" + wants[i] + "\"";
        if (i >= wants.size()) return line + "one too many: \"" + has[i] + "\"";
        if (has[i] == wants[i]) continue;
        if (has[i] == wants[i] + "\r") return line + "ended with CR LF: the files' lines end with LF, in every checkout";
        const size_t colon = wants[i].find(" : ");
        const bool scores = wants[i].rfind("scores ", 0) == 0 && colon != std::string::npos && has[i].compare(0, colon + 3, wants[i], 0, colon + 3) == 0;
        if (!scores) return line + "\"" + has[i] + "\" and must be \"" + wants[i] + "\"";
        std::istringstream has_numbers(has[i].substr(colon + 3)), wants_numbers(wants[i].substr(colon + 3));
        const std::vector<std::string> a{std::istream_iterator<std::string>(has_numbers), {}}, b{std::istream_iterator<std::string>(wants_numbers), {}};
        if (a.size() != b.size()) return line + std::to_string(a.size()) + " scores and must be " + std::to_string(b.size());
        for (size_t n = 0; n < a.size(); ++n) {
            char* end = nullptr;
            const double apart = std::fabs(std::strtod(a[n].c_str(), &end) - std::strtod(b[n].c_str(), nullptr));
            if (*end != '\0' || !(apart <= 1e-6)) return line + "a score " + a[n] + " that must be " + b[n];
        }
    }
    return {};
}

// Every case's file, made in memory: file name -> text
std::map<std::string, std::string> CaseFiles(const std::vector<std::unique_ptr<Model>>& models) {
    std::map<std::string, std::string> files;
    Worst layers_worst, least_shown;
    for (const auto& model : models)
        Try("the case " + model->name, [&] {
            const std::string text = CaseText(*model, layers_worst, least_shown);
            Check(files.emplace(model->name + ".case", text).second, "two cases are named " + model->name);
        });
    std::cout << "Fixed cases: " << files.size() << " of " << models.size() << " made; the layers are at most " << Short(layers_worst.difference)
              << " from the reference (" << layers_worst.where << "); the setting shown least moves the scores by " << Short(least_shown.difference)
              << " (" << least_shown.where << ")\n";
    return files;
}

void CheckCaseFiles(const std::map<std::string, std::string>& files, const fs::path& folder) {
    g_checking = "the files of the fixed cases";
    std::set<std::string> there;
    if (fs::is_directory(folder))
        for (const auto& entry : fs::directory_iterator(folder))
            if (entry.path().extension() == ".case") there.insert(entry.path().filename().string());
    for (const auto& [name, wanted] : files) {
        if (!Check(there.erase(name) == 1, "the file " + name + " is there (--write-cases writes it)")) continue;
        std::ifstream in(folder / name, std::ios::binary);
        const std::string text{std::istreambuf_iterator<char>(in), {}};
        const std::string differs = Differs(text, wanted);
        Check(differs.empty(), name + " is what this program writes: " + differs);
    }
    for (const std::string& name : there) Check(false, "no case writes the file " + name);
}

int WriteCases(const std::vector<std::unique_ptr<Model>>& models, const fs::path& folder) {
    const auto files = CaseFiles(models);
    if (g_failures == 0) {
        fs::create_directories(folder);
        for (const auto& [name, text] : files) {
            std::ofstream out(folder / name, std::ios::binary | std::ios::trunc);
            out << text;
            out.close();
            Check(out.good(), "the file " + name + " is written");
        }
        CheckCaseFiles(files, folder);
    }
    std::cout << (g_failures ? "No file is to be used: " + std::to_string(g_failures) + " failures" : std::to_string(files.size()) + " files written")
              << "\n";
    return g_failures ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------
// The module, as the Engine loads and runs it
// ---------------------------------------------------------------------------------------------------------------

using ModuleFile = std::shared_ptr<const cyxwiz::TextModuleFile>;

// Gives the numbers a test holds for each weight of a plan
cyxwiz::TextWeights WeightsIn(const Weights& weights) {
    return [&weights](const TextPlan& plan, const cyxwiz::TakeTextWeight& take) {
        for (const auto& weight : plan.weights) take(weight.name, weight.shape, weights.at(weight.name).data(), weights.at(weight.name).size());
    };
}

class Runtime {
public:
    Runtime(const ModuleFile& file, const TextPlan& plan, const cyxwiz::ModuleRuntimeSettings& settings, const cyxwiz::TextWeights& weights)
        : told(cyxwiz::ModuleRuntime::Sizes(*file, plan, settings)), runtime_(file, plan, settings, weights) {}

    // The tokens first .. end - 1 of a text, read at their own positions: the scores after the last of them
    std::vector<float> Read(const Tokens& text, size_t first, size_t end) {
        std::vector<float> scores;
        runtime_.Next(text.data() + first, end - first, first, scores);
        HoldsOrThrow(end);
        return scores;
    }
    void Clear() {
        runtime_.Clear();
        HoldsOrThrow(0);
    }
    cyxwiz_text_runtime_facts Facts() const { return runtime_.Counters(); }
    std::string File() const { return runtime_.Facts().name; }

    const cyxwiz_text_runtime_sizes told;  // what it said it would hold

private:
    void HoldsOrThrow(size_t count) const {
        if (runtime_.HeldTokens().size() != count || Facts().held != count)
            throw std::runtime_error("after " + std::to_string(count) + " tokens the Engine says " + std::to_string(runtime_.HeldTokens().size()) + " are held, and the module " +
                                     std::to_string(Facts().held));
    }
    cyxwiz::ModuleRuntime runtime_;
};

// The module files of a folder that this computer can use. Every file is what its name says, and has a rank of its own.
std::vector<ModuleFile> UsableModules(const fs::path& folder) {
    const auto found = cyxwiz::FindTextModuleFiles(folder);
    Check(!found.usable.empty() || !found.others.empty(), "no text runtime module (cyxwiz-text-runtime-cpu-<level>) is in " + folder.string() +
                                                              ": nothing was compared with the model's layers");
    std::set<uint32_t> ranks;
    const auto check = [&](const cyxwiz::TextModuleFile& file) {
        const auto& info = file.Info();
        Check(std::string(info.part) == "cpu" && fs::path(file.Name()).stem().string() == "cyxwiz-text-runtime-cpu-" + std::string(info.level),
              file.Name() + " is the part and level of its name: " + info.part + " " + info.level);
        Check(info.plan_version == static_cast<uint32_t>(TextPlan::kVersion), file.Name() + " reads the plan's version: " + std::to_string(info.plan_version));
        Check(ranks.insert(info.rank).second, file.Name() + " has a rank of its own: " + std::to_string(info.rank));
    };
    for (const ModuleFile& file : found.usable) {
        check(*file);
        std::cout << file->Name() << ": rank " << file->Info().rank << ", " << file->Info().library << "\n";
    }
    for (const auto& other : found.others) {
        if (!Check(other.for_another_processor && !other.why.empty(), other.name + " can be used, or says what processor it needs: " + other.why)) continue;
        std::cout << other.name << ": not usable on this computer: " << other.why << "\n";
        Try("the module file " + other.name, [&] { check(cyxwiz::TextModuleFile(fs::absolute(folder / other.name))); });
    }
    if (!found.others.empty()) Check(!found.usable.empty(), "at least one module file is usable on this computer");
    return found.usable;
}

// ---------------------------------------------------------------------------------------------------------------
// The module against the layers
// ---------------------------------------------------------------------------------------------------------------

// The texts a case is read with, and the layers' scores at every position of each
struct Texts {
    struct Text {
        std::string what;
        Tokens tokens;
        std::vector<float> scores;
    };
    std::vector<Text> texts;  // the case's own first, then that text with another token at kChanged, one token, the longest
    static constexpr size_t kChanged = 6;
};

Texts TextsOf(Model& model) {
    Tokens changed = text_plan_cases::kTokens;
    changed[Texts::kChanged] = 9;
    Tokens longest(model.plan.longest_text ? model.plan.longest_text : 40);
    for (size_t i = 0; i < longest.size(); ++i) longest[i] = static_cast<int64_t>((7 * i + 3) % text_plan_cases::kVocab);
    Texts all;
    all.texts = {{"12 tokens", text_plan_cases::kTokens, {}}, {"12 tokens, one changed", changed, {}}, {"1 token", {5}, {}},
                 {std::to_string(longest.size()) + " tokens", longest, {}}};
    for (auto& text : all.texts) text.scores = LayerScores(model, text.tokens);
    return all;
}

struct Tally {
    Worst from_layers, from_itself;
    double whole_from_exact = 0.0, single_from_exact = 0.0;  // where the reference's scores were given
    size_t rows = 0;
};

// The reference's scores of a text, and what rounding in single precision does to them
struct Rounding {
    std::vector<double> scores;
    double spread = 0.0;  // the standard deviation of the score that rounding moves most
    // Two ways to read a text round apart from each other, so their difference spreads sqrt(2) times as far. Five
    // standard deviations: past that, it is not rounding.
    double SameLimit() const { return 5.0 * std::sqrt(2.0) * spread; }
};

double LargestApart(const std::vector<double>& scores, const std::vector<double>& others) {
    double apart = 0.0;
    for (size_t i = 0; i < scores.size(); ++i) apart = (std::max)(apart, std::fabs(scores[i] - others[i]));
    return apart;
}

// Rounding is measured in the reference, by changing every weight by what is rounded away where it is used, up or
// down at random, 32 times over. A product is rounded by one part in 2^24. A linear map also adds n of them, and
// each addition rounds the sum so far: with n products of either sign added in 8 lanes, that is as much as changing
// each by sqrt(1 + n / 96) parts in 2^24. A float cannot hold so small a change of itself, so the changes are 2^10
// times as large and what they do is divided by that: on a published model it comes to the same within 0.2 %. The signs
// are the same in every run of this program, so the limit is too. With other signs it is another one: three sets of 32
// gave 2.4e-4, 2.5e-4 and 3.0e-4 for that model, and three sets of 8 gave 1.9e-4 to 3.0e-4.
// Held against a single precision program that shares nothing with the module or the layers, on a published model with
// sums of up to 1,536: its scores spread up to 1.7 times as far as this says, and its two ways differ by up to 1.9e-4.
// On such a model the sharper check is that each way is within kLimit of the layers.
Rounding RoundingOf(const TextPlan& plan, const Weights& weights, const Tokens& tokens) {
    using Kind = TextPlanOp::Kind;
    constexpr uint64_t kTimes = 32, kAtOnce = 4;  // each at once holds the weights again
    std::set<std::string> maps;
    for (const TextPlanOp& op : plan.ops) {
        if (op.kind == Kind::Linear) maps.insert(op.weight);
        if (op.kind == Kind::Attention) maps.insert({op.attention.q_weight, op.attention.k_weight, op.attention.v_weight, op.attention.out_weight});
    }
    Rounding rounding;
    rounding.scores = text_plan_reference::Run(plan, weights, tokens);
    std::vector<double> squares(rounding.scores.size(), 0.0);
    const auto changed_scores = [&](uint64_t time) {
        Weights changed = weights;
        uint64_t n = time << 40;
        for (const auto& weight : plan.weights) {
            const double products = maps.count(weight.name) ? static_cast<double>(weight.shape.back()) : 0.0;
            const float change = static_cast<float>(std::ldexp(std::sqrt(1.0 + products / 96.0), 10 - 24));
            for (float& number : changed.at(weight.name)) number *= (Mixed(n++) & 1) != 0 ? 1.0f + change : 1.0f - change;
        }
        return text_plan_reference::Run(plan, changed, tokens);
    };
    for (uint64_t first = 0; first < kTimes; first += kAtOnce) {
        std::vector<std::future<std::vector<double>>> runs;
        for (uint64_t time = first; time < first + kAtOnce; ++time) runs.push_back(std::async(std::launch::async, changed_scores, time));
        for (auto& run : runs) {
            const std::vector<double> scores = run.get();
            for (size_t i = 0; i < squares.size(); ++i) squares[i] += (scores[i] - rounding.scores[i]) * (scores[i] - rounding.scores[i]);
        }
    }
    rounding.spread = std::ldexp(std::sqrt(*std::max_element(squares.begin(), squares.end()) / static_cast<double>(kTimes)), -10);
    return rounding;
}

// A text read as 0 .. p for every p and one token at a time, against the scores it must give at each position. With
// `rounding`, the two ways are held to its limit, and each to the reference in double precision and to the layers' best token.
void CheckText(Runtime& runtime, const std::string& place, const Tokens& tokens, const std::vector<float>& wanted, size_t width, Tally& tally,
               const Rounding* rounding = nullptr) {
    const std::string what = runtime.File() + ", " + place;
    Difference whole, single, itself{rounding ? rounding->SameLimit() : kSameLimit}, whole_from_exact, single_from_exact;
    std::vector<std::vector<float>> read_whole;
    for (size_t p = 0; p < tokens.size(); ++p) {
        read_whole.push_back(runtime.Read(tokens, 0, p + 1));
        whole.Add(read_whole[p].data(), &wanted[p * width], width);
        if (rounding) whole_from_exact.Add(read_whole[p].data(), &rounding->scores[p * width], width);
    }
    runtime.Clear();
    const uint64_t jobs = runtime.Facts().jobs;
    for (size_t p = 0; p < tokens.size(); ++p) {
        const std::vector<float> scores = runtime.Read(tokens, p, p + 1);
        single.Add(scores.data(), &wanted[p * width], width);
        itself.Add(scores.data(), read_whole[p].data(), width);
        if (rounding) single_from_exact.Add(scores.data(), &rounding->scores[p * width], width);
    }
    if (rounding) {
        // Two right programs in single precision can be further from each other than the limit with nothing wrong (the
        // layers on a graphics card are from a module file): the numbers are held to the reference in double precision,
        // and the best token to the layers' too
        Check(whole_from_exact.Within() && whole.other_best == 0,
              what + ", read whole, from double precision: " + whole_from_exact.Words() + "; from the layers: " + whole.Words());
        Check(single_from_exact.Within() && single.other_best == 0,
              what + ", one token at a time, from double precision: " + single_from_exact.Words() + "; from the layers: " + single.Words());
    } else {
        Check(whole.Within(), what + ", read whole: " + whole.Words());
        Check(single.Within(), what + ", one token at a time: " + single.Words());
    }
    Check(itself.Within(), what + ", one token at a time against whole: " + itself.Words());
    Check(runtime.Facts().jobs - jobs == tokens.size(), what + ", one token at a time: one job for each token, not " +
                                                            std::to_string(runtime.Facts().jobs - jobs) + " for " + std::to_string(tokens.size()));
    tally.from_layers.Take((std::max)(whole.worst, single.worst), place);
    tally.from_itself.Take(itself.worst, place);
    tally.rows += whole.rows + single.rows;
    tally.whole_from_exact = (std::max)(tally.whole_from_exact, whole_from_exact.worst);
    tally.single_from_exact = (std::max)(tally.single_from_exact, single_from_exact.worst);
}

// After ready, no memory is taken, and what is held is what was told
void CheckMemory(Runtime& runtime, const TextPlan& plan, size_t positions, const std::string& what) {
    const auto facts = runtime.Facts();
    const auto& told = runtime.told;
    Check(facts.allocations == 0, what + ": no memory is taken after ready, not " + std::to_string(facts.allocations) + " times");
    const double said = static_cast<double>(told.weights_bytes) + static_cast<double>(told.cache_bytes) + static_cast<double>(told.working_bytes);
    const double holds = static_cast<double>(facts.weights_bytes) + static_cast<double>(facts.cache_bytes) + static_cast<double>(facts.working_bytes);
    Check(said > 0 && std::fabs(holds - said) <= 0.1 * said, what + ": it holds " + Short(holds) + " bytes and said " + Short(said));
    Check(told.weights_bytes > 0 && (told.cache_bytes > 0) == (plan.caches > 0) && told.working_bytes > 0, what + ": weights, cache and working space are each told");
    Check(facts.positions == positions && facts.vocabulary == plan.vocabulary && facts.score_width == plan.score_width,
          what + ": its facts have the plan's sizes and the positions asked for");
}

void CheckCase(const ModuleFile& file, Model& model, const Texts& all, Tally& tally) {
    const std::string here = file->Name() + ", " + model.name + ", ";
    const size_t width = model.plan.score_width, positions = all.texts.back().tokens.size();
    // Two threads: enough to try more than one, and other work on the computer goes on
    Runtime runtime(file, model.plan, {positions, 0, 2}, cyxwiz::WeightsOfModel(model.layers));
    for (const auto& text : all.texts) CheckText(runtime, model.name + ", " + text.what, text.tokens, text.scores, width, tally);

    // The first text, then position kChanged given anew with another token, then the rest: as a fresh read of that text
    const Tokens &tokens = all.texts[0].tokens, &changed = all.texts[1].tokens;
    const std::vector<float> &scores = all.texts[0].scores, &changed_scores = all.texts[1].scores;
    const size_t at = Texts::kChanged, last = tokens.size() - 1;
    (void)runtime.Read(tokens, 0, tokens.size());
    const std::vector<float> anew = runtime.Read(changed, at, at + 1), rest = runtime.Read(changed, at + 1, tokens.size());
    runtime.Clear();
    const std::vector<float> fresh_anew = runtime.Read(changed, 0, at + 1), fresh_rest = runtime.Read(changed, 0, tokens.size());
    Difference from_layers, from_fresh{kSameLimit}, from_old;
    from_layers.Add(anew.data(), &changed_scores[at * width], width);
    from_layers.Add(rest.data(), &changed_scores[last * width], width);
    from_fresh.Add(anew.data(), fresh_anew.data(), width);
    from_fresh.Add(rest.data(), fresh_rest.data(), width);
    from_old.Add(&changed_scores[at * width], &scores[at * width], width);
    Check(from_old.worst > kShows, here + "the changed token changes the scores, or this shows nothing");
    Check(from_layers.Within(), here + "a position given anew: " + from_layers.Words());
    Check(from_fresh.Within(), here + "a position given anew against a fresh read: " + from_fresh.Words());
    CheckMemory(runtime, model.plan, positions, here + "after every text");
}

void CheckModules(const std::vector<ModuleFile>& modules, const std::vector<std::unique_ptr<Model>>& models) {
    if (modules.empty()) return;
    std::vector<Texts> texts(models.size());
    for (size_t i = 0; i < models.size(); ++i) Try("the layers of " + models[i]->name, [&] { texts[i] = TextsOf(*models[i]); });
    for (const auto& file : modules) {
        const size_t checks = g_checks, failures = g_failures;
        Tally tally;
        for (size_t i = 0; i < models.size(); ++i)
            if (!texts[i].texts.empty()) Try(file->Name() + ", " + models[i]->name, [&] { CheckCase(file, *models[i], texts[i], tally); });
        std::cout << file->Name() << ": " << g_checks - checks << " checks on " << models.size() << " models, " << g_failures - failures << " failed; "
                  << tally.rows << " positions, at most " << Short(tally.from_layers.difference) << " from the layers (" << tally.from_layers.where << "), "
                  << Short(tally.from_itself.difference) << " between two ways to read (" << tally.from_itself.where << ")\n";
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Long positions
// ---------------------------------------------------------------------------------------------------------------

constexpr size_t kLongText = 2048;
constexpr size_t kLongScored[] = {100, 1000, 2047};

bool HasSine(const TextPlan& plan) {
    return std::any_of(plan.ops.begin(), plan.ops.end(), [](const TextPlanOp& op) { return op.kind == TextPlanOp::Kind::AddSinePositions; });
}
bool HasRotary(const TextPlan& plan) {
    return std::any_of(plan.ops.begin(), plan.ops.end(), [](const TextPlanOp& op) { return op.attention.rotary_width > 0; });
}
bool HasSlopes(const TextPlan& plan) {
    return std::any_of(plan.ops.begin(), plan.ops.end(), [](const TextPlanOp& op) { return !op.attention.distance_slopes.empty(); });
}

// The module makes its angles in double precision, so a far position costs it nothing: it is held to kLimit there, as
// everywhere. The layers make theirs in single precision. This is how far that may take them from the reference at
// these positions. It is told beside their numbers, and nothing is held to it.
// An angle is a position times a frequency. In 32 bits the frequency is rounded (2^-24 of itself), the product too
// (2^-24), and the power that makes the frequency is good to one unit (2^-23): the angle is off by at most 2^-22 of
// itself. With every angle of these models off by that much, for one sign everywhere and for random signs, the
// reference's scores at these positions move by at most 5.3e-4 for a model with sine positions (angles up to 647) and
// 6.2e-5 for one with rotary only (up to 92; the first angle of a head, position * 1, is exact). The rest of the
// arithmetic is that of a short text, kLimit. These are the sum of the two with half as much again: 1e-3 and
// 2.5e-4. Distance slopes make no angle: kLimit.
double LayersMayBeOff(const TextPlan& plan) { return HasSine(plan) ? 1e-3 : HasRotary(plan) ? 2.5e-4 : kLimit; }

void CheckLongPositions(const std::vector<ModuleFile>& modules, const std::vector<Case>& cases) {
    Tokens tokens(kLongText);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<int64_t>(Mixed(i) % text_plan_cases::kVocab);
    size_t tried = 0;
    for (const Case& from : cases)
        Try("2,048 tokens, " + from.label, [&] {
            const auto model = Make(from, kLongText);
            if (!HasSine(model->plan) && !HasRotary(model->plan) && !HasSlopes(model->plan)) return;
            ++tried;
            const size_t width = model->plan.score_width;
            const std::vector<double> reference = text_plan_reference::Run(model->plan, model->weights, tokens);
            const std::vector<float> layers = LayerScores(*model, tokens);
            Difference of_layers;
            for (const size_t position : kLongScored) of_layers.Add(&layers[position * width], &reference[position * width], width);
            std::string line = "2,048 tokens, " + model->name + ": from the reference, the layers " + Short(of_layers.worst) +
                               " (their angles allow " + Short(LayersMayBeOff(model->plan)) + ")";
            for (const auto& file : modules) {
                g_checking = file->Name() + ", 2,048 tokens, " + model->name;
                // In parts of 128 tokens, by three calls
                Runtime runtime(file, model->plan, {kLongText, 128, 2}, WeightsIn(model->weights));
                Difference difference;
                size_t read = 0;
                for (const size_t position : kLongScored) {
                    const std::vector<float> scores = runtime.Read(tokens, read, position + 1);
                    difference.Add(scores.data(), &reference[position * width], width);
                    read = position + 1;
                }
                line += ", " + file->Name() + " " + Short(difference.worst);
                Check(difference.Within(), g_checking + ": " + difference.Words());
                CheckMemory(runtime, model->plan, kLongText, g_checking);
            }
            std::cout << line << " (at most " << Short(kLimit) << ")\n";
        });
    Check(tried >= 8, "the models with rotary, sine and slope positions are tried at long positions: " + std::to_string(tried));
}

// ---------------------------------------------------------------------------------------------------------------
// A published model
// ---------------------------------------------------------------------------------------------------------------

struct TemporaryFolder {
    fs::path path = fs::temp_directory_path() / ("text_runtime_module_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TemporaryFolder() { fs::create_directories(path); }
    ~TemporaryFolder() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void CheckPublishedModel(const std::vector<ModuleFile>& modules, const fs::path& folder, const fs::path& plan_file) {
    // Opened the way the LM Generation panel opens one: the folder as a .cyxmodel, and that
    const TemporaryFolder temporary;
    const auto published = cyxwiz::LookAtPublishedModel(folder / "model.safetensors");
    if (!Check(published.found && published.problem.empty(), "the published model can be imported: " + published.problem + " " + published.remedy)) return;
    (void)cyxwiz::ImportPublishedModel(published, {0, temporary.path / "model.cyxmodel"});
    cyxwiz::LanguageModelLoadRequest request;
    request.source = cyxwiz::LanguageModelLoadRequest::Source::Package;
    request.package_path = (temporary.path / "model.cyxmodel").string();
    const auto loaded = cyxwiz::LoadLanguageModel(request, {}, {});
    cyxwiz::SequentialModel* layers = loaded.model ? loaded.model->AsSequentialModel() : nullptr;
    if (!Check(layers != nullptr, "the published model is a stack of layers")) return;
    layers->SetTraining(false);
    const cyxwiz::TextPlanMade made = cyxwiz::MakeTextPlan(*layers);
    if (!Check(made.made, "the published model has a plan: " + made.reason)) return;
    if (!plan_file.empty()) {
        std::ofstream out(plan_file, std::ios::binary | std::ios::trunc);
        out << made.plan.Text();
        out.close();
        if (Check(out.good(), "the plan is written")) std::cout << "The plan is in " << plan_file.string() << "\n";
    }

    const auto encode = [&](const cyxwiz::RenderedPreviewPrompt& prompt) { return loaded.tokenizer->Encode(prompt); };
    const auto prompt = cyxwiz::BuildLanguageModelPrompt(loaded.settings, {}, true, "Name three things that float on water, and say why each of them floats.",
                                                         encode, static_cast<size_t>(loaded.settings.context));
    if (!Check(prompt.error.empty() && prompt.ids.size() >= 12, "a prompt for the published model: " + prompt.error)) return;
    const Tokens& tokens = prompt.ids;
    const std::vector<float> scores = Numbers(loaded.model->Forward(cyxwiz::Tensor({1, tokens.size()}, tokens.data(), cyxwiz::DataType::Int64)));
    if (!Check(scores.size() == tokens.size() * made.plan.score_width, "the published model gives scores for every position")) return;
    const auto held = loaded.model->GetParameters();
    Weights weights;
    for (const auto& weight : made.plan.weights) weights[weight.name] = Numbers(held.at(weight.name));
    const Rounding rounding = RoundingOf(made.plan, weights, tokens);
    std::cout << "The published model in double precision: scores of at most " << Short(LargestApart(rounding.scores, std::vector<double>(scores.size())))
              << "; the layers are at most " << Short(LargestApart(rounding.scores, {scores.begin(), scores.end()}))
              << " from them; rounding in single precision has a standard deviation of " << Short(rounding.spread) << ", so two ways to read may differ by "
              << Short(rounding.SameLimit()) << "\n";
    Check(rounding.spread > 0.0 && rounding.SameLimit() < kShows, "rounding moves the published model's scores, and by less than another setting would: " +
                                                                      Short(rounding.SameLimit()));
    for (const auto& file : modules)
        Try(file->Name() + ", the published model", [&] {
            Tally tally;
            Runtime runtime(file, made.plan, {tokens.size(), 0, 0}, WeightsIn(weights));
            CheckText(runtime, "the published model", tokens, scores, made.plan.score_width, tally, &rounding);
            CheckMemory(runtime, made.plan, tokens.size(), g_checking);
            std::cout << file->Name() << ", the published model: " << made.plan.ops.size() << " operations, " << tokens.size() << " tokens, at most "
                      << Short(tally.from_layers.difference) << " from the layers, " << Short(tally.from_itself.difference)
                      << " between two ways to read; from double precision " << Short(tally.whole_from_exact) << " read whole and "
                      << Short(tally.single_from_exact) << " one token at a time\n";
        });
    if (modules.empty()) std::cout << "The published model: its plan has " << made.plan.ops.size() << " operations; no module to compare\n";
}

extern "C" void SayWhere(int) {
    std::fprintf(stderr, "FAILED: the program was ended at: %s\n", g_checking.c_str());
    std::fflush(stderr);
}

int Run(int argc, char** argv) {
    std::map<std::string, std::string> asked;
    for (int i = 1; i < argc; i += 2) {
        const std::string option = argv[i];
        if (i + 1 >= argc || (option != "--write-cases" && option != "--modules" && option != "--write-plan")) {
            std::cerr << "Usage: test_text_runtime_module [--modules <folder>] [--write-plan <file>] | --write-cases <folder>\n";
            return 2;
        }
        asked[option] = argv[i + 1];
    }
    const std::vector<Case> cases = Cases();
    std::vector<std::unique_ptr<Model>> models;
    Try("the order of a weight's numbers", CheckOrder);
    for (const Case& from : cases) Try("the case " + from.label, [&] { models.push_back(Make(from)); });
    if (asked.count("--write-cases")) return WriteCases(models, asked["--write-cases"]);

    CheckCaseFiles(CaseFiles(models), CYXWIZ_TEXT_RUNTIME_CASES);
    std::vector<ModuleFile> modules;
    Try("the module files", [&] {
        modules = UsableModules(asked.count("--modules") ? fs::path(asked["--modules"]) : cyxwiz::core::ExecutableDirectory());
    });
    CheckModules(modules, models);
    CheckLongPositions(modules, cases);
    const char* folder = std::getenv("CYXWIZ_PUBLISHED_LM_DIR");
    if (folder && *folder) Try("the published model", [&] { CheckPublishedModel(modules, folder, asked["--write-plan"]); });
    else {
        std::cout << "A published model: skipped (set CYXWIZ_PUBLISHED_LM_DIR)\n";
        Check(!asked.count("--write-plan"), "--write-plan needs a published model: set CYXWIZ_PUBLISHED_LM_DIR");
    }
    if (g_failures) {
        std::cerr << g_failures << " of " << g_checks << " checks failed\n";
        return 1;
    }
    std::cout << "The text runtime module: " << g_checks << " checks\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGABRT, SayWhere);
    try {
        return Run(argc, argv);
    } catch (const std::exception& thrown) {
        std::cerr << "FAILED: " << g_checking << ": " << thrown.what() << "\n";
        return 1;
    }
}
