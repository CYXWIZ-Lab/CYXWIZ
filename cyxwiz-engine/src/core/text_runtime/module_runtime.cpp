#include "core/text_runtime/module_runtime.h"

#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace cyxwiz {
namespace {

cyxwiz_text_runtime_options Options(const ModuleRuntimeSettings& settings) {
    cyxwiz_text_runtime_options options{};
    options.struct_bytes = sizeof options;
    options.threads = settings.threads;
    options.positions = settings.positions;
    options.longest_part = settings.longest_part;
    return options;
}

// What the module said of a call
struct Words {
    char text[1024] = {};
    std::string Or(const char* other) const { return text[0] ? text : other; }
};

// A caller's cancel, asked from C: what it throws is kept and thrown on this side.
struct Cancel {
    const std::function<bool()>& asked;
    std::exception_ptr thrown;
    static int Ask(void* user) noexcept {
        auto& cancel = *static_cast<Cancel*>(user);
        try {
            return cancel.asked() ? 1 : 0;
        } catch (...) {
            cancel.thrown = std::current_exception();
            return 1;
        }
    }
};

}  // namespace

cyxwiz_text_runtime_sizes ModuleRuntime::Sizes(const TextModuleFile& file, const TextPlan& plan, const ModuleRuntimeSettings& settings) {
    const std::string text = plan.Text();
    const auto options = Options(settings);
    cyxwiz_text_runtime_sizes sizes{};
    sizes.struct_bytes = sizeof sizes;
    Words words;
    if (file.sizes_get(text.data(), text.size(), &options, &sizes, words.text, sizeof words.text) != CYXWIZ_TEXT_RUNTIME_OK)
        throw std::runtime_error(words.Or("The text runtime cannot run this model."));
    return sizes;
}

ModuleRuntime::ModuleRuntime(std::shared_ptr<const TextModuleFile> file, const TextPlan& plan, const ModuleRuntimeSettings& settings,
                             const TextWeights& weights)
    : file_(std::move(file)), score_width_(plan.score_width) {
    const std::string text = plan.Text();
    const auto options = Options(settings);
    Words words;
    if (file_->create(text.data(), text.size(), &options, &runtime_, words.text, sizeof words.text) != CYXWIZ_TEXT_RUNTIME_OK || !runtime_)
        throw std::runtime_error(words.Or("The text runtime cannot be made."));
    try {
        weights(plan, [&](const std::string& name, const std::vector<size_t>& shape, const float* numbers, size_t count) {
            const std::vector<uint64_t> sizes(shape.begin(), shape.end());
            words = {};
            if (file_->weight(runtime_, name.c_str(), sizes.data(), static_cast<uint32_t>(sizes.size()), CYXWIZ_TEXT_RUNTIME_FLOAT32, numbers,
                              static_cast<uint64_t>(count) * sizeof(float), words.text, sizeof words.text) != CYXWIZ_TEXT_RUNTIME_OK)
                throw std::runtime_error(words.Or(("The text runtime does not take the weight " + name + ".").c_str()));
        });
        words = {};
        if (file_->ready(runtime_, words.text, sizeof words.text) != CYXWIZ_TEXT_RUNTIME_OK)
            throw std::runtime_error(words.Or("The text runtime did not get every weight."));
        const auto facts = Counters();
        bytes_ = facts.weights_bytes + facts.cache_bytes + facts.working_bytes;
        tokens_.reserve(static_cast<size_t>(settings.positions));  // no memory is taken while it writes
    } catch (...) {
        file_->destroy(runtime_);
        throw;
    }
}

ModuleRuntime::~ModuleRuntime() { file_->destroy(runtime_); }

bool ModuleRuntime::Next(const int64_t* tokens, size_t count, size_t at, std::vector<float>& scores, const std::function<bool()>& cancel) {
    scores.resize(score_width_);
    Words words;
    Cancel asked{cancel, nullptr};
    const int status = file_->next(runtime_, tokens, count, at, scores.data(), scores.size(), cancel ? &Cancel::Ask : nullptr, &asked, words.text, sizeof words.text);
    switch (status) {
        case CYXWIZ_TEXT_RUNTIME_OK:
            tokens_.resize(at);
            tokens_.insert(tokens_.end(), tokens, tokens + count);
            return true;
        case CYXWIZ_TEXT_RUNTIME_REFUSED:
            throw std::invalid_argument(words.Or("The text runtime refused the text."));
        case CYXWIZ_TEXT_RUNTIME_CANCELLED:
            tokens_.clear();
            if (asked.thrown) std::rethrow_exception(asked.thrown);
            return false;
        default:
            tokens_.clear();
            throw std::runtime_error(words.Or("The text runtime failed while it read the text."));
    }
}

void ModuleRuntime::Clear() {
    file_->clear(runtime_);
    tokens_.clear();
}

cyxwiz_text_runtime_facts ModuleRuntime::Counters() const {
    cyxwiz_text_runtime_facts facts{};
    facts.struct_bytes = sizeof facts;
    file_->facts_get(runtime_, &facts);
    return facts;
}

}  // namespace cyxwiz
