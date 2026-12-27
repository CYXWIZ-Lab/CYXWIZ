#include "generation_prompt.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

std::vector<int> GenerationPromptTokens(const Tokenizer& tokenizer, const RenderedPreviewPrompt& prompt) {
    const bool continuation = std::none_of(prompt.segments.begin(), prompt.segments.end(),
                                           [](const RenderedPreviewSegment& segment) { return segment.from_template; });
    std::vector<TextPart> parts;
    for (const auto& segment : prompt.segments) parts.push_back({segment.text, continuation || segment.from_template});
    return tokenizer.EncodeParts(parts);
}

std::vector<int64_t> EncodeGenerationPrompt(const Tokenizer& tokenizer, const RenderedPreviewPrompt& prompt) {
    const auto encoded = GenerationPromptTokens(tokenizer, prompt);
    const int pad = tokenizer.GetPadId();
    if (pad >= 0 && pad != tokenizer.GetEosId() && std::find(encoded.begin(), encoded.end(), pad) != encoded.end())
        throw std::invalid_argument("The text encodes to the padding token");
    return {encoded.begin(), encoded.end()};
}

int64_t HiddenTokenId(const Tokenizer& tokenizer, const std::string& text) {
    const auto& vocabulary = tokenizer.GetVocabulary();
    const int id = vocabulary.WordToIndex(text);  // the unknown token when it has none
    return id >= 0 && vocabulary.IndexToWord(id) == text && tokenizer.Decode({id}).empty() ? id : -1;
}

GenerationStops::GenerationStops(const Tokenizer& tokenizer, std::vector<std::string> texts) : texts_(std::move(texts)) {
    for (const auto& text : texts_) ids_.push_back(HiddenTokenId(tokenizer, text));
}

const std::string* GenerationStops::Reached(int64_t last, const std::string& text) const {
    for (size_t i = 0; i < texts_.size(); ++i)
        if ((ids_[i] >= 0 && last == ids_[i]) || text.find(texts_[i]) != std::string::npos) return &texts_[i];
    return nullptr;
}

}  // namespace cyxwiz
