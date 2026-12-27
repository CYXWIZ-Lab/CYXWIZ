#pragma once

// A prompt as token ids, and where a reply stops: the rules the LM Generation
// panel, the samples made during training and the inference server share.

#include "training_generation_preview_settings.h"

#include <cyxwiz/tokenizer.h>

#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz {

// The special tokens of the chat template count; the same characters in a
// message are text. Without a template (continuation) they count in the text.
std::vector<int> GenerationPromptTokens(const Tokenizer& tokenizer, const RenderedPreviewPrompt& prompt);

// The same for the model's input. Throws when the prompt holds the padding
// token, unless that is also the end token, as in some published models.
std::vector<int64_t> EncodeGenerationPrompt(const Tokenizer& tokenizer, const RenderedPreviewPrompt& prompt);

// The id of `text` when it is one token that decoding leaves out, as an end marker is; else -1.
int64_t HiddenTokenId(const Tokenizer& tokenizer, const std::string& text);

// Stop texts, found in the decoded reply or, for a token decoding leaves out, by its id.
class GenerationStops {
public:
    GenerationStops(const Tokenizer& tokenizer, std::vector<std::string> texts);
    bool Empty() const { return texts_.empty(); }
    // The one reached by the reply so far (`last` its newest token, `text` all of it decoded); null: none.
    const std::string* Reached(int64_t last, const std::string& text) const;

private:
    std::vector<std::string> texts_;
    std::vector<int64_t> ids_;
};

}  // namespace cyxwiz
