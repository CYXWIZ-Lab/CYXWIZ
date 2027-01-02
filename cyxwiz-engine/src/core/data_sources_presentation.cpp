#include "data_sources_presentation.h"

#include "credential_store.h"
#include "node_executors/text_vectorizer_contract.h"

#include <algorithm>

namespace cyxwiz::data_sources_view {

namespace {

constexpr size_t kEndingLength = 4;

constexpr Provider kProviders[] = {
    {hub::Provider::Kaggle, "kaggle", "Kaggle", core::kKaggleTokenName,
     "Public datasets need no token. A competition's files, or a private dataset, need one from", "kaggle.com/settings",
     hub::kKaggleTokenPage, ", under API"},
    {hub::Provider::HuggingFace, "huggingface", "Hugging Face", core::kHuggingFaceTokenName,
     "Public datasets need no token. A gated or private one needs a read token from", "huggingface.co/settings/tokens",
     hub::kHuggingFaceTokenPage, ""},
};

}  // namespace

std::span<const Provider> Providers() { return kProviders; }

Token DescribeToken(std::string_view token) {
    Token described;
    if (token.empty()) return described;
    described.state = Token::State::Saved;
    if (token.size() < kMinLengthToShowEnding) return described;
    const std::string_view ending = token.substr(token.size() - kEndingLength);
    // Only plain letters: bytes cut out of a longer character are not text
    if (std::all_of(ending.begin(), ending.end(), [](char c) { return c > ' ' && c <= '~'; })) described.ending = ending;
    return described;
}

std::string_view TypedToken(std::string_view typed) { return text_vectorizer_contract::TrimAsciiWhitespace(typed); }

View Build(const Provider& provider, const Input& in) {
    const std::string token = std::string(provider.name) + " token";
    const std::string session = in.outlives_session ? "" : ", for this session only";
    View v;
    switch (in.token.state) {
        case Token::State::None:
            v.status = "No token saved";
            v.test_tip = "Save a token first";
            v.remove_tip = "No token is saved";
            break;
        case Token::State::Saved:
            v.status = in.token.ending.empty() ? "Saved" : "Saved, ends in " + in.token.ending;
            v.can_test = !in.testing;
            v.test_tip = in.testing ? "A test is running"
                                    : std::string("Ask ") + provider.name + " whether it accepts the saved token";
            v.remove_tip = "Delete the saved " + token + " from " + in.kept_in;
            break;
        case Token::State::Unreadable:
            v.status = "The saved token could not be read";
            v.test_tip = "The saved token cannot be read. Save it again first.";
            v.remove_tip = "Delete the saved " + token + " from " + in.kept_in;
            break;
    }
    if (in.testing) {
        v.test = TestState::Running;
        v.test_line = "Testing...";
    } else if (!in.tested.message.empty()) {
        v.test = in.tested.works ? TestState::Works : TestState::Failed;
        v.test_line = in.tested.message;
    }
    const bool saved = in.token.state != Token::State::None;
    v.placeholder = saved ? "Paste a new token to replace the saved one" : "Paste the token";
    v.field_tip = "Your own " + token + ". It is hidden while you type.";
    v.can_save = in.typed;
    v.save_tip = !in.typed ? "Paste a token first"
                 : saved   ? "Replace the saved " + token + " in " + in.kept_in + session
                           : "Keep the " + token + " in " + in.kept_in + session;
    v.can_remove = saved;
    return v;
}

std::string KeptLine(const std::string& kept_in, bool outlives_session) {
    std::string line = kept_in;
    if (!line.empty() && line[0] >= 'a' && line[0] <= 'z') line[0] = static_cast<char>(line[0] - 'a' + 'A');
    if (!outlives_session) line += ", for this session only: you will be asked again after a restart";
    return line;
}

}  // namespace cyxwiz::data_sources_view
