// Preferences > Data sources (TOFIX268): the words and buttons of each
// provider's token in every state, and the settings of the download limit and
// the last provider. The settings are this test process's own, never the
// user's (tests/support/scratch_user_folders.cpp).
#include "core/credential_store.h"
#include "core/data_sources_presentation.h"
#include "core/engine_config.h"
#include "core/user_folders.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace {

using namespace cyxwiz::data_sources_view;
using cyxwiz::core::EngineConfig;

constexpr std::string_view kLongToken = "KGAT_0123456789abc4f1c";

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

Input OnWindows(Token token, bool typed) { return {std::move(token), typed, "Windows Credential Manager", true}; }

const Provider& Kaggle() { return Providers()[0]; }

void CheckProviders() {
    Check(Providers().size() == 2, "two providers");
    const Provider& kaggle = Providers()[0];
    const Provider& hugging_face = Providers()[1];
    Check(kaggle.name == std::string("Kaggle") && hugging_face.name == std::string("Hugging Face"), "Kaggle comes first");
    Check(kaggle.credential == std::string(cyxwiz::core::kKaggleTokenName) &&
              hugging_face.credential == std::string(cyxwiz::core::kHuggingFaceTokenName) &&
              kaggle.credential != std::string(hugging_face.credential),
          "each provider's token has the store's name for it");
    for (const Provider& p : Providers()) {
        Check(p.url == "https://" + std::string(p.link_text) || p.url == "https://www." + std::string(p.link_text),
              std::string("the link opens the page it names: ") + p.name);
        Check(p.id == std::string(cyxwiz::hub::ProviderId(p.source)) && p.name == std::string(cyxwiz::hub::ProviderName(p.source)),
              std::string("it is the same provider to a download: ") + p.name);
    }
    Check(std::string(kaggle.help) + " " + kaggle.link_text + kaggle.help_after ==
              "Public datasets need no token. A competition's files, or a private dataset, need one from "
              "kaggle.com/settings, under API",
          "Kaggle's help line");
    Check(std::string(hugging_face.help) + " " + hugging_face.link_text + hugging_face.help_after ==
              "Public datasets need no token. A gated or private one needs a read token from "
              "huggingface.co/settings/tokens",
          "Hugging Face's help line");
}

void CheckTokens() {
    Check(DescribeToken("").state == Token::State::None, "no token");
    const Token saved = DescribeToken(kLongToken);
    Check(saved.state == Token::State::Saved && saved.ending == "4f1c", "a long token shows its last four letters");
    Check(DescribeToken("abcdefgh1234").ending == "1234", "12 letters are long enough to show four");
    const Token shorter = DescribeToken("abcdefg1234");
    Check(shorter.state == Token::State::Saved && shorter.ending.empty(), "11 letters show none");
    Check(DescribeToken("abcdefghijkl\xC3\xA9\xC3\xA9").ending.empty(), "an ending that is not plain letters is not shown");

    Check(TypedToken(" \t" + std::string(kLongToken) + "\r\n") == kLongToken, "a pasted token loses the spaces around it");
    Check(TypedToken("").empty() && TypedToken(" \n ").empty(), "spaces alone are nothing typed");
}

void CheckNoToken() {
    const View v = Build(Kaggle(), OnWindows({}, false));
    Check(v.status == "No token saved" && v.placeholder == "Paste the token", "nothing saved: " + v.status);
    Check(!v.can_save && v.save_tip == "Paste a token first", "Save waits for a token: " + v.save_tip);
    Check(!v.can_remove && v.remove_tip == "No token is saved", "nothing to remove: " + v.remove_tip);
    Check(Contains(v.field_tip, "Kaggle token") && Contains(v.field_tip, "hidden"), "field tooltip: " + v.field_tip);

    const View typed = Build(Kaggle(), OnWindows({}, true));
    Check(typed.can_save && typed.save_tip == "Keep the Kaggle token in Windows Credential Manager",
          "typed: Save is on: " + typed.save_tip);
    Check(!typed.can_remove && typed.status == "No token saved", "typed is not saved yet");
}

void CheckSavedToken() {
    const View v = Build(Kaggle(), OnWindows(DescribeToken(kLongToken), false));
    Check(v.status == "Saved, ends in 4f1c", "saved: " + v.status);
    Check(v.placeholder == "Paste a new token to replace the saved one", "saved: " + v.placeholder);
    Check(!v.can_save && v.can_remove, "saved: only Remove is on");
    Check(v.remove_tip == "Delete the saved Kaggle token from Windows Credential Manager", "Remove: " + v.remove_tip);
    for (const std::string& words : {v.status, v.placeholder, v.field_tip, v.save_tip, v.test_tip, v.remove_tip})
        Check(!Contains(words, "KGAT") && !Contains(words, "abc4f1c"), "no words hold more of the token: " + words);

    const View replacing = Build(Kaggle(), OnWindows(DescribeToken(kLongToken), true));
    Check(replacing.can_save && replacing.can_remove &&
              replacing.save_tip == "Replace the saved Kaggle token in Windows Credential Manager",
          "saved and typed: " + replacing.save_tip);

    Check(Build(Kaggle(), OnWindows(DescribeToken("short"), false)).status == "Saved", "a short token shows no letters");
}

void CheckUnreadableToken() {
    Token token;
    token.state = Token::State::Unreadable;
    const View v = Build(Providers()[1], OnWindows(token, false));
    Check(v.status == "The saved token could not be read", "unreadable: " + v.status);
    Check(!v.can_save && v.can_remove && Contains(v.remove_tip, "Hugging Face token"),
          "an unreadable token can still be removed: " + v.remove_tip);
    Check(!v.can_test && Contains(v.test_tip, "cannot be read"), "but not tested: " + v.test_tip);
}

// Test asks about the saved token, never about the typed one
void CheckTesting() {
    for (const bool typed : {false, true}) {
        const View none = Build(Kaggle(), OnWindows({}, typed));
        Check(!none.can_test && none.test_tip == "Save a token first", "nothing to test: " + none.test_tip);
        Check(none.test == TestState::None && none.test_line.empty(), "and nothing said about it");
        const View saved = Build(Kaggle(), OnWindows(DescribeToken(kLongToken), typed));
        Check(saved.can_test && saved.test_tip == "Ask Kaggle whether it accepts the saved token", "Test is on: " + saved.test_tip);
        Check(saved.test == TestState::None && saved.test_line.empty(), "no answer yet");
    }

    Input in = OnWindows(DescribeToken(kLongToken), false);
    in.tested = {true, "Works: Kaggle accepted the token."};
    View v = Build(Kaggle(), in);
    Check(v.can_test && v.test == TestState::Works && v.test_line == "Works: Kaggle accepted the token.", "it works: " + v.test_line);
    in.tested = {false, "Kaggle did not accept the token. Create a new one and save it here."};
    v = Build(Kaggle(), in);
    Check(v.can_test && v.test == TestState::Failed && v.test_line == in.tested.message, "it does not: " + v.test_line);
    in.testing = true;
    v = Build(Kaggle(), in);
    Check(!v.can_test && v.test_tip == "A test is running", "one test at a time: " + v.test_tip);
    Check(v.test == TestState::Running && v.test_line == "Testing...", "a new test takes the place of the last answer: " + v.test_line);
    Check(v.can_remove, "Remove does not wait for a test");
}

void CheckWhereKept() {
    Check(KeptLine("Windows Credential Manager", true) == "Windows Credential Manager", "Windows' store");
    Check(KeptLine("the macOS Keychain", true) == "The macOS Keychain", "a line starts with a capital");

    const auto memory = cyxwiz::core::MakeInMemoryCredentialStore();
    const std::string line = KeptLine(memory->KeptIn(), memory->OutlivesSession());
    Check(line == "The Engine's memory, for this session only: you will be asked again after a restart",
          "a session's store says it forgets: " + line);
    const View v = Build(Kaggle(), {{}, true, memory->KeptIn(), memory->OutlivesSession()});
    Check(v.save_tip == "Keep the Kaggle token in the Engine's memory, for this session only",
          "and so does Save: " + v.save_tip);
}

// The limit is kept within its bounds, whoever sets it, and saved.
void CheckLimit() {
    EngineConfig& config = EngineConfig::Instance();
    Check(config.DownloadAskAboveGb() == 2, "2 GB to begin with");
    config.SetDownloadAskAboveGb(0);
    Check(config.DownloadAskAboveGb() == EngineConfig::kMinDownloadAskAboveGb, "not under the smallest limit");
    config.SetDownloadAskAboveGb(1000000);
    Check(config.DownloadAskAboveGb() == EngineConfig::kMaxDownloadAskAboveGb, "not over the largest limit");

    const auto path = cyxwiz::UserConfigDir() / "data_sources_test.json";
    config.SetDownloadAskAboveGb(25);
    Check(config.Save(path), "the settings save");
    config.SetDownloadAskAboveGb(EngineConfig::kDefaultDownloadAskAboveGb);
    Check(config.Load(path) && config.DownloadAskAboveGb() == 25, "the limit survives a save and load");

    std::ofstream(path) << R"({"data_sources": {"ask_above_gb": 50000}})";
    Check(config.Load(path) && config.DownloadAskAboveGb() == EngineConfig::kMaxDownloadAskAboveGb,
          "a limit out of range in the file is brought back into it");
    std::ofstream(path) << R"({"data_sources": {"ask_above_gb": "ten"}})";
    Check(config.Load(path) && config.DownloadAskAboveGb() == EngineConfig::kDefaultDownloadAskAboveGb,
          "a text in place of the number takes the default, and the settings still load");
    std::ofstream(path) << "{}";
    Check(config.Load(path) && config.DownloadAskAboveGb() == EngineConfig::kDefaultDownloadAskAboveGb,
          "settings from before the limit take the default");
    std::error_code error;
    std::filesystem::remove(path, error);
}

// Where a new Data Input's dialog starts
void CheckLastProvider() {
    EngineConfig& config = EngineConfig::Instance();
    Check(config.LastDownloadProvider().empty(), "no provider to begin with");
    const auto path = cyxwiz::UserConfigDir() / "data_sources_test.json";
    config.SetLastDownloadProvider("huggingface");
    Check(config.Save(path), "the settings save");
    config.SetLastDownloadProvider("");
    Check(config.Load(path) && config.LastDownloadProvider() == "huggingface", "the last provider survives a save and load");

    std::ofstream(path) << R"({"data_sources": {"last_provider": 3, "ask_above_gb": 25}})";
    Check(config.Load(path) && config.LastDownloadProvider().empty() && config.DownloadAskAboveGb() == 25,
          "a number in place of the name takes the default, and the other setting still loads");
    std::ofstream(path) << "{}";
    Check(config.Load(path) && config.LastDownloadProvider().empty(), "settings from before it take the default");
    std::error_code error;
    std::filesystem::remove(path, error);
}

}  // namespace

int main() {
    CheckProviders();
    CheckTokens();
    CheckNoToken();
    CheckSavedToken();
    CheckUnreadableToken();
    CheckTesting();
    CheckWhereKept();
    CheckLimit();
    CheckLastProvider();
    std::cout << "Data sources presentation passed\n";
    return 0;
}
