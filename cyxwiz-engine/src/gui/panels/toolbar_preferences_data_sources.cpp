// Preferences > Data sources (TOFIX268 slice 268.1): the user's own tokens for
// downloading datasets, kept in the system's own store
// (core/credential_store.h), and the size from which a download asks first.
// The words and states come from core/data_sources_presentation. A token is
// only here from typing it until it is saved or the page is left, and while
// Test asks its provider.

#include "toolbar.h"

#include "../../core/engine_config.h"
#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_platform.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Only its declarations, for the undo record of a text field: imgui_internal.h
// has set what it needs, and the functions come with
// IMSTB_TEXTEDIT_IMPLEMENTATION, in ImGui itself.
namespace ImStb {
#include <imstb_textedit.h>
}

namespace cyxwiz {
namespace {

namespace view = cyxwiz::data_sources_view;

constexpr float kMinFieldWidth = 120.0f;
constexpr uint64_t kMaxTestAnswerBytes = 1024 * 1024;

// Runs off the GUI thread; the secret is overwritten when it ends. `closing`
// ends it before its next step, at the latest after one of the waits below.
hub::TokenCheck TestToken(hub::Provider provider, core::Secret secret, std::shared_ptr<const std::atomic<bool>> closing) {
    HttpsAccess access;
    access.token = secret.View();
    access.token_hosts = hub::ProviderHosts(provider);
    access.connect_timeout_seconds = 5;
    access.read_timeout_seconds = 15;
    const auto go_on = [&closing](uint64_t, uint64_t) { return !closing->load(); };
    return hub::ReadTokenCheck(provider, FetchText(hub::TokenCheckRequest(provider), access, kMaxTestAnswerBytes, go_on));
}

bool HasEnded(const std::future<hub::TokenCheck>& test) {
    return test.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

void Muted(const char* text) { ImGui::TextColored(ui::CurrentTokens().text_dim, "%s", text); }

void Heading(const char* title) {
    ImGui::Spacing();
    ImGui::Spacing();
    ui::CardTitle(title);
}

// Words that wrap one by one, so a link among them wraps with the rest.
// `joined`: the first follows the item before it without a space.
void FlowWords(ui::FlowRow& row, std::string_view words, bool joined = false) {
    while (!words.empty()) {
        const size_t end = (std::min)(words.find(' '), words.size());
        const std::string word(words.substr(0, end));
        words.remove_prefix((std::min)(end + 1, words.size()));
        if (joined) ImGui::SameLine(0.0f, 0.0f);
        else row.Next(ImGui::CalcTextSize(word.c_str()).x);
        joined = false;
        Muted(word.c_str());
    }
}

// What a token is for, with a link to the page that makes one
void HelpLine(const view::Provider& provider) {
    const ImVec2 spacing(ImGui::CalcTextSize(" ").x, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, spacing);
    ui::FlowRow row;
    FlowWords(row, provider.help);
    row.Next(ImGui::CalcTextSize(provider.link_text).x);
    if (ui::InlineLink(provider.link_text)) ui::OpenUrl(provider.url);
    ui::Tooltip((std::string("Opens ") + provider.url + " in your web browser").c_str());
    FlowWords(row, provider.help_after, true);
    ImGui::PopStyleVar();
    ImGui::Spacing();
}

// ImGui keeps copies of the text field used last. A token must not stay in
// them either: a crash dump would hold it. A field being typed in is left
// alone, unless the page is left: then the typing ends first, so that ImGui
// works with none of this any more.
void WipeTextFieldCopies(bool leaving) {
    ImGuiContext& g = *ImGui::GetCurrentContext();
    if (g.ActiveId != 0 && g.ActiveId == g.InputTextState.ID) {
        if (!leaving) return;
        ImGui::ClearActiveID();  // makes one more copy, which is among those below
    }
    for (ImVector<char>* copy : {&g.InputTextState.TextA, &g.InputTextState.TextToRevertTo,
                                 &g.InputTextState.CallbackTextBackup, &g.InputTextDeactivatedState.TextA})
        core::WipeMemory(copy->Data, static_cast<size_t>(copy->Capacity));
    // What was typed over or deleted, kept for undo
    if (g.InputTextState.Stb) {
        auto& replaced = g.InputTextState.Stb->undostate.undo_char;
        core::WipeMemory(replaced, sizeof(replaced));
    }
    // The copies are no field's now: ImGui would else offer the wiped record
    // for undo, or write the wiped text back into the field
    g.InputTextState.ID = 0;
    g.InputTextState.TextLen = 0;
    g.InputTextDeactivatedState.ID = 0;
}

}  // namespace

void ToolbarPanel::LoadDataSources() {
    const auto providers = view::Providers();
    data_source_fields_ = std::vector<DataSourceField>(providers.size());
    for (size_t i = 0; i < providers.size(); ++i) {
        DataSourceField& field = data_source_fields_[i];
        const core::CredentialRead read = core::SystemCredentialStore().Read(providers[i].credential);
        field.token = view::DescribeToken(read.secret.View());
        if (read.state != core::CredentialRead::State::Failed) continue;
        field.token.state = view::Token::State::Unreadable;
        field.error = read.error;
        spdlog::warn("Preferences > Data sources > {}: {}", providers[i].name, field.error);
    }
}

void ToolbarPanel::LeaveDataSources() {
    if (data_source_fields_.empty()) return;
    for (DataSourceField& field : data_source_fields_) {
        core::WipeMemory(field.typed.data(), field.typed.size());
        DropTokenTest(field);
    }
    WipeTextFieldCopies(true);
    data_source_fields_.clear();
}

void ToolbarPanel::StartTokenTest(const data_sources_view::Provider& provider, DataSourceField& field) {
    field.tested = {};
    core::CredentialRead read = core::SystemCredentialStore().Read(provider.credential);
    field.error = read.error;
    if (read.state == core::CredentialRead::State::Found)
        field.test = std::async(std::launch::async, TestToken, provider.source, std::move(read.secret), closing_);
    else  // it was there when the page opened
        field.token.state = read.state == core::CredentialRead::State::Failed ? view::Token::State::Unreadable
                                                                              : view::Token::State::None;
}

void ToolbarPanel::DropTokenTest(DataSourceField& field) {
    field.tested = {};
    std::erase_if(dropped_token_tests_, HasEnded);
    if (field.test.valid()) dropped_token_tests_.push_back(std::move(field.test));
}

void ToolbarPanel::RenderDataSource(const data_sources_view::Provider& provider, DataSourceField& field) {
    const ui::Tokens& t = ui::CurrentTokens();
    core::CredentialStore& store = core::SystemCredentialStore();
    if (field.test.valid() && HasEnded(field.test)) field.tested = field.test.get();
    const view::View v = view::Build(provider, {field.token, !view::TypedToken(field.typed.data()).empty(),
                                                store.KeptIn(), store.OutlivesSession(), field.test.valid(),
                                                field.tested});
    ImGui::PushID(provider.id);
    Heading(provider.name);
    ImGui::SameLine(0.0f, t.space_lg);
    switch (field.token.state) {
        case view::Token::State::Saved: ui::StatusText(ui::Status::Verified, v.status.c_str()); break;
        case view::Token::State::None: Muted(v.status.c_str()); break;
        case view::Token::State::Unreadable: ImGui::TextColored(t.caution, "%s", v.status.c_str()); break;
    }

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(view::kTokenLabel);
    ImGui::SameLine();
    const float buttons = ui::ButtonWidth("Save", ui::ButtonSize::Regular) +
                          ui::ButtonWidth("Test", ui::ButtonSize::Regular) +
                          ui::ButtonWidth("Remove", ui::ButtonSize::Regular) + ImGui::GetStyle().ItemSpacing.x * 3.0f;
    const float room = ImGui::GetContentRegionAvail().x;
    // In a narrow dialog the buttons go under the field, so none is cut off
    const bool one_row = room >= kMinFieldWidth + buttons;
    ImGui::SetNextItemWidth(one_row ? room - buttons : room);
    bool save = ImGui::InputTextWithHint("##token", v.placeholder.c_str(), field.typed.data(), field.typed.size(),
                                         ImGuiInputTextFlags_Password | ImGuiInputTextFlags_EnterReturnsTrue);
    ui::Tooltip(v.field_tip.c_str());
    if (one_row) ImGui::SameLine();
    save |= ui::SecondaryButton("Save", v.can_save, v.save_tip.c_str(), ui::ButtonSize::Regular);
    if (v.can_save) ui::Tooltip(v.save_tip.c_str());
    ImGui::SameLine();
    const bool test = ui::SecondaryButton("Test", v.can_test, v.test_tip.c_str(), ui::ButtonSize::Regular);
    if (v.can_test) ui::Tooltip(v.test_tip.c_str());
    ImGui::SameLine();
    const bool remove = ui::DangerButton("Remove", v.can_remove, v.remove_tip.c_str(), ui::ButtonSize::Regular);
    if (v.can_remove) ui::Tooltip(v.remove_tip.c_str());

    save = save && v.can_save;
    if (save) {
        const std::string_view token = view::TypedToken(field.typed.data());
        field.error = store.Save(provider.credential, token);
        // When it could not be saved, it stays to be tried again
        if (field.error.empty()) {
            field.token = view::DescribeToken(token);
            core::WipeMemory(field.typed.data(), field.typed.size());
            WipeTextFieldCopies(false);
        }
        DropTokenTest(field);
    } else if (test) {
        StartTokenTest(provider, field);
    } else if (remove) {
        field.error = store.Remove(provider.credential);
        if (field.error.empty()) field.token = {};
        DropTokenTest(field);
    }
    if ((save || test || remove) && !field.error.empty())
        spdlog::warn("Preferences > Data sources > {}: {}", provider.name, field.error);

    if (!field.error.empty()) ImGui::TextColored(t.error, ICON_FA_TRIANGLE_EXCLAMATION " %s", field.error.c_str());
    switch (v.test) {
        case view::TestState::None: break;
        case view::TestState::Running: Muted(v.test_line.c_str()); break;
        case view::TestState::Works: ui::StatusText(ui::Status::Verified, v.test_line.c_str()); break;
        case view::TestState::Failed: ImGui::TextColored(t.caution, "%s", v.test_line.c_str()); break;
    }
    HelpLine(provider);
    ImGui::PopID();
}

void ToolbarPanel::RenderDataSourcesTab() {
    if (data_source_fields_.empty()) LoadDataSources();
    ImGui::Spacing();
    Muted(view::kIntro);
    const auto providers = view::Providers();
    for (size_t i = 0; i < providers.size(); ++i) RenderDataSource(providers[i], data_source_fields_[i]);

    Heading(view::kDownloadsTitle);
    auto& config = core::EngineConfig::Instance();
    int gb = config.DownloadAskAboveGb();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(view::kLimitBefore);
    ImGui::SameLine();
    if (ui::NumberField("##ask_above_gb", &gb, core::EngineConfig::kMinDownloadAskAboveGb,
                        core::EngineConfig::kMaxDownloadAskAboveGb, 1, 60.0f, view::kLimitTip)) {
        config.SetDownloadAskAboveGb(gb);
        config.Save();
    }
    ImGui::SameLine();
    ImGui::TextUnformatted(view::kLimitUnit);
    Muted(view::kLimitNote);

    Heading(view::kKeptTitle);
    const core::CredentialStore& store = core::SystemCredentialStore();
    ImGui::TextUnformatted(view::KeptLine(store.KeptIn(), store.OutlivesSession()).c_str());
    Muted(view::kKeptNote);
}

}  // namespace cyxwiz
