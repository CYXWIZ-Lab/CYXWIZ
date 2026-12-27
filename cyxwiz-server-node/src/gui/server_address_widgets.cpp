#include "gui/server_address_widgets.h"

#include "common/server_address.h"
#include "gui/look.h"
#include "gui/ui_buttons.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"

#include <imgui.h>
#include <nfd.h>

namespace cyxwiz::servernode::gui {

namespace proto = cyxwiz::protocol;
namespace ui = cyxwiz::ui;

namespace {

// The system's file dialog; empty when cancelled
std::string PickCaFile() {
    if (NFD_Init() != NFD_OKAY) return {};
    nfdu8char_t* out = nullptr;
    const nfdu8filteritem_t filters[] = {{"Certificates", "crt,pem,cer"}};
    std::string picked;
    if (NFD_OpenDialogU8(&out, filters, 1, nullptr) == NFD_OKAY && out) {
        picked = out;
        NFD_FreePathU8(out);
    }
    NFD_Quit();
    return picked;
}

}  // namespace

std::string Trimmed(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

void RenderServerRows(const proto::ServerAddressView& view) {
    const auto& t = ui::CurrentTokens();
    const float left = ImGui::GetCursorScreenPos().x, room = ImGui::GetContentRegionAvail().x, gap = Px(12.0f);
    const float name = Px(120.0f), word = Px(110.0f);
    for (const auto& row : view.rows) {
        SayIn(name, Face::Body, t.text, row.name);
        At(name + gap, left);
        SayIn(room - name - word - 2.0f * gap, Face::Mono, t.text_dim, row.address);
        At(room - word, left);
        const ImVec4& colour = row.reach == proto::ServiceReach::Reachable      ? t.success
                               : row.reach == proto::ServiceReach::NotReachable ? t.caution
                                                                                : t.text_dim;
        SayIn(word, Face::Body, colour, proto::ReachWord(row.reach));
    }
}

bool EditServerCa(proto::ServerCaViewCache& cache, const std::string& address, std::string& file) {
    const auto& t = ui::CurrentTokens();
    const auto ca = cache.Get(address, file);
    if (!ca.shown) return false;
    bool changed = false;
    Gap(12.0f);
    Say(Face::Body, t.text, "Certificate authority (optional)");
    Gap(5.0f);
    const float browse = ui::ButtonWidth("Browse...", ui::ButtonSize::Regular);
    const float clear = ca.empty ? 0.0f : WidthOf(Face::Body, "Clear") + Px(12.0f);
    std::string typed = file;
    if (EditLine("##ca", &typed, ImGui::GetContentRegionAvail().x - browse - Px(8.0f) - clear, "The server's ca.crt")) {
        file = Trimmed(typed);
        changed = true;
    }
    ImGui::SameLine(0.0f, Px(8.0f));
    if (ui::SecondaryButton("Browse...", true, nullptr, ui::ButtonSize::Regular, browse)) {
        if (const auto picked = PickCaFile(); !picked.empty()) {
            file = picked;
            changed = true;
        }
    }
    if (!ca.empty) {
        ImGui::SameLine(0.0f, Px(12.0f));
        ImGui::AlignTextToFramePadding();
        if (Link(Face::Body, "Clear")) {
            file.clear();
            changed = true;
        }
    }
    Gap(6.0f);
    if (!ca.problem.empty()) {
        Paragraph(Face::Small, t.warning, ca.problem);
    } else if (!ca.empty) {
        Paragraph(Face::Small, t.text_dim, ca.trusts);
        Paragraph(Face::Small, t.text_dim, "SHA-256 " + ca.fingerprint_short + ", " + ca.compare);
        ui::Tooltip(("SHA-256 " + ca.fingerprint).c_str());
    }
    Paragraph(Face::Small, t.text_dim, ca.leave_empty);
    if (changed) proto::SetServerCaFile(cache.Get(address, file).problem.empty() ? file : "");
    return changed;
}

}  // namespace cyxwiz::servernode::gui
