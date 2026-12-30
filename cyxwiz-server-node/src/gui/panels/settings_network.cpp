// settings_network.cpp - the settings' card of the server: the one address the node
// signs in and reports at, what is behind it and whether that answers, the server's
// own certificate authority, and the separate addresses for development. A node that
// was started with an address of its own shows that one: the settings do not count.
#include "gui/panels/settings_panel.h"

#include "common/server_address_view.h"
#include "core/node_options.h"
#include "gui/look.h"
#include "gui/server_address_widgets.h"
#include "gui/ui_buttons.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"

namespace cyxwiz::servernode::gui {

namespace proto = cyxwiz::protocol;
namespace ui = cyxwiz::ui;

void SettingsPanel::Server() {
    const auto& t = ui::CurrentTokens();
    Gap(18.0f);
    BeginCard("##server", ImGui::GetContentRegionAvail().x);
    Say(Face::Title, t.text_bright, "CyxWiz server");
    Gap(12.0f);
    const auto& status = node_.Answers().status;
    const auto options = core::OptionsOf(status.started().arguments());
    const std::string decided = core::ServerDecidedBy(options);
    if (decided.empty()) AddressFields();
    else Paragraph(Face::Body, t.text, decided + " Start it without this option to choose here.");
    Gap(10.0f);

    const std::string server = decided.empty() ? edited_.cyxwiz_server() : options.server;
    const std::string central = decided.empty() ? edited_.central_server_address() : status.central_server();
    const std::string accounts = decided.empty() ? edited_.auth_api_url() : status.accounts_address();
    auto view = proto::DescribeServerAddress(server, proto::ServiceSet::NodeServices);
    if (view.blank) view = proto::DescribeSeparateAddresses(central, "", accounts);
    if (!view.problem.empty()) {
        Paragraph(Face::Body, t.warning, view.problem);
    } else {
        Paragraph(Face::Body, t.text_dim, view.kind_line);
        Gap(6.0f);
        std::string key = server;
        if (view.usable) {
            probe_.Update(server, true);
        } else {
            probe_.UpdateSeparate(central, accounts);
            key = ServerProbe::SeparateKey(central, accounts);
        }
        proto::ApplyReach(view, probe_.ReachFor(key));
        RenderServerRows(view);
        Gap(4.0f);
        if (Link(Face::Small, "Check again")) probe_.Forget();
    }
    if (EditServerCa(ca_, server, *edited_.mutable_server_ca_file())) probe_.Forget();
    if (decided.empty()) SeparateAddresses();
    EndCard();
}

void SettingsPanel::AddressFields() {
    const auto& t = ui::CurrentTokens();
    Say(Face::Body, t.text, "Address");
    Gap(5.0f);
    std::string address = edited_.cyxwiz_server();
    if (EditLine("##address", &address, 0.0f)) {
        edited_.set_cyxwiz_server(Trimmed(address));
        probe_.Edited();
    }
    Gap(6.0f);
    const float left = ImGui::GetCursorScreenPos().x, right = left + ImGui::GetContentRegionAvail().x;
    float at = left;
    for (const auto& example : proto::ServerAddressExamples()) {
        const std::string text = std::string(example.label) + ": " + example.value;
        const float width = WidthOf(Face::Small, text);
        if (at > left && at + width <= right) At(at - left, left);
        else at = left;
        if (Link(Face::Small, text)) edited_.set_cyxwiz_server(example.value);
        at += width + Px(16.0f);
    }
}

void SettingsPanel::SeparateAddresses() {
    const auto& t = ui::CurrentTokens();
    Gap(12.0f);
    if (Link(Face::Small, separate_ ? "Hide the separate addresses" : "Separate addresses, for development")) separate_ = !separate_;
    if (!separate_) return;
    const bool counts = edited_.cyxwiz_server().empty();
    Gap(6.0f);
    Paragraph(Face::Small, t.text_dim, counts ? "They count because there is no address above." : "They count only while there is no address above.");
    Gap(8.0f);
    ImGui::BeginDisabled(!counts);
    Say(Face::Body, t.text, "Central server");
    Gap(5.0f);
    std::string text = edited_.central_server_address();
    if (EditLine("##central", &text, 0.0f)) {
        edited_.set_central_server_address(Trimmed(text));
        probe_.Edited();
    }
    Gap(8.0f);
    Say(Face::Body, t.text, "Accounts service");
    Gap(5.0f);
    text = edited_.auth_api_url();
    if (EditLine("##accounts", &text, 0.0f)) {
        edited_.set_auth_api_url(Trimmed(text));
        probe_.Edited();
    }
    ImGui::EndDisabled();
}

}  // namespace cyxwiz::servernode::gui
