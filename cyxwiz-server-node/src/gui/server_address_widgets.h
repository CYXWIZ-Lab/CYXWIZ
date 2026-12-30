// server_address_widgets.h - what lies under a server address: each service, where it
// is and whether it answers, and the server's own certificate authority. The settings
// and the sign-in's dialog draw them the same way.
#pragma once

#include "common/server_address_view.h"
#include "common/server_ca_view.h"

#include <string>

namespace cyxwiz::servernode::gui {

// Without the spaces around it, as an address or a path is typed
std::string Trimmed(const std::string& text);

void RenderServerRows(const cyxwiz::protocol::ServerAddressView& view);

// Only an https:// address has one. True when `file` changed: this window then trusts it
// at once, to see whether the server answers. The node does so with its settings.
bool EditServerCa(cyxwiz::protocol::ServerCaViewCache& cache, const std::string& address, std::string& file);

}  // namespace cyxwiz::servernode::gui
