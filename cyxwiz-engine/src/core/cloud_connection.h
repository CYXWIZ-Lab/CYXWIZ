#pragma once

// The Engine's one CyxCloud gateway connection, where every screen finds it
// (TOFIX164 slice 4b). The Cloud Browser opens, owns and registers the client;
// the Data Input dialog takes owning request leases here. The browser also
// passes the connection to the main window's other cloud consumers.

#include <memory>
#include <string>

namespace network {
class DataStreamClient;
}

namespace cyxwiz::cloud {

// The registry observes the owner; each caller takes a lease for the full
// request. In-flight listings may finish after the browser has closed.
void SetClient(const std::shared_ptr<network::DataStreamClient>& client);
std::shared_ptr<network::DataStreamClient> Client();
// Clear only this owner's registration, without hiding a newer connection.
void ClearClient(const network::DataStreamClient* expected);

// The last connect failure's words ("" once a connect succeeded), for screens
// that say why there is no connection.
void SetLastConnectError(const std::string& text);
std::string LastConnectError();

}  // namespace cyxwiz::cloud
