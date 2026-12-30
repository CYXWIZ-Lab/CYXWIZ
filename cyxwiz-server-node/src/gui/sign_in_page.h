// sign_in_page.h - the card of a node that is signed out. The node signs itself in:
// with a code that its owner allows on the website, or with an email and a password.
// The words are made in core/node_window_presentation.
#pragma once

#include "common/server_ca_view.h"
#include "gui/server_probe.h"
#include "gui/texture.h"
#include "ipc/node_watch.h"

#include <string>

namespace cyxwiz::servernode::gui {

class SignInPage {
public:
    explicit SignInPage(ipc::NodeWatch& node) : node_(node) {}
    ~SignInPage();
    // `can_go_back`: the node is signed in, and its owner wants another account. True:
    // the owner went back.
    bool Render(const Texture& logo, bool can_go_back);
    // The card is not shown any more: what was typed goes, and a code counts no more
    void Leave();

private:
    void Fields();
    void ShowCode(const core::SignInView& card);
    void Server(const core::SignInView& card);
    void AskForServer();
    void ServerDialog();
    void SignIn();

    ipc::NodeWatch& node_;
    char email_[256] = "";
    char password_[256] = "";
    bool password_shown_ = false;
    bool fields_shown_ = false;  // in the frame before
    double copied_at_ = -10.0;

    ServerProbe server_;  // the one the node uses
    ServerProbe typed_;   // the one in the dialog
    char address_[512] = "";
    std::string ca_file_, node_ca_file_;  // the dialog's, and the one the node trusts
    cyxwiz::protocol::ServerCaViewCache ca_;
    std::string change_problem_;
    bool changing_ = false;      // the node is asked for its server, or gets another
    bool server_known_ = false;  // what the node has now: without it, a change could undo some of it
    double ask_again_ = 0.0;
    bool dialog_asked_ = false, dialog_done_ = false;
};

}  // namespace cyxwiz::servernode::gui
