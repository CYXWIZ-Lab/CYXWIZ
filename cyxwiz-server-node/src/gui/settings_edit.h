// settings_edit.h - the settings page between the node's file and its owner, who may be
// typing while the file changes
#pragma once

#include "daemon.pb.h"

namespace cyxwiz::servernode::gui {

bool Same(const cyxwiz::daemon::GetConfigResponse& a, const cyxwiz::daemon::GetConfigResponse& b);
// The settings as the node has them `now`, with those that the owner made different on
// the page from what they `were`
cyxwiz::daemon::GetConfigResponse WithChanges(cyxwiz::daemon::GetConfigResponse now, const cyxwiz::daemon::GetConfigResponse& were,
                                              const cyxwiz::daemon::GetConfigResponse& edited);

}  // namespace cyxwiz::servernode::gui
