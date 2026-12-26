#pragma once

// One setting of an environment, drawn by its kind: a typed number, a checkbox,
// a segmented choice or chips. The Environment node's Properties and the
// Evaluate tab's conditions both draw it. Main thread only.

#include "../plugin/interfaces/i_environment_provider.h"

#include <string>

namespace gui {

// `value` as the plugin reads it. True when the user changed it. The caller
// draws the label and gives it an ImGui id of its own.
bool EnvironmentSettingField(const cyxwiz::plugin::PluginEnvironmentSetting& setting, std::string& value);

}  // namespace gui
