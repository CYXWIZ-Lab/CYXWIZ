#pragma once

// A plugin that is only environments: its library exports one function
// (CYXWIZ_ENVIRONMENT_PLUGIN_SYMBOL, plugin/environment_api.h) and no C++
// class. The Engine starts and stops it through an IPlugin of its own, so
// everything else (permissions, the Plugin Manager, the registries) sees one
// kind of plugin.

#include "environment_api.h"
#include "plugin_types.h"

namespace cyxwiz::plugin {

// `manifest`: its plugin.json, with plugin_dir set
IPlugin* CreateEnvironmentOnlyPlugin(const PluginManifest& manifest, CyxwizEnvironmentPluginFunction start);
void DestroyEnvironmentOnlyPlugin(IPlugin* plugin);

}  // namespace cyxwiz::plugin
