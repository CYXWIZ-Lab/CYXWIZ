kind: removed
area: extending
page: sdk/plugin-api-reference.md

The `signature` field of `plugin.json` is retired. It was checked against a key that was never set, so no signature could verify and a plugin that carried one was refused. The Engine no longer reads it: a `plugin.json` that still has it loads, the field ignored like any unknown field. Installed add-ons stay checked against their signed package; any other plugin loads as a developer plugin, *Developer plugin, not signed* on its Plugin Manager card and in the log. For plugin developers: `PluginManifest::signature` is gone from the SDK's `plugin_types.h`; drop any line that sets it. The manifest changed shape, so the plugin API is now 1.5 and every C++ plugin must be rebuilt against this SDK: the Engine refuses a plugin built before 1.5 (*The plugin was built with api=1.4; this Engine with api=1.5*) instead of reading its manifest wrongly. Set `"api_version": "1.5.0"` in `plugin.json`.
