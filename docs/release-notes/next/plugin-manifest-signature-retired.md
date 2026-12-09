kind: removed
area: extending
page: sdk/plugin-api-reference.md

The `signature` field of `plugin.json` is retired. It was checked against a key that was never set, so no signature could verify and a plugin that carried one was refused. The Engine no longer reads it: a `plugin.json` that still has it loads, the field ignored like any unknown field. Installed add-ons stay checked against their signed package; any other plugin loads as a developer plugin, *Developer plugin, not signed* on its Plugin Manager card and in the log. For plugin developers: `PluginManifest::signature` is gone from the SDK's `plugin_types.h`; drop any line that sets it.
