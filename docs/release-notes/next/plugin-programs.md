kind: added
area: extending
page: sdk/plugin-api-reference.md

A plugin can now bring a program of its own, such as an editor with its own window, and start it from its panel (plugin API 1.8). `plugin.json` lists each program under `programs`, and `PluginContext::GetPrograms()` starts it, tells whether it runs, brings its window to the front and stops it, with no console window. A program marked `stays_open` stays open when the Engine closes, so unsaved work in it is safe; any other ends with the Engine. The Engine asks you first: the permission is now called **Start Programs**. Plugins built for API 1.7 still load.
