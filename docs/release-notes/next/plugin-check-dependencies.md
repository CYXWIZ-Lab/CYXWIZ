kind: changed
area: extending
page: sdk/plugin-api-reference.md

**`cyxwiz-plugin-check` checks a plugin that needs other plugins.** A plugin whose `plugin.json` lists `dependencies` is checked with those plugins running: the check starts each one first, from the folder given on the same command line, and unloads them afterwards. When a needed plugin is not among the folders, the failure names the folder to add. Before, such a plugin always failed with *which is not installed*.
