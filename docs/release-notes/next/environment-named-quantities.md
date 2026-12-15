kind: added
area: extending
page: sdk/plugin-api-reference.md

**An environment plugin can list what it can measure, by name.** `PluginEnvironmentInfo::quantities` names each quantity with its size and unit, and `IEnvironmentBatch::SelectQuantities`, `QuantityWidth` and `ReadQuantities` give the selected ones for every copy after a reset or a step, with the values an ended episode ended on. `cyxwiz-plugin-check` verifies them, and the built-in Cart Pole lists its own. All of it is optional and part of plugin API 1.7; the Engine's training does not read quantities in this version.
