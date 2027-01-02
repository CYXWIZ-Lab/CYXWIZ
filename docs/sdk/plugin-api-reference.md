---
title: Plugin API reference (C++)
description: Every type a C++ plugin sees, every plugin.json field and CMake name, and what the Engine does with each.
type: reference
area: sdk
audience: plugin-developer
status: stable
since: 1.0.7
owner: sdk
last_reviewed: 2026-11-25
related:
  - get-started/first-cpp-plugin.md
  - guides/trainable-nodes.md
  - sdk-contents.md
redirect_from:
  - ../extending/plugin-api-reference.md
---

Every type a C++ plugin sees, what the Engine does with it, and what works
today. For a walk-through read the [quickstart](get-started/first-cpp-plugin.md) and the
[developer guide](guides/trainable-nodes.md); for the rules a trainable
module must keep, the [node contract](../reference/graph-spec/node-contract.md).

> Checked against plugin API 1.9.0 and pycyxwiz 0.2.0.
> The CyxWiz SDK is version 0.2.

## 1. Headers

Include the plugin headers as `"plugin/..."` and the backend headers as
`<cyxwiz/...>`. They need only the C++ standard library. Every header the
SDK installs, with the types it declares, is listed in
[sdk-contents.md](sdk-contents.md); the tensor operations in
[tensor-operations.md](tensor-operations.md).

| Header | Holds |
|---|---|
| `plugin/plugin_types.h` | `IPlugin`, `PluginManifest`, versions, permissions, capabilities, states, `CYXWIZ_PLUGIN_ENTRY` |
| `plugin/plugin_context.h` | `PluginContext`, `AssistantContextSnapshot` |
| `plugin/plugin_ui.h` | `PluginUi`, `UiColors`, `UiColor`, `UiButtonSize` (the Engine's widgets for panels, API 1.4) |
| `plugin/plugin_fingerprint.h` | `CurrentBuildFingerprint()` (used by `CYXWIZ_PLUGIN_ENTRY`) |
| `plugin/interfaces/i_tensor_node_provider.h` | `ITensorNodeProvider`, `TensorNodeInfo` (trainable nodes) |
| `plugin/interfaces/i_node_provider.h` | `INodeProvider`, `PluginNodeTypeInfo` (signal nodes) |
| `plugin/interfaces/i_panel_provider.h` | `IPanelProvider`, `PluginPanelInfo` |
| `plugin/interfaces/i_command_provider.h` | `ICommandProvider`, `PluginCommandInfo`, `PluginCommandState` (menu commands, API 1.4) |
| `plugin/interfaces/i_preferences_provider.h` | `IPreferencesProvider`, `PluginPreferencesSection` (settings in Preferences, API 1.4) |
| `plugin/interfaces/i_simulation_provider.h` | `ISimulationProvider`, `PluginSimulationNodeInfo`, `PluginSimulationGraphNode`, `PluginSimulationBeginResult` (graph simulation runs, API 1.4) |
| `plugin/environment_plugin.h` | `CYXWIZ_ENVIRONMENT_PLUGIN`, `EnvironmentHost`, `PluginEnvironments` (how a plugin's environments reach the Engine, API 1.9). Includes the four interfaces below |
| `plugin/environment_api.h` | `CyxwizEnvironmentApi`, `CyxwizEnvironmentBatch`, `CyxwizEnvironmentStep`, `CyxwizEnvironmentHost`, `CyxwizText` (the same in plain C, for other languages; frozen, API 1.9) |
| `plugin/environment_state_api.h` | `CyxwizEnvironmentState`, `CyxwizBytes` (a batch's copies as bytes, in plain C; frozen, API 1.9) |
| `plugin/interfaces/i_environment_batch_state.h` | `IEnvironmentBatchState` (a batch that saves its copies, so that a run goes on exactly; optional, API 1.9) |
| `plugin/environment_text.h` | The keys of the descriptions that cross as text (used by `environment_plugin.h`) |
| `plugin/interfaces/i_environment_provider.h` | `IEnvironmentProvider`, `IEnvironmentBatch`, `PluginEnvironmentInfo`, `PluginObservationGroup`, `PluginEnvironmentAction`, `PluginEnvironmentQuantity`, `PluginEnvironmentSetting`, `PluginSettingKind`, `PluginSettingOption`, `PluginEnvironmentStat`, `PluginEnvironmentStepBuffers`, `PluginEnvironmentCreateResult` (environments for reinforcement learning, API 1.4) |
| `plugin/interfaces/i_environment_evaluation_provider.h` | `IEnvironmentEvaluationProvider`, `PluginEnvironmentEvaluation`, `PluginEvaluationCondition`, `PluginTrainingCoverage` (how to test a policy fairly, optional) |
| `plugin/interfaces/i_environment_rules_provider.h` | `IEnvironmentRulesProvider`, `PluginEnvironmentRules`, `PluginEnvironmentRule`, `PluginRuleKind` (an environment's rules in words, optional) |
| `plugin/interfaces/i_task_provider.h` | `ITaskProvider`, `PluginTaskDescription`, `PluginTaskTermKind`, `PluginTaskParameter`, `PluginTaskParameterKind`, `PluginTaskGroup`, `PluginTaskModel`, `PluginTaskCheck`, `PluginTaskTermSummary`, `PluginTaskParts` (tasks built in the graph, API 1.7) |
| `plugin/interfaces/i_program_service.h` | `IProgramService`, `PluginProgramStatus`, `PluginProgramState`, `PluginProgramStart` (programs a plugin brings, API 1.8) |
| `plugin/interfaces/i_training_hook.h` | `ITrainingHook`, `TrainingContext` |
| `plugin/interfaces/arrow_c_stream.h` | `ArrowSchema`, `ArrowArray`, `ArrowArrayStream` (the Arrow C data and C stream interfaces) |
| `plugin/interfaces/i_data_provider.h` | `IDataProvider`, `PluginDataLoaderInfo` |
| `plugin/interfaces/i_analytics_provider.h` | `IAnalyticsProvider`, `PluginAnalyticsInfo`, `AnalyticsColumns`, `AnalyticsResult` |
| `plugin/interfaces/i_assistant_provider.h` | `IAssistantProvider` (used by the CyxWiz assistant plugin) |
| `core/extension_node_contract.h`, `core/node_metadata.h`, `core/graph_model.h` | `ExtensionShapeResult` and the types it builds on |
| `<cyxwiz/sequential.h>` | `cyxwiz::Module`, `cyxwiz::Tensor` and the built-in layers |

Namespaces: `cyxwiz::plugin` for the plugin API, `cyxwiz` for `Module`,
`Tensor` and `ExtensionShapeResult`.

The SDK has no ArrayFire, spdlog or JSON headers. It carries the Engine's own
Dear ImGui (`include/imgui`, `lib/imgui`) for plugins with panels, as the
CMake target `CyxWiz::PluginImGui` (section 9). Members whose
signature uses `af::` types are declared in `cyxwiz/tensor.h` but cannot be
called from a plugin built against the SDK.

## 2. Entry point

<!-- excerpt: plugins/template/my_nodes_plugin.cpp -->
```cpp
CYXWIZ_PLUGIN_ENTRY(my_nodes::MyNodesPlugin)
```

Write it once, after your plugin class, outside any namespace, with the
class's full name. It exports three C functions:

| Function | Called |
|---|---|
| `const char* CyxwizPluginBuildFingerprint()` | Right after the library is loaded, before `CreatePlugin`. A missing or different fingerprint refuses the load and unloads the library ([developer guide](guides/trainable-nodes.md#10-build-fingerprint)). Loading the library has already run its global constructors (and `DllMain` on Windows) |
| `IPlugin* CreatePlugin()` | Once, to create your plugin (`new PluginClass()`) |
| `void DestroyPlugin(IPlugin*)` | Once, after `OnUnload`, before the library is freed |

`CYXWIZ_PLUGIN_EXPORT` (`extern "C"` with `__declspec(dllexport)` or default
visibility) is available for other exports. The function types are
`CreatePluginFunc`, `DestroyPluginFunc` and `BuildFingerprintFunc`.

The load order is: read `plugin.json`, check `api_version`, find the library,
load the library, check the
fingerprint, `CreatePlugin`, then (when the plugin is initialised)
`SetImGuiContext`, `OnLoad`, `OnInitialize`, and the `QueryInterface`
calls of section 6.

An installed add-on (a signed plugin pack the CyxWiz Installer put in the
installation) is checked first: before `plugin.json` is read, every file of
its folder is compared with the pack's signed file list (no file missing or
added, each one's size and SHA-256), and the library copies the Engine loads
are hashed again and held against changes until they are loaded. A pack that
does not match is not loaded; the Plugin Manager shows why, with **Repair
add-on...**. A plugin from a plugin folder or **Install...** is not checked
this way.

## 3. `plugin.json`

The manifest sits in the plugin folder; the Engine reads it before it loads
the library. Unknown fields, capabilities and permissions are ignored. A plugin
you build is not signed: it loads with *Developer plugin, not signed* on its
Plugin Manager card and in the log. A `signature` field left in an older
`plugin.json` is ignored like any other unknown field.

| Field | Type | Meaning |
|---|---|---|
| `id` | string | Required. `a-z`, `0-9`, `.`, `-`, `_`; a plugin whose id has other characters loads, but all its nodes are refused. Part of every node's saved type id (`<id>:<TypeName>`), so do not change it once graphs use it. A plugin whose id is already loaded is not loaded again: **Refresh** skips it, **Install...** says it is already loaded |
| `name` | string | Shown in the Plugin Manager (default: `id`) |
| `version` | `"major.minor.patch"` | Your plugin's version (default `0.0.0`). Permission answers are stored per version |
| `api_version` | `"major.minor.patch"` | The plugin API you built against (default `1.0.0`). Loads when the major equals the Engine's and the minor is not higher (1.9 today). The library itself must be built against plugin API 1.9: its build fingerprint is checked too, except for a plugin that is only environments ([build fingerprint](guides/trainable-nodes.md#10-build-fingerprint)) |
| `description`, `author`, `license`, `homepage`, `repository` | string | Stored; the Plugin Manager card shows `description` and `author` |
| `capabilities` | array of strings | What the plugin says it provides (table below). Informational: the Engine finds interfaces through `QueryInterface` whatever this says |
| `permissions` | array of strings | What it may do (table below) |
| `dependencies` | array of `{"id", "version"}` | Plugins that must run before yours. `version`: empty or `*` (any), `1.2.0` (exactly), `>=`, `>`, `<=`, `<`, `^1.2.0` (at least, same major; same minor below 1.0), `~1.2.0` (at least, same major.minor); several separated by spaces must all hold (`>=1.0 <2.0`). Your plugin does not start when a dependency is not installed, has another version or failed; the reason shows in the Install dialog, Plugin Manager and the log ("needs com.acme.base >=2.0.0; version 1.4.0 is installed"). When a dependency has not started yet (it waits for its permissions), yours waits and starts right after it. In a signed [add-on](../install/add-ons.md#add-ons-that-need-another-add-on) every id listed here (not the versions) goes into the pack, so the CyxWiz Installer selects, installs and uninstalls the add-ons that belong together. It offers your add-on only when the same signed release offers every add-on it needs, or that one is installed already. An id must start with `a-z` or `0-9` and have only `a-z`, `0-9`, `.`, `-` and `_` (128 characters at most): with any other id, packaging the add-on fails |
| `programs` | array of objects | Programs the plugin brings and the Engine starts for it (API 1.8; [Programs](#programs-a-plugin-brings-iprogramservice-api-18)). A wrong entry refuses the plugin |
| `platforms` | `{"windows": {"library": ...}, "linux": ..., "macos": ...}` | The library path for each platform, relative to the folder |
| `library` | string | Used when `platforms` has no entry for this platform. Without either, the first `.dll` (`.so`, `.dylib`) directly in the folder is used |

| Capability | Meaning |
|---|---|
| `ProvidesTensorNodes` | Trainable nodes (`ITensorNodeProvider`, API 1.1) |
| `ProvidesNodes` | Signal nodes (`INodeProvider`) |
| `ProvidesPanels` | ImGui panels (`IPanelProvider`) |
| `ProvidesTraining` | Training hooks (`ITrainingHook`) |
| `ProvidesData`, `ProvidesAnalytics` | Data loaders, analytics (section 9) |
| `RequiresPython` | A plugin with this capability and no library file loads as Python-only |
| `RequiresGPU`, `RequiresNetwork` | Stored only |

| Permission | Granted | Checked by |
|---|---|---|
| `Training` | Without asking | `ITensorNodeProvider` (trainable nodes), `IEnvironmentProvider`, `IEnvironmentRulesProvider`, `IEnvironmentEvaluationProvider`, `ITaskProvider`, `ITrainingHook`, `RegisterTrainingHook` |
| `UIModify` | Without asking | `INodeProvider`, `IPanelProvider`, `ICommandProvider`, `IPreferencesProvider`, `ISimulationProvider`, `RegisterNodeProvider`, `RegisterPanelProvider` |
| `DataRegistry` | Without asking | `IDataProvider`, `IAnalyticsProvider`, `RegisterDataProvider`, `RegisterAnalyticsProvider` |
| `GPU` | Without asking | Nothing |
| `SystemCommands` | The user is asked, as for the three below | `GetPrograms` (API 1.8) |
| `FileSystem`, `Network`, `Python` | The user is asked to allow or deny each before the plugin starts; the answer is stored per plugin id and version (`%APPDATA%\cyxwiz\plugin_permissions.json`, `~/.cyxwiz/plugin_permissions.json`), so a new version asks again. A denied permission does not stop the plugin | Nothing in the Engine today |

The interfaces your `QueryInterface` returns and the `Register*` calls check
the flags `GetRequiredPermissions()` returns, not `plugin.json`: declare a
permission in both. (A plugin that is only environments has `plugin.json` only.) Without it that interface is not registered, and the
Install dialog, Plugin Manager and `cyxwiz-plugin-check` say so
("ITrainingHook: the plugin does not ask for the Training permission"). Offering one provider both ways (through `QueryInterface` and a
`Register*` call) registers it once. The
approval dialog asks about the permissions in `plugin.json`. Permissions are
a statement to the user: the Engine does not sandbox native code.
`cyxwiz-plugin-check` grants the four asked permissions for its own run
only (section 12).

## 4. `IPlugin`

All members are pure virtual except `QueryInterface` and `SetImGuiContext`.

| Member | You return or do |
|---|---|
| `bool OnLoad(PluginContext&)` | First lifecycle call. Prepare; `false` fails the plugin (*OnLoad() returned false*) |
| `bool OnInitialize(PluginContext&)` | After `OnLoad`. After it returns `true` the Engine asks `QueryInterface` for each interface of section 6 and registers what you return |
| `void OnShutdown(PluginContext&)` | When the plugin is disabled or unloaded, and when the Engine closes |
| `void OnUnload(PluginContext&)` | Last call before `DestroyPlugin`; your nodes and panels are already removed |
| `const PluginManifest& GetManifest() const` | Any manifest; an empty `PluginManifest` member is enough. The Engine uses `plugin.json` |
| `PluginPermissionFlags GetRequiredPermissions() const` | The permissions your `Register*` calls need, for example `static_cast<uint32_t>(PluginPermission::Training)` |
| `PluginState GetState() const` | Your own state. The Engine keeps its own and does not call this |
| `void* QueryInterface(const char* name)` | A pointer to the interface called `name`, cast from your class (`static_cast<ITensorNodeProvider*>(this)`), or `nullptr` |
| `void SetImGuiContext(void* ctx)` | Called before `OnLoad`. A plugin that draws calls `ImGui::SetCurrentContext(static_cast<ImGuiContext*>(ctx))` (section 9) |

Lifecycle and registration calls run inside the Engine's crash guard: an
exception or a crash there marks the plugin *Failed* instead of closing the
Engine. During training, an exception from `Forward` or `Backward` stops the
run with your node named; a memory fault there is not caught.

## 5. `PluginContext`

Passed to each lifecycle call; implemented by the Engine. Keep the reference
only until `OnUnload` returns.

| Member | Does |
|---|---|
| `const std::string& GetPluginId() const` | Your manifest id |
| `const std::filesystem::path& GetPluginDir() const` | Your plugin folder (the one with `plugin.json`) |
| `void LogInfo / LogWarn / LogError / LogDebug(const std::string&)` | Writes to the Engine's Console and its log (`engine_log.txt` in the user's logs folder), prefixed with `[Plugin:<id>]` |
| `bool RegisterNodeProvider(INodeProvider*)` | Registers signal nodes now. Needs `UIModify` |
| `bool RegisterPanelProvider(IPanelProvider*)` | Registers panels now. Needs `UIModify` |
| `bool RegisterDataProvider(IDataProvider*)` | Needs `DataRegistry` |
| `bool RegisterTrainingHook(ITrainingHook*)` | Needs `Training` |
| `bool RegisterAnalyticsProvider(IAnalyticsProvider*)` | Needs `DataRegistry` |
| `AssistantContextSnapshot GetAssistantContextSnapshot() const` | What the user is looking at (workspace, graph, selection); for the assistant plugin. The Engine fills it in when the user sends an assistant command, just before your `RunAssistantCommand`, so read it there |
| `PluginUi* GetUi()` | The Engine's buttons, fields and theme colours for your panels (API 1.4, section 9). Null only in hosts without windows (`cyxwiz-plugin-check`) |
| `bool ShowPanel(const std::string& panel_id)` | Opens one of your own panels and brings it to the front, for a button in one panel that leads to another (API 1.4). `false` when you have no panel with that id |
| `void RequestFullFrameRate()` | Keeps the Engine drawing at full frame rate for the next second (API 1.4). Without mouse or key input the Engine draws 10 frames a second, so call it every frame while something in your panel moves, such as a running simulation. Stop calling it and the Engine goes back to the idle rate |
| `std::filesystem::path GetProjectDir() const` | The open project's folder (API 1.4), which holds `exports/`, `models/` and the rest; empty when no project is open. Save what the user makes there, such as pictures and recordings in `exports/` |
| `std::string GetSetting(const std::string& key, const std::string& fallback = {}) const` | One of the user's settings for your plugin (API 1.4), kept by the Engine between sessions with its own settings; `fallback` when the key was never set. Values are text: read numbers and switches back from the text you wrote |
| `void SetSetting(const std::string& key, const std::string& value)` | Saves one setting at once (API 1.4). `cyxwiz-plugin-check` and other hosts without a settings store keep them for the session only |

Each `Register*` returns `false` when the permission is missing (section 3)
and logs why. Use either `QueryInterface` (section 6) or `Register*` for an
interface, not both: both would register it twice.

## 6. Interfaces found through `QueryInterface`

After `OnInitialize` the Engine asks for each name and registers what you
return, inside the crash guard. Unloading removes all of it.

| Name | Interface | What the Engine does with it today |
|---|---|---|
| `"ITensorNodeProvider"` | `ITensorNodeProvider` | Lists, compiles and trains your nodes (section 7) |
| `"INodeProvider"` | `INodeProvider` | Lists your signal nodes; calls `EvaluateNode` in live graph execution, and `GenerateCode` in code export, where the text is written as a comment (a simulation node is not part of a trained model) |
| `"IPanelProvider"` | `IPanelProvider` | Adds your panels to the menus and draws them every frame they are open |
| `"ICommandProvider"` | `ICommandProvider` | Adds your commands to the menu they name and to the Command Palette (plugin API 1.4, section 9) |
| `"IPreferencesProvider"` | `IPreferencesProvider` | Draws your settings at the end of the Preferences tab they name (plugin API 1.4, section 9) |
| `"ISimulationProvider"` | `ISimulationProvider` | Names your nodes that run in a graph simulation and starts and ends each run (plugin API 1.4, section 9) |
| `CYXWIZ_ENVIRONMENT_API_NAME` | `PluginEnvironments`, over your `IEnvironmentProvider` and, optional, `IEnvironmentRulesProvider`, `IEnvironmentEvaluationProvider` and `ITaskProvider` | Lists your environments; creates copies of one for reinforcement learning, resets and steps them; asks for their rules in words, for conditions to test a policy on and for the kinds of term your tasks are made of ([Environments in a plugin](#environments-in-a-plugin-api-19)). Do not answer the four names themselves: the Engine does not ask for them |
| `"ITrainingHook"` | `ITrainingHook` | Calls it at training start and end, each epoch's and each training batch's start and end, and asks `ShouldStopEarly` (section 8) |
| `"IDataProvider"` | `IDataProvider` | Registers the dataset formats (plugin API 1.3 or newer): Data Input lists and opens them |
| `"IAnalyticsProvider"` | `IAnalyticsProvider` | Registers the analytics (plugin API 1.3 or newer); Data Studio's Explore > Plugins tab runs them |
| `"IAssistantProvider"` | `IAssistantProvider` | Runs assistant commands (the CyxWiz assistant plugin) |

<!-- excerpt: plugins/template/my_nodes_plugin.cpp -->
```cpp
void* QueryInterface(const char* name) override {
    if (std::string(name) == "ITensorNodeProvider") return static_cast<ITensorNodeProvider*>(this);
    return nullptr;
}
```

## 7. Trainable nodes: `ITensorNodeProvider`

<!-- excerpt: cyxwiz-engine/src/plugin/interfaces/i_tensor_node_provider.h -->
```cpp
class ITensorNodeProvider {
public:
    virtual ~ITensorNodeProvider() = default;

    virtual std::vector<TensorNodeInfo> GetTensorNodes() = 0;

    // Output shape per sample (without the batch dimension). Pure.
    virtual ExtensionShapeResult InferOutputShape(
        const std::string& type_name,
        const std::vector<size_t>& input_shape,
        const std::map<std::string, std::string>& parameters) = 0;

    // input_shape is one sample's shape (no batch dimension), as for
    // InferOutputShape. nullptr with `error` set when the module cannot be
    // created.
    virtual std::unique_ptr<cyxwiz::Module> CreateModule(
        const std::string& type_name,
        const std::vector<size_t>& input_shape,
        const std::map<std::string, std::string>& parameters,
        std::string& error) = 0;
    // ...
    virtual void EnumerateTensorNodes(const TensorNodeCallback& cb) {
```

| Member | Contract |
|---|---|
| `GetTensorNodes()` | Your nodes. Called once, when the plugin initialises |
| `InferOutputShape(type_name, input_shape, parameters)` | The output shape for one sample (no batch dimension), or `{false, {}, "reason"}` to refuse the settings. Pure and cheap: called after every graph edit, from any thread, possibly at the same time |
| `CreateModule(type_name, input_shape, parameters, error)` | A new module for one sample's input shape; `nullptr` with `error` set when it cannot be made. Any thread |
| `EnumerateTensorNodes(const TensorNodeCallback&)` | Do not override: it hands the Engine your nodes as C strings |

`parameters` maps each setting's name to its text value (`"0.8"`, `"true"`);
a setting can be missing or empty.

### `TensorNodeInfo`

| Field | Meaning |
|---|---|
| `type_name` | Unique in the plugin; letters, digits, `_`. Saved in graphs as `<plugin id>:<type_name>` |
| `display_name` | Shown on the node (empty: `type_name`) |
| `category` | Your group in the add-node menu and the Nodes panel (`"Activations"`) |
| `description` | One line, shown in tooltips and Properties |
| `version` | The version of this node's pins and settings, saved with each node |
| `color` | Header colour, `IM_COL32` layout (`0xAABBGGRR`); a colour with alpha 0 (such as `0`) uses the theme's plugin colour |
| `icon` | Icon font codepoint; empty uses the plug icon |
| `is_activation` | `true` places it with the activations |
| `pins` | `{name, is_input}`; exactly one input and one output in API 1.2 |
| `parameters` | `{name, type, default_value, description, choices}`; `type` is `"int"`, `"float"`, `"bool"`, `"string"` or `"enum"` (with `choices`). Choices are passed joined by commas: a choice containing a comma is split, an empty one dropped |

A node is refused, and the rest of the plugin loads, when it does not have
exactly one input and one output pin, when `type_name` or the plugin id
breaks its character rule, or when its type id is already registered. The
reasons are listed in the
[developer guide](guides/trainable-nodes.md#nodes-the-engine-refuses); the
Plugin Manager's **Install...** and `cyxwiz-plugin-check` show them.

### `ExtensionShapeResult`

| Field | Meaning |
|---|---|
| `bool ok` | `true` when the settings and input are accepted |
| `std::vector<size_t> output_shape` | Per sample, without the batch dimension |
| `std::string error` | Shown on the node and in the compile errors when `ok` is `false` |

### The module: `cyxwiz::Module`

| Member | Override when |
|---|---|
| `Tensor Forward(const Tensor& input)` | Always (pure virtual). `input` holds the whole batch; dimension 0 is the batch |
| `Tensor Backward(const Tensor& grad_output)` | Always (pure virtual). Returns the gradient with the shape of the last `Forward` input; store gradients for your weights |
| `std::string GetName() const` | Always (pure virtual) |
| `std::map<std::string, Tensor> GetParameters()`, `SetParameters(...)`, `GetGradients()` | The module has weights. The three use the same keys; `SetParameters` may get only some keys |
| `bool HasParameters() const` | The module has weights (return `true`) |
| `std::vector<std::string> GetStateNames() const` | `GetParameters` also returns state the module keeps but does not train, such as BatchNorm's running statistics: name those keys. They need no gradient; the optimizer leaves them, the gradient check skips them, and saved models keep them |
| `std::vector<std::string> GetNoDecayNames() const` | Some weights must not shrink, such as a learned scale: name those keys. Weight decay and an L1 or L2 penalty leave them alone, whatever the optimizer node says |
| `size_t CachedElementsPerSample(const std::vector<size_t>& sample_input_shape) const` | Your forward keeps more than its output for the backward pass (attention weights, gate values, a mask): return how many elements, per sample of that shape (no batch axis). The Engine's training-memory estimate (Compile, F7) adds it |
| `size_t BackwardWorkingElementsPerSample(const std::vector<size_t>& sample_input_shape) const` | Your backward allocates large temporaries while it runs (unfolded input columns): return their elements per sample, without the gradients of its output and input. When your forward needs more, return that instead, less one output and one input. Only the largest over the model counts |
| `IncrementalDecoding GetIncrementalDecoding() const` | Return `PositionWise` when each output position depends only on the same input position (activations, per-position layers) |
| `void SetTraining(bool)` | Behaviour differs between training and evaluation; keep `is_training_` set |

`input_cache_` (protected) is a convenient place to keep the input for
`Backward`. The Engine wraps each module in a guard that checks the shapes
it returns and names your node in any error.

Tensors reaching a module are `float32` and row-major. `ReadData<T>()`
copies device values to host memory (slow; `T` is not checked against the
tensor's type). The operations are listed in
[tensor-operations.md](tensor-operations.md).

## 8. Training hooks: `ITrainingHook`

All members have empty defaults; override what you need. The
`TrainingContext` holds `current_epoch`, `total_epochs`, `current_batch`,
`total_batches`, `train_loss`, `train_accuracy`, `val_loss`,
`val_accuracy`, `learning_rate` and `custom_metrics`. In `OnEpochEnd` and
`ShouldStopEarly`, `val_loss` is NaN when the epoch did not validate (test it
with `std::isnan`): a loss may be below 0, so no number stands for "none".
`train_accuracy` and `val_accuracy` are below 0 when there is none: the run
counts no right answers (time to event, clean sound, matching pairs), or the
epoch did not validate.

| Member | Called today |
|---|---|
| `OnTrainingStart`, `OnTrainingEnd` | Yes |
| `OnEpochStart`, `OnEpochEnd` | Yes |
| `bool ShouldStopEarly(const TrainingContext&)` | Yes, after each epoch; `true` stops training |
| `OnBatchStart`, `OnBatchEnd` | Yes, around every training batch (not validation): `current_batch` counts 1 to `total_batches` in each epoch; `OnBatchEnd` has the batch's `train_loss` and the running `train_accuracy` (as of the last report batch; a token-tagging run's after every batch). They run on the training thread for every batch, so keep them fast. While a plugin with a training hook is loaded, each batch's loss is read from the device for `OnBatchEnd`, which makes each batch wait for the device |

## 9. Other interfaces

### `INodeProvider` (signal nodes)

Nodes that pass values (scalars, vectors, strings) in live graph execution,
not trainable tensors.

| Member | Contract |
|---|---|
| `std::vector<PluginNodeTypeInfo> GetNodeTypes()` | Your nodes: `type_name`, `display_name`, `category`, `description`, `color`, `icon`, `pins` (`{name, type, is_input}`), `default_parameters`, `supports_dynamic_pins`, `dynamic_pin_trigger` |
| `std::string GenerateCode(type_name, parameters, framework)` | Text for `"pytorch"`, `"tensorflow"`, `"keras"` or `"pycyxwiz"` code export, written into the script as a comment beside the model |
| `DynamicPinResult ResolveDynamicPins(type_name, parameters)` | New pins when the `dynamic_pin_trigger` setting changes (default: none) |
| `PluginNodeEvalResult EvaluateNode(const PluginNodeEvalContext&)` | One tick of live execution: `input_values` by pin name in, `output_values` out (default: not supported) |

### `IPanelProvider`

| Member | Contract |
|---|---|
| `std::vector<PluginPanelInfo> GetPanels()` | `panel_id`, `title`, `category` (menu path), `icon`, `show_by_default` |
| `void RenderPanel(const std::string& panel_id, bool* visible)` | Draws the panel's contents every frame it is open; set `*visible = false` to close it |

A panel draws with ImGui inside the Engine's ImGui context
(`SetImGuiContext`, section 4), so the plugin must be compiled against
exactly the ImGui version and configuration the Engine uses. The SDK ships
that ImGui: link `CyxWiz::PluginImGui` beside `CyxWiz::PluginSDK`.

<!-- excerpt: plugins/examples/panel_example/CMakeLists.txt -->
```cmake
target_link_libraries(panel_example PRIVATE CyxWiz::PluginSDK CyxWiz::PluginImGui)
```

Linking `CyxWiz::PluginImGui` defines `CYXWIZ_PLUGIN_IMGUI`, and the build
fingerprint then names the ImGui the plugin was built with (`imgui=`: its
version, docking, and the sizes of the structures a configuration change
alters). The Engine refuses a plugin built with another ImGui, with both
values in the message, instead of loading it and crashing as it draws. An
Engine release that moves to another ImGui makes plugins with panels rebuild
against its SDK; its release notes say so. A plugin that does not link
`CyxWiz::PluginImGui` has no `imgui` value and is not affected, whatever
ImGui is on its include path.

With `CYXWIZ_PLUGIN_IMGUI` defined, the plugin headers include `<imgui.h>`
before your own includes. To use ImGui's vector operators
(`imgui_internal.h`), set `IMGUI_DEFINE_MATH_OPERATORS` as a compile
definition, not with `#define` in a source file:

<!-- not compiled: one line of a plugin's own CMakeLists -->
```cmake
target_compile_definitions(my_plugin PRIVATE IMGUI_DEFINE_MATH_OPERATORS)
```

Rules for drawing:

- Draw only inside `RenderPanel` (and `RenderPreferences`), on the UI thread.
- Set the context in `SetImGuiContext` with
  `ImGui::SetCurrentContext(static_cast<ImGuiContext*>(ctx))`. Never create
  or destroy an ImGui context.
- Use `PluginUi` for buttons and number fields, so the panel looks like the
  Engine's.
- An OpenGL texture you create is drawn with `ImGui::Image`; create and
  delete it inside `RenderPanel`, where the Engine's OpenGL context is
  current. A plugin that makes its own OpenGL context (for drawing off
  screen) makes the Engine's current again before it returns.

The example plugin `plugins/examples/panel_example` (a damped spring with
typed fields and a plot) is built from the installed SDK alone by
`scripts/sdk/check_plugin_sdk.sh`.

#### Drawing with the Engine's widgets: `PluginUi` (API 1.4)

Plain ImGui calls in a panel follow the theme's ImGui colours, but not the
Engine's button styles, its brand colour or its status colours. Get those
from `PluginContext::GetUi()` (keep the context pointer from `OnLoad`; call
the kit only inside `RenderPanel`, on the UI thread). Declare
`"api_version": "1.4.0"` or newer to use it.

| Member | Draws |
|---|---|
| `UiColors Colors() const` | The theme's colours: `text`, `text_dim`, `text_bright`, `bg_window`, `bg_panel`, `bg_raised`, `bg_input`, `accent`, `accent_text`, `success`, `warning`, `caution`, `error`, `pending`, `running`. Read them every frame: the user can switch themes |
| `bool PrimaryButton(label, enabled, disabled_reason, size, width)` | The filled brand button: one per area, for its main action |
| `bool SecondaryButton(...)`, `bool LinkButton(label, enabled)`, `bool DangerButton(...)` | Supporting actions, navigation, removal. A disabled button stays visible and shows `disabled_reason` on hover |
| `float ButtonWidth(label, size) const`, `float ButtonHeight(size) const` | To right-align buttons or centre a row |
| `bool SegmentedControl(id, labels, count, &selected)`, `float SegmentedControlWidth(...)` | One of several options side by side |
| `bool StatusPill(id, text, dot)`, `float StatusPillWidth(text)` | A state with a coloured dot (Running, Paused) |
| `bool NumberField(id, &value, min, max, step, format, width, hint)` | A typed number with - / + buttons when `step` > 0. CyxWiz uses no sliders or drag fields: a typed value is exact |
| `bool SearchField(id, buffer, size, hint, width)` | A search box with its icon |
| `void EmptyState(title, hint)` | The centred message of an empty panel; put its actions after it |
| `std::string OpenFileDialog(title, filter_name, extensions)` | The system's open-file dialog; empty when cancelled |
| `bool ToggleChip(id, label, bool* on)`, `float ToggleChipWidth(label)` | A pill that turns a choice on or off (API 1.4): accent text when on, dimmed when off; flips `*on` and returns true when clicked |

<!-- not compiled: a sketch; the full panel is plugins/simulation/mujoco/src/mj_viewport_panel.cpp -->
```cpp
void MyPlugin::RenderPanel(const std::string& panel_id, bool* visible) {
    if (!ImGui::Begin("My Panel", visible)) { ImGui::End(); return; }
    PluginUi* ui = ctx_->GetUi();
    if (ui->PrimaryButton("Run", can_run, "Load a model first")) Run();
    ImGui::SameLine();
    if (ui->SecondaryButton("Open library")) ctx_->ShowPanel("my_library_panel");
    ImGui::End();
}
```

The MuJoCo plugin (`plugins/simulation/mujoco`, `mj_viewport_panel.cpp`)
draws its whole viewport this way.

### `ICommandProvider` (menu commands, API 1.4)

A plugin adds actions to the Engine's menus: the MuJoCo plugin fills the
**Simulation** menu this way (Run Simulation, Pause, Stop, Step Once, Load
MJCF Model...). Needs `UIModify`.

| Member | Contract |
|---|---|
| `std::vector<PluginCommandInfo> GetCommands()` | Asked once when the plugin starts. Each: `command_id` (unique in your plugin), `menu` (a top menu by its title, such as `"Simulation"` or `"Tools"`: the command goes at the end of that menu, after a separator; **Simulation** heads each plugin's commands with the plugin's name; a title the Engine has no menu for puts the command in **Apps** under that title), `group` (a separator between groups), `label` (end it with `...` when it opens a dialog), `hint` (one sentence for the status bar and the Command Palette), `checkable`, `replaced_by_graph_run` (your own run control, such as Run or Stop of your viewport: hidden while the open graph is a simulation graph, whose run commands take its place) |
| `PluginCommandState GetCommandState(const std::string& command_id)` | Asked every frame a menu or the palette shows the command, so keep it cheap: `enabled`, `disabled_reason` (shown on hover and in the status bar; say what to do), `checked` |
| `void RunCommand(const std::string& command_id)` | The user chose it. Runs on the UI thread, between frames: open a panel with `PluginContext::ShowPanel` to show the result |

The **Simulation** menu starts with the open graph's run (Run Sim or
Resume, Pause, Step Once, Stop, Clear Traces) when the graph has simulation
nodes. Then come the commands that name the menu, under each plugin's name,
leaving out those marked `replaced_by_graph_run` while such a graph is open.
Then **Simulation Monitor** and the panels whose `category` is
`"Simulation"`, as show/hide entries. Without a simulation plugin it says
so. Everything is called on the UI thread; a
command that throws is logged and the Engine goes on.

<!-- not compiled: a sketch; the full provider is plugins/simulation/mujoco/src/mujoco_plugin.cpp -->
```cpp
std::vector<PluginCommandInfo> GetCommands() override {
    return {{"run", "Simulation", "run", "Run Simulation", "Runs the loaded model.", false}};
}
PluginCommandState GetCommandState(const std::string& id) override {
    if (!model_loaded_) return {false, "Load a model first.", false};
    return {};
}
void RunCommand(const std::string& id) override {
    if (id == "run") StartRun();
    ctx_->ShowPanel("my_viewport");
}
```

### `IPreferencesProvider` (settings in Preferences, API 1.4)

A plugin's own defaults belong in the Engine's **Preferences** dialog, next
to the Engine's: the MuJoCo plugin puts the Viewport's (the camera a policy
playback starts with, the live numbers, the Record defaults, the Stress
panel's choices and the Scene options) at the end of
**Preferences > Simulation** this way. Needs `UIModify`.

| Member | Contract |
|---|---|
| `std::vector<PluginPreferencesSection> GetPreferenceSections()` | Asked once when the plugin starts. Each: `section_id` (unique in your plugin), `tab` (`"General"`, `"Editor"`, `"Files"`, `"Python"` or `"Simulation"`; any other title puts the section in General), `title` (its heading, such as your panel's name), `hint` (one muted sentence under the heading, or empty) |
| `void RenderPreferences(const std::string& section_id)` | Draws the section's settings below its heading with ImGui and `GetUi()` (typed number fields, segmented controls, checkboxes; no sliders). Called every frame the tab is open, on the UI thread: keep it cheap. Save a change at once with `PluginContext::SetSetting`, and read the setting where your panel starts |

A section that throws is logged and the dialog goes on. The Engine's own
convention: Preferences hold how a panel starts, and a change made in the
panel lasts for the session only (offer a "Keep these as the default" item
when a panel's own choices should become the default).

<!-- not compiled: a sketch; the full provider is plugins/simulation/mujoco/src/mujoco_plugin.cpp -->
```cpp
std::vector<PluginPreferencesSection> GetPreferenceSections() override {
    return {{"viewer", "Simulation", "My Viewer", "How the viewer starts."}};
}
void RenderPreferences(const std::string& id) override {
    bool grid = ctx_->GetSetting("viewer.grid", "on") == "on";
    if (ImGui::Checkbox("Show the grid", &grid)) ctx_->SetSetting("viewer.grid", grid ? "on" : "off");
}
```

### `ISimulationProvider` (graph simulation runs, API 1.4)

A plugin node runs in a graph simulation (**Run Sim** on the canvas) only
when its plugin names it here; without this interface its nodes are not
offered for a simulation run, even with `EvaluateNode`. The MuJoCo plugin
uses it so that a run with a **MuJoCo Plant** holds the physics and shows the
**MuJoCo Viewport**. Needs `UIModify`.

| Member | Contract |
|---|---|
| `std::vector<PluginSimulationNodeInfo> GetSimulationNodes()` | Asked once when the plugin starts. Each: `node_type` (one of your `INodeProvider` node types), `panel_id` (one of your panels the Engine shows when a run with this node starts, or empty) |
| `PluginSimulationBeginResult BeginGraphRun(const std::vector<PluginSimulationGraphNode>& nodes)` | The user runs a graph holding your nodes; `nodes` are yours, each with `node_id`, `node_type` and its `parameters`. Check them and take what the run needs (the right to step a model, which nothing else may hold meanwhile). Return `{false, reason}` to refuse: the run does not start, the toolbar shows the reason, and `EndGraphRun` is not called. Say what to do in the reason |
| `void EndGraphRun()` | The run ended (Stop, a failed tick, the graph closed, your plugin stopping) and its worker has finished: release what `BeginGraphRun` took |

Both are called on the UI thread, before the first tick and after the last
one; between them `EvaluateNode` is called from the run's worker thread. A
graph with a plugin node that no loaded plugin runs in a simulation does not
start, and the reason names the node. Disabling or unloading your plugin
stops a run that uses it before `OnShutdown`.

<!-- not compiled: a sketch; the full provider is plugins/simulation/mujoco/src/mujoco_plugin.cpp -->
```cpp
std::vector<PluginSimulationNodeInfo> GetSimulationNodes() override {
    return {{"Plant", "my_viewport"}};
}
PluginSimulationBeginResult BeginGraphRun(const std::vector<PluginSimulationGraphNode>& nodes) override {
    if (viewport_running_) return {false, "The viewport is running the model. Stop it, then run the graph."};
    graph_owns_model_ = true;
    return {};
}
void EndGraphRun() override { graph_owns_model_ = false; }
```

### Environments in a plugin (API 1.9)

You write C++ classes: `IEnvironmentProvider` and, optional,
`IEnvironmentRulesProvider`, `IEnvironmentEvaluationProvider` and
`ITaskProvider`. The header `plugin/environment_plugin.h` makes of them what
the Engine calls. Nothing of your classes, nor of the SDK's structs, crosses to
the Engine: descriptions cross as text and steps as plain numbers.

**A plugin that is only environments** has one line instead of
`CYXWIZ_PLUGIN_ENTRY`, and no `IPlugin`:

<!-- excerpt: plugins/examples/motor_environment/motor_environment.cpp -->
```cpp
CYXWIZ_ENVIRONMENT_PLUGIN(MotorPlugin)
```

The line is from a whole plugin of this kind, a motor that turns a load to an
angle: `plugins/examples/motor_environment` (in the SDK
`examples/plugins/motor-environment`, also built, ready to Install). Its build
links `CyxWiz::EnvironmentSDK`, which is headers only.

- The class derives from `IEnvironmentProvider`. Its constructor takes nothing,
  or an `EnvironmentHost`: `Folder()` is your plugin's folder, and `LogDebug`,
  `LogInfo`, `LogWarn` and `LogError` write in the Engine's log, from any
  thread. Read your files from `Folder()`, not from beside the running library,
  which is a copy.
- It has no build fingerprint. Any compiler of the same system may build it,
  and it needs no rebuild for a later Engine of plugin API 1.
- Its permissions are those of `plugin.json`: ask for `Training` there.
- An exception its constructor throws is written in the log, and the plugin
  does not start.
- The object is made when the plugin starts and destroyed when the plugin is
  unloaded and its last batch is released. Disabling it and enabling it again
  keeps the same object.

**A plugin that also has panels or nodes** stays an `IPlugin` and returns its
environments from `QueryInterface`:

<!-- not compiled: a sketch; a whole plugin of this kind is plugins/simulation/mujoco/src/mujoco_plugin.h -->
```cpp
class Robots : public IPlugin, public IPanelProvider, public IEnvironmentProvider {
public:
    void* QueryInterface(const char* name) override {
        if (void* environments = environments_.QueryInterface(name)) return environments;
        if (std::string(name) == "IPanelProvider") return static_cast<IPanelProvider*>(this);
        return nullptr;
    }
    // ...
private:
    PluginEnvironments environments_{*this};  // finds which of the four interfaces the class derives from
};
```

Such a plugin still has a build fingerprint, for its panels and nodes.

An exception one of your functions throws becomes the reason the Engine shows
(*Say 0 (left) or 1 (right).*), so throw words a user can act on.

All text is UTF-8. A description with other bytes in it is refused, and the
reason names the place (*environments[0].name is not UTF-8*): save your source
files as UTF-8. Visual C++ must be told so with `/utf-8`, which
`cyxwiz_plugin_folder` sets for the plugin. In a reason or a log line such a
byte becomes the replacement character.

The Engine calls the functions of these four interfaces from any thread, several
at once, and while batches step on others: a preview starts beside a training.
Guard what your functions share. Only the functions of `ITaskProvider` come one
at a time.

**Another language** exports the C function `CyxwizEnvironmentPlugin1` of
`plugin/environment_api.h`. That file says what each function does and is
frozen: it does not change within plugin API 1. The function can be called again
in the same loaded library, also before an earlier start is closed, so keep what
belongs to a start behind its `self` and not in a static variable. A whole
plugin in C is `cyxwiz-engine/tests/environment_plugin_c.c` in the Engine's
repository. The file checks its own layout when it is compiled, which needs
C11 (`/std:c11` in Visual C++) or C++11.

### `IEnvironmentProvider` (environments for reinforcement learning)

An environment the Engine can train a policy in. The Engine is the learner:
it asks for many copies of one environment, sends one action per copy and
reads back what each copy observed and earned; your plugin only simulates.
The MuJoCo plugin offers its tasks this way. Needs `Training`.

| Member | Contract |
|---|---|
| `std::vector<PluginEnvironmentInfo> GetEnvironments()` | Asked once when the plugin starts. Each: `id` (unique in your plugin), `name`, `description`, `category`, `observation` and `actions` ([below](#what-a-copy-observes-and-does)), `max_episode_steps` (0 = no limit), `step_seconds` (simulated time of one step), `view_panel_id` (your panel that shows a copy, see `ShowCopy`; empty: none), `settings` (below) and, optional since API 1.7, `reward_terms` and `endings` (see "Reward terms and endings" below) and `task_setting` (an environment whose task is built in the graph, see `ITaskProvider`). An environment that observes nothing or takes no action is not added, nor one that names two groups, actions, settings, reward terms, endings or quantities the same (the log says why) |
| `bool DescribeEnvironment(const std::string& id, const std::map<std::string, std::string>& settings, PluginEnvironmentInfo& info, std::string& error)` | Optional (default: the environment as `GetEnvironments` lists it). The environment as these settings make it, when what it observes follows them (the MuJoCo plugin's Look ahead adds 10 values). The Engine asks while it draws the Environment node and before it creates copies, so answer from what you already know (no file loading). False with `error` for settings you cannot use |
| `PluginEnvironmentCreateResult CreateEnvironments(const std::string& id, const std::map<std::string, std::string>& settings, int count)` | `count` copies of environment `id`. Settings you are not given keep their defaults; a value you cannot use is an error (`{nullptr, "why and what to do"}`), never a silent default. The batch must report the count and sizes `DescribeEnvironment` gives for these settings, or the Engine releases it and refuses it |

#### What a copy observes and does

`observation` is a list of groups of numbers that belong together. One after
the other they are a copy's row of `observations`.

| `PluginObservationGroup` field | Meaning |
|---|---|
| `name` | "Joint positions". Never empty |
| `size` | How many numbers, 1 or more |
| `unit` | The unit they are in, as SI text ("rad", "m/s"). Empty: none, or several |
| `policy_sees` | Default `true`. `false`: only a value network may see them, while it trains. Use it for what the machine cannot sense where the policy will run: the friction of the ground, a push. These groups come after every group the policy sees |

`actions` has one entry for each number a step takes.

| `PluginEnvironmentAction` field | Meaning |
|---|---|
| `name`, `unit` | "Left hip", "N m". Both may be empty |
| `low`, `high` | The range of a number, `low` not above `high`. Infinite (the default): no limit on that side, so `low` is never +infinity and `high` never -infinity. Neither is NaN |
| `choices` | 0 (the default): a number. 2 or more: a choice of that many; a step then gets the choice's index, from 0 |
| `choice_names` | None, or one for each choice ("left", "right") |

The Engine's own learners train on one choice or on numbers, and on
observations the policy sees. They refuse an environment with several choices,
with choices beside numbers or with a value-only group, in words. A task check,
an evaluation and `pycyxwiz.rl` run several choices and value-only groups.

#### Settings

A `PluginEnvironmentSetting` is one setting on the Environment node: `key`,
`label`, `default_value` and `description`, and how the Engine draws it.
Every value travels as text.

| Field | Meaning |
|---|---|
| `kind` | `Number` (default): a typed number field, kept within `min` .. `max` (infinite, the default: no limit on that side), with `unit` after the value ("m/s", "%"). `Flag`: a checkbox, "1" or "0". `Choice`: one of `options` as a segmented control, its `value`. `Choices`: any of `options` as chips, their values joined by "," (empty: none) |
| `options` | For `Choice` and `Choices`: `{value, label}` pairs, in the order shown |
| `section` | Settings with the same section are drawn together under it as a heading, after the main ones (empty) |

The `IEnvironmentBatch` you return:

| Member | Contract |
|---|---|
| `int Count()`, `int ObservationSize()`, `int ActionSize()` | What the batch holds |
| `bool Reset(uint64_t seed, float* observations)` | Starts every copy and writes `[count x ObservationSize()]`. Copy `i`'s randomness comes from `(seed, i)` alone, so one seed gives the same runs on any number of threads |
| `bool Step(const float* actions, const PluginEnvironmentStepBuffers& out)` | `actions` is `[count x ActionSize()]` (a choice: its index as a float). Advance every copy one step and write `observations`, `rewards`, `terminated` (a terminal state) and `truncated` (the step limit). A copy whose episode ends starts its next episode in the same call: its row of `final_observations` gets the observation it ended on, and its row of `observations` the first one of the next episode. Rows of copies that did not end are left alone in `final_observations`. When `out.reward_terms` or `out.ended_by` is not null, fill it too (see "Reward terms and endings" below). Return false with `LastError()` when a step fails |
| `std::string LastError()` | Why the last `Reset` or `Step` failed |
| `std::vector<PluginEnvironmentStat> Stats()` | Optional (default: none). Numbers about the copies so far, `{label, value, note}` ("Difficulty", "0.35", "curriculum, rising"); the RL Training Dashboard shows them as cards beside the return, read once per update between steps |
| `void LabelShownCopy(const PluginShownCopyLabel& label)` | Optional (default: ignored; API 1.4). How your view names the copy `ShowCopy` shows, each part optional: `subtitle` (the line under the task's name, "Preview of update 1,580"), `status` ("Training preview") and `rows` put first in your live numbers (`{"Networks of", "update 1,580"}`). `watch_only`: the copy is a training's own, so your view must not change it (drop the user's pushes, throws and ground changes for it). `ShowCopy` starts it empty (your view's own words). The Engine labels its training preview and a training copy shown while it trains |
| `bool ShowCopyAsGhost(int copy, const std::string& name)` | Optional (default: false, no ghost; API 1.4). Shows copy `copy` see-through in your view beside the copy another batch shows (`ShowCopy`), as later Resets and Steps move it, until `ShowCopyAsGhost(-1, "")` or `Release`: a second policy to compare. `name` names it (the policy). The Engine calls it when Policy Playback plays a second saved policy beside the first (**Show as a ghost**): that batch has the same environment and seed, and the played copy is labelled with a `Policy` row. Draw it only when it plays the same model and scene as the shown copy; return false when your view draws no ghost (the Engine then shows its numbers only) |
| `int RewardTermCount() const`, `int EndingCount() const` | Optional (default: 0; API 1.7). How many reward terms `Step` writes per copy and how many endings `ended_by` counts, for an environment that names them ([Reward terms and endings](#reward-terms-and-endings-api-17)). The Engine refuses a batch whose numbers are not the description's |
| `bool ShowCopy(int copy)` | Optional (default: false, no picture). Name the panel that shows it in `PluginEnvironmentInfo::view_panel_id`; the Engine opens that panel when it plays a policy. Show copy `copy` in your own view as later `Reset`s and `Step`s move it, until `ShowCopy(-1)` or `Release`; the Engine calls it to play a trained policy. Return false for a copy out of range. The batch must still not use your plugin object: share a small state object with your view instead (the MuJoCo plugin publishes the copy's `mj_getState` into a slot its viewport reads) |
| `void Release()` | Free the batch in your own module (`delete this`) |

Every buffer is flat, row-major, one row per copy, so the Engine moves all
copies' data in one piece per step. A batch stands alone: it must not use
your plugin object, because it may outlive your `OnShutdown` (the Engine keeps
your library loaded until the last batch is released). One thread at a time
calls a batch; step the copies on your own threads if you like. Every call
is crash-isolated: a crash comes back as an error instead of ending the Engine.
`cyxwiz-plugin-check` steps each environment and holds what it does against
these rules ([What the check asks of an environment](#what-the-check-asks-of-an-environment)).

Every observation, reward and final observation you write is a finite number:
no NaN and no infinity. The Engine does not repair one, and what reads it
ends with the reason: `cyxwiz-plugin-check` and **Check task** report it
(*Finite numbers*), an evaluation ends on a reward that is not finite, a
PPO run ends at the update whose gradient it spoils, and a SAC, TD3 or DQN
run ends at the step that wrote it and names the copy and the number. An
environment whose simulation can become unstable ends that copy's episode,
with an ending of its own, before it writes such a number.

<!-- not compiled: a sketch; the full provider is plugins/simulation/mujoco -->
```cpp
std::vector<PluginEnvironmentInfo> GetEnvironments() override {
    PluginEnvironmentInfo pendulum;
    pendulum.id = "Pendulum-v0";
    pendulum.name = "Pendulum";
    pendulum.observation = {{"Direction", 2}, {"Speed", 1, "rad/s"}};
    pendulum.actions = {{.name = "Torque", .unit = "N m", .low = -2.0f, .high = 2.0f}};
    pendulum.max_episode_steps = 200;
    return {pendulum};
}
PluginEnvironmentCreateResult CreateEnvironments(const std::string& id,
                                                 const std::map<std::string, std::string>& settings,
                                                 int count) override {
    return {new PendulumBatch(count), {}};  // PendulumBatch : IEnvironmentBatch
}
```

#### Reward terms and endings (API 1.7)

An environment whose reward is a sum of parts can name them, and the RL
Training Dashboard then shows where the return comes from and how episodes
ended. Both are optional: an environment that names nothing reports its reward
as one number, as before.

| Field | What you write |
| --- | --- |
| `PluginEnvironmentInfo::reward_terms` | One `PluginEnvironmentRewardTerm` per part of the reward: `name` ("forward") and, optional, a `note` shown beside it ("travel_speed x 2"; UTF-8). Fill it in `GetEnvironments` and `DescribeEnvironment`; the order is the order of the step buffer |
| `PluginEnvironmentInfo::endings` | The names of the reasons an episode can end before its step limit ("tipped_over"), in the order `ended_by` counts them |
| `PluginEnvironmentStepBuffers::reward_terms` | `[count x reward_terms.size()]` floats, or null when the Engine does not ask. For each copy, each term's part of this step's reward, weight included: the parts of a copy add up to its `rewards` entry. Written for every copy on every step |
| `PluginEnvironmentStepBuffers::ended_by` | `[count]` `int32_t`, or null. For a copy that terminated in this step, the index in `endings` of the reason; -1 for a copy that goes on, was cut at its step limit, or ended for a reason you do not name |

Your batch also says how many of each it writes, so that a step never writes
past the Engine's buffers:

| `IEnvironmentBatch` function | What you return |
| --- | --- |
| `RewardTermCount()` | The number of reward terms `Step` writes per copy: `reward_terms.size()` of the environment as it is with the batch's settings. Default 0 |
| `EndingCount()` | The number of endings `ended_by` counts: `endings.size()`. Default 0 |

The Engine compares both with the description (`DescribeEnvironment` with the
same settings) when it creates the batch, and refuses a batch that differs
(*... copies that write 1 reward terms and 1 endings, but it describes 2 and
1*). A reward term or an ending with an empty name is refused when the plugin
registers. `cyxwiz-plugin-check` steps each environment with both buffers and
fails when a copy's terms do not add up to its reward, or when `ended_by` is
out of range or names an ending for a copy that did not terminate.

The Engine sums each term per copy over an episode, as it sums the reward, and
keeps the last 100 episodes: the dashboard's parts add up to its mean return.
A copy that terminated with `ended_by` -1 is counted under *another reason*.

<!-- not compiled: a sketch; a whole environment that names its terms is NamedTermsEnvironment in cyxwiz-engine/tests/test_ppo_trainer.cpp -->
```cpp
info.reward_terms = {{"forward", "speed x 2"}, {"effort", ""}};
info.endings = {"fell"};

// in Step, for copy i:
out.rewards[i] = forward + effort;
if (out.reward_terms) {
    out.reward_terms[2 * i] = forward;
    out.reward_terms[2 * i + 1] = effort;
}
if (out.ended_by) out.ended_by[i] = fell ? 0 : -1;

// in the batch:
int RewardTermCount() const override { return 2; }
int EndingCount() const override { return 1; }
```

#### Named quantities (API 1.7)

An environment can list what it can measure, by name: a joint's position, a
body's place, a room's temperature. The Engine can then select some of them
once and read them for every copy after each reset and step. It is optional:
an environment that lists nothing is used as before.

The Engine reads the quantities a task's Python terms measure
([Write a reward term in Python](guides/reward-terms.md)); a task without such
terms reads none. `cyxwiz-plugin-check` reads them all.

| Field or function | What you write |
| --- | --- |
| `PluginEnvironmentInfo::quantities` | One `PluginEnvironmentQuantity` per thing you can measure: `name` (stable, unique in the environment, such as `body/torso.position`), `label` and `description` for people, `group` (how a picker groups them, such as "Bodies"), `size` (numbers per copy, 1 or more) and `unit` (the unit the numbers are in, as SI text: `m`, `rad/s`; `1` for a number without one; empty when you do not know it). The Engine reads the list from `DescribeEnvironment`, which gives what `GetEnvironments` lists unless you override it |
| `bool SelectQuantities(const std::vector<std::string>& names)` | Called once, before the first `Reset`. The quantities `ReadQuantities` gives, in this order, for as long as the batch lives. Resolve the names here, so that reading copies numbers only. Return false, with the reason in `LastError`, for a name you do not have. The Engine asks only for names the description lists, each once |
| `int QuantityWidth() const` | The numbers per copy of the selection: the sizes of the selected quantities added up |
| `bool ReadQuantities(float* values, float* final_values)` | Called after a `Reset` or a `Step` that returned true, by the thread that steps. `values` is `[count x QuantityWidth()]`: each copy's values now (for a copy whose episode ended in the last `Step`, its new episode's start). `final_values` has the same shape and may be null: for each copy whose episode ended in the last `Step`, write the values that episode ended on, and leave the other rows as they are (the rule of `final_observations`) |

The Engine refuses an environment whose list has an empty name, a name twice
or a size below 1 when the plugin registers. It refuses a selection with a
name the description does not list or a name given twice, a second selection
for the same batch, one made after the first `Reset`, one of more than
1,048,576 numbers per copy, and a batch whose `QuantityWidth()` is not the sum
the description's sizes give (the Engine's buffers have that size).

`cyxwiz-plugin-check` selects every quantity of each environment that lists
some, and steps two batches of the same seed side by side, 20 steps with the
middle of each action's range. It fails when a value is not written or is not a
number, when the two batches differ, when a copy whose episode ended does not
get all its final values, or when a copy that goes on gets some. It prints how
many episodes ended: with 0, the final values were not checked.

<!-- not compiled: a sketch; a whole environment with quantities is CartPoleBatch in cyxwiz-engine/src/plugin/builtin/classic_control_environments.cpp -->
```cpp
info.quantities = {{"cart.position", "Cart position", "Cart", "Where the cart is on the track", 1, "m"},
                   {"pole.angle", "Pole angle", "Pole", "How far the pole leans from upright", 1, "rad"}};

// in the batch:
bool SelectQuantities(const std::vector<std::string>& names) override;  // keep each name's index
int QuantityWidth() const override { return static_cast<int>(selected_.size()); }
bool ReadQuantities(float* values, float* final_values) override {
    for (int i = 0; i < count_; ++i) {
        for (size_t k = 0; k < selected_.size(); ++k) values[i * selected_.size() + k] = Now(i, selected_[k]);
        if (final_values && ended_in_last_step_[i])
            for (size_t k = 0; k < selected_.size(); ++k) final_values[i * selected_.size() + k] = EndedOn(i, selected_[k]);
    }
    return true;
}
```

#### Starting single copies again (API 1.7)

A task can have endings written in Python
([Write an ending term in Python](guides/ending-terms.md)). The Engine asks
them after your step, so you did not see those episodes end. When your batch
can start one copy again, say so, and such a task works with your environment.

| Field or function | What you write |
| --- | --- |
| `PluginEnvironmentInfo::restarts_copies` | `true` when your batch implements `RestartCopies`. Default `false`: the Engine then refuses a task with an ending in Python |
| `bool RestartCopies(const uint8_t* which, float* observations)` | Ends the episode of each copy whose `which` entry is not 0 and starts its next one, as `Step` does for a copy that reached a terminal state. `which` is `[count]`, `observations` is `[count x ObservationSize()]`: write the marked copies' first observations and leave the other rows. `ReadQuantities` then gives those copies' new start, and in `final_values` the values they ended on. Called at most once after a `Step`, only for copies whose episode went on in it. Return false, with the reason in `LastError`, when you cannot |

Draw the new episode's random numbers from the copy's own generator, as in
`Step`, so that one seed still gives one run. Your rewards of that step are
those of a copy that goes on: you wrote them before the ending was asked. A copy
you cut at the step limit in the same step is not in `which`, since it started
again already. `cyxwiz-plugin-check` restarts one copy of each environment that
says it can, in two batches of the same seed; an environment that takes its task
from the graph is not stepped there.

#### Saving the copies, so that a run goes on exactly (API 1.9)

A training that was stopped can go on later from its checkpoint
([Resume a run](../usage/rl_training.md#resume-a-run)). The networks and the
statistics are the Engine's to keep. The copies are yours: without them the
run starts new episodes, and each copy loses the episode it was in. A batch
that saves its copies lets the run go on as if it had never stopped, and
**Resume a run** then says **Exact**. Derive the batch from
`IEnvironmentBatchState` as well
(`plugin/interfaces/i_environment_batch_state.h`):

<!-- not compiled: a sketch; whole batches of this kind are cyxwiz-engine/tests/environment_plugin_cpp.cpp and plugins/simulation/mujoco/src/env/mj_env_batch.cpp -->
```cpp
class PendulumBatch : public IEnvironmentBatch, public IEnvironmentBatchState {
public:
    bool SaveState(std::vector<uint8_t>& state) override;           // every copy as it is now
    bool RestoreState(const uint8_t* state, size_t size) override;  // bytes SaveState gave
    // ...
};
```

| Function | What you write |
| --- | --- |
| `bool SaveState(std::vector<uint8_t>& state)` | Every copy as it is now, in bytes that only your plugin reads: at least one byte, because the Engine counts a save without bytes as failed. Called between two steps, after a `Reset`, a `Step`, a `RestartCopies` or a `RestoreState` that returned true, by the thread that steps the batch: at every update of a PPO run and every report of the others, so keep it cheap. Return false, with the reason in `LastError`, when you cannot: the run trains on and does not ask again, and a run that goes on later then starts new episodes |
| `bool RestoreState(const uint8_t* state, size_t size)` | Bytes a `SaveState` gave (never none), for a batch made with the same environment, settings and count, new or already stepped. They are the Engine's: read them during the call only. Return true only when every copy goes on as the saved one would have: the next `Step` writes the numbers it would have written. Return false, with the reason in `LastError`, for bytes you do not take. The Engine then resets the batch before it steps it again, and shows your reason |
| `bool CanSaveState() const` | Optional (default: true). Return false when this batch cannot save its copies after all, as for a model whose simulation keeps more than you can read. Asked once, when the batch is made |

What to save:

- Everything the next `Step` reads: each copy's simulation state, its random
  generator, its steps so far, and what your rewards, endings and quantities
  remember from earlier steps. Also what the copies share, such as a
  curriculum.
- Not the view: which copy `ShowCopy` shows, or what the user does to it
  there.

What makes it exact:

- A `Step` must read nothing that a restored copy does not have. A value your
  simulation derives from its state, and that is one step old when `Step`
  reads it, is fresh after a restore: compute it from the state where you
  read it, or save it.
- Test it: step a batch, save, step it further; make a second batch, restore
  and step it the same way. Every number must be the same bit for bit, and
  the two must save the same bytes at the end. Let episodes end on both
  sides of the save.

What to refuse:

- Start the bytes with a mark of your own and the number of their layout, and
  refuse another layout, another count of copies, other settings, or bytes
  that end early. They may come from an older version of your plugin, or from
  a file that was damaged.
- Check all of it before you change a copy. The Engine resets a batch that
  refused before it steps it again, so the batch must still take a `Reset`.
- Words a user can act on (*The copies were saved with MuJoCo 401 and this is
  MuJoCo 402*): the dashboard shows them in the hover text of the run's
  *Resumed at* line.

The Engine takes at most 1 GB of bytes from a batch. A task with terms
written in Python is trained without saved copies, whatever its environment
offers. A plugin built without run-time type information (`/GR-`,
`-fno-rtti`) offers no saved copies: `environment_plugin.h` finds the class
with `dynamic_cast`.

**In C**, a batch's `extension` answers the name
`CYXWIZ_ENVIRONMENT_STATE_NAME` with a `CyxwizEnvironmentState`
(`plugin/environment_state_api.h`): its `save` writes the bytes to a
`CyxwizBytes`, as text is written to a `CyxwizText`, and its `restore` takes
them. A piece written with a size at address null fails the save, as a save
without bytes does. The file is frozen as `plugin/environment_api.h` is.

### `IEnvironmentRulesProvider` (an environment's rules in words, optional)

An environment's description says how many numbers a policy sees and gives.
This interface says what they are: how an episode starts, each observation and
action with its unit, what is rewarded and what ends an episode. The Engine
shows it on the **Task rules** tab of the
[RL Training Dashboard](../usage/rl_training.md#the-task-rules-tab), before
and during training.

A plugin without it works: the tab then shows the description's observation
groups, actions, reward terms, endings and step limit, and "Not described by the
plugin" for the rest.

| Function or field | What you write |
| --- | --- |
| `bool DescribeRules(const std::string& id, const std::map<std::string, std::string>& settings, PluginEnvironmentRules& rules, std::string& error)` | The rules of environment `id` as these settings make it, the task of a task-from-graph environment included (the settings `DescribeEnvironment` gets). Return false, with the reason in `error`, when you cannot tell |
| `PluginEnvironmentRules::physics` | What simulates it, with its version. Empty: not told |
| `PluginEnvironmentRules::source` | Where the rules are written, for a reader who wants to change them. Empty: not told |
| `PluginEnvironmentRules::rules` | One `PluginEnvironmentRule` per rule, in the order to show them |
| `PluginEnvironmentRule::kind` | `Start` (how an episode starts), `Observation`, `Action`, `Reward`, `Ending` (a terminal state), or `During` (what else happens while an episode runs: pushes, sensor noise, a delayed action) |
| `PluginEnvironmentRule::name` | Its name for people. Never empty |
| `PluginEnvironmentRule::text` | One sentence. May be empty |
| `PluginEnvironmentRule::unit` | The unit of an `Observation`'s or an `Action`'s numbers, as SI text (`m`, `rad/s`). Empty: they have none, or you do not know it. The other kinds say their units in the text |
| `PluginEnvironmentRule::size` | How many numbers it covers, 1 or more ("Joint positions": 6) |

- **Sizes.** The `Observation` rules together cover the observation, in its
  order: their sizes add up to the numbers your `DescribeEnvironment` gives for
  the same settings. The `Action` rules add up to its number of `actions`; the
  Engine shows each one's bounds from there. Leave a kind out when you do not describe it.
- **Endings.** The step limit is not an ending: the Engine shows it from
  `max_episode_steps`. For an environment that never ends early, say so in an
  `Ending` rule.
- **Python terms.** The Engine lists a task's Python terms itself. Your sizes
  are your own part, as in `DescribeEnvironment`.
- **What is refused.** Rules with an empty name, an unknown kind, a size below 1
  or sizes that do not add up are left out as a whole. The tab says which
  plugin gave them and what is wrong, and shows the description instead. The
  environment still trains.
- **Threads.** Called from any thread, possibly several at once and while a run
  steps your environments. The Engine asks
  when the environment, its settings or the loaded plugins change, when the tab
  is opened and when a run starts, not every frame. It copies the words during
  the call.

<!-- not compiled: a sketch; a whole provider is ClassicControl in cyxwiz-engine/src/plugin/builtin/classic_control_environments.cpp -->
```cpp
bool DescribeRules(const std::string& id, const std::map<std::string, std::string>& settings,
                   PluginEnvironmentRules& rules, std::string& error) override {
    rules.physics = "Cart-pole equations, Euler steps";
    rules.source = "cartpole.cpp";
    rules.rules = {
        {PluginRuleKind::Start, "Near rest", "Every value is drawn from -0.05 to 0.05"},
        {PluginRuleKind::Observation, "Cart", "Its position, then its speed", "", 2},
        {PluginRuleKind::Observation, "Pole angle", "How far the pole leans from upright", "rad"},
        {PluginRuleKind::Observation, "Pole speed", "How fast the pole turns", "rad/s"},
        {PluginRuleKind::Action, "Push", "0 pushes the cart left, 1 pushes it right"},
        {PluginRuleKind::Reward, "Each step", "+1"},
        {PluginRuleKind::Ending, "Pole down", "The pole leans more than 12 degrees"}};
    return true;
}
```

### `IEnvironmentEvaluationProvider` (testing a policy fairly, optional)

A policy is tested on conditions: settings of your environment that differ
from the ones it was trained with. The Engine plays the episodes, from the same
starts for every policy, and keeps the results. Only your plugin knows what the
settings mean, so this interface answers three questions: which conditions are
worth playing, whether training already covered one, and which endings are the
goal.

A plugin without it works: people write their own conditions, the Engine refuses as held out only settings
equal to the training's, and no ending is called the goal.

| Function or field | What you write |
| --- | --- |
| `bool DescribeEvaluation(const std::string& id, const std::map<std::string, std::string>& settings, PluginEnvironmentEvaluation& evaluation, std::string& error)` | Conditions and goals for a policy trained on environment `id` with these settings. Return false, with the reason in `error`, when you cannot tell |
| `PluginEnvironmentEvaluation::conditions` | One `PluginEvaluationCondition` per condition, in the order to show them. May be empty |
| `PluginEvaluationCondition::name` | Its name for people. Never empty, and no two the same |
| `PluginEvaluationCondition::text` | One sentence on what it tests. May be empty |
| `PluginEvaluationCondition::settings` | The settings that differ from `settings`, by key |
| `PluginEnvironmentEvaluation::goals` | The names, from `PluginEnvironmentInfo::endings`, of the endings that mean success. Empty when none does. The step limit is no ending, so an environment whose policy should last names none |
| `bool CompareWithTraining(const std::string& id, const std::map<std::string, std::string>& trained, const std::map<std::string, std::string>& played, PluginTrainingCoverage& coverage, std::string& error)` | Whether a policy trained with `trained` could have met the condition `played`. Both are whole settings; a missing one is at its default. Return false when you cannot tell |
| `PluginTrainingCoverage::covered` | True when training could have met any part of the condition. Settings that draw from a range cover everything in it, and an overlap is enough. An episode longer than the training's is not covered: training met none of the steps past its limit |
| `PluginTrainingCoverage::trained_on` | What training met, to read after "trained on": "episodes of up to 500 steps". May be empty |

- **Held out.** A condition a person calls held out is refused, before anything
  is played, when you say training covered it. Your `trained_on` is part of the
  message. The Engine checks the seeds itself.
- **What is refused.** An answer with a nameless condition, two of one name, a
  setting the environment does not have, or a goal that is not one of its
  endings is left out as a whole, with the plugin's name and the reason.
- **Python terms.** The Engine does not pass a task's Python terms to you, and
  their endings cannot be goals.
- **Threads.** Called from any thread, possibly several at once and while a run
  steps your environments. Answer from what you already know.

<!-- not compiled: a sketch; a whole provider is ClassicControl in cyxwiz-engine/src/plugin/builtin/classic_control_environments.cpp -->
```cpp
bool CompareWithTraining(const std::string& id, const std::map<std::string, std::string>& trained,
                         const std::map<std::string, std::string>& played, PluginTrainingCoverage& coverage,
                         std::string& error) override {
    PluginEnvironmentInfo before, now;
    if (!DescribeEnvironment(id, trained, before, error) || !DescribeEnvironment(id, played, now, error)) return false;
    coverage.covered = now.max_episode_steps <= before.max_episode_steps;
    coverage.trained_on = "episodes of up to " + std::to_string(before.max_episode_steps) + " steps";
    return true;
}
```

### `ITaskProvider` (tasks built in the graph, API 1.7)

A task is what an environment asks of a robot: what the policy observes, what
it is rewarded for, when an episode ends, how an episode starts and what an
action does. A plugin that builds its tasks from such terms tells the Engine
which kinds of term it has. The user then puts a task together on the canvas:
one node per group (**Observations**, **Rewards**, **Ends**, **Start**,
**Actions**) wired into the **Environment** node. The Engine hands the task to
your environment as text.

Derive from it in the class that is your `IEnvironmentProvider`. You also list one environment whose
`PluginEnvironmentInfo::task_setting` names the setting that takes the task:
that environment runs what the graph describes.

| Function | What you do |
| --- | --- |
| `PluginTaskDescription DescribeTasks()` | Asked once when the plugin starts. `kinds`: one `PluginTaskTermKind` per kind of term (`group`, `kind` as the document writes it, `label`, `description`, `parameters`). `fields`: numbers of the task itself, not of one term (the document's `"fields"`). `file_extension` and `file_label`: your own task files, when you have them (`".task.json"`, `"Task file"`). `models_panel_id`: your panel where the user adds models; empty for none. A kind without a name or a label, or listed twice in its group, is left out with a warning |
| `std::vector<PluginTaskModel> GetTaskModels()` | The models a task can be about now: `reference` (what the document's `"model"` holds) and `label`. Asked each time the Engine lists them, so a model the user added in your panel appears |
| `PluginTaskCheck CheckTask(const std::string& task)` | Checks a task document against its model and describes its terms (the table after this one). Called when the task changes, not every frame; keep the last model you loaded |
| `bool WriteTaskFile(const std::string& task, const std::string& path, std::string& error)` | Writes the task as one of your task files. False with the reason |
| `bool ReadTaskFile(const std::string& path, std::string& task, std::string& error)` | Reads one of your task files into a task document. False with the reason |

A `PluginTaskParameter` says how a term's parameter is typed: `key` (as the
document writes it), `label`, `description`, `kind`, and, by kind, `part_kind`,
`options`, `count` and `unit`; `required` and `default_value` say what happens
when the user leaves it empty.

| `PluginTaskParameterKind` | The value in the document |
| --- | --- |
| `Number` | A number, or `{"setting": key, "times": factor}`: a task setting times a factor |
| `Numbers` | A list of `count` numbers (`count` 0: any length) |
| `Choice` | One of `options`, as its value |
| `Flag` | `true` or `false` |
| `Part` | The name of one part of the model, from `PluginTaskCheck::parts` of `part_kind` |
| `Parts` | A list of such names |
| `Text` | A word the user types |

#### The task document

Wherever a task travels (`CheckTask`, `WriteTaskFile`, `ReadTaskFile` and the
environment's task setting) it is UTF-8 JSON of this shape. The Engine writes
it and your plugin reads it:

```json
{
  "format": 1,
  "model": "<a reference GetTaskModels listed>",
  "about": {"name": "Go1 walk", "description": "Walk forward."},
  "fields": {"frame_skip": 10},
  "settings": [{"key": "top_speed", "label": "Top speed", "value": 1.0, "unit": "m/s",
                "description": "", "min": 0, "max": 5, "integer": false}],
  "observations": [{"kind": "joint_positions", "name": "joints", "params": {}}],
  "rewards": [{"kind": "travel_speed", "name": "forward",
               "params": {"body": "trunk", "weight": {"setting": "top_speed", "times": 2}}}],
  "ends": [], "start": [], "actions": []
}
```

- A term's `"kind"` is a `PluginTaskTermKind::kind` of its group. Its `"name"`
  is the user's, unique in its group.
- A parameter the user left empty is not written. A list the user emptied is
  not written either.
- A field is a number or a task setting times a factor.
- Of a setting, only `"key"` and `"value"` are always there. A setting without
  `"min"` has no minimum, and one without `"max"` has no maximum.
- `"about"` is your plugin's own: text under keys you choose, which
  `ReadTaskFile` gives with a task. The Engine keeps it with the graph, hands
  it back unchanged, and leaves the key out when there is none.
- `"engine_terms"`, when it is there, counts the terms the Engine runs itself
  from the user's Python bundles, by group:
  `{"rewards": 2, "observations": 1, "ends": 1}`. They are not in the lists.
  Accept a task without a reward of yours when it counts rewards, and without
  an ending of yours always; the Engine adds its terms' numbers and ends their
  copies after each step.
- A task still being put together reaches `CheckTask` too: a group can be
  empty, and the model can be missing. Say what the task lacks; do not throw.

Text is UTF-8 everywhere in this interface: the document, a model's reference
and label, a part's name, a message, and a task file's path. Make a path with
`std::filesystem::path(std::u8string(...))`, not with the computer's code page.
Bytes the Engine cannot write as UTF-8 reach you as the replacement character.

#### What `CheckTask` returns

| `PluginTaskCheck` field | What you write |
| --- | --- |
| `fits` | True when the task can run on its model |
| `message` | One line. Fits: the facts (*The task fits its model: 3 observations, 2 rewards ...*). Does not fit: what is wrong, naming the term (*Reward 'forward': the model has no body 'trunk2'.*) |
| `group`, `term`, `key` | The term at fault, so the Engine can show it: its group (`PluginTaskGroup`), its place in the group's list, and the parameter's `key` (`"name"` or `"kind"` for the term's name or kind; empty for the whole term). -1 and empty when the fault is not one term's |
| `terms` | One list per group, one `PluginTaskTermSummary` per term in the document's order: `note` (the term in words), `value` (a short text at the row's end, such as a weight) and `detail` (one more line, such as what a step of a reward can give). Fill what you can when the task does not fit |
| `group_notes` | One line per group for its node (*46 values*); empty for none |
| `parts` | The names `Part` and `Parts` parameters offer, by `kind`, read from the task's model, each with an optional `note` on where the names come from (*From the model's bodies.*) |
| `advice` | Optional, when the task does not fit: one more line on how to put it right |

#### The environment that runs the task

List one environment with `task_setting` set to a key of your choice. The
Engine fills that setting with the task document from the task nodes wired into
the **Environment** node, and never draws it as a field. The key need not be in
`settings`, and no other setting may use it.

As `GetEnvironments` lists that environment it has no task yet, so its
observation and action sizes may be 0. `DescribeEnvironment` and
`CreateEnvironments` receive the task in the settings and give the real sizes,
reward terms and endings. A task that does not fit makes `DescribeEnvironment`
fail with the reason, which the graph shows on the node.

#### Threads

The Engine calls the `ITaskProvider` functions one at a time, not always from
the same thread. It can call them while a training run steps your environments on
other threads: guard what the two share. An exception one of these functions
throws is caught and shown to the user with its own words.

`cyxwiz-plugin-check` checks a plugin's task terms without stepping the task
environment: the plugin must list term kinds, a check of an empty task must say
why it does not fit, and a plugin with an `ITaskProvider` must list an
environment that takes a task.

### `IDataProvider`, `IAnalyticsProvider`

A dataset format and a dataset analytic. Data crosses in both directions as
the Arrow C stream interface (`arrow_c_stream.h`, the structs of the Apache
Arrow specification): a stream of record batches with one schema. The SDK
ships no Arrow library and needs none. Fill or read the structs by hand, or
with any Arrow library of any version (Arrow C++ `arrow::ExportRecordBatchReader`
/ `ImportRecordBatchReader`, nanoarrow, arrow-rs).
`plugins/examples/data_formats` (in the SDK `examples/plugins/data-formats`)
does both by hand, with no Arrow library; [Data plugins](guides/data-plugins.md)
walks through it.

Both interfaces took this shape in plugin API 1.3. The Engine calls them
only in a plugin whose `plugin.json` declares `api_version` 1.3 or newer. An
older plugin loads and its other interfaces work, but the Plugin Manager and
the check say *IDataProvider: built for plugin API 1.2.0; it needs 1.3.0 or
newer (rebuild the plugin)*.

`IDataProvider`:

| Method | Called | Contract |
|---|---|---|
| `std::vector<PluginDataLoaderInfo> GetLoaders()` | Once, when the plugin starts | One entry per format: `loader_id` (unique across plugins), `format_name` (shown to the user), `extensions` (any case, with or without the dot), `description`. An entry without an id, a name or an extension is skipped; an id another plugin already registered is skipped with a warning |
| `bool CanLoad(loader_id, file_path)` | When a file's extension matches the loader | Whether this loader reads the file. It may read the file's beginning. Return false for a file of another format with the same extension |
| `bool OpenDataset(loader_id, file_path, ArrowArrayStream* out, std::string& error)` | On a worker thread | On success fill `*out` and return true. The Engine reads the stream maybe after `OpenDataset` returned, copies each batch into its own memory, and calls `out->release` once. On failure return false with `error` (the user sees *&lt;format_name&gt; could not open &lt;file&gt;: &lt;error&gt;*) and leave `*out` untouched. An error while streaming: return non-zero from `get_next` and the message from `get_last_error` |

Give numbers a numeric type (`g` float64, `f` float32, `l` int64, `i`
int32) and text `u` (UTF-8): training and the Explore tabs work on numeric
and text columns. Return batches of a bounded size (the example uses
50,000 rows), so a file larger than memory streams.

Data Input lists each loader in its **Format** list as *&lt;format_name&gt;
(plugin)* and in the file types of **Browse...**; a Data Input stores it as
`file_type` `plugin:<loader_id>` (lower case). Detection by extension: a
format the Engine reads itself wins, then a loader whose `CanLoad` accepts
the file. On Apply the Engine streams the file once into a Parquet copy in
the project's cache and reads that copy until the file is newer or your
plugin's `version` (plugin.json) changes: raise the version when your reader
returns different data for the same file.

`IAnalyticsProvider`:

| Member | Contract |
|---|---|
| `std::vector<PluginAnalyticsInfo> GetAnalytics()` | One entry per analytic: `analytics_id` (unique across plugins), `name`, `description`, `category` (groups analytics, e.g. *Distribution*), `columns` (`AnalyticsColumns::Any`, `Numeric` or `Text`: the columns the user may pick), `min_columns` (at least 1), `max_columns` (0: no limit) |
| `AnalyticsResult Compute(analytics_id, ArrowArrayStream* data)` | On a worker thread, when the user presses Run in Explore > Plugins. `data` streams the columns the user picked, in the order picked, every row: in batches, a table kept on disk one row group at a time. The Engine owns the stream and releases it after `Compute` returns: read it during the call, do not keep it. If the user cancels, `get_next` fails and the answer is dropped. A crash or exception inside `Compute` is caught: the user sees its message and the Engine keeps running |

`AnalyticsResult`: a number (`scalar_value` with `has_scalar`, shown large),
labelled values (`vector_value` with `vector_labels`, shown as bars and as a
table the user can copy or export as CSV), and `text_value` (shown as a note
under them); any combination. On failure set `success = false` and `error_message`. An
empty `name` or `category` is filled from the analytic's info.

Unloading a plugin waits until its streams are read and its analytics have
returned, then frees its library. Data already read stays readable.

### Programs a plugin brings: `IProgramService` (API 1.8)

A plugin can carry a program of its own, such as an editor with its own
window or a converter, and start it. The Engine starts only what
`plugin.json` lists, without a shell or a console window.

<!-- not compiled: part of a plugin.json -->
```json
"permissions": ["UIModify", "SystemCommands"],
"programs": [
    {
        "id": "viewer",
        "name": "Scan Viewer",
        "entry": {
            "windows": "programs/viewer/viewer.exe",
            "linux": "programs/viewer/viewer"
        },
        "stays_open": true
    }
]
```

| Field | Meaning |
|---|---|
| `id` | Required, unique in the plugin. `a-z`, `0-9`, `.`, `_`, `-`, at most 64 characters, a letter or digit first and last |
| `name` | Required. What the user reads |
| `entry` | Required. The program's file for each system, under `programs/<id>/` of the plugin's folder, not a link to elsewhere and not a batch file. A system left out has no such program |
| `stays_open` | `true`: an application that stays open when the plugin stops or the Engine closes, so the user loses no unsaved work. Default `false`: a helper that ends with the Engine, with its plugin, and with the plugin that started it |
| `used_by` | Ids of other plugins that may start it. Default: only yours |

`PluginContext::GetPrograms()` returns the service, or null when the plugin
does not have the `SystemCommands` permission (both in `plugin.json` and in
`GetRequiredPermissions()`, and allowed by the user). Ask each time you need
it: the user can change the answer. Call it on the UI thread. A program is
named by its `id`, or `<plugin id>/<id>` when another plugin brings it.

| Member | Contract |
|---|---|
| `PluginProgramStatus Status(program)` | `state` is `NotAvailable` (with the reason in `message`), `Stopped`, `Running` or `Ended` (with `exit_code`, -1 when it did not end by itself). Cheap enough to ask every frame |
| `bool Start(const PluginProgramStart&, std::string& error)` | Starts it with your `arguments` and added `environment`. One copy runs at a time; a program with `stays_open` that an earlier run of the Engine left open is not known, so let it say in its `DataDir` that it is open. Put a secret in `environment`: arguments show in the system's process lists |
| `bool Show(program)` | Brings its window to the front. `false` when it shows no window yet, and on Linux and macOS |
| `void Stop(program)` | Asks a program that stays open to close, as its window's X does; ends any other at once |
| `std::filesystem::path ProgramDir(program) const` | Its files. Only read them: an installed add-on with a changed or added file does not load |
| `std::filesystem::path DataDir(program) const` | A folder the Engine keeps for what the program writes. It is the program's working folder, and what the program prints is in `output.log` there |

When the Engine crashes, a helper ends with it on Windows only.

A large program can come as a plugin of its own that the user installs when
they want it. That plugin has a small library, lists the program and names
yours in `used_by`; `Status` tells your plugin whether it is installed.

The example plugin `plugins/examples/program_example` starts a small program
that counts primes, stops it and shows its answer.

## 10. Small types

| Type | Members |
|---|---|
| `PluginVersion` | `major`, `minor`, `patch`; `Parse("1.2.0")`, `ToString()`, `IsCompatibleWith(engine_api)`, comparisons |
| `PLUGIN_API_VERSION_MAJOR`, `_MINOR`, `_PATCH` | 1, 8, 0 |
| `PluginPermission`, `PluginPermissionFlags` | The permission bits; `HasPermission(flags, p)`, `ParsePermissions`, `PermissionsToStrings` |
| `PluginCapability`, `PluginCapabilityFlags` | The capability bits |
| `PluginState` | `Unloaded`, `Loaded`, `Initialized`, `Active`, `Failed`, `Disabled`; `PluginStateToString` |
| `PluginDependency` | `plugin_id`, `version_constraint` |
| `PluginManifest` | The `plugin.json` fields of section 3, plus `plugin_dir` (set by the Engine) and `IsValid()` |

## 11. CMake

| Name | What it is |
|---|---|
| `find_package(CyxWizSDK)` | Finds the SDK; configure with `-DCMAKE_PREFIX_PATH=<SDK folder>`. A version request matches the same major and minor (`find_package(CyxWizSDK 0.2 REQUIRED)`) |
| `CyxWiz::PluginSDK` | The one target to link: the headers, the backend's import library, C++20 |
| `CyxWiz::Backend` | The backend's import library alone |
| `cyxwiz_plugin_folder(<target> [FOLDER <dir>])` | Puts the library in `<dir>/bin` for every configuration and copies `plugin.json` from the current source folder to `<dir>` (default `<build>/<target>`). With MSVC every configuration uses the release C++ runtime (`MultiThreadedDLL`), so Debug builds load. Needs policy CMP0091, which `cmake_minimum_required(VERSION 3.15)` or later turns on |
| `CyxWizSDK_VERSION` | The SDK version (0.2.0) |
| `CyxWizSDK_PLUGIN_API_VERSION` | The plugin API version (1.9) |
| `CyxWizSDK_TEMPLATE_DIR` | The template plugin's folder |

<!-- excerpt: cmake/sdk/CyxWizPluginHelpers.cmake -->
```cmake
function(cyxwiz_plugin_folder target)
    cmake_parse_arguments(PARSE_ARGV 1 _cyxwiz "" "FOLDER" "")
    if(NOT _cyxwiz_FOLDER)
        set(_cyxwiz_FOLDER "${CMAKE_BINARY_DIR}/${target}")
    endif()
    # ...
    if(MSVC)
        set_target_properties(${target} PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    endif()
```

`lib/cmake/CyxWizSDK/CyxWizSDKConfig.cmake` also records, as a comment,
the compiler the Engine was built with (`# Built with: MSVC 19.44... on
Windows`); build your plugin with that compiler
([quickstart](get-started/first-cpp-plugin.md#the-compiler)).

The SDK is in every installation (`runtime/base/<base>/sdk`, see the
quickstart) and is licensed under the Apache License 2.0 (`sdk/LICENSE`,
`sdk/NOTICE`); every SDK header starts with
`SPDX-License-Identifier: Apache-2.0`.

Inside the CyxWiz source tree `CyxWiz::PluginSDK` and
`cyxwiz_plugin_folder` exist too, so one `CMakeLists.txt` builds a plugin in
the tree and against the SDK (the template and
`plugins/examples/activation_nodes` do, with `if(NOT TARGET
CyxWiz::PluginSDK)` around `find_package`). From a Release build of the
sources, `cmake --install <build folder> --config Release --component
plugin_sdk --prefix <folder>` installs the SDK.

## 12. `cyxwiz-plugin-check`

```
cyxwiz-plugin-check [--scratch] [--open <file>]... <plugin folder> [<plugin folder> ...]
```

Loading a plugin copies its library into your plugin cache and reads your
plugin settings, as the Engine does. `--scratch` runs the check in a user
profile of its own, removed at the end, so your cache, settings and
permissions stay as they were: use it in scripts and CI.

The tool is `runtime/base/<base>/cyxwiz-plugin-check` (`.exe`). Start it
with `cyxwiz-cli plugin-check <plugin folder> ...` from the installation
folder, on every platform: `cyxwiz-cli` finds the active base, sets the
library path, keeps your current folder for relative paths, and returns the
tool's exit code ([quickstart](get-started/first-cpp-plugin.md#3-check-it) has the
PowerShell, Command Prompt and shell forms, and the CyxWiz 1.0.7 commands,
which has no `cyxwiz-cli`). In a source build run
`bin/Release/cyxwiz-plugin-check` directly, with ArrayFire on `PATH`.

A plugin with `dependencies` is checked with those plugins running: give
their folders on the same command line, in any order. Each folder is still
checked in its own turn.

For each folder it:

1. reads `plugin.json` (*FAIL plugin.json: ...*);
2. starts the plugins that `dependencies` names, and those they need in turn,
   each once, from the folders given (*needs &lt;id&gt;: started from
   &lt;folder&gt; for this check*);
3. loads the library the way the Engine does, API version and
   fingerprint included (*FAIL the plugin did not load: &lt;reason&gt;*);
4. grants `FileSystem`, `Network`, `SystemCommands` and `Python`, when
   `plugin.json` declares them, for this run only, saving nothing
   (*permission X: granted for this check only (the Engine asks the user)*);
   a plugin started in step 2 gets the same (*permission X of &lt;id&gt;:
   ...*);
5. initialises the plugin (*FAIL the plugin did not initialise: ...*). When a
   needed plugin is not among the folders, the line says which folder to add;
6. for each trainable node: calls `InferOutputShape` with the default
   settings for each sample shape the gradient check uses (`[3]` and
   `[4, 5]`), prints *node ...: refuses a [4, 5] input ...* for one it
   refuses, then runs the gradient check on the accepted shapes
   ([developer guide](guides/trainable-nodes.md#8-the-gradient-check));
   prints *ok node ...* or *FAIL node ...* (*refuses every input shape the
   check uses* when it accepts neither);
7. lists the plugin's dataset formats and analytics (*ok dataset format
   ...*, *ok analytic ...*); steps each environment and holds it against its
   contract ([below](#what-the-check-asks-of-an-environment); *ok environment
   ...*, *FAIL environment ...*, or *note environment ...* for a part it could
   not check); lists its panels (*ok panel &lt;id&gt; (&lt;title&gt;), not
   drawn here*: the check has no window) and the programs it brings (*ok
   program &lt;id&gt; (&lt;name&gt;), not started here*, or *FAIL program ...* when its
   file is missing); prints *FAIL not added:
   &lt;reason&gt;* for each node, format or analytic the Engine refused, and
   *FAIL the plugin registered no nodes, dataset formats, analytics,
   environments or panels, and brings no programs* when there is none;
8. for each `--open <file>`, when the plugin adds a dataset format: picks
   the format as Data Input does (extension, then `CanLoad`), reads every
   batch, validates the table, prints *ok open &lt;file&gt; as &lt;format&gt;:
   &lt;rows&gt; rows, &lt;columns&gt; columns in &lt;n&gt; batches* and the column
   types, then runs each analytic on the columns it reads and prints its
   answer (*ok analytic &lt;name&gt; on &lt;file&gt; (&lt;columns&gt;): ...*), or a
   *FAIL open ...* / *FAIL analytic ...* line with the reason
   ([data plugin guide](guides/data-plugins.md#7-test-and-debug));
9. unloads the plugin, then those started for it, the last one first.

The last line is *cyxwiz-plugin-check: all plugins pass* or
*cyxwiz-plugin-check: FAILED*. Exit code 0 when every folder and file
passes, 1 otherwise, 2 for no folder or an unknown option. The Engine's log lines are printed too.

### What the check asks of an environment

The check makes two batches of two copies with the default settings, resets
both with one seed and gives them the same actions. Each action is held for 8
steps: the middle, the low bound and the high bound of every number, and each
choice of every action that is a choice. Where an action has no finite bound, a value near
0, or near its one bound, stands in. The check takes 100 steps, and more, up to
1,100, until every action was tried and an episode ended. After 2 minutes it
stops with what it has.

| Checked | It fails when |
| --- | --- |
| Starts | The copies cannot be made or reset |
| Steps | `Step` returns false, throws or crashes |
| Finite numbers | An observation, a reward or a final observation is NaN or infinite, or was not written |
| Same seed, same run | The two batches differ by more than 1e-6 (of the number, for numbers above 1), or an episode ends in one of them only |
| Range of actions | An action's low bound is above its high bound |
| Episode ends | A copy goes on past `max_episode_steps` or is cut before it; `terminated`, `truncated` or `ended_by` is not written; an ended copy has no final observation; `ended_by` is out of range or names an ending for a copy that did not terminate |
| Reward terms | A copy's terms do not add up to its reward |

An environment whose episodes are longer than the trace gets a *note*, not a
failure. One that takes its task from the graph is not stepped.
