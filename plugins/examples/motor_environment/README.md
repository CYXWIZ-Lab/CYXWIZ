# Example Motor Environment: a plugin that is only an environment

A C++ plugin that gives the Engine something to train on: a geared DC motor
turns a load to an angle. The policy sees the angle left and the speed, and
sets the motor's voltage 50 times a second. How heavy the load is differs from
episode to episode, and the policy is not told.

It is the shortest way to bring your own machine or simulator to the Engine:
one C++ class, one line at the end, no panels and no nodes.

| File | What it is |
|---|---|
| `motor_environment.cpp` | The plugin. Its first comment lists the order the Engine calls it in |
| `plugin.json` | The manifest: id, version, plugin API 1.9.0, the `Training` permission, the library of each platform |
| `CMakeLists.txt` | The build: `CyxWiz::EnvironmentSDK` is headers only |
| `built/` | In the SDK only: this plugin already built by CyxWiz, ready to Install |

## Train it

1. **Plugin Manager > Install...**, choose
   `<CyxWiz SDK folder>/examples/plugins/motor-environment/built`.
2. In the **Pattern Browser** (View > Patterns), insert **PPO (MLP 64-64)**
   from Reinforcement Learning, and pick **Motor turn** in its Environment node.
3. Train it. The dashboard shows the reward's two parts and how many episodes
   ended **On target**.
4. In the **Evaluate** tab, play the condition with a heavier load than any of
   the training.

## Build it yourself

Copy this folder out of the installation, then:

```
cmake -S . -B build -DCMAKE_PREFIX_PATH=<CyxWiz SDK folder> -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
<CyxWiz installation>/cyxwiz-cli plugin-check build/motor_environment
```

Any compiler with C++20 will do, and the result keeps loading in later Engines
of plugin API 1 without a rebuild. `build/motor_environment/` is the plugin
folder. If you installed `built/` before, Unload it in the Plugin Manager
first: both have the same id.

## Make it yours

- `Motors::Step` holds the machine: two equations. Put yours there, or call
  your simulator.
- `Task` reads the settings, and `GetEnvironments` describes them with the
  observation, the action, the reward's parts and the endings.
- The rules and the conditions for the **Task rules** and **Evaluate** tabs are
  optional: leave out the class that asks for them.
- Give your plugin an id of its own in `plugin.json`.

## Documentation

`docs/sdk/plugin-api-reference.md` in the CyxWiz repository on GitHub,
<https://github.com/CYXWIZ-Lab/CYXWIZ>, section *Environments in a plugin*,
says what each function gets and gives.

Licensed under the Apache License 2.0 (the SDK's `LICENSE` and `NOTICE`).
