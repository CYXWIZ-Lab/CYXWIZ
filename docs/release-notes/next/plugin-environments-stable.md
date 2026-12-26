kind: added
area: extending
page: sdk/plugin-api-reference.md

**A plugin that brings reinforcement learning environments now keeps working in later Engines.** Its environments reach the Engine through an interface that is frozen for plugin API 1: descriptions as text, steps as plain numbers (`plugin/environment_api.h`). A plugin that is only environments needs one line in C++ (`CYXWIZ_ENVIRONMENT_PLUGIN`), no rebuild for a new Engine, and may be built with any compiler of the system, or written in C. Observations are now named groups with a unit, which can be marked as seen by a value network only, and an action is a list in which each entry is a number with its range or a choice of several. The Engine's own learners train on numbers or on one choice, and say so when an environment asks for more.
