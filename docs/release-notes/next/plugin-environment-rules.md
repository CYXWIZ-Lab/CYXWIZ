kind: added
area: extending
page: sdk/plugin-api-reference.md

A plugin can describe its environments' rules in words with the new optional interface `IEnvironmentRulesProvider` (`plugin/interfaces/i_environment_rules_provider.h`): what simulates an environment, how an episode starts, each observation and action with its unit, the rewards and the endings. The Engine shows them on the RL Training Dashboard's **Task rules** tab, checks that their sizes fit the environment, and names the plugin when they do not. Existing plugins need no change: no existing type and no API version changed.
