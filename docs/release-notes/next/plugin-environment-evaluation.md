kind: added
area: extending
page: sdk/plugin-api-reference.md

A plugin can say how to test a policy of its environments fairly with the new optional interface `IEnvironmentEvaluationProvider` (`plugin/interfaces/i_environment_evaluation_provider.h`): conditions worth playing, whether a policy's training already covered a condition, and which endings are the goal. The built-in Cart Pole offers it. Existing plugins need no change: no existing type and no API version changed.
