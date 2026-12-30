kind: added
area: extending
page: sdk/plugin-api-reference.md

**A plugin's environment can save its copies, so that a resumed training goes on exactly.** A batch that also derives from `IEnvironmentBatchState` (`plugin/interfaces/i_environment_batch_state.h`) gives its copies as bytes and takes them back; a plugin in C answers its batch's `extension` for `cyxwiz.environment.state.1` (`plugin/environment_state_api.h`, frozen). It is optional: a batch without it is trained as before, and a run on it that is resumed starts new episodes.
