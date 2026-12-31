kind: fixed
area: python
page: usage/rl_environments.md

**`pycyxwiz.rl` works from the packaged Engine.** The `_cyxwiz_envs` module it needs is now built with the Engine every time and is in every package; before, the packages left it out, and a developer's build could keep an old one that refused newer plugins. When a plugin or the module does not load, the error names the file and says why: another plugin API version, another Python, or a missing library.
