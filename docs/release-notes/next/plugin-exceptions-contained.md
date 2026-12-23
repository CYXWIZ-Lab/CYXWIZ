kind: fixed
area: extending
page: sdk/plugin-api-reference.md

A plugin that throws an exception no longer gets past the Engine's crash protection on Linux and macOS: the call fails and the Engine goes on, as on Windows. On every system the message now carries the plugin's own words (*Plugin 'com.example.sim' threw during StepEnvironments: ...*) in place of an exception code.
