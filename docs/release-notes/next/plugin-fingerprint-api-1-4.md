kind: fixed
area: extending
page: sdk/guides/trainable-nodes.md

A plugin's build fingerprint now reports the plugin API the Engine provides (`api=1.5` in this release; it reported 1.3 while the Engine provided 1.4). A plugin built with this SDK is refused by an Engine that provides an older API, with the reason, instead of loading interfaces that Engine does not have. Plugins built before API 1.5 are refused too and must be rebuilt (see the note on the retired `signature` field).
