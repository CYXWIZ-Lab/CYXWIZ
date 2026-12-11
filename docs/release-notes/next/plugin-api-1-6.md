kind: changed
area: extending
page: sdk/guides/troubleshooting.md

The plugin API is now 1.6, and every C++ plugin must be rebuilt against this SDK: the Engine refuses a plugin built before 1.6 with the reason (*The plugin was built with api=1.5; this Engine with api=1.6*) instead of loading it. The recurrent layers (LSTM, GRU, RNN) and the attention and transformer layers a plugin derives from or calls now carry each row's sequence length (`cyxwiz/sequence_lengths.h`: `SequenceLengths`, `SequenceLengthReader`), the RNN layer gained dropout between stacked layers, and `NeuralOpRequest` gained `key_lengths`; together with the plugin manifest losing its `signature` field, these change the layout of types a plugin shares with the Engine. Set `"api_version": "1.6.0"` in `plugin.json`.
