kind: added
area: training
page: user-guide/training/audio.md

A new **Voice Activity** node takes the silence out of recordings before a clip is cut from them: only at the ends, or inside the recording too. It compares every 10 ms of a recording with that recording's own quietest tenth, so neither its level nor a steady noise matters, and it does not tell speech from other sounds. It runs once, on the training device, for Train, Validation and Test alike, and its **Result** in **Properties** says how much of the recordings was kept. A recording with nothing above its background is kept whole and counted in the Console. Compile refuses the node anywhere but straight after the Data Loader, and with paired speech whose durations come from a column. Checkpoints record its settings. The example is `examples/cyxgraph/audio/test_13_voice_activity.cyxgraph`.
