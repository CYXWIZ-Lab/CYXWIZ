kind: added
area: training
page: user-guide/training/audio.md

A new **Even Out the Level** node brings each recording to one level by a gain of its own, before a clip is cut from it: quiet and loud speakers then reach the model alike. **Peak limit** keeps the loudest sample from clipping, and **Most gain** keeps an almost empty recording from becoming a loud hiss. It stands straight after the Data Loader, before or after a **Voice Activity**, runs once when the recordings are prepared, for Train, Validation and Test alike, and again when a trained model cleans a recording. Checkpoints record its settings. Graphs without the node train as before and read the sets they prepared before.
