kind: fixed
area: training
page: user-guide/training/audio.md

**Audio Data Input reads the right files, and only the part it uses.**

- MP3 recordings in class folders are now trained on. They were left out without a message, while a labels CSV took them. WAV, FLAC, OGG, Opus, AIFF and MP3 are one list for class folders, a labels CSV, the folder scan, the audit and the dialog's text; M4A, AAC and WMA are not read.
- Folders, files and classes named in any language load. On Windows a name with letters outside the system's code page (Japanese on an English Windows) stopped the whole dataset from loading.
- A labels CSV row names its file by the path inside the audio folder first. A bare name that several files have (`speakerA/0001.wav` and `speakerB/0001.wav`) is refused, naming them; it used to take whichever file was found last, also for a row naming a file at the top of the folder. A column typed in the dialog that is not in the CSV is refused; another column was read instead.
- Only the part of a clip the Data Input's length needs is decoded. A file whose header claims more frames than it holds no longer asks for that much memory (a small FLAC file claiming 2^28 frames took 900 MB, one claiming more stopped the run).
- Clips at another sample rate are resampled together, one upload per batch, and long recordings in blocks, so resampling ten minutes from 8 to 16 kHz takes about 120 MB of device memory beside the sound itself instead of 310 MB, and an hour no more.
- The log no longer gets a line for every clip of every epoch.
