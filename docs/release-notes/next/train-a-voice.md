kind: added
area: training
page: user-guide/training/train-a-voice.md

**Train a voice from real recordings.** A new example, `examples/cyxgraph/speech/real_voice.cyxgraph`, is a full-size text to speech model that learns one person's voice from recordings and their text alone: it finds which sound belongs to which letter while it trains, and learns the pitch. `python examples/datasets/make_ljspeech_voice.py` downloads LJSpeech (public domain) and keeps 5,024 short recordings. A new guide takes you from the download to hearing it in **Tools > Speak**, and says how to use your own recordings.
