kind: added
area: training
page: user-guide/training/tell-people-apart-by-voice.md

A new example, `examples/cyxgraph/speaker_verification/`, trains a model that tells people apart by voice on Mini LibriSpeech (54 people, CC BY 4.0). `python examples/datasets/make_librispeech_voices.py` downloads the recordings, checks them and lays them out as one folder per person. Whole people are held out, so its equal error rate is about people it never heard.
