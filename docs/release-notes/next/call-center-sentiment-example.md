kind: fixed
area: training
page: tutorials/audio-classification.md

The **Call Center Audio Sentiment Classifier** example (`examples/cyxgraph/call_center_sentiment.cyxgraph`) has data to train on: `examples/datasets/make_speech_sentiment.py` downloads acted emotional speech (CREMA-D, ODbL) and sorts it into `positive/`, `neutral/` and `negative/` folders, where the graph's Data Input looks. The graph is rebuilt like the **Audio classification** starter (Mel Spectrogram, then a BatchNorm after Flatten); `call_center_sentiment.md` beside it gives the class mapping and the results of a run.
