# Example datasets

Small, redistributable samples that example graphs read by a repo-relative
path (`examples/datasets/...`). The Engine finds them from the graph's folder
or the folder it was started from, so an example trains right after it opens,
offline. When a starter opens, its Data Input is pointed at the sample it
found, so a copy saved anywhere keeps its data.

These files ship in release packages too (`examples/` beside the Engine).

## Starter samples

The empty canvas (**Open an example graph**) and the start page offer five
starter graphs. Each trains on one of these samples. Rebuild the downloaded
ones with `python examples/datasets/make_starter_samples.py` (needs
scikit-learn and Pillow).

| Sample | Starter graph | What it is | Source and licence | Full dataset |
| --- | --- | --- | --- | --- |
| `airline_passengers.csv` | Time-series forecasting (`cyxgraph/timeseries/airline_passengers_dense.cyxgraph`) | 144 monthly airline passenger totals, 1949-1960 (`Month`, `Passengers`) | Box & Jenkins, *Time Series Analysis* (series G; R's `AirPassengers`); a long-standing public teaching series, no licence stated by its source | this is the whole series |
| `digits_8x8.csv` | Multiclass image classification (`cyxgraph/mnist_mlp.cyxgraph`) | 1,797 handwritten digits, 8x8 grey levels 0..16 (`pixel_0` .. `pixel_63`, `class` 0-9) | UCI Optical Recognition of Handwritten Digits (E. Alpaydin, C. Kaynak, 1998; the scikit-learn copy); CC BY 4.0 | MNIST 28x28 (`mnist_784`, OpenML) |
| `review_sentences.csv` | Text classification (`cyxgraph/review_sentiment_classifier.cyxgraph`) | 3,000 review sentences from Amazon, IMDb and Yelp (`sentence`, `sentiment` positive / negative, `source`) | UCI Sentiment Labelled Sentences (Kotzias et al., 2015); CC BY 4.0 | this is the whole dataset |
| `spoken_digits/` | Audio classification (`cyxgraph/speech_command_classifier.cyxgraph`; whole clips: `cyxgraph/audio/test_07_mfcc_statistics_pooling.cyxgraph`, `test_08_mel_conv1d_cnn.cyxgraph`, `test_09_mfcc_tdnn.cyxgraph`, `test_10_mfcc_deltas.cyxgraph`, `test_12_pcen_frame_values.cyxgraph`, `test_13_voice_activity.cyxgraph`, `test_14_noise_and_rooms.cyxgraph`, `test_15_sound_recipe.cyxgraph`; the raw waveform: `test_11_raw_waveform_m5.cyxgraph`) | 400 clips of the digits 0-9 spoken by four speakers (ten takes each), 8 kHz WAV, one folder per digit | Free Spoken Digit Dataset (Z. Jackson et al., github.com/Jakobovski/free-spoken-digit-dataset); CC BY-SA 4.0 | FSDD (3,000 clips), or Speech Commands (CC BY 4.0) |
| `cats_dogs_sample/` | Binary image classification (`cyxgraph/cats_dogs_classifier.cyxgraph`) | 60 photos, 96x96, one folder per class (`cat/`, `dog/`) | Wikimedia Commons quality and featured pictures; each photo's author, licence (CC0, public domain, CC BY or CC BY-SA) and the change made (centre-cropped to a square, resized to 96x96) are in `cats_dogs_sample/ATTRIBUTION.csv` | Oxford-IIIT Pet (CC BY-SA 4.0) |

These samples are for trying a graph end to end. They are far too small to
measure a model: point the graph's Data Input at the full dataset for that.

## Other samples

- `metric_blobs.csv`, `metric_blobs.h5` (`make_metric_blobs_h5.py`): generated
  blobs for the metric-learning examples.
- `volume_shapes.csv` (`generate_volume_shapes.py`): generated 3D volumes for
  the Conv3D examples.
- `patients_missing.csv` (`make_patients_missing.py`): 300 made-up rows with
  empty cells, NaN and rows without a label, for the missing-values example
  (`cyxgraph/missing_values_fix.cyxgraph`).
- `word_order.csv` (`make_word_order.py`): 1,800 made-up sentences
  (`sentence`, `opinion` positive / negative) whose class only the order of the
  words tells, for the text CNN example
  (`cyxgraph/branching/text_cnn_word_order.cyxgraph`).
- `spoken_digits/utterances.csv`: the 400 spoken-digit clips as a labels CSV
  (`file`, `label`, `text`: the digit as a word, `speaker`), from the clips'
  file names; the same Free Spoken Digit Dataset recordings and licence
  (CC BY-SA 4.0). Load it as **Flat folder + labels CSV** with **Group
  column** `speaker` to keep each speaker in one part of the split (the user
  guide's *Train on audio*, "Keep each speaker in one part").

- `tiny_speech/` (`make_tiny_speech.py`): 360 made-up recordings with their
  text, speaker (three) and exact durations in `utterances.csv`, 8 kHz WAV,
  2.7 MB. Each character is one tone, hiss or silence: no person was recorded,
  so there is no licence to follow but the repository's. For the text to
  speech examples (`cyxgraph/speech/tiny_tts.cyxgraph` and
  `tiny_tts_pitch.cyxgraph`, see their `README.md`) and the matching pairs
  examples (`cyxgraph/matching_pairs/`, which recording says which text).
- `tiny_shapes/` (`make_tiny_shapes.py`): 200 made-up pictures of a colored
  shape, 32 x 32 PNG, and `captions.csv` with two captions for each (`file`,
  `caption`, `shape`), 0.2 MB. Drawn by a program, so there is no licence to
  follow but the repository's. For the example of pictures and texts
  (`cyxgraph/pictures_and_texts/`, which picture a caption describes).
- `tiny_pump_readings.csv` (`make_tiny_pump_readings.py`): 2,000 made-up rows of
  six sensors on a water pump in the order of time, with 40 odd ones among the last
  400 (`state` says which), 0.1 MB. Written by a program, so there is no licence to
  follow but the repository's. For the example of odd readings
  (`cyxgraph/odd_readings/`).
- `noises_and_rooms/` (`make_noises_and_rooms.py`): seven made-up noises (hum,
  machine, rain, traffic) and four room responses (echoes of 0.2 to 0.9 s),
  16 kHz WAV, 0.4 MB. Nothing was recorded, so there is no licence to follow but
  the repository's. For the Audio Augmentation example
  (`cyxgraph/audio/test_14_noise_and_rooms.cyxgraph`). For real work use MUSAN's
  noises (openslr.org/17, CC BY 4.0) and RIRS_NOISES' rooms (openslr.org/28,
  Apache 2.0). The noise removal example
  (`cyxgraph/noise_removal/noise_removal.cyxgraph`) trains with the noises.
- `noisy_digits/` (`make_noisy_digits.py`): eight digits spoken by one speaker
  of `spoken_digits/` (the Free Spoken Digit Dataset, Z. Jackson et al., CC
  BY-SA 4.0; joined with pauses, the level changed), as `clean.wav`, and the same
  under three made-up noises, 5 dB below the voice: `fan.wav`, `shower.wav` and
  `wind.wav`. 8 kHz WAV, 7 s each, 0.5 MB, under the same licence as the voice.
  To clean with the noise removal example, whose training hears neither this
  voice nor these noises (see its `README.md`).

## Downloaded, not shipped

- `ljspeech/` (`make_ljspeech_voice.py`): 5,024 recordings of LJSpeech 1.1
  (keithito.com/LJ-Speech-Dataset, public domain), one woman reading, with
  their text, 5.9 hours, 22.05 kHz WAV. The download is 2.7 GB, what is kept
  1 GB. For the real voice example (`cyxgraph/speech/real_voice.cyxgraph`, see
  its `REAL_VOICE.md`). The folder is git-ignored and not in release packages:
  run the script once.
- `librispeech_voices/` (`make_librispeech_voices.py`): Mini LibriSpeech
  (openslr.org/31, CC BY 4.0), 2,608 clips of 54 people reading aloud, 16 kHz
  FLAC, one folder per person, 440 MB. For the speaker verification example
  (`cyxgraph/speaker_verification/speaker_verification.cyxgraph`, see its
  `README.md`). The folder is git-ignored and not in release packages: run the
  script once.
- `speech_sentiment/` (`make_speech_sentiment.py`): acted emotional speech
  from CREMA-D (91 actors, 16 kHz WAV; github.com/CheyneyComputerScience/CREMA-D,
  ODbL 1.0, clips under DbCL 1.0), sorted into `positive/` (happy),
  `neutral/` and `negative/` (anger, disgust, fear, sadness), 1,087 clips per
  class by default (about 250 MB; `--max-per-class N` for less, `--all` for
  all 7,442). For the call-centre sentiment example
  (`cyxgraph/call_center_sentiment.cyxgraph`, see `call_center_sentiment.md`
  there). The folder is git-ignored and not in release packages: run the
  script once.
