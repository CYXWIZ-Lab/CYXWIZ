kind: fixed
area: training
page: user-guide/training/audio.md

A **Centre** clip of a recording at another rate than the Data Input's could hold different samples depending on the prepared set. The features set resampled the window from a rounded-down first sample, without the samples before it that the resampling filter reads. The set of whole recordings (an Audio Augmentation with gain or noise) resampled the whole recording and cut it. So turning gain or noise on changed the Validation and Test features and the metrics. Each window is now read from the block before it that the filter reaches, and it holds the samples of the whole recording resampled. A long recording still costs only its window. Prepared sets of Centre clips with recordings at another rate are prepared again on the next run; other sets are kept.
