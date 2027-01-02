# CyxWiz Engine Computation Truth Tests

This folder is for deterministic numerical parity tests.

Purpose:

- Compare CyxWiz engine computations against stable references.
- Catch silent math drift in preprocessing, model forward passes, losses, gradients, optimizers, and training lifecycle.
- Keep correctness tests independent of the GUI.

Reference stack:

- PyTorch for tensor/model/loss/optimizer parity.
- scikit-learn for classification/regression metrics and TF-IDF parity.
- Small in-repo reference implementations when external Python packages are unavailable.

PyTorch is a reference-generation dependency, not an Engine runtime
dependency. Small generated fixtures are checked in under `fixtures/`, copied
beside their test executable at build time, and consumed by the C++ tests.

`coverage_inventory.json` is the machine-readable Plan 39 Tier-0/Tier-1
baseline. It records ownership, semantic contracts, oracle choice, current
tests, execution path, honest coverage status, and remaining evidence gaps.

Optional accelerator coverage is evaluated over locally qualified routes.
Discovery alone does not make a route eligible: platform compatibility,
installed runtime/provider support, exact activation, and execution validation
must authorize it. An unavailable or incompatible CUDA/OpenCL/oneAPI route is
an explicit skip, not a global computation-coverage blocker. A qualified route
must pass with exact requested/effective identity and may never pass by
silently selecting another backend.

## Running an oracle test: which device, which build

Every oracle test (the list is `CYXWIZ_ORACLE_TESTS` in
`cyxwiz-engine/CMakeLists.txt`) starts with `tests/oracle/oracle_test.h` and
prints two lines before anything else:

```
oracle: test_computation_truth_spatial_layers, commit d40e7b24f... (with uncommitted changes)
device: cpu 0 (float64)
```

- `commit` is the commit the binary was built from (the `cyxwiz-build-info`
  library, refreshed at every build), so a result from an old build tree is
  visible as such.
- `CYXWIZ_TEST_ARRAYFIRE_BACKEND=cpu|cuda|opencl|oneapi` picks the device
  (`CYXWIZ_OPENCL_TEST_DEVICE=N` the OpenCL device). The test runs on exactly
  that device or fails; unset, it runs on the CPU, and `default` leaves the
  choice to ArrayFire. It is the switch every test obeys
  (`../support/test_device_switch.h`).
- Tests that train through the training executor pin every run to that
  device (CPU when nothing is asked) with the Strict policy, and check at the
  end that every training and test run bound it, Strict:
  `training device: every run (N) on arrayfire_cpu 0, strict`.
- Host-only oracles (text, utilities, VecNormalize, Gradient Boosting's time to
  event) print `device: host`.
- `test_computation_truth_tfidf_loss` goes over its devices itself (CPU, then
  each CUDA / OpenCL route); with the variable set it checks only that device.

Run the whole set from the build folder with ctest:

```
ctest -C Release -L oracle                 # every registered device
ctest -C Release -L oracle -L cpu          # one device
```

Two checks run with them (Python only, no torch; labels `oracle;cpu;host`):

- `oracle_coverage` (`scripts/checks/check_oracle_coverage.py`): every public
  layer, module, activation, loss, optimizer, scheduler and batcher (read from
  the headers) has a row in `oracle_coverage.json` naming the oracle test,
  fixture and case that check it, or the gap and why; every evidence item must
  exist. `coverage_inventory.json` is generated from both (`--write`); a new
  component without a row fails.
- `oracle_fixture_manifest` (`scripts/checks/check_oracle_fixtures.py`): every
  fixture is recorded in `fixtures/fixture_manifest.json` with the generator
  that writes it and both hashes; a changed generator without its fixture, or
  a hand-edited fixture, fails. After re-running a generator:
  `check_oracle_fixtures.py . --update <fixture>`.

The per-push job is `.github/workflows/oracle-cpu.yml` (ArrayFire CPU, Windows
and Linux); the lab machines' nightly is `scripts/oracle/nightly_oracle.py`.

Each test is registered once per device as `oracle_<test>_<device>` (labels
`oracle;<device>`, the variable set for it); the host-only ones once, as
`oracle_<test>` (labels `oracle;cpu;host`). The devices come from the CMake
cache variable `CYXWIZ_ORACLE_DEVICES`: `cpu` by default, and a machine with
GPUs configures `-DCYXWIZ_ORACLE_DEVICES="cpu;cuda;opencl"`. GPU entries run
one at a time per device. `test_transformer_dropout` gets its device and an
output file (`<build>/oracle/transformer_dropout_<device>.json`) as arguments.

## Training loop benchmark

Use the same device switch as the oracle. For example, with the Release
runtime and its dependencies on your path, run the following from the repository root.

```text
python cyxwiz-engine/tests/computation_truth/reference/verify_training_loop.py build/bin/Release/cyxwiz-bench-training-loop.exe
```

The check rejects malformed and overflowing options, then runs two epochs
of 33 batches per configuration. It verifies the strict device binding,
optimizer step count and both dropout layers in the forward trace. Four
batches per update give eight full windows and one short window per epoch.
With one update per batch, expect 33 steps. A failed run or incomplete
epoch exits unsuccessfully.

The benchmark uses the graph's dropout `rate` parameter. The default is 0.3.
Use `--dropout 0.5` when comparing with older builds that set only the
compiled field and therefore ran with the graph default of 0.5.

For a throughput comparison use the same seed, backend, index and inputs in
each process. Use `--warmup 1 --epochs 4 --checkpoint 0` and compare the
three epochs marked `warmup: false`. The `seconds` field measures training
and validation together. The `train_samples_per_second` field covers training.
The first epoch includes first-use costs and is reported separately.

## First-batch profiling

Run `test_oracle_train --profile-first-batch` to isolate the MLP with batch
normalization. It checks five updates against the same PyTorch weights and
losses, then runs the higher-rate negative control. Both runs must bind the
requested device with strict execution. The regular test still runs the full
model suite. The device switch runs before main, so the reactivation time
excludes initial backend discovery.

Set `CYXWIZ_PROFILE_STAGE_SYNC=1` to wait for device work at stage boundaries
and `AF_TRACE=jit` to see kernel compilation and disk loads. Layer and health
timings nest inside the training stages. Avoid summing nested and parent
times. Use a fresh process to measure disk reuse.

For a Windows GPU build, run the following from the repository root. Set
`--device` to the desired index and use `--backend cuda` for the CUDA check.
Add dependency folders with `--dll-dir` as needed. The check changes the
temporary directory between launches, verifies the cache location and
reuse, then tests an explicit override and a blocked profile path.

```
python cyxwiz-engine/tests/computation_truth/reference/verify_windows_kernel_cache.py --runtime build/bin/Release --backend opencl --device 0
```

### Reusing kernels in isolated Windows tests

A runner that replaces both `TEMP` and `LOCALAPPDATA` on every launch loses
the normal per-user ArrayFire cache. Set `AF_JIT_KERNEL_CACHE_DIRECTORY` to
an absolute, writable directory in a trusted, persistent build workspace
before starting the processes. Keep separate directories for CUDA and
OpenCL. The desktop application already chooses a per-user cache on Windows.
Leave an existing explicit setting in place.

To test a runner, use the Python interpreter that matches the SDK. The
following check starts the loss tests and the first-batch training oracle
twice. All four processes have separate profiles and temporary directories.
The second pair must read cached binaries without another ArrayFire compile
or rewrite. Durations include Python or Engine startup and checks. Driver and
system load can affect durations. Compare kernel events first.

```powershell
$cache = Join-Path (Resolve-Path build) "Testing/ArrayFire/OpenCL"
python cyxwiz-engine/tests/computation_truth/reference/verify_windows_kernel_cache.py --runtime build/bin/Release --python-dir build/lib/Release --backend opencl --device 0 --shared-cache $cache
```

Use the device index for the intended GPU. Omit `--python-dir` if the module
is beside the training executable. To reuse the same directory for separate
test launches, set `$env:AF_JIT_KERNEL_CACHE_DIRECTORY = $cache` in the test
shell. Normal user settings and other test output stay outside this cache.

## Optimizer trajectories and schedule exports

`test_computation_truth_optimizer_trajectory` checks the 16 optimizer types
available on the training canvas. It runs the two SGD configurations and the
other 15 types on tiny gradients and on a stream with exact zeros. Each
Float32 case compares a 4 × 5 parameter at updates 1, 5, 10, 25 and 50 against
a CPU PyTorch reference. The test restores the optimizer into a fresh instance
after update 25. ASGD also checks the running average against PyTorch's
`ax`. The absolute and relative tolerances are 2e-6 and 2e-5. Float64 cases
check the Engine's type refusal when the device supports Float64.

The references use `torch.optim` where the algorithms agree. Lion, LAMB,
LARS and the Float32 matrix variant of Muon use separate tensor equations.
For the 12 configurations with epsilon, the test also requires one stream
to miss by more than ten tolerances after multiplying epsilon by ten.

To regenerate or exercise these checks from the repository root, use the
same torch version recorded in the fixture. The last command uses the
built `test_code_export` to compare PyTorch and native rates at every update,
including warmup ties and zero or one rising update in a one-cycle schedule.
Add `--dll-dir` for dependency directories if needed.

```
python cyxwiz-engine/tests/computation_truth/reference/generate_optimizer_trajectory_fixtures.py
python scripts/checks/check_oracle_fixtures.py . --update optimizer_trajectory_pytorch.json
python scripts/checks/check_oracle_coverage.py .
python cyxwiz-engine/tests/computation_truth/reference/verify_optimizer_schedules.py --runtime build/bin/Release
```

## Level 2: a model trained against its own PyTorch export

`test_oracle_train` (`tests/oracle/test_oracle_train.cpp`, ctest
`oracle_oracle_train_<device>`) trains small zoo models for a few steps and
compares every step with PyTorch running the Engine's own PyTorch export of
the same graph (`core/code_export`, the code Studio's Generate / Save as .py
writes), so the export is tested too:

- `fixtures/train_trajectory/<model>.py` is the graph's unstamped export and
  `<model>.json` its spec (input shape, rows, batch size, task, which node is
  which `self.layerN`). The test fails when a fresh export differs from the
  committed one.
- `reference/generate_train_trajectory_fixtures.py` runs each export as a
  user would: its setup (model, criterion, optimizer, scheduler, with the
  `total_updates = 1000` placeholder set to the run's updates), one forward
  pass in eval mode to materialise the lazy layers, the starting weights saved
  as `<model>_init.pth`, then the example training loop uncommented over the
  rows in order. It records per step the epoch's running loss and every
  parameter and buffer (`fixtures/train_trajectory_pytorch.json`).
- The test names the parameter nodes after the export's modules, starts the
  run from `<model>_init.pth` the way a user's run does
  (`initialize_from_weights_file`), trains one epoch through the
  `TrainingExecutor` with shuffle off, and after each step compares the
  running loss and every parameter, converted to the Engine's layouts by the
  same weight matcher. The same run with the learning rate x 1.1 must miss by
  more than ten tolerances (the comparison can fail).
- Dropouts in the zoo are 0: torch's and the Engine's masks come from
  different generators (the mask is level 1's, `test_transformer_dropout`).

- Elements no gradient reaches (an attention key bias, a bias a BatchNorm
  takes the mean of) move only by rounding noise, which Adam and RMSprop scale
  up to steps on either side. The generator finds them (|gradient| < 1e-6 at
  every step, `noise_mask` in the fixture) and the test holds them to an
  absolute 1e-3; everything else to atol 2e-5, rtol 2e-4.
- Zoo: an MLP with BatchNorm (SGD, momentum, Nesterov, decay, clipping), a
  GRU regressor after a Reshape (MSE, Adam with warm-up), a transformer encoder
  classifier (AdamW, warm-up + cosine, clipping), a residual block on image
  rows (RMSprop, momentum, clipping) and a bidirectional LSTM classifier on
  token ids after an embedding (Adam, clipping; torch gets the ids as integers). Image rows are height, width, channel for
  the Engine; the generator gives torch the same rows channels first.
- `speech_named_inputs`, a model on a paired speech Data Loader's named pins
  with a padded target: text -> Embedding -> Transformer Encoder (its pad
  keys hidden), the speaker's Embedding added to every token (Unsqueeze), a
  per-token head, MSE on the durations with Targets log(1 + target), the mean
  over each row's real tokens (Adam, clipping). The audio pin goes to a Mel
  Spectrogram whose output stays unlinked: the model does not read it, and
  the export leaves it out. Its export takes
  `forward(self, text, speaker)` and its loop `masked_loss`. The generator
  also holds the export against a model of torch's own modules and the
  masked mean written in Python (1e-5), and records the first step; the test
  feeds the Engine the fixture's parts as the recordings batcher's batches,
  checks that first step (the output, the loss and every gradient, before
  clipping and the optimizer) within 1e-5, then the five steps as above. The
  running loss weighs each batch by its real tokens on both sides.
- `speech_two_heads`, two losses on one encoder (TOFIX251 251.15): text ->
  Embedding -> Transformer Encoder, a per-token head with MSE on the
  durations (Targets log(1 + target), the mean over each row's real tokens,
  weight 0.1), and the mean over each row's real tokens -> Dense 3 with Cross
  Entropy on the speaker (weight 1). Its export's forward returns both
  predictions and its loop sums each loss times its weight. The generator
  holds the export against a model of torch's own modules (both outputs,
  every gradient and the weighted loss, 1e-5) and records the first step;
  the test checks the Engine's first step (both outputs, each loss and every
  gradient after the weighted backward) within 1e-5, then the five steps.
  The running loss is each loss's mean over the epoch so far (over its own
  real elements) times its weight, summed, on both sides.

- `lstm_windows` and `window_branches`: a Time Series Window's rows, read as
  steps by recurrent layers and a Conv1D and as plain rows by a Dense.
- `text_cnn_branches`, `conv1d_residual`, `conv1d_flatten_branches`,
  `conv1d_lstm`, `conv1d_attention` and `encoder_conv1d_recurrent`: 1-D layers
  in graphs that branch and beside other layers on steps (TOFIX251 251.20a), on
  padded token rows of which some are shorter than a kernel. The first rows are
  taken on which PyTorch's own run holds when its start is moved by rounding
  (`rounding_nudge.py`; the fixture's `nudged`).
- `speech_conv_voice`: the voice graph of `test_speech_conv_training`, 6 steps
  held to 1e-4 and its first step to 1e-5. The generator holds the export in
  float64 against torch's own modules run on each recording alone (the outputs
  on the real characters and frames, every gradient, the found durations
  exactly).
- `speech_pitch`: the aligner's graph with the recordings' pitch averaged per
  character (TOFIX251 251.20b), 20 steps held to 1e-4 and its first step to
  1e-5. `pitch` and `voiced` are made here, a value per frame, some characters
  without a voiced one. The generator holds the export against torch's own
  modules and each character's mean taken a value at a time.
- `noise_removal`: noise taken out of whole recordings (TOFIX251 251.21d), 20
  steps held to 1e-4 and its first step to 1e-5 (each gradient to 1e-4 of its
  largest). The recordings, the noise and the features are made here, eight
  recordings read again and again. The generator holds the export in float64
  against torch's own modules, `torch.stft` and `torch.istft` on each recording
  alone and the losses of `generate_sound_loss_fixtures.py`.
- `matching_pairs_softmax` and `matching_pairs_sigmoid`: two encoders that learn
  matching pairs (TOFIX222), a model for each form of the loss, 20 steps held
  to 1e-4 and the first step to 1e-5 (each gradient to 1e-4 of its largest).
  AdamW decays every weight but the learned scale and bias. Texts repeat in the
  first and the last batches, and the last is smaller: one row in the Softmax
  model, three in the Sigmoid model, which starts at a scale of 99, so the scale
  reaches 100 and is held there. The generator holds the export in float64
  against torch's own modules, the scores taken a pair at a time.

After changing a zoo model or the export:

```
build/bin/Release/test_oracle_train --write-exports <repo>/cyxwiz-engine/tests/computation_truth/fixtures/train_trajectory
py -3.12 cyxwiz-engine/tests/computation_truth/reference/generate_train_trajectory_fixtures.py
py -3.12 scripts/checks/check_oracle_fixtures.py . --update train_trajectory_pytorch.json
```

The generator rewrites every model's record, and torch's results move in the
last bits with the number of threads it runs on. Keep the records of the
models you did not change as they were committed, and say so in the commit.

## Level 3: a file through the Engine's data path against Python

`test_oracle_data` (`tests/oracle/test_oracle_data.cpp`, ctest
`oracle_oracle_data_<device>`), tabular: `fixtures/data_parity/tabular.csv`
(53 rows, a text label) through Data Input -> StandardScaler with the
training split (a pipeline run) -> `BuildArrowTrainingBatchers`, as a
training run builds them, the Train batcher wrapped by a recording decorator
-> `TrainingExecutor`, 2 epochs, shuffled. Compared with
`fixtures/data_parity_tabular_pytorch.json`
(`reference/generate_data_parity_fixtures.py`), which works it out in Python
without the Engine:

- every row's part: the split rule (`split_partitioning.h`) ported to Python
  (`reference/portable_random.py`: std::mt19937 / mt19937_64, the bounded
  draw and Fisher-Yates of `portable_random.h`);
- the scaled columns: StandardScaler's formula fitted on the Train rows;
- each epoch's order (`TrainingEpochSeed(dataloader seed, epoch)` into the
  ported shuffle), every batch's values, class ids and size;
- the training: a torch DataLoader with that order as its sampler runs the
  model's own export (as level 2): every step's running loss, each epoch's
  validation loss and every parameter;
- scenario B: no preparation step, a Data Split that neither shuffles nor
  stratifies: the batchers' rows against the rule unshuffled.

The other kinds, batch level (`reference/generate_data_parity_kinds.py`,
`fixtures/data_parity_<kind>.json`): each kind's batchers are read as a
training run reads them (the epoch's seed, then Reset; Validation and Test
once) and every Train epoch's order, the Validation and Test rows, and every
row's values and label are compared with Python reading the same files:

- text: `text.csv` through TextTokenizer (Word tokens, the vocabulary from
  the Train rows by count then token, ids padded / truncated);
- series: `series.csv` through TimeSeriesWindow and TimeSeriesSplit (the
  value window then each feature's, chronological parts);
- image: PNG class folders (RGB, grey, RGBA, an 8 x 8 shrunk by its block
  means) at 4 x 4, u8 / 255 in height, width, channel order;
- audio: WAV class folders, some clips shorter than the length; the
  magnitude spectrogram, the log mel spectrogram and the MFCCs as torchaudio
  computes them on each clip alone (periodic Hann, centred, reflect padding),
  `[frames, bins]`, the frames after a shorter clip's own 0 and its own
  frames carried with the batch, nothing scaling them; Normalize on the
  spectrogram per bin (fitted on the Train clips' real frames, the statistics
  too) and per clip against torch's masked mean and std; on the
  spectrogram a Flatten -> Dense and a GRU trained 2 epochs against PyTorch.
  This kind alone needs torchaudio: run the generator with `audio` from the
  venv of "Audio DSP against torchaudio" below;
- sparse: `text.csv` through TFIDFVectorizer (vocabulary and idf from the
  Train rows, l2 rows), the CSR batches compared as dense rows; then a
  linear model (`sparse_linear.py`) trained 2 epochs on those batches against
  PyTorch running its export on the dense rows in the same order.

Rows kept together (`test_grouped_split`, host only, ctest `oracle_grouped_split`):
the grouped split (`split_partitioning.h`, `AssignGroupedSplitPartitions`, and
`SplitSamples` given each sample's group) against its Python port in
`reference/generate_grouped_split_fixtures.py` (pure Python; it reuses the
split port's `counts_per_class`), `fixtures/grouped_split_reference.json`: each
row's part in nine cases (four speakers in the spoken digits' row order,
shuffled and not; drawn groups of uneven sizes; rows alone; one large group;
fewer groups than parts; a part not asked for; ratios not adding up to 1).

Exported table packages (`test_table_package`, on the CPU device only, ctest
`oracle_table_package`): what the export refuses, the package's files, and one
folder per case under `<build>/oracle/table_package` with the Engine's own
answers. The ctest `oracle_table_package_python`
(`tests/table_package/check_table_package.py`) then scores every case with the
package's own programs, as a process with no network and nothing of the Engine
on its path, and compares: 1e-6 for numbers; types, text, whole numbers and
missing values exact. It is registered when CMake is given
`-DCYXWIZ_PACKAGE_PYTHON=<python with duckdb, pyarrow and numpy>`, in the
versions a package's `requirements.txt` names; without it only the C++ half
runs. The case `example_two_tables` is the example graph
`examples/cyxgraph/time_to_event/time_to_event_two_tables.cyxgraph` with its
files of new rows. The ctest `export_package_command` exports that graph with
the built Engine's `--export-package` command, and `export_package_command_python`
scores the same case with the package the command wrote. These two have no
`oracle` label: they need the whole Engine, which the per-push job does not
build.

Recordings with their texts (`test_paired_speech_source`, ctest
`oracle_paired_speech_source_<device>`): a table of recordings with their
transcripts in one pipe file, against
`reference/generate_speech_parity_fixtures.py` (`fixtures/data_parity_speech.json`; it writes the file and its WAVs under
`fixtures/data_parity/speech/`; run it with the venv of "Audio DSP against
torchaudio"): the rows as Python's csv module reads them (a quoted text with
quotes and spaces, letters outside ASCII), the split with each speaker's rows
in one part (the grouped split port above), the character vocabulary of the
Train texts (a Counter, by count then character, after the four special
tokens), every row's ids and the characters each part lacks, the speaker map,
and the Mel set prepared through `PrepareAudioSet` (Features, Whole: each
recording's own frames) against torchaudio's `MelSpectrogram` and
`AmplitudeToDB` (top_db 80), within 1e-4 of the largest value.

Then its batches (`PinsBatcher`, `TestBatchesAgainstPython`): the same
file read with its durations column and Normalize per bin, each batch a set
of named fields (text, speaker, durations, audio; `Batch::fields` in
`dataset_batcher.h`). The generator ports the batcher: the durations fitted
to each recording's frames (within 2 frames: the difference on the last
character, what it cannot give taken from the ones before it; the file has
rows 1 frame short, 2 over, and 1 over with a last character of 0), the
per-bin mean and std of the Train rows' real frames in float64, and every
batch of Train epochs 1 and 2 (`TrainingEpochSeed(11, epoch)` into the
ported shuffle), Validation and Test: its rows, `last`, the text ids padded
with 0 and their lengths, the speaker ids (-1 for a speaker without Train
rows), the fitted durations padded with 0 and each row's own frames. Ids,
lengths, rows and `last` are compared exactly; the statistics within the Mel
tolerance; the scaled Mel in feature units (x = z * std + mean), within
(2 + |z|) times it, since the Engine's Mel, mean and std are each within it
of Python's; the padding after each row's frames exactly 0. Twice: batches
of 4 (Train ends in a batch of 2), and with drop-last on Train (that batch
left out, the batch count one less, the batch before it the last).

Durations counted in another unit (`TestDurationsCount`): the Mel frames
`SpeechDurationsToMelFrames` makes of 174 cells of 1 to 180 characters (frames
of other hops and sample rates, seconds with 2, 3 and 6 decimals, milliseconds)
for three Mel settings, equal to NumPy's rounded running sums
(`reference/generate_speech_durations_fixtures.py`,
`fixtures/speech_durations_numpy.json`).
`test_oracle_data` replays the same batcher (a run resumed at each epoch and
inside epoch 2 serves the straight run's rows and every field's values).

The copy budget (tabular): the same training run with nothing reading the
model, and the trace's device-to-host reads per training batch: at most three
scalars (the running loss and accuracy, the report window's weight). Reads
with no recorded reason are printed (ORA-30). Host-to-device uploads are the
batchers' (`core/batch_uploads.h`, the trace's `host_upload_groups`): at most
two per batch (its features, or its row positions when the set stays on the
device, and its labels), and a set kept on the device goes up once per
batcher. On CPU every batch uploads features and labels; on CUDA the features
go up once and a batch sends its row positions and labels.

After changing the model or the export: `test_oracle_data --write-exports
<repo>/cyxwiz-engine/tests/computation_truth/fixtures/data_parity`, then the
generator, then `check_oracle_fixtures.py . --update data_parity_tabular_pytorch.json`.

## A resumed run: `test_oracle_resume`

`test_oracle_resume` (`tests/oracle/test_oracle_resume.cpp`, ctest
`oracle_oracle_resume_<device>`): a run resumed from a checkpoint is the run
that was never stopped.

- Against PyTorch (`fixtures/resume_pytorch.json`,
  `reference/generate_resume_fixtures.py`): a Linear(4, 3) over a fixed
  gradient stream, 4 epochs of 3 steps; Adam with ReduceLROnPlateau (each
  epoch, fixed validation losses, `threshold_mode="abs"` as the Engine's) and
  SGD with momentum and OneCycleLR (each step, `cycle_momentum=False`). torch
  saves the model's, optimizer's and scheduler's `state_dict` after each epoch
  k = 1..3 and resumes from it in new objects (the generator checks that is
  its own straight run). The Engine saves a checkpoint v2 at k, restores it
  into a new model, optimizer and TrainingSchedulerController and goes on: the
  state at k (moments, steps, velocity; the scheduler's step, rate, best, bad
  epochs) and every later step's parameters and rate within the optimizer
  fixture's tolerance (atol 2e-6, rtol 2e-5); the resumed run equals the
  Engine's straight run bit for bit on the CPU.
- Engine against Engine, every kind of data (tabular with dropout, class
  balancing, gradient accumulation 2 with a part window, Adam and a one-cycle
  schedule; series with SGD momentum and a plateau schedule; text and sparse
  with early stopping; images with flips; audio with noise; a causal LM and a
  token tagger): a straight run of 4 epochs writes resume checkpoints at every
  epoch end and every 2 optimizer steps; runs resumed from each epoch end and
  from a point inside epoch 2 must give every later batch's running loss and
  accuracy, the epochs' figures, the final weights (after the best is put
  back), the best's epoch and the terminal status of the straight run. Bit for
  bit on the CPU; on a GPU within atol 1e-6, rtol 1e-5 (measured: bit for bit
  on CUDA and OpenCL too).

After changing the generator: `py -3.12 reference/generate_resume_fixtures.py`,
then `check_oracle_fixtures.py . --update resume_pytorch.json`.

## Audio DSP against torchaudio: `test_oracle_audio_dsp`

`test_oracle_audio_dsp` (`tests/oracle/test_oracle_audio_dsp.cpp`, ctest
`oracle_oracle_audio_dsp_<device>`) checks the audio DSP core,
`cyxwiz-backend/include/cyxwiz/audio_dsp.h`, against torchaudio 2.10
(`fixtures/audio_dsp_torchaudio.json`, `reference/generate_audio_dsp_fixtures.py`):

- `torch.stft`: periodic Hann, Hamming and rectangular windows; reflect,
  constant and replicate padding; center off; `win_length < n_fft`; n_fft 400,
  257 (a prime: Bluestein's algorithm on OpenCL) and 375 (odd). The edge frames
  of the reflect case are reported on their own. A silent column beside loud
  ones is exactly zero at four lengths (`DeviceRfft`).
- `melscale_fbanks` (htk / slaney scale x none / slaney norm), with the number
  of all-zero filters (torchaudio has one at n_fft 512, 128 mels, 16 kHz; none
  at 400 / 80); `create_dct(norm="ortho")`.
- `MelSpectrogram` (defaults, the Engine node's 512 / 256 / 128, slaney
  magnitude), `AmplitudeToDB` (power with top_db 80, magnitude without),
  `ln(max(mel, 1e-10))`, `MFCC` (defaults, 13 of 40 mels, and the DCT of ln mel).
- The SDK wrapper `AudioProcessing`: its magnitude spectrogram against
  `torch.stft` (Hann, `win_length < n_fft`, rectangular without center), its
  mel and MFCC equal to the core's, and what it refuses (a window longer than
  n_fft, an unknown window, a clip not longer than n_fft / 2).
- `torchaudio.functional.resample` (`fixtures/audio_resample_torchaudio.json`,
  same generator): 44.1 -> 16, 8 -> 16, 22.05 -> 16 and 48 -> 22.05 kHz on a
  tone, a sweep to 95 % of the Nyquist frequency and noise, with torchaudio's
  output length; a 10 kHz tone taken from 44.1 to 16 kHz is removed (below
  -40 dB, torchaudio's RMS) by `audio::Resample` and by
  `AudioProcessing::Resample` (linear interpolation used to fold it to 6 kHz at
  RMS 0.598); `SignalProcessing::Resample` to fewer than 2 samples is empty.
- The same resample on 150 s of 8 kHz noise, which the core takes in two
  blocks: the values at the split, at both ends and every 997th; the first
  outputs from the inputs `audio::ResampleInputLength` names alone; the device
  memory of ten minutes resampled.
- `torchaudio.functional.compute_deltas` (`fixtures/audio_deltas_torchaudio.json`,
  same generator), `audio::ComputeDeltas` and its delta-delta: windows 3, 4
  (torchaudio computes it as 3), 5 and 9 on MFCCs and random values, one frame,
  three frames under a window of nine; a batch of clips of 50, 37, 3 and 1 own
  frames, each clip's deltas torchaudio's on the clip alone (the last frame
  repeated is the clip's own), 0 after its frames, and the same bits with NaN or
  infinity after them; 1e-5.
- The settings the core refuses (win_length above n_fft, hop 0, a clip too
  short for reflect padding, n_mfcc above n_mels, dB at power 3, another DSP
  version, integer samples, a rate of 0, rates whose filter passes 2^24
  values, a delta window below 3).

Error is the largest |actual - expected| of a case over its largest
|expected|; each case prints it. Tolerances: STFT 1e-5, filterbank / mel / dB
/ ln / resample 1e-4, MFCC 1e-3, deltas 1e-5. `top_db` is per clip: torchaudio's rule for one clip or
a 4-D batch; on a 3-D batch torchaudio takes one largest value over all clips
(the fixture's `joint_3d` keeps that result, and the test shows it differs).

`test_oracle_audio_synthesis` (ctest `oracle_oracle_audio_synthesis_<device>`)
checks the way back, a mel spectrogram into sound, against torchaudio 2.10
(`fixtures/audio_synthesis_torchaudio.json`,
`reference/generate_audio_synthesis_fixtures.py`):

- `torch.istft` of spectra that are no sound's STFT: windows, `win_length <
  n_fft`, center on and off, n_fft 257 (prime), 262 (2 x 131; both Bluestein on
  OpenCL) and 375 (odd), a length inside, in the tail of and past the frames;
  and `InverseStft(Stft(x))` gives x back.
- `InverseMelScale` without refinement against torchaudio's (driver `gelsd`),
  with all-zero and dependent bands; the refinement against the same update in
  numpy float64, and its error, which never grows, against the least one
  `scipy.optimize.nnls` finds.
- `griffinlim(rand_init=False)`, and `MelToAudio` from ln and dB features.
- A tone comes back at its frequency; a clip sounds the same alone and in a
  batch; ten seconds stay below 200 MB of device memory (time and memory are
  printed); every refusal by name.
- `AudioProcessing::WriteAudioFile`: the WAV files' bytes read without
  libsndfile (float bit for bit, PCM 16 within half a step), samples beyond full
  scale, and a refused write that keeps the file that was there.

Its tolerances are about five times the largest error measured on the three
devices. Griffin-Lim is the wide one: every step feeds the last sound's phase
back, so float32's rounding grows with the steps, most where the spectrogram is
no sound's (after a mel spectrogram). The fixture records how far torchaudio's
own float32 result is from its float64 one (`float32_noise`), and a case may be
10 times that off (4 times measured). `torch.istft` past the frames is wide too
(1e-4, 3e-5 measured): the last samples are divided by a window that is nearly 0.

`test_oracle_audio_room` (ctest `oracle_oracle_audio_room_<device>`) checks rooms
and recorded noise (`fixtures/audio_room_torchaudio.json`,
`reference/generate_audio_room_fixtures.py`):

- `Convolve` against `torchaudio.functional.fftconvolve`: one tap, a kernel per
  clip or one for all, more taps than samples, a clip of several transforms.
- `AddRoomEcho` against the clip plus `fftconvolve` with the response after its
  direct sound, each clip cut at its own length. A response with nothing after
  its direct sound gives the clip back bit for bit: a training target stays exact.
- `MakeRoomResponses` against its formula in numpy float64. The generator checks
  that a line through Schroeder's backward sum falls 60 dB in `rt60` seconds.
- `RecordingPieces` against index arithmetic, bit for bit.
- 5,000,000 samples, 40 clips of 65,536 taps and 2 x 700,000 samples, which are
  computed in blocks, against the same without blocks; every refusal by name.

`test_oracle_audio_kaldi` (ctest `oracle_oracle_audio_kaldi_<device>`) checks
`KaldiFbank` against `torchaudio.compliance.kaldi.fbank` without dither
(`fixtures/audio_kaldi_torchaudio.json`,
`reference/generate_audio_kaldi_fixtures.py`): every setting of the struct, clips of
several lengths in a batch against each alone (torchaudio has no lengths) with NaN
after them, a clip shorter than a frame (torchaudio refuses it; the fixture mirrors
it first), and ten minutes of sound against cuts of it, below 400 MB of device
memory; and `Preemphasis` against `torchaudio.functional.preemphasis`.

`test_oracle_audio_measures` (ctest `oracle_oracle_audio_measures_<device>`)
checks what torchaudio does not have against librosa 1.1
(`fixtures/audio_measures_librosa.json`,
`reference/generate_audio_measures_fixtures.py`): `Pcen`, `ChromaFilterbank`,
`ChromaSpectrogram`, `RmsEnergy`, `ZeroCrossingRate`, `SpectralCentroid`,
`SpectralBandwidth` and `SpectralRolloff`. Where the Engine does otherwise on
purpose, the generator asks librosa for the same: PCEN starts from the clip's first
frame (`zi`; librosa's own start is 1), and the frames of a waveform are padded
as the spectrogram's (`center=False` on frames numpy has padded). PCEN over 5000
frames is also compared with the plain recursion, and a later frame must not
change an earlier one.

`test_oracle_audio_activity` (ctest `oracle_oracle_audio_activity_<device>`)
checks `VoiceActivity` and `TrimSilence`. No library computes this rule, so the
reference is the rule written out frame by frame in float64 with none of the
Engine's shortcuts (`fixtures/audio_activity_reference.json`,
`reference/generate_audio_activity_fixtures.py`). Twelve thresholds from 0.05 to 3000
pin every frame's score down from both sides; no threshold lies within 0.1 % of a
score, so every mark must be equal. Then: a clip is judged on its own samples
alone, its level does not matter, five minutes of sound are marked right across
the edge of a block, and the samples left after trimming are compared by a
checksum of their bytes.

`test_oracle_audio_level` (ctest `oracle_oracle_audio_level_<device>`) checks
`EvenLevel` against torch's root mean square and peak in float64 and
`torchaudio.functional.gain` (`fixtures/audio_level_reference.json`,
`reference/generate_audio_level_fixtures.py`): five sets of level, peak limit and
most gain on six clips, each computed alone. Then: what follows a clip's own samples
is not read, a clip in a batch is the clip alone, and twenty minutes are measured
right across the edges of the runs.

The tolerances of these tests are about ten times the error of the same steps in
numpy's float32; marks, noise pieces and trimmed clips must be equal.

`test_oracle_apply_mask` (ctest `oracle_oracle_apply_mask_<device>`) checks
`ApplyMaskModule` and the own-length `Stft`, `StftAdjoint`, `InverseStft` and
`InverseStftAdjoint` it is made of against `torch.stft`, `torch.istft` and autograd
in float64 (`fixtures/apply_mask_pytorch.json`,
`reference/generate_apply_mask_fixtures.py`): six STFT settings, both kinds of mask,
the output and the gradients of the mask and of the sound. The clips go in as one
padded batch with NaN behind each, and each must give what torch gives for it
alone. Then: a mask of ones gives the sound back, clips of 1,100,000 samples cross
the edge of a block, each gradient is the adjoint of its transform also for n_fft
257 and 262, and `ValidateInverseStft` refuses the settings `InverseStft` refuses
for some clip length, no others, in the same words.

`test_oracle_sound_losses` (ctest `oracle_oracle_sound_losses_<device>`) checks
`SISDRLoss` and `MultiResolutionStftLoss` against their formulas in torch, float64,
with autograd (`fixtures/sound_losses_pytorch.json`,
`reference/generate_sound_loss_fixtures.py`): each clip of a padded batch, their
mean and sum, a silent target, a silent prediction, a prediction equal to the
target, the three default resolutions, and the gradient of a mask through Apply
Mask into each loss.

`test_oracle_speaker_layers` (ctest `oracle_oracle_speaker_layers_<device>`)
checks `AttentivePoolModule`, `CosineDenseModule`,
`SequenceSqueezeExcitationModule` and `AngularMarginLoss` against their formulas in
torch, float64, on each row alone, with autograd
(`fixtures/speaker_layers_pytorch.json`,
`reference/generate_speaker_layer_fixtures.py`): the output, the gradient of the
input and of every weight, from a padded batch with NaN behind each row, batch
first and time first; the edges (a row of one step and of none, a zero vector, a
cosine of 1 and of -1, the margin's straight line) and the three together in a
model. Then: slopes measured by moving the input and the weights, a margin of 0
against `CrossEntropyLoss` bit for bit, and the sequence's squeeze-excitation
without lengths against the image's.

`test_speaker_graph_training` (ctest `oracle_speaker_graph_training_<device>`)
trains those layers as one graph against PyTorch: padded token rows through
Embedding, Conv1D, Squeeze-Excitation, Attentive Pool, Dense and Cosine Dense, 20
steps of SGD with an Angular Margin Loss whose margin grows with the epoch
(`fixtures/speaker_graph_pytorch.json`,
`reference/generate_speaker_graph_fixtures.py`). Every loss and, after each epoch,
every parameter, the Validation loss and the equal error rate of the Validation and
Test pairs; the best epoch by that rate is not the one with the lowest loss, and a
learning rate a tenth higher must not match.

The PyTorch export writes these layers and the loss as classes of its own.
`reference/verify_speaker_code_export.py` (oracle venv, no build needed) takes their
text from `core/code_export.cpp` and runs it on the same cases: run it after a change
to either.

`test_oracle_matching_pairs` (ctest `oracle_oracle_matching_pairs_<device>`)
checks `PairedEmbeddings` and `MatchingPairsLoss`, for two encoders that learn
which of their rows belong together, against torch's `normalize`, `cross_entropy`
and `logsigmoid`, float64, with autograd (`fixtures/matching_pairs_pytorch.json`,
`reference/generate_matching_pairs_fixtures.py`), in the Softmax and the Sigmoid
form: the output, each row's loss, and the gradients of both inputs, the scale
and the bias, with rows of the same item, one row, only one item, rows of zeros
and shorter than the floor, and scores of 100 and -100; and the scale held at 100
over steps of SGD. Then which rows are the same item (exactly, by their numbers
and their length), a slope measured by moving the inputs and the weights, and
that a step copies nothing to the host. The PyTorch export writes both as classes of
its own; `reference/verify_matching_pairs_code_export.py` (oracle venv, no build
needed) runs their text on the same cases, and `test_oracle_train` trains a graph
of each form beside its export.

For the PyCyxWiz sequence export, build `test_code_export` and `pycyxwiz`
and place the current extension and its runtime libraries in the test binary
directory. From this folder run
`python reference/verify_sequence_export.py --runtime <build>/bin/Release --backend cpu`.
On Windows, add `--dll-dir <path>` for each extra runtime DLL folder. Repeat
with `--backend cuda` on a CUDA device. Use a trusted local build because the
test executes the generated source.

The test exports bidirectional RNN, GRU and LSTM graphs with last-state
regression or attentive pooling and a cosine classifier. It compares scores,
loss, input and parameter gradients with packed PyTorch using identical
weights. It changes padding, checks margin growth and reloads saved weights
into a fresh instance. The speaker path uses the PyTorch classes checked by
`verify_speaker_code_export.py`, so run that fixture check too.

The same test verifies an untied TimeDistributed GRU tagger with an explicit
ignore index and invalid IDs in padding. It generates PCM WAV files with mixed
rates and channel counts and runs four speaker exports through training and
prediction. It compares waveform, power spectrum, HTK Mel and MFCC values
with NumPy, including 2:1 resampling, and verifies mixed-batch outputs against
individual reads. A pipeline fixture also compares stratified and
grouped partitions, shuffle order and crop draws with native C++ results.
It checks gain and noise level, real-frame normalization against NumPy,
train-only fitting with unavailable held-out files, mask replay, clean
prediction and restoration of weights with fitted statistics. A second
audio fixture checks recorded and generated rooms, cyclic noise, preemphasis,
PCEN, first and second differences and five frame measurements. It compares
the waveform and feature values to NumPy and checks clean prediction after
reloading without the auxiliary files.

The build needs libsndfile. On Windows compare the hash
of the staged `pycyxwiz.pyd` with the newly built ABI-tagged file under
`lib/Release` before starting Python.

For a synchronized audio measurement, run
`python reference/benchmark_audio_batch.py --runtime <build>/bin/Release --backend cpu`
with the same DLL folders, then repeat on CUDA. Each batch reads six five-second
WAVs and returns three-second log Mel windows to NumPy. The script separates
first-call latency from the median after two warm-ups. Device memory is a
snapshot after the timed batches, so it cannot establish a peak. For a
numerical comparison, add `--save-dir <folder>` on the baseline and
`--compare-dir <folder>` on the candidate with the same backend.

`test_oracle_pair_verification` (ctest
`oracle_oracle_pair_verification_<device>`) checks `ComputePairVerification`
(`core/metric_learning_metrics.h`): every pair of rows compared, the equal error
rate, its threshold and the least detection cost, against counts taken in NumPy
from the definition (`fixtures/pair_verification_numpy.json`,
`reference/generate_pair_verification_fixtures.py`): overlapping classes, equal
scores, classes apart and reversed, one pair, a zero row, and 4096 rows (8.4 M
pairs).

`test_oracle_row_search` (ctest `oracle_oracle_row_search_<device>`) checks
`SearchRows` (`core/metric_learning_metrics.h`): for each row, where the best of
its right answers stands among all candidates, by dot product and by distance,
against a NumPy search that sorts one row's float64 scores at a time and walks down
the list (`fixtures/row_search_numpy.json`,
`reference/generate_row_search_fixtures.py`). The results are counts, and they must
be equal: repeated items, equal scores, the same numbers in every row, fewer
candidates than k, rows without an answer, a row left out of its own search, a row
and a candidate with a NaN, and 3000 rows against 3000 (9 M scores). The generator
refuses a case where a hit would hang on a float32's rounding. Blocks of any size
give the same counts, and Retrieval Metrics, which reads the search, gives them too.
So does the mean recall of matching pairs (`core/pair_recall_collector.h`), both ways
over all rows whatever the batches, with a chance level counted in whole numbers.

The fixtures of the mask, the sound losses, the speaker layers and the matching pairs record how far
torch's own float32 result is from its float64 one, and a case may be ten times
that off. It is widest for the STFT loss's gradient (6e-4): the logarithm divides
by the magnitude, so a bin that is nearly 0 carries its rounding, enlarged, into
every sample of its frame.

`test_oracle_audio_pitch` (ctest `oracle_oracle_audio_pitch_<device>`) checks
`MeasurePitch` against YIN's sums and the path over the frames, written as
straight loops in float64 (`fixtures/audio_pitch_reference.json`,
`reference/generate_audio_pitch_fixtures.py`, plain Python): the same frames
voiced and the same period, Hz within 1e-3. Then against tones of a known pitch
at four sample rates, a glide that shows where each frame lies, a jump of an
octave, sounds without a pitch, a clip alone and in a batch, and the mel spectrogram's frame counts.

`test_oracle_audio_pitch_digits` (ctest
`oracle_oracle_audio_pitch_digits_<device>`) compares it with librosa's pYIN on
the 400 clips of `examples/datasets/spoken_digits`
(`fixtures/audio_pitch_digits_librosa.json`,
`reference/generate_audio_pitch_digits_fixtures.py`, in a venv with librosa
1.1.0): how many frames are far apart, and how many of those pYIN is sure of
are voiced wrongly, with a bound on each: for the two speakers the path's costs
were chosen on, the two held out, and all. With `--score` the generator
does the same with the straight loops, without the Engine.

`test_audio_ingress` (ctest `oracle_audio_ingress_<device>`) checks what comes
before: `AudioProcessing::ReadAudio` against `scipy.io.wavfile`
(`fixtures/audio_decode_scipy.json`, same generator: 8, 16, 24 and 32 bit and
float WAV files, 1 to 6 channels, exact to 1e-7) and the batch's waveforms,
clips at four sample rates in one upload, against the resample fixture.

`test_audio_training` (ctest `oracle_audio_training_<device>`) trains audio
graphs from the Data Input on: every layer that can read the `[frames, bins]`
features first, the features' device and upload count in the run's trace, the
refusals before training, Run Test and Local Debug. It also compiles every
option of the Spectrogram, Mel Spectrogram and MFCC nodes from the parameters a
graph saves and compares the features, before the per-clip normalization, with
`torchaudio.transforms` (`fixtures/audio_nodes_torchaudio.json`,
`reference/generate_audio_node_fixtures.py`): the nodes as dropped, power and
magnitude, the three scales, top dB and the floor, windows, padding, centring,
and the Slaney mel bands; 1e-4, MFCC 1e-3, on two clips whose own loudest values
differ, so a top dB taken over the batch would fail.

`test_audio_preparation` (ctest `oracle_audio_preparation_<device>`) keeps what
a checkpoint records of those features: Run Test, a checkpoint loaded for it, a
warm start and a resume refuse each changed setting by name.

The fixtures need torchaudio, which the generators' usual `py -3.12` does not
have. They are generated in a venv of their own that holds Python 3.12.8,
torch 2.10.0+cpu, torchaudio 2.10.0+cpu, numpy 2.5.5 and scipy 1.18.1. To
make it:

```
py -3.12 -m venv <venv>
<venv>/Scripts/python -m pip install torch==2.10.0+cpu torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cpu
<venv>/Scripts/python -m pip install numpy scipy
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_audio_dsp_fixtures.py
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_audio_node_fixtures.py
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_audio_synthesis_fixtures.py
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_audio_room_fixtures.py
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_audio_kaldi_fixtures.py
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_audio_level_fixtures.py
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_apply_mask_fixtures.py
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_sound_loss_fixtures.py
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_speaker_layer_fixtures.py
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_matching_pairs_fixtures.py
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_pair_verification_fixtures.py
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_row_search_fixtures.py
<venv>/Scripts/python cyxwiz-engine/tests/computation_truth/reference/generate_speaker_graph_fixtures.py
py -3.12 scripts/checks/check_oracle_fixtures.py . --update audio_dsp_torchaudio.json audio_resample_torchaudio.json audio_decode_scipy.json audio_nodes_torchaudio.json audio_synthesis_torchaudio.json audio_room_torchaudio.json audio_kaldi_torchaudio.json audio_level_reference.json apply_mask_pytorch.json sound_losses_pytorch.json speaker_layers_pytorch.json matching_pairs_pytorch.json pair_verification_numpy.json row_search_numpy.json speaker_graph_pytorch.json
```

`generate_audio_measures_fixtures.py` needs librosa: a venv of its own with
Python 3.14.0, librosa 1.1.0, numpy 2.5.5 and scipy 1.18.1.
`generate_audio_activity_fixtures.py` runs in any Python 3 with numpy.

Initial target cases:

- TF-IDF bounded materialization values and shape.
- Dense forward parity.
- CrossEntropy loss parity.
- Regression-loss forward/gradient parity across reductions and thresholds.
- Multi-step Adam, AdamW, and PyTorch-scheduled NAdam parity.
- Learning-rate scheduler sequence and boundary parity.
- Classification decisions, reports, ROC/AUC, PR/AP, and threshold selection.
- Training lifecycle: configured epochs vs completed/stopped/cancelled reason.

## Current tests

`test_conv1d_branches` (ctest `oracle_conv1d_branches_<device>`)

- Conv1D, the 1-D pools, Flatten, an LSTM and a Transformer Encoder in graphs
  that branch and in chains that form no Conv1D section. Consumes
  `fixtures/conv1d_paths_pytorch.json`, generated by
  `reference/generate_conv1d_paths_fixtures.py`: torch runs each row alone, cut
  to its own length, so its side holds no padding.
- Verifies 20 training steps of eight models (a text CNN with kernels 3, 4 and 5
  and rows shorter than a kernel, residuals with stride 1 and 2, a Flatten on
  two branches, an LSTM beside a Conv1D, a Conv1D before an LSTM and before a
  Transformer Encoder with rows that keep no step, a Conv1D after one): the first step's output and every
  gradient, each step's loss, every parameter after steps 1, 10 and 20 (2e-5
  absolute + 1e-4 relative). A learning rate 1.1 times as large must miss.
- `reference/rounding_nudge.py` picks a start that PyTorch itself holds over
  those steps when its weights move by a card's rounding (3e-6).
- Not against a reference: the same layers called one by one, Compile's
  refusals, a row alone against the same row padded, NaN in the padding, rows
  with no step in every recurrent and attention module.
- Device-selectable (`CYXWIZ_TEST_ARRAYFIRE_BACKEND`).

`test_speech_conv_training` (ctest `oracle_speech_conv_training_<device>`)

- A voice model whose feed-forward parts hold Conv1D (kernels 3 and 5, "same"
  padding, residual Add, Layer Norm) around the Transformer Encoders of its
  characters and of its frames, with the aligner, its prior loss, a Conv1D
  duration head and the Mel loss. Consumes `fixtures/speech_conv_pytorch.json`,
  generated by `reference/generate_speech_conv_fixtures.py`: torch's own modules
  on each recording alone.
- Verifies 10 training steps on padded batches with rows shorter than the
  kernels: every gradient of the first step, the three losses and the aligner's
  durations at each step, every parameter after steps 1, 5 and 10 (2e-5 absolute
  + 1e-4 relative); then four texts spoken by the trained model from a
  checkpoint: each character's frames, and the Mel within 1e-5 of its largest
  value. A learning rate 1.1 times as large must miss.
- The same model with the recordings' pitch (Pitch, Duration Average, a Conv1D
  and an Add before the decoder's Length Regulator, a pitch head whose target is
  the average), 20 steps. Consumes `fixtures/speech_pitch_pytorch.json`,
  generated by `reference/generate_speech_pitch_fixtures.py`: also each
  character's average at every step, and the fourth loss. Frames marked unvoiced
  hold 40, and one recording has no voiced frame. The trained model then speaks
  four texts with the pitch its own head predicts, as it is and moved by 4, -7
  and 12 semitones in each speaker's scale: the Mel within the same 1e-5.
- Not against a reference: what the padding holds, and Local Debug.
- Device-selectable (`CYXWIZ_TEST_ARRAYFIRE_BACKEND`).

`test_tiny_tts_example` (ctest `oracle_tiny_tts_example_<device>`)

- The text to speech example `examples/cyxgraph/speech/tiny_tts.cyxgraph` as
  committed, on its corpus. Consumes `fixtures/tiny_tts_pytorch.json` and
  `fixtures/tiny_tts/`, generated by `reference/generate_tiny_tts_fixtures.py`
  (torch and torchaudio, the venv of "Audio DSP against torchaudio" above) from
  the graph's PyTorch export and the recordings themselves. The generator first
  holds the export to a model written from torch's own modules (1e-5).
- Verifies 20 training steps, 18 of epoch 1 and 2 of epoch 2, from the same
  starting weights: the running loss after each step and every parameter after
  steps 1, 10 and 20 (1e-4 absolute + 1e-4 relative; an attention's key bias,
  whose gradient is only rounding, twice the learning rate a step). Values
  that PyTorch itself moves by more than half the tolerance when only rounding
  changes (`reference/rounding_nudge.py`; under 0.1 % after step 1, 1 % after
  step 10, 13 % after step 20) get 1.5 times that move besides. A learning rate
  1.1 times as large must miss.
- Not against a reference: the corpus (every character's pitch and length), the
  held-out losses of the full training below their bounds, and the pitch of
  each character of texts the model never saw, spoken from the run's folder.
- After changing the graph, the corpus or the export: `test_tiny_tts_example
  --write-export <repo>/cyxwiz-engine/tests/computation_truth/fixtures/tiny_tts`,
  the generator, then `check_oracle_fixtures.py . --update tiny_tts_pytorch.json`.
  `--seeds 1 2 3` trains with other seeds and prints the figures behind the
  bounds.
- Device-selectable (`CYXWIZ_TEST_ARRAYFIRE_BACKEND`).

`test_tiny_tts_pitch_example` (ctest `oracle_tiny_tts_pitch_example_<device>`)

- The same source, checks and generator for
  `examples/cyxgraph/speech/tiny_tts_pitch.cyxgraph`, which also reads the
  recordings' pitch. Consumes `fixtures/tiny_tts_pitch_pytorch.json` and
  `fixtures/tiny_tts_pitch/` (`generate_tiny_tts_fixtures.py tiny_tts_pitch`).
- In the reference, the pitch of each recording is measured by the straight
  loops of `generate_audio_pitch_fixtures.py` and scaled by its speaker's voiced
  Train frames in float64, so the 20 steps also hold the Engine's measurement,
  scale, averages and pitch loss on whole recordings.
- Not against a reference: the held-out pitch loss below its bound, and the
  texts spoken 4 semitones up (other samples, every character as long). How far
  the tones move is printed only: in this corpus the letter fixes the tone. The
  corpus itself is checked by `test_tiny_tts_example`.
- Device-selectable (`CYXWIZ_TEST_ARRAYFIRE_BACKEND`).

`test_normalize_from_checkpoint` (ctest `oracle_normalize_from_checkpoint_<device>`)

- Consumes `fixtures/normalize_columns_pytorch.json`, generated by
  `reference/generate_normalize_columns_fixtures.py` with torch 2.10 (the
  oracle venv above, or any Python with torch).
- Verifies Normalize from the training rows, Per: Each column, against
  per-feature standardisation in torch (float64): each feature column's mean
  and population std from the Train rows of a table in different units
  (relative 1e-6), a constant column scaled by 1 (scikit-learn's zero-variance
  rule), every Train, Validation and Test row as the table batchers and the
  trained model's own scaling on the device give it (1e-5 absolute + 1e-5
  relative), One value's pooled pair and its note on the columns' spreads.
  The same table written to Parquet (4 row groups) gives the same values and
  rows through the Parquet batchers.
- Then trains with Each column: the values are kept with the checkpoints, and
  a resume, a warm start and a checkpoint loaded for testing take them.
- Device-selectable (`CYXWIZ_TEST_ARRAYFIRE_BACKEND`).

`test_computation_truth_classic_ml`

- Consumes `fixtures/classic_ml_sklearn.json`, generated by
  `reference/generate_classic_ml_fixtures.py` with scikit-learn 1.8.0
  (`python generate_classic_ml_fixtures.py` in the reference environment).
  The classic model cases are kept as first generated: a newer numpy and
  scipy move one probability of one logistic case by 1e-16.
- Verifies Gaussian Naive Bayes, KNN, Logistic Regression, the SVM classifier
  (with probabilities) and regressor against scikit-learn, and their refusals.
- Verifies Gradient Boosting with the objective numbers (the trainer itself,
  on the CPU) against `GradientBoostingRegressor(loss="squared_error",
  criterion="squared_error", subsample=1.0, max_features=None)` in the
  `boosted_numbers` section, within 1e-9, printing the worst difference:
  depth 1 with min_samples_leaf 1, depth 3 with min_samples_leaf 5, and
  min_samples_split 20. Features are exact float32 values. Every case compares
  the training rows. scikit-learn orders the features at random even with
  every feature, so a tie between two features is broken differently: a case
  compares held-out rows only when the generator fitted it with random_state
  0..7 and the 8 held-out prediction sets agreed within 1e-12 (those cases keep
  min_samples_leaf >= 5); the min_samples_leaf 1 case compares the training
  rows only and says so in its entry. The generator also asserts no split of
  a node with exactly 2 x min_samples_leaf rows (the Engine does not split
  it) and no split gain near the Engine's floor. The test fails in words when
  the fixture has no `boosted_numbers` section.

`test_computation_truth_time_to_event`

- Consumes `fixtures/time_to_event_pytorch_lifelines.json`, generated by
  `reference/generate_time_to_event_fixtures.py` with torch 2.10 and
  lifelines 0.30.3 (`<venv>/Scripts/python -m pip install lifelines==0.30.3`
  in the venv of "Audio DSP against torchaudio" above).
- Verifies the Cox Loss (Breslow partial likelihood, the mean over the
  batch's events) and its gradient against PyTorch autograd in float64
  (a [B, B] risk-set mask and logsumexp), within 2e-5 + 2e-4 |torch|: distinct
  and tied times, one event, every row an event, no event (loss and gradient
  0), large log risks, one row, 600 rows. The mean denominator is the event
  count exactly; a shift of every log risk changes nothing.
- Verifies Harrell's C-index against lifelines `concordance_index(T, -risk,
  E)` within 1e-12: ties in time and risk, heavy censoring, equal risks, two
  strata (the mean of each stratum's) and a stratum without a comparable pair.
- Verifies the Cox model's fit (`FitCoxModel`, core/cox_model.h) against
  lifelines `CoxPHFitter(penalizer, l1_ratio)` with Efron's ties, and with
  Breslow's ties against a torch Newton on the same objective, within
  1e-7 + 1e-6 |reference|: coefficients, standard errors, p-values, the
  penalised log-likelihood and each row's log partial hazard. With an L1
  share (one table of 400 rows at four settings): the coefficients lifelines
  leaves near 0 (it smooths the absolute value) are exactly 0 and have no
  standard error; the others, their standard errors and the penalised
  log-likelihood match. lifelines' penalty is what its code computes,
  rows x penalizer x (L1 share x |b| + 0.5 x (1 - L1 share) x b^2); its
  documentation writes the half on both parts.
- Device-selectable (`CYXWIZ_TEST_ARRAYFIRE_BACKEND`).

`test_gradient_boosting_time_to_event`
(`tests/test_gradient_boosting_time_to_event.cpp`, ctest
`oracle_gradient_boosting_time_to_event`)

- Consumes `fixtures/gradient_boosting_time_to_event.json`, generated by
  `reference/generate_gradient_boosting_time_to_event_fixtures.py` with torch
  2.10, lifelines 0.30.3 and xgboost 3.4.1 (`reference/requirements.txt`).
- Verifies the row gradients of Gradient Boosting's objective time to event
  (`CoxRowGradients`, core/cox_model.h: g and the second derivative h of the
  Breslow negative log partial likelihood, summed over the events) against
  PyTorch autograd in float64, within 1e-9: distinct and tied times, heavy
  censoring, every row an event, large and zero margins, one event. The g add
  up to 0, and a constant of 1000 on every margin changes nothing.
- Verifies the whole fit (`GradientBoostingTrainer::FitTimeToEvent`) against
  xgboost's `survival:cox` with `tree_method="exact"`: each row's risk minus
  the mean risk within 2e-5 (xgboost sums in float32), the C-index within 1e-6
  and the number of splits exactly, over five settings of depth, rounds,
  learning rate, L2 and least leaf weight. No time is tied in these tables:
  xgboost adds up a tie row by row, which is not the exact Breslow gradient.
  The generator also asserts that no node of two rows was split (the Engine
  does not split one).
- Host only.

`test_combine_predictions` (`tests/test_combine_predictions.cpp`, ctest
`oracle_combine_predictions_<device>`)

- Consumes `fixtures/combine_predictions_pandas.json`, generated by
  `reference/generate_combine_predictions_fixtures.py` with pandas 2.3.3
  (numpy and pandas only).
- Runs the Combine Predictions node in a pipeline (rows -> Combine
  Predictions) on the fixture's 200 rows and checks each row's blend against
  pandas within 1e-12: three prediction columns with ties and missing values,
  one of them lower-means-sooner (whole numbers, read as integers), a group
  column of three unequal groups with seven rows that have none. Rank
  average inside the groups (`groupby(g).rank(pct=True)`) with weights
  3, 2, 1, one ranking of every row (`rank(pct=True)`) with equal weights,
  the weighted mean, and two columns inside the groups. A row with a missing
  term, or without a group when ranking inside groups, has no blend. The
  rows keep their order.
- The same test checks the query builder's refusals and three small tables
  whose blends are worked by hand in its comments.

`test_computation_truth_text_vectorizers`

- Consumes `fixtures/text_vectorizers_sklearn.json`, generated by
  `reference/generate_text_vectorizer_fixtures.py` with scikit-learn 1.8.
- Verifies CountVectorizer raw counts, binary presence, optional L2
  normalization, deterministic vocabulary order, and corpus-count-based
  `max_features` capping.
- Verifies TF-IDF raw count times IDF under `norm=none`, disabled-IDF behavior,
  smoothed IDF weights, L2 normalization, unigram/bigram/trigram materialization,
  and fitted vocabulary/weight state.
- Uses simple lowercase word fixtures matching the shared CyxWiz/sklearn
  tokenization subset. Stop-word-list parity is covered separately because the
  engine owns its explicit English list.

`test_computation_truth_tfidf_loss`

- Builds an Arrow text table in memory.
- Runs `TFIDFVectorizerOperator`.
- Verifies bounded output width: `max_features` columns plus optional `y`.
- Verifies deterministic TF-IDF values against a hand reference.
- Verifies deterministic label encoding.
- Verifies MSE, L1, SmoothL1, and Huber forward values and prediction gradients
  against generated PyTorch fixtures across `none`/`mean`/`sum`. The matrix
  distinguishes SmoothL1 `beta` from Huber `delta`, covers exact threshold
  edges, and proves SmoothL1 `beta=0` is L1 rather than a division-by-zero path.
- Verifies `CrossEntropyLoss` against generated PyTorch `cross_entropy`
  fixtures for class-last rank-1/2/3 logits, index and soft targets,
  `none`/`sum`/`mean`, class weights, ignored targets, label smoothing,
  extreme logits, all-ignored mean behavior, forward loss, and full logit
  gradients.
- Verifies `NLLLoss` against generated PyTorch `nll_loss` fixtures for
  class-last rank-1/2/3 log probabilities, Int64 class indices,
  `none`/`sum`/`mean`, ignored and all-ignored targets, forward loss, and full
  prediction gradients.
- Verifies `FocalLoss` against an explicit PyTorch-autograd focal equation for
  class-last rank-1/2/3 logits, `none`/`sum`/`mean`, gamma zero, extreme logits,
  forward loss, and full prediction gradients. Alpha and gamma reject
  non-finite or negative values, and backward recomputes from its supplied
  logits rather than a stale same-shaped forward cache. The stable
  extreme-logit equation and ordinary class-index mean denominator are also
  exercised directly in a no-ArrayFire native CPU build.
- Verifies BCE, BCEWithLogits, and KLDiv against generated PyTorch fixtures
  across `none`/`sum`/`mean`, scalar through rank-4 tensors, fractional and exact-boundary
  probability targets, weighted and extreme logits, zero KL targets, and
  negative log targets. BCE follows PyTorch's `-100` log cap and default
  `1e-12` derivative floor while retaining its explicit configurable floor;
  BCEWithLogits validates positive finite `pos_weight`; KLDiv preserves
  PyTorch `log_target` and zero-target semantics.
- Verifies SoftDice, Tversky, and Jaccard against explicit PyTorch tensor
  equations and autograd across `none`/`sum`/`mean`, scalar through rank-4
  tensors, configurable smoothing, Tversky alpha/beta, all-zero degenerate
  masks with positive smoothing, forward values, and full prediction
  gradients. Scalar and rank-1 inputs are one sample; rank-2 through rank-4
  use dimension 0 as the batch and reduce all remaining dimensions per sample.
  A separate two-batch SoftDice-to-Linear-to-SGD sequence proves the loss
  gradient reaches parameter updates. Forced overlap fallback proves strict
  rejection and compatible, attributed native execution.
- Verifies CosineEmbedding, Contrastive, and Euclidean/smoothed-cosine Triplet
  forward values and every embedding-branch gradient against generated
  PyTorch 2.10 fixtures across `none`/`mean`/`sum`, including zero vectors,
  coincident embeddings, inactive margins, and exact label conventions.
  Strict ArrayFire CPU and every locally qualified CUDA/OpenCL route run with
  exact identity and zero native fallback; forced failures separately prove
  strict rejection and compatible, attributed native CPU execution.
  Incompatible oneAPI remains an explicit device-selection skip rather than a
  global blocker.
- Verifies metric-learning pair-distance accuracy/means and retrieval
  Recall@k, mean reciprocal rank, and nearest-neighbor class agreement against
  generated PyTorch 2.10 vector-norm/cdist fixtures. Rank-2 and rank-3 cases
  cover both pair-label conventions and stable candidate-index tie ordering.
  Distance, decision, aggregation, and ranking remain ArrayFire-resident on
  strict CPU and every locally qualified CUDA/OpenCL route; only one pair-label
  validation scalar and the bounded result scalars cross to host with exact
  attribution. There is no CPU path: a device failure is reported as an error.
  Inference JSON materialization is a
  separate, explicitly attributed output boundary.
- Verifies `LinearLayer` forward output against a generated PyTorch linear fixture.
- Verifies `LinearLayer` backward values:
  - gradient with respect to input
  - summed weight gradients, matching PyTorch autograd
  - summed bias gradients, matching PyTorch autograd
- Verifies Adam, AdamW, and NAdam parameters, moments, per-parameter update
  counts, missing-gradient behavior, `zero_grad` preservation, and exact resume
  across three steps against generated PyTorch fixtures. AdamW includes
  decoupled decay; NAdam includes PyTorch's momentum schedule and product state.
- Verifies `SGDOptimizer` parameter updates and persistent momentum-buffer
  state across three steps against a generated PyTorch SGD fixture.
- Verifies RMSprop, AdaGrad, and Adadelta parameter and accumulator state across
  three steps, `zero_grad` preservation, and exact resume from exported state
  against generated PyTorch fixtures.
- Verifies LAMB parameters, moments, bias correction, weight decay, trust-ratio
  zero-norm edges, `zero_grad` preservation, and exact resume across three steps
  against an independent PyTorch tensor-equation fixture.
- Activates ArrayFire CPU exactly, binds an immutable execution context, and
  runs the fixture-backed core checks under the strict execution policy.
- Repeats the complete Adam/AdamW/NAdam, SGD, RMSprop/AdaGrad/Adadelta, and
  LAMB multi-step/state/resume fixture matrix on every selectable installed
  CUDA/OpenCL route. Each route is activated exactly, forbids native fallback,
  and permits only bounded attributed verification readbacks. Locally
  incompatible oneAPI routes are recorded by device qualification and are not
  selected by this in-process matrix.
- Proves Linear forward/backward for biased and unbiased rank-1/rank-2 inputs,
  PyTorch sum-over-batch parameter gradients, and two sequential variable-size
  batch updates through SGD. The complete Linear matrix runs on strict
  ArrayFire CPU and every selectable installed CUDA/OpenCL route with exact
  identity, no native fallback, and only bounded attributed verification
  readback. Locally incompatible oneAPI routes remain quarantined by device
  qualification and do not block this computation contract.
- Proves the transformer-owned `DenseLayer` affine primitive against the same
  generated PyTorch Linear oracle for biased and unbiased rank-1/rank-2
  forward/input-gradient/parameter-gradient cases and two variable-size SGD
  updates. Invalid construction, dtype, shape, parameter, and
  backward-before-forward state fail before compute; supplied parameters are
  validated atomically. The matrix runs under the same strict ArrayFire CPU
  and qualified CUDA/OpenCL residency contract. GUI Dense nodes are a separate
  ownership boundary: ModelBuilder emits `LinearModule`, and activation is an
  explicit following graph module rather than a hidden DenseLayer property.
- Rejects native fallback attempts and undeclared host synchronization; only
  bounded, attributed test-output readbacks are allowed.
- Proves regression, probability, overlap, NLL, Focal, and every supported CrossEntropy rank use strict
  ArrayFire paths with no hidden native CPU computation on CPU and every
  locally qualified CUDA/OpenCL route. Forced regression fallback is
  separately tested for exact rejection/compatibility policy, reason code,
  numerical parity, and `loss_cpu_path` host-sync attribution. GUI/compiled
  Huber configuration constructs the distinct PyTorch-style `HuberLoss`; it
  no longer aliases the differently scaled `SmoothL1Loss` equation.
- Proves every supported CrossEntropy rank uses the same strict device path;
  rank-3 is reshaped on device and is not a hidden native CPU variant.
  Incompatible optional providers remain explicit device-selection skips.

The elementwise-activation, Linear, regression-loss, probability-loss,
overlap-loss, metric-learning loss/metric, CrossEntropy, NLL, Focal,
Adam-family, SGD, adaptive-optimizer, LAMB, and weighted-sampler expectations come from the checked-in
`fixtures/training_core_pytorch.json` fixture. Regenerate it with:

```powershell
python cyxwiz-engine/tests/computation_truth/reference/generate_training_core_fixtures.py
```

The pinned reference package is listed in
`reference/requirements.txt`. Regenerating fixtures is an explicit developer
action; normal configuration, builds, and test runs do not invoke Python or
require network access.

The elementwise activation matrix covers ReLU, LeakyReLU, ELU, tanh-approximate
GELU, Swish/SiLU, Sigmoid, Tanh, Mish, Hardswish, and SELU forward and input
gradient parity. Rank-2 inputs include zero, branch boundaries, values adjacent
to Hardswish's `-3`/`3` boundaries, and finite extremes through `+/-100`.
Strict execution on ArrayFire CPU and every selectable installed CUDA/OpenCL
route permits no native fallback or compute-time host synchronization. Mish
uses a stable softplus/sigmoid formulation and SELU bounds the inactive
exponential branch so finite extremes remain finite on accelerators. The
backend `[activation][pytorch]` test consumes the same generated matrix in
Debug, Release, and the configured no-ArrayFire build, qualifying the exact
native CPU implementations used by compatibility fallback. Locally
incompatible optional accelerators remain explicit route-selection skips.

The Softmax matrix uses PyTorch forward and autograd Jacobian-vector products
for rank-1 through rank-4 inputs; axis `0`, axis `1`, axis `2`, and negative
last-axis selection; zero-element axes; and stable finite extremes through
`+/-100`. It verifies both the
standalone `SoftmaxActivation` and the production `SoftmaxModule` used by graph
models. Standalone backward derives its result from the supplied input and does
not trust a same-shaped stale forward cache. The module normalizes its configured
positive or negative axis instead of hard-coding the rank-2 class axis, and
rejects invalid dtype, axis, shape, and backward-before-forward state. The same
strict qualified-route residency rules apply. The backend
`[activation][pytorch][softmax]` test consumes the same generated matrix in
Debug, Release, and the configured no-ArrayFire build, qualifying both native
CPU compatibility implementations without adding a second oracle.

The PReLU matrix covers shared alpha plus per-channel rank-2 and rank-4 forms
against PyTorch forward, input-gradient, and alpha-gradient truth. Channel
parameters map to semantic dimension 1, parameter count/shape/dtype are
validated, and the exact ArrayFire CPU/CUDA/OpenCL matrix forbids fallback and
undeclared host synchronization. The backend
`[activation][pytorch][prelu]` matrix runs those same fixtures in the configured
no-ArrayFire build, including native per-channel forward and both gradients.
`PReLUModule` exposes `alpha` and its gradient through `SequentialModel`; the
fixture-driven rank-4 case proves discovery, SGD update, and write-back against
the PyTorch alpha gradient. Locally incompatible optional accelerators remain
device-selection skips.

`cyxwiz-tests "[regression_metrics]"` consumes the independent scikit-learn
1.8 fixture generated by
`reference/generate_regression_metrics_fixtures.py`. It proves the public
`ModelEvaluation::ComputeRegressionMetrics` API for MSE, RMSE, MAE, R-squared,
relative MAPE, and max error over ordinary, perfect/imperfect constant, zero,
signed, and single-sample targets. Constant-target R-squared follows sklearn's
finite policy (`1.0` for perfect and `0.0` for imperfect predictions), a
single sample returns undefined R-squared, and zero-target MAPE uses Float64
epsilon rather than silently dropping observations. Empty, mismatched, and
non-finite inputs fail explicitly.

`cyxwiz-tests "[classification_metrics]"` consumes the checked-in
scikit-learn 1.8/PyTorch 2.10 fixture generated by
`reference/generate_classification_metrics_fixtures.py`. It proves sorted-union
confusion matrices and classification reports, `score >= threshold` binary
decisions, single-class balanced accuracy, MCC, tied-score ROC/AUC and PR/AP,
multiclass one-vs-rest curves and thresholds, ascending-candidate threshold
selection, and monotonic-axis AUC behavior. The matrix includes a 1,005-sample
case that prevents input size from changing execution or semantics. Empty,
ragged, out-of-range, non-finite, single-class curve, and invalid-criterion
inputs fail explicitly.

These public vector APIs are bounded native C++ reporting operations: they do
not upload already-host-owned observations to the currently selected device
and do not hide a size-dependent fallback. Training-time Tensor classification
decisions remain ArrayFire-resident and perform only bounded reporting readback.
The source-policy test enforces both this execution boundary and the canonical
backend-owned public header used by the GUI.

Regenerate the classification fixture explicitly with:

```powershell
python cyxwiz-engine/tests/computation_truth/reference/generate_classification_metrics_fixtures.py
```

`cyxwiz-tests "[tensor_ownership]"` covers Tensor construction, metadata,
copy, move, clone, and independent mutation for Float32, Float64, Int32, Int64,
and UInt8. The ArrayFire CPU matrix starts from device-only semantic tensors
and proves copy/move/clone allocate no host-owned Tensor bytes and perform zero
host synchronization. Explicit `MutableData` then materializes only the
mutated copy and preserves the source value. Checked metadata cases cover
dimension-product overflow, dtype-sized byte overflow, invalid dtypes, and
PyTorch-compatible zero-element shapes: a later zero dimension short-circuits
otherwise overflowing preceding dimensions to `NumElements() == 0` and
`NumBytes() == 0`.

`cyxwiz-tests "[tensor_host_access]"` proves the explicit host boundary for
all five Tensor dtypes on ArrayFire CPU. A first `ReadData` records one exact
payload readback and preserves the current semantic device array; repeated
reads do not synchronize again. `MutableData` records the required readback,
invalidates the old device value, and the next semantic device access rebuilds
the changed value without another device-to-host transfer. The source scan now
rejects typed and untyped compatibility `Data` calls in its guarded training
manifest, including the sequence training step. Dataset ingress, selected CPU
collectives, host bucket transport, checkpoint/model serialization, model
import/export, language output selection, metric output/label validation, and
sequence input canonicalization also use explicit `ReadData` or `MutableData`
ownership. The remaining exact inventory is 29 files and 435 calls: 28
compatibility-compute owners (429 calls) plus the six-call NCCL transport owner.
NCCL remains separate because it needs an actual device-pointer contract after
`EnsureOnDevice`; changing it to a host accessor would preserve the wrong
transport semantics. Those residuals remain named rather than claimed complete.

`cyxwiz-tests "[tensor_layout]"` proves semantic ArrayFire layout round trips
for ranks 1 through 4 and all five Tensor dtypes. The matrix checks logical
shape and value preservation while a host-sync observer requires zero
device-to-host transfers. Rank-3 and rank-4 native-to-semantic and
semantic-to-native conversion use device-side reshape/reorder operations,
matching the existing rank-2 device-resident contract.

`cyxwiz-tests "[tensor_shape]"` consumes generated PyTorch 2.10 fixtures for
reshape, view, squeeze, unsqueeze, and flatten across ordinary, scalar, and
zero-element shapes. It also checks invalid dimensions/products and exercises
every Tensor dtype under strict ArrayFire CPU execution, requiring zero native
fallbacks and zero device-to-host transfers for supported device-resident
rank transitions. Explicit `Squeeze(dim)` follows PyTorch: negative dimensions
are normalized, non-singleton dimensions are a no-op, and rank-0 squeeze stays
rank 0; parameterless `Squeeze()` removes all singleton dimensions.

`cyxwiz-tests "[tensor_permute]"` consumes generated PyTorch 2.10 fixtures for
rank-0 through rank-4 identity, positive/negative-axis, general, and
zero-element permutations. An independent row-major index oracle covers every
Tensor dtype for ranks 2, 3, and 4 under strict ArrayFire CPU execution with
zero native fallback and zero device-to-host synchronization. Invalid, missing,
duplicate, and out-of-range dimensions fail before compute. Ranks above four
remain a declared native CPU compatibility path: compatibility mode records one
fallback, while strict mode records and rejects it before native computation.
Both `Transpose()` and `Transpose(dim0, dim1)` validate their public contracts
and delegate to this same canonical permutation path, with all-dtype rank-2/3/4
residency coverage.

`cyxwiz-tests "[tensor_indexing]"` consumes generated PyTorch 2.10 fixtures for
positive and negative dimensions, stepped and clamped slices, empty outputs,
repeated selections, and zero-element tensors. An independent row-major oracle
checks Slice and IndexSelect for every Tensor dtype at ranks 1 through 4 under
strict ArrayFire CPU execution, requiring zero native fallback and zero
device-to-host synchronization. PyTorch rejects raw negative `index_select`
indices; CyxWiz retains its documented negative-index extension and compares
the result with the equivalent normalized positive PyTorch indices. Ranks above
four are a declared native CPU compatibility path and are rejected before work
in strict mode. Bounded `At` and `Set` remain explicit, observable host
boundaries.

`cyxwiz-tests "[tensor_concat]"` consumes generated PyTorch 2.10 fixtures for
Cat, Stack, both Split overloads, and Chunk. The matrix covers positive and
negative axes, ranks 0 through 4 where applicable, scalar Stack, PyTorch's
one-dimensional empty Cat identity, zero-sized split sections, empty
dimensions, uneven final partitions, and requests for more chunks than
elements. An independent row-major oracle validates Cat and Stack for every
Tensor dtype, while direct observers prove Cat, Stack, Split, and Chunk perform
zero native fallback and zero device-to-host synchronization throughout the
supported ArrayFire CPU domain. Cat outputs and Stack outputs above rank four
are declared native CPU compatibility paths; strict mode records and rejects
them before native work. `test_graph_executable_model` covers graph-built
Concatenate forward, cached output, Split-based backward, and residency.

`cyxwiz-tests "[flatten]"` consumes generated PyTorch 2.10
`torch.nn.Flatten` forward/autograd fixtures for rank-2/3/4 inputs, positive
and negative configured `start_dim`, and exact value ordering. It exercises
both the public `FlattenLayer` and the production `FlattenModule` used by
graph-built `SequentialModel` instances. The contract also rejects backward
calls before a successful forward and rejects gradient shape/dtype drift,
preserves all five Tensor dtypes byte-for-byte, and proves rank-3-to-rank-2
forward plus rank-2-to-rank-3 backward remain ArrayFire-resident with zero
native fallback and zero host synchronization on ArrayFire CPU and every
installed CUDA/OpenCL device. `cyxwiz-route-probe` now owns the equivalent
strict Float32 forward/backward contract as a released, process-isolated route
operation. Installed oneAPI device 1 passes with exact backend/device identity,
zero fallback, and zero compute-time host synchronization. Installed oneAPI
device 0 is rejected safely: Intel `igc64.dll` raises access violation
`0xC0000005` during device input creation. The probe suppresses Windows fault
dialogs, and the route-qualification parent classifies crash/timeout outcomes;
the known-bad route is never executed inside monolithic `cyxwiz-tests`.

`cyxwiz-tests "[dropout]"` consumes generated PyTorch 2.10 Dropout fixtures
for evaluation identity, exact `p=0`/`p=1` boundaries, training
forward/backward distributions at `p=0.25`, `0.5`, and `0.9`, and explicit
cross-RNG semantics. `DropoutLayer` and the production `DropoutModule` share
one implementation, reject invalid probabilities and backward state/shape/
dtype drift, preserve the mask owned by the successful training forward, and
provide same-ArrayFire-backend seed replay without claiming bitwise equality
with PyTorch's different RNG. The released
`cyxwiz_dropout_forward_backward` route operation proves strict Float32
forward/backward residency with zero native fallback and zero compute-time host
synchronization on CPU device 0, CUDA device 0, OpenCL devices 0/1/2, and
oneAPI device 1. oneAPI device 0 remains rejected by its already-recorded Intel
`igc64.dll` access violation; Preferences and run preflight require certified
exact-route evidence, so an enumerated but incompatible route cannot be
committed silently for training.

`test_training_batcher_setup` consumes the weighted-sampler case from the same
fixture. It verifies inverse-class-frequency replacement sampling, fixed epoch
length, and class-probability parity with PyTorch over 4,096 draws. Exact draw
indices are intentionally not compared because CyxWiz and PyTorch use different
RNG implementations.

`cyxwiz-tests "[scheduler]"` consumes seven scheduler sequences and three
optimizer-warmup sequences from the same fixture. It verifies StepLR,
ExponentialLR, CosineAnnealingLR, ReduceLROnPlateau in `min`/`max` modes,
LambdaLR-equivalent linear warmup, and the default two-phase cosine OneCycleLR
policy. The optimizer-owning `LRWarmup` wrapper additionally checks linear,
cosine, and disabled warmup learning rates together with the parameter value at
every SGD update. Initial/reset rates, patience, absolute thresholds, the
minimum LR floor, warmup progress, OneCycle final-divisor semantics, and
PyTorch-compatible overstep rejection are checked. These schedulers are backend
host-control primitives. `TrainingSchedulerController` now gives
`TrainingExecutor` a typed opt-in boundary that owns their real runtime cadence:
StepLR, ExponentialLR, CosineAnnealingLR, and LinearWarmupLR advance after a
fully completed epoch; ReduceLROnPlateau advances only after a completed epoch
that produced a finite validation loss from at least one validation sample;
OneCycleLR advances only after an actual optimizer update, including a forced
final partial accumulation flush.
The graph scheduler nodes (Step, Cosine, Exponential, Warmup, Reduce LR) bind
into this boundary (TOFIX140 A3): GraphCompiler turns the node fed by the
training optimizer into `TrainingConfiguration::scheduler`, and
`oracle_scheduler_node_training_cpu` (test_scheduler_node_training.cpp, fixture from
generate_scheduler_node_fixtures.py) trains a compiled graph per node and
matches torch's learning rate after every epoch, replays Reduce LR's
validation losses through the backend scheduler, and resumes a run from its
checkpoint on torch's sequence.

The regularization nodes (L1, L2, Elastic Net; TOFIX140 A4) sit between the
loss and the optimizer. GraphCompiler turns the one on that wire into
`TrainingConfiguration::regularization_l1/l2`, and TrainingExecutor adds
`l1 x sign(w) + 2 x l2 x w` to each trainable parameter's gradient once per
optimizer step, before clipping. `oracle_regularization_node_training_cpu`
(test_regularization_node_training.cpp, fixture from
generate_regularization_node_fixtures.py) first checks that the Engine's
model_seed 52 initialisation is the fixture's start, then trains a compiled
graph per node and matches torch's parameters after
`(mse + penalty).backward()` and SGD steps.

PPO (cyxwiz/rl/ppo.h; TOFIX195 S4.1) has no autograd either: the loss of
Stable-Baselines3 2.7 (normalised advantages, clipped surrogate, optional
clipped value, entropy bonus) writes its gradients with respect to the
policy's means or logits, the log standard deviation and the values by
hand. `oracle_computation_truth_ppo_cpu` (test_computation_truth_ppo.cpp, fixture from
generate_ppo_fixtures.py, which copies SB3's PPO.train on
torch.distributions) matches the losses, approximate KL, clip fraction and
every gradient for Gaussian and categorical policies under three settings
(ties at ratio 1, ratios clipped on both sides), GAE against SB3's
RolloutBuffer, and checks the samplers' seeds and distributions. Run the
generator with torch 2.10 (the Engine's python-embed has it). The same test
checks OrthogonalWeights (torch.nn.init.orthogonal_'s contract: W W^T or
W^T W is gain^2 I, one seed one matrix), which the PPO networks start from.

SAC (cyxwiz/rl/sac.h; TOFIX216 S2) writes its gradients by hand too: the
pieces of Stable-Baselines3 2.7's SAC.train between the networks.
`sac_pytorch_parity` (test_computation_truth_sac.cpp, fixture from
generate_sac_fixtures.py, which feeds fixed noise to SB3's own
SquashedDiagGaussianDistribution and copies SAC.train's losses) matches the
squashed actions, log pi and the gradients to the actor's mean and log std
(through the [-20, 2] clamp, near tanh saturation, each upstream gradient
alone and both together), the critics' target, the critic, actor and
entropy-weight losses and their gradients (ties in the minimum go to the
first critic, as torch.min over a dimension does), polyak_update, and the
seeded noise and random actions. One trap the fixture avoids on purpose: at
the low clamp (std 2e-9) torch's float32 gradient to the mean cancels two
terms of about noise / std and keeps only rounding, so that element's noise
is 0. Passed on CPU, CUDA and OpenCL (2026-11-14).

The whole SAC gradient step (core/rl/sac_trainer SacLearner, TOFIX216 S3) is
checked against a real Stable-Baselines3 SAC: generate_sac_step_fixture.py
builds a tiny SAC (3 observations, 2 actions, one hidden layer of 8),
pins its replay buffer's sample and torch's Normal.rsample to recorded batches
and noise, runs SAC.train(gradient_steps=3) and keeps the weights before and
after, the target weights, log alpha and the logged losses
(fixtures/sac_step_sb3.json). test_sac_trainer replays the same three steps
and ends with SB3's weights to 2e-6 (Adam moves a weight about 3e-4 a step,
so a wrong gradient sign, size or order shows), which checks SB3's order: the
entropy weight first, the critics, the actor against the updated critics,
then Polyak.

Gradient clipping by the global norm has three implementations: the host
clip (ClipGradientsByGlobalNorm, the optimizer nodes' Gradient clip norm),
the device clip (ClipGradientsByGlobalNormOnDevice, PPO's per-tensor path)
and the clip inside the fused Adam kernel (AdamOptimizer::StepTogether, PPO
on the NVIDIA provider). `oracle_computation_truth_gradient_clipping_cpu`
(test_computation_truth_gradient_clipping.cpp, fixture from
generate_gradient_clipping_fixtures.py) matches each of them against
torch.nn.utils.clip_grad_norm_ with its default error_if_nonfinite=False,
followed by torch.optim.Adam: a clip that bites, one that does not, a NaN
norm (every gradient, then every parameter, NaN) and an infinite norm (the
finite gradients 0, the finite parameters unchanged). Non-finite numbers are
written as "nan" / "inf" in the fixture. Run it on CPU and CUDA
(CYXWIZ_TEST_ARRAYFIRE_BACKEND); the fused Adam is checked where a provider
runs it.

The PPO trainer's observation and reward normalisation (core/rl/vec_normalize,
TOFIX195 S4.3a) is checked against Stable-Baselines3's own VecNormalize:
`oracle_computation_truth_vec_normalize` (test_computation_truth_vec_normalize.cpp, fixture
from generate_vec_normalize_fixtures.py) replays a recorded stream of three
copies through it and matches the normalised observations, the scaled and
clipped rewards, the final observations of ended episodes and the running
statistics to float precision.

generate_ppo_sb3_curves.py is not a test fixture generator but the reference
the trainer is judged by: it trains SB3 PPO on the Engine's own environments
(pycyxwiz.rl, the same MuJoCo build) with test_ppo_trainer's settings and
copy counts (three seeds; ten for InvertedPendulum, the stability gate's
ten-seed task, judged by tests/judge_rl_stability_gate.py), and records every
update in cyxwiz-engine/resources/rl_reference/ppo_sb3_curves.json, which the
RL Training Dashboard draws under a run of the same environment and settings.
On 2026-11-09 SB3 reached CartPole's 475 at 59,648 / 64,256 / 72,192 steps and
InvertedPendulum's 950 at 120,832 / 135,168 / 161,792; the Engine's trainer
reached them at 69,376 and 122,880.

A reference file records the versions it was made with ("versions"); runs of
other versions are never merged into it. When MuJoCo, SB3, gymnasium or torch
moves, record every task and seed again (one seed per process, each with its
own --output) and replace the file with `--merge <parts> --supersede`: the
replaced runs stay in the file's "history" (versions, and per task and seed
the step of first reaching the target and the final mean return). Run the
PPO generator with torch's default thread count, as the recorded runs were
made: one thread changes the rounding, and the curves drift from the fifth
digit on (CartPole seed 1 differs from its fifth update). On a busy machine
set `KMP_BLOCKTIME=0` and `OMP_WAIT_POLICY=PASSIVE`: the results stay
bit-identical and the threads stop spinning.

MuJoCo 4.0.1 against the recorded 3.17.0 runs (2026-12-09; SB3 2.7.1, torch
2.10.0+cpu, gymnasium 1.2.3, Python 3.12.8): CartPole and InvertedPendulum
seeds 1-3 are bit-identical, update for update; InvertedPendulum's ten seeds
reach 950 at 161,792 / 120,832 / 135,168 / 120,832 / 151,552 / - / 120,832 /
116,736 / 120,832 / 196,608 (9 of 10, 116,736-196,608). HalfCheetah differs
from the first rows on (seed 1's mean return at 26,112 steps: 229.08 on 4.0.1,
242.36 on 3.17.0) and ends at 5,115.6 / 4,834.9 / 4,812.0 (3.17.0: 2,973.2 /
4,651.1 / 4,660.6). ppo_sb3_curves.json holds the 4.0.1 runs, with the 3.17.0
ones in its history. DQN's CartPole has no MuJoCo: its three seeds are
bit-identical, and dqn_sb3_curves.json only names the new versions.

generate_sac_sb3_curves.py does the same for SAC (SB3's SAC on the Engine's
environments, a row every 1,000 steps: mean return of the last 100, critic and
actor loss, entropy weight; null before SB3 logs a value) into
cyxwiz-engine/resources/rl_reference/sac_sb3_curves.json: InvertedPendulum at
the SAC node's defaults (SB3's), HalfCheetah at RL Zoo's settings (learning
starts at 10,000). Both generators share sb3_curve_files.py (read, merge,
write). On 2026-11-18/19 SB3 reached InvertedPendulum's 950 at 105,625 /
107,585 / 108,679 steps and ended HalfCheetah's 1,000,000 steps at 9,779 /
10,747 / 7,845; the Engine's SAC (cyxwiz-rl-stability-gate --sac, CUDA)
reached 950 at 105,000 / 105,000 / 102,000 and ended HalfCheetah at 9,663 /
8,348 / 11,099.

Each `LRScheduler` also exports/imports a typed, transactional state envelope.
The scheduler tests resume every PyTorch LR sequence from a midpoint and reject
schema, type, configuration, and non-finite state drift without mutating the
active scheduler. Checkpoint v2 can persist that envelope as its reserved
`scheduler_state` payload and verifies the archive hash before import.

The executor lifecycle boundary keeps absolute completed-epoch and
optimizer-update cursors beside that backend envelope, rejects incomplete or
mismatched resume state, and restores an in-memory scheduler snapshot when the
same executor restores its best model. `test_training_scheduler_lifecycle`
checks every scheduler-family binding, exact StepLR continuation through a
hash-verified v2 scheduler payload, validation-only plateau cadence, OneCycleLR
cadence after partial accumulation flushes, trace/metric reconciliation, and
best-checkpoint cursor restoration on strict ArrayFire CPU with no native
fallback. The legacy version 1 best-model checkpoint remains a warm-start
artifact and is not reclassified as an exact persisted training resume.

The optimizer-owning `LRWarmup` wrapper persists its warmup configuration,
step cursor, and complete wrapped optimizer envelope together. Its v2
`scheduler_state` archive includes nested optimizer tensors and rejects wrapper
or optimizer configuration drift before mutation. SGD provides the required
typed learning-rate, step-count, momentum, and velocity state; its native CPU
fallback applies the same momentum equation, and `ZeroGrad()` preserves that
persistent optimizer state because gradients are caller-owned maps.

`test_debug_executor --checkpoint-serialization-only` proves the version 1.0
model-parameter payload contract for every supported Tensor dtype: Float32,
Float64, Int32, Int64, and UInt8. Shape, dtype, and exact payload bytes must
round-trip, and the file must contain exactly the declared payload size.
Unsupported dtype headers and truncated payloads must fail closed
without mutating the active model. Checkpoint reads and writes remain explicit
bounded host I/O; this is serialization evidence, not compute.

`test_training_executor_arrow_parquet --uneven-epoch-metrics-only` runs the
focused full-epoch aggregation contract. It compares `{4, 2}` Train and Dev
metrics against evaluating the same unchanged model over each six-row role as
one batch, and covers classification loss/accuracy plus two-output regression
loss/MAE/RMSE under strict zero-native-fallback execution. Classification also
covers weighted, label-smoothed CrossEntropy with unequal class composition in
the `{4, 2}` batches.

`test_training_executor_arrow_parquet --gradient-accumulation-parity-only`
consumes four generated PyTorch effective-batch fixtures. The mean-reduction
matrix checks an uneven `{3, 2}` microbatch window, weighted and ignored targets,
and a three-microbatch window followed by a forced one-microbatch tail. A
weighted, ignored, label-smoothed sum-reduction case proves that microbatch
gradients add without mean normalization and that the reported epoch loss is
the exact effective-batch sum. Bias parameters are compared at every SGD
boundary, final parameters and optimizer-step counts must match, terminal
lifecycle truth is exact, and the run uses the strict execution policy.

`test_training_executor_arrow_parquet --paused-control-matrix-only` exercises
resume and cancellation while paused across Arrow, Parquet, external
`IBatcher`, and token sequence (`SequenceBatcher`) runs. It proves that paused work
does not advance, resumed work consumes every remaining batch exactly once,
and cancellation cannot release the pause wait into another batch. Arrow,
Parquet, and external tabular cases require strict zero-fallback ArrayFire
execution. Sequence exposes its declared compatibility policy because token
accuracy is not yet a strict-resident metric.

`test_training_executor_dataset_handle` exercises the same production
`TrainingExecutor` control loop on host-built `DatasetBatcher` batchers over a
`DatasetHandle` (training itself no longer reads `DatasetHandle` datasets; the
batcher stays for Run Test). Its barrier-controlled resume case proves
three batches and three optimizer updates occur exactly once; its cancellation
case proves a paused run closes after the first batch without another update.
Both cases commit CPU device 0 through the pending Preferences selection,
repeat exact-route authorization in run preflight, and require certified
`arrayfire_cpu:0` execution with strict zero native fallback. Target-only seams
for unrelated optional preprocessing and annotation services fail loudly if
that out-of-scope behavior is entered.

Run:

```powershell
cmake --build build --config Debug --target test_computation_truth_text_vectorizers -- /m:4 /v:minimal
build\bin\Debug\test_computation_truth_text_vectorizers.exe

cmake --build build --config Release --target test_computation_truth_tfidf_loss -- /m:4 /v:minimal
build\bin\Release\test_computation_truth_tfidf_loss.exe

cmake --build build --config Debug --target test_training_batcher_setup -- /m:4 /v:minimal
build\bin\Debug\test_training_batcher_setup.exe

cmake --build build --config Debug --target cyxwiz-tests -- /m:4 /v:minimal
build\bin\Debug\cyxwiz-tests.exe "[scheduler]"

build\bin\Debug\cyxwiz-tests.exe "[classification_metrics]"

build\bin\Debug\cyxwiz-tests.exe "[tensor_ownership]"

build\bin\Debug\cyxwiz-tests.exe "[tensor_host_access]"

build\bin\Debug\cyxwiz-tests.exe "[tensor_layout]"

build\bin\Debug\cyxwiz-tests.exe "[tensor_shape]"

build\bin\Debug\cyxwiz-tests.exe "[tensor_permute]"

build\bin\Debug\cyxwiz-tests.exe "[tensor_indexing]"

build\bin\Debug\cyxwiz-tests.exe "[tensor_concat]"

build\bin\Debug\cyxwiz-tests.exe "[flatten]"

build\bin\Debug\cyxwiz-tests.exe "[dropout]"

cmake --build build --config Debug --target test_training_executor_arrow_parquet -- /m:4 /v:minimal
build\bin\Debug\test_training_executor_arrow_parquet.exe --uneven-epoch-metrics-only

build\bin\Debug\test_training_executor_arrow_parquet.exe --gradient-accumulation-parity-only

build\bin\Debug\test_training_executor_arrow_parquet.exe --paused-control-matrix-only

cmake --build build --config Debug --target test_training_executor_dataset_handle -- /m:4 /v:minimal
build\bin\Debug\test_training_executor_dataset_handle.exe
```

These checks work when `PyTorch/LibTorch: OFF`: PyTorch is used only to
generate the checked-in fixture, while the C++ test has no LibTorch runtime
dependency. If LibTorch is enabled for other computation-truth tests, keep it
outside the engine runtime boundary.

Latest observed run also exercised `LinearLayer` while ArrayFire GPU was active.

`test_computation_truth_transformer_primitives`

- Verifies embedding, positional encoding, attention, layer norm, encoder, and
  decoder primitive parity.
- Verifies single-block TransformerEncoder and causal TransformerDecoder
  backward parity for input gradients plus representative attention, layer norm,
  and feed-forward parameter gradients against PyTorch-derived fixtures.
- Verifies masked MultiHeadAttention backward parity for input and projection
  gradients against PyTorch-derived fixtures.
- Verifies two-block TransformerEncoder and causal TransformerDecoder stack
  backward parity with layer-indexed gradient checks for both blocks.
- Verifies tiny causal-LM vocabulary logits and loss against PyTorch linear and
  cross-entropy semantics.
- Verifies a tiny transformer token-classification training step using
  token-shaped CrossEntropy mean reduction, ignore_index, label smoothing,
  backward propagation, and SGD loss decrease.
- Verifies BERT-style CLS extraction, sequence-classifier logits, and
  token-classifier logits against PyTorch indexing and linear-head semantics.
- Verifies GPT-style generation candidate probabilities for temperature,
  top-k, top-p, and greedy selection against PyTorch softmax/top-k reference
  behavior, with hard-coded PyTorch-derived constants when LibTorch is not
  enabled.
- Verifies deterministic multinomial replay over the PyTorch-verified
  candidate distribution. CyxWiz does not require its C++ RNG stream to match
  `torch.multinomial` exactly.

Run:

```powershell
cmake --build build --config Debug --target test_computation_truth_transformer_primitives -- /m:4 /v:minimal
build\bin\Debug\test_computation_truth_transformer_primitives.exe

cmake --build build --config Release --target test_computation_truth_transformer_primitives -- /m:4 /v:minimal
$env:PATH = "<local-libtorch>\lib;$env:PATH"
build\bin\Release\test_computation_truth_transformer_primitives.exe
```
