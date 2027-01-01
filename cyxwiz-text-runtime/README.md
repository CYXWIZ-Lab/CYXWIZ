# Text runtime module

Computes a language model's scores for the next token from two things: a **text
plan**, which is a flat list of simple operations written as text, and the model's
weights. It keeps the keys and values of the text it has read, so that a further
token costs one token's work.

The module is a library of its own that a program loads by name at run time. It
computes on the processor with a private copy of [ggml](https://github.com/ggml-org/ggml),
linked inside. A plan says everything in numbers, so the module knows no kind of
model by name.

## Files

| Path | What it is |
| --- | --- |
| `include/cyxwiz_text_runtime.h` | The C interface, the only thing a program sees |
| `src/exports.cpp` | The interface's functions: statuses and words, no exception gets past it |
| `src/plan.*` | Reads and checks a plan; the text's grammar is written there |
| `src/program.*` | What the scores need of a plan, and every size that must fit |
| `src/graph.*` | Each operation as calls of ggml, and where each number lies in memory |
| `src/inputs.*` | What is worked out for a part before it is computed: angles, masks |
| `src/runtime.*` | Weights, the text held, reading in parts |
| `src/processor.*`, `src/level.*` | Which processor a file is for, and whether this is one |
| `src/device.*`, `src/log.*`, `src/memory.*`, `src/words.*` | This computer, messages, memory, text |
| `ggml/`, `cmake/` | The nested build of ggml, the pin and its checks |
| `tests/`, `tests/fixtures/` | The module's tests and its fixed cases |
| `bench/` | Measures how fast a prompt is read and tokens are written |

## One file for each processor level

A build gives one file for each level, with ggml compiled for it:

| File | Rank | Processor |
| --- | --- | --- |
| `cyxwiz-text-runtime-cpu-x64` | 1 | any 64-bit x86 processor |
| `cyxwiz-text-runtime-cpu-haswell` | 2 | with AVX2, FMA, F16C and BMI2 |
| `cyxwiz-text-runtime-cpu-skylakex` | 3 | with AVX-512 (F, CD, BW, DQ, VL) as well |

A program loads the files it finds, asks each `cyxwiz_text_runtime_info_get`, and
takes the usable one of the highest rank. That function and
`cyxwiz_text_runtime_abi` run on every processor; on one that a file is not for,
all its other functions refuse and say what the processor lacks. On other kinds of
processors the build gives one file, `cyxwiz-text-runtime-cpu-base`; that one is
not tested yet.

The `x64` file is for processors that can run nothing else. It reads a prompt
many times slower.

## Build and test

CMake 3.21 or newer, a C++17 compiler and, for the quickest build, Ninja. Nothing
else: no package manager and nothing of the Engine.

```sh
cmake -S cyxwiz-text-runtime -B build-text-runtime -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-text-runtime --config Release --parallel 4
ctest --test-dir build-text-runtime -C Release --output-on-failure
```

ggml is downloaded when the build is configured. The module files, the tests and
the benchmark end up in `build-text-runtime/bin`. Inside a larger project
(`add_subdirectory`) the module files go to `CMAKE_RUNTIME_OUTPUT_DIRECTORY`, and
the target `cyxwiz-text-runtime` builds them all.

| Option | Default | Meaning |
| --- | --- | --- |
| `CYXWIZ_GGML_SOURCE_DIR` | empty | A folder that already holds the pinned ggml's source; nothing is downloaded |
| `CYXWIZ_GGML_ARCHIVE_URL` | empty | Another address of the pinned archive, such as `file:///...` |
| `CYXWIZ_TEXT_RUNTIME_GGML_JOBS` | 2 | Compile jobs at a time while ggml is built |
| `CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECK` | off | Everything built with the compiler's address checker |
| `CYXWIZ_TEXT_RUNTIME_OPENMP` | off | OpenMP's threads instead of ggml's own. A file built so stays loaded until the program ends, once it has made a runtime |
| `CYXWIZ_TEXT_RUNTIME_BUILD_TESTS`, `CYXWIZ_TEXT_RUNTIME_BUILD_BENCH` | on when built by itself | The tests; the benchmark |

One test program runs twice for each file: `cyxwiz-text-runtime-tests haswell` tests
everything, and `cyxwiz-text-runtime-tests haswell --one-by-one` compares the scores
once more with ggml's joined operations off. It fails when `tests/fixtures` holds no
case. What a run could not test on its computer stands in its last line, after `NOT
TESTED HERE`.

A nested build of ggml is one job of the outer build, and has the jobs of
`CYXWIZ_TEXT_RUNTIME_GGML_JOBS` for itself. With `--parallel N` at most N - 1 jobs run
beside those.

A project that sets no build type gets the module's own code compiled without one, and
ggml as Release.

### Not tested

- The `base` file, on any other kind of processor.
- On macOS, and on a Linux whose C library is not glibc: what the module and ggml take
  from the system in `cyxwiz_text_runtime_next` (counted there only with the address
  checker on), what happens when the system gives no memory, and the words that are
  written when ggml ends the program. These are tested on Windows and on Linux with glibc.
- What happens with the address checker on when the system gives no memory. The build
  without it tests that.
- A system that starts no more threads. ggml ends the program then.

The benchmark makes up the weights, so it needs only a plan, or makes a plan too:

```sh
cyxwiz-text-runtime-bench --module haswell --plan model.plan --prompt 512 --write 64 --threads 6
cyxwiz-text-runtime-bench --module haswell --make 12 768 32000
```

## The pinned ggml

`cmake/ggml_pin.cmake` names one release: its archive, the archive's SHA-256, and
the version and a hash of the source files that are compiled. An archive or a
source folder that does not match stops the build. To move the pin:

1. Put the new release's address, tag, commit, version and archive SHA-256 there.
2. Configure once. The message about the source files' hash tells the new one; put
   it there too.
3. Read what changed in ggml's processor code for the operations that `src/graph.cpp`
   uses. Its comments say where ggml's own operation is not used, and why. Look for
   counts held in 32 bits, and for operations that are joined into one
   (`ggml_cpu_try_fuse_ops`): the comment at `WritesOver` says what the arrangement of
   memory needs of them.
4. Run all tests, also with the address checker on.

ggml is under the MIT licence. Its `LICENSE` file goes wherever the module files go.

## Rules of this folder

- No header of the Engine, its backend or its array library is included here, and
  no header of ggml anywhere else.
- A module file shows only the functions of the C interface. Nothing of ggml is
  exported.
- What runs before a file is known to be usable is compiled without the level's
  processor flags and calls nothing shared with ggml: `src/processor.cpp` and the
  first lines of each function in `src/exports.cpp`.
- ggml ends the whole program when it is given something it does not expect. So
  every count and size is checked before ggml sees it, and a plan that cannot be
  computed exactly as it says is refused with the operation and the reason.
- ggml counts in 32 bits in many places, and in some does part of the work without a
  word when a count does not fit. `CheckCounts` in `src/program.cpp` keeps every count
  below that. Sizes that grow with a plan are added up with `Together`, never with `+=`
  alone.
- ggml also ends the program when it gets no thread, or not the few bytes it asks for.
  That cannot be checked beforehand. Its last words go to the log, or to the standard
  error output when no log is set.
- A plan's arithmetic is that of the comments in `src/plan.h`. A new operation needs
  its plain form in `tests/plain_runtime.cpp`, which the tests compare against.
