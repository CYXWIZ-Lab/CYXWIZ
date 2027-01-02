# Text runtime module

Computes a language model's scores for the next token from two things: a **text
plan**, which is a flat list of simple operations written as text, and the model's
weights. It keeps the keys and values of the text it has read, so that a further
token costs one token's work.

The module is a library of its own that a program loads by name at run time. It
computes on the processor, or on a graphics card through Vulkan, with a private copy
of [ggml](https://github.com/ggml-org/ggml), linked inside. A plan says everything in
numbers, so the module knows no kind of model by name.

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
| `src/hardware.h` | Where the numbers lie and what computes them: the one place in which the files differ |
| `src/hardware_cpu.cpp` | The computer's memory and ggml's processor code |
| `src/vulkan/` | A graphics card's memory and ggml's Vulkan code, and which card is which |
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

## The file for graphics cards

`cyxwiz-text-runtime-vulkan` computes on any graphics card with a Vulkan 1.2 driver,
one of its own or built into the processor. It has the same functions and takes the
same plans and weights. A program that finds it loads it, asks
`cyxwiz_text_runtime_device_count`, and names one of the cards in `options.device`.
`cyxwiz_text_runtime_info_get` does not touch the driver. Where the system has no
Vulkan loader the file cannot be loaded; where there is no card, it lists none.

- Everything is computed in 32-bit floats on every card, and the scores are held to the
  same limit as the processor's. The module sets three of ggml's environment variables
  for its program to see to that.
- The whole model lies in the card's memory. A model that needs more than is free is
  refused with both numbers before anything is taken.
- The card's driver builds its programs the first time they run, and ggml takes memory of
  the card beside the model for some parts. So `cyxwiz_text_runtime_ready` computes
  made-up tokens: one token, a short part, the longest one and those that take the most;
  the last two go through the model only until each kind of operation has come once. After
  it no text takes more of the card's memory, and the sizes that were told hold all of it.
  The log says how long the jobs took. Both drivers tested keep what they built on the
  disk, so only the first model on a computer waits long, for ten seconds or more. Parts of
  2 to 64 tokens have programs of their own, built when such a part first comes.
- After an error of the driver the file refuses every call until the program is started
  again: ggml has no way to go on. The words say so. A card that has no memory left for a
  model, or for what ggml takes to compute it, is no such error: the call fails with the
  numbers, and the next one is tried. But where the driver has no memory for a job it was
  given, for a program it builds or for the zeros of a new text, ggml is left half way, and
  the file is closed as after any other error.
- Two such failures leave something taken until the program ends: a few small things of
  ggml's, when what it computes a runtime's jobs with cannot be made; and all the memory of
  a buffer that the driver gave and then could not bind or map.
- When the driver fails while ggml opens a card, before the first model on it, the words say
  so as after any error. But a program this happened to crashes as it exits, after its own
  work: ggml then destroys a card that it never finished opening.
- Several runtimes can use one card at once. Only one of them at a time gives ggml a job that
  may need a program of the card's built: when a build failed for one, another that wants the
  same program would wait for it without end. So while the driver builds the programs of a new
  model, which takes seconds the first time, a text that is being written on the same card
  may wait too, where its next 64 positions begin.
- A card whose groups of work share less than 16.25 KB is listed and refused: ggml cannot
  open it. A model with a table of more bytes than the card takes as one, never more than
  4 GB, is refused on that card.
- An attention is computed in one piece where its head width divides by 8 and fits the
  memory that one group of the card's work shares; else step by step, which is slower.

## Build and test

CMake 3.21 or newer, a C++17 compiler and, for the quickest build, Ninja. Nothing
else for the processor: no package manager and nothing of the Engine.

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
| `CYXWIZ_TEXT_RUNTIME_VULKAN` | `AUTO` | The file for graphics cards: `AUTO` builds it when its tools are found and says what was missing when not, `ON` stops without them, `OFF` leaves it out |
| `CYXWIZ_VULKAN_SDK` | empty | The folder of a Vulkan SDK, for this build only. Empty: the one the system knows |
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

### The Vulkan part

It needs Vulkan's headers (1.3.275 or newer), its loader library, the shader compiler
`glslc` and the SPIR-V headers' CMake package. The Vulkan SDK has all four:

```sh
cmake -S cyxwiz-text-runtime -B build-text-runtime -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCYXWIZ_TEXT_RUNTIME_VULKAN=ON -DCYXWIZ_VULKAN_SDK=/path/to/VulkanSDK/1.4.370.0
```

It is built once, whatever the processor levels, and takes long: half an hour with two
jobs, measured on a processor of 2018 that other programs kept busy too. It adds about
360 MB to the build folder, and the module file is 49 MB, nearly all of it programs for
the cards.

ggml's shader generator starts up to 16 compilers at once, whatever number of jobs it is
given. So this nested build is held to as many processors as it has jobs
(`cmake/on_few_processors.ps1` and `.sh`). Where that does not work, on macOS and on a Linux
without util-linux's `taskset`, the Vulkan part is left out.

`cyxwiz-text-runtime-tests vulkan` tests every graphics card of the computer, one after the
other, and `--device 1` only that one. Where there is no card it prints `SKIPPED` with the
reason and ends with 77, which ctest shows as skipped. As part of the whole project it also
does that unless the project's test device switch (`CYXWIZ_TEST_ARRAYFIRE_BACKEND`) names a
card. Both tests have the label `gpu` and share its lock. `--only 'card memory'` runs one
test, named as in the lines the program prints.

It asks each driver how much of the card's memory the program has, so nothing else that
uses the card changes the numbers; but the largest test model needs 100 MB of it free. The
first run on a computer takes longer: the drivers keep what they built for the next.

### Not tested

- The `base` file, on any other kind of processor.
- On macOS, and on a Linux whose C library is not glibc: what the module and ggml take
  from the system in `cyxwiz_text_runtime_next` (counted there only with the address
  checker on), what happens when the system gives no memory, and the words that are
  written when ggml ends the program. These are tested on Windows and on Linux with glibc.
- What happens with the address checker on when the system gives no memory. The build
  without it tests that.
- A system that starts no more threads. ggml ends the program then.
- The file for graphics cards on Linux, and on other cards than one of NVIDIA's with its own
  memory and one of Intel's built in, both on Windows. Vulkan headers other than 1.4.370.
- What happens when a card's driver really fails while it computes, or has no memory left. On
  Windows the tests stand between the file and Vulkan (`tests/driver.h`) and answer as such a
  driver would; elsewhere only an error of ggml's at the start of Vulkan is tried.
- Tables of 4 GB and more, and heads too wide for one piece that are computed in one all the
  same: the rules that refuse them are tested, not what would happen without them.

The benchmark makes up the weights, so it needs only a plan, or makes a plan too:

```sh
cyxwiz-text-runtime-bench --module haswell --plan model.plan --prompt 512 --write 64 --threads 6
cyxwiz-text-runtime-bench --module haswell --make 12 768 32000
cyxwiz-text-runtime-bench --module vulkan --device 0 --make 12 768 32000
```

It also prints the device's name, and the memory that was told beforehand and is held.

## The pinned ggml

`cmake/ggml_pin.cmake` names one release: its archive, the archive's SHA-256, and
the version and a hash of the source files that are compiled. An archive or a
source folder that does not match stops the build. To move the pin:

1. Put the new release's address, tag, commit, version and archive SHA-256 there.
2. Configure once. The message about the source files' hash tells the new one; put
   it there too.
3. Read what changed in ggml's processor code, and in its Vulkan code, for the
   operations that `src/graph.cpp` uses. Its comments say where ggml's own operation is
   not used, and why. Look for counts held in 32 bits, and for operations that are joined
   into one (`ggml_cpu_try_fuse_ops`): the comment at `WritesOver` says what the
   arrangement of memory needs of them.
4. Look again at what `src/vulkan/hardware_vulkan.cpp` takes from reading ggml's Vulkan
   code: the constants at its top, `WhyNot` and `OnlyNoMemory`, and the three variables of
   `KeepFloats32Bits`. And at all of `src/vulkan/library_rules.cpp`: it works out again what
   ggml works out for itself, and names each function it follows.
5. Run all tests, also with the address checker on, and on a graphics card.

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
