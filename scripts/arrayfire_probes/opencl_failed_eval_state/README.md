# OpenCL: one failed evaluation breaks every later one on the thread

A standalone reproducer for an ArrayFire 3.10.0 bug on the OpenCL backend. It depends on ArrayFire
only. Not yet reported upstream; ArrayFire's master branch has the same code (2026-12-10).

## Summary

When a JIT evaluation throws on OpenCL, every later JIT evaluation on the same thread fails with

```
ArrayFire Exception (Internal error:998):
OpenCL Error (-51): Invalid Argument Size when calling clSetKernelArg
In function af::array::eval
```

or crashes the process. Other threads are not affected; the CPU backend is not affected.

```cpp
af::setBackend(AF_BACKEND_OPENCL);
try {
    af::constant(0.0, af::dim4(2000000000000, 7), f32).eval();  // 56 TB: fails at the kernel
} catch (const af::exception&) {}                                // launch (CL error -4)
af::constant(0.0, af::dim4(6), f32).eval();  // throws -51; on another thread it is fine
```

## Cause

`src/backend/opencl/jit.cpp`, `evalNodes`: the `thread_local` containers `nodes`, `full_nodes`,
`full_ids` and `output_ids` are cleared only at the end of the function, after
`enqueueNDRangeKernel`. An exception from building the kernel, from `setArg` or from the launch
skips the clear, so the next evaluation on the thread builds its kernel from the stale nodes too
(pointers to nodes that have been freed): its arguments no longer match the kernel (-51), or a
freed node is read (a crash). A fix upstream would clear them on entry or in a scope guard.

On NVIDIA OpenCL under Windows a buffer is allocated lazily, so an out-of-memory shows at the
kernel launch inside `evalNodes`, which is how a too-large array reaches this path. The same card
evaluates arrays larger than its memory as long as the driver can page them (8.6 GB on a 4 GB GTX
1050 Ti did); 56 TB cannot. A JIT kernel the driver refuses to build would take the same path.

## What CyxWiz does

Ask ArrayFire for nothing that cannot fit: the replay buffer of SAC, TD3 and DQN refuses a buffer
larger than the whole device before it allocates (`cyxwiz-engine/src/core/rl/replay_buffer.cpp`).
There is no way to clear the stale state from outside ArrayFire; a thread that met it has to end.

## Output, ArrayFire 3.10.0, NVIDIA GeForce GTX 1050 Ti (2026-12-10)

```
ArrayFire v3.10.0 (OpenCL, 64-bit Windows, build 492718b5a)
[0] NVIDIA: NVIDIA GeForce GTX 1050 Ti, 4095 MB
a small constant                               ok
a constant larger than the device              threw: ArrayFire Exception (Device out of memory:101):
OpenCL Error (-4): Memory Object Allocation Failure when calling clEnqueueNDRangeKernel
[another thread] a small constant              ok
[this thread] a small constant                 threw: ArrayFire Exception (Internal error:998):
OpenCL Error (-51): Invalid Argument Size when calling clSetKernelArg
[this thread] a small constant again           threw: ArrayFire Exception (Internal error:998):
OpenCL Error (-51): Invalid Argument Size when calling clSetKernelArg
WRONG: this thread no longer evaluates after one failed evaluation
```

On the CPU backend every line after the failure is ok.

## Build and run

```
cmake -S . -B build -DArrayFire_DIR=<ArrayFire>/cmake
cmake --build build --config Release
build/Release/opencl_failed_eval_state_probe opencl [rows] [cols]
```

Exit code 0: every evaluation after the failure ran; 1: the bug; 2: the probe could not show it
(for example the large array fitted).
