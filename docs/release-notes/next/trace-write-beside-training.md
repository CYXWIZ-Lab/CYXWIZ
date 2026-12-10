kind: changed
area: training
page: user-guide/training/studio-debugger.md

The training trace's routine write no longer pauses training. Every **Write every N events** events (1,000 by default) the Engine rewrote the whole trace file on the training thread, and a step waited for it: 30 to 100 ms each time on a small run, more on a busy PC. The write is now made by a writer of its own beside training, from a copy of the trace; when a write is still running, a newer copy replaces the one waiting, so writes never queue up. Warnings, failures, checkpoints and the run's start and end are still on disk before training goes on, and an older copy never replaces them. The file is still replaced in one step, so a crash leaves the last complete trace. On small Dense networks the slowest step of a run went from 34-81 ms to under 9 ms on the CPU and on a GTX 1050 Ti, and on the CPU the mean step time came down to the median, with the same losses.
