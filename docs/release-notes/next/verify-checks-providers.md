kind: added
area: training
page: usage/gpu_providers.md

Verify (Preferences > Devices) now also checks the GPU providers on a GPU device, in the same process, after every operation of the device has passed: each provider the Engine expects there must pass the exact device probe, take its reference request, run a small sample through the code a run uses, and agree with ArrayFire's CPU backend. The results (verified, failed with the step and why, timed out, crashed, absent with its reason, not checked) are saved with the device's verification evidence, with the provider module's file, version, ABI and SHA-256. A provider check that fails, hangs or crashes leaves the device verified, and a GPU pack install is neither refused nor rolled back for it. In this version the results are recorded only; runs do not use them yet. Evidence saved by an earlier Engine loads unchanged.
