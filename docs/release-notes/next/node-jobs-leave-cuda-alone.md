kind: fixed
area: server-and-cloud
page: server-and-cloud/server-node/settings.md

**A job on the processor no longer opens the NVIDIA card.** The program that trains a job started CUDA on every NVIDIA card and kept memory there, also when the job trained on the processor and the card was not lent. It no longer sees the card then. A job that trains with OpenCL still opens it: NVIDIA's OpenCL goes by the same switch.
