kind: changed
area: training
page: concepts/gpu-providers.md

The OpenCL provider (`cyxwiz.opencl-cell`, experimental) runs the reinforcement learning Adam step on an OpenCL GPU, device-resident: every tensor of an update, with the gradient-norm clip, in one launch for the norm and one update launch for each eight tensors, in place of the clip and each optimizer's step tensor by tensor on ArrayFire. It takes plain Adam with the same settings for every tensor, up to 32 tensors, as the NVIDIA provider does, and refuses with the same messages. Measured on a GTX 1050 Ti through OpenCL with PPO's clip of 0.5: 0.92-0.97 ms against 6.1-6.3 ms on ArrayFire for CartPole's 12 tensors, and 0.90-0.98 ms against 6.4-6.7 ms for two 17-256-256-6 networks. PPO, SAC, TD3 and DQN on an OpenCL GPU use it. The RL Training Dashboard's **Computes as** row reads "Adam: cyxwiz.opencl-cell", Verify checks the step on an OpenCL GPU, and "What runs on my hardware" lists it for the OpenCL provider.
