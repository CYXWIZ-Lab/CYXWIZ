kind: fixed
area: engine
page: user-guide/training/train-and-watch.md

**On macOS the Engine keeps its speed while its window is covered or minimised.** macOS slows down an application whose window is covered (App Nap). While other programs kept the computer busy, a training batch could take over three times as long, and a model served from the Engine answered at less than half its speed. The Engine now tells macOS while a training run, another task or the model server is active, so covering or minimising its window no longer slows them. The computer also does not go to sleep on its own while a run or a task is active; a model server alone does not keep it awake.
