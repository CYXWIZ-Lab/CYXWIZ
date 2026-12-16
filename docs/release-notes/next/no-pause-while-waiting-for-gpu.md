kind: changed
area: training
page: main-window/toolbar.md

A training run that waits for another run's GPU no longer offers **Pause**: it has not started, so the Studio toolbar, the Training Dashboard, the RL Training Dashboard and the Train menu show only **Stop** until the GPU is free. Before, the toolbar showed a greyed-out Pause, and the dashboards and the Train menu offered Pause. A run paused before its wait began still shows **Resume**.
