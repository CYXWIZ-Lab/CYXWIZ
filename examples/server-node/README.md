# Server node quick start example

**Docs:** [Server node quick start](../../docs/server-and-cloud/server-node/quick-start.md).

Small files for lending a machine, training one graph on it from the Engine, and
serving the trained model to your own programs:

| File | What it is |
| --- | --- |
| `server_config.yaml` | A starting config for `cyxwiz-server-daemon` and `cyxwiz-server-gui`: the server address (a placeholder) and the P2P secret file. Every other key keeps its default. |
| `blobs_remote.cyxgraph` | A small classifier a server node can train: Data Input, Data Split (70 / 15 / 15), Data Loader (batches of 32, 20 epochs), Dense (32) and ReLU, Dense (4), Cross Entropy, Adam (learning rate 0.005), Output. |
| `ask_model.py` | Asks the served model about every row of the table and counts the right answers. Python 3, standard library only. |

The graph reads `examples/datasets/metric_blobs.csv`, which is already in
the repository: 480 rows of 8 number columns (`f0` to `f7`) and a `class`
column (0 to 3). The rows are generated blobs, made for the examples (see
[the datasets README](../datasets/README.md)). Nothing to download.

> **Experimental.** A server node accepts some jobs without checking who
> sent them and runs every job with no sandbox. Use it only on machines and
> networks you control. See
> [Security notes](../../docs/server-and-cloud/security.md).

## Why this graph

A remote node trains a graph whose Data Inputs feed the Data Loader
directly. It refuses data preparation steps (for example Normalize, and the
data transform, preprocessing, text and time-series nodes) and extension
nodes (C++ plugin nodes and Python nodes). That is why the starter `examples/cyxgraph/mnist_mlp.cyxgraph`,
which has a Normalize node, is not used here. This graph has none of them.
See [Limits of remote training](../../docs/distributed-training/limits.md#graphs).

The Data Input reads a CSV file. A node trains only from Arrow IPC or
Parquet files, but you do not convert anything: once you apply the Data
Input in the Engine, the Engine sends the loaded table to the node as an
Arrow IPC file.

## Use the config

1. Build the node (`build.bat --server-node` or `./build.sh --server-node`).
2. In the folder that holds the programs, make a `config` folder and
   copy `server_config.yaml` into it. The daemon and its window read
   `./config/server_config.yaml` first.
3. Replace `<central-server-address>` with your server address, in one of
   the forms on [The server address](../../docs/server-and-cloud/server-address.md).
4. Save the P2P secret you got from whoever runs the server side as
   `config/p2p.secret`, readable by your user only.

## Lend the machine without a window

With the daemon running, `cyxwiz-node` does it from a terminal, for example
over SSH:

```bash
./cyxwiz-node check-devices
./cyxwiz-node sign-in
./cyxwiz-node lend cpu
./cyxwiz-node service on
./cyxwiz-node status
```

`check-devices` takes some minutes and is needed once. `sign-in` shows a code:
enter it on the website, on any device, and allow the machine. `service on`
starts the node with the computer from then on; leave it out if you only try it.
[Server node commands](../../docs/server-and-cloud/server-node/commands.md)
explains each of them.

## Use the graph

1. In the Engine, click the graph's button on the Studio bar and choose
   **Load...**. Pick `examples/server-node/blobs_remote.cyxgraph` from your
   clone, so the Data Input finds `examples/datasets/metric_blobs.csv`.
2. Double-click **Metric blobs** and click **Apply**.
3. Press **F7**. The compile report should read **Ready to train**.
4. Optional: press **F5** to train it here first. It takes seconds on a CPU.
5. Train it on the node from **Deploy > Connect to Server...**, as the quick
   start shows.

## Serve the trained model to your own programs

The node on your computer can answer your programs with the model, next to the jobs it
trains for others. No account is needed for this.

1. Train the graph (**F5**), then choose **Deploy > Export Model > CyxWiz package
   (.cyxmodel)**, type `Small classifier` as the **Name** and click **Export**.
2. Choose **Deploy > Deploy to Server Node...**, click **Connect**, then **Deploy**.
3. Ask it:

   ```bash
   cyxwiz-node models
   python examples/server-node/ask_model.py "Small classifier"
   ```

   ```text
   Small classifier: 472 of 480 rows right, in 42.4 ms
   ```

   Your numbers differ: each training starts from other weights, and the time
   depends on what else the computer does.

[Serve your models from a server node](../../docs/server-and-cloud/server-node/serve-models.md)
explains the memory, the restart and what can go wrong.

## What was checked

- The graph loads in the Engine (the headless `--export-code` path loads it
  as 9 nodes and 9 links and writes the matching PyTorch model: two linear
  layers of 32 and 4 units).
- Every node in it passes the rules the Engine and the node use to accept a
  remote job: no data preparation step, no extension node, and a
  `dataset_name` on the Data Input.
- Serving, with the real Engine and a real node on one Windows computer: the Engine
  trained this graph, exported it and deployed it from its window. `ask_model.py` then
  asked the same package, which a script had deployed under the name in the command.
- The config keys, their defaults and the order the programs look for the
  file come from the server node's source.

A full remote job (reserve, ship the data, train, export) was not run for
this example: it needs a server side with a P2P secret, which a docs build
does not have. Report what you see if a step differs.
