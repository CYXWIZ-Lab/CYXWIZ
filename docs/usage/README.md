# CyxWiz Engine user guide

How to use the Engine, one page per feature. Each page describes what the
current build does; limits are stated on the page.

To write your own nodes in Python or C++, see
[Extending CyxWiz](../sdk/index.md).

## Getting around

| Page | What it covers |
| --- | --- |
| [Menus](../main-window/menus.md) | File to Help, the project and your account at the top right |
| [The Studio bar](../main-window/toolbar.md) | The bar at the top of the canvas |
| [The Studio Debugger](../user-guide/training/studio-debugger.md) | Local Debug, layer capture and the layer views |
| [Layouts and docking](../main-window/layouts-and-docking.md) | Arranging panels, moving the big windows out of the main window |
| [Preferences](preferences.md) | How the Engine starts (start page or the last project), recent projects kept, asking before closing |
| [Add-ons](../install/add-ons.md) | Optional features such as Simulation (MuJoCo): install, update and uninstall from the installer or the Engine |
| [Theme Editor](../main-window/theme-editor.md) | Every colour the Engine draws, the accent, saving your own theme, and the node icon pack |
| [Asset Browser](../main-window/asset-browser.md) | The project's folders and files, previews, new files |
| [Properties](../main-window/properties.md) | The Properties panel for the selected node |
| [Console and logs](../main-window/console.md) | Logs, the Python REPL and commands |
| [Where the Engine keeps your files](../reference/user-files.md) | Settings, layout, logs and caches per platform; the Engine's own folder is never written |

## Building a graph

| Page | What it covers |
| --- | --- |
| [Find and add nodes](../user-guide/graph-editor/find-and-add-nodes.md) | Every way to add a node: the Nodes panel, search, the right-click menu |
| [Nodes panel](../main-window/nodes-panel.md) | The Nodes panel in detail |
| [The canvas](../user-guide/graph-editor/canvas.md) | Pan, zoom, select, undo |
| [Connect nodes](../user-guide/graph-editor/connect-nodes.md) | Pins, what connects, refused links |
| [Set node properties](../user-guide/graph-editor/node-properties.md) | The Properties panel and node dialogs |
| [Compile and run](../user-guide/graph-editor/compile-and-run.md) | Compile, the compile report, run modes, what Train does first |
| [Node dialogs](../main-window/node-dialogs.md) | Configuring a node in its dialog |
| [Pattern Browser](../main-window/pattern-browser.md) | Ready-made full graphs and blocks, what data each expects, the ones not usable yet |
| [Branched graphs](../user-guide/graph-editor/branched-graphs.md) | Split and merge inside a model |
| [Groups, frames and names](../user-guide/graph-editor/groups-frames-and-names.md) | Grouping and naming nodes, frames, copy and paste, renaming |
| [Your own nodes](extension_nodes.md) | Python node bundles and C++ plugins in the Engine: install, approve, use |
| [Graph simulation](../user-guide/simulation/graph-simulation.md) | Run Sim, the Simulation menu and the Simulation Monitor |
| [Environments for reinforcement learning](rl_environments.md) | Plugin environments (MuJoCo tasks), their settings, and `pycyxwiz.rl` for Gymnasium and Stable-Baselines3 |
| [Training a policy (PPO, SAC, TD3 and DQN)](rl_training.md) | The RL graph (Environment, layers, Policy / Value Head, PPO, SAC, TD3 or DQN), its settings, Train and the RL Training Dashboard |
| [The MuJoCo Viewport](mujoco_viewport.md) | The 3D view: run a model, cameras (follow a body, the model's cameras), View options, live numbers, screenshots and recordings, the Stress panel, Inspect (bodies, joints, controls, keyframes, physics), the timeline and plots |
| [MuJoCo models](mujoco_models.md) | The Environment Library; downloads shared by every project and pinned to a version; a project names its models so another PC downloads the same one; Copy into the project; Import from URL |
| [Train, play and export a policy](rl_walkthrough.md) | Step by step: CartPole, InvertedPendulum and HalfCheetah from Studio, playing and saving the policy, export, and what a real robot needs |

## Data

| Page | What it covers |
| --- | --- |
| [Where the tools get their data](../user-guide/data-studio/overview.md) | The Data Input node as the one way in |
| [Data Studio](../user-guide/data-studio/index.md) | Bring in, explore, prepare, validate and write a dataset: every Data Studio page |
| [Loaded data](../concepts/loaded-data.md) | What the Engine holds in memory and when it lets go |
| [Data bigger than memory](../concepts/data-bigger-than-memory.md) | Tables on disk and the data budget |
| [Table Viewer](../main-window/table-viewer.md) | Sorting, filtering and formatting a table |
| [SQL steps and the SQL Workbench](../user-guide/data-studio/sql-workbench.md) | SQL steps and guided steps |
| [Scaling and transforms](../reference/nodes/categories/preprocessing.md#scaling-and-transforms) | Scaling and shape changes as graph steps |
| [Image transforms](../reference/nodes/categories/preprocessing.md#image-transforms) | Image nodes between the Data Input and the model |
| [Quality Analyzer](../user-guide/data-studio/quality-analyzer.md) | Leaving poor images out of training |
| [Splitting images and audio](../user-guide/data-studio/split-images-and-audio.md) | Train, validation and test parts of an image or audio dataset |
| [Text vectorizers](../reference/nodes/categories/text.md#text-vectorizers) | TF-IDF and count vectorizers |
| [Word embeddings](word_embeddings.md) | word2vec, GloVe and fastText vectors |

## Exploring and analysing

| Page | What it covers |
| --- | --- |
| [Statistics](../user-guide/data-studio/statistics.md) | Hypothesis tests and regression |
| [Clustering](../user-guide/data-studio/clustering.md) | Explore > Groups and the clustering nodes |
| [Dimensionality reduction](../user-guide/data-studio/dimensionality-reduction.md) | Explore > Projection, PCA, t-SNE, UMAP |
| [Time series](../user-guide/data-studio/time-series.md) | Explore > Series and Forecast, and the time series nodes |
| [Signal processing](../user-guide/data-studio/signal-processing.md) | Explore > Signal: spectrum, spectrogram, filters, wavelets |
| [Text](../user-guide/data-studio/text.md) | Explore > Text: words, TF-IDF terms, VADER sentiment, tokens, word vectors and the word map |
| [Linear algebra](../main-window/linear-algebra.md) | Tools > Linear Algebra (matrices typed, pasted or from tables; into the graph), the PCA, Truncated SVD, Whitening, Linear Solve and Linear Projection nodes |
| [Plugin Manager](../main-window/plugin-manager.md) | Every plugin and Python node bundle: its state and why, where it comes from (signed add-on or developer plugin), Start / Disable / Enable, Load when the Engine starts, its permissions and your answers, Install, Unload; an add-on the Engine refused, with Repair |
| [Interactive Tutorials](../main-window/interactive-tutorials.md) | Help > Interactive Tutorials: the three tutorials, Resume, Reset progress, the step card beside its window |
| [Background Tasks](../main-window/background-tasks.md) | The work running off the screen (loads, profiles, caches, training launches), the finished tasks and the last training run in one line; Cancel all |
| [Monitoring and diagnostics](../main-window/monitor.md) | Tools > Monitoring: the Monitor window (system, the Engine's memory over time, loaded data, frame times), Clear Caches, Free Unused Memory; Tools > Diagnostics: the frame-rate and Python command logs, the frame overlay |
| [Utilities](../main-window/utilities.md) | Tools > Utilities: calculator, exact unit conversion, seeded random values and UUIDs, hashes of text and files, JSON check and tree, regex with multiline and replace |
| [Optimization and calculus](../main-window/optimization-and-calculus.md) | Tools > Optimization and Calculus (optimizer paths, linear and quadratic programs, integrals, derivatives, curvature), the Portfolio Weights node |
| [Feature Importance](../user-guide/evaluation/feature-importance.md) | Which columns matter to a model |
| [Hyperparameter Search](../user-guide/training/hyperparameter-search.md) | Train the graph with different property values and keep the best |
| [Neural Architecture Search](../user-guide/training/neural-architecture-search.md) | Score the model, change its layers, search, train the best versions, put one on the canvas |
| [Analysis demo graph](../tutorials/analysis-demo-graph.md) | Analysis nodes working together on one dataset |
| [Plotting](../user-guide/evaluation/plotting.md) | Plots, the Plot node and Python plotting |
| [Decision boundary walk-through](decision_boundary.md) | The example graph step by step: where a classifier's decision changes, the wrong test rows, a five-feature slice and the PCA map |
| [Dashboard node](../reference/nodes/categories/visualization.md) | A summary and grid of the data at a point in the graph |

## Models and layers

| Page | What it covers |
| --- | --- |
| [Classic ML models](../reference/nodes/categories/analytics.md#classic-models) | Naive Bayes, KNN, logistic regression, SVM |
| [Convolutional layers](../reference/nodes/categories/ml-layers.md#convolutional-networks) | Training image graphs as CNNs |
| [Starting from published weights](../user-guide/training/start-from-pretrained-weights.md) | Training from a PyTorch or safetensors weight file |
| [Image classifier: a ResNet from scratch](../tutorials/image-classifier-resnet.md) | The cats vs dogs ResNet example, from data to a test score |
| [Conv3D](../reference/nodes/ml-layers/conv3d.md) | Convolution over volumes |
| [Cross Attention](../reference/nodes/attention/cross-attention.md) | One sequence attending to another |
| [Linear Attention](../reference/nodes/attention/linear-attention.md) | Self-attention with linear cost |
| [Regularization nodes](../reference/nodes/categories/regularization.md) | Penalties on the model's parameters |
| [Learning-rate schedulers](../reference/nodes/categories/training.md#learning-rate-schedulers) | Changing the learning rate during training |
| [Gradient clipping](../reference/nodes/categories/training.md#gradient-clipping) | Limiting how far one step can move the weights (as PyTorch's clip_grad_norm_) |
| [Metric learning](../user-guide/training/metric-learning.md) | Pairs and triplets |
| [Sentiment text classification](../tutorials/sentiment-text-classification.md) | The example text classification graphs |

## Training, testing and results

| Page | What it covers |
| --- | --- |
| [Training](../user-guide/training/index.md) | Every training page |
| [Train a model and watch it](../user-guide/training/train-and-watch.md) | Train, pause, resume and stop; what the Training Dashboard shows while it runs |
| [Checkpoints and early stopping](../user-guide/training/checkpoints-and-early-stopping.md) | Where checkpoints go, best and last, early stopping, resume |
| [How fine-tuning works](../user-guide/training/fine-tuning.md) | What a run can start from, how much to train, memory, common problems |
| [Import a published language model](../user-guide/training/import-a-published-language-model.md) | A downloaded language model as one `.cyxmodel`, to chat with or fine-tune; which models work |
| [Use a published model's tokenizer](../user-guide/training/use-a-published-tokenizer.md) | A downloaded language model's `tokenizer.json` in the Text Tokenizer, special tokens, Python |
| [Losses and optimizers](../user-guide/training/losses-and-optimizers.md) | The loss and optimizer nodes, Optimizer Settings, class imbalance |
| [Normalize from the training rows](../user-guide/training/normalize-from-the-training-rows.md) | Normalize's mean and std measured on the training part at the start of every run, kept with the model; Run Test reuses them |
| [Evaluation](../user-guide/evaluation/index.md) | Every testing, results and explanation page |
| [The Training Dashboard](../main-window/training-dashboard.md) | The run's state, where it ran and on what data, how it ended, the active model and held-out test, Run details, the cards |
| [Testing a trained model](../user-guide/evaluation/test-a-trained-model.md) | Running a test on the test split; Results > Test: errors, threshold, calibration, a decision kept with the model |
| [Seeds and reproducibility](../concepts/seeds-and-reproducibility.md) | What each seed draws; the same draws on every operating system and device |
| [The Model window](../main-window/model-window.md) | Tools > Model: summary (parameters, multiply-adds, memory), learning-rate range test, Grad-CAM / saliency / Integrated Gradients, training health, projector |
| [Generation previews](../user-guide/training/generation-previews.md) | Prompting a language model while it trains |
| [Language model generation](../user-guide/evaluation/language-model-generation.md) | Using a trained language model in the Engine |
| [Fine-tuning language models](../user-guide/training/fine-tune-language-models.md) | Fine-tuning on prompt/answer examples |
| [Export a trained model](../user-guide/deployment/export-a-model.md) | Export Model, the formats it writes, opening a model file |
| [Run a table model without the Engine](../user-guide/deployment/run-a-table-model-without-the-engine.md) | `--export-package`: a graph of data steps and the models they fit (Cox, trees, a blend) as a folder that scores new rows with Python |
| [Training on other machines](../distributed-training/index.md) | Remote training: what it is, its limits (experimental) |
| [Run a remote job](../distributed-training/run-a-remote-job.md) | Deploy > Connect to Server: reserving a server node and training on it |
| [Train from a CyxCloud dataset](../distributed-training/cloud-datasets.md) | A Data Input on a file in CyxCloud, streamed by the node |
| [Servers and CyxCloud](../server-and-cloud/index.md) | The server address, server nodes, CyxCloud, ports and security notes |

## Scripting

| Page | What it covers |
| --- | --- |
| [Script with Python](../user-guide/scripting/index.md) | The scripting section: Script Editor, notebooks, Python console, Variable Explorer |
| [Write and run scripts](../user-guide/scripting/script-editor.md) | New scripts, run, run a selection or a section, save, completion |
| [Debug a script](../user-guide/scripting/debug-a-script.md) | Breakpoints, stepping, watches, call stack |
| [Notebooks](../user-guide/scripting/notebooks.md) | Jupyter and .cyx notebooks as cells |
| [The .cyx document format](../user-guide/scripting/cyx-documents.md) | Cell markers and what the Engine writes |
| [Use the Python console](../user-guide/scripting/python-console.md) | The Console's Python REPL session |
| [The Variable Explorer](../user-guide/scripting/variable-explorer.md) | Values of the Python session and of each notebook |
| [Python and project environments](../user-guide/scripting/python-environment.md) | Which Python runs, project environments, installing packages |
| [Startup scripts](../user-guide/scripting/startup-scripts.md) | Code that runs at the start of every Python session |
| [Script templates](../user-guide/scripting/script-templates.md) | Starter scripts in scripts/templates |
| [Writing a module in Python](../sdk/guides/python-modules.md) | pycyxwiz modules, training from a script, gradient check |
| [Reward terms in Python](../sdk/guides/reward-terms.md) | Rewarding a policy with your own Python code |
| [Observation terms in Python](../sdk/guides/observation-terms.md) | Giving a policy more to see with your own Python code |
| [Ending terms in Python](../sdk/guides/ending-terms.md) | Ending an episode with your own Python code |
| [Python nodes](../sdk/guides/python-nodes.md) | Turning a Python module into a node for the canvas |
