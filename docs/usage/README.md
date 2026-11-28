# CyxWiz Engine user guide

How to use the Engine, one page per feature. Each page describes what the
current build does; limits are stated on the page.

To write your own nodes in Python or C++, see
[Extending CyxWiz](../extending/README.md).

## Getting around

| Page | What it covers |
| --- | --- |
| [The menu bar](menu_bar.md) | File to Help, the project and your account at the top right |
| [The CyxWiz Studio bar](studio_toolbar.md) | The bar at the top of the canvas |
| [Windows of their own](windows.md) | Moving the big windows out of the main window |
| [Preferences](preferences.md) | How the Engine starts (start page or the last project), recent projects kept, asking before closing |
| [Add-ons](addons.md) | Optional features such as Simulation (MuJoCo): install, update and uninstall from the installer or the Engine |
| [Theme Editor](theme_editor.md) | Every colour the Engine draws, the accent, and saving your own theme |
| [Asset Browser](asset_browser.md) | The project's folders and files, previews, new files |
| [Properties](properties.md) | The Properties panel for the selected node |
| [Console and logs](console_logs.md) | Logs, the Python REPL and commands |
| [Where the Engine keeps your files](user_files.md) | Settings, layout, logs and caches per platform; the Engine's own folder is never written |

## Building a graph

| Page | What it covers |
| --- | --- |
| [Adding nodes](node_palette.md) | The Nodes panel, search and the right-click menu |
| [Node dialogs](node_dialogs.md) | Configuring a node in its dialog |
| [Patterns](patterns.md) | Ready-made full graphs and blocks, what data each expects, the ones not usable yet |
| [Branched graphs](branched_graphs.md) | Split and merge inside a model |
| [Groups, frames and names](canvas_groups_frames.md) | Grouping and naming nodes, frames, copy and paste, renaming |
| [Your own nodes](extension_nodes.md) | Python node bundles and C++ plugins in the Engine: install, approve, use |
| [Graph simulation](graph_simulation.md) | Run Sim, the Simulation menu and the Simulation Monitor |
| [Environments for reinforcement learning](rl_environments.md) | Plugin environments (MuJoCo tasks), their settings, and `pycyxwiz.rl` for Gymnasium and Stable-Baselines3 |
| [Training a policy (PPO)](rl_training.md) | The RL graph (Environment, layers, Policy / Value Head, PPO), its settings, Train and the RL Training Dashboard |
| [The MuJoCo Viewport](mujoco_viewport.md) | The 3D view: run a model, cameras (follow a body, the model's cameras), View options, live numbers, screenshots and recordings, the Stress panel, Inspect (bodies, joints, controls, keyframes, physics), the timeline and plots |
| [MuJoCo models](mujoco_models.md) | The Environment Library; downloads shared by every project and pinned to a version; a project names its models so another PC downloads the same one; Copy into the project; Import from URL |
| [Train, play and export a policy](rl_walkthrough.md) | Step by step: CartPole, InvertedPendulum and HalfCheetah from Studio, playing and saving the policy, export, and what a real robot needs |

## Data

| Page | What it covers |
| --- | --- |
| [Where the tools get their data](tool_datasets.md) | The Data Input node as the one way in |
| [Data Studio](data_studio.md) | Bring in, prepare, explore, validate, results, publish |
| [Loaded data](loaded_data.md) | What the Engine holds in memory and when it lets go |
| [Data bigger than memory](big_data.md) | Tables on disk and the data budget |
| [Table Viewer](table_viewer.md) | Sorting, filtering and formatting a table |
| [SQL steps and the SQL Workbench](sql-workbench.md) | SQL steps and guided steps |
| [Scaling and transforms](data_transforms.md) | Scaling and shape changes as graph steps |
| [Image transforms](image_transforms.md) | Image nodes between the Data Input and the model |
| [Quality Analyzer](quality_analyzer.md) | Leaving poor images out of training |
| [Splitting images and audio](image_split.md) | Train, validation and test parts of an image or audio dataset |
| [Text vectorizers](text_vectorizers.md) | TF-IDF and count vectorizers |
| [Word embeddings](word_embeddings.md) | word2vec, GloVe and fastText vectors |

## Exploring and analysing

| Page | What it covers |
| --- | --- |
| [Statistics](statistics.md) | Hypothesis tests and regression |
| [Clustering](clustering.md) | Explore > Groups and the clustering nodes |
| [Dimensionality reduction](dimensionality_reduction.md) | Explore > Projection, PCA, t-SNE, UMAP |
| [Time series](time_series.md) | Explore > Series and Forecast, and the time series nodes |
| [Signal processing](signal_processing.md) | Explore > Signal: spectrum, spectrogram, filters, wavelets |
| [Text](text.md) | Explore > Text: words, TF-IDF terms, VADER sentiment, tokens, word vectors and the word map |
| [Linear algebra](linear_algebra.md) | Tools > Linear Algebra (matrices typed, pasted or from tables; into the graph), the PCA, Truncated SVD, Whitening, Linear Solve and Linear Projection nodes |
| [Plugin Manager](plugin_manager.md) | Every plugin and Python node bundle: its state and why, where it comes from (signed add-on or developer plugin), Start / Disable / Enable, Load when the Engine starts, its permissions and your answers, Install, Unload; an add-on the Engine refused, with Repair |
| [Interactive Tutorials](tutorials.md) | Help > Interactive Tutorials: the three tutorials, Resume, Reset progress, the step card beside its window |
| [Background Tasks](background_tasks.md) | The work running off the screen (loads, profiles, caches, training launches), the finished tasks and the last training run in one line; Cancel all |
| [Monitoring and diagnostics](monitoring.md) | Tools > Monitoring: the Monitor window (system, the Engine's memory over time, loaded data, frame times), Clear Caches, Free Unused Memory; Tools > Diagnostics: the frame-rate and Python command logs, the frame overlay |
| [Utilities](utilities.md) | Tools > Utilities: calculator, exact unit conversion, seeded random values and UUIDs, hashes of text and files, JSON check and tree, regex with multiline and replace |
| [Optimization and calculus](optimization_calculus.md) | Tools > Optimization and Calculus (optimizer paths, linear and quadratic programs, integrals, derivatives, curvature), the Portfolio Weights node |
| [Feature Importance](feature_importance.md) | Which columns matter to a model |
| [Hyperparameter Search](hyperparameter_search.md) | Train the graph with different property values and keep the best |
| [Neural Architecture Search](neural_architecture_search.md) | Score the model, change its layers, search, train the best versions, put one on the canvas |
| [Analysis demo graph](analysis_demo_graph.md) | Analysis nodes working together on one dataset |
| [Plotting](plotting.md) | Plots, the Plot node and Python plotting |
| [Dashboard node](dashboard.md) | A summary and grid of the data at a point in the graph |

## Models and layers

| Page | What it covers |
| --- | --- |
| [Classic ML models](classic_ml.md) | Naive Bayes, KNN, logistic regression, SVM |
| [Convolutional layers](cnn_layers.md) | Training image graphs as CNNs |
| [Starting from published weights](pretrained_weights.md) | Training from a PyTorch or safetensors weight file |
| [Image classifier: a ResNet from scratch](image_classifier_resnet.md) | The cats vs dogs ResNet example, from data to a test score |
| [Conv3D](conv3d.md) | Convolution over volumes |
| [Cross Attention](cross_attention.md) | One sequence attending to another |
| [Linear Attention](linear_attention.md) | Self-attention with linear cost |
| [Regularization nodes](regularization.md) | Penalties on the model's parameters |
| [Learning-rate schedulers](lr_schedulers.md) | Changing the learning rate during training |
| [Gradient clipping](gradient_clipping.md) | Limiting how far one step can move the weights (as PyTorch's clip_grad_norm_) |
| [Metric learning](metric_learning.md) | Pairs and triplets |
| [Sentiment text classification](sentiment_text_classification.md) | The example text classification graphs |

## Training, testing and results

| Page | What it covers |
| --- | --- |
| [The Training Dashboard](training_dashboard.md) | The run's state, where it ran and on what data, how it ended, the active model and held-out test, Run details, the cards |
| [Testing a trained model](testing.md) | Running a test on the test split; Results > Test: errors, threshold, calibration, a decision kept with the model |
| [Seeds and reproducibility](seeds_and_reproducibility.md) | What each seed draws; the same draws on every operating system and device |
| [The Model window](model_tools.md) | Tools > Model: summary (parameters, multiply-adds, memory), learning-rate range test, Grad-CAM / saliency / Integrated Gradients, training health, projector |
| [Generation previews](generation_previews.md) | Prompting a language model while it trains |
| [Language model generation](lm_generation.md) | Using a trained language model in the Engine |
| [Fine-tuning language models](fine_tuning_language_models.md) | Fine-tuning on prompt/answer examples |
| [Exporting a model](export_import.md) | Export Model and the formats it writes |
| [Server Connection](server-connection.md) | Reserving a server node and training on it |

## Scripting

| Page | What it covers |
| --- | --- |
| [Notebooks in the Script Editor](notebooks.md) | Jupyter notebooks as cells |
| [Writing a module in Python](../extending/python-modules.md) | pycyxwiz modules, training from a script, gradient check |
| [Python nodes](../extending/python-nodes.md) | Turning a Python module into a node for the canvas |
