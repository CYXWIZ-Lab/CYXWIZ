kind: added
area: training
page: user-guide/training/start-from-pretrained-weights.md

Weight files that store their values as bfloat16, the type most published language models use, can now be read. Every bfloat16 value fits a float32 exactly, so nothing is lost. It works for `.safetensors` and PyTorch files, in the Data Loader's **Start from** and wherever else the Engine reads a weight file. Before, those tensors were listed but their layers started fresh.
