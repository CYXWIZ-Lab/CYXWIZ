kind: fixed
area: training
page: user-guide/training/fine-tune-language-models.md

Drop Last now works across Parquet row groups when training on token windows. Switching to validation or test clears pending training rows and keeps the final partial batch for evaluation.
