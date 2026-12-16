---
kind: fixed
area: training
page: user-guide/training/fine-tune-language-models.md
---

**Token windows keep both answers together.** The loader now reports the offending column if a plain or response-only table still contains part of a rejected answer. Previously it could silently load just the chosen answers. Rebuild the windows with the intended **Rejected column** setting.

Opening a token-window dataset also reports a read error if the first Parquet row group cannot be loaded.
