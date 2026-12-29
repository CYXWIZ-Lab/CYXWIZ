kind: improved
area: deployment
page: user-guide/training/import-a-published-language-model.md

**A language model opens and imports in much less memory.** A loaded model holds its weights once and no gradients, and the Engine no longer fills a layer with random values that its file is about to replace.
