kind: improved
area: evaluation
page: user-guide/evaluation/language-model-generation.md

**A chat no longer takes more memory with every token.** A reply's cache is written in place, and a long prompt is read in parts, so its length no longer decides how much memory the layers hold. **Stop** works while a long prompt is being read.
