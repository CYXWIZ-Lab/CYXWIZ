kind: changed
area: internals
page: internals/build-from-source.md

Building from source also builds the text runtime module files (`cyxwiz-text-runtime/`): a library of their own that computes a language model's scores, one file for each processor level, with their tests. The first configure downloads a pinned ggml archive (35 MB) and checks its SHA-256; on a computer without a network, set `CYXWIZ_GGML_SOURCE_DIR` to a folder that holds that ggml's source. `-DCYXWIZ_BUILD_TEXT_RUNTIME=OFF` leaves the module out. On the CPU, the chat and the inference server write text with the module when it can run the model; otherwise the model's own layers write it, and the log says why.
