# The one place that says which ggml this module holds.
#
# To move the pin: change every value here together, configure with
# CYXWIZ_GGML_ARCHIVE_URL empty (or a file:// address of the new archive), and
# run all the tests of this folder in both builds (README.md, "The pinned ggml").
set(CYXWIZ_GGML_PIN_VERSION "0.15.3")
set(CYXWIZ_GGML_PIN_TAG "b9859")
set(CYXWIZ_GGML_PIN_COMMIT "4fc4ec5541b243957ae5099edb67372f8f3b550e")
set(CYXWIZ_GGML_PIN_URL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/${CYXWIZ_GGML_PIN_TAG}.tar.gz")
# Of the archive as it is downloaded.
set(CYXWIZ_GGML_PIN_ARCHIVE_SHA256 "5d41eec5fe4bcdfe5a74c907380fa80fa145c791d1c323c5c1143a7e0fe4b5f8")
# Of the source files this module compiles, whatever their line ends
# (cyxwiz_ggml_source_hash() in ggml_source.cmake says how it is counted).
set(CYXWIZ_GGML_PIN_SOURCE_SHA256 "f090ad23fbb49c90bb0aad70efefc0a5990ea1eab7f9f2d1b8320295f5c744a3")
